"""Supervised GNN behavior-cloning baseline (GNN without RL)."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.heuristics import best_fit_policy
from src.agents.ppo import evaluate_policy, make_policy, obs_to_tensors
from src.environments.cloud_cluster_env import CloudClusterEnv, CloudClusterConfig


def collect_expert_dataset(
    env_config: CloudClusterConfig,
    seeds: List[int],
    expert_fn: Callable = best_fit_policy,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
    """Collect (observation, expert action) transitions from the heuristic expert."""
    env = CloudClusterEnv(env_config)
    sf_list, tf_list, te_list, mask_list, actions = [], [], [], [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            action = expert_fn(env, obs, None)
            sf_list.append(obs["server_features"].copy())
            tf_list.append(obs["task_features"].copy())
            te_list.append(obs["task_edge_features"].copy())
            mask_list.append(obs["action_mask"].copy())
            actions.append(int(action))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    data = {
        "server_features": np.array(sf_list, dtype=np.float32),
        "task_features": np.array(tf_list, dtype=np.float32),
        "task_edge_features": np.array(te_list, dtype=np.float32),
        "action_masks": np.array(mask_list, dtype=np.bool_),
        "actions": np.array(actions, dtype=np.int64),
    }
    # static topology
    env0 = CloudClusterEnv(env_config)
    obs0, _ = env0.reset(seed=int(seeds[0]))
    topology = {
        "server_edge_index": obs0["server_edge_index"].copy(),
        "server_edge_features": obs0["server_edge_features"].copy(),
    }
    return data, data["actions"], topology


def train_gnn_bc(
    env_config: CloudClusterConfig,
    seed: int = 0,
    n_expert_episodes: int = 60,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    num_layers: int = 2,
    num_heads: int = 2,
    eval_seed_start: int = 90000,
    eval_episodes_final: int = 20,
    device: torch.device | None = None,
) -> Tuple[nn.Module, List[Dict], Dict[str, float]]:
    """Train a GNN policy by supervised behavior cloning of BestFit."""
    device = device or torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    expert_seeds = [seed * 1000 + i for i in range(n_expert_episodes)]
    data, actions, topology = collect_expert_dataset(env_config, expert_seeds)
    env = CloudClusterEnv(env_config)
    policy = make_policy(
        "gnn",
        env,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    sf = torch.as_tensor(data["server_features"], dtype=torch.float32, device=device)
    tf = torch.as_tensor(data["task_features"], dtype=torch.float32, device=device)
    te = torch.as_tensor(data["task_edge_features"], dtype=torch.float32, device=device)
    masks = torch.as_tensor(data["action_masks"], dtype=torch.bool, device=device)
    y = torch.as_tensor(actions, dtype=torch.long, device=device)
    sei = torch.as_tensor(topology["server_edge_index"], dtype=torch.long, device=device)
    se = torch.as_tensor(
        topology["server_edge_features"], dtype=torch.float32, device=device
    )

    n = len(actions)
    rng = np.random.default_rng(seed)
    history: List[Dict] = []
    policy.train()
    for epoch in range(epochs):
        inds = np.arange(n)
        rng.shuffle(inds)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            mb = torch.as_tensor(inds[start : start + batch_size], dtype=torch.long, device=device)
            logits, _ = policy(sf[mb], tf[mb], te[mb], sei, se, masks[mb])
            loss = F.cross_entropy(logits, y[mb])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        history.append({"epoch": epoch + 1, "loss": total_loss / max(1, n_batches)})

    eval_seeds = [eval_seed_start + i for i in range(eval_episodes_final)]
    final_metrics = evaluate_policy(policy, env_config, eval_seeds, device)
    final_metrics["n_expert_transitions"] = int(n)
    return policy, history, final_metrics
