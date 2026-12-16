"""PPO training and evaluation utilities with action masking."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.environments.cloud_cluster_env import CloudClusterEnv, CloudClusterConfig
from src.models.gnn import GNNActorCritic, MLPActorCritic


def obs_to_tensors(obs: Dict[str, np.ndarray], device: torch.device):
    """Convert a single environment observation dict to batched tensors."""
    sf = torch.as_tensor(obs["server_features"], dtype=torch.float32, device=device).unsqueeze(0)
    tf = torch.as_tensor(obs["task_features"], dtype=torch.float32, device=device).unsqueeze(0)
    te = torch.as_tensor(obs["task_edge_features"], dtype=torch.float32, device=device).unsqueeze(0)
    mask = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
    sei = torch.as_tensor(obs["server_edge_index"], dtype=torch.long, device=device)
    se = torch.as_tensor(obs["server_edge_features"], dtype=torch.float32, device=device)
    return sf, tf, te, mask, sei, se


def make_policy(
    policy_type: str,
    env: CloudClusterEnv,
    hidden_dim: int = 64,
    num_layers: int = 2,
    num_heads: int = 2,
) -> nn.Module:
    if policy_type == "gnn":
        return GNNActorCritic(
            server_feat_dim=env.SERVER_FEATURES,
            task_feat_dim=env.TASK_FEATURES,
            task_edge_dim=env.TASK_EDGE_FEATURES,
            server_edge_dim=env.SERVER_EDGE_FEATURES,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            head_hidden=hidden_dim,
            use_topology=True,
        )
    if policy_type == "gnn_no_topology":
        return GNNActorCritic(
            server_feat_dim=env.SERVER_FEATURES,
            task_feat_dim=env.TASK_FEATURES,
            task_edge_dim=env.TASK_EDGE_FEATURES,
            server_edge_dim=env.SERVER_EDGE_FEATURES,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            head_hidden=hidden_dim,
            use_topology=False,
        )
    if policy_type == "mlp":
        return MLPActorCritic(
            server_feat_dim=env.SERVER_FEATURES,
            task_feat_dim=env.TASK_FEATURES,
            task_edge_dim=env.TASK_EDGE_FEATURES,
            num_servers=env.num_servers,
            hidden_dim=max(128, hidden_dim * 2),
            head_hidden=hidden_dim,
        )
    raise ValueError(f"Unknown policy_type: {policy_type}")


@torch.no_grad()
def greedy_action(
    policy: nn.Module, obs: Dict[str, np.ndarray], device: torch.device
) -> int:
    sf, tf, te, mask, sei, se = obs_to_tensors(obs, device)
    logits, _ = policy(sf, tf, te, sei, se, mask)
    return int(logits.argmax(dim=-1).item())


@torch.no_grad()
def evaluate_policy(
    policy: Optional[nn.Module],
    env_config: CloudClusterConfig,
    seeds: List[int],
    device: torch.device,
    policy_fn: Optional[Callable] = None,
) -> Dict[str, float]:
    """Evaluate a learned policy (greedy) or a callable heuristic on fixed seeds."""
    env = CloudClusterEnv(env_config)
    records: List[Dict] = []
    inference_times = []
    n_decisions = 0
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done = False
        start = time.perf_counter()
        decisions = 0
        while not done:
            if policy_fn is not None:
                action = policy_fn(env, obs)
            else:
                action = greedy_action(policy, obs, device)
            decisions += 1
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        elapsed = time.perf_counter() - start
        n_decisions += decisions
        inference_times.append(elapsed * 1000.0 / max(1, decisions))
        metrics = dict(info["metrics"])
        # also keep true policy evaluation reward (environment episode return)
        metrics["episode_reward"] = float(info.get("episode_reward", metrics.get("episode_reward", 0.0)))
        records.append(metrics)
    return aggregate_metrics(records, inference_ms=float(np.mean(inference_times)) if inference_times else 0.0)


def aggregate_metrics(records: List[Dict], inference_ms: float = 0.0) -> Dict[str, float]:
    """Compute mean/std across evaluation episodes for scalar metrics."""
    keys = [
        "episode_reward",
        "sla_rate",
        "completion_rate",
        "same_rack_rate",
        "drop_rate",
        "mean_response_time",
        "p95_response_time",
        "max_response_time",
        "mean_wait_time",
        "mean_cpu_utilization",
        "mean_mem_utilization",
        "energy_proxy",
        "makespan",
        "episode_steps",
    ]
    out: Dict[str, float] = {"n_eval_episodes": len(records)}
    for k in keys:
        vals = np.array([r[k] for r in records if k in r and np.isfinite(r[k])], dtype=np.float64)
        if len(vals):
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std(ddof=0))
        else:
            out[f"{k}_mean"] = float("nan")
            out[f"{k}_std"] = float("nan")
    out["inference_ms_per_decision"] = float(inference_ms)
    return out


@dataclass
class RolloutBuffer:
    server_features: List[np.ndarray] = field(default_factory=list)
    task_features: List[np.ndarray] = field(default_factory=list)
    task_edge_features: List[np.ndarray] = field(default_factory=list)
    action_masks: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.actions)


def train_ppo(
    policy_type: str,
    env_config: CloudClusterConfig,
    seed: int = 0,
    total_timesteps: int = 12288,
    rollout_steps: int = 512,
    update_epochs: int = 4,
    minibatch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    lr: float = 3e-4,
    max_grad_norm: float = 0.5,
    hidden_dim: int = 64,
    num_layers: int = 2,
    num_heads: int = 2,
    eval_seed_start: int = 90000,
    eval_episodes_final: int = 20,
    eval_episodes_during: int = 5,
    eval_interval_steps: int = 2048,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> Tuple[nn.Module, List[Dict], Dict[str, float]]:
    """Train a masked PPO agent and return (policy, history, final_metrics)."""
    device = device or torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    env = CloudClusterEnv(env_config)
    policy = make_policy(
        policy_type,
        env,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    rng = np.random.default_rng(seed)
    episode_seed_counter = seed * 100000 + 1
    obs, _ = env.reset(seed=episode_seed_counter)
    episode_seed_counter += 1

    history: List[Dict] = []
    total_steps = 0
    update_idx = 0
    next_eval = eval_interval_steps

    while total_steps < total_timesteps:
        buf = RolloutBuffer()
        n_rollout = min(rollout_steps, total_timesteps - total_steps)
        last_done = True
        for _ in range(n_rollout):
            sf, tf, te, mask, sei, se = obs_to_tensors(obs, device)
            with torch.no_grad():
                logits, value = policy(sf, tf, te, sei, se, mask)
                dist = Categorical(logits=logits)
                action = dist.sample()
                logprob = dist.log_prob(action)
            action_int = int(action.item())
            buf.server_features.append(obs["server_features"].copy())
            buf.task_features.append(obs["task_features"].copy())
            buf.task_edge_features.append(obs["task_edge_features"].copy())
            buf.action_masks.append(obs["action_mask"].copy())
            buf.actions.append(action_int)
            buf.logprobs.append(float(logprob.item()))
            buf.values.append(float(value.item()))

            obs, reward, terminated, truncated, info = env.step(action_int)
            done = terminated or truncated
            buf.rewards.append(float(reward))
            buf.dones.append(bool(done))
            last_done = bool(done)
            total_steps += 1
            if done:
                obs, _ = env.reset(seed=episode_seed_counter)
                episode_seed_counter += 1

        # Bootstrap value for final transition if the rollout did not end on a terminal state
        if last_done:
            next_value = 0.0
        else:
            sf, tf, te, mask, sei, se = obs_to_tensors(obs, device)
            with torch.no_grad():
                _, v = policy(sf, tf, te, sei, se, mask)
            next_value = float(v.item())

        # GAE
        rewards = np.array(buf.rewards, dtype=np.float32)
        dones = np.array(buf.dones, dtype=np.float32)
        values = np.array(buf.values, dtype=np.float32)
        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(n_rollout)):
            if t == n_rollout - 1:
                next_nonterminal = 1.0 - float(dones[t])
                next_val = next_value
            else:
                next_nonterminal = 1.0 - float(dones[t])
                next_val = values[t + 1]
            delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Tensors for minibatch updates
        sf_all = torch.as_tensor(np.array(buf.server_features), dtype=torch.float32, device=device)
        tf_all = torch.as_tensor(np.array(buf.task_features), dtype=torch.float32, device=device)
        te_all = torch.as_tensor(np.array(buf.task_edge_features), dtype=torch.float32, device=device)
        mask_all = torch.as_tensor(np.array(buf.action_masks), dtype=torch.bool, device=device)
        # Static topology (same across rollouts in an environment config)
        last_obs = obs
        sei = torch.as_tensor(last_obs["server_edge_index"], dtype=torch.long, device=device)
        se = torch.as_tensor(last_obs["server_edge_features"], dtype=torch.float32, device=device)
        actions_all = torch.as_tensor(buf.actions, dtype=torch.long, device=device)
        old_logprobs_all = torch.as_tensor(buf.logprobs, dtype=torch.float32, device=device)
        adv_all = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        ret_all = torch.as_tensor(returns, dtype=torch.float32, device=device)

        policy.train()
        inds = np.arange(n_rollout)
        for epoch in range(update_epochs):
            rng.shuffle(inds)
            for start in range(0, n_rollout, minibatch_size):
                mb = inds[start : start + minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=device)
                logits, new_values = policy(
                    sf_all[mb_t],
                    tf_all[mb_t],
                    te_all[mb_t],
                    sei,
                    se,
                    mask_all[mb_t],
                )
                dist = Categorical(logits=logits)
                new_logprobs = dist.log_prob(actions_all[mb_t])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logprobs - old_logprobs_all[mb_t])
                surr1 = ratio * adv_all[mb_t]
                surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv_all[mb_t]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values, ret_all[mb_t])
                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()

        update_idx += 1

        if total_steps >= next_eval:
            eval_seeds = [eval_seed_start + i for i in range(eval_episodes_during)]
            metrics = evaluate_policy(policy, env_config, eval_seeds, device)
            point = {
                "env_steps": int(total_steps),
                "update": int(update_idx),
                **{k: float(v) for k, v in metrics.items()},
            }
            history.append(point)
            if verbose:
                print(
                    f"  [{policy_type} seed {seed}] steps={total_steps} "
                    f"sla={metrics['sla_rate_mean']:.3f} "
                    f"reward={metrics['episode_reward_mean']:.2f}"
                )
            next_eval += eval_interval_steps
        # Keep obs from env; if last step ended and reset occurred, obs is new episode's first obs
        # (already stored in `obs`).

    final_seeds = [eval_seed_start + i for i in range(eval_episodes_final)]
    final_metrics = evaluate_policy(policy, env_config, final_seeds, device)
    final_metrics["training_steps"] = int(total_steps)
    return policy, history, final_metrics
