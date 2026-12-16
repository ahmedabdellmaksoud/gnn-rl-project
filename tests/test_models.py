"""Unit tests for GNN/MLP policies and PPO/supervised training smoke tests."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv
from src.models.gnn import GNNActorCritic, MLPActorCritic
from src.agents.ppo import obs_to_tensors, make_policy, train_ppo
from src.agents.supervised import train_gnn_bc


def _obs_tensors(seed=0, num_servers=None):
    cfg = CloudClusterConfig() if num_servers is None else CloudClusterConfig(num_servers=num_servers)
    env = CloudClusterEnv(cfg)
    obs, _ = env.reset(seed=seed)
    return env, obs, obs_to_tensors(obs, torch.device("cpu"))


def test_gnn_forward_shapes_and_mask():
    env, obs, (sf, tf, te, mask, sei, se) = _obs_tensors()
    model = GNNActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.SERVER_EDGE_FEATURES,
        hidden_dim=32,
        num_layers=2,
        num_heads=2,
    )
    logits, value = model(sf, tf, te, sei, se, mask)
    assert logits.shape == (1, env.num_servers + 1)
    assert value.shape == (1,)
    masked = ~mask.bool()
    if masked.any():
        assert torch.all(logits[masked] < -1e8)

    # Batch of 4 and topology-free ablation
    B = 4
    logits_b, value_b = model(
        sf.repeat(B, 1, 1),
        tf.repeat(B, 1),
        te.repeat(B, 1, 1),
        sei,
        se,
        mask.repeat(B, 1),
    )
    assert logits_b.shape == (B, env.num_servers + 1)
    assert value_b.shape == (B,)
    model_nt = GNNActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.SERVER_EDGE_FEATURES,
        hidden_dim=32,
        use_topology=False,
    )
    logits_nt, _ = model_nt(sf, tf, te, sei, se, mask)
    assert logits_nt.shape == logits.shape


def test_gnn_handles_unseen_server_count():
    env, obs, (sf, tf, te, mask, sei, se) = _obs_tensors(num_servers=8)
    model = GNNActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.SERVER_EDGE_FEATURES,
        hidden_dim=32,
    )
    logits, value = model(sf, tf, te, sei, se, mask)
    assert logits.shape == (1, 9)
    assert value.shape == (1,)


def test_mlp_forward_shapes_and_mask():
    env, obs, (sf, tf, te, mask, sei, se) = _obs_tensors()
    model = MLPActorCritic(
        env.SERVER_FEATURES,
        env.TASK_FEATURES,
        env.TASK_EDGE_FEATURES,
        env.num_servers,
        hidden_dim=32,
    )
    logits, value = model(sf, tf, te, sei, se, mask)
    assert logits.shape == (1, env.num_servers + 1)
    assert value.shape == (1,)
    masked = ~mask.bool()
    if masked.any():
        assert torch.all(logits[masked] < -1e8)


def test_ppo_smoke_all_policy_types():
    cfg = CloudClusterConfig()
    for policy_type in ["gnn", "gnn_no_topology", "mlp"]:
        policy, hist, final = train_ppo(
            policy_type,
            cfg,
            seed=0,
            total_timesteps=128,
            rollout_steps=64,
            update_epochs=1,
            minibatch_size=32,
            hidden_dim=16,
            num_layers=1,
            eval_seed_start=90000,
            eval_episodes_final=1,
            eval_episodes_during=1,
            eval_interval_steps=1000,
        )
        assert len(hist) >= 0
        assert 0.0 <= final["sla_rate_mean"] <= 1.0
        assert final["training_steps"] == 128


def test_gnn_bc_smoke():
    cfg = CloudClusterConfig()
    policy, hist, final = train_gnn_bc(
        cfg,
        seed=0,
        n_expert_episodes=1,
        epochs=1,
        batch_size=32,
        hidden_dim=16,
        num_layers=1,
        eval_seed_start=90000,
        eval_episodes_final=1,
    )
    assert len(hist) == 1
    assert 0.0 <= final["sla_rate_mean"] <= 1.0
