"""Unit tests for the cloud cluster environment and heuristics."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv
from src.agents.heuristics import HEURISTICS


def test_reset_observation_shapes():
    env = CloudClusterEnv(CloudClusterConfig())
    obs, info = env.reset(seed=0)
    M = env.num_servers
    assert obs["server_features"].shape == (M, env.SERVER_FEATURES)
    assert obs["task_features"].shape == (env.TASK_FEATURES,)
    assert obs["task_edge_features"].shape == (M, env.TASK_EDGE_FEATURES)
    assert obs["action_mask"].shape == (M + 1,)
    assert obs["server_edge_index"].shape[0] == 2
    assert obs["server_edge_features"].shape[1] == env.SERVER_EDGE_FEATURES
    assert obs["action_mask"].sum() >= 1


def test_episode_terminates_and_metrics_are_consistent():
    cfg = CloudClusterConfig()
    env = CloudClusterEnv(cfg)
    obs, _ = env.reset(seed=123)
    done = False
    steps = 0
    while not done and steps < 500:
        action = int(np.argmax(obs["action_mask"]))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
    assert done
    assert "metrics" in info
    m = info["metrics"]
    assert 0.0 <= m["sla_rate"] <= 1.0
    assert 0.0 <= m["completion_rate"] <= 1.0
    assert m["completed_tasks"] + env.dropped_count <= m["total_tasks"]
    assert m["mean_response_time"] >= m["mean_wait_time"] - 1e-6


def test_mask_forbids_defer_when_server_fits():
    env = CloudClusterEnv(CloudClusterConfig())
    obs, _ = env.reset(seed=1)
    # At t=0 all servers are empty, so defer must be masked.
    assert not obs["action_mask"][env.defer_action]
    task = env.queue[0]
    free_cpu, free_mem = env.free_resources()
    fit = (free_cpu >= task.cpu_req) & (free_mem >= task.mem_req)
    assert np.array_equal(obs["action_mask"][: env.num_servers], fit)
    # Invalid defer is penalized.
    obs2, reward, *_ = env.step(env.defer_action)
    assert reward <= -5.0 + 0.0  # includes -5 penalty and tiny energy term


def test_determinism_same_seed():
    cfg = CloudClusterConfig()
    traces = []
    for _ in range(2):
        env = CloudClusterEnv(cfg)
        obs, _ = env.reset(seed=77)
        actions = []
        done = False
        while not done:
            a = int(np.argmax(obs["action_mask"]))
            actions.append(a)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        traces.append((actions, info["metrics"]["episode_reward"]))
    assert traces[0] == traces[1]


def test_unseen_size_and_stress_configs():
    for cfg in [
        CloudClusterConfig(num_servers=8),
        CloudClusterConfig(duration_scale=1.25, deadline_slack_scale=0.85),
    ]:
        env = CloudClusterEnv(cfg)
        obs, _ = env.reset(seed=5)
        assert obs["server_features"].shape[0] == cfg.num_servers
        done = False
        while not done:
            a = int(np.argmax(obs["action_mask"]))
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        assert info["metrics"]["completed_tasks"] > 0


def test_heuristics_produce_feasible_actions():
    env = CloudClusterEnv(CloudClusterConfig())
    rng = np.random.default_rng(0)
    for name, fn in HEURISTICS.items():
        env = CloudClusterEnv(CloudClusterConfig())
        obs, _ = env.reset(seed=10)
        done = False
        while not done:
            a = fn(env, obs, rng)
            assert 0 <= a <= env.num_servers
            assert obs["action_mask"][a], f"{name} chose masked action {a}"
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
