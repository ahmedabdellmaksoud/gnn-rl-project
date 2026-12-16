"""Measure pure single-state inference latency for all policies (CPU, 1 thread).

Writes results/inference_benchmark.json. Heuristic timings measure the policy
function call on a cached observation; learned timings measure one forward pass
of the saved checkpoint for each seed on a cached observation tensor.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.heuristics import HEURISTICS
from src.agents.ppo import make_policy, obs_to_tensors
from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv

RESULTS_PATH = ROOT / "results" / "experiment_results.json"
MODELS_DIR = ROOT / "results" / "models"
OUT_PATH = ROOT / "results" / "inference_benchmark.json"

MODEL_SPECS = {
    "GNN+PPO": ("gnn", True),
    "GNN-BC": ("gnn", True),
    "GNN-NoTopology+PPO": ("gnn_no_topology", True),
    "MLP+PPO": ("mlp", False),
}


def safe_name(method: str) -> str:
    return method.replace("+", "_").replace("-", "_")


def bench_heuristics(seeds: List[int]) -> Dict[str, Dict[str, float]]:
    cfg = CloudClusterConfig()
    out = {}
    for name, fn in HEURISTICS.items():
        rng = np.random.default_rng(0)
        times = []
        for seed in seeds:
            env = CloudClusterEnv(cfg)
            obs, _ = env.reset(seed=int(seed))
            for _ in range(50):
                fn(env, obs, rng)
            n = 2000 if name != "Random" else 2000
            t0 = time.perf_counter()
            for _ in range(n):
                fn(env, obs, rng)
            dt = (time.perf_counter() - t0) * 1000.0 / n
            times.append(dt)
        out[name] = {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "n_seeds": len(times),
        }
    return out


def bench_learned(method: str, seeds: List[int]) -> Dict[str, float]:
    policy_type, use_topology = MODEL_SPECS[method]
    torch.set_num_threads(1)
    device = torch.device("cpu")
    env = CloudClusterEnv(CloudClusterConfig())
    obs, _ = env.reset(seed=1)
    sf, tf, te, mask, sei, se = obs_to_tensors(obs, device)
    times = []
    for seed in seeds:
        policy = make_policy(
            policy_type,
            env,
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
        )
        path = MODELS_DIR / f"{safe_name(method)}_seed{seed}.pt"
        if not path.exists():
            continue
        state = torch.load(path, map_location=device, weights_only=True)
        policy.load_state_dict(state)
        policy.eval()
        with torch.no_grad():
            for _ in range(20):
                policy(sf, tf, te, sei, se, mask)
            n = 200
            t0 = time.perf_counter()
            for _ in range(n):
                policy(sf, tf, te, sei, se, mask)
            dt = (time.perf_counter() - t0) * 1000.0 / n
        times.append(dt)
    return {
        "mean_ms": float(np.mean(times)) if times else float("nan"),
        "std_ms": float(np.std(times)) if times else 0.0,
        "n_seeds": len(times),
    }


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    seeds = results.get("config", {}).get("training", {}).get("seeds", [0, 1, 2, 3, 4])
    out: Dict[str, Dict[str, float]] = {}
    out.update(bench_heuristics(seeds))
    for method in MODEL_SPECS:
        if method in results.get("learned", {}):
            out[method] = bench_learned(method, seeds)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print(f"{k:20s} {v['mean_ms']:.4f} ± {v['std_ms']:.4f} ms")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
