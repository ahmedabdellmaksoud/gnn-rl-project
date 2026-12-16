"""Run all Project 6 experiments: heuristics, PPO baselines, ablation, BC, robustness.

Example:
    python scripts/run_experiments.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.heuristics import HEURISTICS, best_fit_policy, first_fit_policy, random_policy
from src.agents.ppo import aggregate_metrics, evaluate_policy, train_ppo
from src.agents.supervised import train_gnn_bc
from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv

METRIC_KEYS = [
    "episode_reward",
    "sla_rate",
    "completion_rate",
    "same_rack_rate",
    "drop_rate",
    "mean_response_time",
    "p95_response_time",
    "mean_wait_time",
    "mean_cpu_utilization",
    "mean_mem_utilization",
    "energy_proxy",
    "makespan",
]

LEARNED_METHODS = {
    "GNN+PPO": {"kind": "ppo", "policy_type": "gnn", "supports_unseen_size": True},
    "MLP+PPO": {"kind": "ppo", "policy_type": "mlp", "supports_unseen_size": False},
    "GNN-NoTopology+PPO": {
        "kind": "ppo",
        "policy_type": "gnn_no_topology",
        "supports_unseen_size": True,
    },
    "GNN-BC": {"kind": "bc", "policy_type": "gnn", "supports_unseen_size": True},
}

HEURISTIC_NAMES = ["Random", "FirstFit", "BestFit", "LeastLoaded", "LargestFree"]


def evaluate_heuristic(name: str, config: CloudClusterConfig, seeds: List[int]) -> Dict[str, float]:
    """Evaluate a heuristic policy with deterministic per-episode RNG for Random."""
    env = CloudClusterEnv(config)
    records = []
    times = []
    n_decisions = 0
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        rng = np.random.default_rng(int(seed) + 777)
        done = False
        start = time.perf_counter()
        decisions = 0
        while not done:
            action = HEURISTICS[name](env, obs, rng)
            decisions += 1
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        elapsed = time.perf_counter() - start
        n_decisions += decisions
        times.append(elapsed * 1000.0 / max(1, decisions))
        m = dict(info["metrics"])
        m["episode_reward"] = float(info.get("episode_reward", m.get("episode_reward", 0.0)))
        records.append(m)
    return aggregate_metrics(records, inference_ms=float(np.mean(times)) if times else 0.0)


def _run_learned_task(task: Dict) -> Dict:
    """Worker entry point for one training run and its robustness evaluations."""
    import torch

    torch.set_num_threads(1)
    method = task["method"]
    seed = int(task["seed"])
    spec = LEARNED_METHODS[method]
    base_cfg = CloudClusterConfig(**task["base_config"])
    eval_seeds_nominal = task["eval_seeds_nominal"]
    eval_seeds_robust = task["eval_seeds_robust"]
    stress_cfg = CloudClusterConfig(**task["stress_config"])
    unseen_cfg = CloudClusterConfig(**task["unseen_config"])

    t0 = time.perf_counter()
    if spec["kind"] == "ppo":
        policy, history, final_nominal = train_ppo(
            spec["policy_type"],
            base_cfg,
            seed=seed,
            total_timesteps=task["total_timesteps"],
            rollout_steps=task["rollout_steps"],
            update_epochs=task["update_epochs"],
            minibatch_size=task["minibatch_size"],
            gamma=task["gamma"],
            lr=task["lr"],
            hidden_dim=task["hidden_dim"],
            num_layers=task["num_layers"],
            num_heads=task["num_heads"],
            eval_seed_start=task["eval_seed_start"],
            eval_episodes_final=task["eval_episodes_final"],
            eval_episodes_during=task["eval_episodes_during"],
            eval_interval_steps=task["eval_interval_steps"],
            device=torch.device("cpu"),
        )
        # Override nominal evaluation seed list if needed: already evaluated in train_ppo.
    else:
        policy, history, final_nominal = train_gnn_bc(
            base_cfg,
            seed=seed,
            n_expert_episodes=task["bc_expert_episodes"],
            epochs=task["bc_epochs"],
            batch_size=task["bc_batch_size"],
            lr=task["bc_lr"],
            hidden_dim=task["hidden_dim"],
            num_layers=task["num_layers"],
            num_heads=task["num_heads"],
            eval_seed_start=task["eval_seed_start"],
            eval_episodes_final=task["eval_episodes_final"],
            device=torch.device("cpu"),
        )

    # Ensure exact nominal eval seed list (train_ppo/train_gnn_bc use eval_seed_start + i)
    if eval_seeds_nominal[0] != task["eval_seed_start"] or len(eval_seeds_nominal) != task["eval_episodes_final"]:
        final_nominal = evaluate_policy(
            policy, base_cfg, eval_seeds_nominal, torch.device("cpu")
        )

    stress_metrics = evaluate_policy(
        policy, stress_cfg, eval_seeds_robust, torch.device("cpu")
    )
    unseen_metrics: Optional[Dict[str, float]] = None
    if spec["supports_unseen_size"]:
        unseen_metrics = evaluate_policy(
            policy, unseen_cfg, eval_seeds_robust, torch.device("cpu")
        )

    training_time = time.perf_counter() - t0
    model_dir = Path(task["models_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    safe_method = method.replace("+", "_").replace("-", "_")
    model_path = model_dir / f"{safe_method}_seed{seed}.pt"
    torch.save(policy.state_dict(), model_path)

    return {
        "method": method,
        "seed": seed,
        "final_nominal": final_nominal,
        "stress": stress_metrics,
        "unseen_8": unseen_metrics,
        "history": history,
        "training_time_s": float(training_time),
        "model_path": str(model_path),
    }


def summarize_metric(values: List[float]) -> Dict[str, float]:
    arr = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def summarize_seed_runs(runs: List[Dict], key: str) -> Dict:
    """Aggregate per-seed evaluation metrics for a given setting ('nominal'/'stress'/'unseen_8')."""
    if key == "nominal":
        per_seed = [r["final_nominal"] for r in runs]
    else:
        per_seed = [r[key] for r in runs if r.get(key) is not None]
    if not per_seed:
        return {}
    summary: Dict = {}
    for metric in METRIC_KEYS:
        field = f"{metric}_mean"
        summary[metric] = summarize_metric([m[field] for m in per_seed if field in m])
    summary["inference_ms_per_decision"] = summarize_metric(
        [m.get("inference_ms_per_decision", 0.0) for m in per_seed]
    )
    summary["n_seeds"] = len(per_seed)
    return summary


def summarize_heuristic(m: Dict[str, float]) -> Dict:
    summary = {}
    for metric in METRIC_KEYS:
        summary[metric] = {
            "mean": float(m.get(f"{metric}_mean", float("nan"))),
            "std": float(m.get(f"{metric}_std", float("nan"))),
        }
    summary["inference_ms_per_decision"] = {
        "mean": float(m.get("inference_ms_per_decision", 0.0)),
        "std": 0.0,
    }
    summary["n_seeds"] = 1
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=5, help="number of training seeds 0..N-1")
    parser.add_argument("--timesteps", type=int, default=24576)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--update-epochs", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--robust-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seeds-start", type=int, default=90000)
    parser.add_argument("--eval-episodes-during", type=int, default=5)
    parser.add_argument("--eval-interval-steps", type=int, default=4096)
    parser.add_argument("--bc-expert-episodes", type=int, default=50)
    parser.add_argument("--bc-epochs", type=int, default=15)
    parser.add_argument("--bc-batch-size", type=int, default=128)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--methods", type=str, default="all", help="comma-separated method names or 'all'")
    parser.add_argument("--stress-duration-scale", type=float, default=1.25)
    parser.add_argument("--stress-slack-scale", type=float, default=0.85)
    parser.add_argument("--output", type=str, default="results/experiment_results.json")
    parser.add_argument("--models-dir", type=str, default="results/models")
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test configuration")
    args = parser.parse_args()

    if args.quick:
        args.seeds = 1
        args.timesteps = 1024
        args.rollout_steps = 512
        args.update_epochs = 2
        args.minibatch_size = 64
        args.eval_episodes = 2
        args.robust_eval_episodes = 2
        args.eval_episodes_during = 1
        args.eval_interval_steps = 512
        args.bc_expert_episodes = 2
        args.bc_epochs = 1
        args.workers = 1

    base_config = CloudClusterConfig()
    unseen_config = CloudClusterConfig(num_servers=8)
    stress_config = CloudClusterConfig(
        duration_scale=args.stress_duration_scale,
        deadline_slack_scale=args.stress_slack_scale,
    )

    eval_seeds_nominal = [
        args.eval_seeds_start + i for i in range(args.eval_episodes)
    ]
    eval_seeds_robust = [
        args.eval_seeds_start + i for i in range(args.robust_eval_episodes)
    ]

    selected_methods = list(LEARNED_METHODS.keys())
    if args.methods != "all":
        selected_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = [m for m in selected_methods if m not in LEARNED_METHODS]
        if unknown:
            raise ValueError(f"Unknown methods: {unknown}")

    results: Dict = {
        "config": {
            "base": base_config.__dict__,
            "stress": stress_config.__dict__,
            "unseen": unseen_config.__dict__,
            "training": {
                "seeds": list(range(args.seeds)),
                "total_timesteps": args.timesteps,
                "rollout_steps": args.rollout_steps,
                "update_epochs": args.update_epochs,
                "minibatch_size": args.minibatch_size,
                "gamma": args.gamma,
                "lr": args.lr,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "num_heads": args.num_heads,
                "eval_seed_start": args.eval_seeds_start,
                "eval_episodes": args.eval_episodes,
            },
        },
        "eval_seeds_nominal": eval_seeds_nominal,
        "eval_seeds_robust": eval_seeds_robust,
        "heuristics": {},
        "learned": {},
    }

    print("Evaluating heuristics...")
    for name in HEURISTIC_NAMES:
        nom = evaluate_heuristic(name, base_config, eval_seeds_nominal)
        stress = evaluate_heuristic(name, stress_config, eval_seeds_robust)
        unseen = evaluate_heuristic(name, unseen_config, eval_seeds_robust)
        results["heuristics"][name] = {
            "nominal_raw": nom,
            "stress_raw": stress,
            "unseen_8_raw": unseen,
            "nominal": summarize_heuristic(nom),
            "stress": summarize_heuristic(stress),
            "unseen_8": summarize_heuristic(unseen),
        }
        print(
            f"  {name:12s} nominal SLA={nom['sla_rate_mean']:.3f} "
            f"reward={nom['episode_reward_mean']:.2f} "
            f"unseen8 SLA={unseen['sla_rate_mean']:.3f}"
        )

    tasks = []
    for method in selected_methods:
        for seed in range(args.seeds):
            tasks.append(
                {
                    "method": method,
                    "seed": seed,
                    "base_config": base_config.__dict__,
                    "stress_config": stress_config.__dict__,
                    "unseen_config": unseen_config.__dict__,
                    "eval_seeds_nominal": eval_seeds_nominal,
                    "eval_seeds_robust": eval_seeds_robust,
                    "total_timesteps": args.timesteps,
                    "rollout_steps": args.rollout_steps,
                    "update_epochs": args.update_epochs,
                    "minibatch_size": args.minibatch_size,
                    "gamma": args.gamma,
                    "lr": args.lr,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "eval_seed_start": args.eval_seeds_start,
                    "eval_episodes_final": args.eval_episodes,
                    "eval_episodes_during": args.eval_episodes_during,
                    "eval_interval_steps": args.eval_interval_steps,
                    "bc_expert_episodes": args.bc_expert_episodes,
                    "bc_epochs": args.bc_epochs,
                    "bc_batch_size": args.bc_batch_size,
                    "bc_lr": args.bc_lr,
                    "models_dir": args.models_dir,
                }
            )

    runs_by_method: Dict[str, List[Dict]] = {method: [] for method in selected_methods}
    print(f"\nRunning {len(tasks)} learned-policy jobs with {args.workers} worker(s)...")
    if args.workers <= 1 or len(tasks) == 1:
        for i, task in enumerate(tasks, 1):
            print(f"  [{i}/{len(tasks)}] {task['method']} seed {task['seed']}...", flush=True)
            res = _run_learned_task(task)
            runs_by_method[res["method"]].append(res)
            print(
                f"    done in {res['training_time_s']:.1f}s: "
                f"SLA={res['final_nominal']['sla_rate_mean']:.3f} "
                f"reward={res['final_nominal']['episode_reward_mean']:.2f}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            future_map = {ex.submit(_run_learned_task, t): t for t in tasks}
            completed = 0
            for fut in as_completed(future_map):
                t = future_map[fut]
                completed += 1
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"  ERROR {t['method']} seed {t['seed']}: {exc}", flush=True)
                    raise
                runs_by_method[res["method"]].append(res)
                print(
                    f"  [{completed}/{len(tasks)}] {res['method']} seed {res['seed']} "
                    f"done in {res['training_time_s']:.1f}s: "
                    f"SLA={res['final_nominal']['sla_rate_mean']:.3f} "
                    f"reward={res['final_nominal']['episode_reward_mean']:.2f}",
                    flush=True,
                )

    for method in selected_methods:
        runs = sorted(runs_by_method[method], key=lambda r: r["seed"])
        results["learned"][method] = {
            "spec": LEARNED_METHODS[method],
            "per_seed": runs,
            "nominal": summarize_seed_runs(runs, "nominal"),
            "stress": summarize_seed_runs(runs, "stress"),
            "unseen_8": summarize_seed_runs(runs, "unseen_8"),
            "training_time_s": summarize_metric([r["training_time_s"] for r in runs]),
        }

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
