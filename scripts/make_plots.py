"""Generate all figures from results/experiment_results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.environments.cloud_cluster_env import CloudClusterConfig, CloudClusterEnv

RESULTS_PATH = ROOT / "results" / "experiment_results.json"
PLOTS_DIR = ROOT / "results" / "plots"

COLORS = {
    "Random": "#9e9e9e",
    "FirstFit": "#8d6e63",
    "BestFit": "#2e7d32",
    "LeastLoaded": "#7e57c2",
    "LargestFree": "#00838f",
    "GNN+PPO": "#1565c0",
    "MLP+PPO": "#ef6c00",
    "GNN-NoTopology+PPO": "#c62828",
    "GNN-BC": "#6a1b9a",
}
LABELS = {
    "GNN+PPO": "GNN + PPO (proposed)",
    "MLP+PPO": "MLP + PPO (no GNN)",
    "GNN-NoTopology+PPO": "GNN + PPO (no topology)",
    "GNN-BC": "GNN-BC (non-RL)",
    "Random": "Random",
    "FirstFit": "First Fit",
    "BestFit": "Best Fit",
}


def get_summary(results: Dict, method: str, setting: str = "nominal") -> Dict:
    if method in results["learned"]:
        return results["learned"][method].get(setting, {})
    if method in results["heuristics"]:
        return results["heuristics"][method].get(setting, {})
    return {}


def metric_value(summary: Dict, metric: str):
    if metric not in summary:
        return np.nan, 0.0
    return summary[metric]["mean"], summary[metric].get("std", 0.0)


def plot_cluster_topology():
    cfg = CloudClusterConfig()
    env = CloudClusterEnv(cfg)
    edge_index = env.server_edge_index
    edge_feats = env.server_edge_features

    n = env.num_servers
    pos = {}
    # two racks: left/right columns
    racks = {}
    for i in range(n):
        racks.setdefault(int(env.rack_of_server[i]), []).append(i)
    xs = {r: 0.0 if r == 0 else 1.0 for r in racks}
    for r, members in racks.items():
        for k, i in enumerate(members):
            y = 1.0 - (k + 0.5) / max(1, len(members))
            pos[i] = (xs[r], y)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    drawn = set()
    for e in range(edge_index.shape[1]):
        a, b = int(edge_index[0, e]), int(edge_index[1, e])
        if (b, a) in drawn or (a, b) in drawn:
            continue
        drawn.add((a, b))
        same_rack = edge_feats[e, 0] > 0.5
        ax.plot(
            [pos[a][0], pos[b][0]],
            [pos[a][1], pos[b][1]],
            color="#1e88e5" if same_rack else "#fb8c00",
            lw=2.0 if same_rack else 1.5,
            ls="-" if same_rack else "--",
            alpha=0.75,
            zorder=1,
        )
    for i in range(n):
        cap = env.capacities[i]
        is_small = cap == cfg.small_server
        face = "#bbdefb" if is_small else "#90caf9"
        ax.scatter(*pos[i], s=1500, color=face, edgecolor="#0d47a1", zorder=3)
        ax.text(
            pos[i][0],
            pos[i][1],
            f"S{i}\n{cap[0]}c/{cap[1]}G",
            ha="center",
            va="center",
            fontsize=8.5,
            zorder=4,
        )
    ax.plot([], [], color="#1e88e5", lw=2, label="Intra-rack edge (low latency)")
    ax.plot([], [], color="#fb8c00", lw=1.5, ls="--", label="Inter-rack edge (higher latency)")
    ax.set_title("6-server cluster topology (2 racks, heterogeneous capacities)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "cluster_topology.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_architecture():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axis("off")

    boxes = [
        (0.02, 0.35, 0.20, 0.30, "Task trace +\ncluster state", "#e3f2fd"),
        (0.28, 0.35, 0.23, 0.30, "Heterogeneous graph\nserver nodes + task node\nrack + candidate edges", "#fff3e0"),
        (0.57, 0.35, 0.19, 0.30, "Hetero GAT encoder\n2 layers, 2 heads\n(PyTorch Geometric)", "#e8f5e9"),
        (0.82, 0.35, 0.16, 0.30, "Masked actor-critic\nPPO policy + value", "#f3e5f5"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(
            plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#37474f", lw=1.2)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)
    for x1, x2 in [(0.22, 0.28), (0.51, 0.57), (0.76, 0.82)]:
        ax.annotate(
            "",
            xy=(x2, 0.50),
            xytext=(x1, 0.50),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#37474f"),
        )
    # feedback arrow
    ax.annotate(
        "action: eligible server  or  defer (masked)",
        xy=(0.10, 0.35),
        xytext=(0.50, 0.12),
        ha="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", lw=1.4, color="#ad1457", connectionstyle="arc3,rad=-0.2"),
    )
    ax.annotate(
        "reward: SLA + wait + locality + energy penalty",
        xy=(0.88, 0.65),
        xytext=(0.48, 0.87),
        ha="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", lw=1.4, color="#ad1457", connectionstyle="arc3,rad=0.2"),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("GNN + PPO architecture for cloud task placement")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curves(results: Dict):
    methods = ["GNN+PPO", "MLP+PPO", "GNN-NoTopology+PPO"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method in methods:
        if method not in results["learned"]:
            continue
        histories = [r["history"] for r in results["learned"][method]["per_seed"]]
        if not histories or not histories[0]:
            continue
        steps = sorted({h["env_steps"] for hist in histories for h in hist})
        for ax, key, ylabel in [
            (axes[0], "sla_rate_mean", "SLA satisfaction rate (greedy eval)"),
            (axes[1], "episode_reward_mean", "Mean episode reward (greedy eval)"),
        ]:
            means, stds = [], []
            for step in steps:
                vals = []
                for hist in histories:
                    for h in hist:
                        if h["env_steps"] == step:
                            vals.append(h[key])
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else 0.0)
            ax.plot(
                steps,
                means,
                marker="o",
                ms=4,
                lw=1.8,
                color=COLORS[method],
                label=LABELS[method],
            )
            ax.fill_between(
                steps,
                np.array(means) - np.array(stds),
                np.array(means) + np.array(stds),
                color=COLORS[method],
                alpha=0.14,
            )
    # heuristic references on left axis
    for method, ls in [("BestFit", "--"), ("Random", ":")]:
        if method in results["heuristics"]:
            summary = results["heuristics"][method]["nominal"]
            axes[0].axhline(
                summary["sla_rate"]["mean"], color=COLORS[method], ls=ls, lw=1.3,
                label=f"{LABELS[method]} (full eval)",
            )
            axes[1].axhline(
                summary["episode_reward"]["mean"], color=COLORS[method], ls=ls, lw=1.3,
                label=f"{LABELS[method]} (full eval)",
            )
    axes[0].set_xlabel("Training environment steps")
    axes[0].set_ylabel("SLA rate")
    axes[0].set_title("SLA satisfaction during training")
    axes[0].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("Training environment steps")
    axes[1].set_ylabel("Episode reward")
    axes[1].set_title("Episode reward during training")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("Learning curves (mean ± std over 5 training seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "learning_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_main_comparison(results: Dict):
    methods = [
        "Random",
        "FirstFit",
        "BestFit",
        "GNN-BC",
        "MLP+PPO",
        "GNN-NoTopology+PPO",
        "GNN+PPO",
    ]
    panels = [
        ("sla_rate", "SLA satisfaction rate", None),
        ("episode_reward", "Mean episode reward", None),
        ("mean_response_time", "Mean response time (ticks)", None),
        ("p95_response_time", "P95 response time (ticks)", None),
        ("energy_proxy", "Energy proxy (per server)", None),
        ("same_rack_rate", "Same-rack placement rate", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (metric, title, _) in zip(axes.flatten(), panels):
        xs = np.arange(len(methods))
        vals = []
        errs = []
        for m in methods:
            mean, std = metric_value(get_summary(results, m, "nominal"), metric)
            vals.append(mean)
            errs.append(std)
        bars = ax.bar(
            xs,
            vals,
            yerr=errs,
            capsize=3,
            color=[COLORS[m] for m in methods],
            alpha=0.88,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS.get(m, m) for m in methods], rotation=35, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if metric == "sla_rate" or metric == "same_rack_rate":
            ax.set_ylim(0, 1.02)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + (0.015 if metric in ("sla_rate", "same_rack_rate") else 0.01 * max(1, np.nanmax(vals))),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    fig.suptitle("Nominal 6-server cluster: method comparison (mean ± std)", y=1.00)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "main_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(results: Dict):
    methods = ["GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]
    metrics = [
        ("sla_rate", "SLA rate"),
        ("episode_reward", "Episode reward"),
        ("mean_response_time", "Mean response time"),
        ("p95_response_time", "P95 response time"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (metric, title) in zip(axes, metrics):
        xs = np.arange(len(methods))
        vals = [metric_value(get_summary(results, m, "nominal"), metric)[0] for m in methods]
        errs = [metric_value(get_summary(results, m, "nominal"), metric)[1] for m in methods]
        ax.bar(xs, vals, yerr=errs, capsize=3, color=[COLORS[m] for m in methods], alpha=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS.get(m, m) for m in methods], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Ablation and non-GNN / non-RL baselines (nominal setting)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ablation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_unseen(results: Dict):
    methods = ["Random", "FirstFit", "BestFit", "GNN-BC", "GNN-NoTopology+PPO", "GNN+PPO"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    width = 0.18
    xs = np.arange(len(methods))
    for ax, metric, title in [
        (axes[0], "sla_rate", "SLA satisfaction rate"),
        (axes[1], "episode_reward", "Episode reward"),
    ]:
        for offset, setting, label, alpha in [
            (-width / 2, "nominal", "Seen 6-server", 0.55),
            (width / 2, "unseen_8", "Unseen 8-server (zero-shot)", 0.95),
        ]:
            vals, errs = [], []
            for m in methods:
                mean, std = metric_value(get_summary(results, m, setting), metric)
                vals.append(mean)
                errs.append(std)
            ax.bar(
                xs + offset,
                vals,
                width=width,
                yerr=errs,
                capsize=2,
                label=label,
                color=[COLORS[m] for m in methods],
                alpha=alpha,
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS.get(m, m) for m in methods], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        if metric == "sla_rate":
            ax.set_ylim(0, 1.05)
    fig.suptitle("Robustness: zero-shot generalization to an unseen 8-server cluster", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "robustness_unseen_size.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_stress(results: Dict):
    methods = ["Random", "FirstFit", "BestFit", "GNN-BC", "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    width = 0.18
    xs = np.arange(len(methods))
    for ax, metric, title in [
        (axes[0], "sla_rate", "SLA satisfaction rate (stress workload)"),
        (axes[1], "episode_reward", "Episode reward (stress workload)"),
    ]:
        for offset, setting, label, alpha in [
            (-width / 2, "nominal", "Nominal workload", 0.55),
            (width / 2, "stress", "Stress workload", 0.95),
        ]:
            vals, errs = [], []
            for m in methods:
                mean, std = metric_value(get_summary(results, m, setting), metric)
                vals.append(mean)
                errs.append(std)
            ax.bar(
                xs + offset,
                vals,
                width=width,
                yerr=errs,
                capsize=2,
                label=label,
                color=[COLORS[m] for m in methods],
                alpha=alpha,
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS.get(m, m) for m in methods], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        if metric == "sla_rate":
            ax.set_ylim(0, 1.05)
    fig.suptitle("Robustness: distribution shift to longer jobs / tighter deadlines", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "robustness_stress.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(results: Dict):
    methods = [
        "Random", "FirstFit", "BestFit", "GNN-BC",
        "MLP+PPO", "GNN-NoTopology+PPO", "GNN+PPO",
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for m in methods:
        summary = get_summary(results, m, "nominal")
        x, xerr = metric_value(summary, "mean_response_time")
        y, yerr = metric_value(summary, "sla_rate")
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr, fmt="o", ms=7,
            capsize=3, color=COLORS[m],
        )
        ax.annotate(
            LABELS.get(m, m), (x, y), textcoords="offset points",
            xytext=(6, 4), fontsize=8,
        )
    ax.set_xlabel("Mean response time (ticks) — lower is better")
    ax.set_ylabel("SLA satisfaction rate — higher is better")
    ax.set_title("Trade-off: response time vs SLA satisfaction (nominal)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "tradeoff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_PATH
    with open(results_path) as f:
        results = json.load(f)
    plot_cluster_topology()
    plot_architecture()
    plot_learning_curves(results)
    plot_main_comparison(results)
    plot_ablation(results)
    plot_robustness_unseen(results)
    plot_robustness_stress(results)
    plot_tradeoff(results)
    print(f"Plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
