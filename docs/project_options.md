# GNN + RL Project Options — Selection Guide

> Pick **one** option, then confirm with the instructor. Difficulty/effort estimates below are rough planning aids, not official requirements.

## Quick comparison

| # | Project | Suggested GNN | Suggested RL | Typical data/simulator | Difficulty | Notes |
|---|---|---|---|---|---|---|
| 1 | Dynamic Vehicle Routing with Graph RL & Uncertainty Estimation | GraphSAGE / GAT / temporal GNN | PPO / actor–critic | VRP benchmarks, NYC TLC; must build simulator | Medium–High | Strong application; simulator + uncertainty add scope. |
| 2 | Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling | Heterogeneous GNN / disjunctive-graph encoder | PPO (masked) / DQN | Job-shop benchmarks, OR-Library | Medium | Clear constraints/masking; good baselines (FIFO, SPT, critical ratio). |
| 3 | Multi-Objective Graph Partitioning Using GNN + RL | GraphSAGE / GAT / Graph Transformer | PPO / DQN | Network Repository, SNAP | Medium | Clean graph task; compare greedy/classical partitioning; multi-objective analysis. |
| 4 | Resilient Smart Grid Management Using Graph RL | GNN / temporal GNN | Constrained PPO / safe RL | PGLib-OPF, MATPOWER | High | Domain/safety complexity; simulation only. |
| 5 | Graph RL for EV Charging Station Allocation | Heterogeneous GNN | PPO / multi-agent RL | NREL, NYC TLC / synthetic demand | Medium–High | Heterogeneous graph + fairness; dataset caveats. |
| 6 | Graph RL for Cloud Computing Resource Allocation | Heterogeneous GNN | PPO / DQN | Google/Alibaba cluster traces | Medium | Trace-driven simulator; clear scheduling metrics. |
| 7 | Continual Graph RL for Evolving Networks | Temporal GNN / graph encoder | PPO / DQN + replay/regularization/parameter isolation | SNAP, OGB, or controlled evolving simulator | Medium–High | Needs explicit task sequence + forgetting/retention evaluation; strong research angle. |
| 8 | Graph RL for Adaptive Cybersecurity Defense | Temporal GNN | Constrained/risk-sensitive PPO/DQN | CIC datasets + toy isolated simulator | High | Strict defensive/isolated scope; higher domain and ethical constraints. |
| 9 | Fairness-Aware Sequential Recommendation Using Graph RL | LightGCN / heterogeneous GNN | PPO / sequential policy | MovieLens, Amazon Reviews | Medium | Offline evaluation; fairness metrics; user simulator/split design. |

## Most manageable starting points

1. **Project 3 — Graph Partitioning:** small graphs, clear graph representation, strong classical baselines (greedy/spectral/partitioning heuristics), easy to evaluate cut/balance trade-offs and ablations.
2. **Project 2 — Job-Shop Scheduling:** clear scheduling environment, action masking, standard dispatching-rule baselines; medium complexity and good experimental structure.
3. **Project 6 — Cloud Resource Allocation:** trace-driven simulator with clear metrics (response time, utilization, SLA violations); synthetic server setup is straightforward.
4. **Project 7 — Continual Graph RL:** natural research fit if you want an evolving-environment story, but continual-learning protocol (task sequence, retention/forgetting, replay/regularization baselines) adds extra experimental work.

## Recommended decision checklist

Before committing, check:
- [ ] Is the dataset/license available and usable without restricted access?
- [ ] Can the environment be simulated deterministically and evaluated fairly across ≥5 seeds?
- [ ] Are there clear classical/heuristic baselines and a meaningful non-GNN RL baseline?
- [ ] Can you define a meaningful GNN non-RL baseline or justify a surrogate?
- [ ] Is there an obvious ablation component to remove/replace?
- [ ] Is a robustness/generalization experiment natural (unseen graph size, topology change, noisy features, demand change)?
- [ ] Does the full experiment run within your available compute/time?
- [ ] Is the selected option confirmed with the instructor?
