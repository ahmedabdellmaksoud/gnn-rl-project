# Graph RL for Cloud Computing Resource Allocation

**Project status:** Completed — Project 6 selected and implemented.

This repository contains the implementation, experiments, and deliverables for the **Graph Neural Networks + Reinforcement Learning** undergraduate course project.

## Project Overview

- **Selected Option:** Project 6 — Graph RL for Cloud Computing Resource Allocation.
- **Task:** Assign arriving heterogeneous tasks to servers in a cluster with a rack-based topology.
- **Approach:** Heterogeneous Graph Attention Network (HetGAT) encoder paired with a Masked PPO policy.
- **Key Results:** Achieved **0.771 SLA satisfaction rate**, outperforming the BestFit heuristic (0.768) and showing strong zero-shot generalization to larger clusters.

## Deliverables

All required deliverables are present in the repository:
- **Source Code:** Located in `src/` (environments, models, agents).
- **Final Report:** [`reports/Project6_GNN_RL_Cloud_Report.docx`](reports/Project6_GNN_RL_Cloud_Report.docx) (Word) and [`reports/REPORT.md`](reports/REPORT.md) (Markdown).
- **Presentation:** [`reports/Project6_GNN_RL_Cloud_Presentation.pptx`](reports/Project6_GNN_RL_Cloud_Presentation.pptx) (PowerPoint).
- **Trained Models:** 20 checkpoints stored in `results/models/` (GNN+PPO, MLP+PPO, GNN-BC, etc.).
- **Experimental Results:** [`results/experiment_results.json`](results/experiment_results.json) and plots in [`results/plots/`](results/plots/).

## Repository Structure

```text
gnn-rl-project/
├── src/
│   ├── environments/       # Cloud cluster simulator (Gymnasium)
│   ├── models/             # HetGAT and baseline neural architectures
│   └── agents/             # Masked PPO, Behavior Cloning, and Heuristics
├── scripts/                # Training, evaluation, and plotting scripts
├── configs/                # Experiment hyperparameters (6 servers, 5 seeds)
├── reports/                # Final Word report and PPT presentation
├── results/                # JSON metrics, PNG plots, and .pt checkpoints
└── tests/                  # Pytest unit tests for env and models
```

## Setup and Reproduction

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Experiments:**
   To reproduce the full suite of 20 training runs and evaluations:
   ```bash
   python scripts/run_experiments.py --config configs/default.json
   ```
3. **Generate Plots:**
   ```bash
   python scripts/make_plots.py
   ```

## Experimental Summary

We compared the GNN-based RL approach against multiple baselines across 5 independent seeds:
1. **Heuristics:** BestFit, FirstFit, LeastLoaded, etc.
2. **MLP+PPO:** RL without the graph structure (fixed-size input).
3. **GNN-BC:** Imitation learning (Behavior Cloning) from the BestFit expert.
4. **Ablation:** GNN without server-server rack topology edges.

The results demonstrate that the graph encoder provides superior generalization and handles cluster size changes that cause fixed-size MLP models to fail.

---
**Current Status (Completed):**
- [x] Repository scaffold created
- [x] Project option selected (Project 6)
- [x] Instructor confirmation (Pending official submission)
- [x] Graph + environment design documented
- [x] Baseline implementations (Heuristics, MLP, BC)
- [x] GNN + RL implementation
- [x] Ablation + robustness experiments
- [x] ≥ 5-seed experiments
- [x] Word report
- [x] Presentation
- [x] Final submission
