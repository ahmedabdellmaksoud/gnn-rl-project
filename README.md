# GNN + Reinforcement Learning Course Project

**Status:** Repository scaffold created — project option not selected yet.

This repository is for the **Graph Neural Networks + Reinforcement Learning** undergraduate course project. It is kept separate from the Smart Dice RL project.

> **Next step:** Review [`docs/project_options.md`](docs/project_options.md), choose **one** of the nine project options, and confirm it with the instructor before implementation.

## Assignment snapshot

- **Task:** Choose exactly **one** of the nine research-oriented GNN + RL project options.
- **Core idea:** Define a meaningful graph representation and sequential decision problem, implement a GNN-based RL solution, compare against fair baselines, run controlled experiments, and explain what the results demonstrate.
- **Required deliverables:**
  1. Executable source code + README + saved checkpoints/results
  2. Experimental results report in **Microsoft Word (.docx)**, recommended **8–15 pages**
  3. Final presentation in **PowerPoint (.pptx)**, recommended **8–12 slides**
- **Required experiments:**
  - A simple heuristic or classical baseline
  - An RL baseline without a learned GNN encoder (where meaningful)
  - A GNN-based non-RL baseline (where meaningful)
  - The proposed GNN + RL approach
  - At least one ablation study
  - Recommended **≥ 5 independent random seeds**, mean ± std or confidence intervals
  - At least one robustness/generalization experiment
  - Runtime/compute reporting

Full requirements and rubric summary: [`docs/assignment_requirements.md`](docs/assignment_requirements.md)

## Scaffold structure

```text
gnn-rl-project/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── assignment_requirements.md   # Assignment requirements + rubric summary
│   ├── project_options.md           # Summary/comparison of the 9 project options
│   └── proposal_template.md         # Fill after selecting an option
├── src/
│   ├── environments/                # Custom Gymnasium graph environments
│   ├── models/                      # GNN encoders (GCN/GAT/GraphSAGE/etc.)
│   ├── agents/                      # RL algorithms / training loops
│   └── utils/                       # Graph construction, metrics, helpers
├── configs/                         # Experiment configs / hyperparameters
├── scripts/                         # Train, evaluate, plot, reproduce scripts
├── notebooks/                       # Exploratory analysis (optional)
├── tests/                           # Unit/smoke tests
├── results/                         # Metrics, plots, checkpoints (gitignored where appropriate)
└── reports/                         # Word report and presentation deliverables
```

## Setup (once environment is ready)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Suggested software stack from the assignment: PyTorch, PyTorch Geometric, Gymnasium, Stable-Baselines3, NetworkX, TensorBoard, plus NumPy/pandas/matplotlib/seaborn and python-docx/python-pptx for deliverables.

## Current status

- [x] Repository scaffold created
- [ ] Project option selected
- [ ] Instructor confirmation
- [ ] Graph + environment design documented
- [ ] Baseline implementations
- [ ] GNN + RL implementation
- [ ] Ablation + robustness experiments
- [ ] ≥ 5-seed experiments
- [ ] Word report
- [ ] Presentation
- [ ] Final submission
