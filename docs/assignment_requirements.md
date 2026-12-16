# GNN + RL Assignment Requirements (Summary)

Source: `GNN_RL_Undergraduate_Project_Assignment.docx` — *Graph Neural Networks + Reinforcement Learning*, nine research-oriented project options.

## Selection rule

- Select **ONE** project only.
- Confirm the selected project with the instructor before beginning implementation.
- The instructor may limit the number of teams assigned to the same topic.

## Minimum technical and research requirements

### 1. Define the graph and decision process
- Specify what nodes and edges represent, and list all node, edge, and global features.
- Explain whether the graph is static, temporal, heterogeneous, weighted, directed, or dynamically changing.
- Define observation/state, action space, transition mechanism, reward, discount factor, and episode termination.
- State how invalid or infeasible actions are prevented or penalized.
- Explain whether the environment is a real simulator, trace-driven simulator, or synthetic environment.

### 2. Required experimental comparisons
- A simple heuristic or classical baseline appropriate to the selected problem.
- An RL baseline without a learned GNN encoder, where technically meaningful.
- A GNN-based non-RL baseline, where technically meaningful.
- The proposed GNN + RL approach.
- At least one ablation study that removes or replaces a key component.

### 3. Experimental quality
- Use train/validation/test separation where applicable; prevent leakage.
- Run multiple independent random seeds (recommended: at least 5 for stochastic RL experiments).
- Report mean and standard deviation or confidence intervals, not only the best run.
- Use consistent computational budgets and comparable hyperparameter tuning for baselines.
- Include at least one robustness or generalization experiment (e.g., unseen graph sizes, topology changes, noisy features, altered demand).
- Report runtime and computational requirements in addition to task performance.
- Do not fabricate, selectively omit, or alter experimental results.

## Required submissions

### A. Source code
- Complete, runnable project folder/repository.
- README with project title, team members, software requirements, installation steps, dataset links, exact run commands.
- Configuration files and documented hyperparameters.
- Data-preparation scripts (avoid restricted/very large raw data unless permitted).
- Training/evaluation scripts, baseline implementations, plotting scripts.
- Saved model checkpoints where feasible, random seeds, environment details.
- Statement identifying reused open-source code, libraries, pretrained models, or AI-assisted contributions.
- Reproducible from README for at least the principal experiment.

### B. Experimental results report (Microsoft Word `.docx`, 8–15 pages excluding refs/appendices)

Required structure:
1. Title page — project title, course, student/team names and IDs, instructor, submission date.
2. Abstract — problem, proposed method, dataset, principal quantitative results, conclusion.
3. Introduction and problem definition — motivation, application, objective, research questions, scope.
4. Related work — GNN, RL, and application literature with accurate citations.
5. Dataset and graph construction — source/version, license/terms, preprocessing, graph definition, features, splits, limitations.
6. Methodology — GNN architecture, RL algorithm, state, action, reward, transition, training procedure, pseudocode/diagram.
7. Experimental setup — baselines, hyperparameters, hardware/software, seeds, evaluation protocol, implementation details.
8. Results and analysis — quantitative tables, plots, baseline comparisons, ablation, robustness/generalization, interpretation.
9. Discussion and limitations — failure cases, threats to validity, computational cost, ethical/safety issues, limitations.
10. Conclusion and future work.
11. References and appendices.

### C. Final presentation (PowerPoint `.pptx`, 8–12 slides, ~8–10 min + questions)
- Project title, team members, problem addressed.
- Motivation and research question.
- Dataset and graph construction (show a graph example).
- Proposed GNN + RL architecture.
- State, action, reward, environment design.
- Experimental setup and baselines.
- Main quantitative results with readable charts/tables.
- Ablation, robustness, or generalization results.
- Limitations, conclusion, future work.
- Source-code/reproducibility information and references.

## Assessment rubric (100%)
| Criterion | Weight |
|---|---:|
| Problem formulation and graph/environment design | 15% |
| Technical implementation | 20% |
| Experimental design and baselines | 15% |
| Results, analysis, and research insight | 20% |
| Word report | 15% |
| Presentation and defense | 10% |
| Reproducibility and responsible research | 5% |

## Research integrity
- Do not describe a standard combination of an existing GNN and PPO/DQN as a novel method.
- State precisely what is new (representation, exploration mechanism, constraint handling, transfer strategy, or evaluation protocol).
- Use recent peer-reviewed literature and verify bibliographic details.
- Report negative and inconclusive results honestly.
- Respect dataset licenses, privacy, and domain safety constraints.

## Suggested software stack
PyTorch, PyTorch Geometric, Gymnasium, Stable-Baselines3, NetworkX, TensorBoard.
