# Project Proposal

## 1. Selected project
- **Project number and title:** Project 6 — Graph RL for Cloud Computing Resource Allocation
- **Team members / IDs:** _To be filled in by the student / team before submission._
- **Instructor confirmation date:** _Pending instructor confirmation (implementation prepared in advance)._

## 2. Research problem and objective
- **Problem statement:** A cloud cluster scheduler must assign each arriving task to a feasible heterogeneous server (or wait when no server has enough free CPU/memory) so that response times, SLA deadlines, energy use, and rack-locality preferences are jointly optimized. Because servers are linked by a rack topology and tasks interact with every server through candidate placement edges, the decision state is naturally a heterogeneous graph whose size changes when the cluster grows.
- **Research questions:**
  1. Does a heterogeneous graph attention encoder with masked PPO learn a task-placement policy that matches or outperforms classical placement heuristics (FirstFit, BestFit, LeastLoaded) and strong heuristics such as BestFit?
  2. How much does the learned graph representation contribute compared with a flat MLP policy over the same features (RL without GNN), and with a GNN behavior-cloning policy that imitates BestFit without RL?
  3. Does removing server–server rack-topology edges (ablation) hurt performance?
  4. Does the GNN + PPO policy trained on a 6-server cluster transfer zero-shot to an unseen 8-server cluster and to a stressed workload with longer jobs and tighter deadlines?
- **Scope and exclusions:** Synthetic trace-inspired simulator rather than replay of raw Google/Alibaba traces; small clusters (6–8 servers, 2 racks) so that many seeds and ablations fit on CPU; no live cloud deployment or real-time production latency claims. Rack locality is modeled as a soft preference encoded in reward and features, not a hard network-bandwidth constraint.

## 3. Graph representation
- **Nodes:** Server nodes (`M` per graph) and one task node representing the head-of-queue task.
- **Edges:**
  - `server -> server` rack-topology edges (`connects`, bidirectional, with same-rack / bandwidth / latency features).
  - `task -> server` candidate-placement edges (`can_place`) with feasibility and resource-fit features.
  - `server -> task` reverse edges (`can_place_rev`) so the task representation aggregates server context.
- **Node features:**
  - Server (9): free CPU fraction, free memory fraction, used CPU fraction, used memory fraction, running-task count (normalized), remaining-work fraction, recent CPU-utilization EMA, normalized capacity composite, normalized rack id.
  - Task (8): task-present flag, requested CPU fraction, requested memory fraction, duration, waiting time, deadline slack, queue occupancy fraction, preferred rack.
- **Edge features:**
  - Server–server (3): same-rack indicator, relative bandwidth, relative latency.
  - Task–server (4): feasibility indicator, post-placement CPU margin, post-placement memory margin, preferred-rack match.
- **Global features:** Queue occupancy is in the task node; cluster-wide context enters through graph aggregation and through the task node's server-averaged embedding in the actor/value heads. No separate global node is used.
- **Static / temporal / heterogeneous / dynamic:** Heterogeneous and dynamic. The topology and server capacities are static during an episode; server node features and the task node/edges change every step. The graph is weighted through edge features and effectively directed (bidirectional server edges plus forward/reverse task edges).

## 4. RL environment
- **Observation / state:** The graph snapshot described above plus a boolean action mask of length `M + 1` (servers plus the defer action).
- **Action space:** Discrete `M + 1`: assign the head-of-queue task to server `0..M-1`, or defer (index `M`). Defer is only unmasked when the queue is empty or no server can currently fit the task.
- **Transition mechanism:** Accepting a task starts it immediately on the chosen server for a fixed duration, consuming CPU and memory. Each step advances time by one tick, ends finished jobs, and appends the next arrival (one arrival per slot for the first `num_arrivals` slots; overflow beyond `max_queue` is dropped with a penalty). Deferring keeps the task at the head of the queue and a forced wait occurs when nothing fits.
- **Reward function:** Per placement `+1` if the task completes before its deadline else `-1` (SLA term), `-0.25 * min(wait, 20) / 10` wait penalty, `+0.2` if placed in the preferred rack else `-0.2`, `-0.05 * mean_power` energy proxy per server (idle baseline 0.35 plus 0.65 × max(CPU, memory) utilization), `-0.5` for a forced defer, `-2.0` per dropped task, and `-5.0` for masked/invalid actions (which masked policies never take).
- **Discount factor:** `gamma = 0.99`, GAE lambda `0.95`.
- **Termination / truncation:** Terminated when all arrivals have happened, the queue is empty, and no tasks are running; truncated at `max_steps = 90`.
- **Invalid/infeasible action handling:** Feasibility and work-conservation are enforced with an action mask applied to policy logits during both sampling and evaluation; invalid actions are additionally penalized in the environment as a safety net.
- **Environment type (real, trace-driven, synthetic):** Synthetic, trace-inspired simulator with configurable seed, server count, rack count, workload mixture, and distribution-shift multipliers. Workload statistics are loosely motivated by cloud-cluster trace heterogeneity but no raw trace records are replayed.

## 5. Proposed GNN + RL method
- **GNN encoder:** Two-layer heterogeneous graph attention network (`HeteroConv` with `GATConv` per relation, 2 attention heads, hidden dimension 64, LayerNorm + ELU) implemented in PyTorch Geometric. Server embeddings are pooled pairwise with the task embedding to score each server action; a global head scores defer and the value.
- **RL algorithm:** Proximal Policy Optimization (clipped surrogate, GAE, 4–8 epochs per rollout, minibatches, gradient clipping) with action masking. Actor and critic share the GNN encoder.
- **Training procedure:** 5 independent seeds; 24,576 environment steps per seed, rollout length 2,048, learning rate `1e-4`, gamma `0.99`, clip `0.2`, entropy bonus `0.01`, hidden 64, 2 layers, 2 heads. Evaluation is greedy on 40 fixed nominal test episodes; validation during training uses 5 separate seeds; robustness uses 20 episodes each on held-out stress and unseen 8-server configurations.
- **Novelty / contribution claim:** This is a standard combination of a heterogeneous GAT encoder with PPO; we do **not** claim a new RL algorithm. The contribution is (i) a heterogeneous dynamic graph formulation of cloud placement with rack topology, task–server candidate edges, and rack-locality edge features; (ii) a constraint-safe masked PPO formulation that is invariant to cluster size; and (iii) a controlled empirical study separating graph representation, topology edges, RL training, and size/stress generalization.

## 6. Datasets / simulator
- **Source and license/terms:** Self-contained Python/Gymnasium simulator written for this project (MIT-style course use); no external dataset download, so no third-party data license restrictions. Synthetic generation is seeded.
- **Preprocessing:** None required; workloads are generated on reset from a seed with fixed distribution parameters.
- **Splits and leakage prevention:** Training episodes use disjoint seed ranges derived from the training seed; nominal test uses fixed seeds `90000..90039`, validation during training uses `90000..90004` for progress logging only and final reported test uses all 40 seeds; robustness uses `90000..90019` on separate environment configurations (stress multipliers and 8 servers). Expert demonstrations for GNN-BC use training-seed episodes distinct from all evaluation seeds.

## 7. Baselines and ablations
- **Classical / heuristic baseline:** Random feasible, FirstFit, BestFit (min remaining combined margin), LeastLoaded (min post-placement max utilization), LargestFree.
- **RL baseline without GNN:** MLP + PPO over the same flattened server, task, and candidate-edge features (fixed 6-server input), trained with the same PPO budget and seeds.
- **GNN-based non-RL baseline:** GNN behavior cloning (supervised cross-entropy to BestFit expert actions on 50 training episodes, 15 epochs) evaluated greedily with the same GNN architecture and action masking.
- **Proposed GNN + RL:** Heterogeneous GAT actor-critic trained with masked PPO (GNN+PPO).
- **Ablation(s):** GNN-NoTopology + PPO: identical architecture and training budget with all server–server rack topology edges removed, isolating the value of topology message passing.

## 8. Evaluation plan
- **Metrics:** SLA satisfaction rate (primary), mean episode reward, completion and drop rates, mean/P95/max response time, mean wait time, mean CPU/memory utilization, energy proxy, makespan, same-rack placement rate, inference latency per decision, training wall-clock time and parameter counts.
- **Seeds (≥5):** 5 independent training seeds for every learned method; per-seed evaluation on the same fixed 40-episode nominal test set, reported as mean ± std across seeds.
- **Robustness / generalization experiment:** (a) unseen cluster size: 8 servers / 2 racks zero-shot (GNN variants only; the MLP baseline has a fixed input dimension and is marked N/A); (b) workload distribution shift: `duration_scale=1.25`, `deadline_slack_scale=0.85` on 6 servers, 20 episodes; heuristics and learned policies are evaluated on the same shifted seeds.
- **Runtime/compute reporting:** CPU-only training time per seed for each method, inference milliseconds per decision (greedy), parameter counts, and hardware/software versions.

## 9. Risks and mitigation
- **Risk 1:** PPO on a small graph environment is sample-sensitive across seeds. Mitigation: identical budgets across methods, ≥5 seeds, mean ± std, and evaluation on fixed held-out seeds plus robustness settings.
- **Risk 2:** The MLP baseline is not size-general; comparing it zero-shot on 8 servers would be invalid. Mitigation: report MLP only on nominal 6-server and stress settings and state this limitation explicitly.
- **Risk 3:** Simulator assumptions may limit external validity. Mitigation: document workload distribution, reward weights, and topology assumptions; avoid claiming real-trace performance.

## 10. Deliverables checklist
- [x] Source code + README
- [x] Configs + trace generation + training/eval/plot scripts
- [x] Saved checkpoints/results (`results/models`, `results/experiment_results.json`, `results/plots`)
- [ ] Word report (8–15 pages) — generated in `reports/`
- [ ] PowerPoint (8–12 slides) — generated in `reports/`
- [ ] Instructor confirmation of selected project
