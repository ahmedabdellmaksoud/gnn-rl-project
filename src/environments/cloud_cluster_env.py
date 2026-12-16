"""Cloud cluster resource-allocation environment.

Project 6: Graph RL for Cloud Computing Resource Allocation.

The environment simulates a small heterogeneous cluster of servers connected by a
rack topology. One task arrives per time slot during an arrival phase. At each
decision step, the scheduler may place the head-of-queue task on any feasible
server, or defer the task for one time step. Tasks consume CPU and memory for a
fixed duration; tasks whose completion exceeds their deadline violate their SLA.

The observation is a heterogeneous graph snapshot:
  * server nodes: CPU/memory availability, load, recent utilization, capacity;
  * one task node: head-of-queue task requirements and urgency;
  * server-server edges: rack topology with bandwidth/latency features;
  * task-server edges: feasibility and resource-fit margins.

This is a synthetic / trace-inspired simulator. It does not replay raw Google or
Alibaba cluster traces; workload distributions are generated from configurable
parameters and all assumptions are documented in the project report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class CloudClusterConfig:
    """Configuration for the synthetic cloud cluster simulator."""

    num_servers: int = 6
    num_racks: int = 2
    num_arrivals: int = 50
    max_steps: int = 90
    max_queue: int = 10
    # workload multipliers used for robustness / distribution-shift experiments
    cpu_demand_scale: float = 1.0
    mem_demand_scale: float = 1.0
    duration_scale: float = 1.0
    deadline_slack_scale: float = 1.0
    # server capacities by type (CPU cores, memory GB)
    small_server: Tuple[int, int] = (8, 16)
    large_server: Tuple[int, int] = (16, 32)

    @property
    def max_cpu(self) -> int:
        return max(self.small_server[0], self.large_server[0])

    @property
    def max_mem(self) -> int:
        return max(self.small_server[1], self.large_server[1])

    @property
    def max_duration(self) -> int:
        return 10


@dataclass
class TaskSpec:
    """A task/job in the workload trace."""

    task_id: int
    arrival_time: int
    cpu_req: int
    mem_req: int
    duration: int
    deadline: int  # absolute completion deadline
    priority: float = 0.0
    preferred_rack: int = 0


@dataclass
class PlacedTask:
    """A running/completed task placed on a server."""

    task: TaskSpec
    server_id: int
    start_time: int
    finish_time: int


class CloudClusterEnv(gym.Env):
    """Custom Gymnasium environment for graph-based cloud resource allocation."""

    metadata = {"render_modes": []}

    # Observation feature dimensions (constants for all cluster sizes)
    SERVER_FEATURES = 9
    TASK_FEATURES = 8
    TASK_EDGE_FEATURES = 4
    SERVER_EDGE_FEATURES = 3

    def __init__(self, config: Optional[CloudClusterConfig] = None):
        super().__init__()
        self.config = config or CloudClusterConfig()
        if self.config.num_servers < 2:
            raise ValueError("num_servers must be at least 2")
        self.num_servers = self.config.num_servers
        self.defer_action = self.num_servers
        self.action_space = spaces.Discrete(self.num_servers + 1)

        # Heterogeneous feature dimensions
        f_s = self.SERVER_FEATURES
        f_t = self.TASK_FEATURES
        f_ts = self.TASK_EDGE_FEATURES
        f_ss = self.SERVER_EDGE_FEATURES

        self.observation_space = spaces.Dict(
            {
                "server_features": spaces.Box(
                    -np.inf, np.inf, shape=(self.num_servers, f_s), dtype=np.float32
                ),
                "task_features": spaces.Box(
                    -np.inf, np.inf, shape=(f_t,), dtype=np.float32
                ),
                "task_edge_features": spaces.Box(
                    -np.inf, np.inf, shape=(self.num_servers, f_ts), dtype=np.float32
                ),
                "action_mask": spaces.Box(
                    low=0, high=1, shape=(self.num_servers + 1,), dtype=np.bool_
                ),
                "server_edge_index": spaces.Box(
                    low=0,
                    high=self.num_servers - 1,
                    shape=(2, self._num_server_edges()),
                    dtype=np.int64,
                ),
                "server_edge_features": spaces.Box(
                    -np.inf,
                    np.inf,
                    shape=(self._num_server_edges(), f_ss),
                    dtype=np.float32,
                ),
            }
        )

        # Server capacities (heterogeneous: alternating small/large servers)
        self.capacities: List[Tuple[int, int]] = []
        for i in range(self.num_servers):
            if i % 2 == 0:
                self.capacities.append(self.config.small_server)
            else:
                self.capacities.append(self.config.large_server)
        self.server_types = np.array(
            [0 if cap == self.config.small_server else 1 for cap in self.capacities],
            dtype=np.float32,
        )

        # Static cluster topology
        self.rack_of_server = self._make_racks()
        self.server_edge_index, self.server_edge_features = self._build_topology()

        # Runtime state
        self.t = 0
        self.tasks: List[TaskSpec] = []
        self.queue: List[TaskSpec] = []
        self.running: List[List[PlacedTask]] = [[] for _ in range(self.num_servers)]
        self.used_cpu = np.zeros(self.num_servers, dtype=np.int32)
        self.used_mem = np.zeros(self.num_servers, dtype=np.int32)
        self.recent_util = np.zeros(self.num_servers, dtype=np.float32)
        self.completed_records: List[Dict] = []
        self.dropped_count = 0
        self.util_history: List[Tuple[np.ndarray, np.ndarray, float]] = []
        self.episode_reward = 0.0
        self._last_info: Dict = {}

    # ------------------------------------------------------------------ #
    # Topology
    # ------------------------------------------------------------------ #
    def _make_racks(self) -> np.ndarray:
        n = self.num_servers
        num_racks = max(1, self.config.num_racks)
        # Distribute servers across racks in contiguous groups
        rack = np.zeros(n, dtype=np.int32)
        for i in range(n):
            rack[i] = min(num_racks - 1, (i * num_racks) // n)
        return rack

    def _num_server_edges(self) -> int:
        rack = getattr(self, "rack_of_server", None)
        if rack is None:
            # Called from __init__ before attributes set: rebuild temporarily
            tmp = CloudClusterEnv._make_racks_static(self.config)
            return self._count_edges_static(tmp)
        return self._count_edges_static(rack)

    @staticmethod
    def _make_racks_static(config: CloudClusterConfig) -> np.ndarray:
        n = config.num_servers
        num_racks = max(1, config.num_racks)
        rack = np.zeros(n, dtype=np.int32)
        for i in range(n):
            rack[i] = min(num_racks - 1, (i * num_racks) // n)
        return rack

    @staticmethod
    def _count_edges_static(rack: np.ndarray) -> int:
        n = len(rack)
        undirected = set()
        for i in range(n):
            for j in range(i + 1, n):
                if rack[i] == rack[j]:
                    undirected.add((i, j))
        # connect racks in a ring between corresponding servers
        for i in range(n):
            j = i + 1
            if j < n and rack[i] != rack[j] and i % 2 == 0:
                undirected.add((i, j))
        # Ensure connectivity: connect each rack pair's boundary servers if needed
        if len(set(rack.tolist())) > 1:
            for r in range(int(rack.max())):
                indices_r = np.where(rack == r)[0]
                indices_next = np.where(rack == r + 1)[0]
                if len(indices_r) and len(indices_next):
                    undirected.add((int(indices_r[-1]), int(indices_next[0])))
        # return directed edge count (both directions)
        return 2 * len(undirected)

    def _build_topology(self) -> Tuple[np.ndarray, np.ndarray]:
        n = self.num_servers
        undirected: set[Tuple[int, int]] = set()
        for i in range(n):
            for j in range(i + 1, n):
                if self.rack_of_server[i] == self.rack_of_server[j]:
                    undirected.add((i, j))
        if len(set(self.rack_of_server.tolist())) > 1:
            for r in range(int(self.rack_of_server.max())):
                idx_r = np.where(self.rack_of_server == r)[0]
                idx_next = np.where(self.rack_of_server == r + 1)[0]
                if len(idx_r) and len(idx_next):
                    undirected.add((int(idx_r[-1]), int(idx_next[0])))
                    # extra cross-rack link between first servers for redundancy
                    undirected.add((int(idx_r[0]), int(idx_next[0])))
        edges = []
        edge_feats = []
        for i, j in sorted(undirected):
            for a, b in [(i, j), (j, i)]:
                same_rack = 1.0 if self.rack_of_server[a] == self.rack_of_server[b] else 0.0
                bandwidth = 1.0 if same_rack else 0.25
                latency = 0.2 if same_rack else 1.0
                edges.append((a, b))
                edge_feats.append((same_rack, bandwidth, latency))
        if edges:
            edge_index = np.array(edges, dtype=np.int64).T
            edge_features = np.array(edge_feats, dtype=np.float32)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_features = np.zeros((0, self.SERVER_EDGE_FEATURES), dtype=np.float32)
        return edge_index, edge_features

    # ------------------------------------------------------------------ #
    # Workload generation
    # ------------------------------------------------------------------ #
    def _generate_trace(self) -> List[TaskSpec]:
        rng = self.np_random
        cfg = self.config
        tasks: List[TaskSpec] = []
        for tid in range(cfg.num_arrivals):
            arrival = tid  # exactly one task arrives per time slot
            # Mixture of small, medium, large requests (cores)
            u = rng.random()
            if u < 0.45:
                cpu = int(rng.integers(1, 5))          # 1-4 cores
            elif u < 0.80:
                cpu = int(rng.integers(5, 9))          # 5-8 cores
            else:
                cpu = int(rng.integers(9, 13))         # 9-12 cores
            cpu = max(1, int(round(cpu * cfg.cpu_demand_scale)))
            # Ensure a task fits at least one server (large servers)
            cpu = min(cpu, cfg.large_server[0])

            mem = int(round(cpu * rng.uniform(1.5, 2.5)))
            mem = max(1, int(round(mem * cfg.mem_demand_scale)))
            mem = min(mem, cfg.large_server[1])

            duration = int(rng.integers(4, 11))  # 4-10 ticks
            duration = max(1, int(round(duration * cfg.duration_scale)))

            wait_tolerance = int(rng.integers(2, 7))  # deadline tolerance beyond duration
            wait_tolerance = max(1, int(round(wait_tolerance * cfg.deadline_slack_scale)))
            deadline = arrival + duration + wait_tolerance
            preferred_rack = int(rng.integers(0, max(1, self.config.num_racks)))

            tasks.append(
                TaskSpec(
                    task_id=tid,
                    arrival_time=arrival,
                    cpu_req=int(cpu),
                    mem_req=int(mem),
                    duration=int(duration),
                    deadline=int(deadline),
                    priority=float(rng.random()),
                    preferred_rack=preferred_rack,
                )
            )
        return tasks

    # ------------------------------------------------------------------ #
    # Resource helpers
    # ------------------------------------------------------------------ #
    def free_resources(self) -> Tuple[np.ndarray, np.ndarray]:
        cpu_cap = np.array([c[0] for c in self.capacities], dtype=np.int32)
        mem_cap = np.array([c[1] for c in self.capacities], dtype=np.int32)
        return cpu_cap - self.used_cpu, mem_cap - self.used_mem

    def _eligible_mask(self, task: Optional[TaskSpec]) -> np.ndarray:
        """Feasible servers; defer is allowed only when no server fits (or queue empty)."""
        mask = np.zeros(self.num_servers + 1, dtype=bool)
        if task is None:
            mask[self.defer_action] = True
            return mask
        free_cpu, free_mem = self.free_resources()
        server_mask = (free_cpu >= task.cpu_req) & (free_mem >= task.mem_req)
        mask[: self.num_servers] = server_mask
        # Work-conserving scheduler: if any feasible server exists, deferring is masked.
        mask[self.defer_action] = not bool(server_mask.any())
        return mask

    def _head_task(self) -> Optional[TaskSpec]:
        return self.queue[0] if self.queue else None

    def _server_features(self) -> np.ndarray:
        cpu_cap = np.array([c[0] for c in self.capacities], dtype=np.float32)
        mem_cap = np.array([c[1] for c in self.capacities], dtype=np.float32)
        cpu_used_frac = self.used_cpu.astype(np.float32) / cpu_cap
        mem_used_frac = self.used_mem.astype(np.float32) / mem_cap
        feats = np.zeros((self.num_servers, self.SERVER_FEATURES), dtype=np.float32)
        feats[:, 0] = 1.0 - cpu_used_frac
        feats[:, 1] = 1.0 - mem_used_frac
        feats[:, 2] = cpu_used_frac
        feats[:, 3] = mem_used_frac
        feats[:, 4] = np.array(
            [min(1.0, len(self.running[s]) / 6.0) for s in range(self.num_servers)],
            dtype=np.float32,
        )
        # Remaining work fraction (CPU-time of running jobs / capacity-time)
        max_dur = self.config.max_duration
        rem = np.zeros(self.num_servers, dtype=np.float32)
        for s in range(self.num_servers):
            work = sum(
                rt.task.cpu_req * max(0, rt.finish_time - self.t) for rt in self.running[s]
            )
            rem[s] = min(1.0, work / max(1.0, cpu_cap[s] * max_dur))
        feats[:, 5] = rem
        feats[:, 6] = self.recent_util
        feats[:, 7] = cpu_cap / self.config.max_cpu + 0.5 * (mem_cap / self.config.max_mem)
        max_rack = max(1, self.config.num_racks - 1)
        feats[:, 8] = self.rack_of_server.astype(np.float32) / max_rack
        return feats

    def _task_features(self) -> Tuple[np.ndarray, np.ndarray]:
        task = self._head_task()
        feats = np.zeros(self.TASK_FEATURES, dtype=np.float32)
        edge_feats = np.zeros(
            (self.num_servers, self.TASK_EDGE_FEATURES), dtype=np.float32
        )
        if task is None:
            return feats, edge_feats
        free_cpu, free_mem = self.free_resources()
        cpu_cap = np.array([c[0] for c in self.capacities], dtype=np.float32)
        mem_cap = np.array([c[1] for c in self.capacities], dtype=np.float32)
        wait = max(0, self.t - task.arrival_time)
        slack = task.deadline - (self.t + task.duration)
        feats[0] = 1.0  # task exists
        feats[1] = task.cpu_req / self.config.max_cpu
        feats[2] = task.mem_req / self.config.max_mem
        feats[3] = min(1.0, task.duration / self.config.max_duration)
        feats[4] = min(1.0, wait / 20.0)
        feats[5] = np.clip(slack / 15.0, -1.0, 1.0)
        feats[6] = min(1.0, len(self.queue) / max(1, self.config.max_queue))
        max_rack = max(1, self.config.num_racks - 1)
        feats[7] = task.preferred_rack / max_rack
        feasible = (free_cpu >= task.cpu_req) & (free_mem >= task.mem_req)
        edge_feats[:, 0] = feasible.astype(np.float32)
        edge_feats[:, 1] = np.clip(
            (free_cpu - task.cpu_req) / cpu_cap, 0.0, 1.0
        ).astype(np.float32)
        edge_feats[:, 2] = np.clip(
            (free_mem - task.mem_req) / mem_cap, 0.0, 1.0
        ).astype(np.float32)
        edge_feats[:, 3] = (
            self.rack_of_server == task.preferred_rack
        ).astype(np.float32)
        return feats, edge_feats

    def _get_obs(self) -> Dict[str, np.ndarray]:
        server_features = self._server_features()
        task_features, task_edge_features = self._task_features()
        action_mask = self._eligible_mask(self._head_task())
        return {
            "server_features": server_features,
            "task_features": task_features,
            "task_edge_features": task_edge_features,
            "action_mask": action_mask,
            "server_edge_index": self.server_edge_index.copy(),
            "server_edge_features": self.server_edge_features.copy(),
        }

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        super().reset(seed=seed)
        self.t = 0
        self.tasks = self._generate_trace()
        self.queue = []
        self.running = [[] for _ in range(self.num_servers)]
        self.used_cpu = np.zeros(self.num_servers, dtype=np.int32)
        self.used_mem = np.zeros(self.num_servers, dtype=np.int32)
        self.recent_util = np.zeros(self.num_servers, dtype=np.float32)
        self.completed_records = []
        self.dropped_count = 0
        self.util_history = []
        self.episode_reward = 0.0

        # Task arriving at t=0
        if self.tasks:
            self.queue.append(self.tasks[0])
        return self._get_obs(), {}

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict]:
        action = int(action)
        task = self._head_task()
        reward = 0.0
        info: Dict = {"invalid_action": False}

        if task is not None:
            if action == self.defer_action:
                free_cpu, free_mem = self.free_resources()
                any_fit = bool(
                    (
                        (free_cpu >= task.cpu_req) & (free_mem >= task.mem_req)
                    ).any()
                )
                if any_fit:
                    # Deferring is masked when a feasible server exists.
                    reward -= 5.0
                    info["invalid_action"] = True
                else:
                    # Forced wait: task stays queued and incurs a waiting penalty.
                    reward -= 0.5
            elif 0 <= action < self.num_servers:
                free_cpu, free_mem = self.free_resources()
                can_fit = (
                    free_cpu[action] >= task.cpu_req
                    and free_mem[action] >= task.mem_req
                )
                if can_fit:
                    # Place task
                    self.queue.pop(0)
                    finish_time = self.t + task.duration
                    placed = PlacedTask(
                        task=task,
                        server_id=action,
                        start_time=self.t,
                        finish_time=finish_time,
                    )
                    self.running[action].append(placed)
                    self.used_cpu[action] += task.cpu_req
                    self.used_mem[action] += task.mem_req
                    wait = max(0, self.t - task.arrival_time)
                    completion = finish_time
                    met_sla = completion <= task.deadline
                    same_rack = self.rack_of_server[action] == task.preferred_rack
                    sla_term = 1.0 if met_sla else -1.0
                    delay_penalty = 0.25 * min(wait, 20) / 10.0
                    locality_term = 0.2 if same_rack else -0.2
                    reward += sla_term - delay_penalty + locality_term
                    info.update(
                        {
                            "placed": True,
                            "met_sla": bool(met_sla),
                            "wait": wait,
                            "completion": completion,
                            "same_rack": bool(same_rack),
                        }
                    )
                else:
                    # Should be masked by policies; penalize invalid attempt.
                    reward -= 5.0
                    info["invalid_action"] = True
            else:
                reward -= 5.0
                info["invalid_action"] = True
        else:
            # No pending task: the defer/no-op action is the only valid action.
            if action != self.defer_action:
                reward -= 5.0
                info["invalid_action"] = True

        # Energy proxy over the interval [t, t+1) after this step's placement.
        cpu_cap = np.array([c[0] for c in self.capacities], dtype=np.float32)
        mem_cap = np.array([c[1] for c in self.capacities], dtype=np.float32)
        cpu_util = self.used_cpu.astype(np.float32) / cpu_cap
        mem_util = self.used_mem.astype(np.float32) / mem_cap
        util = np.maximum(cpu_util, mem_util)
        power_per_server = 0.35 + 0.65 * util
        mean_power = float(power_per_server.mean())
        self.util_history.append((cpu_util.copy(), mem_util.copy(), mean_power))
        reward -= 0.05 * mean_power

        # Advance time by one slot.
        self.t += 1
        next_t = self.t

        # Complete running tasks
        for s in range(self.num_servers):
            remaining: List[PlacedTask] = []
            for rt in self.running[s]:
                if rt.finish_time <= next_t:
                    self.used_cpu[s] -= rt.task.cpu_req
                    self.used_mem[s] -= rt.task.mem_req
                    wait = max(0, rt.start_time - rt.task.arrival_time)
                    completion = rt.finish_time
                    met_sla = completion <= rt.task.deadline
                    self.completed_records.append(
                        {
                            "task_id": rt.task.task_id,
                            "server_id": rt.server_id,
                            "arrival_time": rt.task.arrival_time,
                            "start_time": rt.start_time,
                            "completion_time": completion,
                            "wait_time": wait,
                            "response_time": completion - rt.task.arrival_time,
                            "met_sla": bool(met_sla),
                            "same_rack": bool(
                                self.rack_of_server[rt.server_id]
                                == rt.task.preferred_rack
                            ),
                        }
                    )
                else:
                    remaining.append(rt)
            self.running[s] = remaining

        # Update recent utilization EMA (temporal feature)
        self.recent_util = (0.9 * self.recent_util + 0.1 * cpu_util).astype(np.float32)

        # Next arrival (one task per slot during arrival phase)
        if next_t < self.config.num_arrivals:
            new_task = self.tasks[next_t]
            if len(self.queue) < self.config.max_queue:
                self.queue.append(new_task)
            else:
                self.dropped_count += 1
                reward -= 2.0
                info["dropped"] = 1

        # Terminal conditions
        total_running = sum(len(r) for r in self.running)
        terminated = (
            self.t >= self.config.num_arrivals
            and len(self.queue) == 0
            and total_running == 0
        )
        truncated = (not terminated) and (self.t >= self.config.max_steps)

        self.episode_reward += reward
        if terminated or truncated:
            metrics = self._compute_metrics()
            info["metrics"] = metrics
            info["episode_reward"] = float(self.episode_reward)
            self._last_info = info
        obs = self._get_obs()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _compute_metrics(self) -> Dict:
        total_tasks = len(self.tasks)
        completed = self.completed_records
        n_completed = len(completed)
        satisfied = sum(1 for r in completed if r["met_sla"])
        response_times = [r["response_time"] for r in completed]
        wait_times = [r["wait_time"] for r in completed]

        if response_times:
            mean_response = float(np.mean(response_times))
            p95_response = float(np.percentile(response_times, 95))
            max_response = float(np.max(response_times))
        else:
            mean_response = float("nan")
            p95_response = float("nan")
            max_response = float("nan")

        if self.util_history:
            cpu_utils = np.stack([h[0] for h in self.util_history])
            mem_utils = np.stack([h[1] for h in self.util_history])
            powers = np.array([h[2] for h in self.util_history])
            mean_cpu_util = float(cpu_utils.mean())
            mean_mem_util = float(mem_utils.mean())
            energy_proxy = float(powers.mean())
        else:
            mean_cpu_util = mean_mem_util = energy_proxy = 0.0

        completion_times = [r["completion_time"] for r in completed]
        makespan = float(max(completion_times)) if completion_times else float(self.t)
        same_rack_count = sum(1 for r in completed if r["same_rack"])

        return {
            "total_tasks": total_tasks,
            "completed_tasks": n_completed,
            "sla_satisfied": satisfied,
            "sla_rate": satisfied / max(1, total_tasks),
            "completion_rate": n_completed / max(1, total_tasks),
            "same_rack_rate": same_rack_count / max(1, n_completed),
            "drop_rate": self.dropped_count / max(1, total_tasks),
            "mean_response_time": mean_response,
            "p95_response_time": p95_response,
            "max_response_time": max_response,
            "mean_wait_time": float(np.mean(wait_times)) if wait_times else 0.0,
            "mean_cpu_utilization": mean_cpu_util,
            "mean_mem_utilization": mean_mem_util,
            "energy_proxy": energy_proxy,
            "makespan": makespan,
            "episode_steps": self.t,
            "dropped_tasks": self.dropped_count,
            "episode_reward": float(self.episode_reward),
        }
