"""Classical baselines for the cloud cluster allocation environment."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.environments.cloud_cluster_env import CloudClusterEnv


def _free_capacity(env: CloudClusterEnv):
    cpu_cap = np.array([c[0] for c in env.capacities], dtype=np.float64)
    mem_cap = np.array([c[1] for c in env.capacities], dtype=np.float64)
    return cpu_cap, mem_cap


def random_policy(env: CloudClusterEnv, obs: Dict, rng: np.random.Generator) -> int:
    """Uniformly choose a feasible server; defer only when none fits."""
    if obs["task_features"][0] < 0.5:
        return env.defer_action
    mask = obs["action_mask"][: env.num_servers]
    valid = np.where(mask)[0]
    if len(valid) == 0:
        return env.defer_action
    return int(rng.choice(valid))


def first_fit_policy(env: CloudClusterEnv, obs: Dict, rng: Optional[np.random.Generator] = None) -> int:
    """Choose the lowest-index feasible server."""
    if obs["task_features"][0] < 0.5:
        return env.defer_action
    valid = np.where(obs["action_mask"][: env.num_servers])[0]
    return int(valid[0]) if len(valid) else env.defer_action


def best_fit_policy(env: CloudClusterEnv, obs: Dict, rng: Optional[np.random.Generator] = None) -> int:
    """Classical best-fit heuristic: leave the smallest total remaining margin."""
    if obs["task_features"][0] < 0.5 or not env.queue:
        return env.defer_action
    valid = np.where(obs["action_mask"][: env.num_servers])[0]
    if len(valid) == 0:
        return env.defer_action
    task = env.queue[0]
    cpu_cap, mem_cap = _free_capacity(env)
    margins = []
    for s in valid:
        free_cpu_after = cpu_cap[s] - env.used_cpu[s] - task.cpu_req
        free_mem_after = mem_cap[s] - env.used_mem[s] - task.mem_req
        margins.append(free_cpu_after / cpu_cap[s] + free_mem_after / mem_cap[s])
    return int(valid[int(np.argmin(margins))])


def least_loaded_policy(env: CloudClusterEnv, obs: Dict, rng: Optional[np.random.Generator] = None) -> int:
    """Choose the feasible server with lowest post-placement utilization."""
    if obs["task_features"][0] < 0.5 or not env.queue:
        return env.defer_action
    valid = np.where(obs["action_mask"][: env.num_servers])[0]
    if len(valid) == 0:
        return env.defer_action
    task = env.queue[0]
    cpu_cap, mem_cap = _free_capacity(env)
    utils = []
    for s in valid:
        cpu_u = (env.used_cpu[s] + task.cpu_req) / cpu_cap[s]
        mem_u = (env.used_mem[s] + task.mem_req) / mem_cap[s]
        utils.append(max(cpu_u, mem_u))
    return int(valid[int(np.argmin(utils))])


def largest_free_policy(env: CloudClusterEnv, obs: Dict, rng: Optional[np.random.Generator] = None) -> int:
    """Choose the feasible server with the largest post-placement free margin."""
    if obs["task_features"][0] < 0.5 or not env.queue:
        return env.defer_action
    valid = np.where(obs["action_mask"][: env.num_servers])[0]
    if len(valid) == 0:
        return env.defer_action
    task = env.queue[0]
    cpu_cap, mem_cap = _free_capacity(env)
    margins = []
    for s in valid:
        free_cpu_after = cpu_cap[s] - env.used_cpu[s] - task.cpu_req
        free_mem_after = mem_cap[s] - env.used_mem[s] - task.mem_req
        margins.append(free_cpu_after / cpu_cap[s] + free_mem_after / mem_cap[s])
    return int(valid[int(np.argmax(margins))])


HEURISTICS = {
    "Random": random_policy,
    "FirstFit": first_fit_policy,
    "BestFit": best_fit_policy,
    "LeastLoaded": least_loaded_policy,
    "LargestFree": largest_free_policy,
}
