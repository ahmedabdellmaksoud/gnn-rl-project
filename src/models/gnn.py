"""Graph neural network and baseline policy/value networks.

The proposed model is a heterogeneous graph attention encoder implemented with
PyTorch Geometric (``HeteroConv`` + ``GATConv``). Server nodes exchange messages
over the cluster rack topology, and the pending task node interacts with all
servers through candidate-placement edges carrying resource-fit features.

The non-GNN baseline replaces the graph encoder with a flat MLP over all server,
task and candidate-placement features, with no topology message passing.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, HeteroConv


def build_hetero_batch(
    server_features: torch.Tensor,
    task_features: torch.Tensor,
    task_edge_features: torch.Tensor,
    server_edge_index: torch.Tensor,
    server_edge_features: torch.Tensor,
    use_topology: bool = True,
) -> HeteroData:
    """Build a block-diagonal batched HeteroData graph from stacked features.

    Args:
        server_features: (B, M, F_s)
        task_features: (B, F_t)
        task_edge_features: (B, M, F_ts)
        server_edge_index: (2, E) static cluster topology, indices in [0, M)
        server_edge_features: (E, F_ss)
        use_topology: if False, omit server-server topology edges (ablation)
    """
    B, M, _ = server_features.shape
    device = server_features.device

    data = HeteroData()
    data["server"].x = server_features.reshape(B * M, -1)
    data["task"].x = task_features.reshape(B, -1)

    # Task -> server candidate edges (M edges per graph)
    base_servers = torch.arange(M, device=device)
    task_src = torch.arange(B, device=device).repeat_interleave(M)
    # For each graph b: destinations are b*M + 0, ..., b*M + M-1
    offsets = torch.arange(B, device=device).repeat_interleave(M) * M
    candidate_servers = base_servers.repeat(B) + offsets
    data["task", "can_place", "server"].edge_index = torch.stack(
        [task_src, candidate_servers], dim=0
    )
    data["task", "can_place", "server"].edge_attr = task_edge_features.reshape(
        B * M, -1
    )

    # Reverse server -> task edges
    data["server", "can_place_rev", "task"].edge_index = torch.stack(
        [candidate_servers, task_src], dim=0
    )
    data["server", "can_place_rev", "task"].edge_attr = task_edge_features.reshape(
        B * M, -1
    )

    if use_topology and server_edge_index.numel() > 0:
        E = server_edge_index.shape[1]
        # Block-diagonal replicate of the cluster topology
        edge_indices = []
        edge_attrs = []
        for b in range(B):
            edge_indices.append(server_edge_index + b * M)
            edge_attrs.append(server_edge_features)
        data["server", "connects", "server"].edge_index = torch.cat(
            edge_indices, dim=1
        )
        data["server", "connects", "server"].edge_attr = torch.cat(edge_attrs, dim=0)

    return data


class HeteroGNNEncoder(nn.Module):
    """Heterogeneous GAT encoder over server-server and task-server relations."""

    def __init__(
        self,
        server_feat_dim: int,
        task_feat_dim: int,
        task_edge_dim: int,
        server_edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        use_topology: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_topology = use_topology
        self.server_in = nn.Linear(server_feat_dim, hidden_dim)
        self.task_in = nn.Linear(task_feat_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.server_norms = nn.ModuleList()
        self.task_norms = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {
                ("task", "can_place", "server"): GATConv(
                    hidden_dim,
                    hidden_dim,
                    heads=num_heads,
                    concat=False,
                    edge_dim=task_edge_dim,
                    add_self_loops=False,
                ),
                ("server", "can_place_rev", "task"): GATConv(
                    hidden_dim,
                    hidden_dim,
                    heads=num_heads,
                    concat=False,
                    edge_dim=task_edge_dim,
                    add_self_loops=False,
                ),
            }
            if use_topology and server_edge_dim > 0:
                conv_dict[("server", "connects", "server")] = GATConv(
                    hidden_dim,
                    hidden_dim,
                    heads=num_heads,
                    concat=False,
                    edge_dim=server_edge_dim,
                    add_self_loops=False,
                )
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))
            self.server_norms.append(nn.LayerNorm(hidden_dim))
            self.task_norms.append(nn.LayerNorm(hidden_dim))

    def forward(
        self,
        server_features: torch.Tensor,
        task_features: torch.Tensor,
        task_edge_features: torch.Tensor,
        server_edge_index: torch.Tensor,
        server_edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = server_features.shape
        data = build_hetero_batch(
            server_features,
            task_features,
            task_edge_features,
            server_edge_index,
            server_edge_features,
            use_topology=self.use_topology,
        )
        h = {
            "server": self.server_in(data["server"].x),
            "task": self.task_in(data["task"].x),
        }
        for conv, s_norm, t_norm in zip(self.convs, self.server_norms, self.task_norms):
            h_new = conv(h, data.edge_index_dict, data.edge_attr_dict)
            h = {
                "server": s_norm(h_new["server"]),
                "task": t_norm(h_new["task"]),
            }
            h = {
                "server": F.elu(h["server"]),
                "task": F.elu(h["task"]),
            }
        return h["server"].reshape(B, M, self.hidden_dim), h["task"]


class GNNActorCritic(nn.Module):
    """Heterogeneous GNN actor-critic with masked server/defer actions."""

    def __init__(
        self,
        server_feat_dim: int,
        task_feat_dim: int,
        task_edge_dim: int,
        server_edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        head_hidden: int = 64,
        use_topology: bool = True,
    ):
        super().__init__()
        self.encoder = HeteroGNNEncoder(
            server_feat_dim,
            task_feat_dim,
            task_edge_dim,
            server_edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            use_topology=use_topology,
        )
        self.policy_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, 1),
        )
        self.defer_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, 1),
        )

    def forward(
        self,
        server_features: torch.Tensor,
        task_features: torch.Tensor,
        task_edge_features: torch.Tensor,
        server_edge_index: torch.Tensor,
        server_edge_features: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_server, h_task = self.encoder(
            server_features,
            task_features,
            task_edge_features,
            server_edge_index,
            server_edge_features,
        )
        B, M, H = h_server.shape
        h_task_exp = h_task.unsqueeze(1).expand(B, M, H)
        pair = torch.cat([h_server, h_task_exp], dim=-1)
        server_logits = self.policy_head(pair).squeeze(-1)  # (B, M)
        h_server_mean = h_server.mean(dim=1)
        global_feat = torch.cat([h_task, h_server_mean], dim=-1)
        defer_logit = self.defer_head(global_feat)  # (B, 1)
        logits = torch.cat([server_logits, defer_logit], dim=1)  # (B, M+1)
        value = self.value_head(global_feat).squeeze(-1)  # (B,)
        if action_mask is not None:
            mask = action_mask.bool()
            logits = logits.masked_fill(~mask, -1e9)
        return logits, value


class MLPActorCritic(nn.Module):
    """Non-GNN RL baseline: flat MLP over server/task features, no topology."""

    def __init__(
        self,
        server_feat_dim: int,
        task_feat_dim: int,
        task_edge_dim: int,
        num_servers: int,
        hidden_dim: int = 128,
        head_hidden: int = 64,
    ):
        super().__init__()
        self.num_servers = num_servers
        input_dim = (
            num_servers * server_feat_dim
            + task_feat_dim
            + num_servers * task_edge_dim
        )
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_servers + 1)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        server_features: torch.Tensor,
        task_features: torch.Tensor,
        task_edge_features: torch.Tensor,
        server_edge_index: Optional[torch.Tensor] = None,
        server_edge_features: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = server_features.shape[0]
        flat = torch.cat(
            [
                server_features.reshape(B, -1),
                task_features.reshape(B, -1),
                task_edge_features.reshape(B, -1),
            ],
            dim=-1,
        )
        h = self.trunk(flat)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        if action_mask is not None:
            mask = action_mask.bool()
            logits = logits.masked_fill(~mask, -1e9)
        return logits, value
