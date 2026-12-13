"""Explicitly named author-model / RE2-panel adaptations, not paper-score replicas."""

from __future__ import annotations

import torch
from torch import nn

from .source import load_author_module


def dgl_batch(adjacency):
    import dgl

    graphs = []
    if adjacency.ndim == 4:
        adjacency = adjacency[:, -1]
    for a in adjacency:
        a = a > 0
        a = a | torch.eye(a.shape[0], device=a.device, dtype=torch.bool)
        i, j = a.nonzero(as_tuple=True)
        # Existing common graph is symmetric. No inferred causal direction.
        graphs.append(dgl.graph((i, j), num_nodes=a.shape[0], device=a.device))
    return dgl.batch(graphs)


class EadroAuthor(nn.Module):
    def __init__(self, feature_dim, groups, nodes, history, hidden, external):
        super().__init__()
        upstream = load_author_module("eadro", external)
        self.metric_indices = groups["metric"]
        self.log_indices = groups["log"]
        # The original TraceModel expects one latency channel. The other input
        # features remain available to methods whose author encoders accept them.
        self.trace_index = None
        self.model = upstream.MainModel(
            len(self.log_indices),
            len(self.metric_indices),
            nodes,
            "cpu",
            log_dim=16,
            fuse_dim=128,
            metric_hiddens=[hidden],
            metric_kernel_sizes=[2],
            trace_hiddens=[hidden],
            trace_kernel_sizes=[2],
            graph_hiddens=[hidden],
            attn_head=4,
            detect_hiddens=[hidden],
            locate_hiddens=[hidden],
            self_attn=True,
            chunk_lenth=history,
        )

    def forward(self, x, graph):
        b, t, n, f = x.shape
        g = dgl_batch(graph)
        per_node = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        g.ndata["metrics"] = per_node[..., self.metric_indices]
        g.ndata["logs"] = per_node[..., self.log_indices].mean(dim=1)
        g.ndata["traces"] = per_node[..., self.trace_index : self.trace_index + 1]
        z = self.model.encoder(g)
        # Author MainModel.forward has misspelled attributes and constructs
        # detection labels from root labels. Call its actual registered heads:
        # the project has independent business and root-valid labels.
        detect = self.model.detecter(z)
        return {
            "failure_logit": detect[:, 1] - detect[:, 0],
            "root_logits": self.model.localizer(z),
        }
