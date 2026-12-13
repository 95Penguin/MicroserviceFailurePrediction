"""Explicitly named author-model / RE2-panel adaptations, not paper-score replicas."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .author_imports import author_package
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


class ARTAuthor(nn.Module):
    def __init__(self, feature_dim, nodes, hidden, dropout):
        super().__init__()
        upstream = load_author_module(
            "art", "models/unified_representation/layers.py", patch=True
        )
        heads = 2 if nodes % 2 == 0 else 1
        self.model = upstream.AutoRegressor(
            nodes, heads, feature_dim, hidden, hidden, hidden, dropout, 1, 2, 1
        )

    def forward(self, x, graph):
        # All five observed minutes are used: first four predict observed t.
        # Its residual at t is a historical score for y(t+1), not a future residual.
        g = dgl_batch(graph)
        _, prediction = self.model(g, x[:, :-1])
        deviation = (prediction - x[:, -1]).square()
        severity = deviation.sum(dim=-1)
        top = severity.topk(min(3, severity.shape[1]), dim=1).indices
        system = deviation.gather(
            1, top[..., None].expand(-1, -1, deviation.shape[-1])
        ).sum(dim=1)
        root = F.cosine_similarity(deviation, system[:, None], dim=-1)
        return {
            "risk_score": system.sum(dim=-1),
            "root_logits": root,
            "reconstruction_loss": deviation.mean(),
            "telemetry_prediction": prediction,
        }


class AnoFusionAuthor(nn.Module):
    def __init__(self, data):
        super().__init__()
        from sklearn.metrics import mutual_info_score

        api = author_package(
            "anofusion", "model", "AnoFusion", ("GTblock", "GTlayer", "GATGRU", "GAT")
        )
        d = data.dataset
        # Author's six relation types: three within-modality and three between.
        f, n = len(d.feature_columns), len(d.services)
        order = [i for m in ("metric", "log", "trace") for i in data.groups[m]]
        self.order = order
        modalities = [
            m for m in range(3) for _ in data.groups[("metric", "log", "trace")[m]]
        ]
        relation = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5}
        matrices = np.zeros((n, f, f, 6), dtype=np.float32)
        for service in range(n):
            values = d.features[data.input_fit_indices, service][:, order]
            # Explicit training-only discretization avoids treating each continuous
            # reading as its own category in sklearn's discrete MI estimator.
            discrete = np.zeros_like(values, dtype=int)
            for j in range(f):
                bins = np.unique(np.quantile(values[:, j], np.linspace(0, 1, 9)))
                discrete[:, j] = np.searchsorted(bins[1:-1], values[:, j])
            for i in range(f):
                for j in range(f):
                    k = relation[tuple(sorted((modalities[i], modalities[j])))]
                    matrices[service, i, j, k] = mutual_info_score(
                        discrete[:, i], discrete[:, j]
                    )
        self.register_buffer("relations", torch.from_numpy(matrices))
        self.model = api.Net(f, 6, d.history - 1, 0.1)

    def forward(self, x):
        b, t, n, f = x.shape
        values = x[..., self.order].permute(0, 2, 3, 1).reshape(b * n, f, t)
        graph = self.relations[None].expand(b, -1, -1, -1, -1).reshape(b * n, f, f, 6)
        predicted = self.model(values[..., :-1].contiguous(), graph)
        loss = (predicted - values[..., -1]).square().mean(dim=-1).reshape(b, n)
        return {"loss": loss.mean(), "risk": loss.max(dim=1).values}
