"""Joint GCN-GRU and an adapter to the external LTFP hybrid model."""

import numpy as np
import torch
from torch import nn

from .source import load_author_module


def output(f, r):
    return {
        "failure_logits": f,
        "node_logits": r,
        "probability": f.softmax(-1)[:, 1],
        "node_scores": r.softmax(-1),
    }


class GCNGRU(nn.Module):
    """Per-minute two-layer GCN followed by shared GRU and M3-style supervised heads."""

    def __init__(self, h=64, d=0.1):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(19, h), nn.Linear(h, h)])
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(d)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.pool = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(d))
        self.risk = nn.Linear(h, 2)
        self.root = nn.Sequential(
            nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, 1)
        )

    def forward(self, x, g, m, ends):
        b, t, n, _ = x.shape
        a = g + torch.eye(n, device=x.device)
        d = a.sum(-1).clamp_min(1).rsqrt()
        a = d.unsqueeze(-1) * a * d.unsqueeze(-2)
        for layer in self.layers:
            x = self.drop(self.norm(layer(a @ x)).relu())
        h = self.gru(x.transpose(1, 2).reshape(b * n, t, -1))[0][:, -1].reshape(
            b, n, -1
        )
        context = self.pool(torch.cat([h.mean(1), h.amax(1)], -1))
        u = context[:, None].expand_as(h)
        return output(
            self.risk(context), self.root(torch.cat([h, u, h * u], -1)).squeeze(-1)
        )


def hybrid(x, g, tr):
    # LTFP run_ltfp_model.py, _window_activity_correlation and hybrid-max.
    # Here the train-only observed dependency union replaces an external topology manifest.
    dep = (g[tr].max((0, 1)) > 0).astype(np.float32)
    dep = np.maximum(dep, dep.T)
    np.fill_diagonal(dep, 0)
    features = x[tr].numpy().transpose(0, 2, 1, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs(np.corrcoef(np.abs(features).mean((2, 3)), rowvar=False))
    corr = np.nan_to_num(corr, nan=0, posinf=0, neginf=0).astype(np.float32)
    np.fill_diagonal(corr, 0)
    sparse = np.zeros_like(corr)
    for i, row in enumerate(corr):
        j = np.argsort(row)[-2:]
        sparse[i, j] = row[j]
    return dep, sparse


class Hybrid(nn.Module):
    def __init__(self, dep, corr, config, external):
        super().__init__()
        upstream = load_author_module("ltfp", external)
        groups = config["feature_groups"]
        self.order = [i for group in groups for i in group]
        self.register_buffer("adj", torch.from_numpy(np.maximum(dep, corr)))
        self.net = upstream.LTFPModel(
            upstream.LTFPConfig(
                input_dim=19,
                hidden_dim=64,
                n_fault_types=0,
                n_horizons=1,
                modality_dims=tuple(map(len, groups)),
                n_tcn_layers=3,
            )
        )

    def forward(self, x, e, m, ends):
        out = self.net(x[:, :, :, self.order].transpose(1, 2).contiguous(), self.adj)
        v = out["fault_logits"]
        return output(torch.cat([torch.zeros_like(v), v], 1), out["root_logits"])
