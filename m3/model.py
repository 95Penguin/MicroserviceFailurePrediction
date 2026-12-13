"""M3. Service states, directed call histories, role-aware updates and two readouts."""

import torch
from torch import nn

from .temporal import _TemporalAttentionBranch


class CallLayer(nn.Module):
    def __init__(self, hidden, edge_dim, dropout):
        super().__init__()
        self.message = nn.Linear(hidden + edge_dim, hidden)
        # Historical training first initialized the linear scorer in the base model.
        # It is replaced below before any forward pass to preserve the random stream.
        self.attention = nn.Linear(2 * hidden + edge_dim, 1)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def initialize_m3(self, width):
        self.attention = nn.Linear(self.attention.in_features, width)
        self.score = nn.Linear(width, 1, bias=False)
        self.mrole = nn.Parameter(torch.zeros(self.message.out_features))
        self.arole = nn.Parameter(torch.zeros(width))

    def forward(self, nodes, edge, present, endpoints):
        batch, n, _ = nodes.shape
        ids = torch.arange(n, device=nodes.device)
        caller, callee = endpoints.T
        # Both directions share the call history. Role denotes message source.
        source = torch.cat((caller, callee, ids))
        target = torch.cat((callee, caller, ids))
        signs = nodes.new_ones(len(caller))
        role = torch.cat((signs, -signs, nodes.new_zeros(n)))[None, :, None]
        evidence = torch.cat((edge, edge, edge.new_zeros(batch, n, edge.shape[-1])), 1)
        available = torch.cat((present, present, present.new_ones(batch, n)), 1).bool()
        src, dst = nodes[:, source], nodes[:, target]
        raw = self.attention(torch.cat((src, dst, evidence), -1)) + role * self.arole
        msg = self.message(torch.cat((src, evidence), -1)) + role * self.mrole
        scores = self.score(torch.tanh(raw)).squeeze(-1)
        valid = (target[None, :] == ids[:, None])[None, :, :] & available[:, None, :]
        logits = scores[:, None, :].expand(-1, n, -1).masked_fill(~valid, -torch.inf)
        update = torch.bmm(logits.softmax(-1), torch.relu(msg))
        return self.norm(nodes + self.dropout(update))


class M3(nn.Module):
    """Input shapes X[B,5,N,19], E[B,5,K,3], M[B,5,K], endpoints[K,2]."""

    def __init__(self, config):
        super().__init__()
        h, c, drop = config["service_hidden"], config["call_hidden"], config["dropout"]
        self.groups = tuple(tuple(g) for g in config["feature_groups"])
        self.branches = nn.ModuleList(
            _TemporalAttentionBranch(len(group), h, 2, drop) for group in self.groups
        )
        self.modality_gate = nn.Linear(h, 1)
        self.fusion = nn.Sequential(
            nn.Linear(h * 2, h), nn.ReLU(), nn.Dropout(drop), nn.LayerNorm(h)
        )
        self.pool = nn.Sequential(nn.Linear(h * 2, h), nn.ReLU(), nn.Dropout(drop))
        self.failure_head = nn.Linear(h, 2)
        self.root_head = nn.Sequential(
            nn.Linear(h * 3, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1)
        )
        self.call_encoder = nn.GRU(4, c, batch_first=True)
        self.call_norm = nn.LayerNorm(c)
        self.call_layers = nn.ModuleList(
            CallLayer(h, c, drop) for _ in range(config["layers"])
        )
        with torch.random.fork_rng(devices=[]):
            for layer in self.call_layers:
                layer.initialize_m3(config["attention_hidden"])

    def service_states(self, features):
        batch, steps, n, _ = features.shape
        flat = features.permute(0, 2, 1, 3).reshape(batch * n, steps, -1)
        states = torch.stack(
            [branch(flat[:, :, g]) for branch, g in zip(self.branches, self.groups)], 1
        )
        weights = self.modality_gate(states).squeeze(-1).softmax(1)
        weighted = (states * weights.unsqueeze(-1)).sum(1)
        return self.fusion(torch.cat((weighted, states.max(1).values), -1)).reshape(
            batch, n, -1
        )

    def call_states(self, calls, mask):
        batch, steps, k, _ = calls.shape
        if not k:
            return calls.new_zeros(batch, 0, self.call_encoder.hidden_size)
        valid = mask.unsqueeze(-1)
        seq = torch.cat((calls * valid, valid), -1).permute(0, 2, 1, 3)
        encoded, _ = self.call_encoder(seq.reshape(batch * k, steps, -1))
        return self.call_norm(encoded[:, -1]).reshape(batch, k, -1)

    def forward(self, features, calls, mask, endpoints):
        if features.ndim != 4 or features.shape[1] != 5 or features.shape[-1] != 19:
            raise ValueError("Expected five steps with 19 service features")
        if (
            calls.shape != (*features.shape[:2], len(endpoints), 3)
            or mask.shape != calls.shape[:-1]
        ):
            raise ValueError("Inconsistent call dimensions")
        if endpoints.shape != (len(endpoints), 2) or endpoints.dtype != torch.long:
            raise ValueError("Expected int64 caller and callee indices")
        if ((endpoints < 0) | (endpoints >= features.shape[2])).any():
            raise ValueError("Service index out of range")
        if not ((mask == 0) | (mask == 1)).all() or not torch.isfinite(calls).all():
            raise ValueError("Invalid observation mask or call features")
        nodes = self.service_states(features)
        edge = self.call_states(calls, mask)
        for layer in self.call_layers:
            nodes = layer(nodes, edge, mask[:, -1], endpoints)
        graph = self.pool(torch.cat((nodes.mean(1), nodes.max(1).values), -1))
        failure_logits = self.failure_head(graph)
        context = graph.unsqueeze(1).expand(-1, nodes.size(1), -1)
        logits = self.root_head(
            torch.cat((nodes, context, nodes * context), -1)
        ).squeeze(-1)
        p = failure_logits.softmax(-1)[:, 1]
        q = logits.softmax(-1)
        return {
            "failure_logits": failure_logits,
            "node_logits": logits,
            "node_scores": q,
            "node_embeddings": nodes,
            "probability": p,
            "joint_failure_root": p.unsqueeze(-1) * q,
        }
