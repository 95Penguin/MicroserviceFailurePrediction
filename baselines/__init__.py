"""Task adapters and controlled changes to the frozen model."""

import torch
from torch import nn

from m3.model import M3

from .graph import GCNGRU, Hybrid, hybrid, output
from .instantops import InstantOpsGNNGRU
from .tcn import ServiceTCN

NEURAL = (
    "m3",
    "instantops",
    "eadro",
    "ltfp",
    "service_tcn",
    "gcn_gru",
    "self_only",
    "m2",
    "shuffle",
    "m9",
    "m10",
)
SIMPLE = ("entry", "prior", "gbdt")


class Panel(nn.Module):
    def __init__(self, name, services, config, external):
        super().__init__()
        self.name = name
        dim = len(config["columns"])
        if name == "instantops":
            self.inner = InstantOpsGNNGRU(dim)
        elif name == "service_tcn":
            self.inner = ServiceTCN(dim)
        elif name == "eadro":
            from .eadro import EadroAuthor

            groups = dict(zip(("metric", "log", "trace"), config["feature_groups"]))
            self.inner = EadroAuthor(
                dim, groups, services, config["history_minutes"], 64, external
            )
            self.inner.trace_index = config["columns"].index("trace_duration_mean_ms")
        else:
            raise ValueError(name)

    def forward(self, x, g, mask, ends):
        result = self.inner(x, g)
        if self.name == "eadro":
            logit = result["failure_logit"]
            return output(
                torch.stack((torch.zeros_like(logit), logit), 1), result["root_logits"]
            )
        if self.name != "instantops":
            return output(result["failure_logits"], result["node_logits"])
        # Supervise only risk. Mask one service at a time at inference.
        logits = result["failure_logits"]
        p = logits.softmax(-1)[:, 1]
        scores = None
        if not self.training:
            drops = []
            for i in range(x.size(2)):
                altered = x.clone()
                altered[:, :, i] = 0
                prob = self.inner(altered, g)["failure_logits"].softmax(-1)[:, 1]
                drops.append(p - prob)
            scores = torch.stack(drops, dim=1)
        return {"failure_logits": logits, "probability": p, "node_scores": scores}


def build(name, data, train, config, external, fold=0):
    """Return the model and matching input tuple without mutating the fold."""
    x, e, m, ends = data["X"], data["E"], data["M"], data["endpoints"]
    if name in ("m3", "self_only", "m9", "m10", "shuffle", "m2"):
        net = M3(config)
        if name == "m2":
            for layer in net.call_layers:
                layer.mrole.requires_grad_(False)
                layer.arole.requires_grad_(False)
        elif name == "shuffle":
            from .permutation import permute_calls

            e = permute_calls(e, m, fold)
        elif name == "self_only":
            e, m, ends = e[:, :, :0], m[:, :, :0], ends[:0]
        elif name in ("m9", "m10"):
            e = e.clone()
            e[:, : -1 if name == "m9" else None] = 0
    elif name == "ltfp":
        dep, corr = hybrid(x, data["G"].numpy(), train)
        net = Hybrid(dep, corr, config, external)
    else:
        e = data["G"]
        net = (
            GCNGRU() if name == "gcn_gru" else Panel(name, x.shape[2], config, external)
        )
    return net, (x, e, m, ends)
