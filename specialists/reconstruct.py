"""Train on four minutes to reconstruct observed minute five. Never read future features."""

import random
from types import SimpleNamespace

import numpy as np
import torch

from .minutes import healthy_inputs
from .neural import AnoFusionAuthor, ARTAuthor
from .source import configure


def prepare(meta, arrays, tr, normal_file, config):
    _, fit = healthy_inputs(normal_file, meta, tr)
    unique = {}
    for i in tr:
        row = meta["metadata"][i]
        for j in range(5):
            key = (row["case"], row["minute"] - 60 * (4 - j))
            unique[key] = arrays["X"][i, j]
    if not fit:
        raise ValueError("No fully observed normal training windows")
    data = SimpleNamespace(
        dataset=SimpleNamespace(
            features=torch.stack(list(unique.values())).numpy(),
            services=meta["services"],
            history=5,
            feature_columns=meta["feature_columns"],
        ),
        input_fit_indices=np.arange(len(unique)),
        groups=dict(zip(("metric", "log", "trace"), config["feature_groups"])),
    )
    return arrays["X"], arrays["G"], fit, data


def model_for(method, data):
    if method == "art":
        return ARTAuthor(19, len(data.dataset.services), 64, 0.1)
    if method == "anofusion":
        return AnoFusionAuthor(data)
    raise ValueError(method)


@torch.no_grad()
def infer(method, model, x, g, ix):
    model.eval()
    ps, qs = [], []
    for i in range(0, len(ix), 32):
        idx = ix[i : i + 32]
        if method == "art":
            out = model(x[idx], g[idx])
            ps.append(out["risk_score"].numpy())
            qs.append(out["root_logits"].numpy())
        else:
            ps.append(model(x[idx])["risk"].numpy())
    pred = {"p": np.concatenate(ps)}
    if qs:
        pred["q"] = np.concatenate(qs)
    assert all(np.isfinite(z).all() and len(z) == len(ix) for z in pred.values())
    return pred


def threshold(y, p):
    # Full validation score support, grouping ties, lowest cutoff on ties.
    vals = np.unique(p)
    tp = (p[y == 1, None] >= vals).sum(0)
    denom = y.sum() + (p[:, None] >= vals).sum(0)
    return float(vals[np.argmax(2 * tp / denom)])


def train(args, meta, arrays, tr, config, report):
    import dgl

    method, s, folder = args.model, args.seed, args.output
    configure(args.external)
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)
    dgl.seed(s)
    x, g, fit, data = prepare(
        meta, arrays, tr, args.data / f"{args.dataset}_outcomes.csv", config
    )
    epochs = 1 if args.smoke else config["training"]["epochs"]
    model = model_for(method, data)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    bs = 32 if method == "art" else 16
    generator = torch.Generator().manual_seed(s)
    loader = torch.utils.data.DataLoader(
        fit, batch_size=bs, shuffle=True, generator=generator
    )
    hist = []
    best = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        shuffled = list(fit)
        if method == "anofusion":
            random.shuffle(shuffled)
        batches = (
            loader
            if method == "art"
            else [shuffled[i : i + bs] for i in range(0, len(fit), bs)]
        )
        for ids in batches:
            opt.zero_grad()
            loss = (
                model(x[ids], g[ids])["reconstruction_loss"]
                if method == "art"
                else model(x[ids])["loss"]
            )
            if not torch.isfinite(loss):
                raise ValueError((method, args.dataset, ep, "nonfinite"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.extend([float(loss.detach())] * (len(ids) if method == "art" else 1))
        value = float(np.mean(losses))
        hist.append(value)
        if value < best:
            torch.save(model.state_dict(), folder / "best.pt")
            best = value
            epoch = ep
        print(f"epoch {ep} reconstruction loss {value:.6f}", flush=True)
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )

    report.update(
        selected=epoch,
        epochs=epochs,
        training_loss=hist,
        normal_windows=len(fit),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    return lambda ix: infer(method, model, x, g, ix)
