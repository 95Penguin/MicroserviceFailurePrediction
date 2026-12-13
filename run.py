"""Train a single model or baseline on one preprocessed deployment fold."""

import os

for key in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ.setdefault("DGLBACKEND", "pytorch")

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset

from baselines import NEURAL, SIMPLE, build, simple
from m3.metrics import evaluate

RECONSTRUCTION = ("art", "anofusion")
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def load_fold(directory, ds, fold):
    path = directory / f"{ds}_fold{fold}"
    meta = json.loads(path.with_suffix(".json").read_text())
    cache = path.with_suffix(".npz")
    if (
        meta["dataset"] != ds
        or meta["fold"] != fold
        or meta["feature_columns"] != CONFIG["columns"]
    ):
        raise ValueError("Mismatched fold or feature order")
    if hashlib.sha256(cache.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise ValueError("Fold checksum mismatch")
    with np.load(cache, allow_pickle=False) as z:
        data = {
            k: torch.from_numpy(z[k])
            for k in ["X", "E", "M", "G", "endpoints", "y", "roots"]
        }
    splits = [np.asarray(a, dtype=np.int64) for a in meta["splits"]]
    if not np.array_equal(np.sort(np.concatenate(splits)), np.arange(len(data["X"]))):
        raise ValueError("Splits do not partition the fold")
    cases = [{meta["metadata"][i]["case"] for i in ix} for ix in splits]
    if (
        len(splits) != 3
        or not all(cases)
        or sum(map(len, cases)) != len(set.union(*cases))
    ):
        raise ValueError("Empty or overlapping case partitions")
    return meta, data, splits


@torch.no_grad()
def predict(net, inputs, ix):
    x, e, m, ends = inputs
    net.eval()
    ps, qs = [], []
    for start in range(0, len(ix), 64):
        rows = ix[start : start + 64]
        out = net(x[rows], e[rows], m[rows], ends)
        ps.append(out["probability"].numpy())
        qs.append(out["node_scores"].numpy())
    return {"p": np.concatenate(ps), "q": np.concatenate(qs)}


def metrics(data, ix, scores, threshold=None):
    return evaluate(
        data["y"][ix].numpy(), data["roots"][ix].numpy(), threshold=threshold, **scores
    )


def fit(net, inputs, data, train, va, epochs, dest):
    cfg = CONFIG["training"]
    samples = TensorDataset(
        *(v[train] for v in (*inputs[:3], data["y"], data["roots"]))
    )
    loader = DataLoader(samples, batch_size=cfg["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        net.train()
        for x, e, m, y, r in loader:
            optimizer.zero_grad()
            out = net(x, e, m, inputs[-1])
            loss = cross_entropy(out["failure_logits"], y.long())
            ok = (y > 0) & (r >= 0)
            if "node_logits" in out and ok.any():
                loss = loss + cfg["root_weight"] * cross_entropy(
                    out["node_logits"][ok], r[ok]
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            optimizer.step()
        scores = predict(net, inputs, va)
        result = metrics(data, va, scores)
        history.append(result)
        if result["ap"] is None:
            raise ValueError("No validation positives")
        if result["ap"] > best:
            best = result["ap"]
            selected = epoch
            torch.save(net.state_dict(), dest / "best.pt")
        print(f"epoch {epoch} validation AP {result['ap']:.5f}", flush=True)
    net.load_state_dict(
        torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
    )
    return selected, history


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    meta, data, (tr, va, te) = load_fold(args.data, args.dataset, args.fold)
    if args.model in NEURAL:
        net, inputs = build(args.model, data, tr, CONFIG, args.external, args.fold)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    report = {
        "model": args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "fold": args.fold,
        "data_sha256": meta["npz_sha256"],
        "services": meta["services"],
    }
    if args.model in RECONSTRUCTION:
        from specialists.reconstruct import threshold, train

        get = train(args, meta, data, tr, CONFIG, report)
    elif args.model in SIMPLE:
        get = simple.fit(args.model, data, meta, tr, args.seed)
    else:
        epochs = 1 if args.smoke else CONFIG["training"]["epochs"]
        selected, history = fit(net, inputs, data, tr, va, epochs, dest)
        report.update(
            selected=selected,
            validation_history=history,
            epochs=epochs,
            parameters=sum(p.numel() for p in net.parameters()),
        )

        def get(ix):
            return predict(net, inputs, ix)

    validation = get(va)
    cutoff = (
        threshold(data["y"][va].numpy(), validation["p"])
        if args.model in RECONSTRUCTION
        else None
    )
    report["validation"] = metrics(data, va, validation, cutoff)
    np.savez_compressed(dest / "validation.npz", index=va, **validation)
    if args.test:
        scores_test = get(te)
        report["test"] = metrics(
            data, te, scores_test, report["validation"].get("threshold")
        )
        np.savez_compressed(dest / "test.npz", index=te, **scores_test)
    (dest / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: report[k] for k in ("validation", "test") if k in report}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=NEURAL + SIMPLE + RECONSTRUCTION)
    parser.add_argument("--dataset", choices=CONFIG["datasets"], required=True)
    parser.add_argument("--fold", type=int, choices=CONFIG["folds"], default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=Path("data/folds"))
    parser.add_argument("--external", type=Path, default=Path("external"))
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for this run"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="One training epoch, validation only"
    )
    mode.add_argument(
        "--test", action="store_true", help="Also score test after validation selection"
    )
    args = parser.parse_args()
    if args.smoke and args.model in SIMPLE:
        parser.error("Non-neural controls have no smoke epoch. Omit --smoke.")
    run(args)
