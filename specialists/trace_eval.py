"""Rank candidate services on positive windows using completed spans before the decision."""

import argparse
import io
import json
import math
import zipfile
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from run import load_fold

from .minutes import healthy_inputs
from .source import configure
from .trace import MicroRankAuthor, TraceRCAAuthor


def table(archive, case):
    with zipfile.ZipFile(archive) as z:
        files = {
            "_".join(name.split("/")[:-1]): name
            for name in z.namelist()
            if name.endswith("/traces.csv") and len(name.split("/")) == 4
        }
        with z.open(files[case]) as stream:
            a = pd.read_csv(
                stream,
                usecols=[
                    "traceID",
                    "spanID",
                    "parentSpanID",
                    "serviceName",
                    "operationName",
                    "startTime",
                    "duration",
                    "statusCode",
                ],
                dtype=str,
                keep_default_na=False,
            )
    a.columns = [
        {
            "traceID": "trace",
            "spanID": "span",
            "parentSpanID": "parent",
            "serviceName": "service",
            "operationName": "operation",
        }.get(c, c)
        for c in a.columns
    ]
    a["service"] = a["service"].replace({"frontend": "frontendservice"})
    a["start"] = pd.to_numeric(a.pop("startTime"), errors="coerce") / 1e6
    duration = pd.to_numeric(a.pop("duration"), errors="coerce") / 1e6
    a["available"] = a.start + duration
    a["latency"] = duration * 1000
    a["error"] = a.pop("statusCode").str.startswith("5")
    return (
        a.loc[np.isfinite(a.available) & (duration >= 0)]
        .sort_values("available", kind="stable")
        .reset_index(drop=True)
    )


def reference(archive, training_minutes):
    """Merge operation moments from healthy minutes in training cases only."""
    total = {}
    for case, mins in sorted(training_minutes.items()):
        a = table(archive, case)
        a = a.loc[(a.available // 60 * 60).isin(mins)].drop_duplicates(
            ["trace", "span"], keep="last"
        )
        for key, v in a.groupby(["service", "operation"]).latency:
            x = v.to_numpy(dtype=float)
            n, mean, m2 = len(x), float(x.mean()), float(np.sum((x - x.mean()) ** 2))
            count, mu, s = total.get(key, (0, 0.0, 0.0))
            delta = mean - mu
            total[key] = (
                count + n,
                mu + delta * n / (count + n),
                s + m2 + delta**2 * count * n / (count + n),
            )
    return {
        key: (mu, max(0.1, math.sqrt(s / n)))
        for key, (n, mu, s) in total.items()
        if n >= 2
    }


def scores(a, stats, models):
    spans = a.to_dict("records")
    by_id = {(s["trace"], s["span"]): s for s in spans}
    values = []
    for s in spans:
        parent = by_id.get((s["trace"], s["parent"]))
        stat = stats.get((s["service"], s["operation"]))
        flag = bool(stat and abs(s["latency"] - stat[0]) > 3 * stat[1]) or s["error"]
        values.append(
            (
                s["trace"],
                parent["service"] if parent else s["service"],
                s["service"],
                flag,
                s["latency"],
            )
        )
    inv = pd.DataFrame(
        values, columns=["trace_id", "source", "target", "predict", "latency"]
    )
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return [models[0](inv), models[1](spans, inv)]


def rank_metrics(q, available, roots):
    if len(roots) == 0:
        raise ValueError("No positive windows with a valid root")
    ranks = (q >= q[np.arange(len(roots)), roots, None]).sum(1).astype(float)
    ranks[~available] = np.inf
    return {
        "root_n": len(roots),
        "coverage": float(available.mean()),
        "mrr": float((1 / ranks).mean()),
        **{f"hit{k}": float((ranks <= k).mean()) for k in [1, 3, 5]},
    }


def main(args):
    configure(args.external)
    ds, f = args.dataset, args.fold
    meta, arrays, (tr, va, te) = load_fold(args.data, ds, f)
    train, _ = healthy_inputs(args.data / f"{ds}_outcomes.csv", meta, tr)
    services = meta["services"]
    names = ["tracerca", "microrank"]
    models = TraceRCAAuthor(services), MicroRankAuthor(services)
    args.output.mkdir(exist_ok=False, parents=True)
    stats = reference(args.archive, train)
    (args.output / "reference.json").write_text(
        json.dumps([[*key, *value] for key, value in sorted(stats.items())])
    )
    y, root = arrays["y"].numpy(), arrays["roots"].numpy()
    blocks = {"validation": va}
    if args.test:
        blocks["test"] = te
    reports = {
        m: {
            "dataset": ds,
            "model": m,
            "fold": f,
            "seed": "fixed",
            "data_sha256": meta["npz_sha256"],
            "services": services,
        }
        for m in names
    }
    for part, ix in blocks.items():
        valid = ix[(y[ix] > 0) & (root[ix] >= 0)]
        groups = defaultdict(list)
        for j, i in enumerate(valid):
            row = meta["metadata"][i]
            groups[row["case"]].append((j, row["decision_time"]))
        q = np.zeros((2, len(valid), len(services)))
        available = np.zeros((2, len(valid)), dtype=bool)
        for case, windows in groups.items():
            raw = table(args.archive, case)
            for j, cut in windows:
                a = raw.loc[(raw.available >= cut - 300) & (raw.available < cut)]
                for k, v in enumerate(scores(a, stats, models)):
                    if v is not None:
                        if v.shape != (len(services),) or not np.isfinite(v).all():
                            raise ValueError("Invalid service scores")
                        q[k, j] = v
                        available[k, j] = True
            print(part, case, len(windows), flush=True)
        for k, m in enumerate(names):
            out = args.output / m
            out.mkdir(exist_ok=True)
            np.savez_compressed(
                out / (part + ".npz"), index=valid, q=q[k], available=available[k]
            )
            reports[m][part] = rank_metrics(q[k], available[k], root[valid])
    for m, record in reports.items():
        (args.output / m / "metrics.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--dataset", choices=["ob", "tt"], required=True)
    p.add_argument("--fold", type=int, choices=range(5), default=0)
    p.add_argument("--data", type=Path, default=Path("data/folds"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--external", type=Path, default=Path("external"))
    p.add_argument("--test", action="store_true")
    main(p.parse_args())
