"""Case-safe future-interval targets and train-only input preparation."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .panel import Re2WindowDataset

CALL_FEATURES = ("log_count", "log_mean_ms", "log_max_ms")


def outcomes(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (
                r["case_id"],
                int(datetime.fromisoformat(r["target_minute_utc"]).timestamp()),
            )
            if key in rows:
                raise ValueError("Duplicate outcome")
            rows[key] = r
    return rows


def target(table, case, observed_start, horizon):
    decision = observed_start + 60
    future = [table.get((case, decision + i * 60)) for i in range(horizon)]
    if any(r is None or r["entry_observed"] != "1" for r in future):
        return None
    positive = [r for r in future if r["failure_next_minute"] == "1"]
    events = sorted({r["event_id"] for r in positive})
    roots = sorted(
        {
            r["root_cause_service"]
            for r in positive
            if r["root_label_valid"] == "1" and r["root_cause_service"]
        }
    )
    root = (
        roots[0]
        if positive
        and len(roots) == 1
        and all(
            r["root_label_valid"] == "1" and r["root_cause_service"] for r in positive
        )
        else None
    )
    return {
        "failure_target": int(bool(positive)),
        "root": root,
        "roots": roots,
        "events": events,
        "decision_time": decision,
        "forecast_end_exclusive": decision + horizon * 60,
    }


def prepare(panel, cache, fold, horizon=1, variant="pooled"):
    if horizon not in (1, 3, 5) or variant not in ("fine", "pooled"):
        raise ValueError("Unsupported horizon or representation")
    d = Re2WindowDataset(panel, history=5, split_policy="deployment", split_fold=fold)
    table = outcomes(Path(panel) / "outcomes.csv")
    manifest = json.loads((Path(cache) / "manifest.json").read_text())
    index = {s: i for i, s in enumerate(d.services)}
    raw = []
    keys = set()
    for case in sorted(set(d.case_ids)):
        path = Path(cache) / (case + ".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["cases"][case]:
            raise ValueError("Call cache checksum mismatch")
        records = json.loads(path.read_text())
        if records["case"] != case:
            raise ValueError("Call cache case mismatch")
        pooled = defaultdict(lambda: [0, 0.0, 0.0])
        for minute, caller, callee, operation, count, total, p95, maximum in records[
            "rows"
        ]:
            if caller not in index or callee not in index:
                continue
            op = operation if variant == "fine" else ""
            key = (minute, caller, callee, op)
            value = pooled[key]
            value[0] += count
            value[1] += total
            value[2] = max(value[2], maximum)
        for (minute, caller, callee, op), (count, total, maximum) in pooled.items():
            key = (caller, callee, op)
            keys.add(key)
            raw.append(
                (
                    case,
                    minute,
                    key,
                    [math.log1p(count), math.log1p(total / count), math.log1p(maximum)],
                )
            )
    # Vocabulary is an indexing device, not learned operation-ID parameters.
    keys = sorted(keys)
    positions = {key: i for i, key in enumerate(keys)}
    by_minute = {
        (c, t): i for i, (c, t) in enumerate(zip(d.case_ids, d.timestamp_epochs))
    }
    e = np.zeros((len(d.timestamps), len(keys), len(CALL_FEATURES)), np.float32)
    m = np.zeros(e.shape[:2], np.float32)
    for case, minute, key, values in raw:
        i = by_minute.get((case, minute))
        if i is not None:
            e[i, positions[key]] = values
            m[i, positions[key]] = 1
    first = {}
    for c, t in zip(d.case_ids, d.timestamp_epochs):
        first.setdefault(c, t)
    ends = []
    metadata = []
    for end in d.sample_indices:
        case, t = d.case_ids[end], d.timestamp_epochs[end]
        if t < first[case] + 600:
            continue
        label = target(table, case, t, horizon)
        if label is None:
            continue
        if horizon == 1 and label["failure_target"] != int(d.failure_targets[end]):
            raise ValueError("H1 outcome alignment differs from original dataset")
        ends.append(end)
        metadata.append(dict(case=case, minute=t, **label))
    pos = {end: i for i, end in enumerate(ends)}
    splits = [[pos[end] for end in part if end in pos] for part in d.predefined_splits]
    if any(not part for part in splits):
        raise ValueError("Empty split")
    train_ends = [ends[i] for i in splits[0]]
    train_minutes = sorted({end - offset for end in train_ends for offset in range(5)})
    x = d.features.copy()
    mean = x[train_minutes].reshape(-1, x.shape[-1]).mean(0)
    scale = x[train_minutes].reshape(-1, x.shape[-1]).std(0)
    scale[scale < 1e-8] = 1
    original = x.copy()
    x = (x - mean) / scale
    binary = [
        i
        for i, name in enumerate(d.feature_columns)
        if name.startswith("observed_") or name == "log_observed"
    ]
    x[..., binary] = original[..., binary]
    observed = e[train_minutes][m[train_minutes] > 0]
    emean = observed.mean(0) if len(observed) else np.zeros(len(CALL_FEATURES))
    escale = observed.std(0) if len(observed) else np.ones(len(CALL_FEATURES))
    escale[escale < 1e-8] = 1
    e = ((e - emean) / escale) * m[..., None]
    histories = np.array([[end - i for i in range(4, -1, -1)] for end in ends])
    y = np.array([r["failure_target"] for r in metadata], np.float32)
    roots = np.array([index.get(r["root"], -1) for r in metadata], np.int64)
    return {
        "G": d.adjacency.numpy()[histories],
        "X": x[histories],
        "E": e[histories],
        "M": m[histories],
        "y": y,
        "roots": roots,
        "endpoints": np.array(
            [[index[a], index[b]] for a, b, _ in keys], np.int64
        ).reshape(-1, 2),
        "metadata": metadata,
        "splits": splits,
        "services": list(d.services),
        "keys": keys,
        "feature_columns": list(d.feature_columns),
        "split_report": d.split_report,
        "scaler": {
            "panel_mean": mean.tolist(),
            "panel_scale": scale.tolist(),
            "call_mean": emean.tolist(),
            "call_scale": escale.tolist(),
        },
    }
