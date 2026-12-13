"""Post-hoc decomposition of positive test windows. All thresholds remain frozen."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from preprocessing.windows import outcomes
from run import load_fold


def event_starts(table):
    """Read the complete adjudication timeline, including minutes outside evaluated folds."""
    first = {}
    for (case, minute), r in table.items():
        if r["failure_next_minute"] != "1":
            continue
        if not r["event_id"]:
            raise ValueError("Positive minute without event identifier")
        key = (case, r["event_id"])
        first[key] = min(first.get(key, minute), minute)
    return first


def split_positive(meta, ix, y, root, p, q, threshold, first):
    """Separate alert misses from ranking errors on the same labeled positives."""
    ok = (y == 1) & (root >= 0)
    if (
        p.shape != y.shape
        or q.shape != (len(ix), len(meta["services"]))
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid risk or service scores")
    start = []
    for i in ix[ok]:
        row = meta["metadata"][i]
        (event,) = row["events"]
        onset = first[row["case"], event]
        if onset > row["decision_time"]:
            raise ValueError("Positive target before event start")
        start.append(row["decision_time"] == onset)
    start = np.asarray(start, dtype=bool)
    rank = (q[ok] >= q[ok, root[ok]][:, None]).sum(1)
    alarm = p[ok] >= threshold
    top = rank == 1
    for phase, subset in [
        ("first", start),
        ("continuing", ~start),
        ("all", np.ones_like(start)),
    ]:

        def rate(values, subset=subset):
            return float(values[subset].mean()) if subset.any() else None

        yield {
            "phase": phase,
            "n": int(subset.sum()),
            "recall": rate(alarm),
            "hit1": rate(top),
            "alarm_root1": rate(alarm & top),
            "miss_correct": rate(~alarm & top),
            "alert_wrong": rate(alarm & ~top),
            "miss_wrong": rate(~alarm & ~top),
        }


def records(folder, data):
    seen = set()
    for path in sorted(folder.rglob("metrics.json")):
        info = json.loads(path.read_text())
        if "test" not in info or "alarm_root1" not in info["test"]:
            continue
        ds, f, seed, model = [info[k] for k in ("dataset", "fold", "seed", "model")]
        key = ds, f, seed, model
        if key in seen:
            raise ValueError(f"Duplicate run {path}")
        seen.add(key)
        meta, t, (_, _, ix) = load_fold(data, ds, f)
        if meta["npz_sha256"] != info["data_sha256"]:
            raise ValueError("Test data mismatch")
        first = event_starts(outcomes(data / f"{ds}_outcomes.csv"))
        with np.load(path.with_name("test.npz"), allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores["index"], ix)
            for r in split_positive(
                meta,
                ix,
                t["y"][ix].numpy(),
                t["roots"][ix].numpy(),
                scores["p"],
                scores["q"],
                info["validation"]["threshold"],
                first,
            ):
                if r["phase"] == "all":
                    np.testing.assert_allclose(
                        info["test"]["alarm_root1"], r["alarm_root1"]
                    )
                yield dict(dataset=ds, model=model, fold=f, seed=seed, **r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/folds"))
    args = parser.parse_args()
    rows = list(records(args.folder, args.data))
    if not rows:
        parser.error("Expected at least one joint test run")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
