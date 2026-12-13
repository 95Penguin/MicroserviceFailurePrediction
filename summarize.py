"""Macro means for complete deployment folds, grouped by model and system."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def summarize(folder, partition):
    cfg = json.loads(Path(__file__).with_name("config.json").read_text())
    groups = defaultdict(dict)
    checksums = {}
    for path in sorted(folder.rglob("metrics.json")):
        record = json.loads(path.read_text())
        if (
            partition not in record
            or record.get("epochs", cfg["training"]["epochs"])
            != cfg["training"]["epochs"]
        ):
            continue
        ds, model = record["dataset"], record["model"]
        fold, seed = record["fold"], record["seed"]
        key = (ds, fold)
        if checksums.setdefault(key, record["data_sha256"]) != record["data_sha256"]:
            raise ValueError(f"Mixed data archives for {key}")
        rows = groups[ds, model]
        if (seed, fold) in rows:
            raise ValueError(f"Duplicate experiment at {path}")
        rows[seed, fold] = record[partition]
    if not groups:
        raise ValueError("No full runs for the selected partition")
    for (ds, model), rows in sorted(groups.items()):
        seeds = sorted({s for s, _ in rows})
        if set(rows) != {(s, f) for s in seeds for f in cfg["folds"]}:
            raise ValueError(f"Incomplete five-fold group for {ds}/{model}")
        metrics = [
            "ap",
            "precision",
            "recall",
            "f1",
            "fpr",
            "mrr",
            "hit1",
            "hit3",
            "hit5",
            "alarm_root1",
            "alarm_root3",
        ]
        yield dict(
            dataset=ds,
            model=model,
            seeds=",".join(map(str, seeds)),
            split=partition,
            **{
                k: statistics.mean(r[k] for r in rows.values())
                if all(r.get(k) is not None for r in rows.values())
                else None
                for k in metrics
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    rows = list(summarize(args.folder, args.split))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
