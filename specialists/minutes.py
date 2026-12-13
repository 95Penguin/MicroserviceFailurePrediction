"""Limit normal reference data to observed input minutes of training windows."""

import csv
from collections import defaultdict
from datetime import datetime


def healthy_inputs(path, meta, training):
    used = defaultdict(set)
    with path.open(encoding="utf-8-sig") as handle:
        normal = {
            (
                r["case_id"],
                int(datetime.fromisoformat(r["target_minute_utc"]).timestamp()),
            )
            for r in csv.DictReader(handle)
            if r["entry_observed"] == "1" and r["failure_next_minute"] == "0"
        }
    complete = []
    for i in training:
        row = meta["metadata"][i]
        case = row["case"]
        minutes = [row["minute"] - 60 * j for j in range(5)]
        valid = [k for k in minutes if (case, k) in normal]
        if valid:
            used[case].update(valid)
        if len(valid) == 5:
            complete.append(int(i))
    return dict(used), complete
