"""Convert one local RCAEval RE2 archive to five next-minute folds."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from preprocessing import calls, labels, panel, windows


def make_minutes(ds, archive, work):
    source = work / "labels"
    if ds == "ob":
        labels.build_re2_ob_labels(archive, source)
    else:
        audit = work / "operation_p95.json"
        subprocess.run(
            [sys.executable, "-m", "preprocessing.audit_tt", str(archive), str(audit)],
            cwd=Path(__file__).resolve().parent,
            check=True,
        )
        labels.build_re2_tt_labels(audit, source)
    outcomes = source / "next_minute_labels.csv"
    build = panel.prepare_re2_ob if ds == "ob" else panel.prepare_re2_tt
    build(archive, outcomes, work / "panel")
    shutil.copyfile(outcomes, work / "panel" / "outcomes.csv")
    cache = work / "calls"
    cache.mkdir()
    manifest = {}
    with zipfile.ZipFile(archive) as handle:
        members = {
            calls._case_id(ds, item): item for item in calls._case_members(handle, ds)
        }
        for case in sorted({name for name, _ in windows.outcomes(outcomes)}):
            if Path(case).name != case or "\\" in case:
                raise ValueError("Invalid case identifier")
            result = calls.build_case(handle, members[case], ds)
            path = cache / (case + ".json")
            path.write_text(json.dumps(result) + "\n")
            manifest[case] = hashlib.sha256(path.read_bytes()).hexdigest()
    (cache / "manifest.json").write_text(json.dumps({"cases": manifest}))


def write_folds(ds, work, output):
    output.mkdir(parents=True, exist_ok=True)
    # Reconstruction and trace baselines require adjudicated normal input minutes.
    outcomes = output / f"{ds}_outcomes.csv"
    if outcomes.exists():
        raise FileExistsError(outcomes)
    shutil.copyfile(work / "panel" / "outcomes.csv", outcomes)
    for f in range(5):
        arrays = output / f"{ds}_fold{f}.npz"
        meta = arrays.with_suffix(".json")
        if arrays.exists() or meta.exists():
            raise FileExistsError(f"Choose a fresh output directory for {arrays}")
        data = windows.prepare(work / "panel", work / "calls", f)
        np.savez_compressed(
            arrays,
            **{k: data.pop(k) for k in ["X", "E", "M", "G", "y", "roots", "endpoints"]},
        )
        data.pop("split_report", None)
        data.update(
            dataset=ds,
            fold=f,
            npz_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest(),
        )
        meta.write_text(json.dumps(data) + "\n")
        print(
            ds,
            f,
            "train/validation/test",
            [len(part) for part in data["splits"]],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=["ob", "tt"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/folds"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        make_minutes(args.system, args.archive.resolve(), work)
        write_folds(args.system, work, args.output)
