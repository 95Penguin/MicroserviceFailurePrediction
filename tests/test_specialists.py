"""Synthetic protocol tests with optional trace checks in the Python 3.11 environment."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baselines import build
from baselines.permutation import permute_calls
from diagnose import event_starts, split_positive
from run import CONFIG
from specialists.minutes import healthy_inputs
from specialists.reconstruct import threshold
from specialists.source import checked_source


class Protocol(unittest.TestCase):
    def test_entire_history_swapped_only_in_identical_active_groups(self):
        calls = torch.arange(60).reshape(1, 5, 4, 3).float()
        mask = torch.ones(1, 5, 4)
        mask[0, 1, 2] = 0
        mask[0, -1, 3] = 0
        before = calls.clone()
        shuffled = permute_calls(calls, mask, 0)
        torch.testing.assert_close(shuffled, calls[:, :, [1, 0, 2, 3]])
        torch.testing.assert_close(before, calls)

    def test_no_role_vectors_stay_zero(self):
        t = {k: torch.empty(0) for k in ["X", "E", "M", "endpoints"]}
        model, _ = build("m2", t, [], CONFIG, Path("."))
        for layer in model.call_layers:
            for x in [layer.mrole, layer.arole]:
                self.assertFalse(x.requires_grad)
                self.assertEqual(int(x.count_nonzero()), 0)
            self.assertTrue(layer.attention.weight.requires_grad)

    def test_normal_minutes_are_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.csv"
            rows = ["case_id,target_minute_utc,entry_observed,failure_next_minute"]
            for case in ["a", "b"]:
                for j in range(6):
                    rows.append(f"{case},1970-01-01T00:0{j}:00+00:00,1,{int(j == 5)}")
            path.write_text("\n".join(rows))
            meta = {
                "metadata": [
                    {"case": "a", "minute": 240},
                    {"case": "a", "minute": 300},
                    {"case": "b", "minute": 240},
                ]
            }
            minutes, fit = healthy_inputs(path, meta, [0, 1])
            self.assertEqual(fit, [0])
            self.assertEqual(minutes, {"a": {0, 60, 120, 180, 240}})

    def test_unbounded_threshold_and_hash_allowlist(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(threshold(y, np.array([3.0, 5.0, 4.0, 5.0])), 5.0)
        with self.assertRaises(KeyError):
            checked_source("art", "unlisted.py")

    def test_first_minute_is_defined_by_event_not_first_scored_row(self):
        table = {
            ("c", i): {"failure_next_minute": "1", "event_id": event}
            for i, event in [(60, "x"), (120, "x"), (240, "y")]
        }
        meta = {
            "metadata": [
                {"case": "c", "events": ["x"], "decision_time": 120},
                {"case": "c", "events": ["y"], "decision_time": 240},
            ],
            "services": ["a", "b"],
        }
        merged = list(
            split_positive(
                meta,
                np.arange(2),
                np.ones(2),
                np.zeros(2, dtype=int),
                np.array([0.3, 0.7]),
                np.array([[1.0, 0.0], [0.5, 0.5]]),
                0.5,
                event_starts(table),
            )
        )
        self.assertEqual(merged[0]["alert_wrong"], 1.0)
        self.assertEqual(merged[1]["miss_correct"], 1.0)
        self.assertEqual(merged[2]["hit1"], 0.5)
        self.assertEqual(merged[2]["alarm_root1"], 0.0)

    @unittest.skipUnless(
        importlib.util.find_spec("pandas"), "requires specialist environment"
    )
    def test_trace_ties_and_missing_predictions(self):
        import pandas as pd

        from specialists.trace import singleton_scores
        from specialists.trace_eval import rank_metrics

        inv = pd.DataFrame(
            [["x", "a", "b", True], ["y", "a", "b", False]],
            columns=["trace_id", "source", "target", "predict"],
        )
        row = singleton_scores(inv, ["a", "b"], ["b", "a"])
        self.assertEqual(row[0], row[1])
        m = rank_metrics(
            np.stack([row, row]), np.array([True, False]), np.array([0, 1])
        )
        self.assertEqual(m["coverage"], 0.5)
        self.assertEqual(m["hit1"], 0)
        self.assertEqual(m["mrr"], 0.25)
