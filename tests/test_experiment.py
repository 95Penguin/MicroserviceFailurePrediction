"""Small contract tests, independent of the RE2 archives and external models."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from baselines import build
from baselines.graph import hybrid
from baselines.simple import fit
from baselines.source import load_author_module
from m3.metrics import average_precision, evaluate
from run import CONFIG, load_fold, predict, run


def inputs():
    return {
        "X": torch.randn(12, 5, 3, 19),
        "E": torch.randn(12, 5, 2, 3),
        "M": torch.randint(2, (12, 5, 2)).float(),
        "G": torch.ones(12, 5, 3, 3),
        "endpoints": torch.tensor([[0, 1], [0, 2]]),
        "y": torch.tensor([0, 1] * 6),
        "roots": torch.tensor([-1, 1, -1, 2] * 3),
    }


class Experiment(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.t = inputs()
        self.train = np.arange(4)
        self.val = np.arange(4, 8)

    def model(self, name):
        return build(name, self.t, self.train, CONFIG, Path("external"))

    def test_shapes(self):
        for name in [
            "m3",
            "self_only",
            "m9",
            "m10",
            "service_tcn",
            "gcn_gru",
            "instantops",
        ]:
            with self.subTest(name=name):
                model, features = self.model(name)
                out = predict(model, features, self.val)
                self.assertEqual(out["p"].shape, (4,))
                self.assertEqual(out["q"].shape, (4, 3))
                if name != "instantops":
                    np.testing.assert_allclose(out["q"].sum(1), 1, atol=1e-6)
                if name == "m3":
                    self.assertEqual(
                        sum(p.numel() for p in model.parameters()), CONFIG["parameters"]
                    )

    def test_masks_and_ablations(self):
        model, features = self.model("m3")
        x, e, m, ends = features
        masked = e.clone()
        masked[m == 0] = 1000
        original = predict(model, features, self.val)
        modified = predict(model, (x, masked, m, ends), self.val)
        for k in original:
            np.testing.assert_array_equal(modified[k], original[k])
        _, (_, last, visible, _) = self.model("m9")
        self.assertIs(visible, m)
        torch.testing.assert_close(last[:, -1], e[:, -1])
        self.assertEqual(last[:, :-1].count_nonzero(), 0)
        self.assertEqual(self.model("m10")[1][1].count_nonzero(), 0)
        self.assertEqual(self.model("self_only")[1][3].shape, (0, 2))

    def test_no_future_fitting(self):
        x, g = self.t["X"], self.t["G"].numpy()
        old = hybrid(x, g, self.train)
        prior = fit("prior", self.t, {}, self.train, 42)(self.val)["q"]
        x[4:] = float("nan")
        g[4:] = 0
        self.t["roots"][4:] = 0
        for a, b in zip(old, hybrid(x, g, self.train)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            prior, fit("prior", self.t, {}, self.train, 42)(self.val)["q"]
        )

    def test_scoring(self):
        y = np.array([1, 1, 0, 1])
        root = np.array([0, 1, -1, -1])
        p = np.array([0.8, 0.4, 0.2, 0.6])
        q = np.array([[1, 1], [0, 1], [1, 0], [1, 0]])
        d = evaluate(y, root, p, q, 0.5)
        self.assertEqual(d["hit1"], 0.5)
        self.assertEqual(d["alarm_root1"], 0)
        self.assertEqual(d["recall"], 2 / 3)
        self.assertNotIn("ap", evaluate(y, root, q=q))
        self.assertNotIn("mrr", evaluate(y, root, p=p))
        self.assertEqual(average_precision(y, np.ones(4)), 0.75)

    def test_reject_unknown_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eadro/codes/model.py"
            p.parent.mkdir(parents=True)
            p.write_text("raise RuntimeError('should never execute')")
            with self.assertRaises(ValueError):
                load_author_module("eadro", Path(tmp))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "ob_fold0.npz"
            np.savez_compressed(path, **{k: v.numpy() for k, v in self.t.items()})
            meta = {
                "dataset": "ob",
                "fold": 0,
                "feature_columns": CONFIG["columns"],
                "services": ["a", "b", "c"],
                "metadata": [{"case": i // 4} for i in range(12)],
                "splits": np.arange(12).reshape(3, 4).tolist(),
                "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            path.with_suffix(".json").write_text(json.dumps(meta))
            args = SimpleNamespace(
                dataset="ob",
                fold=0,
                seed=42,
                data=base,
                external=base,
                model="m3",
                output=base / "trial",
                smoke=True,
                test=False,
            )
            run(args)
            self.assertTrue((args.output / "validation.npz").exists())
            self.assertFalse((args.output / "test.npz").exists())
            args.model = "prior"
            args.smoke = False
            args.test = True
            args.output = base / "prior"
            run(args)
            self.assertTrue((args.output / "test.npz").exists())
            meta["metadata"][-1]["case"] = 0
            path.with_suffix(".json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                load_fold(base, "ob", 0)
