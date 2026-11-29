"""    cd VLA && ../.venv/bin/python -m unittest discover -s tests -v"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from completion.feature_data import load_episode, load_tasks, make_label, resample, split_episodes, load_episodes
from completion.make_fake_features import make
from completion.mlp import FEAT_DIM, CompletionDetector, CompletionMLP, CompletionPredictor, pool_features
from completion.train_mlp import auroc, online_metrics, parse_args, save, train


class TestModel(unittest.TestCase):
    def test_structure(self):
        m = CompletionMLP()
        self.assertEqual([type(x).__name__ for x in m.net], ["LayerNorm", "Linear", "GELU", "Dropout", "Linear"])
        self.assertEqual((m.net[1].in_features, m.net[1].out_features, m.net[4].out_features), (2048, 256, 1))
        self.assertEqual(m(torch.randn(4, FEAT_DIM)).shape, (4,))

    def test_pool_ignores_padding(self):
        f = torch.randn(2, 5, 8)
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        g = f.clone()
        g[0, :2] = float("nan")
        torch.testing.assert_close(pool_features(g, mask), torch.stack([f[0, 2:].mean(0), f[1].mean(0)]))
        self.assertEqual(pool_features(f.to(torch.bfloat16), mask).dtype, torch.float32)
        with self.assertRaises(ValueError):
            pool_features(f, torch.zeros(2, 5))

    def test_detector(self):
        d = CompletionDetector(0.5, 3)
        self.assertEqual([d.update(p) for p in [.9, .9, .1, .9, float("nan"), .5, .5, .5]], [False] * 7 + [True])
        d.reset()
        self.assertFalse(d.update(0.9))

    def test_bad_input(self):
        p = CompletionPredictor(CompletionMLP(), 0.5, 3)
        for bad in (np.zeros(1536), np.full(FEAT_DIM, np.nan)):
            with self.assertRaises(ValueError):
                p.predict(bad)


class TestData(unittest.TestCase):
    def test_tasks(self):
        tasks = load_tasks()
        self.assertEqual(len(tasks), 8)
        self.assertEqual(tasks[0], "Open the drawer.")

    def test_label(self):
        t = np.arange(10) * 0.5
        self.assertEqual(make_label(t, 4.0, 1.0).tolist(), [0] * 6 + [-1, -1, 1, 1])
        self.assertEqual(make_label(t, None, 1.0).sum(), 0)

    def test_resample(self):
        self.assertEqual(resample(np.arange(10) * 0.1, 0.27).tolist(), [0, 3, 6, 9])

    def test_unknown_instruction(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "a.npz", feat=np.zeros((5, FEAT_DIM)), t=np.arange(5), instruction="Dance.", success=True)
            with self.assertRaises(ValueError):
                load_episode(Path(d) / "a.npz", load_tasks(), FEAT_DIM, 1.0, 1.0)

    def test_auroc(self):
        self.assertEqual(auroc(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4])), 1.0)
        self.assertEqual(auroc(np.array([0, 1]), np.array([.5, .5])), 0.5)


class TestTrain(unittest.TestCase):
    def run_train(self, d, signal):
        make(Path(d) / "f", per_task=8, fail_per_task=2, signal=signal)
        args = parse_args(["--data", f"{d}/f", "--out", f"{d}/o", "--epochs", "15", "--device", "cpu"])
        return args, *train(args)

    def test_learns_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            args, model, m = self.run_train(d, 1.0)
            self.assertFalse(set(m["train_episodes"]) & set(m["val_episodes"]))
            self.assertGreater(m["val_frame"]["auroc"], 0.95)
            save(model, m, args.out)
            p = CompletionPredictor.load(args.out / "mlp.pt")
            self.assertEqual((p.threshold, p.k), (m["threshold"], m["k"]))
            x = np.random.default_rng(0).normal(size=(3, FEAT_DIM)).astype(np.float32)
            a = CompletionPredictor(model, .5, 3).predict_batch(x)
            np.testing.assert_allclose(p.predict_batch(x), a, atol=1e-6)
            self.assertAlmostEqual(p.predict(x[0]), float(a[0]), places=5)

    def test_no_signal_no_leak(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m = self.run_train(d, 0.0)
            self.assertLess(abs(m["val_frame"]["auroc"] - 0.5), 0.2)

    def test_online_outcomes(self):
        with tempfile.TemporaryDirectory() as d:
            make(Path(d), per_task=2, fail_per_task=2)
            eps = load_episodes(Path(d), FEAT_DIM, 1.0, 1.0)
            ok = [e for e in eps if e.success][:3]
            probs = [(ok[0].t >= ok[0].done_time) * 1.0, np.ones(len(ok[1].t)), np.zeros(len(ok[2].t))]
            fail = next(e for e in eps if not e.success)
            o = online_metrics(ok + [fail], probs + [np.ones(len(fail.t))], 0.5, 3, 1.0, 0.27)
            self.assertEqual((o["detected"], o["early"], o["missed"], o["false"]), (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
