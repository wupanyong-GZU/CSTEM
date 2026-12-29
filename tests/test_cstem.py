"""Offline CPU checks. No dataset download or checkpoint is needed."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import train
from cstem import CSTEMConfig, CSTEMModel
from cstem.data import calendar, load_series, split_series
from cstem.metrics import ForecastMetrics


class CSTEMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.cfg = CSTEMConfig(enc_in=4, seq_len=32, pred_len=6)
        self.x = torch.randn(2, 32, 4)
        self.marks = torch.from_numpy(calendar(32, 5))[None].expand(2, -1, -1)

    def test_input_layouts_and_routing(self):
        model = CSTEMModel(self.cfg).eval()
        packed = torch.cat(
            (self.x[..., None], self.marks[:, :, None, :].expand(-1, -1, 4, -1)), dim=-1
        )
        with torch.no_grad():
            pred = model(self.x, self.marks)
            self.assertEqual(tuple(pred.shape), (2, 6, 4))
            torch.testing.assert_close(model(packed), pred)
            routes = model.model.last_moe_aux["selected_experts"]
            self.assertEqual(tuple(routes.shape), (2, 4, 4, 2))
        with self.assertRaises(ValueError):
            model(self.x[:, :16], self.marks)
        with self.assertRaises(ValueError):
            model(self.x)

    def test_gradients_on_both_branches(self):
        model = CSTEMModel(self.cfg).train()
        model(self.x, self.marks).abs().mean().backward()
        for weight in (
            model.model.output_gate,
            model.model.frequency_branch.forecast.weight,
            model.model.moe_layers[0].router_out.weight,
            model.model.forecast_head.projection[1].weight,
        ):
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_scaler_and_windows_do_not_leak(self):
        values = np.arange(100, dtype=np.float32)[:, None]
        marks = calendar(100, 10)
        (tr, va, te), mean, std = split_series(values, marks, 10, 5)
        self.assertEqual((len(tr), len(va), len(te)), (46, 6, 6))
        self.assertEqual(mean, 29.5)
        self.assertAlmostEqual(float(va[0][0][0, 0]) * std + mean, 60.0, places=4)
        self.assertAlmostEqual(float(te[0][0][0, 0]) * std + mean, 80.0, places=4)

    def test_binary_series(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.dat"
            raw = np.zeros((12, 3, 3), dtype=np.float32)
            raw[:, :, 1:] = calendar(12, 10)[:, None, :]
            raw.tofile(path)
            path.with_name("desc.json").write_text(
                json.dumps({"shape": raw.shape, "time_interval_minutes": 10})
            )
            values, marks, interval = load_series(path)
            self.assertEqual(interval, 10)
            np.testing.assert_array_equal(marks, raw[:, 0, 1:])
            np.testing.assert_array_equal(values, raw[:, :, 0])
            with self.assertRaises(ValueError):
                load_series(path, 5)
            raw[:5].tofile(path)
            with self.assertRaises(ValueError):
                load_series(path)

    def test_reference_metric_weighting(self):
        metrics = ForecastMetrics(1)
        metrics.update(np.array([[[1.0]], [[3.0]]]), np.array([[[0.0]], [[2.0]]]))
        metrics.update(np.array([[[4.0]]]), np.array([[[1.0]]]))
        scores, _ = metrics.compute()
        self.assertAlmostEqual(scores["mae"], 5 / 3)
        self.assertAlmostEqual(scores["rmse"], 5 / 3)
        self.assertAlmostEqual(scores["mape"], (2 / 2.001 + 3 / 1.001) / 3)

    def test_training_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            output = Path(folder) / "run"
            values = np.random.default_rng(42).normal(10, 1, (120, 4)).astype(np.float32)
            np.savez(path, data=values)
            cli = ["--data", str(path), "--device", "cpu"]
            scores = train.main(
                cli
                + [
                    "--output",
                    str(output),
                    "--epochs",
                    "1",
                    "--history",
                    "16",
                    "--horizon",
                    "4",
                    "--batch-size",
                    "16",
                    "--eval-batch-size",
                    "3",
                ]
            )
            self.assertTrue(all(np.isfinite(list(scores.values()))))
            self.assertEqual(scores, train.main(cli + ["--evaluate", str(output)]))
            self.assertEqual(scores, json.loads((output / "metrics.json").read_text()))


if __name__ == "__main__":
    unittest.main()
