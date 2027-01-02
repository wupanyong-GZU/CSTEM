"""CSTEM's batch-weighted test protocol, in original signal units."""

import numpy as np


class ForecastMetrics:
    def __init__(self, horizon):
        self.sums = np.zeros((horizon, 3), dtype=np.float64)
        self.count = 0

    def update(self, pred, target):
        if pred.shape != target.shape or pred.ndim != 3 or pred.shape[1] != len(self.sums):
            raise ValueError("expected matching predictions and targets [B,H,N]")
        if not np.isfinite(pred).all():
            raise FloatingPointError("non-finite prediction")
        weight = target.shape[0] * target.shape[2]
        for step in range(len(self.sums)):
            y = target[:, step, :]
            error = pred[:, step, :] - y
            valid = y > 0
            mape = np.abs(error[valid] / (y[valid] + 0.001)).mean() if valid.any() else 0.0
            # Take the root within each batch and forecast step before weighting by B * N.
            batch_rmse = np.sqrt(np.square(error).mean())
            metrics = [np.abs(error).mean(), batch_rmse, mape]
            self.sums[step] += weight * np.asarray(metrics, dtype=np.float64)
        self.count += weight

    def compute(self):
        if not self.count:
            raise ValueError("no test windows")
        per_step = self.sums / self.count
        return dict(zip(("mae", "rmse", "mape"), per_step.mean(axis=0).tolist())), per_step
