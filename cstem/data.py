"""Traffic series with shared calendar marks and split-local windows."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def calendar(length, interval, start_weekday=0):
    """Normalized daily slots and weekdays, starting at midnight."""
    if interval <= 0 or 1440 % interval or not 0 <= start_weekday < 7:
        raise ValueError("interval must divide 1440 and start_weekday must be in 0..6")
    slots = 1440 // interval
    t = np.arange(length)
    return np.column_stack((t % slots / slots, (start_weekday + t // slots) % 7 / 7)).astype(
        np.float32
    )


def load_series(path, interval=None, start_weekday=0):
    """Read raw values and optional normalized marks from a .dat or .npz file."""
    path = Path(path)
    marks = None
    if path.suffix == ".dat":
        desc = json.loads(path.with_name("desc.json").read_text(encoding="utf-8-sig"))
        shape = desc["shape"]
        if len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError("desc.json must contain a positive [T, N, F] shape")
        size = path.stat().st_size
        count = math.prod(shape)
        if size not in (4 * count, 8 * count):
            raise ValueError("data.dat byte count does not match desc.json")
        raw = np.fromfile(path, dtype=np.float32 if size == 4 * count else np.float64).reshape(
            shape
        )
        recorded = desc.get("time_interval_minutes")
        if interval is not None and recorded is not None and interval != int(recorded):
            raise ValueError("interval conflicts with desc.json")
        if interval is None and recorded is not None:
            interval = int(recorded)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["data"]
            if "marks" in archive:
                marks = archive["marks"]
    else:
        raise ValueError("expected a .dat or .npz file")

    interval = 5 if interval is None else interval
    if interval <= 0 or 1440 % interval:
        raise ValueError("interval must be a positive divisor of 1440")
    if raw.ndim == 3 and raw.shape[2] in (1, 3) and raw.shape[1]:
        if raw.shape[2] == 3:
            if marks is not None or not np.all(raw[:, :, 1:] == raw[:, :1, 1:]):
                raise ValueError(
                    "expected shared calendar channels. For raw sensor features, select the signal first."
                )
            marks = raw[:, 0, 1:]
        raw = raw[:, :, 0]
    if raw.ndim != 2 or min(raw.shape) == 0:
        raise ValueError("expected [T,N], [T,N,1] or [T,N,3]")
    if marks is None:
        marks = calendar(len(raw), interval, start_weekday)
    values = np.ascontiguousarray(raw, dtype=np.float32)
    marks = np.ascontiguousarray(marks, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("fill missing signal values before training")
    if marks.shape != (len(values), 2) or not ((marks >= 0) & (marks < 1)).all():
        raise ValueError("expected [T,2] time-of-day and weekday fractions in [0,1)")
    return values, marks, interval


class Windows(Dataset):
    def __init__(self, values, marks, history, horizon):
        self.values = torch.from_numpy(values)
        self.marks = torch.from_numpy(marks)
        self.history = history
        self.horizon = horizon
        if min(history, horizon) < 1 or len(values) < history + horizon:
            raise ValueError("each split must contain at least history + horizon time steps")

    def __len__(self):
        return len(self.values) - self.history - self.horizon + 1

    def __getitem__(self, index):
        mid = index + self.history
        return self.values[index:mid], self.marks[index:mid], self.values[mid : mid + self.horizon]


def split_series(values, marks, history, horizon, *, scaler=None):
    """Fit a global scaler on the first 60%. Windows never cross split boundaries."""
    n = len(values)
    train_end = n - int(n * 0.4)
    val_end = n - int(n * 0.2)
    train = values[:train_end]
    mean, std = float(train.mean()), float(train.std())
    if std < 1e-8:
        std = 1.0
    if scaler is not None:
        if not np.allclose([mean, std], scaler, rtol=1e-6, atol=1e-8):
            raise ValueError("training statistics differ from the saved run")
        mean, std = scaler
    scaled = (values - mean) / std
    splits = tuple(
        Windows(scaled[a:b], marks[a:b], history, horizon)
        for a, b in ((0, train_end), (train_end, val_end), (val_end, n))
    )
    return splits, mean, std
