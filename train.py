"""Train CSTEM or evaluate a saved run on the original time series."""

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cstem import CSTEMConfig, CSTEMModel
from cstem.data import load_series, split_series
from cstem.metrics import ForecastMetrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="data.dat with desc.json, or a .npz archive"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new training run directory")
    mode.add_argument(
        "--evaluate", type=Path, help="existing run directory containing best.pt and config.json"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--workers", type=int, default=0, help="data loader workers")
    group = parser.add_argument_group(
        "training options (evaluation restores these from config.json)"
    )
    group.add_argument(
        "--interval", type=int, help="minutes per sample, inferred from desc.json or 5"
    )
    group.add_argument(
        "--start-weekday",
        type=int,
        choices=range(7),
        default=0,
        help="weekday of first midnight if marks are absent",
    )
    group.add_argument("--history", type=int, default=96, help="input steps")
    group.add_argument("--horizon", type=int, default=96, help="forecast steps")
    group.add_argument("--batch-size", type=int, default=64, help="training windows per batch")
    group.add_argument(
        "--eval-batch-size", type=int, default=64, help="validation and test windows per batch"
    )
    group.add_argument("--epochs", type=int, default=100, help="maximum epochs")
    group.add_argument(
        "--patience", type=int, default=15, help="epochs without a lower validation MAE"
    )
    group.add_argument("--lr", type=float, default=1e-4, help="initial AdamW learning rate")
    group.add_argument("--seed", type=int, default=2023, help="random seed")
    args = parser.parse_args(argv)
    if (
        min(args.epochs, args.patience, args.batch_size, args.eval_batch_size) < 1
        or args.workers < 0
    ):
        parser.error("use positive epochs, patience and batch sizes, and nonnegative workers")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    return args


def predict_batch(model, batch, device, mean, std):
    x, marks, y = (item.to(device) for item in batch)
    pred = model(x, marks)
    return pred * std + mean, y * std + mean


@torch.no_grad()
def validation_mae(model, loader, device, mean, std):
    model.eval()
    total = count = 0
    for batch in loader:
        pred, target = predict_batch(model, batch, device, mean, std)
        total += (pred - target).abs().sum().item()
        count += target.numel()
    return total / count


@torch.no_grad()
def evaluate(model, loader, device, mean, std):
    model.eval()
    metrics = ForecastMetrics(model.config.pred_len)
    for batch in loader:
        pred, target = predict_batch(model, batch, device, mean, std)
        metrics.update(pred.cpu().numpy(), target.cpu().numpy())
    return metrics.compute()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit(model, train_loader, val_loader, args, device, mean, std):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)
    best = math.inf
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred, target = predict_batch(model, batch, device, mean, std)
            # AuxiliaryLossBridge supplies the router regularizers during backward.
            loss = torch.nn.functional.l1_loss(pred, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            optimizer.step()
        score = validation_mae(model, val_loader, device, mean, std)
        if not math.isfinite(score):
            raise FloatingPointError("non-finite validation MAE")
        print(f"epoch={epoch} val_mae={score:.6f}", flush=True)
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), args.output / "best.pt")
        elif epoch - best_epoch >= args.patience:
            break
        schedule.step()
    return {"best_epoch": best_epoch, "val_mae": best}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    run = args.evaluate or args.output
    if args.evaluate:
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        cfg = CSTEMConfig(**saved["model"])
        args.interval = cfg.time_interval_minutes
        args.start_weekday = saved["start_weekday"]
        args.eval_batch_size = saved["eval_batch_size"]

    values, marks, interval = load_series(args.data, args.interval, args.start_weekday)
    if not args.evaluate:
        cfg = CSTEMConfig(
            enc_in=values.shape[1],
            seq_len=args.history,
            pred_len=args.horizon,
            time_interval_minutes=interval,
        )
    scaler = (saved["mean"], saved["std"]) if args.evaluate else None
    splits, mean, std = split_series(values, marks, cfg.seq_len, cfg.pred_len, scaler=scaler)
    train, val, test = splits
    if args.evaluate:
        if values.shape[1] != cfg.enc_in or len(values) != saved["steps"]:
            raise ValueError("evaluation requires the same series used for training")
    elif len(train) < args.batch_size:
        raise ValueError("training split is smaller than one batch. Reduce --batch-size.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = CSTEMModel(cfg).to(device)
    print(f"device={device} nodes={cfg.enc_in} windows={tuple(map(len, splits))}")
    if not args.evaluate:
        run.mkdir(parents=True, exist_ok=False)
        save_json(
            run / "config.json",
            {
                "model": asdict(cfg),
                "steps": len(values),
                "mean": mean,
                "std": std,
                "start_weekday": args.start_weekday,
                "eval_batch_size": args.eval_batch_size,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "epochs": args.epochs,
                "patience": args.patience,
                "seed": args.seed,
            },
        )
        train_loader = DataLoader(
            train,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.workers,
        )
        val_loader = DataLoader(val, batch_size=args.eval_batch_size, num_workers=args.workers)
        summary = fit(model, train_loader, val_loader, args, device, mean, std)
        save_json(run / "validation.json", summary)

    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    test_loader = DataLoader(test, batch_size=args.eval_batch_size, num_workers=args.workers)
    metrics, per_step = evaluate(model, test_loader, device, mean, std)
    if not args.evaluate:
        save_json(run / "metrics.json", metrics)
        np.savetxt(
            run / "per_step.csv", per_step, delimiter=",", header="mae,rmse,mape", comments=""
        )
    print(json.dumps(metrics, allow_nan=False))
    return metrics


if __name__ == "__main__":
    main()
