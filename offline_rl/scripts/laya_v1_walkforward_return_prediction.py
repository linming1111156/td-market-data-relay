#!/usr/bin/env python3
"""Monthly expanding-window sign/return prediction diagnostics (no PPO).

Each monthly test fold trains an independent ridge regression on earlier
months only. Training rows whose 15m/1h targets reach the test boundary are
purged. Scalers are fitted on that fold's training rows only. Features are
summaries of the existing four-frequency, as-of market windows.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import laya_v1_features as features
from laya_v1_market_data import Bar

MINUTE_MS = 60_000
HORIZONS = {"15m": 15 * MINUTE_MS, "1h": 60 * MINUTE_MS}


def read_csv(path: Path, market: str) -> dict[int, Bar]:
    result = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = int(row["open_time_ms"])
            op, high, low, close = (float(row[key]) for key in ("open", "high", "low", "close"))
            if market == "usdm":
                bar = Bar(market, t, op, high, low, close,
                          float(row["volume"]), float(row["quote_volume"]),
                          int(row["trades"]), float(row["taker_buy_base"]),
                          float(row["taker_buy_quote"]))
            else:
                bar = Bar(market, t, op, high, low, close, 0.0, 1.0, 1, 0.0, 0.0)
            result[t] = bar
    return result


def summarize(sample: dict) -> list[float] | None:
    output = []
    for name in features.FREQUENCIES:
        vectors = [vector for vector in sample["frequencies"][name] if vector is not None]
        if len(vectors) < max(2, len(sample["frequencies"][name]) // 2):
            return None
        matrix = np.asarray(vectors, dtype=np.float64)
        tail = matrix[-min(8, len(matrix)):]
        output.extend(matrix[-1].tolist())
        output.extend(tail.mean(axis=0).tolist())
        output.extend(tail.std(axis=0).tolist())
        output.extend((matrix[-1] - matrix[0]).tolist())
    return output


def month_of(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000, timezone.utc).strftime("%Y-%m")


def fit_predict(train_x: np.ndarray, train_y: np.ndarray,
                test_x: np.ndarray, ridge: float) -> np.ndarray:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    x = (train_x - mean) / std
    xt = (test_x - mean) / std
    y_mean = float(train_y.mean())
    y_std = float(train_y.std()) or 1.0
    y = (train_y - y_mean) / y_std
    # Intercept is unpenalized. Solve in the feature space with a small fixed ridge.
    design = np.column_stack([np.ones(len(x)), x])
    test_design = np.column_stack([np.ones(len(xt)), xt])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return test_design @ coef * y_std + y_mean


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"count": 0, "accuracy": None, "majority_accuracy": None, "ic": None}
    truth_sign = actual > 0
    pred_sign = predicted > 0
    majority = max(float(truth_sign.mean()), 1.0 - float(truth_sign.mean()))
    ic = float(np.corrcoef(actual, predicted)[0, 1]) if len(actual) > 1 else None
    if ic is not None and not math.isfinite(ic):
        ic = None
    return {"count": len(actual), "accuracy": float((truth_sign == pred_sign).mean()),
            "majority_accuracy": majority, "ic": ic,
            "actual_positive_rate": float(truth_sign.mean()),
            "predicted_positive_rate": float(pred_sign.mean()),
            "actual_mean_bps": float(actual.mean()),
            "predicted_mean_bps": float(predicted.mean())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usdm", type=Path, required=True)
    parser.add_argument("--mark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=25.0)
    parser.add_argument("--minimum-training-months", type=int, default=4)
    args = parser.parse_args()
    if args.ridge <= 0 or args.minimum_training_months < 2:
        raise ValueError("ridge must be positive and minimum training months at least two")
    bars = read_csv(args.usdm, "usdm")
    mark_bars = read_csv(args.mark, "mark")
    series, incomplete = features.build_series(list(bars.values()))
    decisions = features.decisions_from_series(series)
    minute_opens = set(bars)
    close_by_ms = {bar.close_ms: bar.close for bar in bars.values()}
    samples, targets, months, decision_times = [], {name: [] for name in HORIZONS}, [], []
    for timestamp in decisions:
        sample = features.make_sample(timestamp, series, features.DEFAULT_LOOKBACKS, minute_opens)
        vector = summarize(sample)
        current_price = close_by_ms.get(timestamp)
        if vector is None or current_price is None:
            continue
        row_targets, complete = {}, True
        for name, horizon_ms in HORIZONS.items():
            future_price = close_by_ms.get(timestamp + horizon_ms)
            if future_price is None:
                complete = False
                break
            row_targets[name] = math.log(future_price / current_price) * 10_000.0
        if complete:
            samples.append(vector)
            for name in HORIZONS:
                targets[name].append(row_targets[name])
            months.append(month_of(timestamp))
            decision_times.append(timestamp)
    x_all = np.asarray(samples, dtype=np.float64)
    y_all = {name: np.asarray(values, dtype=np.float64) for name, values in targets.items()}
    months_all = np.asarray(months)
    times_all = np.asarray(decision_times, dtype=np.int64)
    unique_months = sorted(set(months))
    folds = []
    predictions_all = {name: {"actual": [], "predicted": []} for name in HORIZONS}
    for test_month in unique_months:
        train_mask_base = months_all < test_month
        test_mask = months_all == test_month
        if not test_mask.any():
            continue
        train_months = sorted(set(months_all[train_mask_base]))
        if len(train_months) < args.minimum_training_months:
            continue
        test_start = int(datetime.strptime(test_month, "%Y-%m").replace(
            tzinfo=timezone.utc).timestamp() * 1000)
        fold = {"test_month": test_month, "train_first_month": train_months[0],
                "train_last_month": train_months[-1], "horizons": {}}
        for name, horizon_ms in HORIZONS.items():
            train_mask = train_mask_base & (times_all + horizon_ms <= test_start)
            if int(train_mask.sum()) < 100 or int(test_mask.sum()) < 20:
                fold["horizons"][name] = {"status": "insufficient_rows",
                                           "train_count": int(train_mask.sum()),
                                           "test_count": int(test_mask.sum())}
                continue
            predicted = fit_predict(x_all[train_mask], y_all[name][train_mask],
                                    x_all[test_mask], args.ridge)
            actual = y_all[name][test_mask]
            result = metrics(actual, predicted)
            result["train_count"] = int(train_mask.sum())
            result["test_month"] = test_month
            fold["horizons"][name] = result
            predictions_all[name]["actual"].extend(actual.tolist())
            predictions_all[name]["predicted"].extend(predicted.tolist())
        folds.append(fold)
    aggregate = {name: metrics(np.asarray(values["actual"]),
                               np.asarray(values["predicted"]))
                 for name, values in predictions_all.items()}
    result = {
        "schema": "laya_monthly_walkforward_return_prediction_v1",
        "source": "Official Binance Vision USD-M monthly BTCUSDT 1m and mark 1m",
        "training_model": "monthly expanding-window ridge regression; sign from predicted return; no PPO",
        "ridge_alpha": args.ridge,
        "target": "log return from last completed 1m close at decision to close after horizon, bps",
        "feature_summary": "four existing as-of frequencies; per frequency last, trailing-8 mean/std, endpoint delta for 8 channels",
        "feature_count": int(x_all.shape[1]) if x_all.ndim == 2 else 0,
        "sample_count": len(samples), "month_counts": dict(sorted(Counter(months).items())),
        "incomplete_aggregates_masked": incomplete,
        "fold_count": len(folds), "folds": folds, "aggregate_oos": aggregate,
        "costs_applied": False,
        "normalization": "per-fold train-only mean/std",
        "sealed_forward_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"event": "laya_monthly_walkforward_complete",
                      "output": str(args.output), "fold_count": len(folds),
                      "aggregate_oos": aggregate}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
