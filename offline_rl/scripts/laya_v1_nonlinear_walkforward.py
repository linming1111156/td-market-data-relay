#!/usr/bin/env python3
"""Nonlinear multi-horizon market-signal and baseline diagnostics (PPO untouched)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

import laya_v1_features as features
from laya_v1_market_data import Bar
from laya_v1_walkforward_return_prediction import read_csv as read_bars, summarize

MINUTE_MS = 60_000
HORIZONS = {"1h": 60, "4h": 240, "1d": 1440}
METRIC_COLUMNS = (
    "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
)


def utc_ms(value: str) -> int:
    return int(datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def read_funding(path: Path) -> dict[int, tuple[float, float]]:
    result = {}
    for row in json.loads(path.read_text()):
        t = int(row["fundingTime"])
        result[t] = (float(row["fundingRate"]), float(row["markPrice"]))
    return result


def read_metrics(path: Path | None) -> list[tuple[int, list[float]]]:
    if path is None or not path.exists():
        return []
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = utc_ms(row["create_time"])
            values = [float(row[name]) for name in METRIC_COLUMNS]
            if all(math.isfinite(x) for x in values):
                rows.append((t, values))
    rows.sort(key=lambda item: item[0])
    return rows


def latest_asof(rows: list[tuple[int, list[float]]], timestamps: list[int], max_age_ms: int):
    output = np.full((len(timestamps), len(METRIC_COLUMNS)), np.nan, dtype=np.float64)
    cursor = -1
    for index, timestamp in enumerate(timestamps):
        while cursor + 1 < len(rows) and rows[cursor + 1][0] <= timestamp:
            cursor += 1
        if cursor >= 0 and timestamp - rows[cursor][0] <= max_age_ms:
            output[index] = rows[cursor][1]
    return output


def ic(x: np.ndarray, y: np.ndarray) -> float | None:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) < 1e-12 or np.std(y[valid]) < 1e-12:
        return None
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def sign_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    valid = np.isfinite(actual) & np.isfinite(predicted)
    a, p = actual[valid], predicted[valid]
    if not len(a):
        return {"count": 0, "accuracy": None, "majority_accuracy": None, "ic": None}
    positive = a > 0
    predicted_positive = p > 0
    return {"count": len(a), "accuracy": float((positive == predicted_positive).mean()),
            "majority_accuracy": float(max(positive.mean(), 1 - positive.mean())),
            "ic": ic(a, p), "actual_positive_rate": float(positive.mean())}


def fit_mlp(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray,
            *, binary: bool, seed: int, device: torch.device) -> np.ndarray:
    impute = np.nanmedian(train_x, axis=0)
    impute[~np.isfinite(impute)] = 0.0
    train_x = np.where(np.isfinite(train_x), train_x, impute)
    test_x = np.where(np.isfinite(test_x), test_x, impute)
    mean, std = train_x.mean(0), train_x.std(0)
    std[std < 1e-8] = 1.0
    x = np.clip((train_x - mean) / std, -10, 10).astype(np.float32)
    xt = np.clip((test_x - mean) / std, -10, 10).astype(np.float32)
    y_mean, y_std = 0.0, 1.0
    if not binary:
        y_mean = float(train_y.mean())
        y_std = float(train_y.std()) or 1.0
        y = np.clip((train_y - y_mean) / y_std, -8, 8).astype(np.float32)
    else:
        y = train_y.astype(np.float32)
    cuda_index = (device.index if device.index is not None else torch.cuda.current_device()) if device.type == "cuda" else None
    with torch.random.fork_rng(devices=[cuda_index] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(),
                              nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)
        tx = torch.from_numpy(x).to(device)
        ty = torch.from_numpy(y[:, None]).to(device)
        model.train()
        epochs = 24
        # Deterministic cyclic mini-batches; all data are Train-only in this fold.
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        for _ in range(epochs):
            order = torch.randperm(len(tx), generator=generator)
            for start in range(0, len(tx), 512):
                idx = order[start:start + 512].to(device)
                output = model(tx[idx])
                if binary:
                    loss = nn.functional.binary_cross_entropy_with_logits(output, ty[idx])
                else:
                    loss = nn.functional.smooth_l1_loss(output, ty[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted = model(torch.from_numpy(xt).to(device)).squeeze(1).cpu().numpy()
    if binary:
        return 1.0 / (1.0 + np.exp(-np.clip(predicted, -30, 30)))
    return predicted * y_std + y_mean


def strategy_metrics(actual_bps: np.ndarray, positions: np.ndarray, cost_bps: float,
                     periods_per_year: int) -> dict:
    positions = np.asarray(positions, dtype=np.float64)
    actual_bps = np.asarray(actual_bps, dtype=np.float64)
    # One non-overlapping forecast period is one round trip. Flat predictions pay no cost.
    returns = positions * actual_bps - (np.abs(positions) > 0).astype(float) * cost_bps
    equity = np.cumprod(1.0 + returns / 10_000.0)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdowns = equity / peaks - 1.0
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (float(returns.mean()) / std * math.sqrt(periods_per_year)
              if std > 1e-12 else None)
    return {"periods": int(len(returns)), "total_net_bps": float(returns.sum()),
            "mean_net_bps_per_period": float(returns.mean()) if len(returns) else None,
            "sharpe_annualized": sharpe,
            "max_drawdown": float(drawdowns.min()) if len(drawdowns) else 0.0,
            "round_trips": int((np.abs(positions) > 0).sum()),
            "turnover_position_units": float(np.abs(positions).sum()),
            "cost_bps_per_round_trip": cost_bps}



def continuous_strategy_metrics(actual_bps: np.ndarray, positions: np.ndarray, cost_bps: float,
                                periods_per_year: int) -> dict:
    """Score a position series with fees only when exposure changes.

    cost_bps is a complete flat-to-position-to-flat round trip; an entry or exit
    therefore costs half, and a direct long/short flip costs one round trip.
    """
    positions = np.asarray(positions, dtype=np.float64)
    actual_bps = np.asarray(actual_bps, dtype=np.float64)
    if not len(positions):
        return strategy_metrics(actual_bps, positions, cost_bps, periods_per_year)
    previous = np.r_[0.0, positions[:-1]]
    entry_costs = np.abs(positions - previous) * (cost_bps / 2.0)
    exit_cost = abs(positions[-1]) * (cost_bps / 2.0)
    entry_costs[-1] += exit_cost
    returns = positions * actual_bps - entry_costs
    equity = np.cumprod(1.0 + returns / 10_000.0)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdowns = equity / peaks - 1.0
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (float(returns.mean()) / std * math.sqrt(periods_per_year)
              if std > 1e-12 else None)
    path = np.r_[0.0, positions, 0.0]
    turnover = float(np.abs(np.diff(path)).sum())
    return {"periods": int(len(returns)), "total_net_bps": float(returns.sum()),
            "mean_net_bps_per_period": float(returns.mean()) if len(returns) else None,
            "sharpe_annualized": sharpe, "max_drawdown": float(drawdowns.min()) if len(drawdowns) else 0.0,
            "round_trips": int(round(turnover / 2.0)), "turnover_position_units": turnover,
            "cost_bps_per_round_trip": cost_bps}

def portfolio_metrics(log_returns: np.ndarray, positions: np.ndarray, round_trip_cost_bps: float) -> tuple[dict, np.ndarray]:
    """Long-only NAV metrics; round-trip bps split equally across entry/exit notionals."""
    log_returns = np.asarray(log_returns, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    previous = np.r_[0.0, positions[:-1]]
    turnover_steps = np.abs(positions - previous)
    if len(turnover_steps):
        turnover_steps[-1] += abs(positions[-1])  # liquidate at the fold boundary
    gross_simple = np.expm1(log_returns)
    fees = turnover_steps * (round_trip_cost_bps / 2.0) / 10_000.0
    step_returns = positions * gross_simple - fees
    equity = np.cumprod(1.0 + step_returns)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / peaks - 1.0
    std = float(step_returns.std(ddof=1)) if len(step_returns) > 1 else 0.0
    sharpe = float(step_returns.mean() / std * math.sqrt(365 * 24 * 4)) if std > 1e-12 else None
    years = len(step_returns) / (365 * 24 * 4)
    metrics = {
        "periods_15m": int(len(step_returns)),
        "gross_total_return_pct": float((np.prod(1.0 + positions * gross_simple) - 1.0) * 100.0),
        "net_total_return_pct": float((equity[-1] - 1.0) * 100.0) if len(equity) else 0.0,
        "annualized_sharpe": sharpe,
        "max_drawdown_pct": float(drawdown.min() * 100.0) if len(drawdown) else 0.0,
        "annualized_turnover_position_units": float(turnover_steps.sum() / years) if years > 0 else 0.0,
        "mean_position": float(positions.mean()) if len(positions) else 0.0,
        "total_cost_bps_of_initial_equity": float(fees.sum() * 10_000.0),
        "round_trip_cost_bps": float(round_trip_cost_bps),
        "one_way_cost_bps_per_position_unit": float(round_trip_cost_bps / 2.0),
    }
    return metrics, step_returns


def nearest_level(value: float) -> int:
    levels = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0])
    return int(np.argmin(np.abs(levels - np.clip(value, 0.0, 1.0))))


def make_limited_positions(raw_targets: np.ndarray, deadzone: bool) -> np.ndarray:
    """Quantize to five levels and move at most one level per 15m decision."""
    positions = np.zeros(len(raw_targets), dtype=np.float64)
    current_level = 0
    levels = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0])
    for i, raw in enumerate(raw_targets):
        clipped = float(np.clip(raw, 0.0, 1.0))
        current = levels[current_level]
        if deadzone and abs(clipped - current) < 0.1:
            positions[i] = current
            continue
        target_level = nearest_level(clipped)
        if target_level > current_level:
            current_level += 1
        elif target_level < current_level:
            current_level -= 1
        positions[i] = levels[current_level]
    return positions


def past_24h_rv_as_4h(close_by_ms: dict[int, float], timestamp: int) -> float | None:
    """Scale trailing 24h realized vol to a four-hour-equivalent RMS for matching units."""
    squared = []
    for offset in range(1440):
        current = close_by_ms.get(timestamp - offset * MINUTE_MS)
        previous = close_by_ms.get(timestamp - (offset + 1) * MINUTE_MS)
        if current is None or previous is None:
            return None
        value = math.log(current / previous)
        squared.append(value * value)
    return math.sqrt(sum(squared)) * 10_000.0 / math.sqrt(6.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usdm", type=Path, required=True)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--funding", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for nonlinear walk-forward; no CPU fallback")
    bars = read_bars(args.usdm, "usdm")
    ordered = sorted(bars.values(), key=lambda row: row.open_ms)
    series, incomplete = features.build_series(ordered)
    decisions = features.decisions_from_series(series)
    minute_opens = set(bars)
    close_by_ms = {bar.close_ms: bar.close for bar in ordered}
    raw_x, all_targets, timestamps, month_names, close_now = [], {key: [] for key in
        [f"return_{h}" for h in HORIZONS] + [f"rv_{h}" for h in HORIZONS] +
        [f"large_{h}" for h in HORIZONS]}, [], [], []
    source_feature_names = []
    for freq in features.FREQUENCIES:
        for stat in ("last", "tail8_mean", "tail8_std", "delta"):
            source_feature_names.extend([f"{freq}.{stat}.{name}" for name in features.FEATURE_NAMES])
    feature_rows = []
    for timestamp in decisions:
        sample = features.make_sample(timestamp, series, features.DEFAULT_LOOKBACKS, minute_opens)
        vector = summarize(sample)
        current = close_by_ms.get(timestamp)
        if vector is None or current is None:
            continue
        outputs = {}
        complete = True
        for horizon, minutes in HORIZONS.items():
            end_time = timestamp + minutes * MINUTE_MS
            future = close_by_ms.get(end_time)
            if future is None:
                complete = False
                break
            outputs[f"return_{horizon}"] = math.log(future / current) * 10_000.0
            minute_returns = []
            previous = current
            for minute in range(1, minutes + 1):
                price = close_by_ms.get(timestamp + minute * MINUTE_MS)
                if price is None:
                    complete = False
                    break
                minute_returns.append(math.log(price / previous))
                previous = price
            if not complete:
                break
            outputs[f"rv_{horizon}"] = math.sqrt(sum(value * value for value in minute_returns)) * 10_000.0
            outputs[f"large_{horizon}"] = float(abs(outputs[f"return_{horizon}"]) > 30.0)
        if not complete:
            continue
        raw_x.append(vector)
        feature_rows.append(sample)
        timestamps.append(timestamp)
        close_now.append(current)
        month_names.append(datetime.fromtimestamp(timestamp / 1000, timezone.utc).strftime("%Y-%m"))
        for key in all_targets:
            all_targets[key].append(outputs[key])
    x = np.asarray(raw_x, dtype=np.float64)
    target = {key: np.asarray(values, dtype=np.float64) for key, values in all_targets.items()}
    times = np.asarray(timestamps, dtype=np.int64)
    month_array = np.asarray(month_names)
    # Append only as-of metric snapshots and already-published Funding observations.
    metric_rows = read_metrics(args.metrics)
    metric_matrix = latest_asof(metric_rows, timestamps, 60 * MINUTE_MS)
    funding_map = read_funding(args.funding) if args.funding else {}
    funding_times = sorted(funding_map)
    ext = np.full((len(times), 8), np.nan, dtype=np.float64)
    metric_count = 0
    for i, timestamp in enumerate(times):
        if np.isfinite(metric_matrix[i]).all():
            ext[i, :6] = metric_matrix[i]
            metric_count += 1
        prior = [t for t in funding_times if t <= timestamp]
        if prior:
            current_t = prior[-1]
            current_rate = funding_map[current_t][0]
            ext[i, 6] = current_rate
            if len(prior) >= 2:
                ext[i, 7] = current_rate - funding_map[prior[-2]][0]
    ext_names = [*METRIC_COLUMNS, "funding_rate_latest", "funding_rate_change"]
    x_ext = np.column_stack([x, ext])
    unique_months = sorted(set(month_names))
    # Keep the same 9 monthly test folds beginning in March 2026.
    test_months = [m for m in unique_months if m >= "2026-03"]
    folds = []
    predictions = {}
    per_fold_single_ic = []
    for fold_index, test_month in enumerate(test_months):
        test_start = int(datetime.strptime(test_month, "%Y-%m").replace(tzinfo=timezone.utc).timestamp() * 1000)
        train_base = month_array < test_month
        test_mask = month_array == test_month
        available_train_months = sorted(set(month_array[train_base].tolist()))
        fold_row = {"test_month": test_month,
                    "train_first_month": available_train_months[0],
                    "train_last_month": available_train_months[-1],
                    "test_count": int(test_mask.sum()), "models": {}}
        horizon_model_predictions = {}
        for horizon, minutes in HORIZONS.items():
            purge_ms = minutes * MINUTE_MS
            train_mask = train_base & (times + purge_ms <= test_start)
            for kind, target_name, binary in (
                ("return", f"return_{horizon}", False),
                ("realized_volatility", f"rv_{horizon}", False),
                ("abs_return_gt_30bps", f"large_{horizon}", True),
            ):
                if binary:
                    model_target = target[target_name][train_mask]
                else:
                    model_target = target[target_name][train_mask]
                predicted = fit_mlp(x_ext[train_mask], model_target, x_ext[test_mask],
                                    binary=binary, seed=20261220 + fold_index * 100 + minutes + len(kind),
                                    device=device)
                actual = target[target_name][test_mask]
                if kind == "return":
                    metrics_out = sign_metrics(actual, predicted)
                    metrics_out["rmse_bps"] = float(np.sqrt(np.mean((actual - predicted) ** 2)))
                    horizon_model_predictions[horizon] = predicted
                elif kind == "realized_volatility":
                    metrics_out = {"count": len(actual), "ic": ic(actual, predicted),
                                   "rmse_bps": float(np.sqrt(np.mean((actual - predicted) ** 2)))}
                    if horizon == "4h":
                        horizon_model_predictions["rv_4h"] = predicted
                        train_predicted = fit_mlp(
                            x_ext[train_mask], model_target, x_ext[train_mask], binary=False,
                            seed=20261220 + fold_index * 100 + minutes + len(kind), device=device)
                        horizon_model_predictions["rv_4h_train"] = train_predicted
                else:
                    labels = actual.astype(bool)
                    order = np.argsort(predicted)
                    bins = np.array_split(order, 10)
                    metrics_out = {"count": len(actual), "accuracy_at_0.5": float(((predicted >= .5) == labels).mean()),
                                   "positive_rate": float(labels.mean()),
                                   "top_decile_predicted_probability": float(predicted[bins[-1]].mean()),
                                   "top_decile_actual_positive_rate": float(labels[bins[-1]].mean())}
                fold_row["models"].setdefault(kind, {})[horizon] = metrics_out
        confidence_by_horizon = {}
        for horizon in HORIZONS:
            actual = target[f"return_{horizon}"][test_mask]
            predicted = horizon_model_predictions[horizon]
            confidence = np.abs(predicted)
            cutoff = np.quantile(confidence, 0.90) if len(confidence) else math.inf
            top = confidence >= cutoff
            signed_actual = np.sign(predicted[top]) * actual[top]
            confidence_by_horizon[horizon] = {
                "top_decile_count": int(top.sum()),
                "confidence_cutoff_abs_pred_bps": float(cutoff),
                "mean_abs_predicted_return_bps": float(confidence[top].mean()) if top.any() else None,
                "mean_signed_actual_return_bps": float(signed_actual.mean()) if top.any() else None,
                "top_decile_sign_accuracy": float(((actual[top] > 0) == (predicted[top] > 0)).mean()) if top.any() else None,
                "mean_net_after_cost_bps": {
                    str(int(cost)): float((signed_actual - cost).mean()) if top.any() else None
                    for cost in (30.0, 14.0, 7.0)},
            }
        fold_row["return_confidence_top_decile"] = confidence_by_horizon
        # Per-feature raw IC with 1h realized return, separately by month.
        actual_1h = target["return_1h"][test_mask]
        indices = np.where(test_mask)[0]
        single = {"test_month": test_month, "count": len(indices), "feature_ic_1h": {}}
        for idx, name in enumerate(source_feature_names):
            value = x[indices, idx]
            if name.endswith("taker_buy_quote_imbalance") or name.endswith("taker_buy_quote_imbalance"):
                single["feature_ic_1h"][name] = ic(value, actual_1h)
        for j, name in enumerate(ext_names):
            single["feature_ic_1h"][name] = ic(ext[indices, j], actual_1h)
        per_fold_single_ic.append(single)
        # Cost break-even on non-overlapping 4h forecasts for predicted-sign strategy and baselines.
        pred4 = horizon_model_predictions["4h"]
        local_times = times[test_mask]
        local_actual = target["return_4h"][test_mask]
        choose_list = []
        next_allowed_time = None
        for row_index, timestamp in enumerate(local_times):
            if next_allowed_time is None or int(timestamp) >= next_allowed_time:
                choose_list.append(row_index)
                next_allowed_time = int(timestamp) + 240 * MINUTE_MS
        choose = np.asarray(choose_list, dtype=np.int64)
        model_pos = np.sign(pred4[choose])
        actual_chunk = local_actual[choose]
        cost_runs = {}
        for cost in (30.0, 14.0, 7.0):
            cost_runs[str(int(cost))] = strategy_metrics(actual_chunk, model_pos, cost, 365 * 6)
        # Same windows: buy/hold, flat, seeded random and 4h-rebalanced EMA(12,48).
        baseline = {"buy_and_hold": {}, "flat": {}, "random": {}, "ema_12_48_min_hold_4h": {}}
        for cost in (30.0, 14.0, 7.0):
            baseline["buy_and_hold"][str(int(cost))] = continuous_strategy_metrics(actual_chunk, np.ones(len(choose)), cost, 365 * 6)
            baseline["flat"][str(int(cost))] = strategy_metrics(actual_chunk, np.zeros(len(choose)), cost, 365 * 6)
        random_runs = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed + 20261220)
            positions = rng.choice([-1.0, 0.0, 1.0], size=len(choose))
            random_runs.append(continuous_strategy_metrics(actual_chunk, positions, 14.0, 365 * 6))
        baseline["random"]["cost_14_mean"] = {
            key: float(np.mean([r[key] for r in random_runs if r[key] is not None]))
            for key in ("total_net_bps", "sharpe_annualized", "max_drawdown", "turnover_position_units")}
        # EMA values are computed solely from bars available at the decision time.
        ema_positions = []
        close_array = np.asarray([close_by_ms.get(int(t), np.nan) for t in times], dtype=np.float64)
        for global_i in np.where(test_mask)[0][choose]:
            start_i = max(0, global_i - 4 * 48 * 4)
            history = close_array[start_i:global_i + 1]
            if len(history) < 48 or not np.isfinite(history).all():
                ema_positions.append(0.0)
                continue
            fast = pd_ema(history, 12)[-1]
            slow = pd_ema(history, 48)[-1]
            ema_positions.append(float(np.sign(fast - slow)))
        for cost in (30.0, 14.0, 7.0):
            baseline["ema_12_48_min_hold_4h"][str(int(cost))] = continuous_strategy_metrics(
                actual_chunk, np.asarray(ema_positions), cost, 365 * 6)
        confidence = np.abs(pred4[choose])
        threshold = np.quantile(confidence, 0.90) if len(confidence) else math.inf
        top = confidence >= threshold
        top_signed = model_pos[top] * actual_chunk[top]
        confidence_report = {"top_decile_count": int(top.sum()),
                             "mean_signed_actual_return_bps": float(top_signed.mean()) if top.any() else None,
                             "mean_net_after_cost_30_bps": float((top_signed - 30).mean()) if top.any() else None,
                             "mean_net_after_cost_14_bps": float((top_signed - 14).mean()) if top.any() else None,
                             "mean_net_after_cost_7_bps": float((top_signed - 7).mean()) if top.any() else None,
                             "confidence_cutoff_abs_pred_bps": float(threshold)}
        fold_row["four_hour_cost_backtest"] = {"non_overlapping_windows": len(choose),
                                                 "predicted_sign": cost_runs,
                                                 "confidence_top_decile": confidence_report,
                                                 "baselines": baseline}
        # Long-only volatility-target sizing on each 15m decision. The model forecast
        # and target are both four-hour realized volatility in bps; the simple baseline
        # annualizes trailing 24h RMS down to the same four-hour horizon.
        local_times = times[test_mask]
        test_indices = np.where(test_mask)[0]
        keep = []
        next_close = []
        next_log_returns = []
        prior_24h_vol = []
        for local_i, timestamp in enumerate(local_times):
            end_time = int(timestamp) + 15 * MINUTE_MS
            if close_by_ms.get(end_time) is None:
                continue
            if not all((int(timestamp) + minute * MINUTE_MS) in minute_opens for minute in range(15)):
                continue
            rv_past = past_24h_rv_as_4h(close_by_ms, int(timestamp))
            if rv_past is None or not math.isfinite(rv_past):
                continue
            keep.append(local_i)
            next_close.append(end_time)
            next_log_returns.append(math.log(close_by_ms[end_time] / close_by_ms[int(timestamp)]))
            prior_24h_vol.append(rv_past)
        keep = np.asarray(keep, dtype=np.int64)
        test_model_rv = horizon_model_predictions["rv_4h"][keep]
        test_actual_rv = target["rv_4h"][test_mask][keep]
        test_times_kept = local_times[keep]
        test_log_returns = np.asarray(next_log_returns, dtype=np.float64)
        train_model_rv = horizon_model_predictions["rv_4h_train"]
        train_rv_target = target["rv_4h"][train_mask]
        target_vol_median = float(np.median(train_rv_target))
        train_prediction_cuts = np.quantile(train_model_rv, [0.2, 0.4, 0.6, 0.8])
        model_vol_bins = np.searchsorted(train_prediction_cuts, test_model_rv, side="right")
        model_volatility_bins = []
        for bin_id in range(5):
            mask = model_vol_bins == bin_id
            model_volatility_bins.append({
                "bin": bin_id + 1,
                "train_prediction_lower_bound_bps": None if bin_id == 0 else float(train_prediction_cuts[bin_id - 1]),
                "train_prediction_upper_bound_bps": None if bin_id == 4 else float(train_prediction_cuts[bin_id]),
                "count": int(mask.sum()),
                "mean_predicted_rv_4h_bps": float(test_model_rv[mask].mean()) if mask.any() else None,
                "mean_actual_rv_4h_bps": float(test_actual_rv[mask].mean()) if mask.any() else None,
            })
        valid_bin_means = [row["mean_actual_rv_4h_bps"] for row in model_volatility_bins]
        nonempty_means = [value for value in valid_bin_means if value is not None]
        high_low_ratio = (nonempty_means[-1] / nonempty_means[0]
                          if len(nonempty_means) >= 2 and nonempty_means[0] > 0 else None)
        strategy_positions = {
            "S0_buy_and_hold": np.ones(len(keep), dtype=np.float64),
            "S1_flat": np.zeros(len(keep), dtype=np.float64),
            "S2_fixed_half": np.full(len(keep), 0.5, dtype=np.float64),
        }
        prior_vol = np.asarray(prior_24h_vol, dtype=np.float64)
        predicted_vol = np.maximum(test_model_rv, 1e-6)
        for strategy, denominator in (("S3_past24h", prior_vol), ("S4_model4h", predicted_vol)):
            for multiplier in (0.75, 1.0, 1.25):
                raw = np.clip(target_vol_median * multiplier / np.maximum(denominator, 1e-6), 0.0, 1.0)
                suffix = f"x{multiplier:.2f}"
                strategy_positions[f"{strategy}_{suffix}"] = make_limited_positions(raw, deadzone=False)
                strategy_positions[f"{strategy}_{suffix}_deadzone"] = make_limited_positions(raw, deadzone=True)
        fold_volatility = {
            "decision_period_minutes": 15,
            "four_hour_target_vol_median_train_bps": target_vol_median,
            "target_multipliers": [0.75, 1.0, 1.25],
            "baseline_trailing_24h_rv_scaled_to_4h": True,
            "positions": {},
            "model_prediction_bins": model_volatility_bins,
            "model_prediction_high_low_actual_rv_ratio": high_low_ratio,
        }
        fold_row["volatility_target_portfolio"] = fold_volatility
        fold_returns_for_aggregate = {}
        for strategy_name, positions in strategy_positions.items():
            fold_volatility["positions"][strategy_name] = {}
            fold_returns_for_aggregate[strategy_name] = {}
            for cost in (14.0, 7.0):
                score, step_returns = portfolio_metrics(test_log_returns, positions, cost)
                fold_volatility["positions"][strategy_name][str(int(cost))] = score
                fold_returns_for_aggregate[strategy_name][str(int(cost))] = {
                    "step_returns": step_returns.tolist(), "positions": positions.tolist()}
        fold_row["volatility_target_portfolio"]["kept_15m_decisions"] = int(len(keep))
        fold_row["volatility_target_portfolio"]["masked_15m_decisions"] = int(len(test_mask) - len(keep))
        fold_row["volatility_target_portfolio"]["_aggregate_series"] = fold_returns_for_aggregate
        folds.append(fold_row)
    # Aggregate non-overlapping 4h strategy returns across monthly folds.
    volatility_aggregate = {}
    strategy_keys = list(folds[0]["volatility_target_portfolio"]["_aggregate_series"]) if folds else []
    for strategy_name in strategy_keys:
        volatility_aggregate[strategy_name] = {}
        for cost in ("14", "7"):
            returns = np.concatenate([np.asarray(f["volatility_target_portfolio"]["_aggregate_series"][strategy_name][cost]["step_returns"]) for f in folds])
            positions = np.concatenate([np.asarray(f["volatility_target_portfolio"]["_aggregate_series"][strategy_name][cost]["positions"]) for f in folds])
            # Step returns already include each fold's entry/exit cost; aggregate NAV
            # metrics directly without adding a second boundary charge.
            equity = np.cumprod(1.0 + returns)
            peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
            dd = equity / peaks - 1.0
            std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
            sharpe = float(returns.mean() / std * math.sqrt(365 * 24 * 4)) if std > 1e-12 else None
            n_years = len(returns) / (365 * 24 * 4)
            total_turnover = sum(f["volatility_target_portfolio"]["positions"][strategy_name][cost]["annualized_turnover_position_units"] * (f["volatility_target_portfolio"]["positions"][strategy_name][cost]["periods_15m"] / (365 * 24 * 4)) for f in folds)
            volatility_aggregate[strategy_name][cost] = {
                "periods_15m": int(len(returns)),
                "net_total_return_pct": float((equity[-1] - 1.0) * 100.0) if len(equity) else 0.0,
                "annualized_sharpe": sharpe,
                "max_drawdown_pct": float(dd.min() * 100.0) if len(dd) else 0.0,
                "annualized_turnover_position_units": float(total_turnover / n_years) if n_years > 0 else 0.0,
                "mean_position": float(positions.mean()) if len(positions) else 0.0,
                "folds_sharpe_higher_than_S0": sum(f["volatility_target_portfolio"]["positions"][strategy_name][cost]["annualized_sharpe"] is not None and f["volatility_target_portfolio"]["positions"][strategy_name][cost]["annualized_sharpe"] > f["volatility_target_portfolio"]["positions"]["S0_buy_and_hold"][cost]["annualized_sharpe"] for f in folds),
                "folds_max_drawdown_at_least_30pct_lower_than_S0": sum(abs(f["volatility_target_portfolio"]["positions"][strategy_name][cost]["max_drawdown_pct"]) <= 0.70 * abs(f["volatility_target_portfolio"]["positions"]["S0_buy_and_hold"][cost]["max_drawdown_pct"]) for f in folds),
            }
    acceptance_by_cost = {}
    for cost in ("14", "7"):
        base_summary = volatility_aggregate["S0_buy_and_hold"][cost]
        strategies = {}
        for strategy_name in ("S3_past24h_x1.00", "S4_model4h_x1.00"):
            aggregate = volatility_aggregate[strategy_name][cost]
            sharpe_wins = 0
            drawdown_wins = 0
            both_wins = 0
            for f in folds:
                candidate = f["volatility_target_portfolio"]["positions"][strategy_name][cost]
                base = f["volatility_target_portfolio"]["positions"]["S0_buy_and_hold"][cost]
                sw = candidate["annualized_sharpe"] is not None and base["annualized_sharpe"] is not None and candidate["annualized_sharpe"] > base["annualized_sharpe"]
                dw = abs(candidate["max_drawdown_pct"]) <= 0.70 * abs(base["max_drawdown_pct"])
                sharpe_wins += int(sw)
                drawdown_wins += int(dw)
                both_wins += int(sw and dw)
            passed = (aggregate["annualized_sharpe"] is not None and base_summary["annualized_sharpe"] is not None
                      and aggregate["annualized_sharpe"] > base_summary["annualized_sharpe"]
                      and abs(aggregate["max_drawdown_pct"]) <= 0.70 * abs(base_summary["max_drawdown_pct"])
                      and both_wins >= 6)
            strategies[strategy_name] = {"aggregate_sharpe_higher_than_S0": aggregate["annualized_sharpe"] is not None and base_summary["annualized_sharpe"] is not None and aggregate["annualized_sharpe"] > base_summary["annualized_sharpe"],
                                         "aggregate_max_drawdown_reduced_at_least_30pct_vs_S0": abs(aggregate["max_drawdown_pct"]) <= 0.70 * abs(base_summary["max_drawdown_pct"]),
                                         "folds_sharpe_higher_than_S0": sharpe_wins,
                                         "folds_drawdown_reduced_at_least_30pct_vs_S0": drawdown_wins,
                                         "folds_both_conditions": both_wins,
                                         "passed": passed}
        acceptance_by_cost[cost] = strategies
    s4_beats_s3 = {cost: sum(
        f["volatility_target_portfolio"]["positions"]["S4_model4h_x1.00"][cost]["annualized_sharpe"] is not None
        and f["volatility_target_portfolio"]["positions"]["S3_past24h_x1.00"][cost]["annualized_sharpe"] is not None
        and f["volatility_target_portfolio"]["positions"]["S4_model4h_x1.00"][cost]["annualized_sharpe"] > f["volatility_target_portfolio"]["positions"]["S3_past24h_x1.00"][cost]["annualized_sharpe"]
        for f in folds) for cost in ("14", "7")}
    s4_keep = all(value >= 6 for value in s4_beats_s3.values())
    for f in folds:
        f["volatility_target_portfolio"].pop("_aggregate_series", None)
    result = {"schema": "laya_v1_nonlinear_walkforward_v1", "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "source": "Binance Vision BTCUSDT UM 1m; optional daily metrics; Funding from same UM monthly archive",
              "model": "small MLP 64-32-1, AdamW, 24 epochs, monthly expanding walk-forward",
              "months": test_months, "fold_count": len(folds), "samples": len(times),
              "features_without_external": len(source_feature_names),
              "external_metrics_covered_rows": metric_count,
              "external_columns": ext_names,
              "targets": {"returns": "1h, 4h, 1d log return bps",
                          "realized_volatility": "sqrt(sum of future 1m squared log returns), bps",
                          "large_move": "abs(horizon return) > 30 bps"},
              "walk_forward_folds": folds, "single_feature_ic_by_fold": per_fold_single_ic,
              "volatility_target_portfolio_aggregate": volatility_aggregate,
              "volatility_target_acceptance": {
                  "fixed_multiplier": "x1.00",
                  "by_round_trip_cost_bps": acceptance_by_cost,
                  "S4_folds_sharpe_higher_than_S3": s4_beats_s3,
                  "keep_model_S4": s4_keep,
                  "S4_vs_S3_verdict": "retain model forecast" if s4_keep else "simple baseline sufficient"},
              "external_metrics_manifest": str(args.metrics) if args.metrics else None,
              "cost_note": "Reports requested 30, 7 bps plus 14 bps mathematically implied by 5+2 bps on each of entry and exit sides.",
              "funding_and_metrics_are_asof": True, "ppo_updated": False,
              "incomplete_aggregates_masked": incomplete}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    concise_folds = [{"month": row["test_month"],
                      "return_ic": {h: row["models"]["return"][h]["ic"] for h in HORIZONS},
                      "return_accuracy": {h: row["models"]["return"][h]["accuracy"] for h in HORIZONS},
                      "volatility_ic": {h: row["models"]["realized_volatility"][h]["ic"] for h in HORIZONS},
                      "large_move_top_decile": {h: row["models"]["abs_return_gt_30bps"][h]["top_decile_actual_positive_rate"] for h in HORIZONS},
                      "return_confidence_top_decile_net_14bps": {
                          h: row["return_confidence_top_decile"][h]["mean_net_after_cost_bps"]["14"]
                          for h in HORIZONS},
                      "four_hour_top_decile_mean_net_14bps": row["four_hour_cost_backtest"]["confidence_top_decile"]["mean_net_after_cost_14_bps"]}
                     for row in folds]
    print(json.dumps({"event": "laya_nonlinear_walkforward_complete", "output": str(args.output),
                      "fold_count": len(folds), "samples": len(times),
                      "external_metrics_covered_rows": metric_count,
                      "per_fold_summary": concise_folds,
                      "ppo_updated": False}, sort_keys=True), flush=True)
    return 0


def pd_ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    output = np.empty_like(values, dtype=np.float64)
    output[0] = values[0]
    for index in range(1, len(values)):
        output[index] = alpha * values[index] + (1.0 - alpha) * output[index - 1]
    return output


if __name__ == "__main__":
    raise SystemExit(main())
