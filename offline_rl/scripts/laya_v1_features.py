#!/usr/bin/env python3
"""Build leak-safe V1 multi-frequency feature windows from laya_v1_market_data.py.

Missing timestamps remain masked. This script produces inputs and split manifests,
not action labels and not a trained model.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from laya_v1_market_data import Bar, open_store


MINUTE_MS = 60_000
FREQUENCIES = {"1m": 1, "15m": 15, "1h": 60, "4h": 240}
DEFAULT_LOOKBACKS = {"1m": 60, "15m": 48, "1h": 24, "4h": 6}
FEATURE_NAMES = (
    "log_return_bps", "range_bps", "body_bps", "upper_wick_bps",
    "lower_wick_bps", "log_quote_volume", "log_trade_count",
    "taker_buy_quote_imbalance",
)


@dataclass(frozen=True)
class Candle:
    close_ms: int
    open: float
    high: float
    low: float
    close: float
    quote_volume: float
    trade_count: int
    taker_buy_quote: float


def load_bars(db: sqlite3.Connection, market: str) -> list[Bar]:
    rows = db.execute("""
      SELECT open_ms,open,high,low,close,base_volume,quote_volume,trade_count,
             taker_buy_base,taker_buy_quote,source_count,duplicate_count
      FROM canonical_bars WHERE market=? AND conflict=0 ORDER BY open_ms
    """, (market,)).fetchall()
    return [Bar(market, int(r[0]), *[float(x) for x in r[1:7]], int(r[7]),
                float(r[8]), float(r[9]), int(r[10]), int(r[11])) for r in rows]


def candle_from_bar(bar: Bar) -> Candle:
    return Candle(bar.close_ms, bar.open, bar.high, bar.low, bar.close,
                  bar.quote_volume, bar.trade_count, bar.taker_buy_quote)


def aggregate_complete(bars: list[Bar], interval_minutes: int) -> tuple[dict[int, Candle], int]:
    """Aggregate only UTC-aligned buckets with every contiguous 1m constituent."""
    span = interval_minutes * MINUTE_MS
    buckets: dict[int, list[Bar]] = {}
    for bar in bars:
        bucket = bar.open_ms // span
        buckets.setdefault(bucket, []).append(bar)
    out: dict[int, Candle] = {}
    incomplete = 0
    for bucket, members in buckets.items():
        members.sort(key=lambda x: x.open_ms)
        if (len(members) != interval_minutes or
                any(b.open_ms - a.open_ms != MINUTE_MS for a, b in zip(members, members[1:]))):
            incomplete += 1
            continue
        out[(bucket + 1) * span] = Candle(
            (bucket + 1) * span, members[0].open,
            max(b.high for b in members), min(b.low for b in members), members[-1].close,
            sum(b.quote_volume for b in members), sum(b.trade_count for b in members),
            sum(b.taker_buy_quote for b in members),
        )
    return out, incomplete


def make_features(current: Candle | None, previous: Candle | None, span_ms: int) -> list[float] | None:
    if current is None or previous is None or previous.close_ms != current.close_ms - span_ms:
        return None
    if current.quote_volume <= 0 or not (0 <= current.taker_buy_quote <= current.quote_volume):
        return None
    values = [
        math.log(current.close / previous.close) * 10_000.0,
        math.log(current.high / current.low) * 10_000.0,
        math.log(current.close / current.open) * 10_000.0,
        math.log(current.high / max(current.open, current.close)) * 10_000.0,
        math.log(min(current.open, current.close) / current.low) * 10_000.0,
        math.log1p(current.quote_volume),
        math.log1p(current.trade_count),
        2.0 * current.taker_buy_quote / current.quote_volume - 1.0,
    ]
    return values if all(math.isfinite(x) for x in values) else None


def build_series(bars: list[Bar]) -> tuple[dict[str, dict[int, Candle]], dict[str, int]]:
    series: dict[str, dict[int, Candle]] = {"1m": {b.close_ms: candle_from_bar(b) for b in bars}}
    incomplete: dict[str, int] = {}
    for name, minutes in FREQUENCIES.items():
        if name == "1m":
            continue
        series[name], incomplete[name] = aggregate_complete(bars, minutes)
    return series, incomplete


def decisions_from_series(series: dict[str, dict[int, Candle]]) -> list[int]:
    # The 15m decision grid consists only of complete, contiguous USDM bars.
    return sorted(series["15m"])


def split_ranges(decisions: list[int]) -> dict[str, list[int]]:
    n = len(decisions)
    i60, i80 = int(n * 0.60), int(n * 0.80)
    return {"train": decisions[:i60], "validation": decisions[i60:i80],
            "sealed_forward": decisions[i80:]}


def gap_report(bars: list[Bar]) -> dict:
    ordered = sorted(bar.open_ms for bar in bars)
    gaps = []
    for left, right in zip(ordered, ordered[1:]):
        missing = (right - left) // MINUTE_MS - 1
        if missing > 0:
            gaps.append({"first_missing_open_ms": left + MINUTE_MS,
                         "last_missing_open_ms": right - MINUTE_MS,
                         "missing_minutes": missing})
    return {
        "gap_runs": len(gaps),
        "missing_minutes_total": sum(row["missing_minutes"] for row in gaps),
        "largest_gap_minutes": max((row["missing_minutes"] for row in gaps), default=0),
        "intervals": gaps,
    }


def make_sample(decision: int, series: dict[str, dict[int, Candle]],
                lookbacks: dict[str, int], minute_opens: set[int]) -> dict:
    inputs: dict[str, list[list[float] | None]] = {}
    masks: dict[str, list[bool]] = {}
    valid_counts: dict[str, int] = {}
    endpoints: dict[str, bool] = {}
    for name, minutes in FREQUENCIES.items():
        span = minutes * MINUTE_MS
        # Higher-frequency bars are aligned to the most recent boundary already closed.
        end = decision if name in ("1m", "15m") else decision // span * span
        length = lookbacks[name]
        values: list[list[float] | None] = []
        mask: list[bool] = []
        for j in range(length):
            close_ms = end - (length - 1 - j) * span
            current = series[name].get(close_ms)
            previous = series[name].get(close_ms - span)
            vector = make_features(current, previous, span)
            values.append(vector)
            mask.append(vector is not None)
        inputs[name] = values
        masks[name] = mask
        valid_counts[name] = sum(mask)
        endpoints[name] = bool(mask[-1]) if mask else False
    target_complete = all(decision + i * MINUTE_MS in minute_opens for i in range(60))
    return {
        "decision_time_ms": decision,
        "frequencies": inputs,
        "attention_masks": masks,
        "valid_token_counts": valid_counts,
        "latest_token_available": endpoints,
        "future_1h_window_complete": target_complete,
    }


def is_usable(sample: dict, lookbacks: dict[str, int], min_valid_fraction: float) -> bool:
    return all(sample["valid_token_counts"][name] / lookbacks[name] >= min_valid_fraction
               for name in FREQUENCIES) and sample["future_1h_window_complete"]


def window_threshold_counts(sample: dict, lookbacks: dict[str, int],
                            thresholds: tuple[float, ...]) -> list[float]:
    return [threshold for threshold in thresholds
            if sample["future_1h_window_complete"] and all(
                sample["valid_token_counts"][name] / lookbacks[name] >= threshold
                for name in FREQUENCIES)]


def boundary_purged(split: dict[str, list[int]]) -> dict[str, list[int]]:
    result = {name: list(times) for name, times in split.items()}
    for earlier, later in (("train", "validation"), ("validation", "sealed_forward")):
        if result[later]:
            boundary = result[later][0]
            result[earlier] = [t for t in result[earlier] if t + 60 * MINUTE_MS <= boundary]
    return result


def new_scaler_accumulator() -> tuple[dict, dict, dict]:
    sums = {name: [0.0] * len(FEATURE_NAMES) for name in FREQUENCIES}
    sums2 = {name: [0.0] * len(FEATURE_NAMES) for name in FREQUENCIES}
    counts = {name: [0] * len(FEATURE_NAMES) for name in FREQUENCIES}
    return sums, sums2, counts


def add_scaler_sample(accumulator: tuple[dict, dict, dict], sample: dict) -> None:
    sums, sums2, counts = accumulator
    for name in FREQUENCIES:
        for vector in sample["frequencies"][name]:
            if vector is None:
                continue
            for i, value in enumerate(vector):
                sums[name][i] += value
                sums2[name][i] += value * value
                counts[name][i] += 1


def finish_scaler(accumulator: tuple[dict, dict, dict]) -> dict:
    sums, sums2, counts = accumulator
    scaler = {}
    for name in FREQUENCIES:
        scaler[name] = {}
        for i, feature in enumerate(FEATURE_NAMES):
            n = counts[name][i]
            if not n:
                raise ValueError(f"no unmasked training values for {name}.{feature}")
            mean = sums[name][i] / n
            variance = max(0.0, sums2[name][i] / n - mean * mean)
            std = math.sqrt(variance) or 1.0
            scaler[name][feature] = {"mean": mean, "std": std, "training_values": n}
    return scaler


def apply_scaler(sample: dict, scaler: dict) -> dict:
    scaled = dict(sample)
    scaled["frequencies"] = {}
    for name in FREQUENCIES:
        out = []
        for vector in sample["frequencies"][name]:
            if vector is None:
                out.append(None)
            else:
                out.append([
                    (value - scaler[name][feature]["mean"]) / scaler[name][feature]["std"]
                    for feature, value in zip(FEATURE_NAMES, vector, strict=True)
                ])
        scaled["frequencies"][name] = out
    return scaled


def write_jsonl(path: Path, samples: Iterable[dict], scaler: dict) -> tuple[int, int | None, int | None]:
    count = 0
    first_time = last_time = None
    with path.open("w", encoding="utf-8") as out:
        for sample in samples:
            out.write(json.dumps(apply_scaler(sample, scaler), separators=(",", ":")) + "\n")
            count += 1
            ts = sample["decision_time_ms"]
            first_time = ts if first_time is None else first_time
            last_time = ts
    return count, first_time, last_time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-valid-fraction", type=float, default=0.75,
                        help="candidate threshold per frequency; compare on validation, never sealed")
    parser.add_argument("--lookback-1m", type=int, default=DEFAULT_LOOKBACKS["1m"])
    parser.add_argument("--lookback-15m", type=int, default=DEFAULT_LOOKBACKS["15m"])
    parser.add_argument("--lookback-1h", type=int, default=DEFAULT_LOOKBACKS["1h"])
    parser.add_argument("--lookback-4h", type=int, default=DEFAULT_LOOKBACKS["4h"])
    args = parser.parse_args()
    if not 0 < args.min_valid_fraction <= 1:
        parser.error("--min-valid-fraction must be in (0, 1]")
    lookbacks = {"1m": args.lookback_1m, "15m": args.lookback_15m,
                 "1h": args.lookback_1h, "4h": args.lookback_4h}
    if any(x <= 0 for x in lookbacks.values()):
        parser.error("lookback lengths must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    db = open_store(args.state_db)
    try:
        bars = load_bars(db, "usdm")
    finally:
        db.close()
    if not bars:
        raise SystemExit("No usable USDM bars in cache. Run laya_v1_market_data.py first.")
    series, incomplete = build_series(bars)
    decisions = decisions_from_series(series)
    splits = split_ranges(decisions)
    purged = boundary_purged(splits)
    minute_opens = {bar.open_ms for bar in bars}

    # First pass fits normalization only on usable, purged training-window tokens.
    train_times = set(purged["train"])
    split_for_time = {t: name for name, times in purged.items() for t in times}
    thresholds = (0.25, 0.50, 0.75, 0.90)
    sensitivity = {name: {str(t): 0 for t in thresholds} for name in purged}
    scaler_accumulator = new_scaler_accumulator()
    histograms = {name: Counter() for name in FREQUENCIES}
    training_usable_count = 0
    decision_mask_path = args.output_dir / "decision_masks.jsonl"
    with decision_mask_path.open("w", encoding="utf-8") as mask_out:
        for t in decisions:
            sample = make_sample(t, series, lookbacks, minute_opens)
            for name in FREQUENCIES:
                histograms[name][sample["valid_token_counts"][name]] += 1
            split_name = split_for_time.get(t)
            if split_name:
                for threshold in window_threshold_counts(sample, lookbacks, thresholds):
                    sensitivity[split_name][str(threshold)] += 1
            usable = is_usable(sample, lookbacks, args.min_valid_fraction)
            mask_out.write(json.dumps({
                "decision_time_ms": t,
                "attention_masks": sample["attention_masks"],
                "valid_token_counts": sample["valid_token_counts"],
                "future_1h_window_complete": sample["future_1h_window_complete"],
                "usable_candidate": usable,
            }, separators=(",", ":")) + "\n")
            if t in train_times and usable:
                training_usable_count += 1
                add_scaler_sample(scaler_accumulator, sample)
    if training_usable_count == 0:
        report = {
            "schema": "laya_v1_incremental_feature_windows",
            "version": 1,
            "source": "USDM only; Spot disabled because mounted captures contain no market frames",
            "status": "no_training_windows_at_requested_valid_fraction",
            "decision_count_before_masks": len(decisions),
            "features_per_frequency": list(FEATURE_NAMES),
            "lookbacks_bars": lookbacks,
            "decision_mask_jsonl": str(decision_mask_path),
            "minimum_valid_fraction_per_frequency": args.min_valid_fraction,
            "usable_windows_by_valid_fraction": sensitivity,
            "token_valid_count_histograms": {name: dict(sorted(c.items())) for name,c in histograms.items()},
            "usdm_minute_gaps": gap_report(bars),
            "incomplete_aggregates_masked": incomplete,
            "splits_after_1h_boundary_purge": {name: len(times) for name,times in purged.items()},
            "labels_or_model_training": "not produced",
        }
        report_path = args.output_dir / "feature_manifest.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"event":"laya_v1_feature_window_audit_only",
                          "manifest":str(report_path),
                          "usable_windows_by_valid_fraction":sensitivity,
                          "requested_min_valid_fraction":args.min_valid_fraction},
                         ensure_ascii=False,sort_keys=True),flush=True)
        return 0
    scaler = finish_scaler(scaler_accumulator)

    split_counts = {}
    for name in ("train", "validation", "sealed_forward"):
        eligible_times = [t for t in purged[name]
                          if is_usable(make_sample(t, series, lookbacks, minute_opens),
                                       lookbacks, args.min_valid_fraction)]
        eligible_samples = (make_sample(t, series, lookbacks, minute_opens)
                            for t in eligible_times)
        path = args.output_dir / f"{name}_features.jsonl"
        count, first_time, last_time = write_jsonl(path, eligible_samples, scaler)
        split_counts[name] = {
            "candidate_after_boundary_purge": len(purged[name]),
            "usable_after_window_and_1h_target_masks": count,
            "features_path": str(path),
            "first_decision_ms": first_time,
            "last_decision_ms": last_time,
        }

    # Sealed rows contain features and masks only, never forward returns or outcome labels.
    report = {
        "schema": "laya_v1_incremental_feature_windows",
        "version": 1,
        "source": "USDM only; Spot disabled because mounted captures contain no market frames",
        "decision_interval_minutes": 15,
        "target_horizon_minutes": 60,
        "features_per_frequency": list(FEATURE_NAMES),
        "feature_channels": len(FEATURE_NAMES),
        "lookbacks_bars": lookbacks,
        "lookback_defaults_are_provisional": True,
        "minimum_valid_fraction_per_frequency": args.min_valid_fraction,
        "normalization": "mean/std fit only on usable purged training-window tokens",
        "missing_data": "None plus per-frequency attention mask; never forward-filled or interpolated",
        "incomplete_aggregates_masked": incomplete,
        "usdm_minute_gaps": gap_report(bars),
        "decision_count_before_masks": len(decisions),
        "decision_mask_jsonl": str(decision_mask_path),
        "decision_mask_totals": {
            "all_frequency_windows_usable": sum(sensitivity[name][str(args.min_valid_fraction)] for name in sensitivity)
            if str(args.min_valid_fraction) in sensitivity["train"] else training_usable_count,
        },
        "token_valid_count_histograms": {name: dict(sorted(c.items())) for name,c in histograms.items()},
        "usable_windows_by_valid_fraction": sensitivity,
        "splits": split_counts,
        "labels_or_model_training": "not produced",
    }
    report_path = args.output_dir / "feature_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "laya_v1_feature_windows_complete",
                      "manifest": str(report_path), "splits": split_counts,
                      "lookbacks_bars": lookbacks,
                      "min_valid_fraction": args.min_valid_fraction},
                     ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
