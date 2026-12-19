#!/usr/bin/env python3
"""Audit V1 train/validation feature-label alignment and hourly net-value drift."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

DAY_MS = 86_400_000
FREQUENCIES = ("1m", "15m", "1h", "4h")
ACTIONS = ("LONG", "SHORT")


def stamp(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def describe(values: list[float]) -> dict:
    return {"count": len(values), "mean_bps": mean(values) if values else None,
            "median_bps": median(values) if values else None,
            "p10_bps": quantile(values, 0.10), "p90_bps": quantile(values, 0.90),
            "positive": sum(v > 0 for v in values), "zero": sum(v == 0 for v in values),
            "negative": sum(v < 0 for v in values)}


def read_jsonl(path: Path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def audit_split(name: str, features_dir: Path, labels_dir: Path) -> dict:
    feature_path = features_dir / f"{name}_features.jsonl"
    label_path = labels_dir / f"{name}_labels.jsonl"
    features = list(read_jsonl(feature_path))
    labels = list(read_jsonl(label_path))
    feature_times = [int(row["decision_time_ms"]) for row in features]
    label_times = [int(row["decision_time_ms"]) for row in labels]
    feature_counter = Counter(feature_times)
    label_counter = Counter(label_times)
    feature_time_set = set(feature_times)
    label_time_set = set(label_times)
    duplicate_feature_times = sum(n - 1 for n in feature_counter.values() if n > 1)
    duplicate_label_times = sum(n - 1 for n in label_counter.values() if n > 1)
    aligned_times = feature_time_set & label_time_set
    orphan_labels = label_time_set - feature_time_set
    unlabeled_features = feature_time_set - label_time_set
    values_by_action = {action: [] for action in ACTIONS}
    by_block: dict[int, dict] = {}
    hold_rows = hold_nonzero = missing_flat_rows = 0
    state_rows = 0
    for label in labels:
        t = int(label["decision_time_ms"])
        flat_states = [state for state in label["states"] if int(state.get("position_side", 0)) == 0]
        state_rows += len(label["states"])
        if not flat_states:
            missing_flat_rows += 1
            continue
        values = flat_states[0]["values_bps"]
        hold_rows += 1
        hold_nonzero += int(float(values.get("HOLD", math.nan)) != 0.0)
        block = (t - min(label_times)) // (7 * DAY_MS) if label_times else 0
        item = by_block.setdefault(block, {"times": [], "values": {a: [] for a in ACTIONS}})
        item["times"].append(t)
        for action in ACTIONS:
            value = float(values[action])
            values_by_action[action].append(value)
            item["values"][action].append(value)

    time_bins = []
    for block in sorted(by_block):
        item = by_block[block]
        time_bins.append({"block_index_from_split_start": block,
                          "first_utc": stamp(min(item["times"])),
                          "last_utc": stamp(max(item["times"])),
                          "flat_decisions": len(item["times"]),
                          "actions": {a: describe(item["values"][a]) for a in ACTIONS}})

    feature_quality = {}
    for frequency in FREQUENCIES:
        counts = [int(row.get("valid_token_counts", {}).get(frequency, 0)) for row in features]
        endpoint = [bool(row.get("latest_token_available", {}).get(frequency, False)) for row in features]
        feature_quality[frequency] = {
            "mean_valid_tokens": mean(counts) if counts else None,
            "zero_valid_rows": sum(n == 0 for n in counts),
            "latest_token_available_rate": sum(endpoint) / len(endpoint) if endpoint else None,
        }
    sorted_feature_times = sorted(feature_times)
    sorted_label_times = sorted(label_times)
    return {
        "split": name,
        "feature_rows": len(features), "label_decision_rows": len(labels), "label_state_rows": state_rows,
        "feature_duplicate_timestamps": duplicate_feature_times,
        "label_duplicate_timestamps": duplicate_label_times,
        "feature_timestamps_not_monotonic": feature_times != sorted_feature_times,
        "label_timestamps_not_monotonic": label_times != sorted_label_times,
        "exactly_aligned_decision_timestamps": len(aligned_times),
        "label_timestamps_without_features": len(orphan_labels),
        "feature_timestamps_without_labels": len(unlabeled_features),
        "first_feature_utc": stamp(min(feature_times)) if feature_times else None,
        "last_feature_utc": stamp(max(feature_times)) if feature_times else None,
        "first_label_utc": stamp(min(label_times)) if label_times else None,
        "last_label_utc": stamp(max(label_times)) if label_times else None,
        "flat_rows_missing": missing_flat_rows,
        "flat_hold_label_rows": hold_rows,
        "flat_hold_nonzero_target_rows": hold_nonzero,
        "flat_action_values": {a: describe(values_by_action[a]) for a in ACTIONS},
        "flat_action_values_by_7_day_block": time_bins,
        "feature_coverage": feature_quality,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {
        "event": "laya_v1_label_signal_alignment_audit_complete",
        "scope": "train and validation only; sealed-forward files were not opened",
        "hourly_net_label": "fee/slippage/funding-adjusted action value in account bps; positive means > 0 bps",
        "splits": {name: audit_split(name, args.features_dir, args.labels_dir)
                   for name in ("train", "validation")},
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
