#!/usr/bin/env python3
"""Training-only V1 feature/label association and net-value cost drift summary."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

DAY_MS = 86_400_000
BLOCK_MS = 7 * DAY_MS
FREQUENCIES = ("1m", "15m", "1h", "4h")
FEATURE_NAMES = (
    "log_return_bps", "range_bps", "body_bps", "upper_wick_bps",
    "lower_wick_bps", "log_quote_volume", "log_trade_count",
    "taker_buy_quote_imbalance",
)
COMPONENTS = ("gross_price_bps", "funding_bps", "fee_cost_bps", "slippage_cost_bps")


def read_jsonl(path: Path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = mean(xs), mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    vx, vy = sum(x*x for x in dx), sum(y*y for y in dy)
    if vx <= 1e-20 or vy <= 1e-20:
        return None
    return sum(x*y for x, y in zip(dx, dy, strict=True)) / math.sqrt(vx * vy)


def describe(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": mean(values), "median": median(values),
            "positive_rate": sum(x > 0 for x in values) / len(values),
            "p10": sorted(values)[int((len(values)-1)*0.1)],
            "p90": sorted(values)[int((len(values)-1)*0.9)]}


def feature_summaries(row: dict) -> dict:
    result = {}
    for frequency in FREQUENCIES:
        vectors, masks = row["frequencies"][frequency], row["attention_masks"][frequency]
        valid = [vector for vector, mask in zip(vectors, masks, strict=True) if mask and vector is not None]
        if not valid:
            continue
        last = valid[-1]
        recent = valid[-4:]
        avg = [mean(vector[i] for vector in recent) for i in range(len(FEATURE_NAMES))]
        result[frequency] = {
            f"last:{name}": float(last[i]) for i, name in enumerate(FEATURE_NAMES)
        } | {
            f"mean4:{name}": float(avg[i]) for i, name in enumerate(FEATURE_NAMES)
        }
    return result


def residualized_correlations(rows: list[dict], action: str, target_key: str, feature: str):
    xs, ys, blocks = [], [], []
    for row in rows:
        if feature not in row["features"]:
            continue
        target = row["targets"][action][target_key]
        xs.append(row["features"][feature])
        ys.append(target)
        blocks.append(row["block"])
    raw = corr(xs, ys)
    x_groups, y_groups = defaultdict(list), defaultdict(list)
    for x, y, block in zip(xs, ys, blocks, strict=True):
        x_groups[block].append(x)
        y_groups[block].append(y)
    rx, ry = [], []
    for x, y, block in zip(xs, ys, blocks, strict=True):
        rx.append(x - mean(x_groups[block]))
        ry.append(y - mean(y_groups[block]))
    within = corr(rx, ry)
    by_block = {}
    for block in sorted(x_groups):
        by_block[str(block)] = {"n": len(x_groups[block]),
                                "r": corr(x_groups[block], y_groups[block])}
    return {"n": len(xs), "raw_r": raw, "within_7d_r": within, "by_block": by_block}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    feature_rows = {int(row["decision_time_ms"]): row for row in read_jsonl(args.features)}
    label_rows = list(read_jsonl(args.labels))
    if not label_rows:
        raise ValueError("training labels are empty")
    first_time = min(int(row["decision_time_ms"]) for row in label_rows)
    observations = []
    dropped = 0
    for label in label_rows:
        timestamp = int(label["decision_time_ms"])
        feature = feature_rows.get(timestamp)
        flat = next((state for state in label["states"] if int(state.get("position_side", 0)) == 0), None)
        if feature is None or flat is None:
            dropped += 1
            continue
        feature_values = feature_summaries(feature)
        values = flat["values_bps"]
        components = flat.get("values_components_bps", {})
        observations.append({
            "time": timestamp,
            "block": (timestamp - first_time) // BLOCK_MS,
            "features": {f"{freq}:{name}": value for freq, values_by_name in feature_values.items()
                         for name, value in values_by_name.items()},
            "targets": {action: {"net_bps": float(values[action]),
                                 "positive": int(float(values[action]) > 0)}
                        for action in ("LONG", "SHORT")},
            "components": components,
        })
    if not observations:
        raise ValueError("no exactly aligned usable train rows")

    correlation_summary = {}
    for frequency in FREQUENCIES:
        frequency_result = {}
        feature_names = [key for key in observations[0]["features"] if key.startswith(frequency + ":")]
        for action in ("LONG", "SHORT"):
            targets = {}
            for target_key in ("positive", "net_bps"):
                rows = []
                for name in feature_names:
                    metrics = residualized_correlations(observations, action, target_key, name)
                    rows.append({"feature": name.split(":", 1)[1], **metrics})
                rows.sort(key=lambda row: abs(row["within_7d_r"] or 0.0), reverse=True)
                targets[target_key] = rows[:5]
            frequency_result[action] = targets
        correlation_summary[frequency] = frequency_result

    blocks = defaultdict(lambda: {"times": [], "actions": {a: defaultdict(list) for a in ("LONG", "SHORT")}})
    for row in observations:
        block = blocks[row["block"]]
        block["times"].append(row["time"])
        for action in ("LONG", "SHORT"):
            block["actions"][action]["net_bps"].append(row["targets"][action]["net_bps"])
            block["actions"][action]["positive"].append(float(row["targets"][action]["positive"]))
            for component in COMPONENTS:
                value = row["components"].get(action, {}).get(component)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    block["actions"][action][component].append(float(value))
    time_summary = []
    for block_index, block in sorted(blocks.items()):
        time_summary.append({
            "block_index_from_train_start": block_index,
            "first_utc": datetime.fromtimestamp(min(block["times"])/1000, timezone.utc).isoformat(),
            "last_utc": datetime.fromtimestamp(max(block["times"])/1000, timezone.utc).isoformat(),
            "decisions": len(block["times"]),
            "actions": {action: {key: describe(values) for key, values in block["actions"][action].items()}
                        for action in ("LONG", "SHORT")},
        })

    result = {
        "event": "laya_v1_train_signal_cost_drift_complete",
        "scope": "training split only; validation and sealed-forward were not opened",
        "feature_summary": "per-frequency latest token and mean of last 4 valid tokens; features are train-fitted normalized values",
        "association": "Pearson r for flat-state positive-net label and continuous net bps; within_7d_r removes each 7-day block mean from both feature and target",
        "feature_rows": len(feature_rows), "label_rows": len(label_rows),
        "aligned_flat_rows": len(observations), "skipped_rows": dropped,
        "feature_target_associations": correlation_summary,
        "label_and_cost_components_by_7_day_block": time_summary,
        "cost_components": "gross price move + funding - entry/exit fee - entry/exit slippage = net; each reported in account-equity bps",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
