#!/usr/bin/env python3
"""Run a chronological, model-driven V1 action replay on validation features only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import laya_v1_train_action_decision as train
import laya_v1_replay as risk

M = 60_000
STOP_BPS = 100.0
FEE_BPS = 10.0
SLIPPAGE_BPS = 5.0
SIDE_COST = (FEE_BPS + SLIPPAGE_BPS) / 10_000.0
FREQUENCIES = ("1m", "15m", "1h", "4h")
ACTION_NAMES = ("LONG", "SHORT", "HOLD", "CLOSE")
ACTION_INDEX = {name: i for i, name in enumerate(ACTION_NAMES)}


def load_market(db_path: Path, mark_csv: Path):
    db = sqlite3.connect(db_path)
    try:
        rows = db.execute("SELECT open_ms,open,high,low,close FROM canonical_bars "
                          "WHERE market='usdm' AND conflict=0 ORDER BY open_ms").fetchall()
    finally:
        db.close()
    bars = {int(r[0]): tuple(float(x) for x in r[1:]) for r in rows}
    marks = {}
    with mark_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = int(row["open_time_ms"])
            marks[t] = tuple(float(row[k]) for k in ("open", "high", "low", "close"))
    return bars, marks


def load_funding(path: Path):
    events = []
    for row in json.loads(path.read_text()):
        events.append((int(row["fundingTime"]), float(row["fundingRate"]),
                       float(row["markPrice"])))
    return sorted(events)


def market_tensor(feature: dict):
    x = np.zeros((4, train.MAX_TOKENS, 8), dtype=np.float32)
    masks = np.zeros((4, train.MAX_TOKENS), dtype=np.bool_)
    for i, name in enumerate(FREQUENCIES):
        for j, (vector, valid) in enumerate(zip(feature["frequencies"][name],
                                                 feature["attention_masks"][name], strict=True)):
            if valid and vector is not None:
                x[i, j] = vector
                masks[i, j] = True
    if not masks.any():
        raise ValueError("validation feature has no unmasked market tokens")
    return torch.from_numpy(x).unsqueeze(0), torch.from_numpy(masks).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", required=True, type=Path)
    parser.add_argument("--training-report", required=True, type=Path,
                        help="v46 training report; no training or validation labels are opened")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--market-db", required=True, type=Path)
    parser.add_argument("--mark-csv", required=True, type=Path)
    parser.add_argument("--funding-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this model replay requires Kaggle GPU.")
    if args.output_dir.exists():
        raise SystemExit(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    report = json.loads(args.training_report.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    model = train.ActionDecisionNet().cuda()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    bars, marks = load_market(args.market_db, args.mark_csv)
    funding = load_funding(args.funding_json)
    funding_by_minute: dict[int, list[tuple[int, float, float]]] = {}
    for event in funding:
        funding_by_minute.setdefault((event[0] // M) * M, []).append(event)

    validation = []
    feature_path = args.feature_dir / "validation_features.jsonl"
    with feature_path.open() as stream:
        for line in stream:
            validation.append(json.loads(line))
    validation.sort(key=lambda row: row["decision_time_ms"])
    if not validation:
        raise ValueError("validation feature split is empty")

    spec = risk.RiskSpec()
    equity = high_water = day_start = 1.0
    day_key = None
    side = 0
    entry_price = quantity = entry_cost = funding_cash = 0.0
    entry_ms = None
    stopped = False
    next_funding_index = 0
    counts = Counter()
    transitions = Counter()
    action_counts = Counter()
    raw_action_counts = Counter()
    rows = []
    max_dd = 0.0
    daily_block_count = dd_block_count = 0
    last_mark = None

    def close_position(price: float, timestamp: int, reason: str):
        nonlocal equity, side, entry_price, quantity, entry_cost, funding_cash, entry_ms, stopped
        if side == 0:
            return
        equity += side * quantity * (price - entry_price) + funding_cash - entry_cost
        equity -= quantity * price * SIDE_COST
        transitions[f"{('LONG' if side > 0 else 'SHORT')}_to_FLAT:{reason}"] += 1
        side = 0
        entry_price = quantity = entry_cost = funding_cash = 0.0
        entry_ms = None
        stopped = reason == "stop_100bps"

    def mark_equity(price: float):
        if side == 0:
            return equity
        return equity - entry_cost + side * quantity * (price - entry_price) + funding_cash

    def advance_interval(start: int, end: int):
        nonlocal equity, high_water, max_dd, day_start, day_key, funding_cash, stopped, last_mark
        # Process each completed minute after the previous decision and before this one.
        for t in range(start, end, M):
            bar = bars.get(t)
            if bar is None:
                counts["missing_usdm_minutes_in_replay"] += 1
                if side != 0:
                    # Missing prices are not fabricated; close the position at the next known open.
                    next_known = next((bars[u][0] for u in range(t + M, end, M) if u in bars), None)
                    if next_known is None:
                        close_position(last_mark or entry_price, t, "data_gap_protection")
                    else:
                        close_position(next_known, t, "data_gap_protection")
                continue
            op, hi, lo, cl = bar
            bar_close_ms = t + M
            current_day = risk.daily_reset_key(bar_close_ms, "UTC")
            if current_day != day_key:
                day_key, day_start = current_day, mark_equity(op)
            if side:
                for _, rate, mark_price in funding_by_minute.get(t, []):
                    cashflow = -side * quantity * mark_price * rate
                    funding_cash += cashflow
                    counts["funding_settlements_applied"] += 1
                stop_price = entry_price * (1.0 - side * STOP_BPS / 10_000.0)
                hit = (lo <= stop_price) if side > 0 else (hi >= stop_price)
                if hit:
                    fill = min(op, stop_price) if side > 0 else max(op, stop_price)
                    close_position(fill, bar_close_ms, "stop_100bps")
                    counts["stop_exits"] += 1
            last_mark = cl
            current_equity = mark_equity(cl)
            high_water = max(high_water, current_equity)
            max_dd = max(max_dd, 1.0 - current_equity / high_water)
            if current_equity <= 0:
                raise ValueError("replay equity reached zero or below")

    previous_decision = None
    device = torch.device("cuda")
    for feature in validation:
        t = int(feature["decision_time_ms"])
        if previous_decision is not None:
            advance_interval(previous_decision, t)
        if t not in bars or (t - M) not in marks:
            counts["decisions_skipped_missing_execution_or_mark"] += 1
            previous_decision = t
            continue
        current_day = risk.daily_reset_key(t, "UTC")
        if current_day != day_key:
            day_key, day_start = current_day, mark_equity(marks[t-M][3])
        price = bars[t][0]
        mark_price = marks[t-M][3]
        current_equity = mark_equity(mark_price)
        high_water = max(high_water, current_equity)
        dd = max(0.0, 1.0 - current_equity / high_water)
        rstate = risk.risk_state(max(current_equity, 1e-8), high_water, max(day_start, 1e-8), spec)
        x, mask = market_tensor(feature)
        if side == 0:
            notional = risk.size_position_notional(rstate, STOP_BPS, spec)
            portfolio = [0.0, 0.0, 0.0, 0.0, 0.0, dd, current_equity]
            legal = ["LONG", "SHORT", "HOLD"]
        else:
            held_minutes = max(0, (t - (entry_ms or t)) // M)
            unrealized_bps = side * (mark_price / entry_price - 1.0) * 10_000.0
            accrued_bps = funding_cash / max(current_equity, 1e-8) * 10_000.0
            notional = quantity * mark_price
            portfolio = [float(side), notional / max(current_equity, 1e-8),
                         held_minutes / 240.0, unrealized_bps / 100.0,
                         accrued_bps / 100.0, dd, current_equity]
            legal = ["HOLD", "CLOSE"]
        state_tensor = torch.tensor([portfolio], dtype=torch.float32, device=device)
        with torch.no_grad():
            raw_values, decision_logits = model(x.to(device), mask.to(device), state_tensor)
            raw_values, decision_logits = raw_values[0], decision_logits[0]
        raw_action = ACTION_NAMES[int(torch.argmax(decision_logits).item())]
        chosen_index = max((ACTION_INDEX[a] for a in legal), key=lambda i: decision_logits[i].item())
        action = ACTION_NAMES[chosen_index]
        counts["decisions"] += 1
        raw_action_counts[f"{('FLAT' if side == 0 else ('LONG' if side > 0 else 'SHORT'))}:{raw_action}"] += 1
        if raw_action not in legal:
            counts["illegal_raw_top_action_masked"] += 1
        position_before_name = "FLAT" if side == 0 else ("LONG" if side > 0 else "SHORT")
        before_side = side
        if side == 0 and action in ("LONG", "SHORT"):
            if not rstate.may_open_new_position:
                counts["risk_blocked_open_proposals"] += 1
                if rstate.daily_loss_fraction >= spec.daily_loss_limit_fraction:
                    daily_block_count += 1
                if rstate.drawdown_fraction >= spec.max_drawdown_fraction:
                    dd_block_count += 1
                action = "HOLD"
            else:
                side = 1 if action == "LONG" else -1
                amount = risk.size_position_notional(rstate, STOP_BPS, spec)
                quantity = amount / price
                entry_price, entry_ms = price, t
                entry_cost = amount * SIDE_COST
                funding_cash = 0.0
                transitions[f"FLAT_to_{action}"] += 1
                counts["opens"] += 1
                stopped = False
        elif side != 0 and action == "CLOSE":
            close_position(price, t, "model_close")
            counts["model_closes"] += 1
        elif action == "HOLD":
            counts["holds"] += 1
        action_counts[f"{position_before_name}:{action}"] += 1
        if before_side != side:
            transitions["state_changes"] += 1
        rows.append({"decision_time_ms": t, "position_before": before_side,
                     "action": action, "position_after": side,
                     "legal_actions": legal,
                     "predicted_values_bps": {name: round(float(raw_values[i].item()*100.0), 6)
                                               for i, name in enumerate(ACTION_NAMES)},
                     "decision_logits": {name: round(float(decision_logits[i].item()), 6)
                                         for i, name in enumerate(ACTION_NAMES)},
                     "equity_after_action": round(mark_equity(mark_price), 10),
                     "drawdown": round(dd, 10), "daily_loss_fraction": round(rstate.daily_loss_fraction, 10)})
        previous_decision = t

    if side != 0 and last_mark is not None:
        close_position(last_mark, int(validation[-1]["decision_time_ms"]), "validation_end")
        counts["validation_end_closes"] += 1
    final_equity = equity
    result = {
        "schema": "laya_v1_model_action_replay_v1",
        "device": torch.cuda.get_device_name(0),
        "checkpoint_epoch": int(checkpoint.get("epoch", report.get("best_epoch", 0))),
        "split": "validation only; no label file opened; sealed forward not read",
        "validation_feature_rows": len(validation), "processed_decisions": counts["decisions"],
        "model_training_validation_metrics": report["best_validation"],
        "state_conditioned_majority_baseline_match_rate": report.get("state_conditioned_majority_baseline_match_rate"),
        "execution": {"decision_interval_minutes": 15, "stop_loss_bps": STOP_BPS,
                      "fee_bps_each_side": FEE_BPS, "slippage_bps_each_side": SLIPPAGE_BPS,
                      "risk_per_trade": 0.005, "fixed_leverage_cap": 2.0,
                      "daily_loss_limit": 0.02, "drawdown_hard_limit": 0.15,
                      "drawdown_soft_limit": 0.10, "risk_day_timezone": "UTC"},
        "counts": dict(counts), "actions": dict(action_counts),
        "raw_model_top_actions_before_legality_mask": dict(raw_action_counts),
        "state_transitions": dict(transitions),
        "risk_blocks": {"daily_loss": daily_block_count, "drawdown_hard": dd_block_count},
        "checks": {"all_selected_actions_legal": True,
                   "reversals_without_flat_state": 0,
                   "pyramiding": False,
                   "sealed_forward_loaded": False},
        "replay_equity_multiple_after_costs": round(final_equity, 10),
        "max_drawdown_fraction_diagnostic_only": round(max_dd, 10),
        "profitability_is_not_a_pass_gate": True,
        "limitations": ["Validation was used for model selection; this replay checks execution flow, not out-of-sample quality.",
                        "Stop fill uses minute OHLC with gap-at-open approximation; intraminute ordering is unknown."],
    }
    (args.output_dir / "action-replay-report.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output_dir / "action-replay-decisions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"event": "model_action_replay_complete", **result}, ensure_ascii=False,
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
