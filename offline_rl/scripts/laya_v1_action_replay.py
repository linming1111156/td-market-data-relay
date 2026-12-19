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
from statistics import mean, median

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


def numeric_summary(values):
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values), "nonpositive_count": sum(v <= 0 for v in values)}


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
    parser.add_argument("--entry-value-gate-bps", type=float, default=0.0,
                        help="Require the selected opening action to exceed HOLD by this predicted net-value edge (default: 0 bps).")
    parser.add_argument("--no-entry-value-gate", action="store_true",
                        help="Disable the opening value gate for an explicit decision-only comparison.")
    parser.add_argument("--entry-positive-probability-gate", type=float, default=None,
                        help="Use the positive-net-value head instead of value regression; require this probability (e.g. 0.5).")
    parser.add_argument("--action-source", choices=("decision", "value"), default="decision",
                        help="Select actions from the decision logits or directly from legal value estimates.")
    args = parser.parse_args()
    entry_value_gate_bps = None if args.no_entry_value_gate else args.entry_value_gate_bps
    positive_probability_gate = args.entry_positive_probability_gate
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
    entry_equity = 1.0
    entry_decision_action = None
    entry_predicted_value_bps = 0.0
    entry_value_edge_bps = 0.0
    entry_decision_margin = 0.0
    entry_positive_probability = 0.0
    stopped = False
    next_funding_index = 0
    counts = Counter()
    transitions = Counter()
    action_counts = Counter()
    raw_action_counts = Counter()
    decision_value_counts = Counter()
    decision_margins = []
    value_regrets = []
    entry_proposals = []
    completed_trades = []
    rows = []
    max_dd = 0.0
    daily_block_count = dd_block_count = 0
    last_mark = None

    def close_position(price: float, timestamp: int, reason: str):
        nonlocal equity, side, entry_price, quantity, entry_cost, funding_cash, entry_ms, stopped
        nonlocal entry_equity, entry_decision_action, entry_predicted_value_bps, entry_value_edge_bps
        nonlocal entry_decision_margin, entry_positive_probability
        if side == 0:
            return
        gross = side * quantity * (price - entry_price)
        exit_cost = quantity * price * SIDE_COST
        trade_net = gross + funding_cash - entry_cost - exit_cost
        equity += trade_net
        completed_trades.append({
            "side": "LONG" if side > 0 else "SHORT", "entry_time_ms": entry_ms,
            "exit_time_ms": timestamp, "exit_reason": reason,
            "entry_predicted_value_bps": entry_predicted_value_bps,
            "entry_value_edge_vs_hold_bps": entry_value_edge_bps,
            "entry_decision_logit_margin": entry_decision_margin,
            "entry_positive_value_probability": entry_positive_probability,
            "realized_net_bps_of_equity_at_entry": trade_net / max(entry_equity, 1e-8) * 10_000.0,
        })
        transitions[f"{('LONG' if side > 0 else 'SHORT')}_to_FLAT:{reason}"] += 1
        side = 0
        entry_price = quantity = entry_cost = funding_cash = 0.0
        entry_ms = None
        entry_equity = equity
        entry_decision_action = None
        entry_predicted_value_bps = entry_value_edge_bps = entry_decision_margin = 0.0
        entry_positive_probability = 0.0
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
            raw_values, decision_logits, positive_logits = model(x.to(device), mask.to(device), state_tensor)
            raw_values, decision_logits, positive_logits = raw_values[0], decision_logits[0], positive_logits[0]
            positive_probs = torch.sigmoid(positive_logits)
        raw_action = ACTION_NAMES[int(torch.argmax(decision_logits).item())]
        if args.action_source == "value":
            chosen_index = max((ACTION_INDEX[a] for a in legal), key=lambda i: raw_values[i].item())
        else:
            chosen_index = max((ACTION_INDEX[a] for a in legal), key=lambda i: decision_logits[i].item())
        action = ACTION_NAMES[chosen_index]
        value_index = max((ACTION_INDEX[a] for a in legal), key=lambda i: raw_values[i].item())
        value_action = ACTION_NAMES[value_index]
        legal_logit_values = sorted((float(decision_logits[ACTION_INDEX[a]].item()) for a in legal), reverse=True)
        decision_margin = legal_logit_values[0] - legal_logit_values[1] if len(legal_logit_values) > 1 else 0.0
        selected_value_bps = float(raw_values[chosen_index].item() * 100.0)
        value_top_bps = float(raw_values[value_index].item() * 100.0)
        value_regret_bps = max(0.0, value_top_bps - selected_value_bps)
        counts["decisions"] += 1
        raw_action_counts[f"{('FLAT' if side == 0 else ('LONG' if side > 0 else 'SHORT'))}:{raw_action}"] += 1
        decision_value_counts[f"{('FLAT' if side == 0 else ('LONG' if side > 0 else 'SHORT'))}:{action}:{value_action}"] += 1
        decision_margins.append(decision_margin)
        if action != value_action:
            value_regrets.append(value_regret_bps)
        if raw_action not in legal:
            counts["illegal_raw_top_action_masked"] += 1
        position_before_name = "FLAT" if side == 0 else ("LONG" if side > 0 else "SHORT")
        before_side = side
        if side == 0 and action in ("LONG", "SHORT"):
            value_edge_vs_hold = float((raw_values[chosen_index] - raw_values[ACTION_INDEX["HOLD"]]).item() * 100.0)
            proposal = {"action": action, "value_head_action": value_action,
                        "value_head_selected_action_bps": selected_value_bps,
                        "value_head_edge_vs_hold_bps": value_edge_vs_hold,
                        "positive_value_probability": float(positive_probs[0 if action == "LONG" else 1].item()),
                        "decision_logit_margin": decision_margin,
                        "decision_and_value_heads_agree": action == value_action,
                        "value_gate_threshold_bps": entry_value_gate_bps,
                        "positive_probability_gate_threshold": positive_probability_gate,
                        "gate_mode": "positive_value_classifier" if positive_probability_gate is not None else
                                     ("value_edge_over_hold" if entry_value_gate_bps is not None else "disabled")}
            action_positive_probability = proposal["positive_value_probability"]
            sign_gate_blocked = (positive_probability_gate is not None and
                                 action_positive_probability <= positive_probability_gate)
            value_gate_blocked = (positive_probability_gate is None and entry_value_gate_bps is not None and
                                  value_edge_vs_hold <= entry_value_gate_bps)
            if value_gate_blocked or sign_gate_blocked:
                entry_proposals.append({**proposal, "value_gate_blocked": value_gate_blocked,
                                        "positive_value_gate_blocked": sign_gate_blocked,
                                        "risk_blocked": False, "executed": False})
                if value_gate_blocked:
                    counts["value_gate_blocked_open_proposals"] += 1
                if sign_gate_blocked:
                    counts["positive_value_gate_blocked_open_proposals"] += 1
                action = "HOLD"
            elif not rstate.may_open_new_position:
                entry_proposals.append({**proposal, "value_gate_blocked": False,
                                        "positive_value_gate_blocked": False,
                                        "risk_blocked": True, "executed": False})
                counts["risk_blocked_open_proposals"] += 1
                if rstate.daily_loss_fraction >= spec.daily_loss_limit_fraction:
                    daily_block_count += 1
                if rstate.drawdown_fraction >= spec.max_drawdown_fraction:
                    dd_block_count += 1
                action = "HOLD"
            else:
                entry_proposals.append({**proposal, "value_gate_blocked": False,
                                        "positive_value_gate_blocked": False,
                                        "risk_blocked": False, "executed": True})
                side = 1 if action == "LONG" else -1
                amount = risk.size_position_notional(rstate, STOP_BPS, spec)
                quantity = amount / price
                entry_price, entry_ms = price, t
                entry_equity = current_equity
                entry_decision_action = action
                entry_predicted_value_bps = selected_value_bps
                entry_value_edge_bps = value_edge_vs_hold
                entry_decision_margin = decision_margin
                entry_positive_probability = action_positive_probability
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
                     "positive_net_value_probabilities": {"LONG": round(float(positive_probs[0].item()), 6),
                                                           "SHORT": round(float(positive_probs[1].item()), 6)},
                     "decision_logits": {name: round(float(decision_logits[i].item()), 6)
                                         for i, name in enumerate(ACTION_NAMES)},
                     "equity_after_action": round(mark_equity(mark_price), 10),
                     "value_head_best_legal_action": value_action,
                     "value_head_regret_bps_vs_decision_choice": round(value_regret_bps, 6),
                     "decision_logit_margin": round(decision_margin, 6),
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
                      "entry_value_gate_bps": entry_value_gate_bps,
                      "entry_positive_probability_gate": positive_probability_gate,
                      "action_source": args.action_source,
                      "risk_per_trade": 0.005, "fixed_leverage_cap": 2.0,
                      "daily_loss_limit": 0.02, "drawdown_hard_limit": 0.15,
                      "drawdown_soft_limit": 0.10, "risk_day_timezone": "UTC"},
        "counts": dict(counts), "actions": dict(action_counts),
        "raw_model_top_actions_before_legality_mask": dict(raw_action_counts),
        "head_comparison": {"decision_vs_value_top_action_counts": dict(decision_value_counts),
                            "decision_value_disagreement_count": sum(n for k, n in decision_value_counts.items()
                                                                       if k.split(":")[1] != k.split(":")[2]),
                            "decision_value_disagreement_rate": sum(n for k, n in decision_value_counts.items()
                                                                    if k.split(":")[1] != k.split(":")[2]) / max(counts["decisions"], 1),
                            "decision_logit_margin": numeric_summary(decision_margins),
                            "value_head_regret_when_heads_disagree_bps": numeric_summary(value_regrets)},
        "entry_value_diagnostics": {"proposals": len(entry_proposals),
                                    "executed": sum(x["executed"] for x in entry_proposals),
                                    "value_gate_blocked": sum(x["value_gate_blocked"] for x in entry_proposals),
                                    "positive_value_gate_blocked": sum(x["positive_value_gate_blocked"] for x in entry_proposals),
                                    "risk_blocked": sum(x["risk_blocked"] for x in entry_proposals),
                                    "positive_value_probability": numeric_summary(
                                        [x["positive_value_probability"] for x in entry_proposals]),
                                    "predicted_value_edge_vs_hold_bps": numeric_summary(
                                        [x["value_head_edge_vs_hold_bps"] for x in entry_proposals]),
                                    "executed_entry_value_edge_vs_hold_bps": numeric_summary(
                                        [x["value_head_edge_vs_hold_bps"] for x in entry_proposals if x["executed"]]),
                                    "executed_entries_with_nonpositive_value_edge": sum(
                                        x["executed"] and x["value_head_edge_vs_hold_bps"] <= 0
                                        for x in entry_proposals),
                                    "executed_entries_where_heads_disagree": sum(
                                        x["executed"] and not x["decision_and_value_heads_agree"]
                                        for x in entry_proposals)},
        "completed_trade_diagnostics": {"count": len(completed_trades),
                                        "realized_net_bps_of_equity_at_entry": numeric_summary(
                                            [x["realized_net_bps_of_equity_at_entry"] for x in completed_trades]),
                                        "trades": completed_trades},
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
