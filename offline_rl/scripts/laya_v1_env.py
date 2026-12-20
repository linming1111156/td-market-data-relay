#!/usr/bin/env python3
"""Chronological Laya V1 account simulator for Train rollouts and sealed evaluation.

Execution assumptions deliberately match the existing Laya action replay:
15-minute decisions, next decision-boundary open fills, 100 bps stop, 10 bps
fee + 5 bps slippage per side, fixed risk sizing capped at 2x equity, finalized
Funding cashflows, and UTC daily loss/drawdown guards. Isolated liquidation
uses explicitly conservative simulator assumptions (5% maintenance margin and
100 bps one-time surcharge), not live account or exchange fee data. Windows
with missing minute bars, mark bars, or expected 8-hour funding settlements
are excluded; prices and settlements are never synthesized.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import laya_v1_replay as risk
import laya_v1_train_action_decision as train


MINUTE_MS = 60_000
DECISION_MS = 15 * MINUTE_MS
FUNDING_INTERVAL_MS = 8 * 60 * MINUTE_MS
STOP_BPS = 100.0
FEE_BPS_EACH_SIDE = 10.0
SLIPPAGE_BPS_EACH_SIDE = 5.0
SIDE_COST = (FEE_BPS_EACH_SIDE + SLIPPAGE_BPS_EACH_SIDE) / 10_000.0
# Simulator-only conservative assumptions, independent of the user's live
# account settings and not claims about Binance's liquidation-fee schedule.
ASSUMED_MAINTENANCE_MARGIN_FRACTION = 0.05
ASSUMED_LIQUIDATION_SURCHARGE_BPS = 100.0
FREQUENCIES = ("1m", "15m", "1h", "4h")
ACTION_NAMES = ("LONG", "SHORT", "HOLD", "CLOSE")
ACTION_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}
ENVIRONMENT_VERSION = "laya-v1-train-ledger-3-isolated-liquidation"
FUNDING_ALIGNMENT_TOLERANCE_MS = 1_000


def market_tensor(feature: dict) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.zeros((4, train.MAX_TOKENS, 8), dtype=np.float32)
    masks = np.zeros((4, train.MAX_TOKENS), dtype=np.bool_)
    for i, name in enumerate(FREQUENCIES):
        vectors = feature["frequencies"][name]
        valid_rows = feature["attention_masks"][name]
        if len(vectors) != len(valid_rows) or len(vectors) > train.MAX_TOKENS:
            raise ValueError(f"{name} feature and mask lengths are inconsistent")
        # Existing feature windows intentionally have different lookbacks
        # (1m=60, 15m=48, 1h=24, 4h=6). As in the supervised replay, place
        # available tokens from index zero and leave the remaining model slots
        # zero-filled/masked.
        for j, (vector, valid) in enumerate(zip(vectors, valid_rows, strict=True)):
            if valid and vector is not None:
                if len(vector) != 8 or not all(math.isfinite(float(value)) for value in vector):
                    raise ValueError(f"{name} token {j} has malformed or non-finite features")
                x[i, j] = vector
                masks[i, j] = True
    if not masks.any():
        raise ValueError("feature row has no unmasked market tokens")
    return torch.from_numpy(x).unsqueeze(0), torch.from_numpy(masks).unsqueeze(0)


def load_market(market_db: Path, mark_csv: Path) -> tuple[dict, dict]:
    db = sqlite3.connect(market_db)
    try:
        rows = db.execute("SELECT open_ms,open,high,low,close FROM canonical_bars "
                          "WHERE market='usdm' AND conflict=0 ORDER BY open_ms").fetchall()
    finally:
        db.close()
    bars = {}
    for row in rows:
        timestamp = int(row[0])
        values = tuple(float(value) for value in row[1:])
        op, high, low, close = values
        if (not all(math.isfinite(value) and value > 0 for value in values)
                or high < max(op, close) or low > min(op, close) or high < low):
            raise ValueError(f"malformed USDM OHLC at {timestamp}")
        bars[timestamp] = values
    marks = {}
    with mark_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = int(row["open_time_ms"])
            values = tuple(float(row[key]) for key in ("open", "high", "low", "close"))
            op, high, low, close = values
            if (not all(math.isfinite(value) and value > 0 for value in values)
                    or high < max(op, close) or low > min(op, close) or high < low):
                raise ValueError(f"malformed mark-price OHLC at {timestamp}")
            marks[timestamp] = values
    return bars, marks


class FundingEvents(dict):
    """Funding values keyed to the simulator's 8-hour boundary grid."""

    def __init__(self, events=()):
        super().__init__(events)
        self.raw_times: list[int] = []


def load_funding(path: Path) -> FundingEvents:
    events = {}
    raw_times = []
    for row in json.loads(path.read_text()):
        raw_timestamp = int(row["fundingTime"])
        nearest_boundary = ((raw_timestamp + FUNDING_INTERVAL_MS // 2)
                            // FUNDING_INTERVAL_MS * FUNDING_INTERVAL_MS)
        offset = raw_timestamp - nearest_boundary
        timestamp = (nearest_boundary if abs(offset) <= FUNDING_ALIGNMENT_TOLERANCE_MS
                     else raw_timestamp)
        value = (float(row["fundingRate"]), float(row["markPrice"]))
        if not math.isfinite(value[0]) or not math.isfinite(value[1]) or value[1] <= 0:
            raise ValueError(f"invalid finalized Funding row at {raw_timestamp}")
        if timestamp in events and events[timestamp] != value:
            raise ValueError(f"conflicting finalized Funding rows at {timestamp}")
        events[timestamp] = value
        raw_times.append(raw_timestamp)
    result = FundingEvents(events)
    result.raw_times = raw_times
    return result


def load_split_features(feature_dir: Path, split_name: str) -> list[dict]:
    if split_name not in {"train", "validation", "sealed_forward"}:
        raise ValueError("unsupported chronological split")
    path = feature_dir / f"{split_name}_features.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: int(row["decision_time_ms"]))
    times = [int(row["decision_time_ms"]) for row in rows]
    if not rows or any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError("Train features must be non-empty and have unique increasing timestamps")
    return rows


def load_train_features(feature_dir: Path) -> list[dict]:
    """Training-only compatibility wrapper used by the PPO collector."""
    return load_split_features(feature_dir, "train")


class LayaTrainEnv:
    """One independent account rolling through a complete chronological window."""

    def __init__(self, features: list[dict], bars: dict, marks: dict,
                 funding: dict[int, tuple[float, float]], *, episode_steps: int = 64,
                 risk_spec: risk.RiskSpec | None = None,
                 split_name: str = "train"):
        if episode_steps < 2:
            raise ValueError("episode_steps must be at least 2")
        self.features = sorted(features, key=lambda row: int(row["decision_time_ms"]))
        self.bars, self.marks, self.funding = bars, marks, funding
        if split_name not in {"train", "validation", "sealed_forward"}:
            raise ValueError("unsupported chronological split")
        self.split_name = split_name
        self.episode_steps = int(episode_steps)
        self.risk_spec = risk_spec or risk.RiskSpec()
        self.times = [int(row["decision_time_ms"]) for row in self.features]
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Train feature timestamps must be strictly increasing")
        self.eligible_starts, self.preflight = self._eligible_windows()
        self.counts = Counter()
        self._reset_account()

    def _expected_funding_times(self, start: int, end: int) -> list[int]:
        first = (start // FUNDING_INTERVAL_MS + 1) * FUNDING_INTERVAL_MS
        return list(range(first, end + 1, FUNDING_INTERVAL_MS))

    def _eligible_windows(self) -> tuple[list[int], dict]:
        eligible, excluded = [], Counter()
        window_ms = self.episode_steps * DECISION_MS
        for index in range(0, len(self.features) - self.episode_steps + 1):
            times = self.times[index:index + self.episode_steps]
            if any(b - a != DECISION_MS for a, b in zip(times, times[1:])):
                excluded["noncontiguous_train_decision_grid"] += 1
                continue
            start, end = times[0], times[-1] + DECISION_MS
            if end > self.times[-1]:
                excluded["would_cross_train_boundary"] += 1
                continue
            minute_times = range(start, end, MINUTE_MS)
            if any(t not in self.bars for t in minute_times):
                excluded["missing_usdm_minute"] += 1
                continue
            # The state uses the previous completed mark; intraperiod account
            # equity uses each minute mark close. A missing mark invalidates the
            # whole episode instead of forward-filling a price.
            if start - MINUTE_MS not in self.marks or any(t not in self.marks for t in minute_times):
                excluded["missing_mark_minute"] += 1
                continue
            expected = self._expected_funding_times(start, end)
            if any(t not in self.funding for t in expected):
                excluded["missing_expected_funding_settlement"] += 1
                continue
            eligible.append(index)
        train_start, train_end = self.times[0], self.times[-1]
        expected_train_funding = self._expected_funding_times(train_start, train_end)
        expected_set = set(expected_train_funding)
        raw_funding_times = getattr(self.funding, "raw_times", list(self.funding))
        raw_actual_train_funding = sorted(t for t in raw_funding_times
                                          if train_start < t <= train_end)
        raw_missing = [t for t in expected_train_funding if t not in raw_funding_times]
        raw_unexpected = [t for t in raw_actual_train_funding if t not in expected_set]
        aligned_raw = [t for t in raw_unexpected
                       if abs(t - ((t + FUNDING_INTERVAL_MS // 2)
                                   // FUNDING_INTERVAL_MS * FUNDING_INTERVAL_MS))
                       <= FUNDING_ALIGNMENT_TOLERANCE_MS]
        actual_train_funding = sorted(t for t in self.funding if train_start < t <= train_end)
        missing_after_alignment = [t for t in expected_train_funding if t not in self.funding]
        return eligible, {"train_feature_rows": len(self.features),
                          "episode_steps": self.episode_steps,
                          "candidate_windows": max(0, len(self.features) - self.episode_steps + 1),
                          "eligible_windows": len(eligible),
                          "excluded_window_reasons": dict(excluded),
                          "funding_schedule_audit": {
                              "expected_8h_settlements_in_train_span": len(expected_train_funding),
                              "raw_observed_settlements_in_train_span": len(raw_actual_train_funding),
                              "raw_exact_schedule_matches": len(raw_actual_train_funding) - len(raw_unexpected),
                              "raw_missing_expected_times": len(raw_missing),
                              "raw_off_schedule_times": len(raw_unexpected),
                              "off_schedule_within_alignment_tolerance": len(aligned_raw),
                              "alignment_tolerance_ms": FUNDING_ALIGNMENT_TOLERANCE_MS,
                              "max_abs_raw_schedule_offset_ms": max(
                                  (abs(t - ((t + FUNDING_INTERVAL_MS // 2)
                                           // FUNDING_INTERVAL_MS * FUNDING_INTERVAL_MS))
                                   for t in raw_unexpected), default=0),
                              "missing_expected_times_after_alignment": len(missing_after_alignment),
                              "first_raw_off_schedule_times_ms": raw_unexpected[:12],
                              "first_missing_expected_times_after_alignment_ms": missing_after_alignment[:12],
                              "first_observed_settlement_ms": raw_actual_train_funding[0] if raw_actual_train_funding else None,
                              "last_observed_settlement_ms": raw_actual_train_funding[-1] if raw_actual_train_funding else None,
                          },
                          "missing_prices_are_filled": False,
                          "funding_schedule_hours": 8,
                          "split_read": f"{self.split_name}_features.jsonl only"}

    def _reset_account(self):
        self.balance = 1.0
        self.high_water = 1.0
        self.day_start_equity = 1.0
        self.day_key = None
        self.side = 0
        self.entry_price = self.quantity = 0.0
        self.isolated_margin = 0.0
        self.entry_ms = None
        self.entry_fee = 0.0
        self.position_funding = 0.0
        self.last_mark = None
        self.last_execution_price = None
        self.index = 0
        self.start_index = 0
        self.end_index = 0
        self.rng = np.random.default_rng(0)
        self.counts = Counter()

    def reset(self, *, seed: int) -> dict[str, torch.Tensor]:
        self._reset_account()
        if not self.eligible_starts:
            raise ValueError(f"no complete Train episodes: {self.preflight}")
        self.rng = np.random.default_rng(seed)
        self.start_index = int(self.rng.choice(self.eligible_starts))
        self.end_index = self.start_index + self.episode_steps
        self.index = self.start_index
        t = self.times[self.index]
        self.last_mark = self.marks[t - MINUTE_MS][3]
        self.day_key = risk.daily_reset_key(t, "UTC")
        self.day_start_equity = self._equity(self.last_mark)
        self.high_water = max(self.high_water, self.day_start_equity)
        return self._observation(self.index)

    def _equity(self, mark_price: float) -> float:
        if self.side == 0:
            return self.balance
        return (self.balance + self.isolated_margin
                + self.side * self.quantity * (mark_price - self.entry_price))

    def _portfolio(self, timestamp: int, mark_price: float) -> list[float]:
        equity = max(self._equity(mark_price), 1e-8)
        drawdown = max(0.0, 1.0 - equity / max(self.high_water, 1e-8))
        if self.side == 0:
            return [0.0, 0.0, 0.0, 0.0, 0.0, drawdown, equity]
        held_minutes = max(0, (timestamp - int(self.entry_ms)) // MINUTE_MS)
        unrealized_bps = self.side * (mark_price / self.entry_price - 1.0) * 10_000.0
        accrued_bps = self.position_funding / equity * 10_000.0
        return [float(self.side), self.quantity * mark_price / equity,
                held_minutes / 240.0, unrealized_bps / 100.0,
                accrued_bps / 100.0, drawdown, equity]

    def _observation(self, index: int) -> dict[str, torch.Tensor]:
        feature = self.features[index]
        timestamp = self.times[index]
        mark_price = self.marks[timestamp - MINUTE_MS][3]
        state = risk.risk_state(max(self._equity(mark_price), 1e-8),
                                max(self.high_water, 1e-8),
                                max(self.day_start_equity, 1e-8), self.risk_spec)
        legal_names = risk.legal_actions(self.side)
        legal = torch.zeros((1, len(ACTION_NAMES)), dtype=torch.bool)
        for name in legal_names:
            legal[0, ACTION_INDEX[name]] = True
        x, masks = market_tensor(feature)
        return {"x": x, "masks": masks,
                "portfolio": torch.tensor([self._portfolio(timestamp, mark_price)], dtype=torch.float32),
                "legal": legal}

    def _close(self, price: float, timestamp: int, reason: str) -> dict:
        if self.side == 0:
            return {"closed": False, "reason": reason, "exit_cost": 0.0, "gross_pnl": 0.0}
        gross = self.side * self.quantity * (price - self.entry_price)
        exit_notional = self.quantity * price
        exit_cost = exit_notional * SIDE_COST
        surcharge = (exit_notional * ASSUMED_LIQUIDATION_SURCHARGE_BPS / 10_000.0
                     if reason == "maintenance_liquidation" else 0.0)
        self.balance += self.isolated_margin + gross - exit_cost - surcharge
        closed_side = self.side
        self.counts[f"closed_{'long' if closed_side > 0 else 'short'}_{reason}"] += 1
        self.side = 0
        self.entry_price = self.quantity = 0.0
        self.isolated_margin = 0.0
        self.entry_ms = None
        self.entry_fee = 0.0
        self.position_funding = 0.0
        return {"closed": True, "reason": reason, "exit_cost": exit_cost,
                "liquidation_surcharge": surcharge, "gross_pnl": gross}

    def _liquidation_price(self) -> float | None:
        """Solve the conservative fixed-MMR isolated liquidation boundary."""
        if not self.side:
            return None
        margin_plus_funding = self.isolated_margin + self.position_funding
        mmr = ASSUMED_MAINTENANCE_MARGIN_FRACTION
        if self.side > 0:
            numerator = self.quantity * self.entry_price - margin_plus_funding
            denominator = self.quantity * (1.0 - mmr)
        else:
            numerator = margin_plus_funding + self.quantity * self.entry_price
            denominator = self.quantity * (1.0 + mmr)
        if numerator <= 0 or denominator <= 0:
            return None
        return numerator / denominator

    def _advance_interval(self, start: int, end: int) -> dict:
        audit = {"funding_cashflow": 0.0, "funding_events": 0,
                 "stop_exit": False, "stop_gap_through": False,
                 "stop_fill_price": None, "liquidation": False,
                 "liquidation_fill_price": None, "liquidation_surcharge": 0.0,
                 "missing_prices": 0}
        for timestamp in range(start, end, MINUTE_MS):
            bar = self.bars[timestamp]
            mark = self.marks[timestamp]
            op, hi, lo, _close = bar
            if self.side:
                liquidation_price = self._liquidation_price()
                mark_op, mark_hi, mark_lo, _mark_close = mark
                liquidation_hit = (liquidation_price is not None and
                                   (mark_lo <= liquidation_price if self.side > 0
                                    else mark_hi >= liquidation_price))
                if liquidation_hit:
                    fill = (min(mark_op, liquidation_price) if self.side > 0
                            else max(mark_op, liquidation_price))
                    closed = self._close(fill, timestamp + MINUTE_MS,
                                         "maintenance_liquidation")
                    audit["liquidation"] = True
                    audit["liquidation_fill_price"] = fill
                    audit["liquidation_surcharge"] = closed["liquidation_surcharge"]
                    self.counts["maintenance_liquidations"] += 1
                if self.side:
                    stop_price = self.entry_price * (1.0 - self.side * STOP_BPS / 10_000.0)
                    hit = lo <= stop_price if self.side > 0 else hi >= stop_price
                    if hit:
                        fill = min(op, stop_price) if self.side > 0 else max(op, stop_price)
                        audit["stop_gap_through"] = (op < stop_price if self.side > 0 else op > stop_price)
                        self._close(fill, timestamp + MINUTE_MS, "stop_100bps")
                        audit["stop_exit"] = True
                        audit["stop_fill_price"] = fill
                        self.counts["stop_exits"] += 1
            self.last_mark = mark[3]
            self.last_execution_price = bar[3]
            current_equity = self._equity(self.last_mark)
            if not math.isfinite(current_equity):
                raise ValueError("non-finite equity during Train rollout")
            self.high_water = max(self.high_water, current_equity)
            if current_equity <= 0:
                self.counts["nonpositive_equity"] += 1
                raise RuntimeError("account equity reached zero after simulated liquidation")
        # Settle Funding at the boundary before the next policy decision. A
        # position opened at this boundary is therefore not charged, while a
        # position closed by that next decision has already received the
        # settlement for being held through the timestamp.
        event = self.funding.get(end)
        if event is not None and self.side and int(self.entry_ms) < end:
            rate, funding_mark = event
            cashflow = -self.side * self.quantity * funding_mark * rate
            self.balance += cashflow
            self.position_funding += cashflow
            audit["funding_cashflow"] += cashflow
            audit["funding_events"] += 1
            self.counts["funding_settlements_applied"] += 1
        if end in self.marks:
            boundary_equity = self._equity(self.marks[end][0])
            self.high_water = max(self.high_water, boundary_equity)
            boundary_day = risk.daily_reset_key(end, "UTC")
            if boundary_day != self.day_key:
                self.day_key = boundary_day
                self.day_start_equity = boundary_equity
        return audit

    def step(self, action: int, size: float):
        if self.index >= self.end_index:
            raise RuntimeError("episode already ended")
        if not math.isfinite(size) or not 0.0 <= size <= 1.0:
            raise ValueError("proposed position size must be in [0,1]")
        feature_index = self.index
        timestamp = self.times[feature_index]
        next_timestamp = timestamp + DECISION_MS
        entry_bar = self.bars[timestamp]
        current_mark = self.marks[timestamp - MINUTE_MS][3]
        equity_before = self._equity(current_mark)
        risk_state = risk.risk_state(max(equity_before, 1e-8),
                                     max(self.high_water, 1e-8),
                                     max(self.day_start_equity, 1e-8), self.risk_spec)
        legal = risk.legal_actions(self.side)
        if not 0 <= int(action) < len(ACTION_NAMES) or ACTION_NAMES[int(action)] not in legal:
            raise ValueError("sampled action violates current V1 legal action mask")
        proposed_action = ACTION_NAMES[int(action)]
        executed_action = proposed_action
        executed_notional = 0.0
        entry_cost = exit_cost = 0.0
        action_close = None
        if self.side == 0 and proposed_action in ("LONG", "SHORT"):
            if not risk_state.may_open_new_position:
                executed_action = "HOLD"
                self.counts["risk_blocked_open_proposals"] += 1
            else:
                notional = risk.size_position_notional(risk_state, STOP_BPS, self.risk_spec) * size
                if notional <= 1e-12:
                    executed_action = "HOLD"
                    self.counts["zero_size_open_proposals"] += 1
                else:
                    self.side = 1 if proposed_action == "LONG" else -1
                    self.entry_price = entry_bar[0]
                    self.entry_ms = timestamp
                    self.quantity = notional / self.entry_price
                    entry_cost = notional * SIDE_COST
                    self.isolated_margin = notional / self.risk_spec.isolated_leverage
                    self.balance -= self.isolated_margin
                    self.isolated_margin -= entry_cost
                    self.entry_fee = entry_cost
                    self.position_funding = 0.0
                    executed_notional = notional
                    self.counts["opens"] += 1
        elif self.side and proposed_action == "CLOSE":
            executed_notional = self.quantity * entry_bar[0]
            action_close = self._close(entry_bar[0], timestamp, "model_close")
            exit_cost = action_close["exit_cost"]
            self.counts["model_closes"] += 1

        audit = self._advance_interval(timestamp, next_timestamp)
        final_step = feature_index + 1 == self.end_index
        terminated = False
        truncated = False
        terminal_close_notional = 0.0
        if final_step:
            if self.side:
                terminal_close_notional = self.quantity * self.last_execution_price
                terminal_close = self._close(self.last_execution_price, next_timestamp, "episode_end")
                exit_cost += terminal_close["exit_cost"]
            terminated = True
            next_observation = self._observation(feature_index)
            equity_after = self.balance
        else:
            self.index += 1
            next_observation = self._observation(self.index)
            equity_after = self._equity(self.last_mark)
        reward = (equity_after - equity_before)  # initial episode equity is exactly 1.0
        info = {
            "decision_time_ms": timestamp, "split": self.split_name,
            "environment_version": ENVIRONMENT_VERSION,
            "reward_basis": "net_equity_delta",
            "initial_episode_equity": 1.0,
            "equity_before": equity_before, "equity_after": equity_after,
            "executed_action": executed_action, "executed_notional": executed_notional,
            "proposed_action": proposed_action, "proposed_size": size,
            "entry_cost": entry_cost, "exit_cost": exit_cost,
            "funding_cashflow": audit["funding_cashflow"],
            "funding_events": audit["funding_events"],
            "stop_exit": audit["stop_exit"], "stop_gap_through": audit["stop_gap_through"],
            "stop_fill_price": audit["stop_fill_price"],
            "maintenance_liquidation": audit["liquidation"],
            "liquidation_fill_price": audit["liquidation_fill_price"],
            "liquidation_surcharge": audit["liquidation_surcharge"],
            "assumed_maintenance_margin_fraction": ASSUMED_MAINTENANCE_MARGIN_FRACTION,
            "assumed_liquidation_surcharge_bps": ASSUMED_LIQUIDATION_SURCHARGE_BPS,
            "terminal_liquidation": final_step,
            "terminal_close_notional": terminal_close_notional,
            "risk_blocked": executed_action == "HOLD" and proposed_action in ("LONG", "SHORT"),
            "missing_prices_filled": False,
        }
        return next_observation, reward, terminated, truncated, info


def create_env_factory(feature_dir: Path, market_db: Path, mark_csv: Path,
                       funding_json: Path, *, episode_steps: int = 64,
                       split_name: str = "train"):
    features = load_split_features(feature_dir, split_name)
    bars, marks = load_market(market_db, mark_csv)
    funding = load_funding(funding_json)
    # Every agent owns its own account/environment. Immutable source data is
    # shared in memory; a seeded reset selects a complete Train-only window.
    template = LayaTrainEnv(features, bars, marks, funding,
                            episode_steps=episode_steps, split_name=split_name)
    def factory(_agent_id: str):
        return copy.copy(template)
    factory.preflight = template.preflight
    return factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", required=True, type=Path)
    parser.add_argument("--market-db", required=True, type=Path)
    parser.add_argument("--mark-csv", required=True, type=Path)
    parser.add_argument("--funding-json", required=True, type=Path)
    parser.add_argument("--episode-steps", type=int, default=64)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    features = load_train_features(args.feature_dir)
    bars, marks = load_market(args.market_db, args.mark_csv)
    funding = load_funding(args.funding_json)
    env = LayaTrainEnv(features, bars, marks, funding, episode_steps=args.episode_steps)
    report = {"schema": "laya_v1_train_environment_preflight_v1",
              "environment_version": ENVIRONMENT_VERSION,
              "preflight": env.preflight,
              "market_rows": {"usdm_minutes": len(bars), "mark_minutes": len(marks),
                              "finalized_funding_settlements": len(funding)},
              "execution": {"decision_minutes": 15, "stop_bps": STOP_BPS,
                            "fee_bps_each_side": FEE_BPS_EACH_SIDE,
                            "slippage_bps_each_side": SLIPPAGE_BPS_EACH_SIDE,
                            "margin_mode": "isolated",
                            "isolated_leverage": env.risk_spec.isolated_leverage,
                            "assumed_maintenance_margin_fraction": ASSUMED_MAINTENANCE_MARGIN_FRACTION,
                            "assumed_liquidation_surcharge_bps": ASSUMED_LIQUIDATION_SURCHARGE_BPS,
                            "notional_cap_equity_multiple": min(env.risk_spec.max_notional_equity_multiple,
                                                                 env.risk_spec.isolated_leverage),
                            "daily_reset_timezone": "UTC",
                            "missing_price_fill": False,
                            "reward": "(equity_after - equity_before) / initial_episode_equity"},
              "training_started": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
