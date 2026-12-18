#!/usr/bin/env python3
"""Reusable V1 cost and risk primitives for the deterministic replay.

This module deliberately has no implicit fee, slippage, funding, stop-distance,
or daily-reset defaults. The caller must pass the assumptions frozen for a run.
It is not a complete action-label generator or trading simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from zoneinfo import ZoneInfo


BPS = 10_000.0


@dataclass(frozen=True)
class ExecutionCosts:
    fee_bps_each_side: float
    slippage_bps_each_side: float

    def __post_init__(self) -> None:
        for name, value in (("fee_bps_each_side", self.fee_bps_each_side),
                            ("slippage_bps_each_side", self.slippage_bps_each_side)):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class RiskSpec:
    base_trade_risk_fraction: float = 0.005
    max_drawdown_fraction: float = 0.15
    daily_loss_limit_fraction: float = 0.02
    max_notional_equity_multiple: float = 2.0
    isolated_leverage: float = 2.0
    drawdown_budget_tiers: tuple[tuple[float, float], ...] = (
        (0.05, 1.00), (0.10, 0.75), (0.15, 0.50),
    )

    def __post_init__(self) -> None:
        if not 0 < self.base_trade_risk_fraction < 1:
            raise ValueError("base_trade_risk_fraction must be in (0,1)")
        if not 0 < self.max_drawdown_fraction < 1:
            raise ValueError("max_drawdown_fraction must be in (0,1)")
        if not 0 < self.daily_loss_limit_fraction < 1:
            raise ValueError("daily_loss_limit_fraction must be in (0,1)")
        if self.max_notional_equity_multiple <= 0 or self.isolated_leverage <= 0:
            raise ValueError("leverage and notional limits must be positive")


@dataclass(frozen=True)
class RiskState:
    equity: float
    high_water_equity: float
    day_start_equity: float
    drawdown_fraction: float
    daily_loss_fraction: float
    risk_budget_multiplier: float
    may_open_new_position: bool


@dataclass(frozen=True)
class FundingSettlement:
    timestamp_ms: int
    funding_rate: float
    mark_price: float


def funding_cashflow_bps(
    side: int,
    entry_price: float,
    settlements: tuple[FundingSettlement, ...],
) -> float:
    """Funding cashflow relative to entry notional for settlements held through.

    Positive exchange funding rates charge longs and credit shorts. The caller must
    pass only finalized settlement records that fall inside the held interval.
    """
    if side not in (-1, 1):
        raise ValueError("side must be +1 for long or -1 for short")
    if not isfinite(entry_price) or entry_price <= 0:
        raise ValueError("entry_price must be finite and positive")
    total = 0.0
    for event in settlements:
        if (not isfinite(event.funding_rate) or not isfinite(event.mark_price)
                or event.mark_price <= 0):
            raise ValueError("funding settlement has invalid rate or mark price")
        total += -side * event.funding_rate * (event.mark_price / entry_price) * BPS
    return total


def legal_actions(position_side: int) -> tuple[str, ...]:
    """V1 disallows pyramiding and reversals in one decision."""
    if position_side not in (-1, 0, 1):
        raise ValueError("position_side must be -1, 0, or 1")
    return ("LONG", "SHORT", "HOLD") if position_side == 0 else ("HOLD", "CLOSE")


def net_return_bps(
    side: int,
    entry_price: float,
    exit_price: float,
    costs: ExecutionCosts,
    funding_cashflow_bps: float,
) -> dict[str, float]:
    """Return one round-trip net return, with funding cashflow relative to entry notional.

    Funding cashflow is positive when credited to the account and must be computed
    from verified finalized funding settlements and the position held at each event.
    """
    if side not in (-1, 1):
        raise ValueError("side must be +1 for long or -1 for short")
    if not all(isfinite(x) and x > 0 for x in (entry_price, exit_price)):
        raise ValueError("entry_price and exit_price must be finite and positive")
    if not isfinite(funding_cashflow_bps):
        raise ValueError("funding_cashflow_bps must be finite")
    gross = side * (exit_price / entry_price - 1.0) * BPS
    fee_cost = 2.0 * costs.fee_bps_each_side
    slippage_cost = 2.0 * costs.slippage_bps_each_side
    net = gross - fee_cost - slippage_cost + funding_cashflow_bps
    return {"gross_return_bps": gross, "fee_cost_bps": fee_cost,
            "slippage_cost_bps": slippage_cost,
            "funding_cashflow_bps": funding_cashflow_bps,
            "net_return_bps": net}


def risk_state(
    equity: float,
    high_water_equity: float,
    day_start_equity: float,
    spec: RiskSpec,
) -> RiskState:
    if not all(isfinite(x) and x > 0 for x in (equity, high_water_equity, day_start_equity)):
        raise ValueError("equity values must be finite and positive")
    drawdown = max(0.0, 1.0 - equity / high_water_equity)
    daily_loss = max(0.0, 1.0 - equity / day_start_equity)
    multiplier = 1.0
    for threshold, budget in spec.drawdown_budget_tiers:
        if drawdown >= threshold:
            multiplier = budget
    if drawdown >= spec.max_drawdown_fraction:
        multiplier = 0.0
    may_open = (drawdown < spec.max_drawdown_fraction
                and daily_loss < spec.daily_loss_limit_fraction
                and multiplier > 0)
    return RiskState(equity, high_water_equity, day_start_equity, drawdown,
                     daily_loss, multiplier, may_open)


def size_position_notional(
    state: RiskState,
    stop_distance_bps: float,
    spec: RiskSpec,
) -> float:
    """Size from fixed equity risk, then cap by the frozen isolated 2x limit."""
    if not isfinite(stop_distance_bps) or stop_distance_bps <= 0:
        raise ValueError("stop_distance_bps must be frozen and positive")
    if not state.may_open_new_position:
        return 0.0
    stop_fraction = stop_distance_bps / BPS
    risk_budget = state.equity * spec.base_trade_risk_fraction * state.risk_budget_multiplier
    risk_sized_notional = risk_budget / stop_fraction
    cap = min(spec.max_notional_equity_multiple, spec.isolated_leverage) * state.equity
    return min(risk_sized_notional, cap)


def daily_reset_key(timestamp_ms: int, timezone_name: str) -> str:
    """Derive a daily-loss reset date only after the caller supplies the timezone."""
    if not isinstance(timestamp_ms, int):
        raise TypeError("timestamp_ms must be an integer Unix timestamp in milliseconds")
    zone = ZoneInfo(timezone_name)
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=zone).date().isoformat()
