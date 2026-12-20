#!/usr/bin/env python3
"""One-shot deterministic sealed-forward comparison after a frozen PPO pilot."""
from __future__ import annotations

from collections import Counter

import torch

import laya_v1_env as env_module
import laya_v1_ppo as ppo
import laya_v1_train_action_decision as supervised


def disjoint_episode_starts(env: env_module.LayaTrainEnv) -> list[int]:
    """Select chronological, non-overlapping complete windows from sealed data."""
    selected = []
    next_allowed = -1
    for start in env.eligible_starts:
        if start >= next_allowed:
            selected.append(start)
            next_allowed = start + env.episode_steps
    return selected


def _policy_action(policy, kind: str, observation: dict):
    if kind == "flat":
        return env_module.ACTION_INDEX["HOLD"], 0.0
    device = next(policy.parameters()).device
    x, masks = observation["x"].to(device), observation["masks"].to(device)
    portfolio = observation["portfolio"].to(device)
    legal = observation["legal"].to(device).bool()
    if kind == "supervised":
        _values, logits, _positive = policy(x, masks, portfolio)
        action = logits.masked_fill(~legal, -torch.inf).argmax(dim=-1)
        size = 1.0 if int(action.item()) in ppo.OPEN_ACTIONS else 0.0
        return int(action.item()), size
    hidden, logits, position_mean, _log_std, _q = policy(x, masks, portfolio)
    del hidden
    action = logits.masked_fill(~legal, -torch.inf).argmax(dim=-1)
    size = float(torch.sigmoid(position_mean).item()) if int(action.item()) in ppo.OPEN_ACTIONS else 0.0
    return int(action.item()), size


def _run_episode(template: env_module.LayaTrainEnv, start: int,
                 policy, kind: str, seed: int) -> dict:
    import copy
    env = copy.copy(template)
    env.eligible_starts = [start]
    observation = env.reset(seed=seed)
    high_water = 1.0
    max_drawdown = 0.0
    actions = Counter()
    fees = funding = liquidation_surcharge = 0.0
    opened = closed = stop_exits = liquidations = 0
    for _ in range(env.episode_steps):
        with torch.no_grad():
            action, size = _policy_action(policy, kind, observation)
        actions[env_module.ACTION_NAMES[action]] += 1
        observation, _reward, terminated, truncated, info = env.step(action, size)
        equity = float(info["equity_after"])
        high_water = max(high_water, equity)
        max_drawdown = max(max_drawdown, 1.0 - equity / max(high_water, 1e-8))
        fees += float(info["entry_cost"]) + float(info["exit_cost"])
        funding += float(info["funding_cashflow"])
        liquidation_surcharge += float(info["liquidation_surcharge"])
        opened += int(info["executed_action"] in ("LONG", "SHORT") and
                      float(info["executed_notional"]) > 0)
        closed += int(info["exit_cost"] > 0)
        stop_exits += int(info["stop_exit"])
        liquidations += int(info["maintenance_liquidation"])
        if terminated or truncated:
            break
    else:
        raise RuntimeError("sealed-forward evaluation episode did not terminate")
    return {"net_return_bps": (env.balance - 1.0) * 10_000.0,
            "max_drawdown_fraction": max_drawdown,
            "fees_and_slippage": fees, "funding_cashflow": funding,
            "liquidation_surcharge": liquidation_surcharge,
            "opens": opened, "closes": closed, "stop_exits": stop_exits,
            "maintenance_liquidations": liquidations,
            "actions": dict(actions), "decisions": env.episode_steps}


def evaluate_sealed_forward(feature_dir, market_db, mark_csv, funding_json,
                            supervised_model, ppo_model, *, episode_steps: int = 64) -> dict:
    features = env_module.load_split_features(feature_dir, "sealed_forward")
    bars, marks = env_module.load_market(market_db, mark_csv)
    funding = env_module.load_funding(funding_json)
    template = env_module.LayaTrainEnv(
        features, bars, marks, funding, episode_steps=episode_steps,
        split_name="sealed_forward")
    starts = disjoint_episode_starts(template)
    if not starts:
        raise ValueError(f"no complete non-overlapping sealed-forward windows: {template.preflight}")
    policies = {"always_flat": (None, "flat"),
                "supervised_v70_deterministic_full_risk_size": (supervised_model, "supervised"),
                "ppo_updated_deterministic": (ppo_model, "ppo")}
    results = {}
    for name, (policy, kind) in policies.items():
        episodes = [_run_episode(template, start, policy, kind, 20261221 + i)
                    for i, start in enumerate(starts)]
        returns = [row["net_return_bps"] for row in episodes]
        results[name] = {
            "episode_count": len(episodes),
            "unique_market_decisions": sum(row["decisions"] for row in episodes),
            "mean_episode_net_return_bps": sum(returns) / len(returns),
            "median_episode_net_return_bps": sorted(returns)[len(returns) // 2],
            "positive_episode_fraction": sum(value > 0 for value in returns) / len(returns),
            "max_episode_drawdown_fraction": max(row["max_drawdown_fraction"] for row in episodes),
            "fees_and_slippage_total": sum(row["fees_and_slippage"] for row in episodes),
            "funding_cashflow_total": sum(row["funding_cashflow"] for row in episodes),
            "liquidation_surcharge_total": sum(row["liquidation_surcharge"] for row in episodes),
            "opens": sum(row["opens"] for row in episodes),
            "closes": sum(row["closes"] for row in episodes),
            "stop_exits": sum(row["stop_exits"] for row in episodes),
            "maintenance_liquidations": sum(row["maintenance_liquidations"] for row in episodes),
            "action_counts": dict(sum((Counter(row["actions"]) for row in episodes), Counter())),
            "episodes": episodes,
        }
    return {"schema": "laya_v1_sealed_forward_evaluation_v1",
            "split": "sealed_forward", "decision_interval_minutes": 15,
            "episode_steps": episode_steps,
            "non_overlapping_start_indices": starts,
            "environment_preflight": template.preflight,
            "assumed_maintenance_margin_fraction": env_module.ASSUMED_MAINTENANCE_MARGIN_FRACTION,
            "assumed_liquidation_surcharge_bps": env_module.ASSUMED_LIQUIDATION_SURCHARGE_BPS,
            "policy_assumptions": {
                "supervised_size_fraction": 1.0,
                "ppo_size": "deterministic sigmoid(position_mean)",
                "actions": "deterministic legal-action argmax",
                "sealed_outcomes_read_only_after_checkpoint_freeze": True,
            },
            "results": results}
