#!/usr/bin/env python3
"""Compare frozen policies on identical chronological validation episodes."""
from __future__ import annotations

from collections import Counter
from statistics import median

import torch

import laya_v1_env as env_module
import laya_v1_ppo as ppo
import laya_v1_train_action_decision as supervised


def disjoint_episode_starts(env: env_module.LayaTrainEnv) -> list[int]:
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
    if kind in {"supervised", "supervised_half"}:
        _values, logits, _positive = policy(x, masks, portfolio)
        action = logits.masked_fill(~legal, -torch.inf).argmax(dim=-1)
        size = (0.5 if kind == "supervised_half" else 1.0) if int(action.item()) in ppo.OPEN_ACTIONS else 0.0
        return int(action.item()), size
    if kind not in {"ppo", "ppo_half", "ppo_full"}:
        raise ValueError(f"unsupported policy kind: {kind}")
    _hidden, logits, position_mean, _position_log_std = policy(x, masks, portfolio)
    action = logits.masked_fill(~legal, -torch.inf).argmax(dim=-1)
    if kind == "ppo_half":
        opening_size = 0.5
    elif kind == "ppo_full":
        opening_size = 1.0
    else:
        opening_size = float(torch.sigmoid(position_mean).item())
    size = opening_size if int(action.item()) in ppo.OPEN_ACTIONS else 0.0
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
        opened += int(info["executed_action"] in ("LONG", "SHORT")
                      and float(info["executed_notional"]) > 0)
        closed += int(float(info["exit_cost"]) > 0)
        stop_exits += int(bool(info["stop_exit"]))
        liquidations += int(bool(info["maintenance_liquidation"]))
        if terminated or truncated:
            break
    else:
        raise RuntimeError("validation replay episode did not terminate")
    return {"net_return_bps": (env.balance - 1.0) * 10_000.0,
            "max_drawdown_fraction": max_drawdown,
            "fees_and_slippage": fees, "funding_cashflow": funding,
            "liquidation_surcharge": liquidation_surcharge,
            "opens": opened, "closes": closed, "stop_exits": stop_exits,
            "maintenance_liquidations": liquidations,
            "actions": dict(actions), "decisions": env.episode_steps}


def evaluate_validation_split(feature_dir, market_db, mark_csv, funding_json,
                              supervised_model, ppo_model, *, episode_steps: int = 64,
                              seed: int = 20261221) -> dict:
    features = env_module.load_split_features(feature_dir, "validation")
    bars, marks = env_module.load_market(market_db, mark_csv)
    funding = env_module.load_funding(funding_json)
    template = env_module.LayaTrainEnv(features, bars, marks, funding,
                                       episode_steps=episode_steps,
                                       split_name="validation")
    starts = disjoint_episode_starts(template)
    if not starts:
        raise ValueError(f"no complete non-overlapping validation windows: {template.preflight}")
    policies = {"always_flat": (None, "flat"),
                "supervised_v70_full_size": (supervised_model, "supervised"),
                "supervised_v70_half_size": (supervised_model, "supervised_half"),
                "ppo_v99_learned_size": (ppo_model, "ppo"),
                "ppo_v99_half_size": (ppo_model, "ppo_half"),
                "ppo_v99_full_size": (ppo_model, "ppo_full")}
    results = {}
    for name, (policy, kind) in policies.items():
        episodes = [_run_episode(template, start, policy, kind, seed + index)
                    for index, start in enumerate(starts)]
        returns = [row["net_return_bps"] for row in episodes]
        results[name] = {
            "episode_count": len(episodes),
            "unique_market_decisions": sum(row["decisions"] for row in episodes),
            "mean_episode_net_return_bps": sum(returns) / len(returns),
            "median_episode_net_return_bps": median(returns),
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
    return {"schema": "laya_v1_validation_policy_replay_v1",
            "split": "validation", "decision_interval_minutes": 15,
            "episode_steps": episode_steps,
            "non_overlapping_start_indices": starts,
            "environment_preflight": template.preflight,
            "assumed_maintenance_margin_fraction": env_module.ASSUMED_MAINTENANCE_MARGIN_FRACTION,
            "assumed_liquidation_surcharge_bps": env_module.ASSUMED_LIQUIDATION_SURCHARGE_BPS,
            "policy_assumptions": {
                "supervised_full_size_fraction": 1.0,
                "matched_fixed_size_fraction": 0.5,
                "ppo_size_variants": ["deterministic sigmoid(position_mean)", "0.5", "1.0"],
                "actions": "deterministic legal-action argmax",
                "outcomes_used_for_optimizer_update": False,
                "sealed_forward_loaded": False,
            },
            "results": results}
