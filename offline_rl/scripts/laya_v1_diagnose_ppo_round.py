#!/usr/bin/env python3
"""Summarize reward, cost, and policy-gradient evidence for one PPO rollout."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev


ACTION_NAMES = ("LONG", "SHORT", "HOLD", "CLOSE")


def _numeric(values):
    values = [float(value) for value in values]
    return {"count": len(values), "sum": sum(values),
            "mean": mean(values) if values else 0.0,
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0}


def _advantage_rows(trajectory):
    steps = trajectory["steps"]
    advantages = [0.0] * len(steps)
    monte_carlo_returns = [0.0] * len(steps)
    value_field = "old_value" if all("old_value" in step for step in steps) else "old_q"
    carry = 0.0
    mc_carry = 0.0
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        next_value = steps[index + 1][value_field] if index + 1 < len(steps) else 0.0
        terminal = bool(step["terminated"])
        delta = float(step["reward"]) + (0.0 if terminal else next_value) - float(step[value_field])
        carry = delta + (0.0 if terminal else 0.95 * carry)
        mc_carry = float(step["reward"]) + (0.0 if terminal else mc_carry)
        advantages[index] = carry
        monte_carlo_returns[index] = mc_carry
    return advantages, monte_carlo_returns, value_field


def diagnose(trajectory_path: Path, run_report_path: Path | None = None) -> dict:
    trajectories = []
    with trajectory_path.open() as stream:
        for line in stream:
            if line.strip():
                trajectories.append(json.loads(line))
    if not trajectories:
        raise ValueError(f"no trajectories found in {trajectory_path}")

    all_steps = [step for trajectory in trajectories for step in trajectory["steps"]]
    unique_times = {int(step["decision_time_ms"]) for step in all_steps}
    episode_net = []
    episode_cost = []
    action_groups = {name: [] for name in ACTION_NAMES}
    all_advantages = []
    all_returns = []
    all_monte_carlo_returns = []
    all_values = []
    all_q = []
    costs = {key: 0.0 for key in (
        "entry_cost", "exit_cost", "liquidation_surcharge", "funding_cashflow")}
    counters = {key: 0 for key in (
        "stops", "stop_gap_through", "liquidations", "risk_blocked",
        "terminal_closes", "opens", "model_closes")}
    size_by_open = {name: [] for name in ACTION_NAMES[:2]}
    reward_by_position = {"flat": [], "long": [], "short": []}

    for trajectory in trajectories:
        steps = trajectory["steps"]
        adv, mc_returns, value_field = _advantage_rows(trajectory)
        episode_net.append(sum(float(step["reward"]) for step in steps))
        episode_cost.append(sum(float(step.get("entry_cost", 0.0))
                                + float(step.get("exit_cost", 0.0))
                                + float(step.get("liquidation_surcharge", 0.0))
                                for step in steps))
        for step, advantage, mc_return in zip(steps, adv, mc_returns, strict=True):
            action = ACTION_NAMES[int(step["action"])]
            reward = float(step["reward"])
            action_groups[action].append(reward)
            position = int(step["observation"]["portfolio"][0][0])
            reward_by_position[{0: "flat", 1: "long", -1: "short"}[position]].append(reward)
            all_advantages.append(advantage)
            all_q.append(float(step["old_q"]))
            all_values.append(float(step[value_field]))
            all_returns.append(advantage + float(step[value_field]))
            all_monte_carlo_returns.append(mc_return)
            for key in costs:
                costs[key] += float(step.get(key, 0.0))
            counters["stops"] += int(bool(step.get("stop_exit")))
            counters["stop_gap_through"] += int(bool(step.get("stop_gap_through")))
            counters["liquidations"] += int(bool(step.get("maintenance_liquidation")))
            counters["risk_blocked"] += int(bool(step.get("risk_blocked")))
            counters["terminal_closes"] += int(bool(step.get("terminal_liquidation")))
            counters["opens"] += int(action in ACTION_NAMES[:2] and position == 0
                                      and step.get("executed_action") == action)
            counters["model_closes"] += int(action == "CLOSE" and position != 0)
            if action in size_by_open and position == 0:
                size_by_open[action].append(float(step.get("proposed_size", 0.0)))

    advantage_sd = pstdev(all_advantages) if len(all_advantages) > 1 else 0.0
    normalized = [(value - mean(all_advantages)) / max(advantage_sd, 1e-12)
                  for value in all_advantages]
    norm_by_action = {name: [] for name in ACTION_NAMES}
    raw_by_action = {name: [] for name in ACTION_NAMES}
    flat_norm_by_action = {name: [] for name in ACTION_NAMES[:3]}
    flat_raw_by_action = {name: [] for name in ACTION_NAMES[:3]}
    cursor = 0
    for trajectory in trajectories:
        for step in trajectory["steps"]:
            name = ACTION_NAMES[int(step["action"])]
            norm_by_action[name].append(normalized[cursor])
            raw_by_action[name].append(all_advantages[cursor])
            if int(step["observation"]["portfolio"][0][0]) == 0 and name in flat_norm_by_action:
                flat_norm_by_action[name].append(normalized[cursor])
                flat_raw_by_action[name].append(all_advantages[cursor])
            cursor += 1

    net_sum = sum(float(step["reward"]) for step in all_steps)
    cost_sum = costs["entry_cost"] + costs["exit_cost"] + costs["liquidation_surcharge"]
    price_pnl_estimate = net_sum + cost_sum - costs["funding_cashflow"]
    report = {
        "schema": "laya_v1_ppo_train_diagnostic_v1",
        "critic_measurement_policy_stage": "pre_update_rollout_policy",
        "trajectory_count": len(trajectories),
        "transition_count": len(all_steps),
        "unique_market_decision_times": len(unique_times),
        "repeated_agent_time_observations": len(all_steps) - len(unique_times),
        "episode_net_return_bps": _numeric([value * 10_000 for value in episode_net]),
        "negative_episode_count": sum(value < 0 for value in episode_net),
        "net_reward_bps": net_sum * 10_000,
        "cost_decomposition_bps": {key: value * 10_000 for key, value in costs.items()},
        "fees_and_liquidation_surcharge_bps": cost_sum * 10_000,
        "estimated_price_pnl_before_costs_and_funding_bps": price_pnl_estimate * 10_000,
        "action_reward_association_bps": {
            key: _numeric([value * 10_000 for value in values])
            for key, values in action_groups.items()},
        "reward_by_position_before_action_bps": {
            key: _numeric([value * 10_000 for value in values])
            for key, values in reward_by_position.items()},
        "proposed_action_advantage": {
            name: {"count": len(norm_by_action[name]),
                   "raw_mean_bps": (mean(raw_by_action[name]) * 10_000
                                    if raw_by_action[name] else 0.0),
                   "normalized_mean": mean(norm_by_action[name]) if norm_by_action[name] else 0.0,
                   "positive_fraction": (sum(x > 0 for x in raw_by_action[name])
                                         / len(raw_by_action[name]) if raw_by_action[name] else 0.0)}
            for name in ACTION_NAMES},
        "flat_state_action_advantage": {
            name: {"count": len(flat_norm_by_action[name]),
                   "raw_mean_bps": (mean(flat_raw_by_action[name]) * 10_000
                                    if flat_raw_by_action[name] else 0.0),
                   "normalized_mean": mean(flat_norm_by_action[name]) if flat_norm_by_action[name] else 0.0,
                   "positive_fraction": (sum(x > 0 for x in flat_raw_by_action[name])
                                         / len(flat_raw_by_action[name])
                                         if flat_raw_by_action[name] else 0.0)}
            for name in ACTION_NAMES[:3]},
        "critic_q_vs_gae_return": {
            "q_mean_bps": mean(all_q) * 10_000,
            "return_mean_bps": mean(all_returns) * 10_000,
            "mean_signed_error_q_minus_return_bps":
                mean(q - target for q, target in zip(all_q, all_returns, strict=True)) * 10_000,
            "mean_absolute_error_bps":
                mean(abs(q - target) for q, target in zip(all_q, all_returns, strict=True)) * 10_000,
        },
        "state_value_baseline_source": "old_value" if all("old_value" in step for step in all_steps) else "old_q_legacy_fallback",
        "state_value_vs_realized_return": {
            "value_mean_bps": mean(all_values) * 10_000,
            "realized_return_to_go_mean_bps": mean(all_monte_carlo_returns) * 10_000,
            "mean_signed_error_value_minus_realized_bps":
                mean(value - target for value, target in zip(all_values, all_monte_carlo_returns, strict=True)) * 10_000,
            "mean_absolute_error_bps":
                mean(abs(value - target) for value, target in zip(all_values, all_monte_carlo_returns, strict=True)) * 10_000,
        },
        "critic_q_vs_monte_carlo_return": {
            "q_mean_bps": mean(all_q) * 10_000,
            "realized_return_to_go_mean_bps": mean(all_monte_carlo_returns) * 10_000,
            "mean_signed_error_q_minus_realized_bps":
                mean(q - target for q, target in zip(all_q, all_monte_carlo_returns, strict=True)) * 10_000,
            "mean_absolute_error_bps":
                mean(abs(q - target) for q, target in zip(all_q, all_monte_carlo_returns, strict=True)) * 10_000,
        },
        "proposed_open_size": {name: _numeric(values) for name, values in size_by_open.items()},
        "event_counts": {
            **{key: value for key, value in counters.items() if key != "terminal_closes"},
            "terminal_steps": counters["terminal_closes"],
            "episode_end_position_closes": sum(
                float(step.get("terminal_close_notional", 0.0)) > 0.0 for step in all_steps),
        },
        "interpretation": (
            "These are outcomes from the policy snapshot that generated this fresh rollout; they do not evaluate any later update. "
            "Pre-cost price PnL is negative; transaction costs and funding add their separate effects."
            if price_pnl_estimate < 0 else
            "Pre-cost price PnL is positive, but transaction costs and/or funding make net reward negative."
            if net_sum < 0 else "Net reward is nonnegative in this rollout."),
    }
    if run_report_path and run_report_path.exists():
        source = json.loads(run_report_path.read_text())
        report["post_update_flat_action_diagnostic"] = source.get("post_update_flat_action_diagnostic")
        report["ppo_update_metrics"] = source.get("update_report", {}).get("metrics")
        report["ppo_update_config"] = source.get("update_report", {}).get("config")
    if not all(math.isfinite(float(value)) for value in (net_sum, price_pnl_estimate)):
        raise ValueError("non-finite aggregate reward in trajectory archive")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--run-report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.trajectory, args.run_report)
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
