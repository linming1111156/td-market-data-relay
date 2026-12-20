#!/usr/bin/env python3
"""Search diverse behavior policies on paired Train windows; never updates weights."""
from __future__ import annotations

import gzip
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import torch

import laya_v1_ppo as ppo
import laya_v1_rollout as rollout
import laya_v1_train_action_decision as supervised


SEARCH_CANDIDATES = (
    {"name": "v102_stochastic", "kind": "ppo", "temperature": 1.0, "uniform_mix": 0.0, "size": "learned"},
    {"name": "v102_cool", "kind": "ppo", "temperature": 0.65, "uniform_mix": 0.0, "size": "learned"},
    {"name": "v102_warm", "kind": "ppo", "temperature": 1.5, "uniform_mix": 0.0, "size": "learned"},
    {"name": "v102_explore_15pct", "kind": "ppo", "temperature": 1.0, "uniform_mix": 0.15, "size": "learned"},
    {"name": "v102_explore_35pct", "kind": "ppo", "temperature": 1.0, "uniform_mix": 0.35, "size": "learned"},
    {"name": "v102_explore_60pct", "kind": "ppo", "temperature": 1.0, "uniform_mix": 0.60, "size": "learned"},
    {"name": "uniform_actions_half_size", "kind": "ppo", "temperature": 1.0, "uniform_mix": 1.0, "size": "half"},
    {"name": "v70_deterministic_half_size", "kind": "supervised", "temperature": 0.0, "uniform_mix": 0.0, "size": "half"},
)


def disjoint_starts(env, limit: int = 32) -> list[int]:
    starts = []
    next_allowed = -1
    for start in env.eligible_starts:
        if start >= next_allowed:
            starts.append(start)
            next_allowed = start + env.episode_steps
            if len(starts) >= limit:
                break
    return starts


def _sample(policy, kind: str, observation: dict, candidate: dict,
            generator: torch.Generator) -> tuple[int, float]:
    if candidate["name"] == "always_flat":
        return supervised.ACTION_INDEX["HOLD"], 0.0
    device = next(policy.parameters()).device
    legal = observation["legal"].to(device).bool()
    position_mean = None
    if kind == "random_uniform":
        probs = legal[0].to(dtype=torch.float32)
        probs = probs / probs.sum()
        action = int(torch.multinomial(probs, 1, generator=generator).item())
    else:
        x = observation["x"].to(device)
        masks = observation["masks"].to(device)
        portfolio = observation["portfolio"].to(device)
        with torch.no_grad():
            if kind == "ppo":
                _hidden, logits, position_mean, _position_log_std = policy(x, masks, portfolio)
            else:
                _value, logits, _positive = policy(x, masks, portfolio)
                position_mean = None
        logits = logits[0].masked_fill(~legal[0], -torch.inf)
        if candidate["name"] in {"v70_deterministic_half_size", "always_flat"}:
            action = int(logits.argmax().item())
        else:
            temp = max(float(candidate["temperature"]), 1e-6)
            probs = torch.softmax(logits / temp, dim=-1)
            mix = float(candidate["uniform_mix"])
            if mix:
                uniform = legal[0].to(dtype=probs.dtype)
                uniform = uniform / uniform.sum()
                probs = (1.0 - mix) * probs + mix * uniform
            action = int(torch.multinomial(probs, 1, generator=generator).item())
    if action not in ppo.OPEN_ACTIONS:
        return action, 0.0
    if candidate["size"] == "half":
        size = 0.5
    elif candidate["size"] == "random":
        size = float(torch.rand((), device=device, generator=generator).item())
    else:
        size = float(torch.sigmoid(position_mean[0]).item())
    return action, min(max(size, 0.0), 1.0)


def _run_episode(env_factory, template, start: int, candidate: dict,
                 policy, seed: int) -> dict:
    env = env_factory(candidate["name"])
    env.eligible_starts = [start]
    observation = env.reset(seed=seed)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    steps = []
    equity_high = 1.0
    max_drawdown = 0.0
    actions = Counter()
    fees = funding = 0.0
    for _ in range(env.episode_steps):
        action, size = _sample(policy, candidate["kind"], observation, candidate, generator)
        next_observation, reward, terminated, truncated, info = env.step(action, size)
        equity_after = float(info["equity_after"])
        equity_high = max(equity_high, equity_after)
        max_drawdown = max(max_drawdown, 1.0 - equity_after / max(equity_high, 1e-8))
        fees += float(info["entry_cost"]) + float(info["exit_cost"]) + float(info["liquidation_surcharge"])
        funding += float(info["funding_cashflow"])
        actions[supervised.ACTION_NAMES[action]] += 1
        steps.append({
            "decision_time_ms": int(info["decision_time_ms"]),
            "observation": rollout._cpu_observation(observation),
            "action": action, "proposed_size": size,
            "reward": float(reward), "equity_before": float(info["equity_before"]),
            "equity_after": equity_after,
            "executed_action": info["executed_action"],
            "executed_notional": float(info["executed_notional"]),
            "entry_cost": float(info["entry_cost"]), "exit_cost": float(info["exit_cost"]),
            "funding_cashflow": float(info["funding_cashflow"]),
            "stop_exit": bool(info["stop_exit"]),
            "maintenance_liquidation": bool(info["maintenance_liquidation"]),
            "terminated": bool(terminated), "truncated": bool(truncated),
        })
        observation = next_observation
        if terminated or truncated:
            break
    if not steps or not steps[-1]["terminated"] or steps[-1]["truncated"]:
        raise RuntimeError("trajectory search requires a complete terminated episode")
    net_bps = (env.balance - 1.0) * 10_000.0
    return {
        "candidate": candidate["name"], "window_start_index": start,
        "seed": seed, "net_return_bps": net_bps,
        "max_drawdown_fraction": max_drawdown,
        "fees_and_slippage_equity_fraction": fees,
        "funding_equity_fraction": funding,
        "opens": int(env.counts["opens"]),
        "closes": int(env.counts["model_closes"]),
        "stop_exits": int(env.counts["stop_exits"]),
        "actions": dict(actions), "steps": steps,
    }


def _summary(episodes: list[dict]) -> dict:
    returns = [float(row["net_return_bps"]) for row in episodes]
    return {
        "episode_count": len(episodes),
        "mean_net_return_bps": mean(returns) if returns else 0.0,
        "median_net_return_bps": median(returns) if returns else 0.0,
        "positive_fraction": sum(value > 0 for value in returns) / len(returns) if returns else 0.0,
        "worst_episode_bps": min(returns) if returns else 0.0,
        "mean_max_drawdown_fraction": mean(row["max_drawdown_fraction"] for row in episodes) if episodes else 0.0,
        "max_drawdown_fraction": max((row["max_drawdown_fraction"] for row in episodes), default=0.0),
        "mean_fees_slippage_bps": mean(row["fees_and_slippage_equity_fraction"] * 10_000.0 for row in episodes) if episodes else 0.0,
        "mean_funding_bps": mean(row["funding_equity_fraction"] * 10_000.0 for row in episodes) if episodes else 0.0,
        "opens": sum(row["opens"] for row in episodes),
        "closes": sum(row["closes"] for row in episodes),
        "stop_exits": sum(row["stop_exits"] for row in episodes),
        "actions": dict(sum((Counter(row["actions"]) for row in episodes), Counter())),
    }


def _write_episode(stream, episode: dict) -> dict:
    """Persist full observations immediately and retain only compact metrics in RAM."""
    stream.write(json.dumps(episode, separators=(",", ":"), allow_nan=False) + "\n")
    compact = {key: value for key, value in episode.items() if key != "steps"}
    compact["transition_count"] = len(episode["steps"])
    return compact


def run_search(env_factory, ppo_model, supervised_model, *, output_dir: Path,
               max_windows: int = 32, elite_fraction: float = 0.10,
               random_trajectories_per_window: int = 128,
               seed: int = 20261450) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("trajectory search requires the Kaggle CUDA device")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite trajectory search output {output_dir}")
    template = env_factory("search-template")
    starts = disjoint_starts(template, max_windows)
    if len(starts) < 12:
        raise ValueError(f"need at least 12 non-overlapping Train windows; found {len(starts)}")
    split = max(1, int(len(starts) * 0.75))
    discovery_starts, verification_starts = starts[:split], starts[split:]
    ppo_model.eval()
    supervised_model.eval()
    output_dir.mkdir(parents=True)
    archive = output_dir / "all-trajectories.jsonl.gz"
    all_episodes = []
    started_at = time.monotonic()
    random_candidate = {
        "name": "uniform_random_actions_and_sizes",
        "kind": "random_uniform",
        "temperature": 1.0,
        "uniform_mix": 1.0,
        "size": "random",
    }
    randomized_episodes = []
    global_window_index = {start: index for index, start in enumerate(starts)}
    flat_episodes = []
    flat_candidate = {"name": "always_flat", "kind": "ppo", "temperature": 1.0,
                      "uniform_mix": 0.0, "size": "half"}
    with gzip.open(archive, "wt", encoding="utf-8") as stream:
        for candidate_index, candidate in enumerate(SEARCH_CANDIDATES):
            policy = ppo_model if candidate["kind"] == "ppo" else supervised_model
            for split_name, subset in (("discovery", discovery_starts), ("verification", verification_starts)):
                for window_index, start in enumerate(subset):
                    episode_seed = seed + candidate_index * 10_000 + window_index + (0 if split_name == "discovery" else 5000)
                    episode = _run_episode(env_factory, template, start, candidate, policy, episode_seed)
                    episode["window_split"] = split_name
                    all_episodes.append(_write_episode(stream, episode))
                    del episode
        for split_name, subset in (("discovery", discovery_starts), ("verification", verification_starts)):
            for window_index, start in enumerate(subset):
                window_episodes = []
                for trajectory_index in range(random_trajectories_per_window):
                    episode_seed = seed + 2_000_000 + global_window_index[start] * 10_000 + trajectory_index
                    episode = _run_episode(env_factory, template, start, random_candidate,
                                           ppo_model, episode_seed)
                    episode["window_split"] = split_name
                    compact = _write_episode(stream, episode)
                    randomized_episodes.append(compact)
                    window_episodes.append(compact)
                    del episode
                print(json.dumps({
                    "event": "laya_v1_random_trajectory_progress",
                    "split": split_name,
                    "window_index": window_index + 1,
                    "window_count": len(subset),
                    "trajectories_in_window": len(window_episodes),
                    "random_trajectories_completed": len(randomized_episodes),
                    "random_trajectory_total": len(starts) * random_trajectories_per_window,
                    "elapsed_seconds": round(time.monotonic() - started_at, 1),
                    "device": torch.cuda.get_device_name(0),
                }, sort_keys=True), flush=True)
        for window_index, start in enumerate(starts):
            episode = _run_episode(env_factory, template, start, flat_candidate, ppo_model,
                                   seed + 900_000 + window_index)
            episode["window_split"] = "verification" if start in verification_starts else "discovery"
            flat_episodes.append(_write_episode(stream, episode))
            del episode
    discovery = defaultdict(list)
    verification = defaultdict(list)
    for episode in all_episodes:
        (discovery if episode["window_split"] == "discovery" else verification)[episode["candidate"]].append(episode)
    random_discovery = [row for row in randomized_episodes if row["window_split"] == "discovery"]
    random_verification = [row for row in randomized_episodes if row["window_split"] == "verification"]
    candidate_discovery = {name: _summary(rows) for name, rows in discovery.items()}
    candidate_verification = {name: _summary(rows) for name, rows in verification.items()}
    candidate_discovery[random_candidate["name"]] = _summary(random_discovery)
    candidate_verification[random_candidate["name"]] = _summary(random_verification)
    # Candidate selection uses discovery windows only. A hard drawdown breach is ineligible.
    eligible = [name for name in candidate_discovery
                if candidate_discovery[name]["max_drawdown_fraction"] <= 0.15]
    ranking = sorted(
        eligible or list(discovery),
        key=lambda name: (
            candidate_discovery[name]["mean_net_return_bps"],
            -candidate_discovery[name]["mean_fees_slippage_bps"],
            -candidate_discovery[name]["max_drawdown_fraction"],
        ), reverse=True)
    best_candidate = ranking[0]
    search_episodes = all_episodes + randomized_episodes
    elite_pool = [row for row in search_episodes if row["window_split"] == "discovery"]
    elite_pool.sort(key=lambda row: (
        row["max_drawdown_fraction"] > 0.15,
        row["net_return_bps"],
        -row["fees_and_slippage_equity_fraction"],
    ), reverse=True)
    elite_count = max(1, math.ceil(len(elite_pool) * elite_fraction))
    elite_ids = [f"{row['candidate']}:{row['window_start_index']}:{row['seed']}"
                 for row in elite_pool[:elite_count]]
    report = {
        "schema": "laya_v1_train_trajectory_search_v1",
        "split": "train_only",
        "trajectory_count": len(search_episodes) + len(flat_episodes),
        "search_candidate_trajectory_count": len(search_episodes),
        "randomized_trajectory_count": len(randomized_episodes),
        "random_trajectories_per_window": random_trajectories_per_window,
        "randomized_trajectory_policy": random_candidate,
        "always_flat_reference_trajectory_count": len(flat_episodes),
        "transition_count": sum(row["transition_count"] for row in search_episodes + flat_episodes),
        "unique_market_windows": len(starts),
        "discovery_windows": len(discovery_starts),
        "verification_windows": len(verification_starts),
        "candidate_definitions": list(SEARCH_CANDIDATES) + [random_candidate],
        "candidate_discovery_scores": candidate_discovery,
        "candidate_verification_scores": candidate_verification,
        "randomized_window_scores": {
            split_name: {
                str(start): _summary([row for row in rows
                                      if row["window_start_index"] == start])
                for start in subset
            }
            for split_name, rows, subset in (
                ("discovery", random_discovery, discovery_starts),
                ("verification", random_verification, verification_starts),
            )
        },
        "always_flat_discovery": _summary([row for row in flat_episodes if row["window_split"] == "discovery"]),
        "always_flat_verification": _summary([row for row in flat_episodes if row["window_split"] == "verification"]),
        "selected_candidate_from_discovery_only": best_candidate,
        "selected_candidate_verification_score": candidate_verification[best_candidate],
        "elite_fraction": elite_fraction,
        "elite_trajectory_count": elite_count,
        "elite_trajectory_ids": elite_ids,
        "elite_selection_rule": "top discovery-window episode net return after costs, excluding max drawdown above 15%; verification windows are never used for selection",
        "elite_trajectories_are_training_labels": False,
        "episode_count_is_not_independent_market_sample_count": True,
        "learning_performed": False,
        "optimizer_update_performed": False,
        "validation_read": False,
        "sealed_forward_read": False,
        "all_trajectories_preserved": True,
        "trajectory_archive": str(archive),
        "risk_assumptions": {
            "fees_and_slippage_in_reward": True,
            "funding_in_reward": True,
            "max_drawdown_hard_gate_fraction": 0.15,
            "candidate_trajectory_is_not_independent_market_sample": True,
        },
    }
    (output_dir / "search-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
