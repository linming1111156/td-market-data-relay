#!/usr/bin/env python3
"""Reproducible same-snapshot multi-agent rollout collection primitives.

The collector is deliberately simulator-agnostic. A Laya environment must
implement the documented reset/step contract and provide its actual ledger
results in ``info``; this module never fabricates fills or rewards.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import torch

import laya_v1_ppo as ppo


class RolloutEnvironment(Protocol):
    def reset(self, *, seed: int) -> dict[str, torch.Tensor]: ...

    def step(self, action: int, size: float) -> tuple[
        dict[str, torch.Tensor], float, bool, bool, dict
    ]: ...


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    seed: int


def policy_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def freeze_policy_snapshot(model: ppo.LayaPPOActorCritic) -> tuple[
        ppo.LayaPPOActorCritic, str]:
    """Make the immutable CPU source snapshot shared by all rollout agents."""
    # deepcopy preserves the exact architecture/configuration and avoids
    # touching the learner's parameters or optimizer state.
    import copy
    snapshot = copy.deepcopy(model).to("cpu")
    snapshot.eval()
    for parameter in snapshot.parameters():
        parameter.requires_grad_(False)
    return snapshot, policy_state_sha256(snapshot)


def _observation(obs: dict[str, torch.Tensor], device: torch.device):
    required = {"x", "masks", "portfolio", "legal"}
    if not required.issubset(obs):
        raise ValueError(f"observation missing fields: {sorted(required - set(obs))}")
    x, masks = obs["x"].to(device), obs["masks"].to(device)
    portfolio, legal = obs["portfolio"].to(device), obs["legal"].to(device)
    if x.shape[0] != 1 or masks.shape[0] != 1 or portfolio.shape[0] != 1 or legal.shape[0] != 1:
        raise ValueError("each environment observation must have batch size one")
    return x, masks, portfolio, legal


def _cpu_observation(obs: dict[str, torch.Tensor]) -> dict[str, list]:
    return {name: obs[name].detach().cpu().tolist()
            for name in ("x", "masks", "portfolio", "legal")}


def collect_multi_agent_rollouts(
    model: ppo.LayaPPOActorCritic,
    env_factory: Callable[[str], RolloutEnvironment],
    agents: list[AgentSpec],
    *,
    policy_version: str,
    max_steps_per_agent: int,
    device: str | torch.device = "cpu",
) -> dict:
    """Collect complete episodes with one fixed policy snapshot and per-agent RNG."""
    if not policy_version.strip():
        raise ValueError("policy_version must be non-empty")
    if not agents or max_steps_per_agent <= 0:
        raise ValueError("agents and a positive max_steps_per_agent are required")
    if len({agent.agent_id for agent in agents}) != len(agents):
        raise ValueError("agent_id values must be unique")
    if len({agent.seed for agent in agents}) != len(agents):
        raise ValueError("each agent must use a distinct seed")

    target_device = torch.device(device)
    snapshot, policy_hash = freeze_policy_snapshot(model)
    agent_model = snapshot.to(target_device)
    agent_hashes = {policy_state_sha256(agent_model)}
    trajectories = []
    for spec in agents:
        # Independent host, NumPy, environment and Torch RNG streams. Torch
        # sampling itself receives the explicit generator below.
        rng_device = target_device.type if target_device.type == "cuda" else "cpu"
        generator = torch.Generator(device=rng_device)
        generator.manual_seed(spec.seed)
        env = env_factory(spec.agent_id)
        obs = env.reset(seed=spec.seed)
        records = []
        ended = False
        for _step in range(max_steps_per_agent):
            x, masks, portfolio, legal = _observation(obs, target_device)
            with torch.no_grad():
                sample = agent_model.sample(x, masks, portfolio, legal,
                                            generator=generator)
                action = sample["action"]
                size = sample["size"]
                q = agent_model.critic_q(sample["hidden"], action, size)
                value = agent_model.state_value(sample["hidden"])
            next_obs, reward, terminated, truncated, info = env.step(
                int(action.item()), float(size.item()))
            if "decision_time_ms" not in info:
                raise ValueError("environment info must include decision_time_ms")
            if info.get("split") != "train":
                raise ValueError("PPO rollouts may only collect from the train split")
            if info.get("reward_basis") != "net_equity_delta" or not info.get("environment_version"):
                raise ValueError("environment must identify its version and net-equity-delta reward")
            for field in ("executed_action", "executed_notional", "equity_before",
                          "equity_after", "initial_episode_equity"):
                if field not in info:
                    raise ValueError(f"environment info missing ledger field: {field}")
            initial_equity = float(info["initial_episode_equity"])
            if not math.isfinite(initial_equity) or initial_equity <= 0:
                raise ValueError("initial_episode_equity must be finite and positive")
            expected_reward = (float(info["equity_after"]) - float(info["equity_before"])) / initial_equity
            if not math.isclose(float(reward), expected_reward,
                                                        rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("reward does not equal normalized net equity change")
            record = {
                "decision_time_ms": int(info["decision_time_ms"]),
                "agent_id": spec.agent_id, "seed": spec.seed,
                "policy_version": policy_version, "policy_sha256": policy_hash,
                "action": int(action.item()), "proposed_size": float(size.item()),
                "old_log_prob": float(sample["log_prob"].item()),
                "old_q": float(q.item()), "reward": float(reward),
                "old_value": float(value.item()),
                "observation": _cpu_observation(obs),
                "next_observation": _cpu_observation(next_obs),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "executed_action": info.get("executed_action"),
                "executed_notional": info.get("executed_notional"),
                "equity_before": info.get("equity_before"),
                "equity_after": info.get("equity_after"),
                "initial_episode_equity": info.get("initial_episode_equity"),
                "entry_cost": info.get("entry_cost", 0.0),
                "exit_cost": info.get("exit_cost", 0.0),
                "funding_cashflow": info.get("funding_cashflow", 0.0),
                "funding_events": info.get("funding_events", 0),
                "stop_exit": info.get("stop_exit", False),
                "stop_gap_through": info.get("stop_gap_through", False),
                "stop_fill_price": info.get("stop_fill_price"),
                "maintenance_liquidation": info.get("maintenance_liquidation", False),
                "liquidation_fill_price": info.get("liquidation_fill_price"),
                "liquidation_surcharge": info.get("liquidation_surcharge", 0.0),
                "assumed_maintenance_margin_fraction": info.get(
                    "assumed_maintenance_margin_fraction"),
                "assumed_liquidation_surcharge_bps": info.get(
                    "assumed_liquidation_surcharge_bps"),
                "risk_blocked": info.get("risk_blocked", False),
                "terminal_liquidation": info.get("terminal_liquidation", False),
                "terminal_close_notional": info.get("terminal_close_notional", 0.0),
                "missing_prices_filled": info.get("missing_prices_filled", False),
                "environment_version": info.get("environment_version"),
                "split": info["split"], "reward_basis": info["reward_basis"],
            }
            records.append(record)
            obs = next_obs
            if terminated or truncated:
                ended = True
                break
        if not ended:
            raise RuntimeError(f"agent {spec.agent_id} rollout hit max steps without terminal/truncated flag")
        if not records:
            raise RuntimeError(f"agent {spec.agent_id} produced an empty trajectory")
        trajectories.append({"agent_id": spec.agent_id, "seed": spec.seed,
                             "policy_version": policy_version,
                             "policy_sha256": policy_hash, "complete": True,
                             "steps": records})
        agent_hashes.add(policy_state_sha256(agent_model))
    if agent_hashes != {policy_hash}:
        raise RuntimeError("agent policy parameters changed during rollout collection")
    report = validate_rollout_batch(trajectories, expected_policy_version=policy_version,
                                    expected_policy_sha256=policy_hash)
    return {"schema": "laya_v1_on_policy_rollout_v1", "policy_version": policy_version,
            "policy_sha256": policy_hash, "trajectories": trajectories,
            "summary": report}


def validate_rollout_batch(trajectories: list[dict], *,
                           expected_policy_version: str,
                           expected_policy_sha256: str | None = None) -> dict:
    if not trajectories:
        raise ValueError("rollout batch is empty")
    versions, hashes, times, agent_steps, environment_versions = set(), set(), set(), 0, set()
    for trajectory in trajectories:
        if not trajectory.get("complete") or not trajectory.get("steps"):
            raise ValueError("incomplete or empty trajectories cannot enter PPO batch")
        if trajectory.get("policy_version") != expected_policy_version:
            raise ValueError("rollout policy_version mismatch; reject the entire batch")
        versions.add(trajectory["policy_version"])
        hashes.add(trajectory.get("policy_sha256"))
        previous_time = None
        terminal_count = 0
        for step in trajectory["steps"]:
            if step.get("policy_version") != expected_policy_version:
                raise ValueError("step policy_version mismatch")
            if step.get("policy_sha256") != trajectory.get("policy_sha256"):
                raise ValueError("step policy hash differs from trajectory snapshot")
            timestamp = int(step["decision_time_ms"])
            if previous_time is not None and timestamp <= previous_time:
                raise ValueError("decision timestamps must strictly increase within each agent")
            previous_time = timestamp
            if not math.isfinite(float(step["reward"])):
                raise ValueError("non-finite reward in rollout")
            if step["terminated"] and step["truncated"]:
                raise ValueError("transition cannot be both terminated and truncated")
            terminal_count += int(step["terminated"] or step["truncated"])
            times.add(timestamp)
            if step.get("environment_version") is not None:
                environment_versions.add(step["environment_version"])
            agent_steps += 1
        if terminal_count != 1 or not (trajectory["steps"][-1]["terminated"] or
                                       trajectory["steps"][-1]["truncated"]):
            raise ValueError("each trajectory must end exactly once at its final step")
    if versions != {expected_policy_version} or len(hashes) != 1:
        raise ValueError("mixed policy versions or snapshots cannot enter a PPO batch")
    if expected_policy_sha256 is not None and hashes != {expected_policy_sha256}:
        raise ValueError("rollout policy hash does not match the frozen learner snapshot")
    if len(environment_versions) > 1:
        raise ValueError("rollout batch mixes environment versions")
    return {"trajectory_count": len(trajectories), "agent_step_count": agent_steps,
            "unique_market_decision_times": len(times),
            "repeated_agent_time_observations": agent_steps - len(times),
            "policy_versions": sorted(versions), "policy_sha256": next(iter(hashes)),
            "environment_versions": sorted(environment_versions)}


def write_rollout_batch(batch: dict, output_dir: Path) -> None:
    """Write a new rollout run; never overwrite an existing run directory."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite rollout output: {output_dir}")
    validate_rollout_batch(batch["trajectories"],
                           expected_policy_version=batch["policy_version"],
                           expected_policy_sha256=batch["policy_sha256"])
    output_dir.mkdir(parents=True)
    (output_dir / "manifest.json").write_text(json.dumps({
        "schema": batch["schema"], "policy_version": batch["policy_version"],
        "policy_sha256": batch["policy_sha256"], "summary": batch["summary"],
    }, indent=2) + "\n")
    with (output_dir / "trajectories.jsonl").open("w") as stream:
        for trajectory in batch["trajectories"]:
            stream.write(json.dumps(trajectory, separators=(",", ":"), allow_nan=False) + "\n")
