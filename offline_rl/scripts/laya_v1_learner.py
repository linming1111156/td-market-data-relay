#!/usr/bin/env python3
"""Centralized PPO updates from one frozen, same-policy Laya rollout batch."""
from __future__ import annotations

from dataclasses import dataclass
import os
import tempfile
from pathlib import Path

import torch

import laya_v1_ppo as ppo
import laya_v1_rollout as rollout


@dataclass(frozen=True)
class LearnerConfig:
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    epochs: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 1.0
    target_kl: float = 0.03
    loss: ppo.PPOLossConfig = ppo.PPOLossConfig()

    def __post_init__(self):
        if self.learning_rate <= 0 or self.epochs < 1 or self.minibatch_size < 1:
            raise ValueError("learning rate, epochs and minibatch size must be positive")
        if self.max_grad_norm <= 0 or self.target_kl <= 0:
            raise ValueError("gradient norm and target KL must be positive")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and GAE lambda must be in [0,1]")


def _observation_tensors(steps: list[dict], device: torch.device):
    observations = [step["observation"] for step in steps]
    required = {"x", "masks", "portfolio", "legal"}
    for observation in observations:
        if set(observation) != required:
            raise ValueError("rollout observation fields do not match the frozen PPO contract")
    x = torch.tensor([row["x"][0] for row in observations], dtype=torch.float32, device=device)
    masks = torch.tensor([row["masks"][0] for row in observations], dtype=torch.bool, device=device)
    portfolio = torch.tensor([row["portfolio"][0] for row in observations],
                             dtype=torch.float32, device=device)
    legal = torch.tensor([row["legal"][0] for row in observations],
                         dtype=torch.bool, device=device)
    return x, masks, portfolio, legal


def _discounted_monte_carlo_returns(rewards: torch.Tensor,
                                    terminated: torch.Tensor,
                                    gamma: float) -> torch.Tensor:
    """Compute complete-episode discounted returns without a value bootstrap."""
    if rewards.ndim != 1 or terminated.shape != rewards.shape or rewards.numel() == 0:
        raise ValueError("Monte Carlo returns require non-empty one-dimensional episode tensors")
    if not bool(terminated[-1]) or bool(terminated[:-1].any()):
        raise ValueError("Monte Carlo critic targets require one terminal at the episode end")
    returns = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.numel() - 1, -1, -1):
        carry = rewards[index] + gamma * carry
        returns[index] = carry
    return returns


def _advantages(trajectories: list[dict], device: torch.device,
                config: LearnerConfig) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
    prepared, advantages, returns = [], [], []
    for trajectory in trajectories:
        steps = trajectory["steps"]
        rewards = torch.tensor([step["reward"] for step in steps], dtype=torch.float32, device=device)
        values = torch.tensor([step["old_value"] for step in steps], dtype=torch.float32, device=device)
        terminated = torch.tensor([step["terminated"] for step in steps], dtype=torch.bool, device=device)
        truncated = torch.tensor([step["truncated"] for step in steps], dtype=torch.bool, device=device)
        if bool(truncated.any()):
            raise ValueError("truncated rollouts need a sampled bootstrap action before PPO update")
        next_values = torch.zeros_like(values)
        if len(steps) > 1:
            next_values[:-1] = values[1:]
        adv, _gae_return_target = ppo.generalized_advantage_estimate(
            rewards, values, next_values, terminated, truncated,
            gamma=config.gamma, gae_lambda=config.gae_lambda)
        critic_target = _discounted_monte_carlo_returns(rewards, terminated, config.gamma)
        prepared.append({"steps": steps})
        advantages.append(adv)
        returns.append(critic_target)
    all_advantages = torch.cat(advantages)
    all_returns = torch.cat(returns)
    normalized = (all_advantages - all_advantages.mean()) / all_advantages.std(
        unbiased=False).clamp_min(1e-8)
    return prepared, normalized, all_returns


def train_ppo_batch(model: ppo.LayaPPOActorCritic, batch: dict, *, seed: int,
                    device: str | torch.device = "cuda",
                    config: LearnerConfig = LearnerConfig(),
                    optimizer: torch.optim.Optimizer | None = None) -> dict:
    """Apply PPO epochs to one complete on-policy batch and return diagnostics."""
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for PPO learner but unavailable")
    if batch.get("schema") != "laya_v1_on_policy_rollout_v1":
        raise ValueError("unsupported rollout schema")
    trajectories = batch.get("trajectories")
    summary = rollout.validate_rollout_batch(
        trajectories, expected_policy_version=batch.get("policy_version", ""),
        expected_policy_sha256=batch.get("policy_sha256"))
    actual_hash = rollout.policy_state_sha256(model)
    if actual_hash != batch.get("policy_sha256"):
        raise ValueError("learner weights do not match the rollout's frozen policy snapshot")
    if any(step.get("split") != "train" for tr in trajectories for step in tr["steps"]):
        raise ValueError("PPO updates may only use Train-split rollout transitions")
    steps = [step for trajectory in trajectories for step in trajectory["steps"]]
    if len(steps) < 2:
        raise ValueError("PPO update requires at least two transitions")
    if any(not torch.isfinite(torch.tensor(float(step["old_log_prob"])))
           for step in steps):
        raise ValueError("rollout contains non-finite old log probabilities")

    model = model.to(target_device)
    model.eval()
    x, masks, portfolio, legal = _observation_tensors(steps, target_device)
    actions = torch.tensor([step["action"] for step in steps], dtype=torch.long, device=target_device)
    sizes = torch.tensor([step["proposed_size"] for step in steps],
                         dtype=torch.float32, device=target_device)
    old_log_prob = torch.tensor([step["old_log_prob"] for step in steps],
                                dtype=torch.float32, device=target_device)
    old_q = torch.tensor([step["old_q"] for step in steps], dtype=torch.float32, device=target_device)
    old_value = torch.tensor([step["old_value"] for step in steps], dtype=torch.float32, device=target_device)
    with torch.no_grad():
        initial = model.evaluate_actions(x, masks, portfolio, legal, actions, sizes)
        evaluated_old_q = model.critic_q(initial["hidden"], actions, sizes)
        evaluated_old_value = model.state_value(initial["hidden"])
        initial_ratio = torch.exp(initial["log_prob"] - old_log_prob)
        max_initial_ratio_error = float((initial_ratio - 1.0).abs().max().item())
        max_initial_q_error = float((evaluated_old_q - old_q).abs().max().item())
        max_initial_value_error = float((evaluated_old_value - old_value).abs().max().item())
    if (max_initial_ratio_error > 1e-4 or max_initial_q_error > 1e-4
            or max_initial_value_error > 1e-4):
        raise ValueError("stored on-policy log probabilities/Q/V do not reproduce from the frozen policy")

    _, advantages, returns = _advantages(trajectories, target_device, config)
    if optimizer is None:
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=config.learning_rate)
    permutation_rng = torch.Generator(device="cpu")
    permutation_rng.manual_seed(seed)
    metrics = {"loss": 0.0, "actor_loss": 0.0, "critic_loss": 0.0,
               "value_loss": 0.0, "entropy": 0.0, "approximate_kl": 0.0, "clip_fraction": 0.0,
               "gradient_norm": 0.0}
    optimizer_steps = 0
    early_stop = False
    for _epoch in range(config.epochs):
        permutation = torch.randperm(len(steps), generator=permutation_rng)
        epoch_kl = 0.0
        epoch_count = 0
        model.train(True)
        for start in range(0, len(steps), config.minibatch_size):
            index = permutation[start:start + config.minibatch_size].to(target_device)
            evaluated = model.evaluate_actions(x[index], masks[index], portfolio[index],
                                               legal[index], actions[index], sizes[index])
            new_q = model.critic_q(evaluated["hidden"], actions[index], sizes[index])
            new_value = model.state_value(evaluated["hidden"])
            losses = ppo.ppo_loss(
                evaluated["log_prob"], old_log_prob[index], advantages[index], new_q,
                old_q[index], new_value, old_value[index], returns[index],
                evaluated["joint_entropy_sample"], config.loss)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), config.max_grad_norm)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("non-finite PPO gradient norm")
            optimizer.step()
            count = int(index.numel())
            for key in ("loss", "actor_loss", "critic_loss", "value_loss", "entropy",
                        "approximate_kl", "clip_fraction"):
                metrics[key] += float(losses[key].detach().item()) * count
            metrics["gradient_norm"] += float(grad_norm.detach().item()) * count
            optimizer_steps += 1
            epoch_kl += float(losses["approximate_kl"].item()) * count
            epoch_count += count
        if epoch_kl / max(epoch_count, 1) > config.target_kl:
            early_stop = True
            break
    for key in metrics:
        metrics[key] /= max(len(steps) * max(1, _epoch + 1), 1)
    updated_hash = rollout.policy_state_sha256(model)
    return {"schema": "laya_v1_ppo_update_report_v1",
            "policy_version_before": batch["policy_version"],
            "policy_sha256_before": actual_hash,
            "policy_sha256_after": updated_hash,
            "policy_changed": updated_hash != actual_hash,
            "seed": seed, "device": str(target_device),
            "trajectory_count": summary["trajectory_count"],
            "agent_step_count": summary["agent_step_count"],
            "unique_market_decision_times": summary["unique_market_decision_times"],
            "optimizer_steps": optimizer_steps, "epochs_completed": _epoch + 1,
            "early_stop_target_kl": early_stop,
            "max_initial_ratio_error": max_initial_ratio_error,
            "max_initial_q_error": max_initial_q_error,
            "max_initial_value_error": max_initial_value_error,
            "actor_advantage_type": "gae_using_old_state_value_baseline",
            "critic_target_type": "discounted_monte_carlo_return_to_go",
            "critic_target_mean": float(returns.mean().item()),
            "critic_target_std": float(returns.std(unbiased=False).item()),
            "config": {"learning_rate": config.learning_rate, "gamma": config.gamma,
                       "gae_lambda": config.gae_lambda, "epochs": config.epochs,
                       "minibatch_size": config.minibatch_size,
                       "max_grad_norm": config.max_grad_norm,
                       "target_kl": config.target_kl,
                       "clip_ratio": config.loss.clip_ratio,
                       "value_weight": config.loss.value_weight,
                       "entropy_weight": config.loss.entropy_weight},
            "metrics": metrics}


def save_ppo_checkpoint(path: Path, model: ppo.LayaPPOActorCritic,
                        optimizer: torch.optim.Optimizer, *, report: dict,
                        source_checkpoint: dict) -> dict:
    """Write a new checkpoint and optimizer state without replacing anything."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite PPO checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "laya_v1_ppo_checkpoint_v1",
               "state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(),
               "update_report": report,
               "source_supervised_checkpoint": source_checkpoint}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        torch.save(payload, temporary)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite PPO checkpoint: {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {"path": str(path), "bytes": path.stat().st_size,
            "policy_sha256": rollout.policy_state_sha256(model),
            "source_checkpoint_sha256": source_checkpoint.get("source_checkpoint_sha256"),
            "optimizer_state_saved": True}
