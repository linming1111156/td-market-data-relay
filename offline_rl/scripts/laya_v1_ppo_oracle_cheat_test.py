#!/usr/bin/env python3
"""End-to-end PPO oracle-observation check on a synthetic one-step market.

The only predictive input is a sign bit available in the observation before
the action. LONG earns +1% for positive bit and SHORT earns +1% for negative;
the wrong side loses 1%. HOLD/CLOSE are masked. This is a pipeline check,
not a market result or a strategy benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

import laya_v1_learner as learner
import laya_v1_ppo as ppo
import laya_v1_rollout as rollout
import laya_v1_train_action_decision as supervised


class OracleBandit:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.signal = 1
        self.seed = 0

    def reset(self, *, seed: int):
        self.seed = seed
        self.signal = 1 if random.Random(seed).getrandbits(1) else -1
        x = torch.zeros((1, 4, supervised.MAX_TOKENS, 8), dtype=torch.float32)
        masks = torch.zeros((1, 4, supervised.MAX_TOKENS), dtype=torch.bool)
        masks[0, 0, 0] = True
        portfolio = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0,
                                   float(self.signal), 1.0]], dtype=torch.float32)
        legal = torch.zeros((1, len(supervised.ACTION_NAMES)), dtype=torch.bool)
        legal[0, supervised.ACTION_INDEX["LONG"]] = True
        legal[0, supervised.ACTION_INDEX["SHORT"]] = True
        self.observation = {"x": x, "masks": masks,
                            "portfolio": portfolio, "legal": legal}
        return self.observation

    def step(self, action: int, size: float):
        if action not in (supervised.ACTION_INDEX["LONG"],
                          supervised.ACTION_INDEX["SHORT"]):
            raise ValueError("oracle environment received a masked action")
        correct = ((action == supervised.ACTION_INDEX["LONG"] and self.signal > 0)
                   or (action == supervised.ACTION_INDEX["SHORT"] and self.signal < 0))
        reward = 0.01 if correct else -0.01
        equity_after = 1.0 + reward
        info = {"decision_time_ms": 1_700_000_000_000 + self.seed * 1_000_000,
                "split": "train", "environment_version": "oracle-cheat-v1",
                "reward_basis": "net_equity_delta", "initial_episode_equity": 1.0,
                "equity_before": 1.0, "equity_after": equity_after,
                "executed_action": "LONG" if action == 0 else "SHORT",
                "executed_notional": float(size), "entry_cost": 0.0,
                "exit_cost": 0.0, "funding_cashflow": 0.0,
                "terminal_liquidation": False, "terminal_close_notional": 0.0,
                "missing_prices_filled": False}
        return self.observation, reward, True, False, info


def evaluate(model: ppo.LayaPPOActorCritic, device: torch.device,
             seeds: list[int]) -> dict:
    model.eval()
    correct = total = 0
    actions = {"LONG": 0, "SHORT": 0}
    with torch.no_grad():
        for seed in seeds:
            env = OracleBandit(f"eval-{seed}")
            obs = env.reset(seed=seed)
            _hidden, logits, _mean, _std = model(
                obs["x"].to(device), obs["masks"].to(device),
                obs["portfolio"].to(device))
            action = int(logits[0].masked_fill(~obs["legal"][0].to(device), -torch.inf)
                         .argmax().item())
            desired = 0 if env.signal > 0 else 1
            correct += int(action == desired)
            total += 1
            actions["LONG" if action == 0 else "SHORT"] += 1
    return {"accuracy": correct / total, "correct": correct, "count": total,
            "actions": actions}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--agents-per-update", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    if args.updates < 1 or args.agents_per_update < 8:
        raise ValueError("need at least one PPO update and eight agents per update")
    if not torch.cuda.is_available():
        raise RuntimeError("oracle PPO cheat test requires CUDA; no CPU fallback")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    source = supervised.ActionDecisionNet()
    model = ppo.LayaPPOActorCritic(source, freeze_backbone=False).to(device).eval()
    eval_seeds = list(range(1_000_000, 1_000_512))
    before = evaluate(model, device, eval_seeds)
    reports = []
    config = learner.LearnerConfig(learning_rate=3e-4, gamma=1.0,
                                   gae_lambda=0.95, epochs=4,
                                   minibatch_size=64, max_grad_norm=1.0,
                                   target_kl=0.03)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=config.learning_rate)
    for update_index in range(args.updates):
        first_seed = args.seed + 100_000 + update_index * args.agents_per_update
        agents = [rollout.AgentSpec(f"oracle-{update_index}-{i}", first_seed + i)
                  for i in range(args.agents_per_update)]
        batch = rollout.collect_multi_agent_rollouts(
            model, lambda agent_id: OracleBandit(agent_id), agents,
            policy_version=f"oracle-v{update_index:03d}", max_steps_per_agent=1,
            device=device)
        report = learner.train_ppo_batch(model, batch, seed=args.seed + update_index,
                                         device=device, config=config, optimizer=optimizer)
        reports.append({"update": update_index + 1,
                        "accuracy": evaluate(model, device, eval_seeds)["accuracy"],
                        "train_reward_mean": sum(step["reward"] for tr in batch["trajectories"]
                                                 for step in tr["steps"]) / batch["summary"]["agent_step_count"],
                        "entropy": report["metrics"].get("entropy"),
                        "approximate_kl": report["metrics"].get("approximate_kl"),
                        "clip_fraction": report["metrics"].get("clip_fraction"),
                        "optimizer_steps": report["optimizer_steps"]})
    after = evaluate(model, device, eval_seeds)
    result = {"schema": "laya_v1_ppo_oracle_cheat_test_v1",
              "device": torch.cuda.get_device_name(0),
              "synthetic_only": True, "real_market_data_used": False,
              "future_return_in_observation": False,
              "oracle_sign_in_observation_before_action": True,
              "reward": "+0.01 for correct direction, -0.01 for wrong direction",
              "before": before, "after": after, "updates": reports,
              "pass": after["accuracy"] >= 0.90 and after["accuracy"] > before["accuracy"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"event": "laya_ppo_oracle_cheat_test_complete",
                      "output": str(args.output), "before": before,
                      "after": after, "pass": result["pass"]}, sort_keys=True), flush=True)
    if not result["pass"]:
        raise RuntimeError("PPO failed the oracle-observation synthetic cheat test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
