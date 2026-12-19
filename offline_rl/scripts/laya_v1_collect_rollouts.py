#!/usr/bin/env python3
"""Collect a read-only Train-split PPO warm-start rollout (no optimizer step)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import laya_v1_env as env_module
import laya_v1_ppo as ppo
import laya_v1_rollout as rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", required=True, type=Path)
    parser.add_argument("--market-db", required=True, type=Path)
    parser.add_argument("--mark-csv", required=True, type=Path)
    parser.add_argument("--funding-json", required=True, type=Path)
    parser.add_argument("--supervised-checkpoint", required=True, type=Path)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--episode-steps", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    if args.agents < 1:
        raise SystemExit("--agents must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; no CPU fallback was selected")

    # Source checkpoint is read-only. This command performs sampling only; it
    # creates no optimizer and cannot write a model checkpoint.
    model, checkpoint_metadata = ppo.load_supervised_init(
        args.supervised_checkpoint, map_location=device)
    model = model.to(device).eval()
    factory = env_module.create_env_factory(
        args.feature_dir, args.market_db, args.mark_csv, args.funding_json,
        episode_steps=args.episode_steps)
    if not factory.preflight["eligible_windows"]:
        raise SystemExit("no complete Train windows pass the market/Funding gap audit: " +
                         json.dumps(factory.preflight, sort_keys=True))
    agents = [rollout.AgentSpec(f"agent-{index:02d}", args.seed + index)
              for index in range(args.agents)]
    batch = rollout.collect_multi_agent_rollouts(
        model, factory, agents, policy_version=args.policy_version,
        max_steps_per_agent=args.episode_steps, device=device)
    batch["summary"]["environment_preflight"] = factory.preflight
    batch["summary"]["supervised_init"] = checkpoint_metadata
    rollout.write_rollout_batch(batch, args.output_dir)
    print(json.dumps({"event": "laya_v1_train_rollout_complete",
                      "output_dir": str(args.output_dir),
                      "policy_version": args.policy_version,
                      "summary": batch["summary"],
                      "optimizer_steps": 0,
                      "checkpoint_written": False}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
