import sys
import unittest
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import laya_v1_ppo as ppo  # noqa: E402
import laya_v1_rollout as rollout  # noqa: E402
import laya_v1_train_action_decision as supervised  # noqa: E402


class TinyEnv:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.i = 0

    def observation(self):
        x = torch.zeros(1, 4, supervised.MAX_TOKENS, 8)
        masks = torch.zeros(1, 4, supervised.MAX_TOKENS, dtype=torch.bool)
        masks[:, :, -1] = True
        return {"x": x, "masks": masks,
                "portfolio": torch.zeros(1, supervised.PORTFOLIO_FIELDS),
                "legal": torch.tensor([[True, True, True, False]])}

    def reset(self, *, seed):
        self.i = 0
        return self.observation()

    def step(self, action, size):
        self.i += 1
        ended = self.i == 3
        return self.observation(), 0.0, ended, False, {
            "decision_time_ms": self.i * 900_000,
            "executed_action": action, "executed_notional": size,
            "equity_before": 1.0, "equity_after": 1.0,
            "initial_episode_equity": 1.0,
            "environment_version": "test-ledger-v1", "split": "train",
            "reward_basis": "net_equity_delta",
        }


class LayaRolloutTests(unittest.TestCase):
    def test_agents_share_snapshot_but_count_market_times_once(self):
        model = ppo.LayaPPOActorCritic(supervised.ActionDecisionNet())
        specs = [rollout.AgentSpec("agent-a", 101), rollout.AgentSpec("agent-b", 202)]
        batch = rollout.collect_multi_agent_rollouts(
            model, lambda agent_id: TinyEnv(agent_id), specs,
            policy_version="warm-start-0", max_steps_per_agent=4)
        self.assertEqual(batch["summary"]["trajectory_count"], 2)
        self.assertEqual(batch["summary"]["agent_step_count"], 6)
        self.assertEqual(batch["summary"]["unique_market_decision_times"], 3)
        self.assertEqual(batch["summary"]["repeated_agent_time_observations"], 3)
        self.assertTrue(all(step["observation"]["x"] for tr in batch["trajectories"]
                            for step in tr["steps"]))

    def test_rejects_mixed_policy_versions(self):
        bad = [{"complete": True, "policy_version": "v1", "policy_sha256": "a",
                "steps": [{"decision_time_ms": 1, "policy_version": "v2",
                           "policy_sha256": "a", "reward": 0.0,
                           "terminated": True, "truncated": False}]}]
        with self.assertRaisesRegex(ValueError, "policy_version"):
            rollout.validate_rollout_batch(bad, expected_policy_version="v1")


if __name__ == "__main__":
    unittest.main()
