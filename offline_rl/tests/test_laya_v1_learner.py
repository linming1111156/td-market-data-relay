import sys
import tempfile
import unittest
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import laya_v1_learner as learner  # noqa: E402
import laya_v1_ppo as ppo  # noqa: E402
import laya_v1_rollout as rollout  # noqa: E402
import laya_v1_train_action_decision as supervised  # noqa: E402


class TinyEnv:
    def __init__(self):
        self.index = 0

    def observation(self):
        x = torch.zeros(1, 4, supervised.MAX_TOKENS, 8)
        masks = torch.zeros(1, 4, supervised.MAX_TOKENS, dtype=torch.bool)
        masks[:, :, -1] = True
        return {"x": x, "masks": masks,
                "portfolio": torch.zeros(1, supervised.PORTFOLIO_FIELDS),
                "legal": torch.tensor([[True, True, True, False]])}

    def reset(self, *, seed):
        self.index = 0
        return self.observation()

    def step(self, action, size):
        self.index += 1
        reward = (0.001 if action == supervised.ACTION_INDEX["LONG"] else
                  -0.0007 if action == supervised.ACTION_INDEX["SHORT"] else 0.0002)
        ended = self.index == 3
        return self.observation(), reward, ended, False, {
            "decision_time_ms": self.index * 900_000,
            "executed_action": supervised.ACTION_NAMES[action],
            "executed_notional": size, "equity_before": 1.0,
            "equity_after": 1.0 + reward, "initial_episode_equity": 1.0,
            "environment_version": "synthetic-learner-test-v1",
            "split": "train", "reward_basis": "net_equity_delta",
        }


class LayaPPOLearnerTests(unittest.TestCase):
    def test_one_update_reproduces_behavior_policy_and_freezes_backbone(self):
        torch.manual_seed(1001)
        model = ppo.LayaPPOActorCritic(supervised.ActionDecisionNet(), freeze_backbone=True)
        encoder_before = [parameter.detach().clone() for parameter in model.encoder.parameters()]
        batch = rollout.collect_multi_agent_rollouts(
            model, lambda _agent_id: TinyEnv(),
            [rollout.AgentSpec("agent-a", 11), rollout.AgentSpec("agent-b", 22)],
            policy_version="synthetic-pilot-v0", max_steps_per_agent=3)
        config = learner.LearnerConfig(epochs=2, minibatch_size=3, target_kl=10.0)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=config.learning_rate)
        report = learner.train_ppo_batch(model, batch, seed=77, device="cpu",
                                         config=config, optimizer=optimizer)
        self.assertLess(report["max_initial_ratio_error"], 1e-4)
        self.assertLess(report["max_initial_q_error"], 1e-4)
        self.assertEqual(report["optimizer_steps"], 4)
        self.assertTrue(report["policy_changed"])
        self.assertTrue(all(torch.equal(before, after)
                            for before, after in zip(encoder_before,
                                                     model.encoder.parameters(), strict=True)))

    def test_checkpoint_saves_optimizer_and_refuses_overwrite(self):
        model = ppo.LayaPPOActorCritic(supervised.ActionDecisionNet())
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=3e-4)
        report = {"schema": "test-report"}
        source = {"source_checkpoint_sha256": "source-test-hash"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new-ppo.pt"
            saved = learner.save_ppo_checkpoint(path, model, optimizer,
                                                report=report, source_checkpoint=source)
            self.assertTrue(path.is_file())
            self.assertTrue(saved["optimizer_state_saved"])
            payload = torch.load(path, weights_only=False)
            self.assertIn("optimizer_state_dict", payload)
            self.assertEqual(payload["update_report"], report)
            with self.assertRaises(FileExistsError):
                learner.save_ppo_checkpoint(path, model, optimizer,
                                            report=report, source_checkpoint=source)


if __name__ == "__main__":
    unittest.main()
