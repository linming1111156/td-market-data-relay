import sys
import tempfile
import unittest
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import laya_v1_ppo as ppo  # noqa: E402
import laya_v1_train_action_decision as supervised  # noqa: E402


class LayaPPOPrimitiveTests(unittest.TestCase):
    def test_frozen_trunk_and_actor_critic_shapes(self):
        source = supervised.ActionDecisionNet()
        model = ppo.LayaPPOActorCritic(source, freeze_backbone=True)
        model.train()
        x = torch.randn(2, 4, supervised.MAX_TOKENS, 8)
        masks = torch.zeros(2, 4, supervised.MAX_TOKENS, dtype=torch.bool)
        masks[:, :, -1] = True
        portfolio = torch.zeros(2, supervised.PORTFOLIO_FIELDS)
        legal = torch.tensor([[True, True, True, False],
                              [False, False, True, True]])
        sampled = model.sample(x, masks, portfolio, legal)
        self.assertTrue(bool(legal.gather(1, sampled["action"].unsqueeze(1)).all()))
        self.assertEqual(sampled["size"].shape, (2,))
        open_mask = (sampled["action"] == ppo.OPEN_ACTIONS[0]) | (sampled["action"] == ppo.OPEN_ACTIONS[1])
        self.assertTrue(bool(((sampled["size"][open_mask] > 0) &
                              (sampled["size"][open_mask] < 1)).all()))
        self.assertTrue(bool((sampled["size"][~open_mask] == 0).all()))
        evaluated = model.evaluate_actions(x, masks, portfolio, legal,
                                           sampled["action"], sampled["size"])
        self.assertTrue(torch.allclose(sampled["log_prob"], evaluated["log_prob"], atol=1e-5))
        q = model.critic_q(evaluated["hidden"], sampled["action"], sampled["size"])
        self.assertEqual(q.shape, (2,))
        value = model.state_value(evaluated["hidden"])
        self.assertEqual(value.shape, (2,))
        loss = ppo.ppo_loss(evaluated["log_prob"], sampled["log_prob"].detach(),
                            torch.ones(2), q, q.detach(), value, value.detach(), torch.zeros(2),
                            evaluated["joint_entropy_sample"])
        loss["loss"].backward()
        self.assertTrue(all(param.grad is None for param in model.encoder.parameters()))
        self.assertTrue(any(param.grad is not None for param in model.position_head.parameters()))
        self.assertTrue(any(param.grad is not None for param in model.value_head.parameters()))

    def test_gae_respects_terminal_and_truncated_boundaries(self):
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.tensor([0.5, 0.4, 0.3])
        next_values = torch.tensor([0.4, 0.2, 0.0])
        terminated = torch.tensor([False, False, True])
        truncated = torch.tensor([False, True, False])
        advantages, returns = ppo.generalized_advantage_estimate(
            rewards, values, next_values, terminated, truncated,
            gamma=1.0, gae_lambda=1.0)
        self.assertTrue(torch.allclose(advantages, torch.tensor([2.7, 1.8, 2.7])))
        self.assertTrue(torch.allclose(returns, torch.tensor([3.2, 2.2, 3.0])))

    def test_supervised_checkpoint_load_is_read_only_and_freezes_backbone(self):
        source = supervised.ActionDecisionNet()
        original = {name: value.clone() for name, value in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "supervised.pt"
            torch.save({"state_dict": source.state_dict(), "epoch": 4,
                        "parameter_count": sum(p.numel() for p in source.parameters())},
                       checkpoint_path)
            model, metadata = ppo.load_supervised_init(checkpoint_path)
            after = torch.load(checkpoint_path, weights_only=True)
        self.assertEqual(metadata["source_checkpoint_epoch"], 4)
        self.assertTrue(metadata["backbone_frozen"])
        self.assertTrue(all(torch.equal(original[name], after["state_dict"][name])
                            for name in original))
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
