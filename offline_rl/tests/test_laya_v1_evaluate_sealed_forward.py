import sys
import unittest
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import laya_v1_env as env_module  # noqa: E402
import laya_v1_evaluate_sealed_forward as evaluate  # noqa: E402
import laya_v1_ppo as ppo  # noqa: E402
import laya_v1_train_action_decision as supervised  # noqa: E402

M = env_module.MINUTE_MS
T0 = 1_800_000_000_000


def make_features(count):
    lengths = {"1m": 60, "15m": 48, "1h": 24, "4h": 6}
    return [{"decision_time_ms": T0 + i * env_module.DECISION_MS,
             "frequencies": {name: [[0.0] * 8 for _ in range(lengths[name])]
                             for name in env_module.FREQUENCIES},
             "attention_masks": {name: [False] * (lengths[name] - 1) + [True]
                                 for name in env_module.FREQUENCIES}}
            for i in range(count)]


def make_market(count):
    end = T0 + count * env_module.DECISION_MS
    bars, marks = {}, {}
    for timestamp in range(T0 - M, end, M):
        bars[timestamp] = (100.0, 100.5, 99.5, 100.0)
        marks[timestamp] = (100.0, 100.2, 99.8, 100.0)
    return bars, marks


class LayaSealedEvaluationTests(unittest.TestCase):
    def test_evaluation_uses_nonoverlapping_sealed_windows_and_flat_baseline(self):
        features = make_features(3)
        bars, marks = make_market(3)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2,
                                      split_name="sealed_forward")
        starts = evaluate.disjoint_episode_starts(env)
        self.assertEqual(len(starts), 1)
        supervised_model = supervised.ActionDecisionNet().eval()
        ppo_model = ppo.LayaPPOActorCritic(supervised.ActionDecisionNet()).eval()
        flat_episodes = [evaluate._run_episode(env, starts[0], None, "flat", 1)]
        supervised_episode = evaluate._run_episode(env, starts[0], supervised_model,
                                                   "supervised", 2)
        ppo_episode = evaluate._run_episode(env, starts[0], ppo_model, "ppo", 3)
        self.assertEqual(flat_episodes[0]["net_return_bps"], 0.0)
        self.assertEqual(flat_episodes[0]["decisions"], 2)
        self.assertEqual(supervised_episode["decisions"], 2)
        self.assertEqual(ppo_episode["decisions"], 2)


if __name__ == "__main__":
    unittest.main()
