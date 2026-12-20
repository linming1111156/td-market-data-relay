import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import laya_v1_env as env_module  # noqa: E402
import laya_v1_ppo as ppo  # noqa: E402
import laya_v1_rollout as rollout  # noqa: E402
import laya_v1_train_action_decision as supervised  # noqa: E402


M = env_module.MINUTE_MS
T0 = 1_800_000_000_000


def make_features(count, start=T0):
    lengths = {"1m": 60, "15m": 48, "1h": 24, "4h": 6}
    rows = []
    for i in range(count):
        rows.append({
            "decision_time_ms": start + i * env_module.DECISION_MS,
            "frequencies": {name: [[0.0] * 8 for _ in range(lengths[name])]
                            for name in env_module.FREQUENCIES},
            "attention_masks": {name: [False] * (lengths[name] - 1) + [True]
                                for name in env_module.FREQUENCIES},
        })
    return rows


def make_market(count, start=T0, *, price=100.0):
    end = start + count * env_module.DECISION_MS
    bars, marks = {}, {}
    for t in range(start - M, end, M):
        bars[t] = (price, price + 0.5, price - 0.5, price)
        marks[t] = (price, price + 0.2, price - 0.2, price)
    return bars, marks


class LayaTrainEnvironmentTests(unittest.TestCase):
    def test_round_trip_fees_are_charged_once_per_side_and_terminal_is_explicit(self):
        features = make_features(3)
        bars, marks = make_market(3)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        obs = env.reset(seed=1)
        _, reward_open, terminated, _, open_info = env.step(env_module.ACTION_INDEX["LONG"], 1.0)
        self.assertFalse(terminated)
        self.assertAlmostEqual(open_info["entry_cost"], 0.5 * env_module.SIDE_COST)
        self.assertAlmostEqual(reward_open, -0.5 * env_module.SIDE_COST)
        _, reward_close, terminated, _, close_info = env.step(env_module.ACTION_INDEX["CLOSE"], 0.0)
        self.assertTrue(terminated)
        self.assertAlmostEqual(close_info["exit_cost"], 0.5 * env_module.SIDE_COST)
        self.assertAlmostEqual(reward_close, -0.5 * env_module.SIDE_COST)
        self.assertFalse(close_info["missing_prices_filled"])

    def test_settlement_at_entry_is_excluded_and_later_funding_is_applied_once(self):
        features = make_features(34)
        bars, marks = make_market(34)
        funding = {T0: (0.001, 100.0), T0 + 8 * 60 * M: (0.001, 100.0)}
        env = env_module.LayaTrainEnv(features, bars, marks, funding, episode_steps=33)
        env.reset(seed=2)
        _, _, _, _, first = env.step(env_module.ACTION_INDEX["LONG"], 1.0)
        self.assertEqual(first["funding_events"], 0)
        later = None
        observed_settlements = 0
        total_cashflow = 0.0
        for i in range(1, 33):
            _, _, _, _, later = env.step(env_module.ACTION_INDEX["HOLD"], 0.0)
            observed_settlements += later["funding_events"]
            total_cashflow += later["funding_cashflow"]
        self.assertEqual(observed_settlements, 1)
        self.assertLess(total_cashflow, 0.0)
        self.assertEqual(env.counts["funding_settlements_applied"], 1)

    def test_missing_minute_is_excluded_instead_of_filled(self):
        features = make_features(4)
        bars, marks = make_market(4)
        bars.pop(T0 + M)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        self.assertEqual(env.preflight["eligible_windows"], 1)
        self.assertEqual(env.preflight["excluded_window_reasons"]["missing_usdm_minute"], 1)
        env.reset(seed=4)
        self.assertEqual(env.times[env.start_index], T0 + env_module.DECISION_MS)

    def test_stop_exit_uses_gap_open_and_episode_closes_position(self):
        features = make_features(3)
        bars, marks = make_market(3)
        bars[T0 + M] = (98.0, 98.5, 97.5, 98.0)
        marks[T0 + M] = (98.0, 98.2, 97.8, 98.0)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        env.reset(seed=3)
        _, _, terminated, _, stop_info = env.step(env_module.ACTION_INDEX["LONG"], 1.0)
        self.assertFalse(terminated)
        self.assertTrue(stop_info["stop_exit"])
        self.assertTrue(stop_info["stop_gap_through"])
        self.assertAlmostEqual(stop_info["stop_fill_price"], 98.0)
        env.step(env_module.ACTION_INDEX["LONG"], 0.0)  # zero-size proposal becomes HOLD
        self.assertEqual(env.side, 0)

    def test_isolated_maintenance_liquidation_uses_mark_price_and_one_surcharge(self):
        for action, adverse_mark in (("LONG", 50.0), ("SHORT", 150.0)):
            features = make_features(3)
            bars, marks = make_market(3)
            marks[T0 + M] = (100.0, max(101.0, adverse_mark),
                             min(99.0, adverse_mark), adverse_mark)
            env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
            env.reset(seed=7)
            _, _, _, _, info = env.step(env_module.ACTION_INDEX[action], 1.0)
            self.assertTrue(info["maintenance_liquidation"])
            self.assertFalse(info["stop_exit"])
            self.assertEqual(env.side, 0)
            self.assertGreater(info["liquidation_surcharge"], 0.0)
            self.assertAlmostEqual(
                info["liquidation_surcharge"],
                (info["liquidation_fill_price"] * 0.005
                 * env_module.ASSUMED_LIQUIDATION_SURCHARGE_BPS / 10_000.0),
            )
            before = env.balance
            _, _, _, _, next_info = env.step(env_module.ACTION_INDEX["HOLD"], 0.0)
            self.assertFalse(next_info["maintenance_liquidation"])
            self.assertEqual(next_info["liquidation_surcharge"], 0.0)
            self.assertEqual(env.balance, before)

    def test_isolated_margin_and_fees_preserve_total_equity_accounting(self):
        features = make_features(3)
        bars, marks = make_market(3)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        env.reset(seed=8)
        start_equity = env._equity(100.0)
        _, reward, _, _, info = env.step(env_module.ACTION_INDEX["LONG"], 1.0)
        self.assertAlmostEqual(env._equity(100.0), start_equity - info["entry_cost"])
        self.assertAlmostEqual(reward, -info["entry_cost"])

    def test_missing_expected_funding_settlement_excludes_window(self):
        features = make_features(34)
        bars, marks = make_market(34)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=33)
        self.assertEqual(env.preflight["eligible_windows"], 0)
        self.assertGreater(env.preflight["excluded_window_reasons"][
            "missing_expected_funding_settlement"], 0)
        self.assertGreater(
            env.preflight["funding_schedule_audit"]["missing_expected_times_after_alignment"], 0)

    def test_funding_settlement_millisecond_offset_aligns_to_eight_hour_boundary(self):
        boundary = T0 + 8 * 60 * M
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "funding.json"
            path.write_text(json.dumps([{"fundingTime": boundary + 4,
                                         "fundingRate": 0.001,
                                         "markPrice": 100.0}]))
            funding = env_module.load_funding(path)
        self.assertIn(boundary, funding)
        self.assertEqual(funding.raw_times, [boundary + 4])

    def test_episode_window_cannot_extend_beyond_train_decision_boundary(self):
        features = make_features(2)
        bars, marks = make_market(2)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        self.assertEqual(env.preflight["eligible_windows"], 0)
        self.assertEqual(env.preflight["excluded_window_reasons"]["would_cross_train_boundary"], 1)

    def test_episode_end_closes_at_last_usdm_close_and_charges_exit_cost(self):
        features = make_features(3)
        bars, marks = make_market(3)
        bars[T0 + 29 * M] = (100.0, 101.5, 99.5, 101.0)
        marks[T0 + 29 * M] = (100.0, 100.5, 99.5, 100.0)
        env = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        env.reset(seed=5)
        env.step(env_module.ACTION_INDEX["LONG"], 1.0)
        _, reward, terminated, truncated, info = env.step(env_module.ACTION_INDEX["HOLD"], 0.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["terminal_liquidation"])
        self.assertEqual(info["executed_notional"], 0.0)
        self.assertGreater(info["terminal_close_notional"], 0.0)
        self.assertAlmostEqual(info["exit_cost"], 0.5 * 1.01 * env_module.SIDE_COST)
        self.assertAlmostEqual(reward, 0.5 * 0.01
                               - 0.5 * 1.01 * env_module.SIDE_COST)

    def test_train_environment_connects_to_rollout_collector_and_reward_ledger(self):
        features = make_features(3)
        bars, marks = make_market(3)
        template = env_module.LayaTrainEnv(features, bars, marks, {}, episode_steps=2)
        batch = rollout.collect_multi_agent_rollouts(
            ppo.LayaPPOActorCritic(supervised.ActionDecisionNet()),
            lambda _agent_id: template,
            [rollout.AgentSpec("train-agent", 31)],
            policy_version="warm-start-test", max_steps_per_agent=2)
        trajectory = batch["trajectories"][0]
        self.assertEqual(len(trajectory["steps"]), 2)
        self.assertTrue(all(step["split"] == "train" for step in trajectory["steps"]))
        self.assertTrue(all(step["reward_basis"] == "net_equity_delta"
                            for step in trajectory["steps"]))
        self.assertEqual(trajectory["steps"][-1]["environment_version"],
                         env_module.ENVIRONMENT_VERSION)

    def test_multifrequency_lookbacks_are_padded_to_model_token_count(self):
        feature = make_features(1)[0]
        x, masks = env_module.market_tensor(feature)
        self.assertEqual(tuple(x.shape), (1, 4, 60, 8))
        self.assertEqual(tuple(masks.shape), (1, 4, 60))
        self.assertEqual(int(masks[0, 0].sum()), 1)
        self.assertEqual(int(masks[0, 1].sum()), 1)
        self.assertFalse(bool(masks[0, 1, 59]))
        self.assertFalse(bool(masks[0, 2, 59]))
        self.assertFalse(bool(masks[0, 3, 59]))


if __name__ == "__main__":
    unittest.main()
