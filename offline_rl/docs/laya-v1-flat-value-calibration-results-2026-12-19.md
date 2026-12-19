# Laya V1 flat-state value calibration — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## What changed

- **Kaggle version 56:** Anchored the flat-state HOLD value to 0 bps, matching its generated label exactly. Added validation summaries for predicted value, target value, bias, and MAE by position state and action. The unchanged default gate then requires an opening value above 0 bps.
- **Kaggle version 57:** The anchor fixed HOLD but version 56 still had large errors on flat LONG/SHORT values. The training set contains 6,315 legal value targets in flat states and 36,054 in held-position states. Version 57 weighted the two groups equally in value regression (flat weight 5.709), and selected the checkpoint by flat LONG/SHORT value MAE, breaking ties by decision match.

Both versions ran on Tesla T4 with the same chronological train/validation split. The sealed-forward split remained unloaded. GPU quota was 0.67h used / 29.33h remaining before version 57 and 0.86h / 29.14h after completion.

## Results

| Metric | v56: HOLD anchor | v57: balanced flat value loss |
|---|---:|---:|
| Flat HOLD predicted value | 0 bps; MAE 0 | 0 bps; MAE 0 |
| Flat LONG value MAE | 39.01 bps | 38.10 bps |
| Flat SHORT value MAE | 43.21 bps | 42.98 bps |
| Combined flat opening value MAE | 41.11 bps | 40.54 bps |
| Decision match rate | 50.48% | 50.20% |
| State conditioned majority baseline | 50.35% | 50.35% |
| Gated opens | 0 | 0 |

In v57 the default gate rejected all 527 opening proposals because every predicted opening value was below the now-correct 0-bps HOLD baseline. The gated replay consequently had no trades, 0% drawdown, and unchanged equity. The no-gate replay made 104 trades, averaged -15.43 net bps per entry equity, reached 15.04% maximum drawdown, and ended at 0.8512 equity multiple. These are diagnostics on the reused validation segment, not independent performance estimates.

## Interpretation

The known baseline error is fixed. Loss reweighting only lowered flat-entry value MAE by about 0.57 bps, and the model still cannot identify positive-net opening opportunities. The gate is now protective against the model's negative value predictions, but its all-HOLD result means the learned value signal is not ready to drive entries. The classifier remains near the majority baseline.

## Next step

Use a separate positive-net-value classification target for flat LONG and SHORT actions, derived from the existing training labels (`action value > 0`). Keep the anchored regression head as an auxiliary estimate. Train only on the chronological training split; choose a checkpoint on validation without reading sealed-forward labels. Compare positive-value precision/recall, gated trade coverage, costs, and risk limits. Retain the 0-bps gate and do not add position-size levels until the sign head can identify positive-net candidates on a later untouched window.
