# Laya V1 zero-edge entry gate — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## Run

Kaggle notebook version 54 ran on Tesla T4 using the existing V1 notebook and fixed train/validation split. The same freshly trained checkpoint was replayed twice on the 721-step validation feature sequence: decision-only and a gate requiring the selected opening action's predicted value edge over HOLD to be greater than 0 bps. The sealed-forward split was not loaded. Official quota changed from 0.56h used / 29.44h remaining before submission to 0.67h used / 29.33h remaining after completion. Notebook version 55 then saved the gate as the default replay behavior without running again; the decision-only comparison now requires an explicit flag.

## Comparison

| Metric | Decision only | Value edge > HOLD | Change |
|---|---:|---:|---:|
| Executed opens | 103 | 13 | -90 |
| Gate-blocked proposals | 0 | 337 | — |
| Completed trades | 103 | 13 | -90 |
| Mean realized net bps per entry equity | -11.89 | -6.88 | Less negative on this reused validation segment |
| Negative completed trades | 71 | 7 | — |
| Maximum drawdown | 14.92% | 2.70% | -12.22 percentage points |
| Equity multiple after modeled costs | 0.8838 | 0.9909 | Higher, still below 1 |

The decision/value model itself was unchanged by the gate. Training ran on Tesla T4, selected epoch 4 of 11, with 85,448 parameters and validation decision match 50.79%. The gate only changed the execution policy; these results do not show that the model learned new behavior.

## Important calibration finding

All 13 gated entries had a positive predicted edge over HOLD (mean +3.54 bps), but their predicted absolute action value averaged **-14.34 bps**; none was positive. In flat-state label construction, HOLD's target is exactly 0 bps. Therefore the value head is miscalibrated around the flat-state zero baseline: an action can beat its predicted HOLD value while both predictions are negative. Relative-edge gating alone does not establish positive expected net value or reliable risk control.

## Interpretation and next step

This is an exploratory comparison on a validation segment already used for model selection. It is not an independent performance claim, and the lower drawdown is partly a mechanical consequence of far fewer trades. The relative-value gate is now the default in the saved replay source, but its result shows it is insufficient as a safety rule until flat-state value calibration is corrected. Inspect calibration and compare against the known 0-bps HOLD target, then correct the value-learning objective using training data only and evaluate on a later untouched time window. Do not tune on sealed-forward labels; keep position-size levels deferred.
