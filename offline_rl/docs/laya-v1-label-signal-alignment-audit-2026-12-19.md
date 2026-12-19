# Laya V1 1-hour label and feature audit — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## Scope

Kaggle notebook version 60 reran the existing data preparation on CPU and inspected only the train and validation feature/label files. It did not train or replay a model, synchronize new data, or open sealed-forward labels. Version 61 restores the existing notebook's GPU setting and normal training path, saved without running.

## Timestamp alignment and feature coverage

| Split | Feature decisions | Label decisions | Exact timestamp matches | Duplicate / orphan timestamps |
|---|---:|---:|---:|---:|
| Train | 2,105 | 2,105 | 2,105 | 0 |
| Validation | 721 | 721 | 721 | 0 |

Both files were chronological. Every decision had one flat state; all flat HOLD targets were exactly 0 bps. No 1m, 15m, 1h, or 4h window had zero valid tokens, and the most recent available token was present for every row. Train mean valid token counts were 60/60 (1m), 48/48 (15m), 23.91/24 (1h), and 5.95/6 (4h); validation had the full lookback in all four frequencies. The feature builder uses only closed bars as of each decision: 1m/15m end at the decision boundary and 1h/4h use the latest completed UTC-aligned bucket.

## Label values and time variation

“Positive” means the simulated 1-hour action value after fees, slippage, funding, and the 100 bps stop rule is greater than 0 bps.

| Window | Decisions | LONG positive | SHORT positive |
|---|---:|---:|---:|
| Train overall, Nov 11–Dec 3 | 2,105 | 21.0% (443) | 26.8% (564) |
| Train first 7 days | 672 | 18.0% | 28.3% |
| Train second 7 days | 672 | 23.1% | 30.5% |
| Train third 7 days | 672 | 21.7% | 20.8% |
| Train final partial window | 89 | 23.6% | 32.6% |
| Validation overall, Dec 3–10 | 721 | 29.7% (214) | 35.0% (252) |
| Validation first 7 days | 672 | 30.2% | 35.0% |
| Validation final partial window | 49 | 22.4% | 34.7% |

Validation positive rates are 8.6 percentage points higher for LONG and 8.2 points higher for SHORT than train. The final 49-decision validation slice is small, so its change is only a warning of time variation, not a stable regime estimate. Mean label values remain negative: train LONG/SHORT -17.45/-12.93 bps; validation -18.51/-9.02 bps. Positive cases exist, but values have large tails: validation p90 is +49.40 bps LONG and +65.49 bps SHORT, while the p10 for both is about -65 bps.

## Predictability from the current features

The version 59 positive-value head on this same reused validation split had LONG ROC-AUC 0.500 and average precision 0.304 (positive-rate baseline 0.297); SHORT ROC-AUC 0.542 and average precision 0.375 (baseline 0.350). At 0.5 it predicted no positive cases. This is weak evidence of ranking signal, especially for LONG, and the small AP lift is not independent because validation already selected checkpoints. It does not support adding position-size heads yet.

## Finding

The audit found no feature/label timestamp mismatch, duplicate decision, nonzero flat HOLD target, or fully empty feature window. The clear issue is weak and time-varying predictability of 1-hour positive net value from the current features, not a broken timestamp join. The next useful work is to inspect which feature groups carry signal over contiguous time windows and compare stability using train-only fitting and the existing validation split. Do not tune thresholds on this reused validation segment; leave sealed-forward untouched and keep position heads deferred.
