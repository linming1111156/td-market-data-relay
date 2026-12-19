# Laya V1 positive-net-value auxiliary head — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## Experiment

Kaggle notebook version 58 added a two-output classifier for flat-state LONG/SHORT labels (`net action value > 0 bps`). The existing value regression head and separate action decision head remain. Training used the chronological train split only; checkpoint selection used validation Brier score at natural class prevalence. Replays used the same checkpoint and compared decision-only, value-regression gating, and classifier gating at a fixed 0.5 threshold. Version 59 repeated the deterministic run with ROC-AUC and average precision reporting added; no thresholds or training inputs changed. Both ran on Tesla T4 and did not load the sealed-forward split.

## Training labels and validation performance

- Train split: 2,105 unique decision times. Positive-net labels: LONG 443/2,105 (21.0%), SHORT 564/2,105 (26.8%).
- Validation split: 721 decision times. Positive-net labels: LONG 214/721 (29.7%), SHORT 252/721 (35.0%). Validation prevalence is about 8 percentage points higher for each direction than training prevalence.
- Model: 93,834 parameters; best epoch 6 of 13. Decision match was 48.93%, below the 50.35% state-conditioned majority baseline.
- At probability threshold 0.5, the head predicted **zero positive examples** for either direction. LONG ROC-AUC was 0.500 and average precision 0.304 versus 0.297 prevalence baseline. SHORT ROC-AUC was 0.542 and average precision 0.375 versus 0.350 prevalence baseline. The combined Brier score was 0.2203 versus about 0.2180 for a constant validation-prevalence predictor.

The classifier has near-random LONG ranking and weak SHORT ranking on this reused validation segment. Its slight AP lift is too small and non-independent to justify a lower threshold.

## Replay comparison

| Policy | Opens | Completed trades | Mean realized net bps | Max drawdown | Ending equity multiple |
|---|---:|---:|---:|---:|---:|
| Decision only | 94 | 94 | -12.53 | 14.10% | 0.8880 |
| Value regression gate, edge > 0 | 0 | 0 | — | 0% | 1.0000 |
| Positive-value classifier, probability > 0.5 | 0 | 0 | — | 0% | 1.0000 |

The classifier gate rejected all 354 opening proposals; the highest proposed-action positive-value probability was 0.477. The no-trade result is protective but does not show useful trading skill. The value head also predicted nonpositive edges on all 354 proposals.

## Interpretation and next step

The auxiliary head did not produce a useful entry gate. The time-split change in positive label prevalence and near-random ranking suggest the next work should inspect whether the 1-hour net-value labels are predictable from the current features and whether the label distribution drifts across time. Do not lower the threshold on this reused validation segment. Keep the head and gate as diagnostics, do not treat the model as ready to open positions, and keep sealed-forward data untouched.

Kaggle GPU quota after version 59: 1.08h used, 28.92h remaining (2026-12-19). The previous query before version 59 showed 0.98h / 29.02h; the difference is not attributed to a specific substep.
