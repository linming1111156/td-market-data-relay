# Laya V1 decision/value head alignment check — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## Run

Kaggle V1 notebook version 53 repeated the fixed-seed decision-head training and 721-step validation replay, adding summaries that compare the decision logits with the legal action-value ranking and each entry proposal with its predicted value edge. It ran on Tesla T4. The sealed-forward split was not used for labels, predictions, or replay.

## Findings

- The heads chose different top legal actions on **280 of 721 decisions (38.83%)**. Most disagreements were flat LONG versus value-head HOLD (220 cases), plus flat SHORT versus value-head HOLD (19 cases).
- The decision head proposed 255 entries; risk control blocked 152 and 103 executed. The value head's proposed-action value minus HOLD averaged **-8.60 bps** across proposals. It was nonpositive for 239/255 proposals.
- For executed entries, the value edge averaged **-9.78 bps**, with median **-10.74 bps**. It was nonpositive for 98/103 entries. The heads disagreed on 99/103 executed entries.
- Across 103 completed validation trades, realized net outcome averaged **-11.89 bps of entry equity**, median **-14.27 bps**, and 71 trades were negative. Correlation between the value head's entry prediction and realized trade outcome was **0.045**. This is a small, reused validation sample and cannot establish predictive performance.
- Existing action-state handling remained consistent: the legal mask blocked illegal actions, 103 opens matched 82 model closes, 20 stops and one end close, and the daily-loss guard blocked 152 opening proposals. No executor transition defect was exposed by these counts.

## Diagnosis

The main failure is confirmed: the separate classifier chooses entries independently of the value head and frequently overrides a HOLD value estimate with LONG or SHORT. The classifier predicts which action wins among alternatives, but does not preserve the predicted advantage magnitude or require positive expected net value. In this run that produced many low-value entries and costly turnover.

## Next step

Use the train split to couple the decision policy to value: an opening proposal must be supported by the action-value head's net edge over HOLD, with the decision head resolving direction only when the edge is adequate. First compare this naturally grounded zero-edge gate against decision-only replay as a process diagnostic on train/validation, report trade coverage and risk-control behavior, and do not tune on sealed-forward. This validation has already selected the model, so any threshold comparison here is exploratory; a later untouched forward segment is required for a fresh claim. Keep the size levels deferred.

Kaggle quota after version 53: 0.56h used, 29.44h remaining. The diagnostic rerun re-trained the fixed-seed model to keep the same notebook flow and save the comparison on Kaggle.
