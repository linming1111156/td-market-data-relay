# Laya V1 independent decision head — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## Run

The existing private Kaggle V1 notebook `minglinl99/laya-market-action-transformer-v1` version 52 trained a new model from random initialization on Tesla T4, then replayed the same 721 chronological validation decisions. The model has a separate legal-action decision head alongside the four-value regression head. The decision head was trained from the highest rule-generated legal value (HOLD wins ties); illegal logits were masked in its loss and before inference selection. No sealed labels or sealed replay were used.

An earlier submission (version 51) completed training but stopped before replay because the replay script referenced the former model class name. Version 52 fixed the class reference and completed both training and replay.

## Results

- Model: 85,448 parameters; best epoch 4 of 11; Tesla T4.
- Validation decision match: **50.79%** over 5,430 synthetic state rows from 721 decision times. The state-conditioned majority-action baseline was **50.35%**, a 0.44 percentage point difference on the same model-selection split.
- Legal action-value MAE: **22.06 bps**, versus **25.26 bps** for a zero-value baseline.
- By position: flat 33.70% (majority baseline 35.37%); long 52.07% (majority baseline 53.68%); short 54.69% (majority baseline 51.66%). The aggregate lift comes from short states; flat and long states remain below baseline.
- Validation replay actions: 489 flat HOLD, 81 flat LONG, 22 flat SHORT, 89 positioned HOLD, and 82 model CLOSE actions. It also recorded 20 stop exits and one validation-end close, matching the 103 opens.
- The independent risk controller blocked 152 new-position proposals at the 2% daily-loss limit. Maximum drawdown reached **14.92%**, just below the frozen 15% hard opening stop; hard-stop blocks were zero. Ending equity multiple was 0.8838 after modeled costs. These are validation diagnostics, not evidence of out-of-sample or live performance.
- The legal mask prevented every illegal action from executing. The raw logits' top action was illegal in 411 decisions, showing the decision head still has substantial state-conditioning/calibration weakness despite correct execution masking.

## Interpretation and next step

The separate head removed the all-HOLD behavior and produced valid open/hold/close/stop transitions, but the validation improvement over baseline is small and concentrated in short-position states. The sequential policy reached a 14.92% drawdown on the same validation period used for model selection. Do not add the four position-size levels yet.

### Code and distribution findings

- The executor selects actions from `decision_logits` only. The trained value head is logged but does not participate in action selection, so the separate decision head can choose LONG/SHORT even when the value head estimates little or negative net value. The classifier learns only the rule-best action label; it does not preserve the size of the value advantage. This is the strongest concrete explanation for weak, high-turnover entries and should be measured before adding a hand-picked threshold.
- The best validation checkpoint predicts flat HOLD/LONG/SHORT = 357/303/61 against targets 255/214/252; long CLOSE/HOLD = 1,698/601 against 1,234/1,065; short CLOSE/HOLD = 2,123/287 against 1,245/1,165. The model materially underpredicts flat SHORT and overpredicts CLOSE in synthetic occupied states.
- Training-validation metrics contain 4,709 occupied-position state rows out of 5,430 (86.7%). In the 721-step policy replay, only 129 decisions were occupied (17.9%): 89 long and 40 short. The replay's action mix was flat HOLD/LONG/SHORT = 489/81/22, long CLOSE/HOLD = 67/22, short CLOSE/HOLD = 15/25. This is a large policy-state distribution shift from the synthetic age-state training set.
- Execution and safety plumbing show no direct transition bug in this run: 103 opens were matched by 82 model closes, 20 stops and one end-of-window close; all selected actions were legal. The daily-loss gate blocked 152 opening proposals. The raw decision logit's top action was illegal 411 times, but the legal mask stopped each one; because illegal logits receive no classification loss, this is an untrained output diagnostic rather than evidence of illegal execution.

Next, extend the replay report to compare decision-head choices against value-head best actions and their value margins by position, and quantify predicted entry edge for each opened trade. Then use those measurements to couple the decision head to expected net value and handle the flat/long/short state imbalance in training. Keep the sealed-forward segment untouched. Only add 25/50/75/100% entry levels after flat, long, and short decisions all show stable improvement over their per-state baselines and the risk controls remain within bounds.

Kaggle quota after version 52: 0.46h used / 29.54h remaining. The increase from 0.35h to 0.46h includes version 52; earlier failed setup/training attempts also contributed to cumulative use.
