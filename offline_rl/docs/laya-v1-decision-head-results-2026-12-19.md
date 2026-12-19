# Laya V1 independent decision head — 2026-12-19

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

Next, inspect per-state decision-logit margins and the actual policy-state distribution against the synthetic training states. Improve the state-conditioned action targets or training weights using the train split, select only on validation, and rerun the existing executor. Keep the sealed-forward segment untouched. Only add 25/50/75/100% entry levels after flat, long, and short decisions all show stable improvement over their per-state baselines and the risk controls remain within bounds.

Kaggle quota after version 52: 0.46h used / 29.54h remaining. The increase from 0.35h to 0.46h includes version 52; earlier failed setup/training attempts also contributed to cumulative use.
