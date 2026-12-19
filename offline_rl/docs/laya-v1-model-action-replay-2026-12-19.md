# Laya V1 model driven action replay — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## What ran

- Reused the trained checkpoint from Kaggle V1 notebook version 46 (best epoch 7, 76,932 parameters). No model training was run in this replay.
- Ran Kaggle notebook version 50 on Tesla T4 / CUDA. The official GPU quota after completion was 0.23h used, 29.77h remaining; the prior recorded quota was 0.14h used.
- Processed all 721 chronological validation decisions at 15-minute intervals. The replay script opened validation features and market data; it did not open training or validation label files. The existing data-preparation step regenerated train/validation labels and sealed-forward feature coverage, but created no sealed labels and ran no predictions or outcome replay on the sealed-forward period.
- Applied legal actions (flat: LONG/SHORT/HOLD; positioned: HOLD/CLOSE), one-at-a-time positions, a 100 bps stop, 10 bps fee and 5 bps slippage per side, 0.5% equity risk per trade, a 2x notional cap, 2% daily loss protection, and the 15% hard drawdown opening block.

## Observed execution

| Check | Result |
| --- | ---: |
| Validation decisions processed | 721 |
| Executed flat HOLD | 719 |
| Executed SHORT opens | 1 |
| Model CLOSEs | 1 |
| Illegal unmasked top action blocked by the legal-action mask | 57 |
| Stop exits | 0 |
| Daily-loss / hard-drawdown opening blocks | 0 / 0 |
| Unclosed reversals or pyramiding | 0 |

The single short position was opened and closed on the following decision. The model proposed CLOSE as its raw top action 57 times while flat; the state mask converted those cases to legal actions. The resulting policy was almost entirely HOLD, so the run confirms that the model can drive the executor and that basic position transitions work, but it also shows the checkpoint has not learned a useful opening/closing cadence.

This replay used the same validation period that selected the checkpoint, so its execution and equity figures are diagnostic only. They do not establish out-of-sample quality or profitability. The training-time validation metrics were legal-action MAE 21.90 bps versus a zero-value baseline of 25.26 bps, and best-action match 49.08% versus a 50.35% majority-action baseline.

## Next step

Keep the sealed-forward period untouched. Before another training run, inspect the training targets and validation action-value outputs by position state, especially why flat states often score CLOSE highest and why only one open was selected. Then revise the training objective or action calibration on training/validation only, rerun this same executor check, and require meaningful legal action coverage as a process check. Profitability is still not a V1 pass gate.

Artifacts and full logs remain in Kaggle under `minglinl99/laya-market-action-transformer-v1` version 50, in `/kaggle/working/laya-v1-basic-action-run/model_action_replay/`.
