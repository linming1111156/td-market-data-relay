# Laya V1 integrated data and baseline review

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


Kaggle notebook v43 completed data merge, feature creation, action-value labels, and validation baselines. Notebook v44 restores the reusable data-preparation notebook without running it. No model training was started.

## Source coverage after merge

- Existing captures: 7,263 archived inputs were checked in the earlier source audit; their raw SHA checks matched and no archives were unreadable.
- USDM 1m: 53,203 capture bars plus 1,146 missing historical bars, total 54,349. Of 52,887 overlapping historical rows, none conflicted. One minute remains absent (2026-12-18 02:16 UTC).
- Mark price 1m: latest historical pull returned 54,350 minutes and filled the previously missing current-day interval. No price conflicts.
- Finalized Funding: 113 real BTCUSDT settlements, preserved as a separate, versioned Kaggle input. A collection attempt can return HTTP 451; missing settlements are masked rather than treated as zero.
- Spot remains empty and is excluded from V1. Historical mark candles are OHLC and do not supply contemporaneous live receive-time evidence.

## Features, labels, and split counts

Feature construction used complete UTC-aligned 15m/1h/4h aggregates, 1m/15m/1h/4h windows, and per-token masks. No gaps were filled. One absent minute makes 3 aggregate buckets incomplete at each of 15m, 1h, and 4h. The 60/20/20 chronological split was purged by one hour at the boundaries.

| Split | Feature decisions | Label eligible | State rows | Note |
| --- | ---: | ---: | ---: | --- |
| Train | 2,105 | 2,105 | 6,232 | Flat plus surviving synthetic 15m positions |
| Validation | 721 | 721 | 2,009 | Used for fixed-direction baselines |
| Sealed forward | 717 | 701 | 0 | Coverage only; 16 decisions masked for unknown future Funding; no outcomes computed |

Action-value labels preserve legal actions by state: flat states have Long/Short/Hold; open positions have Hold/Close. Best-action counts are recorded in Kaggle v43 `dataset-report.json`; none of the sealed forward labels or returns were emitted.

## Validation baselines

| Strategy | Trades | Net return | Max drawdown | Turnover | Worst 5% mean trade |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always flat | 0 | 0.00% | 0.00% | 0.00 | n/a |
| Fixed long | 107 | -13.23% | 13.26% | 100.26 | -64.94 bps |
| Fixed short | 85 | -9.66% | 14.69% | 76.49 | -65.08 bps |

## Review before training

The data preparation completed, but these results do not justify model training yet. Both directional baselines lose money after assumed costs and breach the 10% soft drawdown limit; short drawdown approaches the 15% hard limit. The stop distance (100 bps) is still a candidate, and minute OHLC cannot verify the actual trigger time or fill quality. Fixed-direction baselines are diagnostic, not proof of a useful learned policy.

## Baseline calculation review (2026-12-19)

Reviewed the sizing, fee/slippage, funding cashflow, stop-fill, minute mark-to-market, compounding, drawdown, and non-overlapping one-hour replay paths in the V1 preparation code. No obvious arithmetic or fee-counting error was found:

- A 0.5% equity risk budget divided by a 1% stop distance sizes 0.5x equity notional (below the 2x cap).
- 10 bps fee plus 5 bps slippage on each side costs about 15 bps of account equity round trip at this size.
- A stop loss of 100 bps on 0.5x notional costs 50 bps of account equity before execution costs; the emitted stop-out values near -65 bps (Long -64.925; Short -65.075) match the configured costs.
- Independently summarized the 721 emitted flat-state validation action values per side: Long mean -18.51 bps, median -22.96 bps, positive 29.7%; Short mean -9.02 bps, median -17.94 bps, positive 35.0%. These 15-minute decisions have overlapping one-hour outcomes, so they are not independent trade observations.

This supports that the weak result is present in the emitted validation values under the selected assumptions, rather than an obvious unit or double-fee bug. It does not prove a general market effect: this is one short validation period, actual fees/slippage were not observed, the stop is still a candidate, and the fixed-direction replay has no per-trade component ledger for an independent full trade-by-trade reproduction. Treat the result as a credible warning that fixed Long/Short lose on this split, not as a final strategy verdict.

At the time of this audit, the separate historical output was not yet a durable input. It has since been published as a private, versioned Kaggle dataset and used in notebook v46. Keep the remaining missing USDM minute and any Funding-uncovered windows masked.

Reproduction entry point: [integrated V1 preparation](../scripts/laya_v1_prepare_complete.py). Integrated data and first model outputs remain in Kaggle notebook v46.

## First basic action-value training (2026-12-19)

Kaggle private input `minglinl99/laya-usdm-historical-backfill-20261219` now holds the historical USDM candles, mark candles, finalized Funding rows, and their source reports. It is attached to the existing V1 notebook; no new notebook was created.

Notebook v46 trained a random-initialized 76,932-parameter temporal action-value model on Tesla T4. The 100 bps stop, 10 bps per-side fee, and 5 bps per-side slippage were fixed for this run. Synthetic open positions covered 15, 30, 60, 120, and 240 minute ages, subject to complete market/mark/Funding coverage and survival of the stop. This run did not score profitability and did not train on or evaluate sealed-forward outcomes.

| Measure | Result |
| --- | ---: |
| Train state rows | 20,132 |
| Validation state rows | 5,430 |
| Epochs / best epoch | 14 / 7 |
| Validation action-value MAE | 21.90 bps |
| Constant-zero value MAE | 25.26 bps |
| Teacher best-action match | 49.08% |
| Position-type majority-action reference | 50.35% |

The model reduced value MAE by about 13% versus predicting zero for every legal action, but its best-action match was below the simple position-type majority reference. Its predicted choices were heavily concentrated on Flat-Hold and Short-Close. So this run proves GPU training and value regression work end to end; it does not yet show that the model has learned reliable open/hold/close preferences. Profitability remains unevaluated as requested.

The checkpoint and full run report remain in Kaggle notebook v46 output under `laya-v1-basic-action-run/initial_model/`. GPU quota changed from 30.00h remaining to 29.87h remaining (0.13h used).
