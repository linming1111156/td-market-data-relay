# Laya V1 integrated data and baseline review

Kaggle notebook v43 completed data merge, feature creation, action-value labels, and validation baselines. Notebook v44 restores the reusable data-preparation notebook without running it. No model training was started.

## Source coverage after merge

- Existing captures: 7,263 archived inputs were checked in the earlier source audit; their raw SHA checks matched and no archives were unreadable.
- USDM 1m: 53,203 capture bars plus 1,146 missing historical bars, total 54,349. Of 52,887 overlapping historical rows, none conflicted. One minute remains absent (2026-12-18 02:16 UTC).
- Mark price 1m: latest historical pull returned 54,350 minutes and filled the previously missing current-day interval. No price conflicts.
- Finalized Funding: reused 113 real BTCUSDT settlements retained in Kaggle notebook v28 output. A fresh request in v43 returned HTTP 451, so labels used the retained response-derived records instead of treating the failure as zero.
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

The data preparation completed, but these results do not justify model training yet. Both directional baselines lose money after assumed costs and breach the 10% soft drawdown limit; short drawdown approaches the 15% hard limit. The stop distance (100 bps) is still a candidate, and minute OHLC cannot resolve intraminute stop ordering. Fixed-direction baselines are diagnostic, not proof of a useful learned policy.

The separate historical backfill output is reproducible, but the original V1 notebook has not yet been updated to mount it as a durable versioned input. Kaggle v43 holds the integrated SQLite, features, masks, labels, and report. Before training, review the stop/fill model, preserve source provenance in a published Kaggle input, and rerun the same coverage audit against that frozen input. Keep the remaining missing USDM minute and any Funding-uncovered windows masked.

Reproduction entry point: [integrated V1 preparation](../scripts/laya_v1_prepare_complete.py). Full outputs remain in Kaggle notebook v43; the notebook is restored to v44.
