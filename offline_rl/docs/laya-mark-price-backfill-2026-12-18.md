# USDM 历史标记价格 1m 补数

> 历史快照：本文记录 2026-12-18 当时的拉取结果与未接入状态；后续数据合并情况见[综合数据审计](laya-v1-integrated-dataset-audit-2026-12-18.md)。不要把此处的缺口数当作当前数据版本的覆盖统计。

Kaggle notebook v30 从 Binance 官方历史归档获取 BTCUSDT 标记价格 1m K线，输出在 `laya-mark-price-backfill/usdm-mark-price-1m.csv`，来源和缺口见同目录 `mark-backfill-report.json`。

- 范围：2026-11-10 11:27 至 2026-12-18 05:17 UTC（右端不含）。
- 获取 54,033 分钟，冲突 0；归档经对应 SHA-256 校验。
- 仍缺 317 分钟，即 12 月 18 日 00:00 至 05:17 UTC。当时日归档返回 404，官方历史 K线接口返回 451。保留缺口，待日归档发布后再补。
- 此数据为标记价格 OHLC，不是合约成交价或实时逐秒记录。历史归档不能证明当时实时接收时间。成交量等占位字段不用于成交特征。

结果留在 Kaggle v30 输出，尚未接入预处理。原 notebook 已恢复为 v31，仅保存，没有训练。复现：[补数脚本](../scripts/laya_mark_price_backfill.py)。
