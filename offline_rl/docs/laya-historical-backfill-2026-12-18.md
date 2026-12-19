# 历史行情补数结果（2026-12-18）

> 历史快照：本文的“尚未合并/尚未接入”描述截至 2026-12-18。后续集成状态见[综合数据审计](laya-v1-integrated-dataset-audit-2026-12-18.md)；它不是当前 Kaggle 挂载版本的状态证明。

Kaggle notebook v28 在现有两份源数据上逐分钟对照，补数结果保存在该版本输出目录 `laya-historical-backfill`。原始采集数据未覆盖，未训练。原 notebook 已用 v29 保存恢复，未执行。

- 范围：2026-11-10 11:27 至 2026-12-18 05:17 UTC（右端不含）。
- USDM 1m：原有 53,203 分钟，官方历史归档提供 54,033 分钟；对照后新增 1,146 分钟，合并覆盖后剩 1 分钟。重叠 OHLC 无冲突。12 月 18 日日归档当时返回 404，原始采集覆盖了该日绝大多数分钟。
- 已结算 Funding：官方 API 返回 113 条，首末为 11 月 10 日 16:00 UTC 和 12 月 18 日 00:00 UTC，最大间隔约 8 小时。需按实际结算时间核对策略窗口；此统计不能证明所有历史结算均完整。
- 输出 `usdm-klines-missing-only.csv` 仅包含原始缺失分钟；`funding-settlements.json` 和原始 API 响应单独保存。归档校验及来源见 `backfill-report.json`，对照统计见 `reconciliation.json`。

历史补充数据没有原始实时接收时间，不能伪装成当时已经收到的特征。后续合并时保留来源，剩余缺口继续遮罩。结果目前在 notebook v28 输出中，尚未发布为独立 Kaggle 数据集，也未接入训练。

复现脚本：[历史补数](../scripts/laya_historical_backfill.py)、[逐分钟对照](../scripts/laya_backfill_reconcile.py)。
