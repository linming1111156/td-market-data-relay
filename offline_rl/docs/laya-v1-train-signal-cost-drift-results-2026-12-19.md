# Laya V1 训练段信号与成本漂移诊断 — 2026-12-19

> 历史记录：本文记录旧监督学习阶段的结果与当时建议；其中“下一步”已由当前 [价值头改造与多 Agent PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md) 取代。请勿把旧建议当作当前待办。


## 运行范围

在既有 Kaggle notebook version 65 上完成，仅读取训练切分；没有训练模型、读取 validation/sealed-forward 或同步数据。version 64 因 notebook 单元换行损坏而在开始准备前报错；从已推送的干净版本恢复单元结构后，version 65 成功运行。此次诊断使用 2,105 条训练特征和 2,105 条标签，时间戳精确对应，未跳过样本。原始行情、准备数据与完整结果留在 Kaggle。

## 四频率特征与标签关系

对每个频率取最近 token 和最近 4 个有效 token 均值，统计其与空仓 LONG/SHORT 1 小时净价值及正净值标签的 Pearson 相关；`within_7d_r` 先分别去除每个 7 天区块均值，降低不同时间段整体水平变化的影响。

| 频率 | LONG 净值最强相关 | LONG 正净值最强相关 | SHORT 净值最强相关 | SHORT 正净值最强相关 |
|---|---|---|---|---|
| 1m | upper wick，r=+0.034 | log trade count，r=+0.125 | upper wick，r=-0.071 | log trade count，r=+0.090 |
| 15m | taker imbalance，r=-0.030 | log trade count，r=+0.147 | upper wick，r=-0.074 | log trade count，r=+0.087 |
| 1h | taker imbalance，r=+0.071 | log trade count，r=+0.141 | log trade count，r=-0.100 | taker imbalance，r=-0.069 |
| 4h | log trade count，r=+0.069 | log trade count，r=+0.107 | log trade count，r=-0.084 | log return，r=-0.060 |

最大绝对相关约 0.15，连续净值的相关大多低于 0.10，且区块内相关方向会变化。交易数特征与正净值标签的关系相对突出，但强度仍弱，尚不能据此删除频率、加决策头或声称模型可稳定预测。

## 正例率与成本分解

| 训练时间块（UTC） | 决策数 | LONG 正净值率 / 平均净值 bps | SHORT 正净值率 / 平均净值 bps |
|---|---:|---:|---:|
| Nov 11–18 | 672 | 18.0% / -19.06 | 28.3% / -11.16 |
| Nov 18–25 | 672 | 23.1% / -18.11 | 30.5% / -11.69 |
| Nov 25–Dec 2 | 672 | 21.7% / -15.08 | 20.8% / -15.84 |
| Dec 2–3（不完整） | 89 | 23.6% / -18.26 | 32.6% / -13.72 |

各周 LONG 正例率为 18%–24%，SHORT 为 21%–33%；变化存在，但不像 validation 与 train 之间那样出现显著跃迁。平均成本约为手续费 10 bps、滑点 5 bps；Funding 平均绝对值不足 0.04 bps。LONG 毛价差均值约 -4 至 0 bps，SHORT 约 -1 至 +4 bps，因此 1 小时目标下的成本后净值均值为负。当前主要拖累是手续费和滑点，不是 Funding。成本假设与执行回放一致；后续执行规则核对发现回撤风险预算门槛存在单独偏差，详见 [执行假设核对](laya-v1-execution-assumptions-audit-2026-12-19.md)。

注：原始诊断日志的 `net_bps` 计数被脚本重复累加一次，但均值和正例率未变；随后已修正脚本及 notebook 内嵌版本，后续运行将只计一次。Kaggle version 65 的计算结果不受该计数问题影响。

## 结论与下一步

未发现四频率特征缺失、时间戳错位或标签漏配。当前证据指向可预测信号较弱，且固定交易成本大于训练段 1 小时毛价差。保留四频率输入，不据此调阈值或扩展决策头。成本与回放设定已核对一致。下一步先用修正后的回撤风险档位重跑既有模型的验证回放，再考虑基础动作学习；sealed-forward 继续封存。

Kaggle version 65 为 CPU 数据准备/诊断，没有执行模型训练。GPU 额度查询前后均为已用 1.35h、剩余 28.65h。
