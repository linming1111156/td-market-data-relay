# Laya V1 价值头改造与多 Agent PPO 路线图

本文只描述当前主线。旧递归微调、RLCD/soft-ce、CPU 准备项目和历史 quota 命令已归档，不能作为当前 PPO 任务指令。详细代码审查、数据流、模型、奖励和风险见 [价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

## 当前状态（2026-12-21）

- 已完成代码/文档审查与架构设计；新增冻结主干 Actor-Critic/PPO 原语、Train-only Laya 环境、同策略快照多 Agent rollout 收集器及版本/时间计数校验，14 项合成账本/接口检查通过。旧监督模型实现、核心数据格式与 checkpoint 未改。version 78 的账本诊断和 version 99 的 GPU PPO 小批次已在原 GPU notebook 完成。
- 当前执行不使用预测 bps 门槛、负价值 veto、价值头 argmax 或人工按价值头调阈值。杠杆/保证金、单笔风险、日亏损及回撤硬约束继续执行；价值数值只可作诊断，最终上线前再单独审查过滤规则。
- 原 GPU notebook 保留监督模型和 PPO 历史代码；当前默认分支已切为 evaluation-only，加载 v99 checkpoint 后只采样和回放，不调用 optimizer。version 100/101 均用官方 Kaggle CLI 在 Tesla T4 完成。
- 本地 Kaggle notebook 源保留四频率 Transformer、监督动作头/价值头/正价值辅助头与分段回放。version 99 从 v70 冻结表示初始化全新 Actor、仓位、Q、V 头，在 Tesla T4 上采集 32 条 Train 轨迹（2,048 步、1,308 个唯一市场时点），并完成 128 个 PPO optimizer steps。更新后 Train 空仓 argmax 为 HOLD 1,461、LONG 400、SHORT 244；此前 v70 在同一批 Train 决策上为 HOLD 1,924、SHORT 181。v99 头部重新初始化，因此这个动作分布变化不能单独归因于 PPO 改善。
- v99 的**更新前 rollout** 32/32 条轨迹为负，均值 −166.21 bps；样本总净回报 −5,318.82 bps。累计开仓 664 次、模型平仓 604 次，成本与强平附加费 4,606.15 bps，Funding 净流约 +0.995 bps，估算费用前价格损益 −713.66 bps。费用远大于 Funding，是该批随机探索轨迹亏损的主要组成部分；这不是更新后策略收益评估。
- 更新前 V(s) 均值 −1,299.34 bps，对轨迹实际剩余回报均值 −81.80 bps 的平均绝对误差 1,221.23 bps；更新前 Q(s,a,z) 均值 +750.74 bps，比 GAE 目标均值高 1,684.83 bps。两头都未校准。PPO 日志中的低 loss 不能证明校准已经恢复；尚未对更新后的 v99 checkpoint 在新 on-policy batch 或验证集上做价值校准与收益比较。
- version 99 的 checkpoint/run report 存在私有 Kaggle 数据集 `minglinl99/laya-v1-ppo-corrected-v99-checkpoint`，v100/101 确认能加载同一 checkpoint。完整 v100 rollout 保留在 Kaggle notebook 输出；没有把旧轨迹放入新的 optimizer batch。
- version 100 在 v99 更新后重新采了 32 条 Train 轨迹（2,048 步、1,349 个唯一市场时点），无 PPO 更新。32/32 条仍为负，均值 −148.36 bps；累计费用/滑点 4,294.15 bps、费用前价格损益估算 −453.26 bps、Funding −0.143 bps。采样动作 LONG 321、SHORT 302、HOLD 872、CLOSE 553，不见明显 LONG 偏向。
- v100 更新后 V(s) 对实际回报到期均值 −74.42 bps 的 MAE 为 988.76 bps，平均低估 987.75 bps；Q 的 GAE 目标 MAE 为 335.62 bps，但对实际回报的 MAE 仍为 857.99 bps，平均低估 854.80 bps。GAE 目标均值 −780.45 bps 与实际回报均值差约 706 bps，说明当前 value baseline 将 GAE 目标明显拖低；Q 对 GAE 目标的拟合好转不等于 Q 学会预测真实回报。
- v100 在 Validation 上用 11 个不重叠 episode（704 个决策点）比较 v99、v70 和 always-flat。v99 学习仓位均值 −104.25 bps、1/11 episode 为正；v70 全仓均值 −124.84 bps、1/11 为正；always-flat 为 0。v99 对 v70 全仓的配对均值差 +20.59 bps，但中位差 −19.06 bps，只有 4/11 episode 胜出，不能视为稳定改善。
- v101 固定仓位消融在同 11 个 Validation episode 上显示：v70 50% 仓位均值 −78.80 bps；v99 固定 50% 为 −105.78 bps，固定 100% 为 −133.64 bps，学习仓位为 −104.25 bps。v99 50% 对 v70 50% 平均差 −26.99 bps、中位差 −73.61 bps、4 胜 7 负。确定性动作分布里 v99 为 SHORT 293、LONG 7，v70 为 SHORT 112、LONG 54；PPO 动作头在此 Validation 上明显偏空并增加交易。Validation 曾用于模型选择，仅作探索性比较，不能当封存测试结论。
- v100/101 没有读取 sealed-forward outcome，没有 PPO 更新，也没有将这些评估轨迹并入训练集。
- 已修正 learner 的目标分离：Actor 仍以 `V(s)` 和 GAE 计算优势；Q(s,a,z) 与 V(s) 的回归目标改为完整 episode 的折扣 Monte Carlo return-to-go。v102 在 Tesla T4 上用此目标完成 128 个 optimizer steps；新采 32 条 Train 轨迹（2,048 步、1,343 个唯一时点），32/32 条负回报，均值 −152.79 bps。旧轨迹未混入更新，Adam 从新状态开始。
- v102 更新后另采 32 条 Train 轨迹作独立诊断、不更新模型，均值 −143.97 bps，32/32 条仍负。V(s) 对实际回报 MAE 71.59 bps、均值偏差 +7.29 bps；Q 对实际 Monte Carlo 回报 MAE 84.42 bps、偏差 −19.04 bps，相比 v100 的 988.76/857.99 bps 明显改善。
- v102 在 11 个 Validation episode（704 个决策点）上，v99 学习仓位均值 −92.79 bps；v70 全仓 −124.84、v70 半仓 −78.80、always-flat 0。各交易策略仅 1/11 episode 为正。v99 在该 Validation 回放没有 LONG（SHORT 222、HOLD 354、CLOSE 128）；Train 空仓 argmax 为 HOLD 1,888、LONG 4、SHORT 213，方向泛化仍需排查。Validation 已用于模型选择，只作诊断。
- v102 checkpoint 和两批轨迹保存在 Kaggle version 102 output `/kaggle/working/laya-v1-ppo-monte-carlo-critic-20261220T085907Z/`。本轮未读取 sealed-forward outcome。GPU 额度约已用 3.91h、剩余 26.09h。v102 日志的 interpretation 文本沿用了旧“更新前”措辞，但 stage 字段及执行顺序明确该 critic 评估来自更新后新 rollout；诊断脚本中的通用措辞已修正。
- version 103 在原 GPU notebook 的 Tesla T4 上完成轨迹搜索；官方 CLI 状态为 `COMPLETE`。在 32 个互不重叠 Train 窗口中，24 个 discovery 窗口用于选择、8 个后续窗口只作验证；共保留 288 条 episode（256 条候选、32 条 always-flat 对照）、18,432 transitions，完整压缩轨迹归档和 `search-report.json` 留在 Kaggle notebook output。未执行 optimizer update，未读取 Validation 或 sealed-forward outcome。
- 搜索结果不支持把“随机大量采样后挑高分轨迹”直接用于 Actor 训练：v102 的 PPO 采样变体在 24 个 discovery 窗口均值为 −113.65 至 −136.91 bps，均为负；随机四动作策略均值 −140.41 bps，均为负。主要伴随约 108–133 bps/episode 的费用与滑点。按 discovery 选中的 v70 半仓策略，24 个窗口均值 −5.61 bps（7/24 正、30 次开仓）；在 8 个后续 Train 窗口均值 +1.61 bps（2/8 正、3 次开仓），always-flat 两边均为 0。其后续均值近零且交易很少，没有显示可复现优势。
- 按 discovery 回报选出的 20 条“精英”中，17 条来自 v70 半仓、2 条来自 v102 warm、1 条来自 v102 explore 35%；筛选是 episode 级别，精英来自相同有限市场窗口，不能算独立市场样本，也不应作为监督动作标签或 PPO on-policy batch。该轨迹搜索仅用于否定当前盲目随机/精英蒸馏方案；历史完整轨迹保留供诊断。
- version 106 在同一原 GPU notebook 的 Tesla T4 上，把均匀随机合法动作与随机仓位扩到每个 Train 窗口 128 个独立随机种子：4,096 条随机轨迹（3,072 discovery、1,024 verification）。连同旧候选和空仓参照，共 4,384 条、280,576 transitions；全部轨迹及报告保存在 Kaggle output `/kaggle/working/laya-v1-random-trajectory-search-20261220T094651Z/`。未执行 optimizer update，未读取 Validation/sealed-forward。
- 大样本没有改变结论：随机轨迹 discovery 平均 −143.50 bps、中位数 −143.07，单条正收益比例 1.17%；verification 平均 −141.56、中位数 −141.50，正收益比例 0.59%。32 个窗口各自的随机轨迹均值全为负：discovery 范围 −157.57 至 −133.23 bps，verification 范围 −153.13 至 −129.76 bps。平均费用与滑点分别约 137.26/138.91 bps，Funding 平均接近 0；随机开仓过密使成本占主导。
- Discovery 前 1% 的 33 条精英里，28 条是随机轨迹，4 条来自 v70 半仓、1 条来自 v102 warm；这是从大批随机尝试中事后挑高分造成的选择偏差，不构成泛化证据。跨窗口比较仍选中 v70 半仓，其 verification 平均只有 +1.61 bps、3 次开仓，接近空仓基线。增加随机种子降低了“抽样太少”的疑问，但没有产生稳定策略信号。
- Kaggle version 104/105 因 notebook 内嵌脚本字符串拼接错误在采样前退出，未进入训练或轨迹采样；version 106 修复后完成。GPU quota 当前约已用 4.31h、剩余 25.69h。
- version 107 将随机数扩到每窗 1,280 条后，在第 3 个 discovery 窗口完成时 kernel died（3,840/40,960 随机轨迹）；运行日志没有明确 OOM 信息。旧实现把完整观测轨迹全部留在 RAM、最后才压缩，疑似内存压力，且失败时没有保存可复用的完整归档。本轮不把这 3,840 条 partial 结果当成完成实验。下一次执行已改为逐条流式写 Kaggle gzip 归档，降低峰值内存，再重新采满 40,960 条。
- version 108 流式归档版在 Tesla T4 完成 40,960 条随机轨迹（每个同一 Train 窗口 1,280 seeds），连同旧候选/空仓对照共 41,248 条、2,639,872 transitions；完整 archive 与报告留在 Kaggle `/kaggle/working/laya-v1-tenfold-streamed-random-search-20261220T115553Z/`。24 个 discovery 窗口及 8 个 verification 窗口各自随机轨迹均值全部为负。随机 discovery 平均 −142.05 bps、中位 −142.74，正单条 463/30,720（1.51%）；verification 平均 −139.77、中位 −139.54，正单条 76/10,240（0.74%）。平均费用与滑点约 136.79/137.41 bps，Funding 约为零。相对 v106 的 4,096 条，均值仅改善约 1.45/1.80 bps，未改变结论。
- v108 discovery top 0.1% 的 31 条中 30 条来自随机策略，1 条来自 v70 半仓，仍是大量尝试后的选择偏差。发现集选中候选仍是 v70 半仓；8 个 Train verification 窗口均值 +1.61 bps、3 次开仓、接近空仓 0。未做 optimizer update，也未读取 Validation 或 sealed-forward。
- version 108 的随机采样循环约运行 7,408 秒。GPU quota 最后为约 7.45h 已用、22.55h 剩余。
- 2026-12-20 在原 Kaggle notebook v110 获取 Binance Vision 官方 USD-M 月包，覆盖 2025-11-01 至 2026-12-01（13 个月、568,800 分钟）；USDM 与 mark 1m 均无分钟缺口，39 个 klines/mark/Funding 月归档 SHA-256 校验通过。保留 1,184 个带前一完成 mark 分钟的 Funding 结算；区间起始边界有 1 条 Funding 没有下载范围内的前一分钟 mark，已排除并计数，没有补价。完整月包和清单保存在 Kaggle notebook output。
- v111 按月 expanding-window ridge 做了 9 个前向测试折（2026-03 至 2026-11），每折只用更早月份、折内训练集拟合标准化，并按目标期限 purge 会跨到测试月的训练行。15m/1h 各累计 26,397 个 OOS 决策（相邻目标窗口重叠，不能当独立样本）：15m sign accuracy 50.60%、多数类基线 50.48%、IC −0.0023；1h accuracy 50.61%、基线 50.35%、IC +0.0060。该轻量线性诊断未发现稳定方向信号；它不能证明 Transformer 无信号，但不支持开始 PPO 更新或专家轨迹预训练。
- v112 在原 GPU notebook 完成 PPO oracle-observation 作弊诊断：合成单步环境走真实 rollout validator + learner，24 次更新；固定 512 条评估状态的 argmax 准确率从 48.63% 升至 100%，测试逻辑通过。v112 曾在最终汇报 cell 因 `flush=True` 错传给 `json.dumps` 报错；v113 修正后完整 `COMPLETE`，作弊测试仍为 100%，最终报告在 Kaggle `/kaggle/working/laya-binance-vision-year-202511-202611/ppo-oracle-cheat-test-report.json`。这是管线合成诊断，不代表市场策略有效。GPU quota 当前 7.66h 已用、22.34h 剩余。
- v116 的非线性 walk-forward 首次失败于 MLP 启动：默认 `cuda` 的空 device index 被传入 PyTorch RNG；v117 修正并在原 GPU notebook Tesla T4 完成。v117 暴露 Binance metrics CSV 表头含 `symbol`，旧下载器拒绝全部 395 日文件；v118 修正后 OI/多空指标覆盖 37,761 个样本。v119 修正连续持仓基线的重复收费后完成最终 9 折报告，PPO 未更新；详细结果见[年度非线性 walk-forward 报告](laya-v1-annual-nonlinear-walkforward-2026-12-21.md)。
- v119 方向收益准确率没有超过多数类基线（1h 51.15% 对 51.45%；4h 49.85% 对 52.45%；1d 47.22% 对 55.01%）；9 折平均 IC 分别 +0.032、约 0、-0.074，方向符号不稳定。已实现波动率 IC 则在 1h/4h/1d 均 9/9 折为正，均值 +0.668/+0.511/+0.412。4h 预测符号策略扣 14 bps 往返费后净收益合计 -29,707 bps，落后空仓、买入持有和 EMA；暂不启动市场 PPO 更新。
- version 121 在原 Tesla T4 notebook 完成波动率目标仓位 9 折比较；13 个月 BTCUSDT 数据，26,305 个有效 15m 前向决策，PPO 未更新。目标仓位参数只按各训练折确定，14/7 bps 成本均按实际仓位变化扣费。基准×1.00 下 S3 的 9 折合并净收益 -13.36%/-11.41%、Sharpe -0.391/-0.304、最大回撤 -29.16%/-28.96%；S0 买入持有为 -11.43%/-10.87%、Sharpe -0.179/-0.159、回撤 -36.32%/-36.23%。S3 回撤改善约 20%，未达到预先固定的 30%；只有 2/9 折 Sharpe 高于 S0。S4 模型预测仓位的 Sharpe 更差、年化换手约 1,081，S4 相对 S3 Sharpe 优势为 0/9 和 1/9 折。验收未通过，结论为简单波动率基线已足够，当前模型仓位头不保留。详细敏感性与逐折结果见[波动率目标仓位 walk-forward 报告](laya-v1-volatility-target-position-walkforward-2026-12-21.md)。GPU quota 已用 9.09h、剩余 20.91h。

## 执行阶段与依赖

1. **价值头诊断与设计**：架构审查和 Q/V 分离完成；v102 证实 Monte Carlo critic 目标大幅改善校准。
2. **价值头改造与独立验证**：Actor GAE 与 critic Monte Carlo 目标已分开；v99 和 v102 checkpoint 均保留。
3. **RL 环境与多 Agent rollout**：version 78 账本诊断与 v99/v100/v102 rollout 完成；v102 两批均保留完整轨迹，未筛除负回报样本。
4. **Actor-Critic 与 PPO**：v102 完成一次受控更新，critic 校准明显改善，但策略净收益仍为负且 Validation 没有 LONG。
5. **当前：波动率仓位检验未过线**：v121 的 S3 简单目标波动率比 S0 回撤少约 20%，达不到预设 30% 门槛且 Sharpe 只在 2/9 折改善；S4 预测仓位未胜 S3。结论是暂不保留模型波动率仓位，也不启动市场 PPO。后续如继续，只可提出单独的探索问题；不能重调本次验收线或把本次测试月用于择参。

## 当前暂停条件

暂停下一次市场 optimizer 更新：v119 方向模型没有胜过多数类，v121 波动率目标仓位也未通过固定验收线。S4 相对 S3 的 Sharpe 多数折优势不存在；保留简单波动率基线作为研究对照，不将 S4 预测仓位接入 PPO。

## 历史材料

过往路线图全文与运行命令保留在[旧版路线图归档](laya-iterative-tuning-roadmap-legacy-archive-2026-12-19.md)，只供追溯当时的运行事实，不作为当前操作说明。
