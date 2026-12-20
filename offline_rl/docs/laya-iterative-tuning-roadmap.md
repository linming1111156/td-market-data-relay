# Laya V1 价值头改造与多 Agent PPO 路线图

本文只描述当前主线。旧递归微调、RLCD/soft-ce、CPU 准备项目和历史 quota 命令已归档，不能作为当前 PPO 任务指令。详细代码审查、数据流、模型、奖励和风险见 [价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

## 当前状态（2026-12-20）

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
- v100/101 没有读取 sealed-forward outcome，没有 PPO 更新，也没有将这些评估轨迹并入训练集。Kaggle GPU 额度约已用 3.83h、剩余 26.17h。
- 已修正 learner 的目标分离：Actor 仍以 `V(s)` 和 GAE 计算优势；Q(s,a,z) 与 V(s) 的回归目标改为各自完整 episode 的折扣 Monte Carlo return-to-go，不再把 `GAE advantage + V(s)` 同时当作两头的监督目标。目标生成要求轨迹在末步 terminated；截断轨迹仍拒绝进入 learner，避免伪造 bootstrap。未来首次采用新目标更新时重置 Adam 状态，v99 checkpoint 和原 optimizer state 不覆盖。当前仅改代码和 notebook，尚未运行新训练。

## 执行阶段与依赖

1. **价值头诊断与设计**：架构审查和 Q/V 分离完成；v100 证明 V(s) 仍严重低估实际回报，Q 对 GAE 的拟合不能代表真实回报校准。
2. **价值头改造与独立验证**：独立 `V(s)` GAE baseline 和动作条件 `Q(s,a,z)` 已接入 v99；旧监督模型与 checkpoint 保留。当前仍有目标偏差，不能直接延续 PPO 更新。
3. **RL 环境与多 Agent rollout**：版本 78 账本诊断、v99 rollout 和 v100 更新后 fresh rollout 完成。v100 保留 32 条新轨迹，未筛除负回报样本。
4. **Actor-Critic 与 PPO**：v99 训练更新完成；v100/101 evaluation-only。Validation 同窗比较未显示可靠改善，固定仓位消融还显示 v99 动作头在该窗口弱于 v70。
5. **下一步：用修正后的目标做一次受控 GPU 更新**：Actor GAE 参数保持不变，Q/V 改用完整 episode Monte Carlo 目标，optimizer 从新状态开始。只使用新采集的 Train on-policy batch，不复用 v99/v100 rollout；更新后再看 Q/V 对 realized return 的误差和动作分布。Validation 已复用，继续只作诊断参考，不据此反复挑参；sealed-forward outcome 仍封存。

## 当前暂停条件

暂停优化器更新，直到新目标代码进入原 GPU notebook。v100/101 显示 v99 仍净亏、V/Q 对真实回报严重失准，且 v99 动作头在 Validation 上偏空。已有 v99/v100 rollout 不进入下一次 PPO batch；修正后只能用新的 on-policy batch 更新。

## 历史材料

过往路线图全文与运行命令保留在[旧版路线图归档](laya-iterative-tuning-roadmap-legacy-archive-2026-12-19.md)，只供追溯当时的运行事实，不作为当前操作说明。
