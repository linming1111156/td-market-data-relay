# Laya V1 价值头改造与多 Agent PPO 路线图

本文只描述当前主线。旧递归微调、RLCD/soft-ce、CPU 准备项目和历史 quota 命令已归档，不能作为当前 PPO 任务指令。详细代码审查、数据流、模型、奖励和风险见 [价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

## 当前状态（2026-12-20）

- 已完成代码/文档审查与架构设计；新增冻结主干 Actor-Critic/PPO 原语、Train-only Laya 环境、同策略快照多 Agent rollout 收集器及版本/时间计数校验，14 项合成账本/接口检查通过。旧监督模型实现、核心数据格式与 checkpoint 未改。version 78 的账本诊断和 version 99 的 GPU PPO 小批次已在原 GPU notebook 完成。
- 当前执行不使用预测 bps 门槛、负价值 veto、价值头 argmax 或人工按价值头调阈值。杠杆/保证金、单笔风险、日亏损及回撤硬约束继续执行；价值数值只可作诊断，最终上线前再单独审查过滤规则。
- 原 GPU notebook 已保存新版源码，移除了价值头开仓门槛与独立选动作路径；此次使用 Kaggle CLI `--no-run` 保存，未启动训练或消耗本轮训练额度。该回放现以动作头选合法动作，风险规则独立拦截/约束。
- 本地 Kaggle notebook 源保留四频率 Transformer、监督动作头/价值头/正价值辅助头与分段回放。version 99 从 v70 冻结表示初始化全新 Actor、仓位、Q、V 头，在 Tesla T4 上采集 32 条 Train 轨迹（2,048 步、1,308 个唯一市场时点），并完成 128 个 PPO optimizer steps。更新后 Train 空仓 argmax 为 HOLD 1,461、LONG 400、SHORT 244；此前 v70 在同一批 Train 决策上为 HOLD 1,924、SHORT 181。v99 头部重新初始化，因此这个动作分布变化不能单独归因于 PPO 改善。
- v99 的**更新前 rollout** 32/32 条轨迹为负，均值 −166.21 bps；样本总净回报 −5,318.82 bps。累计开仓 664 次、模型平仓 604 次，成本与强平附加费 4,606.15 bps，Funding 净流约 +0.995 bps，估算费用前价格损益 −713.66 bps。费用远大于 Funding，是该批随机探索轨迹亏损的主要组成部分；这不是更新后策略收益评估。
- 更新前 V(s) 均值 −1,299.34 bps，对轨迹实际剩余回报均值 −81.80 bps 的平均绝对误差 1,221.23 bps；更新前 Q(s,a,z) 均值 +750.74 bps，比 GAE 目标均值高 1,684.83 bps。两头都未校准。PPO 日志中的低 loss 不能证明校准已经恢复；尚未对更新后的 v99 checkpoint 在新 on-policy batch 或验证集上做价值校准与收益比较。
- version 99 的 checkpoint/run report 已存入私有 Kaggle 数据集 `minglinl99/laya-v1-ppo-corrected-v99-checkpoint`。完整轨迹只用于本轮诊断归档；旧轨迹没有混入下一轮 PPO update。没有读取 sealed-forward outcome，也没有据动作 argmax 分布宣称收益改善。
- 监督模型的 Kaggle 输出目录由 notebook 指向 `/kaggle/working/laya-v1-basic-action-run/decision_head_value_ranked_all/`。本地没有模型权重文件；本轮未下载 Kaggle outputs，因此远端 checkpoint 的实际文件、参数 hash 和兼容性仍待 Kaggle 内只读核对。任何改造都必须复制到新目录并保留旧权重。
- 当前实现不是 PPO：Laya value head 是四个动作槽位的一小时规则价值回归；仓库另一套 `td_market_data_rl` 是不同数据格式/动作空间的 REINFORCE 原型。两者不能混用轨迹或权重。

## 执行阶段与依赖

1. **价值头诊断与设计**：架构审查和 Q/V 分离已完成；v99 更新前的 Q、V 都明显失准，更新后是否校准尚未测量。
2. **价值头改造与独立验证**：已连接独立 `V(s)` GAE baseline、动作条件 `Q(s,a,z)` Critic 与 PPO loss。v99 完成一次 GPU 更新，旧监督模型与 checkpoint 保留。
3. **RL 环境与多 Agent rollout**：version 78 真实账本诊断完成；version 99 使用同一策略快照采集 32 条 Train 轨迹。多 Agent 重叠时间点只按 1,308 个唯一市场时点计数；轨迹本身没有筛选亏损 episode。
4. **Actor-Critic 与 PPO**：已完成 v99 小批次更新，但尚不能判断更新后策略是否改善。禁止把这 2,048 个旧 rollout 再用于下一次 on-policy 更新。
5. **下一步：更新后诊断再决定训练**：先对 v99 checkpoint 做一次新 batch GPU rollout，并只用 Train/Validation 可见范围内的时间段，与同时间段的 always-flat 和 v70 监督策略比较净回报、费用、换手和回撤；同时在新 batch 上测 Q/V 对实际回报的误差。不要读 sealed-forward outcome。只有口径正确且新 batch 有可复现信号后，再决定是否继续 PPO；避免直接续训来掩盖 critic 偏差。

## 当前暂停条件

暂停继续优化器更新：v99 的负收益来自更新前、随机探索的 on-policy rollout；更新后策略尚无新的回报评估。先用 v99 checkpoint 采集新 batch 并做同窗基线对照、Q/V 校准检查，再决定是否训练。该流程不得读取 sealed-forward outcome，也不得复用 v99 旧轨迹作为新 PPO batch。

## 历史材料

过往路线图全文与运行命令保留在[旧版路线图归档](laya-iterative-tuning-roadmap-legacy-archive-2026-12-19.md)，只供追溯当时的运行事实，不作为当前操作说明。
