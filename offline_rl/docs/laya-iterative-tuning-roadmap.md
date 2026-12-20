# Laya V1 价值头改造与多 Agent PPO 路线图

本文只描述当前主线。旧递归微调、RLCD/soft-ce、CPU 准备项目和历史 quota 命令已归档，不能作为当前 PPO 任务指令。详细代码审查、数据流、模型、奖励和风险见 [价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

## 当前状态（2026-12-20）

- 已完成代码/文档审查与架构设计；新增冻结主干 Actor-Critic/PPO 原语、Train-only Laya 环境、同策略快照多 Agent rollout 收集器及版本/时间计数校验，14 项合成账本/接口检查通过。旧监督模型实现、核心数据格式与 checkpoint 未改。version 78 已在原 GPU notebook 完成 128 步真实 Train 诊断；Funding 覆盖 66/66，2,041/2,042 个窗口可用。实际累计入场/退出成本分别为 0.01481289/0.0144736058（初始权益单位），Funding 两次、净流 −0.0000016961，1 次止损、无 gap-through、无补价。无 optimizer 更新或 checkpoint 写入。
- 当前执行不使用预测 bps 门槛、负价值 veto、价值头 argmax 或人工按价值头调阈值。杠杆/保证金、单笔风险、日亏损及回撤硬约束继续执行；价值数值只可作诊断，最终上线前再单独审查过滤规则。
- 原 GPU notebook 已保存新版源码，移除了价值头开仓门槛与独立选动作路径；此次使用 Kaggle CLI `--no-run` 保存，未启动训练或消耗本轮训练额度。该回放现以动作头选合法动作，风险规则独立拦截/约束。
- 本地 Kaggle notebook 源保留四频率 Transformer、监督动作头/价值头/正价值辅助头与分段回放。最近官方 CLI 查询显示 `minglinl99/laya-market-action-transformer-v1` 为 `COMPLETE`；日志确认 Tesla T4 上的 v70 训练结束，价值头 argmax 分支在 721 个验证决策上全 HOLD。
- 监督模型的 Kaggle 输出目录由 notebook 指向 `/kaggle/working/laya-v1-basic-action-run/decision_head_value_ranked_all/`。本地没有模型权重文件；本轮未下载 Kaggle outputs，因此远端 checkpoint 的实际文件、参数 hash 和兼容性仍待 Kaggle 内只读核对。任何改造都必须复制到新目录并保留旧权重。
- 当前实现不是 PPO：Laya value head 是四个动作槽位的一小时规则价值回归；仓库另一套 `td_market_data_rl` 是不同数据格式/动作空间的 REINFORCE 原型。两者不能混用轨迹或权重。

## 执行阶段与依赖

1. **价值头诊断与设计**：审查已完成。正式市场训练前仍需核对 Kaggle 远端 checkpoint、确定唯一 Laya 交易环境，并解决成本/stop fill、Funding 缺口、episode 终止及严格 OOS 设计。
2. **价值头改造与独立验证**：本地新增动作条件 `Q(s,a,z)` Critic 与 PPO loss/GAE 原语；第一轮冻结 Transformer，只训新 Actor/Critic 头。保留监督 checkpoint 原件，以独立副本做权重映射。3 项合成张量测试通过；尚未连接行情环境或启动训练。
3. **RL 环境与多 Agent rollout**：version 78 真实账本诊断已完成，2,041/2,042 个窗口可用。128 步中开仓 43 次、平仓 42 次、止损 1 次；实际 Funding 结算 2 次；无缺价填充。两 episode 结束时均已空仓，episode-end 强制平仓未在真实轨迹触发，逻辑由合成环境用例覆盖。费用与资金流数据见主设计审查文档。没有开始策略学习。
4. **Actor-Critic 与 PPO**：动作头 + 连续仓位头组成 Actor；动作条件 Critic 用冻结环境产生的 on-policy 回报训练；中央 GPU Learner 更新。旧策略经验和反事实动作值不能冒充 on-policy rollout。
5. **小规模训练和时间外评估**：只有标签/成本/环境、泄漏检查与实现验证通过后才开始。与监督模型及 always-flat 同一封存时间窗对照；先看成本后净收益、最大回撤/日亏损限制、换手和尾部损失。历史 Validation 已复用，旧 sealed-forward 没有完整 outcome，不得拿来调参。

## 当前暂停条件

训练门仍关闭：version 78 已核实真实费用、Funding、缺口和止损账本，episode-end 强平分支本次真实轨迹未触发。正式 PPO 前仍需明确 isolated maintenance-margin/liquidation 价格。监督训练与旧 Validation 回放保持关闭。详见[价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)的“Laya Train 账本接入与规则核对”。

## 历史材料

过往路线图全文与运行命令保留在[旧版路线图归档](laya-iterative-tuning-roadmap-legacy-archive-2026-12-19.md)，只供追溯当时的运行事实，不作为当前操作说明。
