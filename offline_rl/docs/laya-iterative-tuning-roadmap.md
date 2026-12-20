# Laya V1 价值头改造与多 Agent PPO 路线图

本文只描述当前主线。旧递归微调、RLCD/soft-ce、CPU 准备项目和历史 quota 命令已归档，不能作为当前 PPO 任务指令。详细代码审查、数据流、模型、奖励和风险见 [价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

## 当前状态（2026-12-20）

- 已完成代码/文档审查与架构设计；新增冻结主干 Actor-Critic/PPO 原语、Train-only Laya 环境、同策略快照多 Agent rollout 收集器及版本/时间计数校验，14 项合成账本/接口检查通过。旧监督模型实现、核心数据格式与 checkpoint 未改。version 76 已用两个 Agent 完成 128 步真实 Train 诊断采样，无 optimizer 更新；确认 Funding 数据中 28/66 个结算时间戳偏离 8h 整点 1–4ms，精确匹配导致误排 1,385 个窗口。已修正环境内毫秒级时间对齐，准备在原 GPU notebook 运行 version 77 复核。未启动参数训练。
- 当前执行不使用预测 bps 门槛、负价值 veto、价值头 argmax 或人工按价值头调阈值。杠杆/保证金、单笔风险、日亏损及回撤硬约束继续执行；价值数值只可作诊断，最终上线前再单独审查过滤规则。
- 原 GPU notebook 已保存新版源码，移除了价值头开仓门槛与独立选动作路径；此次使用 Kaggle CLI `--no-run` 保存，未启动训练或消耗本轮训练额度。该回放现以动作头选合法动作，风险规则独立拦截/约束。
- 本地 Kaggle notebook 源保留四频率 Transformer、监督动作头/价值头/正价值辅助头与分段回放。最近官方 CLI 查询显示 `minglinl99/laya-market-action-transformer-v1` 为 `COMPLETE`；日志确认 Tesla T4 上的 v70 训练结束，价值头 argmax 分支在 721 个验证决策上全 HOLD。
- 监督模型的 Kaggle 输出目录由 notebook 指向 `/kaggle/working/laya-v1-basic-action-run/decision_head_value_ranked_all/`。本地没有模型权重文件；本轮未下载 Kaggle outputs，因此远端 checkpoint 的实际文件、参数 hash 和兼容性仍待 Kaggle 内只读核对。任何改造都必须复制到新目录并保留旧权重。
- 当前实现不是 PPO：Laya value head 是四个动作槽位的一小时规则价值回归；仓库另一套 `td_market_data_rl` 是不同数据格式/动作空间的 REINFORCE 原型。两者不能混用轨迹或权重。

## 执行阶段与依赖

1. **价值头诊断与设计**：审查已完成。正式市场训练前仍需核对 Kaggle 远端 checkpoint、确定唯一 Laya 交易环境，并解决成本/stop fill、Funding 缺口、episode 终止及严格 OOS 设计。
2. **价值头改造与独立验证**：本地新增动作条件 `Q(s,a,z)` Critic 与 PPO loss/GAE 原语；第一轮冻结 Transformer，只训新 Actor/Critic 头。保留监督 checkpoint 原件，以独立副本做权重映射。3 项合成张量测试通过；尚未连接行情环境或启动训练。
3. **RL 环境与多 Agent rollout**：已接入 Train-only Laya 账本和多 Agent 同策略采集。version 76 确认多频率张量修正有效并完成 128 步诊断，但 Funding 审计发现 28 个结算时间晚于整点 1–4ms，导致精确匹配误报缺口。环境已改为只在 1 秒容差内归齐到 8h Funding 边界并保留原始时间审计；version 77 将核实归齐后缺口数和窗口数，再确认费用、Funding、止损及 episode 终止账本。
4. **Actor-Critic 与 PPO**：动作头 + 连续仓位头组成 Actor；动作条件 Critic 用冻结环境产生的 on-policy 回报训练；中央 GPU Learner 更新。旧策略经验和反事实动作值不能冒充 on-policy rollout。
5. **小规模训练和时间外评估**：只有标签/成本/环境、泄漏检查与实现验证通过后才开始。与监督模型及 always-flat 同一封存时间窗对照；先看成本后净收益、最大回撤/日亏损限制、换手和尾部损失。历史 Validation 已复用，旧 sealed-forward 没有完整 outcome，不得拿来调参。

## 当前暂停条件

训练门仍关闭：version 76 已完成多 Agent 诊断，但 Funding 时间戳精确匹配将 1,385 个窗口错判为有缺口。version 77 只验证毫秒对齐和真实轨迹账本，不更新模型。version 74 的 Base64 载荷和 version 75 的 token 长度错误均已修复；两者及 version 76 均未进行参数训练。监督训练与旧 Validation 回放保持关闭。尚未定义 isolated maintenance-margin/liquidation 价格，正式 PPO 前需明确。详见[价值头与多 Agent PPO 设计审查](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)的“Laya Train 账本接入与规则核对”。

## 历史材料

过往路线图全文与运行命令保留在[旧版路线图归档](laya-iterative-tuning-roadmap-legacy-archive-2026-12-19.md)，只供追溯当时的运行事实，不作为当前操作说明。
