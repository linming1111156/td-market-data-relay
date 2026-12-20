# Laya V1 价值头与多 Agent PPO 设计审查 — 2026-12-19

## 状态与边界

本文件是当前 RL 改造的主设计文档。version 84/89 两轮 PPO 曾从规则动作/价值头 warm-start；version 86 结果低于空仓，version 88 诊断出动作头不选 LONG。version 90 已改为规则标签只作诊断，PPO Actor、仓位头和 Critic 独立初始化；version 91 核对动作分布；version 92 把 8 条同策略 rollout 存入 Kaggle；version 95 通过私有历史数据集加载 v92 checkpoint，追加 32 条新轨迹并完成 PPO 更新；version 98 在 Kaggle 对 v92/v95 轨迹完成只读优势与回报拆分；version 99 从 v70 表征 fresh-init 独立 V baseline 后完成 128 个 GPU PPO 更新步。没有产生新的 OOS 收益结果。

### 当前训练门（2026-12-20 复核）

**version 95 已完成：历史 8 条 + 本轮 32 条共 40 条轨迹全部保留；本轮 2,048 transitions、1,223 个唯一市场时点，只用本轮 on-policy batch 更新。尚无新 OOS 结果。**

1. **强平假设已接入，仍属模拟近似。** `laya_v1_env.py` 使用 V1 固定逐仓 2x、固定 5% 维持保证金压力假设与一次性 100 bps 强平附加成本；用 mark-price OHLC 判断触发，并在账本/轨迹中单独记因。5% 和 100 bps 都不是用户账户设置或交易所实际费率。多空强平与只扣一次的确定性检查已在 Kaggle GPU 通过；真实随机诊断轨迹未触发强平，需继续保留强平场景单测证据。
2. **监督 checkpoint 已接入。** v70 权重只读放入 Kaggle 私有 dataset，version 82/83/84 loader 日志确认 epoch 6、93,834 参数及结构加载；原始权重未覆盖。
3. **PPO Learner 已做小规模市场更新。** version 83 合成测试通过，version 84 在 Train-only 128-step batch 上做 4 个 optimizer steps，并保存独立新 checkpoint 与 optimizer state。该 pilot 没有策略表现评估。
4. **封存评估没有胜过空仓基线。** version 86 只读加载 v70 与 version 84 PPO pilot，在 sealed-forward 上对 always-flat 做确定性回放；11 个非重叠 episode、每个 64 个决策（合计 704 个模拟决策）。PPO 平均 episode 净收益 -18.03 bps，中位数 -0.12 bps，正收益 episode 占 18.2%，最大 episode 回撤 1.08%；supervised v70 分别为 -45.34 bps、-10.13 bps、9.1%、2.35%；always-flat 为 0 bps。PPO 比 v70 少亏，但仍低于 always-flat，不能作为改善或可用策略证据。PPO 共开仓 26 次且全为 SHORT，LONG 为 0。
5. **version 88 的 Train-only 诊断显示动作头有方向偏差。** 2,105 个空仓训练决策中，规则目标为 HOLD 1,098、LONG 443、SHORT 564；v70 与 v84 PPO pilot 的确定性最高分动作都没有一次选 LONG，分别选 HOLD/SHORT 为 1,924/181 与 1,876/229。两者空仓目标动作准确率约 52.8%，与 HOLD 占多数接近。共享监督权重 31 个张量无变化；PPO 版本相对初始化有 17/48 个张量变化，证明 PPO 专属部分有更新。这个结果更支持动作头未学会 LONG 信号，而不是训练目标中 LONG 样本缺失；它尚不能单独说明是架构、奖励还是信号质量导致。
6. **version 89 更新属于旧 warm-start 路线。** 它从 v84 pilot 继续并保留 v70 规则动作头和价值头的影响。512 transitions、32 optimizer steps 证明更新流程能运行，但不能证明新方向已经学会。checkpoint 保留作历史产物，不作为新路线初始化。
7. **数据覆盖与评估边界。** sealed-forward 有 717 条特征记录，其中 701 条的一小时目标可计算（16 条因 Funding 未知而遮罩，且未用于训练）。环境预检得到 647 个可运行 64-step 窗口，version 86 选择 11 个互不重叠 episode 做回放。5% 维持保证金与 100 bps 强平附加成本仍为模拟假设。
8. **version 91 动作分布核对。** 在同一 2,105 个空仓 Train 状态上，v70 argmax 为 HOLD 1,924、SHORT 181、LONG 0；reward-driven PPO argmax 为 LONG 1,798、HOLD 157、SHORT 150。平均动作概率为 PPO LONG 46.24%、HOLD 26.64%、SHORT 27.12%，v70 LONG 17.56%、HOLD 57.03%、SHORT 25.41%。说明训练集上的 HOLD 偏高已缓解，但 PPO 转为强 LONG 偏向；这不是策略效果证明。
9. **GPU 与测试记录。** version 86 的 20 项 Laya 测试全部通过；version 88–91 日志确认 Tesla T4/CUDA，无 CPU 回退。version 90/91 实跑了独立头、轨迹采集、Learner 更新和 Train-only 动作诊断。Kaggle GPU quota version 95 前为 3.10h 已用、26.90h 剩余（30h 总额，刷新时间 2026-12-26 00:00 UTC）。
10. **本地回归测试环境受限。** 本机 Python 环境缺少 NumPy、PyTorch 和 zstandard，无法复跑同一套测试；本轮结果来自 Kaggle GPU。

已确认通过的部分：version 79/82 的账本场景、version 83/84 的 19 项 PPO 基础测试及 version 86 的 20 项测试通过；version 90 完成独立头训练，version 91 核对动作分布，version 92 保存完整轨迹并对该新批次完成 32 个 optimizer steps。version 86 的收益低于空仓基线；version 90–95 没有新策略收益评估。

**下一步：**保留 version 92 与 95 的每轮 checkpoint/轨迹档案；不要把历史轨迹混入 PPO batch。version 95 的训练集 argmax 仍严重偏 LONG（1,833/2,105）。version 98 发现 Learner 用 action-conditioned Q 当作 GAE 的 V(s) baseline；这是 PPO 优势估计实现缺陷。已把 Learner 改成独立 V(s) baseline，保留动作条件 Q(s,a,z) 并分别回归；version 99 将从 v70 冻结表征重新初始化 Actor、仓位、Q、V 头，用新鲜 Train batch 做一次受控验证，不沿用 v92/v95 Actor。version 86 sealed-forward 已看过，不能复用作 OOS；策略效果只能等新的成熟前向窗口与 always-flat、v70 同窗一次性对照。

保留 Kaggle notebook `minglinl99/laya-market-action-transformer-v1` 及其监督学习权重作为基线和初始化来源。不要创建新的 GPU 项目，不覆盖原有训练产物；新实验使用新目录/新 run ID 和新文件名。

## 第一阶段：代码与数据审查

### Laya Transformer 路径

- 原 Kaggle notebook 的本地源为 `kaggle/laya-market-action-transformer-v1/laya-market-action-transformer-v1.ipynb`。当前源含 10 个 cell，数据准备、监督训练、模型驱动顺序回放分段保存。
- `offline_rl/scripts/laya_v1_train_action_decision.py` 保留四频率 Transformer 和账户状态输入。现有 `value_head` 一次输出四个合法动作槽位的数值，因此它已经是**按动作索引的状态价值向量**；但它没有显式 action/position 输入，也没有 PPO critic 的策略回报目标。监督标签是固定规则模拟得到的一小时成本后价值，不能直接等同于当前策略下的长期 `Qπ`。
- 监督训练器另外有动作分类头和正净值辅助分类头。当前 replay 只按选择的动作来源取值，环境状态和风控在 Python 顺序回放中维护。
- 本地仓库没有发现可加载的 Laya `model.pt` / `.pth` / `.ckpt` 文件。官方 CLI 只读查询显示原 Kaggle notebook 状态为 `COMPLETE`；日志记录 Tesla T4 上完成 v70 训练，模型目录按 notebook 源设置为 `/kaggle/working/laya-v1-basic-action-run/decision_head_value_ranked_all/`，包含 `model.pt` 与 `training-report.json`。本轮没有下载 Kaggle outputs，因此尚未核对远端 checkpoint 的文件存在性、参数 hash 或逐层映射；开始改造前要在 Kaggle 内列出并复制/保留该 checkpoint，再核对其 schema 和训练报告。
- 最近日志中的 v70 诊断策略由价值头 argmax，在 721 个验证决策上全 HOLD。该结果只说明旧回放分支没有开仓，不作为新 PPO 的基线指标。Kaggle notebook 当前 `COMPLETE`，不表示本轮启动过训练。

### 标签、市场数据与成本口径

- `offline_rl/scripts/laya_v1_prepare_complete.py` 在每个 15 分钟决策时点，为空仓生成 LONG/SHORT/HOLD 价值，为模拟持仓生成 HOLD/CLOSE 价值。主要标签期限是一小时；LONG/SHORT 使用候选 100 bps 止损、按权益 0.5% 风险预算确定仓位，HOLD 不强制一小时平仓。
- 成本假设为手续费每边 10 bps、滑点每边 5 bps；Funding 使用已验证的 finalized settlement。缺 Funding 或必要行情的窗口会遮罩。它们是研究假设，不是已观测实盘成本。
- `offline_rl/scripts/laya_v1_replay.py` 冻结 2x 逐仓上限、单笔 0.5% 风险、日亏损 2%、5%/10% 回撤降档与 15% 停止开仓。
- 标签中的持仓状态由历史片段构造，不等同于当时策略实际进入的状态；固定规则标签的止损由 1m OHLC 近似，若同一分钟路径未知，不能证明 stop fill 的真实先后与价格。
- 15 分钟决策的一小时标签相互重叠；一轮约 2,105 个训练决策时点及旧审计记录中的 721 个验证决策时点是市场时段数量的量级。多个代理、多个候选动作、多个仓位和执行随机种子只增加 rollout 覆盖，不增加独立市场样本数。

### 仓库内另一个 RL 原型

`offline_rl/src/td_market_data_rl/learner.py` 当前是三档离散目标仓位 `(-1, 0, +1)` 的 REINFORCE 原型，搭配七个因子、逐分钟 ledger/Rust 回放和独立 role-plan。它没有 PPO、Critic 或 Laya 多频率 Transformer；其数据格式、动作空间、成交方式、账户规模与 Laya V1 风控不同。可借鉴它的逐分钟资金账本接口，但不得把它的旧 rollout 直接混进 Laya PPO，也不得把其模型或 run artifact 当作 Laya checkpoint。

## 建议的模型结构

```text
1m / 15m / 1h / 4h + portfolio state
                 │
        现有多频率 Transformer
                 │
       ┌─────────┴──────────┐
       │                    │
 Action Actor         Position Actor
 legal categorical    continuous Beta(0,1)
 BUY/SELL/HOLD/CLOSE  + 25/50/75/100% aux bins
       └─────────┬──────────┘
                 │ sampled proposal (action, size)
        independent risk controller
                 │ executed action / notional
        chronological market simulator
                 │ reward and next state
       action-conditioned Critic Q(s,a,size)
```

- 保留原 Transformer trunk 与监督模型。Actor 的动作头在当前账户状态下做合法动作 mask：空仓 BUY/SELL/HOLD；持仓 HOLD/CLOSE。V1 不加仓，反手必须先 CLOSE 再于后续决策重新开仓。
- PPO 冻结预训练 Transformer 表征，只用它编码市场与账户状态；Actor、连续仓位头和动作条件 Critic 均独立随机初始化并由固定 seed 复现。不复制监督动作/价值头。规则动作标签只用于诊断和监督基线，不进入 PPO loss。
- 仓位 Actor 只在 BUY/SELL 时采样连续比例；25/50/75/100% 是辅助分类分布与可解释诊断，不是把连续输出硬量化。风险控制器对提议做缩小或拒绝；模型输出不得覆盖仓位、杠杆、回撤或日亏损规则。
- Critic 显式接收状态、提议动作及开仓仓位比例，独立输出 `Q(s,a,z)`。旧四槽 value head 不作 warm-start 或蒸馏；Critic 只根据同策略轨迹的净权益回报更新。
- Actor 联合动作 log-prob 为 `log π_action(a|s) + log π_size(z|s)`；HOLD/CLOSE 时不计 position log-prob。保存提议动作/比例、风险处理后执行动作/实际名义仓位，PPO ratio 对应提议概率，Critic/奖励反映风控器后的实际结果。

## 当前不启用的交易规则

| 规则 | 当前处理 |
| --- | --- |
| 预测收益必须超过固定 bps 才开仓 | 禁用；不得用预测值加开仓门槛 |
| Critic/价值头预测为负就禁止开仓 | 禁用；Critic 数值不能 veto Actor 提议 |
| 价值头独立 argmax 决定 Long/Short/Hold | 禁用；动作只由 Actor 的合法动作分布决定 |
| 根据价值头预测手调交易阈值 | 禁用；只可在最终上线前的独立风控审查中评估，不能用于当前训练调参 |
| 最大杠杆、保证金/强平、单笔风险、日亏损和回撤保护 | 保留；由独立风险控制器硬执行 |

训练/研究日志可以记录预测值用于诊断，但不得用这些数值暗中阻止动作或缩放仓位。只有 PPO 与严格时间外评估完成后，最终上线审查才可单独讨论额外开仓过滤规则。

## PPO 多 Agent 数据流

1. 中央 Learner 在一个更新周期固定策略参数快照 `policy_version`、监督初始化 hash、环境/风险/成本版本和数据时间窗。
2. 每个 Agent 复制同一快照，仅使用独立可复现的 Python/NumPy/PyTorch/执行 RNG seed。Agent 拥有独立账户状态和 episode；同一 policy version 期间不更新权重。
3. 每步记录 `(decision_time, state, legal_mask, proposed_action, proposed_size, old_log_prob, old_Q, executed_action, executed_notional, reward, next_state, terminated/truncated, policy_version, agent_id, seed)`。缺价/缺 Funding 按冻结环境规则遮罩或终止，不补零。
4. Learner 只汇总**同一当前 policy version** 的完整 on-policy rollout；更新后旧 rollout 不进入下一次 PPO batch。PPO 的多个 epoch/mini-batch可在同一冻结 rollout 上使用 clipped ratio；不能在新策略版本继续收集前复用更早版本轨迹。
5. Learner 在 GPU 上计算联合动作/仓位 PPO clipped policy loss、Critic 回归/GAE loss 和 entropy 项；每次更新保存 seed、policy hash、rollout manifest、损失、KL、clip fraction、梯度范数和新 checkpoint。各 Agent 并行采集不等于将同一行情复制成独立市场样本；统计置信区间按唯一决策时段/episode 聚类。

## 标签定义与 Critic 目标

现有冻结规则生成的成本后 `values_bps` 只用于诊断目标动作分布和保留 v70 监督基线，不作为 Actor 标签、Critic 目标、蒸馏目标或 PPO warm-start。每个决策时点仍只计一条市场状态；多个反事实动作值不能算作额外市场样本。

正式 RL 每个 15 分钟 transition 的基础奖励建议定义为账户净权益增量：

`r_t = (equity_after_t - equity_before_t) / initial_episode_equity`

其中权益变化包括已实现/未实现标记盈亏、实际模拟成交成本、手续费、滑点和 finalized Funding，且每个现金流恰好记一次。累计奖励等于该 episode 的成本后净收益（按初始权益归一）。风险限制由环境硬执行；先不叠加任意的分类奖励、预测奖励或重复惩罚项。若要对 10% 软回撤加 reward penalty，需先单独冻结公式、尺度和评估指标，作为独立实验变量。

Critic 使用采样到的 `(a_t,z_t)` 预测 `Q(s_t,a_t,z_t)`；可用同一 rollout 的下一步采样动作构造 on-policy TD residual，再计算 GAE。开始实现前必须在有终态的数据窗验证：terminal/truncated 的 bootstrap 约定、缺口如何结束 episode、止损和风险暂停如何终止或维持状态、周期末是否强制清仓。若这些规则未定，不开始 PPO。

## 严格时间外验证

- 以唯一 UTC 决策时间及完整 episode 做连续时间切分；同一时点的所有 Agent、随机 seed、仓位与候选只能位于同一分区。不得随机按 row 切分。
- 现有 Validation 已参与历史选模，不能再声称是全新 OOS；sealed-forward 历史段目前只有特征覆盖，未有完整标签。不得在架构/奖励调优阶段读取 sealed-forward outcome。需先确定一段新的、训练期完全未触及的成熟时间窗，等所有 1h outcome/Funding 成熟后冻结一次评估。
- purge 至少覆盖 1h 监督目标；RL episode 不跨 Train/Validation/OOS 边界。归一化仅在 Train 拟合。多 Agent 同窗口视作相关 rollout，使用按时间块/episode 聚类的差值与不确定性报告。
- 对照同一未触碰时间窗上的 always-flat、保留的监督模型（确定性和固定 seed 采样）、PPO warm start 与 PPO 更新模型。先比较成本后净收益、最大回撤硬门槛、日亏损违规、换手、尾部损失和动作/仓位分布；收益之外的分类分数不能单独判定 RL 改善。

## 风险与暂停项

1. **回放口径尚未统一**：Laya 标签/动作回放以 1m OHLC 和止损近似为主；独立 `td_market_data_rl` 使用下一分钟 aggregate-trade VWAP、参与率限制、清算模型及另一套仓位。必须先选定并审查 Laya PPO 的唯一环境实现，逐笔核对成本、Funding、mark/成交价、止损 gap fill 与权益账本。
2. **成本不是实测**：10/5 bps 为固定假设，缺乏本策略的真实成交证据。至少做冻结的基准成本与保守滑点敏感性报告；不能让成本参数在验证集调优。
3. **标签与 Critic 语义不同**：旧 `values_bps` 是一小时固定动作反事实价值；RL Critic 预测当前策略下多步回报。需要新 head/损失和旧 checkpoint 权重映射，禁止原地覆盖。
4. **状态分布和样本量**：synthetic holding states 与真实策略 rollout 状态分布不同；多 Agent 扩大探索但不增加市场时段。需报告唯一决策时间数和轨迹数两套计数。
5. **PPO on-policy 保证**：任何 rollout 都绑定 `policy_version`；版本不符即从 PPO batch 排除。监督轨迹、旧策略输出、反事实 replay 只能用作初始化/单独监督，不得冒充当前 on-policy 数据。
6. **下一轮严格 OOS 尚未建立**：version 86 的 sealed-forward 已被查看，不得再用于调奖励或挑 checkpoint；新路线 checkpoint 需等待新的、成熟且未触碰的前向窗口。

## 阶段门

| 阶段 | 工作 | 通过条件 | 当前状态 |
| --- | --- | --- | --- |
| 1. 价值头诊断与设计 | 核对旧输出、checkpoint、标签、执行成本、数据分割；冻结新 `Q(s,a,z)`/PPO 接口 | checkpoint 可读取但保留原件；标签/成本/时间窗口解释一致；列出 unresolved 项 | 设计审查已完成；仍保留 Critic 目标、OOS 等未解决边界，详见训练门 |
| 2. 价值头改造与独立验证 | 新模型类/权重转换，不改旧格式；先冻结 Transformer，只训练新 Actor/Critic 头；不启动市场训练 | PPO 组件检查通过；旧模型可复现；Q 初始化误差可解释；无 held-out 读入 | Actor-Critic/PPO 原语已有合成检查；version 82 从私有 Kaggle 数据集只读加载 v70 checkpoint 成功（epoch 6，93,834 参数，388,736 bytes，hash 记录于 Kaggle 日志），结构加载通过；未更新参数 |
| 3. RL 环境与多 Agent 采集 | 冻结唯一 Laya 环境，Agent 用同一权重快照、独立 seed 采轨迹 | 账本/风险/缺口/Funding 单步核对通过；重复市场时段正确计数；轨迹全标 policy version | version 79/82 的 12 项环境测试通过；version 82 以 v70 checkpoint 完成 2 Agent × 64 Train steps，Funding 66/66、2,041/2,042 窗口可用、无价格补填；仍是只采样诊断，不代表策略表现 |
| 4. Actor-Critic 与 PPO | GPU 集中 Learner；新 Actor/Critic 仅从 Train on-policy reward 学习；新路径保存 | 初始化可复现；不复制规则动作/价值头；ratio/GAE/账本接通 | version 90 以固定 seed 初始化独立头，完成 512-step Train-only PPO 更新并保存 checkpoint |
| 5. 小规模训练与严格时间外评估 | 独立初始化 PPO 训练和新鲜封存窗一次性评估 | 多 seed/episode 报告不泄漏；与监督模型/flat 同窗对照且满足风险约束 | version 90 已训练；动作/Q 诊断与新前向窗评估待执行 |

## 2026-12-19 rollout 接线与训练前检查

- 新增 `offline_rl/scripts/laya_v1_rollout.py`：冻结并 hash 一份策略快照；不同 Agent 用独立 Torch RNG seed 和独立环境/账户，轨迹保存状态、下一状态、合法动作、提议动作/仓位、旧 log-prob/Q、执行结果、奖励和终止标记。收集前强制 `split=train`、明确环境版本与 `net_equity_delta` 奖励口径，并校验奖励等于按初始权益归一的净权益变化；汇总时拒绝混合 policy version/hash、非递增时间戳和不完整 episode。
- 唯一市场决策时间与 Agent-step 分开计数；同一时点多个 Agent 仅算一个市场决策时间。rollout 输出只写新目录，拒绝覆盖已有 run。
- 已运行 PPO 原语与 rollout 单测：5 项通过。它们验证采样可重算、策略版本隔离、episode 完整性和重复时间计数；不代表真实行情模拟账本正确。
- Kaggle 只读状态核查：现有 `minglinl99/laya-market-action-transformer-v1` 为 `COMPLETE`；日志没有当前训练运行证据。官方 GPU quota 查询时间为 2026-12-19（本地时区），剩余 28.25h / 30h，刷新时间 2026-12-26 00:00 UTC。检查未提交 notebook 或启动任务。
- 当前工作区没有本地模型 checkpoint、Train feature、USDM/mark 数据库或 Funding 文件，因此无法执行真实市场 rollout。Kaggle notebook 现有输入 metadata 指向市场数据集，但实际 checkpoint 是否仍挂载、版本及 Train feature 产物尚未实证。
- 当时训练门未通过的原因是旧 Validation replay 不能充当 PPO 环境；本轮已新增 Train-only 环境。2026-12-20 官方 CLI 确认 Kaggle version 75 为 `ERROR`，日志定位到多频率 token 长度；真实费用/Funding/缺口/止损/终止行为尚未由 rollout 实证。修正后的 version 76 仅用于诊断采集，不更新参数或覆盖 checkpoint。训练门继续关闭。

## 2026-12-19 Laya Train 账本接入与规则核对

- 新增 `offline_rl/scripts/laya_v1_env.py`，只读取 `train_features.jsonl`，按 15 分钟步进，使用 `market.sqlite` 的 USDM OHLC、mark-price CSV 和 finalized Funding JSON。episode 使用完整 Train 决策窗口；要求窗口内每分钟 USDM 与 mark 均存在，并核对每个预期 8 小时 Funding 结算点。缺口窗口排除，不向前填价/补 Funding；episode 终点不能越过 Train 特征末端。
- 成交规则沿用 100 bps 止损、每边手续费 10 bps + 滑点 5 bps，固定 0.5% 账户风险预算按 100 bps 止损距离定仓，连续头比例缩放名义额，2x 名义敞口封顶；UTC 日亏 2% 和回撤 15% 阻止新开仓。费用在开仓和退出各扣一次，Funding 使用真实结算 `markPrice` 与 rate。
- Funding 在每个 15m transition 的结束边界、下一动作前入账：边界前已持仓则结算；正好在边界开仓不收该次 Funding；若下一动作选择 CLOSE，先结算再平仓，避免漏扣/漏收。
- 止损按分钟 USDM high/low 触发。穿越止损价时用该分钟 open 作为更差成交价；否则用止损价。缺 USDM/mark 的分钟不模拟、不造价，窗口在采集前剔除。episode 最后持仓使用最后一分钟 USDM close 平仓并收费，不拿 mark close 伪装成交。
- 每步奖励严格是 `(equity_after - equity_before) / initial_episode_equity`；账户权益按 mark-price 逐分钟更新，已包含费用、Funding、未实现/已实现盈亏。采集器再次核对奖励等于权益增量。
- 13 项 PPO/rollout/environment 合成检查通过，覆盖 round-trip fee、Funding 边界与符号、缺口遮罩、止损 gap-through、Train 边界、episode 终止平仓和真实环境到 rollout 的接口。随后真实环境首次运行于 version 75，确认数据准备成功并返回上述 656 个可用窗口，但 rollout 接口在输入张量化时失败。修正已同步至原 GPU notebook；本地测试因机器未安装 NumPy/PyTorch 未能复跑。官方额度查询：已用 1.92h / 剩余 28.08h（截至 2026-12-20）；version 75 未启动模型参数更新，也未写 checkpoint。

### 2026-12-20 version 75 失败审查与修正

- Kaggle CLI 状态为 `KernelWorkerStatus.ERROR`。日志栈指向 `LayaTrainEnv.reset → _observation → market_tensor`：旧代码把所有频率的特征窗口都要求为 60 tokens，但特征生成器实际输出 1m/15m/1h/4h 为 60/48/24/6。监督训练和旧 replay 都使用 60 长度的零张量，将已有 token 放在索引起始处、其余位置保持零并在 mask 中标记无效。
- 修正后的环境按相同布局将不同频率补齐到 60；同时拒绝特征与 mask 长度不一致、超长及非有限 token。version 76 的原始 Funding 时间审计发现了 28 个毫秒级偏移；version 77 验证归齐后无缺失结算。
- 原 notebook 内嵌的 12 个 Python 脚本与本地源逐文件一致，诊断 cell 编译成功；notebook metadata 仍是原私有 GPU kernel，输入数据集设置未变。当前本机缺少 NumPy/PyTorch，无法运行本地 Python 单测；Kaggle 远端诊断覆盖成功。version 77 期间额度由 28.08h 降至 27.93h；没有模型训练、优化器更新或 checkpoint 写入。
- 未定义交易所维持保证金率和强平价。环境限制名义杠杆并在权益不大于零时停止并报错，不伪造强平；此项仍需在正式训练前补齐/明确。该检查仅用随机初始化快照验证输入和账本，不是模型表现基线；PPO optimizer steps 为 0，监督训练和 checkpoint 写入关闭。

### 2026-12-20 version 76 真实 Train 诊断

- 原 Kaggle GPU notebook version 76 状态为 `COMPLETE`。实际市场输入与 version 75 相同：2,105 Train 特征、54,349 条 USDM 分钟、54,350 条 mark 分钟和 113 个 Funding 结算。多频率 padding 修正已生效。
- 真实 Funding 审计：Train 时段有 66 个预期 8h 结算时刻，原始数据包含 66 条；38 条时间戳完全相同，28 条比整点晚 1–7ms。严格整数时间键造成 28 个漏匹配，进而把 1,385 个包含这些时刻的窗口排除。数据中并非丢了 28 笔 Funding；这是 API 返回毫秒时间与模拟器边界比较的精度问题。
- 环境读取 Funding 时仅将距最近 8h 边界不超过 1,000ms 的事件归到该边界，保留原始时间供审计；超过容差的行仍不会被静默挪动。version 77 验证对齐后缺失 0 个预期结算、可用 2,041/2,042 个窗口（最后 1 个越界）。环境版本为 `laya-v1-train-ledger-2-funding-ms-alignment`。
- 128 个 Agent steps、114 个唯一市场时点、两个各 64 步 episode，14 次为不同 Agent 重叠时点；策略是随机初始化诊断快照，不构成效果基线。训练 cell 保持关闭，optimizer steps=0、checkpoint_written=false；官方额度仍已用 1.92h、剩余 28.08h。
- 执行规则日志确认手续费每边 10 bps、滑点每边 5 bps、100 bps 止损、2x 名义上限、UTC 日亏限制及不填充缺失价格。version 78 真实轨迹计数已汇总；isolated 强平价仍未定义，故不能开始正式 PPO。

### 2026-12-20 version 78 真实账本汇总

- Kaggle CLI 状态为 `COMPLETE`。依旧是同一原 GPU notebook、两个 Agent、每个 64 步；128 agent steps、128 个唯一市场决策时点。策略是固定种子随机初始化诊断快照，不是训练结果或基线。`optimizer_steps=0`、`checkpoint_written=false`。
- Funding 与窗口：预期 66 个结算时刻，原始 66 条；28 条原始 timestamp 比整点晚 1–7ms，最大 7ms，在 1,000ms 容差内对齐后缺失 0。2,041/2,042 个 Train 窗口可用，剩余 1 个越过 Train 边界。USDM 54,349 分钟、mark 54,350 分钟；没有缺价填充。
- 两 Agent 合计执行 128 步：LONG 31、SHORT 12、HOLD 43、CLOSE 42。入场费+滑点合计 0.01481289，退出费+滑点合计 0.0144736058，均以 episode 初始权益为 1 的账户权益单位计。Funding 现金流事件 2 次，净额 −0.0000016961。
- 100 bps 止损触发 1 次，gap-through 0 次。两个 episode 均以空仓结束，因此真实轨迹中终端强制平仓次数为 0；episode-end 关闭持仓的代码分支由合成确定性用例验证。缺价补填次数为 0。
- 本次 GPU quota：已用 2.09h、剩余 27.91h。以上是环境与账本验证，不代表策略收益；监督训练和参数训练仍未开始。正式训练仍需先确定 isolated maintenance margin/liquidation 规则。

### 2026-12-20 监督 checkpoint 只读结构审查

- Kaggle 官方 version 70 状态为 `COMPLETE`。EgoLite 输出页实际列出 `model.pt`（388.74 kB）及 `training-report.json`（145.36 kB）。日志包含 `action_decision_training_complete`，设备 Tesla T4，checkpoint 路径为 `/kaggle/working/laya-v1-basic-action-run/decision_head_value_ranked_all/model.pt`，参数量 93,834、best epoch 6。训练脚本以 `{"state_dict", "epoch", "parameter_count", "seed"}` 保存 checkpoint，并在同一运行中立即 `torch.load(..., weights_only=True)` 后 `load_state_dict` 成功；这是 checkpoint 写入和训练后重载的运行证据。
- 从 version 70 Notebook 取出的 `laya_v1_train_action_decision.py` 与当前本地源码逐字一致；当前 PPO loader 用同一个 `ActionDecisionNet` 严格加载 `state_dict`，再复制 Transformer 主干、决策头和值头，另加连续仓位头和动作条件 Critic。因此模型结构和 checkpoint schema 相容。
- Kaggle metadata 的 kernel source 只接收未带版本的 kernel slug，version 78 没有挂载 version 70 输出；它仍使用随机初始化诊断模型。本次未校验 checkpoint 二进制的实际 SHA，也未在 `load_supervised_init` 中对远端文件做实际加载。因此 PPO 的监督初始化尚未在 Kaggle 当前输入中实证；正式训练前仍须让原 GPU notebook 能只读访问 version 70 输出并打印文件 hash、epoch、参数量及 loader 成功结果，且不得覆盖原件。

### 2026-12-20 version 77 数据覆盖确认

- 原 GPU notebook version 77 为 `COMPLETE`。实际 Train 数据再次得到 2,105 个特征、54,349 条 USDM 分钟、54,350 条 mark 分钟和 113 个 Funding 结算。Funding 时间表审计记录 66/66 条原始事件；28 个原始时间偏移在 1–7ms，最大绝对偏差 7ms，按 1,000ms 边界容差归齐后缺失数为 0。
- 可用窗口从 version 76 的 656 增至 2,041/2,042，唯一排除原因是 1 个 episode 会越过 Train 特征边界。两个 Agent 各完成 64 步，共 128 agent steps 与 128 个唯一决策时点。预检确认没有补行情价格。
- 该版日志没有输出轨迹内的费用、实际 Funding 现金流、止损及终端平仓计数；这些计数已由 version 78 汇总，详见上方“version 78 真实账本汇总”。正式 PPO 仍受 isolated liquidation 规则未定义这一项阻塞。

### 2026-12-20 version 79 隔离强平账本复核

- 在原 GPU notebook 的环境脚本中实现 V1 逐仓保证金账本，最大名义杠杆仍为 2x。开仓将逐仓保证金从可用余额分离；平仓释放保证金并只结算一次净盈亏与成本，Funding 现金流保留在账户权益且参与强平余额判断。
- 由于 V1 没有指定交易所档位，环境使用明确标注的**固定 5% 维持保证金模拟假设**，不读取账户实时设置。按逐仓保证金、累计 Funding 和当前持仓解出触发价；以 mark-price 分钟 OHLC 判断是否越线，触发时按触发价或更差的 mark open 成交，并收取标准退出成本和一次性 100 bps 模拟附加成本。
- 在 Kaggle GPU notebook 运行 12 项环境测试全部通过，新增场景覆盖多空强平触发、mark-price 触发、账户权益拆账和 100 bps 附加成本只扣一次。真实 Train rollout 为 128 steps；该随机诊断样本未触发强平，实际强平成本为 0，因此强平结果由确定性场景测试验证。Funding 66/66 对齐、2,041/2,042 个窗口通过、无行情填补。
- version 79 为诊断任务，未加载 v70 checkpoint、未执行 PPO optimizer step、未写模型 checkpoint。GPU 配额由 27.85h 降至 27.76h。训练门仍关闭；下一项是只读挂载/加载 v70 监督模型。

### 2026-12-20 version 80–82 checkpoint 接入

- Kaggle kernel output source 未挂载旧 v70 的 `model.pt`；version 80 在 checkpoint 路径检查处停止。将唯一 388,736-byte 权重文件暂存后上传到 Kaggle 私有数据集 `minglinl99/laya-v1-supervised-checkpoint-v70`，CLI 确认文件存在；临时本地模型副本已删除。Notebook 固定引用该 checkpoint 数据集。
- version 81 已找到模型文件，但因诊断 cell 漏导入 `laya_v1_ppo` 而停止；修复导入后 version 82 完成。真实只读加载记录 epoch 6、93,834 参数、388,736 bytes，SHA-256 `a797e046ceb093d0d7c0c79ebb9e3f354618e4986282c13a26cc28775cd4136b`；`load_supervised_init` 严格结构加载通过，backbone 冻结。version 82 的 12 项环境测试全部通过，128 个 Agent steps，optimizer steps=0、checkpoint_written=false。
- version 82 保持只读诊断，没有 PPO 学习效果指标。GPU quota 剩余 27.55h（提交时）。下一项为实现并测试集中式 PPO Learner；不得把该诊断误报为训练轮次。

### 2026-12-20 version 83 PPO Learner 合成验证

- 新增 `laya_v1_learner.py`：只接收完整且 policy version/hash 一致的 Train rollout；按 episode 计算 GAE，使用下一步同策略采样动作的 Q 作为 bootstrap；首次更新前重算 old log-prob/Q，误差超过 `1e-4` 即停止。默认 4 epoch、64 mini-batch、Adam 3e-4、KL early stop；Transformer trunk 冻结。
- 新 checkpoint 保存包含模型、optimizer state、source checkpoint 元数据和 update report，并拒绝覆盖现存路径。新增合成测试覆盖 1 次更新、policy ratio/Q 重算、主干冻结、optimizer state 保存和覆盖拒绝。
- version 83 Kaggle GPU 共 19 项 Laya 测试通过，v70 只读加载成功，随后仍仅收集 128-step 真实 Train 轨迹；本次真实 market optimizer steps=0、没有新 PPO checkpoint、没有 OOS 结果。GPU quota 剩余 27.48h。
- 下一步是一轮限量 Train-only PPO pilot（两 Agent、64 steps、两 epoch、64 mini-batch），新 checkpoint 写入独立 `/kaggle/working/laya-v1-ppo-pilot-<run-id>/`。pilot 只验证真实 batch 更新与保存流程；不读取或调参 sealed-forward outcomes。之后再冻结新鲜成熟前向窗做一次性评估。

### 2026-12-20 version 84 Train-only PPO pilot

- v70 初始化 checkpoint epoch 6/93,834 参数；同一冻结策略快照由 2 个 Agent 各采 64 步，共 128 个 Train transitions 与 128 个唯一市场时点。19 项测试先通过，真实批次旧 log-prob 最大重算误差 `3.58e-7`、Q 最大误差 `3.54e-8`。
- GPU 上执行两 epoch、64 mini-batch，共 4 个 PPO optimizer steps。总 loss `-0.02552`、actor loss `-0.01898`、critic loss `0.002364`、entropy `0.7719`、approx KL `0.000639`、clip fraction `0`；policy hash 变化，确认参数更新发生。以上是优化器诊断，不是收益改善结果。
- 新 checkpoint `checkpoint.pt`（727,905 bytes）与 optimizer state 保存在 Kaggle `/kaggle/working/laya-v1-ppo-pilot-20261220T040319Z/`，由 v70 私有 checkpoint 初始化；原件未覆盖。当前未做 sealed-forward 评估、未据此调参。GPU quota 剩余 27.41h。
- 下一步冻结该文件并用非重叠 sealed-forward 窗口与 always-flat、v70 supervised deterministic baseline 做一次性对照。该评估只报告结果，不用来回头调整此 pilot。

### 2026-12-20 version 86 sealed-forward 对照

- 20 项 Laya 测试通过；CUDA preflight 通过，sealed-forward 完成一次性只读推理/账本回放，`optimizer_steps=0`。实际数据为 717 个特征记录、701 个完整一小时目标（16 条未知 Funding 遮罩）；选取 11 个非重叠 64-step episode，共 704 个模拟决策步骤。
- Always-flat 平均 episode 净收益 0 bps。v70 平均 -45.34 bps、中位数 -10.13 bps、正收益 episode 9.1%、最大 episode 回撤 2.35%；v84 PPO pilot 平均 -18.03 bps、中位数 -0.12 bps、正收益 episode 18.2%、最大 episode 回撤 1.08%。PPO 比 v70 少亏，但没有胜过空仓。PPO 在这些 episode 中 26 次开仓全为 SHORT，LONG 为 0。
- 这是已查看过的前向窗口，之后不能继续用于 checkpoint/超参选择。它不构成新一轮的 OOS。

### 2026-12-20 version 88 Train-only 动作偏差诊断

- Tesla T4/CUDA；不读取 sealed-forward，不更新权重。Train split 有 2,105 个决策时点、20,132 个状态行。
- 空仓规则目标动作：HOLD 1,098、LONG 443、SHORT 564。v70 与 v84 PPO pilot 的 deterministic legal argmax 均没有预测 LONG；两者分别预测 HOLD/SHORT 1,924/181 与 1,876/229。训练空仓目标准确率分别为 52.83% 与 52.97%，都接近 HOLD 多数类比例。
- 31 个共享监督权重张量完全未变；48 个可比 PPO 模型张量中有 17 个相对 v70 初始化发生变化，最大绝对差 3.685。可确认 PPO 新头曾更新，但它仍没有学会在训练集最高分选择 LONG。样本计数上 LONG 并未缺失；根因尚不能仅凭这些计数判定。

### 2026-12-20 version 89 Train-only PPO 更新

- 从 v84 pilot checkpoint 初始化，使用 8 个新 seed，各采 64 steps；得到 512 条 fresh on-policy transitions，包含 500 个唯一市场决策时点（12 次跨 Agent 重复时点不计为新市场样本）。Learner 只读 Train split，设备 Tesla T4，无 CPU 回退。
- 4 epoch、64 mini-batch、Adam 3e-4；完成 32 个 optimizer steps，近似 KL 0.0191，clip fraction 0.3125，策略哈希变化。初始 log-prob/Q 重算误差分别为 `9.54e-7` 与 `5.22e-8`。检查点与 optimizer state 位于 Kaggle `/kaggle/working/laya-v1-ppo-train-round-20261220T044655Z/`，未覆盖旧 checkpoint。
- 本轮没有读取 sealed-forward outcomes，也没有新收益指标。不得把训练损失或策略参数变化表述为收益改善。GPU quota 查询为 2.95h 已用、27.05h 剩余。

### 2026-12-20 version 90 reward-driven PPO

- Updated the shared PPO implementation so a supervised checkpoint supplies only `market_projection`, `frequency_embedding`, `encoder`, and `state_projection`. New action, continuous size, and action-conditioned Q heads use reproducible seed 20261220. Neither supervised decision head nor four-slot rule-value head is copied into PPO.
- Rule-generated labels were counted for diagnosis only: 20,132 Train state rows over 2,105 decision times; flat targets HOLD 1,098, LONG 443, SHORT 564. The PPO learner did not read these labels for loss calculation.
- Tesla T4 collected 8 same-snapshot Train trajectories of 64 steps: 512 transitions and 500 unique market decision times. Sampled/executed actions were LONG 77, SHORT 78, HOLD 213, CLOSE 144. The 8 pre-update exploration episodes all had negative net rewards; mean was -140.88 bps. This describes the exploratory batch, not a post-update strategy score.
- PPO completed 32 optimizer steps over 4 epochs; ratio/Q consistency errors were `7.15e-7` and `8.94e-8`, and the policy hash changed. The new checkpoint plus optimizer state are in Kaggle `/kaggle/working/laya-v1-ppo-reward-driven-20261220T051731Z/` (522,113 bytes). Only the sealed representation was loaded; `sealed_forward_read=false`, `rule_labels_used_for_ppo_loss=false`.
- No new forward result exists. The old version 86 sealed split is not reused. GPU quota after this run: 3.03h used, 26.97h remaining.

### 2026-12-20 version 91 post-update action distribution

- Replayed the fixed-seed version 90 Train-only run and compared the resulting checkpoint on the same 2,105 flat Train states as v70. The checkpoint SHA matched version 90 exactly (`7b319100ee979f6d25f39a2d172c6a49604b7fefefa971b3425d4140d8e67d35`), so this diagnoses the same updated policy.
- v70 deterministic argmax: HOLD 1,924 (91.4%), SHORT 181 (8.6%), LONG 0. Reward-driven PPO: LONG 1,798 (85.4%), HOLD 157 (7.5%), SHORT 150 (7.1%). Mean probabilities were PPO LONG 46.24%, HOLD 26.64%, SHORT 27.12%; v70 LONG 17.56%, HOLD 57.03%, SHORT 25.41%.
- HOLD dominance is reduced on Train states, with a strong LONG skew replacing it. This is only an in-sample action-distribution change; no OOS return or post-update strategy improvement was measured.
- GPU quota after version 91: 3.10h used, 26.90h remaining.


### 2026-12-20 version 92 complete trajectory archive

- Before updating the learner, the notebook wrote every transition from the current frozen policy version to Kaggle `/kaggle/working/laya-v1-reward-driven-20261220T053906Z/rollout/`: `trajectories.jsonl` plus a policy/environment/unique-time `manifest.json`. The batch has 8 complete agent episodes, 512 transitions and 500 unique market decision times; repeated observations remain tagged by agent and do not count as extra market samples.
- All eight negative-return episodes were retained. The learner used this one fresh policy batch only, ran 32 optimizer steps, and saved the checkpoint beside the archive. The output report records action proposals/executions and per-episode rewards. No sealed-forward rows were read.
- This is a per-run immutable Kaggle artifact, not yet a merged cross-round Kaggle Dataset. GPU quota after the run: 3.17h used, 26.83h remaining.

## 文档审查结果

- 当前路线：本文件与 [迭代路线图](laya-iterative-tuning-roadmap.md)。旧的“三头 + 联合策略层”稿件 [V1 头部方案](laya-v1-action-and-position-head-plan-2026-12-19.md) 作为上一轮设计记录保留，由 PPO Actor-Critic 方案取代。
- `laya-kaggle-shell-workflow.md` 仍描述旧 RLCD/soft-ce 递归微调和 feedback 流程，不能用于新 PPO；仅保留为旧流程操作记录。
- V1 训练、回放、标签、数据覆盖和 head 冲突报告均为历史证据；其中旧“下一步”文字不再是当前待办。源数据 backfill/coverage 报告只记录当时检查结果，仍须按实际 Kaggle input version 解释。
- `offline_rl/README.md` 与 `src/td_market_data_rl` 描述另一套三动作 REINFORCE 工具，不是本 Laya PPO 的实现。没有发现任何本地模型 checkpoint 文件；Kaggle checkpoint 留在远端，本阶段未下载或改写。


### 2026-12-20 version 95 continued multi-agent PPO

- 修复了 checkpoint/轨迹输入路径：Kaggle 不会将 notebook 上一版自己的输出挂载为输入；version 95 从私有数据集 `minglinl99/laya-v1-ppo-trajectory-history` 读取 version 92 checkpoint（SHA-256 `38144cc66471d6f97ba451f14e4ba6c094f8aaca7263c55ddb627df3db0e18a6`）与历史轨迹。Kaggle CLI 显示 version 95 `COMPLETE`；设备 Tesla T4，Learner 为 CUDA。
- 32 个 Agent 使用同一策略快照，各跑 64 步：2,048 transitions、1,223 个唯一市场决策时点，825 次跨 Agent 重复观测不能视为新增市场样本。八条旧轨迹只作历史归档，不进入本轮 PPO batch。
- 4 epochs、64 minibatch，完成 128 个 optimizer steps。旧 log-prob/Q 重算最大误差分别为 `9.54e-7` 与 `1.34e-7`；策略哈希发生变化。所有 32 条本轮探索 episode 的回报都为负。动作采样为 LONG 424、SHORT 243、HOLD 806、CLOSE 575；这是更新前 rollout 分布，不是更新后策略收益。
- 更新后在相同 2,105 个 Train 空仓状态上的 argmax 为 LONG 1,833、HOLD 269、SHORT 3，均值概率 LONG 45.53%、SHORT 29.84%、HOLD 24.64%。强 LONG 偏向仍在；本轮未读 sealed-forward，也未测 OOS 收益，不能判为策略改善。
- Kaggle `/kaggle/working/laya-v1-reward-driven-20261220T061432Z/` 保存了 checkpoint、run report、rollout manifest 和完整轨迹。跨轮历史为 40 个 episode；私有数据集 version 2 已追加 version 95 每轮档案（完整含 32 条轨迹与 checkpoint）。GPU quota 完成后为 3.39h 已用、26.61h 剩余。


### 2026-12-20 version 98 PPO 根因诊断（只读，无权重更新）

- Kaggle `version 98` 只读取私有历史数据集中 v92 与 v95 两批 Train rollout；未采新轨迹、未运行 optimizer，也未读取 sealed-forward。
- **负回报主要来自成本。**v92 的 8 条探索轨迹均为负，平均 `-140.88 bps/episode`；总净回报 `-1,127.07 bps`，费用/滑点 `-1,178.29 bps`，扣成本和 Funding 前价格损益 `+50.53 bps`，Funding `+0.69 bps`。本批有 155 次开仓、144 次模型平仓、7 次止损。随机探索的价格收益基本被频繁换手成本吃掉。
- v95 的 32 条探索轨迹也全为负，平均 `-173.81 bps/episode`；总净回报 `-5,561.80 bps`，费用/滑点 `-4,979.25 bps`，扣成本和 Funding 前价格损益 `-580.30 bps`，Funding `-2.26 bps`。有 628 次开仓、575 次模型平仓、35 次止损。回报是采样 rollout 的 pre-update 结果，不是更新后策略表现。
- **LONG 偏向在 v92 首次 PPO 更新中形成。**v92 batch 的采样 LONG/SHORT 各 77/78 次、覆盖 500 个唯一市场时点；按当前 GAE 计算，LONG 平均标准化优势 `+0.462`、正优势比例 72.7%，SHORT 为 `-0.775`、正优势比例 16.7%。虽然两者的原始平均 GAE 优势都为负，LONG 仍明显“少差于 batch 平均”，PPO 因此提升 LONG 概率；更新后 2,105 个 Train 空仓状态中 1,798 个 argmax 为 LONG。v95 rollout 的 flat-state LONG 平均标准化优势 `-0.126`，SHORT `+0.046`，但模型已继承 v92 的强 LONG 偏向，更新后 LONG argmax 仍有 1,833/2,105。
- **确认一个 GAE 实现缺陷。**`laya_v1_learner.py` 把 action-conditioned `Q(s,a,size)` 当成 GAE 的状态价值 `V(s)`：用 `r + gamma*Q(s',a',z') - Q(s,a,z)` 构造 TD residual。标准 GAE 的 baseline 应是与当前动作无关的 `V(s)`；action-conditioned Q 不能直接代替它。v92 Q 均值约 `+1,686 bps`，同批实际 return-to-go 均值约 `-73 bps`，平均高估约 `1,759 bps`；v95 仍高估约 `1,266 bps`。未校准 Q 进入优势估计，为首轮动作更新提供了很差的基线。
- **修正方向：**增加独立 `V(s)` baseline，使用它计算 GAE 和 Actor advantage；保留 `Q(s,a,size)` 作为平级 Critic 输出，用实际 on-policy return 单独训练/诊断。旧 v92/v95 Actor checkpoint 留作对照，不作为修正后的主策略初始化。先用 Train-only 新 batch 比较 advantage、Critic 校准和动作分布；前向评估等根因修复并冻结后再做。
- version 98 是诊断任务。Kaggle 状态 `COMPLETE`；quota 为 3.61h 已用、26.39h 剩余。


### PPO GAE baseline 修正与 version 99 训练计划

- `laya_v1_ppo.py` 新增独立 `state_value(hidden)=V(s)`，并与 action-conditioned `critic_q(hidden,a,z)=Q(s,a,z)` 分离。Rollout 同时记录 old V 和 old Q；Learner 用 V(s) 及 V(s') 计算 GAE，不再以采样动作 Q 作为状态 baseline。
- Q 与 V 都用本轮 GAE return target 单独拟合，Actor 使用 V-based normalized advantage。策略损失、Q loss、V loss、entropy 单独报告。
- 由于新 checkpoint schema 多出 V 头，version 99 从 v70 只读复制的 Transformer 表征初始化全新 Actor/仓位/Q/V 头与 Adam 状态，不加载 v92/v95 PPO 权重或 optimizer state。旧 checkpoint 和所有轨迹继续归档作历史对照。
- 受控 batch 仍为 32 agents × 64 steps；每轮用完后存档，不把旧轨迹混入 PPO batch。先检查本轮 advantage 方向、Q/V 对回报误差和 Train 动作分布。该轮不读取 sealed-forward，不能据训练分布宣称收益改善。


### 2026-12-20 version 99 corrected GAE baseline Train update

- 原 GPU notebook version 99 在 Tesla T4/CUDA 完成修正后 PPO 更新。只用 v70 的冻结 Transformer 表征，Actor、size、Q(s,a,z)、V(s) 和 Adam 从新 seed 20261322 初始化；未读取 v92/v95 PPO weights/optimizer，未读取 sealed-forward。
- 同一策略快照采集 32 条新轨迹、2,048 transitions、1,308 个唯一 Train 市场时点；740 次跨 Agent 重复观测不作新市场样本。Learner 对本轮 batch 跑 4 epochs、128 optimizer steps。旧 log-prob/Q/V 重算误差分别 `9.54e-7`、`2.16e-7`、`1.19e-7`；参数哈希改变。
- 采样动作 LONG 319、SHORT 379、HOLD 746、CLOSE 604；32 条 episode 回报仍全负。更新后在 2,105 个 Train 空仓状态 argmax 为 HOLD 1,461、LONG 400、SHORT 244；平均概率分别 HOLD 36.68%、LONG 31.84%、SHORT 31.48%。相比 v95 的 1,833 LONG、269 HOLD、3 SHORT，分布不再塌到 LONG；但因为 v99 同时重置了所有 PPO 头，这个变化不能单独归因于 V baseline 修正，且不代表策略盈利改善。
- version 99 checkpoint 与 run report 已存入私有 Kaggle dataset `minglinl99/laya-v1-ppo-corrected-v99-checkpoint`。完整 rollout 轨迹保留于 Kaggle notebook version 99 output；未把 32 条新轨迹上传到跨版本 trajectory-history dataset。下一版本地 notebook 已配置从 corrected v99 checkpoint 与 optimizer state 续训。
- version 99 后 GPU quota 查询仍显示 3.68h 已用、26.32h 剩余（CLI 计量粒度未增加可见值）。无新前向集收益指标。
