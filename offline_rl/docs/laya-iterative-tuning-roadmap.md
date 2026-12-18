# Laya Kaggle 微调：代码与运行路线

本页按当前仓库实现描述 GPU 微调路径。实时 kernel 状态和额度会变化；每次启动前都必须查询 Kaggle CLI，不要把文档里的历史额度或运行状态当作实时值。原始 capture、准备数据、checkpoint、预测和完整运行报告保留在 Kaggle。

## 当前状态（Kaggle 核实于 2026-12-18）

- `gpu-recursive-round-v70` 已在固定 GPU notebook `minglinl99/laya-gpu-finetune` version 45 完成。Kaggle 输出报告 Tesla T4/CUDA；冻结 encoder 0.044292 GPU 小时、解冻 encoder 0.065366 小时，合计 0.109658 小时。2026-12-12 查询时官方 CLI 显示已用 0.64h、剩余 29.36/30h，额度于 2026-12-12 00:00 UTC 刷新；这是历史记录，不代表当前额度。该轮网页 Active Events 已清空，kernel status 为 COMPLETE。
- 本轮从原始 `convaiinnovations/laya` 基座出发，使用体验集 version 81 的成熟历史训练视图：1,846 条规范成熟样本，固定历史留出 370 条。可训练段 1,476 条，类别 flat/long/short = 1,107/176/193；为平衡训练而下采样至 721 条（352/176/193），各支再拆成 649 条训练和 72 条校准。留出类别为 225/56/89。
- **解冻 encoder 没有带来交易改善，只把全 short 塌缩变成全 flat。**同一 370 条上，未微调基线与冻结分支均预测全 short，净 PnL 均为 -8,581.97 bps（成本 11,100 bps）；解冻分支预测全 flat，0 笔交易、净 PnL 0，与 always-flat 基线相同。always-flat 与解冻分支 accuracy 均为 0.6081，但 balanced accuracy 都只有 0.3333、macro-F1 都为 0.2521；这只是留出集 flat 占多数，不能算模型学会决策。
- 该 370 条全部是回顾性历史留出，`fresh_future_evaluation_rows=0`；此前的 8 条真正前向样本已经包含其中，不能再次计入。此轮可用于发现“冻结保持 short、解冻转为 flat”，不能证明前向效果。
- 结果已记入 Kaggle 累计体验集 version 82（Ready，备注 `Add verified GPU model evaluation gpu-recursive-round-v70`）。v70 为 370 条既有决策补记了模型评估，新增决策行数为 0；累计仍为 2,707 条（2,692 有效、15 无效）。规范训练视图仍为 1,846 条，flat/long/short = 1,332/232/282。
- **全 flat 不是 abstain/answer 解码另行改写。**Kaggle CPU 诊断 notebook version 4 在 v70 的 370 行逐条核对 action 与概率 argmax，两支均 370/370 一致。冻结支全 short，平均概率 flat/long/short = 0.318378/0.314141/0.367478；解冻支全 flat，平均概率 = 0.474743/0.247275/0.277982。两支 action 全部不同，逐行平均概率绝对差为 0.10424234；但按实际 flat/long/short 标签分组后，各支平均概率仍然接近。训练报告里的 abstention threshold 1.0 不是全 flat 的直接原因；更符合证据的描述是模型整体预测偏置从 short 转向 flat，尚未显示稳定的标签区分。
- **最新 GPU 轮 v71 没有改善交易决策。**固定 GPU notebook version 46 在 Tesla T4/CUDA 上完成 RLCD 与 soft-ce 两个冻结 encoder 分支，分别用时 0.095249h 和 0.096131h，合计 0.191380h。两支在 953 行冻结评估上的动作完全相同，均全 short；新鲜 583 行准确率 0.1441、balanced accuracy 0.3333、macro-F1 0.0840、费用后净 PnL -16,884.413 bps，与未微调基线相同。always-flat 基线该新鲜窗口净 PnL 为 0。370 行回顾性历史留出费用后净 PnL -8,581.970 bps；不能与新鲜前向指标混为一谈。交叉熵、Brier 和 ECE 有下降，但类别决策没有变化，不能算交易改善。
- **V1 Spot 与缺口遮罩已在 Kaggle notebook version 14 完成（2026-12-18，CPU-only）。**全量检查 Spot 两个数据集的 878 个归档，共 58,812 条记录、0 个解析错误、0 条市场帧；只有 878 条 capture_started、878 条 capture_stopped 和 57,056 条 session_disconnected。断连原因是 HTTP 451 共 57,030 次、opening-handshake timeout 24 次、DNS 错误 2 次。Spot 没有可解析行情，已将 Spot 输入全体遮罩；不从控制日志补造价格。USDM 1m 有 53,224 条唯一 bar，0 个解析错误/冲突/精确重复。记录到 93 段内部缺口，合计 1,126 分钟，最大连续缺口 960 分钟；不填充或插值缺口，要求完整连续输入的 15m/1h/4h 聚合才保留，85/79/65 个不完整周期分别遮罩。得到 3,474 个 15m 决策、813 个 1h、160 个 4h。逐决策点的 1m/15m/1h/4h可用掩码中，2,310 个点四频率端点齐全，1,164 个点被输入缺口遮罩；未来 1h 窗口有 3,193 个完整、281 个被标签缺口遮罩；合并两类掩码后暂有 2,093 个候选点，训练/验证/封存时间段分别 1,275/442/376。这里尚未应用完整序列回看窗口（长度未冻结），因此 2,093 不是最终训练样本数；封存段只统计结构可用数，没有评估收益或标签指标。掩码和区间审计保存在 Kaggle `/kaggle/working/laya-v1-decision-gap-mask.jsonl` 与 `laya-v1-spot-gap-mask-audit.json`。CPU 扫描未消耗 GPU 额度，官方 quota 仍为 2.60h 已用、27.40h 剩余。未生成监督目标、确定性回放或训练策略。
- **可复用 V1 增量处理模块已在现有 Kaggle notebook version 17 首次跑通（CPU-only）。**处理 1,786 个归档：908 个 USDM、878 个 Spot；USDM 生成 53,224 个 bar，无解析错误、冲突或重复；Spot 仍为 57,056 条断连控制事件、0 条行情帧。候选窗口回看 1m/15m/1h/4h = 60/48/24/6 根、每频率至少 50% token 有效，生成训练/验证/封存特征窗 1,284/548/232 条。这是输入窗口和 1h 时间窗结构合格数，不含 action-value 标签；回看长度与有效率仍是候选配置。SQLite 缓存、逐决策 attention mask、特征 JSONL 和训练窗 scaler 留在 Kaggle `/kaggle/working`。之前 75% 门槛下无训练窗口；封存段只统计结构数，未读标签或评估效果。CPU 运行未消耗 GPU 额度，官方 quota 仍为 2.60h 已用、27.40h 剩余。
- **V1 notebook version 18 已保存为可复用分段流程，未运行。**仍在 `minglinl99/laya-market-action-transformer-v1`，将挂载清点之后的模块准备/缓存恢复、Spot 与 USDM 增量解析、特征与缺口 mask、结果摘要拆成独立 cell。后续同步数据后只解析新增或变化归档，再从累计 SQLite bar 缓存重建窗口。使用 Kaggle CLI `kernels push --no-run` 保存，因此这次没有重扫数据、没有消耗 GPU 额度、没有生成标签或启动训练。
- **V1 notebook version 19 加入已结算 Funding 抽取 cell，仍未运行。**新增解析器只接受原始 API 响应 SHA-256、响应内容和记录数一致的结算行；相同结算合并，冲突时点遮罩，缺失 mark price 报告但不推算。两项合成归档测试通过，notebook 全部代码 cell 编译通过。Kaggle 实际 Funding 覆盖数尚未读取；仍未生成 action-value 标签或启动训练。使用 `--no-run` 保存，没有重扫行情数据。
- **Funding 实际核对发现输入源没有成功 API 页。**V1 notebook version 21 扫描 888 个 finalized-funding 归档、217,518 条记录，发现 107,427 个 `funding_api_error` 与 107,427 个 `gap_detected`，但没有任何 `funding_api_page`，可用结算行数为 0。version 22 抽查一条旧错误记录为 HTTP 451；该批旧归档缺结构化错误类别，所以没有证据说所有错误状态都相同。Funding 覆盖为空，不得把缺失 Funding 当作零成本或生成完整成本后价值标签。version 21/22 是只读 Funding 核对，没有解析行情或训练。
- **完整 V1 数据流程已恢复到同一 notebook version 24。**Funding-only 核对用过的临时 cell 已替换回挂载清点、增量 Spot/USDM、缺口与特征、Funding 抽取、摘要等完整步骤。version 24 使用 `--no-run` 保存，没有重新扫描或启动训练。
- V1 当前沿用私有数据快照 `minglinl99/td-market-vps-captures` 与 `minglinl99/td-market-vps-captures-increment-20261120`；最后核对的 increment manifest 含 542 个新增 capture ID、2,779 个闭合归档新增或核验、5 个未闭合延期、0 个无效项、2,877 条 remote loss records。此后没有重跑 Relay 同步；Kaggle V1 version 14 已在该挂载快照内完成 USDM/Spot 审计与缺口掩码。
- 每 15m 重评，预测固定未来 1h 成本后价值；1h 仅为价值目标，不强平。四头为 LONG/SHORT/HOLD/CLOSE；状态和持仓成本、持仓时间、累计 Funding 入模；反手先 CLOSE，再下一决策开反向，V1 不加仓。回撤按账户权益高水位计算，权益含已实现/未实现盈亏、手续费和 Funding：DD 0–5% 用 100% 风险预算、5–10% 用 75%、10–15% 用 50%，DD≥15% 停止新开仓。单笔风险 0.5%，固定 2x 逐仓、名义敞口≤权益 2 倍；仓位按风险预算和止损距离由独立控制器计算。保留先前规定的日内亏损 2% 停止新开仓。主训练目标为 1h 成本后累计净收益，累计到平仓收益为辅助目标；V1 先确定性回放。连续目标仓位头放到 V2，多期限、动态风险预算和随机化执行优化放到后续。训练/验证/封存前向按时间 60/20/20；所有升级须通过独立封存前向评估。原 `minglinl99/laya-gpu-finetune` 留在原处、不冻结、不改动；新线不读取 v71/旧递归 checkpoint。写回放前还需落实止损距离算法、日内亏损计量和重置时点，以及四频率特征回看长度。
- v71 的成熟 outcome 与模型预测已发布回 Kaggle 累计体验集；数据集 Ready，CLI 显示于 2026-12-16 07:30:18 UTC 更新。累计 3,660 条（3,645 有效、15 无效），为下一轮生成 1,943 条训练和 486 条留出。Kaggle CLI 未返回当前版本号，因此不推定版本号。训练时额度由已用 2.04h 增至 2.28h，当前剩余 27.72/30h（刷新时间 2026-12-19 00:00 UTC）。
- 2026-12-16 核对固定 Relay notebook `minglinl99/laya-kaggle-relay-increment-sync-main` version 35：Kaggle 状态 `COMPLETE`，日志 `state=published`，数据集状态 `ready`。本次发布 2,237 个已闭合归档（新增或核验）、新增 789 个 capture ID；累计索引 4,161 个 ID，2,237 条闭合、5 条未闭合延期，0 个无效 manifest 项；保留 2,877 条 remote loss records，不补造缺失数据。同步输入 10,361,666,404 字节，manifest SHA-256 `8a0e1485299ac1155c5e99576df98ad7fb5d3b97bdff347aa2771bac444bd037`。Kaggle `datasets list --mine` 确认数据集于 2026-12-15 10:16:57 UTC 更新且状态 Ready；上一版已核实为 version 77，本次 CLI 未返回具体版本号，因此不推定版本号。失败根因是完整性检查曾要求未闭合 capture 也必须有归档；修复后本次同步通过。没有启动 CPU/GPU 模型微调。
- 2026-12-16 固定 CPU 数据准备项目 `minglinl99/laya-cpu-data-preparation` version 34 完成（`gpu_enabled=false`，仅数据处理）。基于最新 Relay 输入生成 1,202 条训练行（flat/long/short = 777/213/212）和 583 条新鲜候选评估行（428/71/84）。评估与累计历史时间戳重叠 0，15 分钟 embargo 排除 0；训练与评估间隔 30 分钟。成熟累计历史规范视图为 1,846 条。评估标签偏向 flat（73.4%）。随后 GPU version 46 已完成微调，统计见上。

## 历史运行记录

下方逐轮记录保留当时的状态与诊断；若与本节当前状态不同，以本节和 Kaggle 实时 CLI 为准。

## 历史运行记录

下方的逐轮记录保留当时的状态与诊断；若与本节当前状态不同，以本节和 Kaggle 实时 CLI 为准。

## 恢复计划

已确认 v66 的实际 GPU 输入代码存在上下文读取缺陷：Kaggle notebook version 37 直接取嵌套 `source_record`，没有采用后来在 v71 发布的规范训练视图。v70 中 934 条上下文不一致与该代码路径相符，因此这是一个真实的数据入口问题；由于 v66 日志没有留下逐行训练时间戳，受影响训练样本的精确数量及其对指标的影响仍未知。另一个已确认限制是 v66 只有 20 条留出，无法提供稳定效果结论。v66 日志确认 CUDA/T4 实际运行；冻结 encoder 分支与未微调基线同为全预测 `short`、费用后净 PnL +12.13 bps，解冻分支全预测 `flat`、净 PnL 0。更早的 v57–v61 留出多为 2–24 条，v62 的 355 条留出上三个分支费用后 PnL 都为负。

1. **先修训练输入入口，再谈模型结构。**仓库训练入口已经改为优先读 paper-trade v71 的规范训练视图；CPU version 26 先验证 v71 行数、context reconciliation 和新鲜时间切分。后续原 GPU notebook 只在真正满足训练条件时更新，日志必须显示规范视图来源、样本数和标签分布；目前尚未用 GPU 运行验证此修复。
2. **先确保评估数据能回答问题。**按时间切分并留 embargo。在当前 1,838 条规范历史中留出最新约 20% 作为本轮历史回测，可用于扩大 always-flat、未微调与微调的同切分对照；必须标明它可能在早期轮次出现过。真正全新的 Relay 留出仍只有 8 条，后续新鲜验证要继续单独累计，不与历史回测合并解释。指标包括逐类预测、交易数、费用后 PnL 和校准。
3. **再做单因素 GPU 对照。**数据入口与基线可复现后，从原 GPU notebook 跑受控 GPU 对照；训练段标签失衡已按确定性下采样缓和，留出分布保持原样。记录 CUDA/实际 GPU 小时、训练行数、校准行数、采样前后类别计数及预测分布。若训练后仍退化成单一类别，先查训练目标和校准，不叠加循环深度或解冻变量。
4. **策略门槛只在训练/校准集确定。**留出只做一次冻结评估；负的费用后 PnL 不升级为策略。成熟真实 outcome 仍可追加到累计数据集，但不能把模型预测当真值。
5. **当前继续条件。**每日最多同步一次并准备一次；只有新 capture 带来足够的新鲜时间窗才安排 GPU 对照。Relay 没新增 ID 或留出仍过小时，停止该批次并等待，不重复同步、不重复准备、不做 CPU 模型微调。

## 循环深度实验（已完成首次 GPU 对照）

Laya 使用 28 层 ModernBERT encoder。训练入口由 `laya.train.finetune()` 内部创建模型，因此普通训练参数无法直接改变 encoder 深度。当前代码新增可选 `--recurrent-depth 2`：保留原来的 28 个参数块，并让每个块在一次前向计算中连续执行两次，共享同一组权重；它不增加参数量，但大约增加一倍 encoder 计算。默认值仍为 1，旧训练路径不变。

使用既有 GPU 项目做配对对照时，可给 shell `train` 命令添加 `--recurrent-depth-ablation`。首次实验是 `gpu-recursive-round-v62`：在同一训练/留出切分上执行 RLCD depth 1、soft-ce depth 1 和 soft-ce depth 2。depth 2 的分类指标较高，但费用后 PnL 仍为负；现有结果不足以支持“循环让交易决策更准确”的结论，后续只在有新鲜留出时继续配对比较。

## 历史进度（截至 2026-11-23 17:52 UTC）

- Relay 同步沿用 `minglinl99/laya-kaggle-relay-increment-sync-main` version 15 完成，累计数据集发布为 increment version 64（Ready）：新增 4 个 capture ID，累计 618 个归档、923,031,393 输入字节，0 个无效项、0 个 remote loss record；manifest SHA-256 `064770acd1c970e18d06c380b7c85fb9ac45aa64063416f761260137a8ef065a`。原有 CPU 数据准备项目 version 13 已完成并留在 Kaggle，895 条训练、239 条候选评估；日志明确 `trained: false`，只是数据准备。
- 同一 GPU notebook 上的 version 24 最终变为 `CANCEL_ACKNOWLEDGED`，没有训练日志；官方 GPU 已用 13.31h，剩余 16.69h。网页显示旧 Draft Session 为 off。之后在 Kaggle 网页重新打开固定 notebook 的 Interactive Session，网页明确显示 `Interactive Session: Running (just now)`、Active Events 有 1 个交互 session；Draft Session 仍显示 off。随后在同一个 notebook slug 推送 version 25，输入 paper-trade v64、Relay increment v64、CPU preparation v13，请求 T4 ×2、计划 3 GPU 小时。
- 2026-11-23 17:23 UTC，version 25 在 Kaggle CLI 与 EgoLite Active Events 中仍为 `QUEUED`（网页约 3 分钟）；独立 Interactive Session 显示 Running，GPU notebook 的 Draft Session 显示 off。GPU 日志尚无输出，未确认 CUDA 分配或微调开始；最新额度为已用 13.31h、剩余 16.69h/30h。只监控 version 25，不重复提交；排队任务与交互 session 是两个独立事件，不把交互 session 的 Running 当作微调开始。
- 2026-11-23 17:34 UTC 网页 Session Metrics 曾显示 `GPU T4 x2 On`，但这只是 UI 指标，不能证明 Python 进程拿到设备；随后在该 session 的 Console 看到 `torch 2.11.0+cpu`, `torch.cuda.is_available() == False`, device count 0，`/dev/nvidia0` 不存在且未找到 CUDA driver library。环境 cell 因 `CUDA requested ... but Kaggle did not allocate it` 失败，未进入数据准备或微调。旧交互 session 已停止；重开的 T4×2 交互队列请求也已取消以避免与 version 25 重复竞争。version 25 仍保留并排队，CLI 日志尚无输出；2026-11-23 17:52 UTC 官方额度仍为已用 13.31h、剩余 16.69h/30h。后续以 Python CUDA 设备证据和 batch run 日志为准，不依据 UI 标签，也不回退 CPU。

- 递归轮次 `gpu-recursive-round-v61` 已在固定 GPU notebook `minglinl99/laya-gpu-finetune` version 23 完成；网页 Active Events 显示 T4 ×2 成功，Kaggle 日志记录 Tesla T4/CUDA、1,131 条训练数据和 2 条冻结留出。RLCD 与 soft-ce 分支分别消耗 0.025144h、0.022553h GPU 时间（合计 0.047697h）；两支 accuracy、macro-F1 均为 0，费用后净 PnL 均为 -27.612 bps。2 条留出不足以判断模型改善。
- `gpu-recursive-round-v61` 的成熟真实 outcome 和对应逐样本预测已由现有 feedback kernel v21 追加至 paper-trade dataset version 64（Ready），累计 1,246 条记录；版本说明为 `Add verified GPU model evaluation gpu-recursive-round-v61`。Relay increment dataset version 63（Ready）含 614 个归档、916,365,476 输入字节，最近一次同步新增/验证 3 个 capture ID，0 个无效项、0 个 remote loss record；manifest SHA-256 `074e63934704613dc7516f791ee228b43454c2f7811b3eb179af51152f113183`。Kaggle CPU 数据准备 version 12 生成 895 条训练和 237 条候选评估行（仅数据准备，未进行 CPU 微调）。
- 2026-11-23 13:18 UTC 官方 Kaggle CLI 额度为已用 10.63h、剩余 19.37h/30h，刷新时间 2026-11-28 00:00 UTC。EgoLite 对固定 GPU notebook 的观察显示 Draft Session 为 Running，页面控制台有草稿自动保存 sequence 冲突；Active Events 的 GPU v23 和反馈 v21 均为 Successful。该保存冲突不是训练失败证据，避免在网页草稿未能保存时覆盖用户正在用的 notebook。
- 当前最新训练仅有 2 条冻结留出，v61 的留出也已反馈进累计训练数据；没有确认到 v61 之后的新 Relay capture 或新鲜时间窗。因此暂不重复旧评估或启动无有效留出的下一轮。下一步检查固定 Relay 同步项目是否出现新 capture；若有，复用 CPU 准备项目缓存并在现有 GPU notebook 上准备新时间切分。提交前若 GPU 显示 `QUEUED`，先用 EgoLite 检查 Kaggle 网页 Draft Session 和 Active Events；不要仅依据 `QUEUED` 判断失败。

- 递归轮次 `gpu-recursive-round-v56` 已在固定 GPU notebook `minglinl99/laya-gpu-finetune` version 16 完成。输入为 paper-trade version 58 和 Relay increment version 57；训练 1,097 行、冻结留出 24 行。Kaggle 日志确认 Tesla T4/CUDA：RLCD 0.023955 GPU 小时，soft-ce 0.021232 小时。两支 accuracy 0.1667、balanced accuracy 0.3333、macro-F1 0.0952，费用后净 PnL 均为 -818.608 bps；相比 v55 的 -255.636 bps 更差，不能认为策略改善。
- 递归轮次 `gpu-recursive-round-v57` 已复用固定 GPU notebook 的交互 Draft Session 完成；网页显示 Draft Session 为 Running、GPU T4 ×2。摘要与 run manifests 证明 CUDA 实际训练 1,121 行（1,009 训练、112 校准），冻结留出只有 2 行。RLCD 与 soft-ce 分别使用 0.022465h、0.018863h GPU 时间；两支 accuracy 0.50、macro-F1 0.222、费用后净 PnL 均为 -24.519 bps。2 条留出不足以判断模型是否改善。
- v57 的摘要、两支 run manifest、evaluation、逐样本预测与 checkpoint 已发布至 Kaggle 私有 artifacts dataset `minglinl99/laya-gpu-recursive-round-v57-artifacts`；网页显示 36 个文件，处理完成。feedback kernel 已将 2 条成熟真实 outcome 和逐样本预测追加到累计 paper-trade version 60（Ready）：累计 1,236 条决策（1,221 有效、15 无效），manifest SHA-256 `8fcc02ea3e6a6260c8b4aea4584e992dc342f483a348e78ab090a98662ad83ca`。该 feedback 项目当前 slug 为 `minglinl99/laya-model-feedback-gpu-recursive-round-v57`。
- 递归轮次 `gpu-recursive-round-v58` 已在同一个 `minglinl99/laya-gpu-finetune` version 19 完成，EgoLite Active Events 显示 version 19 请求 GPU T4 ×2 并成功；日志确认 Tesla T4/CUDA。训练 1,123 行，冻结留出 4 行，两支 GPU 时间分别为 0.023363h、0.019415h。两支 accuracy、balanced accuracy、macro-F1 均为 0，费用后净 PnL 均为 -99.029 bps。样本仍很少，没有看到效果改善。
- v58 的成熟 outcome 和逐样本预测已追加到累计 paper-trade version 61（Ready）：新增 4 条，累计 1,240 条（1,225 有效、15 无效），manifest SHA-256 `cfee0d47e1b2dd75c1c974b82ceff4b6e07e73bffcfebea4db999168814ee5f8`。
- Relay increment version 59（Ready）累计 602 个归档、910,457,073 输入字节；version 8 新增 8 个 capture ID，0 个无效项、0 个 remote loss record；manifest SHA-256 `d599489ac44d7943a42232292bf35ed6f842126fb5c3390eabea8236439934e8`。CPU 数据准备项目 version 8 在 Kaggle 生成 889 训练、237 候选评估行（仅数据准备，不是微调）。
- Relay increment version 60（Ready）累计 606 个归档、911,496,272 输入字节；version 9 新增 4 个 capture ID，0 个无效项、0 个 remote loss record；manifest SHA-256 `cd203d4a077098b7b56f03aee693be690044e1adf5b62f07a4cd9c4cd5a2016b`。CPU 数据准备项目 version 9 生成 892 训练、236 候选评估行（仅数据准备，不是微调）。
- 递归轮次 `gpu-recursive-round-v59` 已在固定 GPU notebook version 20 完成。输入 paper-trade v61、Relay v60 和 version 9 的 Kaggle CPU 准备输出；Tesla T4/CUDA 训练 1,127 行，冻结留出只有 2 行，两支合计 0.042152 GPU 小时。两支 accuracy、balanced accuracy、macro-F1 均为 0，费用后净 PnL 均为 -60.068 bps。
- v59 的成熟 outcome 与逐样本预测已追加到累计 paper-trade version 62（Ready）：新增 2 条，累计 1,242 条（1,227 有效、15 无效），manifest SHA-256 `d2c9a95370d1fd7037c0756115f4929f4b9664e2e9cf516f73a19f9e6e690c0f`。feedback builder 已改为始终复用同一个 feedback Kaggle 项目；Relay builder 默认也固定复用 `laya-kaggle-relay-increment-sync-main`，GPU notebook 固定不变。
- 递归轮次 `gpu-recursive-round-v60` 已在固定 GPU notebook version 21 完成，Tesla T4/CUDA 实际训练 1,129 行，冻结留出 2 行，两支合计 0.04256 GPU 小时。RLCD 与 soft-ce 的 accuracy、balanced accuracy、macro-F1 均为 0，费用后净 PnL 均为 -87.085 bps；2 条留出仍不足以得出可靠改善结论。
- v60 的成熟 outcome 与逐样本预测已追加到累计 paper-trade version 63（Ready）：新增 2 条，累计 1,244 条（1,229 有效、15 无效），manifest SHA-256 `fbbebe6be975cbc404277beb3f8f01437199509963c713d09bdbbbf49eabbe8c`。
- Relay increment version 61（Ready）累计 610 个归档、915,238,880 输入字节；同步 version 10 新增 4 个 capture ID，0 个无效项、0 个 remote loss record；manifest SHA-256 `9bd41551863b8023f9124b0b7ee30c5dbe9f8c0971be7c4969de5f48aeaf6ea8`。CPU 数据准备 version 10 生成 892 训练、238 候选评估行（未训练模型）。
- 最近官方额度查询为 2026-11-23 12:28 UTC：GPU 已用 10.16h、剩余 19.84h/30h，刷新时间 2026-11-28 00:00 UTC。没有 CPU 模型微调。
- Relay 同步 version 11 与 version 12 都检查当前 Relay index，日志均为 `no_new_captures`（index 610 条，累计 capture ID 638）；没有发布新数据集版本。当前没有新鲜时间窗，因此暂不启动下一轮微调，也不重复使用 v57–v60 的 held-out outcome。
- 2026-11-23 12:37 UTC 官方额度为已用 10.16h、剩余 19.84h/30h。EgoLite 当前显示 GPU notebook Draft Session 为 `off (run a cell to start)`，无 GPU 微调运行。新 capture 到达后先恢复并核对现有 GPU notebook session，再从 paper-trade v63 准备新的冻结切分并继续迭代。

### 历史实验记录（不代表当前运行状态）

- v50 与 v51 的 RLCD、soft-ce 分支均使用 Tesla T4 并完成冻结评估；checkpoint、输入和运行产物保留在 Kaggle。
- v50：每支 753 训练行、203 留出行；实际 GPU 时间 0.032350h 和 0.029335h。两支准确率 15.27%、balanced accuracy 33.33%、macro-F1 0.0883，203 笔费用后净 PnL 均为 -6394.925 bps；预测全为 short。校准后 Brier 由 0.7593 降至约 0.6833，ECE 由约 0.312 降至约 0.212，交易效果仍不合格。
- v51：准备出 132 条训练行（实际模型训练 119 条，另有 13 条用于校准）和 10 条留出行；新增 Relay 训练样本仅 1 条，训练/评估窗口分别有 845/194 条与累计记录重叠。两支各训练约 0.009073h/0.005686h；准确率 10%、balanced accuracy 33.33%、macro-F1 0.0606，10 笔费用后净 PnL 均为 -253.985 bps。该留出集样本很少，不作为充分效果结论。
- v50 结果已发布到累计 paper-trade dataset version 52：新增 131 条决策记录、累计 1,153 条（1,138 有效、15 无效），manifest SHA-256 `77e0cb652577437c13b363caa5bc31743434371851c90e0a22957de6b18ee3c1`。v51 结果已发布到 version 53：新增 10 条，累计 1,163 条（1,148 有效、15 无效），manifest SHA-256 `513f5ccad121cc1a122c9d72cd6af893427e0d268035912d02867d78e1e35a2c`。
- feedback v2 的失败原因已处理：历史累计集有重复时间戳（例如 `1795198560000`），发布器按时间戳分组、按完整 source record 匹配，不再假定时间戳唯一。递归结果反馈由轮次名识别，不依赖 GPU notebook slug。
- v51 递归构建器曾因行级 source hash 条件排除 1,007 条累计行，直接缩小了训练样本。现已删除该行级 hash 过滤；这类 SHA 只保留为运行报告中的来源记录。
- Kaggle Relay 同步 kernel v109 已完成，发布 Relay increment version 52：新增 46 个 capture ID，累计 481 个归档；manifest SHA-256 为 `e5371f09ea520b51fe3191fddc2e41988ace8a0233980b9aaa46f2c87cee4466`。原始行情只留 Kaggle。
- 递归轮次 v52 的 notebook version 5 因 Relay manifest SHA 不匹配而在训练前失败；version 6 排队后被取消（`CANCEL_ACKNOWLEDGED`），都没有开始微调或消耗本轮 GPU 额度。已移除生成器中对累计集、Relay 清单与行级哈希的硬性相等校验，时间戳冲突样本改为跳过，不再因单行冲突终止整轮。
- 递归轮次 v52 已在 T4 上完成 RLCD、soft-ce 两支训练和 20 条冻结留出评估：945 条训练、105 条校准；GPU 时间分别为 0.022042h、0.019862h（合计 0.041904h）。两支均预测 short，费用后净 PnL -601.234 bps，accuracy 5%、balanced accuracy 33.33%、macro-F1 0.03175；Brier 从 0.7969 降至 0.6961/0.6912，ECE 从 0.4159 降至 0.3198/0.3143。留出样本只有 20 条，交易效果仍差，校准改善不足以证明策略变好。
- v52 的成熟真实 outcome 与逐样本预测已发布到累计 paper-trade dataset version 54；Kaggle MCP 当时确认 version 54 为 Ready，notes 为 `Add verified GPU model evaluation gpu-recursive-round-v52`。Relay 输入当时为 `td-market-vps-captures` version 1 与 `td-market-vps-captures-increment-20261120` version 52。
- 2026-11-23 通过官方 Kaggle CLI 与 MCP 重新核实并更新四个私有项目：GPU 微调 `minglinl99/laya-gpu-finetune` version 6、CPU 数据准备 `minglinl99/laya-cpu-data-preparation` version 4、VPS Relay 同步 `minglinl99/laya-kaggle-relay-increment-sync-main` version 3、结果反馈 `minglinl99/laya-model-feedback-gpu-recursive-round-v53` version 3。Kaggle API 显示原项目仍存在，因此沿用固定项目并保存新版本，避免重复 notebook。全部使用 `kernels push --no-run`，新版本只保存、没有执行。
- GPU 项目固定为 `minglinl99/laya-gpu-finetune`，后续每轮继续更新同一个项目。version 5 按 cell 拆分 GPU 环境、CPU 准备数据合并、RLCD、soft-ce 和汇总；metadata 挂载累计体验、Relay captures 与 CPU 项目输出，保存时 Relay increment version 53 已发布。Draft Session 曾显示 T4 x2 On；模型训练尚未开始。
- CPU 准备项目 version 3 的 Kaggle 日志确认 Relay increment version 53 输入已处理完成：859 条训练、216 条评估行；训练标签 flat/long/short 为 658/99/102，评估标签为 154/32/30；prepared manifest SHA-256 `444957e108015018e309a6635b009b08ecefc8e6d1e65fc6101c56383bdc8078`。这是数据准备，不是模型微调。
- GPU 准备/合并 cell 在训练前发现：累计体验 version 54 的时间范围覆盖这批 212 条候选评估行；应用 15 分钟 embargo 后没有新鲜留出行，因此未开始 RLCD/soft-ce 微调。不能把旧评估行作为新留出集。首次 Draft 环境尝试因 Internet 默认关闭而无法安装依赖；在 Settings 中开启 Internet 后环境 cell 执行完成。第二个数据 cell按正确路径复用了 CPU kernel 输出，并因无新评估行退出；之后已停止 Draft Session。GPU 额度因此短时增加。
- VPS 远端同步项目 `minglinl99/laya-kaggle-relay-increment-sync-main` version 2 已完成并发布 Relay increment version 53：新增 17 个 capture ID，累计 498 个归档，805,537,813 输入字节，0 个无效项；manifest SHA-256 `26eb54039538c03bf65689dec0aeb5b2be6353fde8dc24c4aa0e87e3c0e439d0`。CPU 准备项目 version 3 正在用最新增量生成训练/评估数据。结果反馈项目 `minglinl99/laya-model-feedback-gpu-recursive-round-v53` 已保存 version 2，待新一轮 GPU 训练和冻结评估后再运行。
- GPU notebook version 6 的远端源码按独立 cells 划分 GPU 环境、数据准备、RLCD、soft-ce 与汇总，metadata 请求 T4；CPU version 4 分为环境、准备/缓存、汇总三个 Python cells；VPS 同步和结果反馈分别独立成项目。新版本只保存未执行。此前 GPU version 5 日志没有 GPU 训练分支输出，CPU version 3 的 859/216 行是数据准备结果而不是微调结果。本次查询官方额度：已用 3.71h，剩余 26.29/30h，刷新时间 2026-11-28 00:00 UTC；尚无新一轮模型微调。
- Relay 的 CPU 归档准备结果缓存于 Kaggle `/kaggle/working`，相同挂载输入与参数在同一 live session 重跑时复用；输入变化或缓存不可读时自动重建，不因缓存状态中止。所有缓存数据留在 Kaggle。
## 当前实现入口

| 文件 | 用途 |
| --- | --- |
| `scripts/build_laya_kaggle_gpu_loss_ablation.py` | 生成私有 Kaggle T4 notebook 和 metadata；本轮比较 RLCD 与 soft-ce |
| `scripts/laya_market_finetune.py` | 在 Kaggle 校验输入、准备/读取切分、微调 Laya 并评估留出数据 |
| `scripts/build_laya_kaggle_model_feedback.py` | 冻结评估后在 Kaggle 内核验逐样本预测与成熟真实 outcome，并发布累计数据集新版 |
| `scripts/build_laya_kaggle_recursive_iteration.py` | 将累计真实标签与新 Relay 时间段组合，再启动下一轮双分支 GPU 微调 |
| `scripts/build_laya_kaggle_cpu_data_preparation.py` | 在 Kaggle CPU 项目准备 Relay 时间切分数据并复用 session 缓存，供 GPU notebook 挂载 |
| [`scripts/laya-kaggle-iteration.sh`](../scripts/laya-kaggle-iteration.sh) | 复用固定 Kaggle 项目执行 Relay、数据准备、GPU 递归轮和结果反馈；完整操作、统计和周期说明见 [Shell 工作流](laya-kaggle-shell-workflow.md) |
| `bulk_engine/src/laya_prepare.rs` | 从 Relay capture 生成时间排序的训练集与评估集 |
| `scripts/build_laya_kaggle_paper_trade_dataset.py` | 从固定的历史 v24 运行构建 v31 paper-trade 回放数据；它不是当前 v50 模型结果的自动追加器，也不负责训练模型 |

项目按职责分为 CPU 数据准备、GPU 递归微调、VPS Relay 同步、GPU 评估结果反馈。GPU 微调使用固定项目 `laya-gpu-finetune`，每轮更新其版本；notebook 按 GPU 环境、准备数据读取/缓存、RLCD、soft-ce、结果汇总拆成独立 code cells。各训练分支实时输出开始/完成事件和指标；若单支失败，可从该分支单元继续。模型微调始终使用 Kaggle GPU。

## v50 配对实验（已完成，作为迭代基准）

生成器的目标为 `minglinl99/laya-gpu-loss-ablation-capture-v50`。它创建私有 notebook，启用 GPU 与 Internet，设置 `NvidiaTeslaT4`，并挂载两个冻结的 Relay capture datasets。生成器把当前仓库里的 Rust 源码和微调脚本嵌入 notebook，因此 notebook 运行时不依赖本机工作区。

该轮固定 15 分钟决策间隔、15 分钟标签期限、edge 0 bps、训练比例 80%、encoder 冻结、micro-batch 16、gradient accumulation 8、1 epoch、seed 20261122；只比较 `rlcd` 和 `soft-ce`。每支默认计划上限 1.5 GPU 小时，配对总计划 3 小时。Notebook 记录实际 Relay manifest SHA、训练和评估行数及标签计数；两支复用同一数据切分。

## 生成、提交和监控

先从官方 CLI 读取新鲜额度，并核对其他运行或排队的 GPU kernel：

```sh
uvx --from kaggle --with six kaggle quota
uvx --from kaggle --with six kaggle kernels status OWNER/KERNEL-SLUG
```

依据本次查询填写已用和其他预留小时。以下 SHA 与参数仅对应冻结的 v50 snapshot；开始新一轮时必须先核实目标 manifest 与额度，不可照抄过期数字。

```sh
python3 offline_rl/scripts/build_laya_kaggle_gpu_loss_ablation.py \
  --output-dir /tmp/kaggle-kernels \
  --quota-used-hours FRESH_USED_HOURS_FROM_QUOTA \
  --reserved-gpu-hours VERIFIED_OTHER_GPU_RESERVATIONS

uvx --from kaggle --with six kaggle kernels push \
  -p /tmp/kaggle-kernels/laya-gpu-loss-ablation-capture-v50
uvx --from kaggle --with six kaggle kernels status \
  minglinl99/laya-gpu-loss-ablation-capture-v50
uvx --from kaggle --with six kaggle kernels logs \
  minglinl99/laya-gpu-loss-ablation-capture-v50
```

不要在 kernel 仍为 `QUEUED` 时重复 push 同一个版本。只有 status 和日志证明设备实际分配后，才能报告已开始 GPU 训练；无日志、状态为 queued 或 metadata 标为 T4，都不能单独证明 CUDA 已运行。

## GPU 与 CPU 选择规则

通用微调脚本支持 `--device auto|cuda`，不提供可绕过额度门槛的 `--device cpu`。训练必须提交新鲜的 7 天额度值和计划时长；额度未知会停止运行。额度仍有剩余但计划超出可用额度时也会停止，要求缩短 GPU 计划或等待额度刷新。`auto` 在额度有余且 CUDA 可用时选择 CUDA；只有官方额度确实耗尽，或运行时明确检测到 Kaggle 未提供 CUDA，才记录证据并回退 CPU。GPU 主线 notebook 仍显式检查 CUDA，并传 `--device cuda`，避免隐式设备选择。

不要为了消耗额度重复实验。只有官方滚动 GPU 额度耗尽，或 Kaggle 明确拒绝 GPU/CUDA 分配且留有日志证据，才可为尚未完成的 GPU 兼容任务考虑 CPU 回退；此时必须先记录原因。CPU-only 的历史数据整理脚本不等于模型微调任务，也不应被当成 GPU 微调的替代项。

## 产物与验收

每个分支在 Kaggle `/kaggle/working` 下分别保留 checkpoint、`run.json` 和日志；评估预测保存为 `trading-evaluation-predictions.json`。`run.json` 持久化 `runtime_probe`（CUDA 是否可用、设备数、GPU 型号和选择设备）及额度门槛；顶层 summary 记录数据 manifest SHA、GPU 型号、配置、每支训练与评估指标、实际 GPU 小时和 `run.json` SHA。核心评估包括 accuracy、balanced accuracy、macro-F1、混淆矩阵、交易数、总费用、费用后净 PnL、单决策净 PnL、最大回撤和按时间切分的结果。运行状态或训练失败时，区分“未训练”“分支失败”和“已完成训练”，不得把准备成功当成训练成功。

训练结果冻结后才能用 held-out 标签。反馈发布器会输出新版 manifest SHA 和累计记录数；递归生成器在 Kaggle 内读取并记录输入实际 SHA，不把预先抄录的 SHA 或轮次名作为启动条件。v52 已完成 CUDA 训练、冻结评估和数据集 version 54 发布。每轮仍需记录实际 CUDA 与训练结果。

运行数据仅留 Kaggle。用 bounded logs 查看运行进度与摘要；不要下载 notebook outputs、原始行情、准备后的样本或 checkpoint 到本机。

## 汇报内容

每轮汇报分支数量、已开始/完成/失败数、实际 GPU 小时和剩余额度、评估指标、累计数据集版本与记录数、下一步。超过 10 分钟的运行至少每 10 分钟更新一次；训练尚未开始时明确说“未完成微调”，不填写推测效果。

## 递归迭代顺序

1. 在 Kaggle GPU 上完成当前配对微调，并保存 checkpoint、逐样本预测、真实 outcome、运行清单和冻结评估结果。
2. 记录逐样本预测和成熟真实 outcome；遇到坏行或重复时间戳就跳过并计数，不因文件哈希变化或单条记录问题中止整轮。只把真实 outcome 作为标签追加到 Kaggle 累计数据集的新私有版本。
3. 下一轮读取刚发布的数据集版本训练，并使用此前未进入训练或评估的后续时间段作为留出集；先冻结新一轮输入与切分，再开始 GPU 微调。
4. 每轮结束更新本页中的轮次、运行状态、GPU 额度、指标、数据集版本及记录数，然后提交并推送代码和文档。

若当前 kernel 仍为 `QUEUED`，继续监控同一 kernel；不得重复提交同一轮，也不得把等待当成训练完成。额度充足时继续排队/运行 GPU 主线，不启动 CPU 微调。

## 在既有 GPU notebook 上启动下一轮

v50 完成且两支都通过 CUDA 与冻结评估核验后，在 Kaggle 内运行反馈发布器：

```sh
python3 offline_rl/scripts/build_laya_kaggle_model_feedback.py --output-dir /tmp/kaggle-kernels
uvx --from kaggle --with six kaggle kernels push -p \
  /tmp/kaggle-kernels/laya-model-feedback-gpu-loss-ablation-capture-v50
```

累计数据 version 54 和 Relay increment version 52 已确认发布。刷新官方 GPU 额度并确认没有其他运行占用后，以原 notebook slug 生成分段版本；摘要从 Kaggle 输入直接记录清单 SHA，无需先复制 SHA 到命令行。推送仍指向原 GPU notebook，不创建轮次专属 notebook。准备、RLCD、soft-ce 和汇总各自独立成 cell。

```sh
python3 offline_rl/scripts/build_laya_kaggle_recursive_iteration.py \
  --output-dir /tmp/kaggle-kernels \
  --project-slug laya-gpu-loss-ablation-capture-v50 \
  --dataset-ref minglinl99/laya-market-paper-trade-experience \
  --expected-feedback-round gpu-recursive-round-v52 \
  --capture-increment-ref minglinl99/td-market-vps-captures-increment-20261120 \
  --quota-used-hours FRESH_USED_HOURS_FROM_QUOTA \
  --reserved-gpu-hours VERIFIED_OTHER_GPU_RESERVATIONS

uvx --from kaggle --with six kaggle kernels push \
  -p /tmp/kaggle-kernels/laya-gpu-loss-ablation-capture-v50
```
