# Laya V1 增量数据准备

> 本文记录既有行情解析/特征产物格式与旧 notebook cell 顺序。末尾的旧训练推进建议不再适用；当前 PPO 任务先审查/冻结唯一环境，不按此文自动启动微调。见[当前 PPO 设计](laya-v1-value-head-multiagent-ppo-plan-2026-12-19.md)。

这组 Python 模块用于 Kaggle 上的增量数据准备。只增量解压新归档；行情、SQLite 缓存和特征样本都留在 Kaggle。Spot 归档目前只有连接控制事件，且 Binance WebSocket 返回 HTTP 451，因此 V1 全程屏蔽 Spot 特征。

## 模块

- `offline_rl/scripts/laya_v1_market_data.py`：从 base/increment 输入读取 `.jsonl.zst`，只解析已闭合的 1m 行情，将每个归档的处理状态写入 SQLite。新归档才会解压；遇到相同时间戳的冲突 bar 会遮罩该时点。Spot 的断连事件只记数，不转成价格。
- `offline_rl/scripts/laya_v1_features.py`：从 SQLite 生成完整的 15m/1h/4h 聚合、USDM 多频率特征窗口、逐 token 缺口掩码和 60/20/20 时间切分。缺失值写为 `null` 并附 attention mask；不补价、不插值。Scaler 只用 purging 后的训练样本拟合。
- `offline_rl/scripts/laya_v1_funding.py`：解析 Relay finalized-funding 归档，只接受原始 API 响应 SHA-256、行内容和记录数一致的结算行；相同记录合并，冲突记录遮罩，缺失 mark price 单独报告，并兼容旧归档的纯文本 API 错误记录。
- `offline_rl/scripts/laya_v1_replay.py`：成本和风险控制原语。费用、滑点、已结算 funding、止损距离和日界线均要求调用方显式提供；它尚不是完整 action-value 标签器或回放器。
- `offline_rl/scripts/build_laya_v1_pipeline_cell.py`：把解析和特征模块嵌入现有 Kaggle V1 notebook 的有序可重跑 cell，不创建新 notebook 项目。

## 在当前 Kaggle notebook 运行

修改模块后，在仓库运行生成器，再用 Kaggle CLI 更新**同一个** notebook。该 notebook metadata 设置为 CPU；GPU 微调不会由这些脚本触发。

```sh
python3 offline_rl/scripts/build_laya_v1_pipeline_cell.py
uvx --from kaggle --with six kaggle kernels push -p kaggle/laya-market-action-transformer-v1
uvx --from kaggle --with six kaggle kernels status minglinl99/laya-market-action-transformer-v1
uvx --from kaggle --with six kaggle kernels logs minglinl99/laya-market-action-transformer-v1
```

### Notebook cell 顺序

先运行 **挂载与清点** cell 确认 base/increment 数据集路径，然后按顺序运行 5 个步骤 cell：

1. **准备解析脚本与缓存**：把当前版本模块写入 Kaggle working；若已挂载上轮 SQLite 输出，则恢复缓存。
2. **Spot/USDM 增量解析**：只解析新归档或大小/修改时间变化的归档。Spot 控制事件只计数，只有有效市场帧才成为价格数据；冲突时间点继续遮罩。
3. **生成特征和缺口遮罩**：从 SQLite 重建完整聚合、四频率输入、逐 token mask 和按时间切分。
4. **提取已结算 Funding**：只接收 SHA-256 验证通过的 Binance API 结算行；不补齐丢失结算。
5. **查看本轮摘要**：汇总 Spot/USDM bar 数、被遮罩缺口、窗口可用数、切分数和 Funding 覆盖。

首次没有 SQLite 缓存时会扫描已挂载的归档。后续同步后，在同一 notebook 更新已挂载的数据集版本，再按顺序运行这些 cell。大小和修改时间未变化的归档会跳过；新增或变化的归档会解析，随后从累计 bar 缓存重建特征和窗口 mask。若在新 Kaggle session 中运行，将上一轮 `laya-v1-market-state.sqlite` 输出挂载到 `/kaggle/input`；未挂载缓存时脚本会从现有输入重建，不会中止。缓存只在当前 Kaggle session 的 `/kaggle/working` 自动保留，跨 session 复用需挂载已保存的上一轮输出。

缓存位于 `/kaggle/working/laya-v1-market-state.sqlite`。输出位于 `/kaggle/working/laya-v1-prepared/`：

- `feature_manifest.json`
- `decision_masks.jsonl`
- `train_features.jsonl`
- `validation_features.jsonl`
- `sealed_forward_features.jsonl`
- `finalized_funding.jsonl`
- `finalized_funding_manifest.json`

这些文件可随 Kaggle kernel output 保存，再作为后续 Kaggle 运行的输入挂载；不需要下载到本地。

## 当前候选特征设置

每个频率 8 个 OHLCV 特征：log return、振幅、实体、上下影线、log quote volume、log trade count、主动买入 quote imbalance。默认回看为 1m 60 根、15m 48 根、1h 24 根、4h 6 根；每个频率窗口至少 50% token 有效。默认值是候选设置，manifest 同时报出 25%/50%/75%/90% 可用率的样本敏感性；后续只允许用验证段比较窗口设置。封存段不用于参数选择。缺口 token 始终由 attention mask 排除，不会把零值当行情。

这轮特征输入仍缺 portfolio state，也没有市场价值标签。当前历史 Spot 无法恢复；只用 USDM 构造四频率行情输入。模型接入时必须把 `attention_masks` 传进 Transformer，不能把 `null` 当成真实的零收益。

Kaggle notebook version 17 首次运行结果：处理 1,786 个归档得到 53,224 个 USDM bar、0 条 Spot bar；使用候选窗口和 50% 有效率得到训练/验证/封存特征窗 1,284/548/232 条。先前 75% 门槛下没有可用训练窗，所以 manifest 会报告不同有效率下的样本敏感性。上述封存窗仅为输入结构计数，不含 outcome，不得据此调参。当前 notebook 将这些步骤拆成可单独重跑的 cell；更新数据源后无需重新扫描未变化的归档。


## 后续顺序

1. 运行这套增量模块，核对实际窗口可用数与各切分数量。
2. Kaggle V1 version 21 实际扫描 888 个 finalized-funding 归档、217,518 条记录：107,427 条 `funding_api_error`，同数 `gap_detected`，没有任何 `funding_api_page`，因此结算行 0 条、Funding 覆盖为空。version 22 抽查一条旧错误记录，内容为 `HTTPError: HTTP Error 451`；旧归档未保存结构化错误类别，单条样本不足以断言所有错误都是 451。当前 Funding 现金流不能假设为零，也不能生成完整成本后 action-value 目标；应将涉及缺失 Funding 的样本遮罩。成本比较候选沿用已有保守协议：每边 taker 手续费 10 bps、滑点 5 bps；日内重置按 UTC。止损距离仍需由只看历史数据的算法冻结。核对后已恢复完整 V1 分段 notebook，version 24 仅保存源码、未运行。
3. 实现确定性持仓状态回放，生成 Long/Short/Hold/Close 的 1h 成本后价值目标；先检查 always-flat 和固定方向基线、回撤门槛及成本敏感性。
4. 前三步通过后，才在同一 V1 notebook 恢复 T4 配置并启动随机初始化监督训练；只用验证段调参，最后评估封存前向集。
