# Laya V1 增量数据准备

这组 Python 模块用于 Kaggle 上的 CPU 数据准备。只增量解压新归档；行情、SQLite 缓存和特征样本都留在 Kaggle。Spot 归档目前只有连接控制事件，且 Binance WebSocket 返回 HTTP 451，因此 V1 全程屏蔽 Spot 特征。

## 模块

- `offline_rl/scripts/laya_v1_market_data.py`：从 base/increment 输入读取 `.jsonl.zst`，只解析已闭合的 1m 行情，将每个归档的处理状态写入 SQLite。新归档才会解压；遇到相同时间戳的冲突 bar 会遮罩该时点。Spot 的断连事件只记数，不转成价格。
- `offline_rl/scripts/laya_v1_features.py`：从 SQLite 生成完整的 15m/1h/4h 聚合、USDM 多频率特征窗口、逐 token 缺口掩码和 60/20/20 时间切分。缺失值写为 `null` 并附 attention mask；不补价、不插值。Scaler 只用 purging 后的训练样本拟合。
- `offline_rl/scripts/laya_v1_replay.py`：成本和风险控制原语。费用、滑点、已结算 funding、止损距离和日界线均要求调用方显式提供；它尚不是完整 action-value 标签器或回放器。
- `offline_rl/scripts/build_laya_v1_pipeline_cell.py`：将前两个模块嵌入现有 Kaggle V1 notebook 的 CPU cell，不创建新 notebook 项目。

## 在当前 Kaggle notebook 运行

修改模块后，在仓库运行生成器，再用 Kaggle CLI 更新**同一个** notebook。该 notebook metadata 设置为 CPU；GPU 微调不会由这些脚本触发。

```sh
python3 offline_rl/scripts/build_laya_v1_pipeline_cell.py
uvx --from kaggle --with six kaggle kernels push -p kaggle/laya-market-action-transformer-v1
uvx --from kaggle --with six kaggle kernels status minglinl99/laya-market-action-transformer-v1
uvx --from kaggle --with six kaggle kernels logs minglinl99/laya-market-action-transformer-v1
```

第一次没有 SQLite 缓存时会扫描已挂载的归档。后续同步后，保持 `base` 与 `increment` 两个 root 别名，将更新后的数据集版本挂载到同一 notebook，并把上一轮 `laya-v1-market-state.sqlite` 作为 Kaggle 输入挂载；脚本会跳过大小/修改时间未变化的归档，只处理新增或变化的归档。若缓存未挂载，脚本会从现有输入完整重建，不会中止。

缓存位于 `/kaggle/working/laya-v1-market-state.sqlite`。输出位于 `/kaggle/working/laya-v1-prepared/`：

- `feature_manifest.json`
- `decision_masks.jsonl`
- `train_features.jsonl`
- `validation_features.jsonl`
- `sealed_forward_features.jsonl`

这些文件可随 Kaggle kernel output 保存，再作为后续 Kaggle 运行的输入挂载；不需要下载到本地。

## 当前候选特征设置

每个频率 8 个 OHLCV 特征：log return、振幅、实体、上下影线、log quote volume、log trade count、主动买入 quote imbalance。默认回看为 1m 60 根、15m 48 根、1h 24 根、4h 6 根；每个频率窗口至少 50% token 有效。默认值是候选设置，manifest 同时报出 25%/50%/75%/90% 可用率的样本敏感性；后续只允许用验证段比较窗口设置。封存段不用于参数选择。缺口 token 始终由 attention mask 排除，不会把零值当行情。

这轮特征输入仍缺 portfolio state，也没有市场价值标签。当前历史 Spot 无法恢复；只用 USDM 构造四频率行情输入。模型接入时必须把 `attention_masks` 传进 Transformer，不能把 `null` 当成真实的零收益。

Kaggle notebook version 17 首次运行结果：处理 1,786 个归档得到 53,224 个 USDM bar、0 条 Spot bar；使用候选窗口和 50% 有效率得到训练/验证/封存特征窗 1,284/548/232 条。先前 75% 门槛下没有可用训练窗，所以 manifest 会报告不同有效率下的样本敏感性。上述封存窗仅为输入结构计数，不含 outcome，不得据此调参。


## 后续顺序

1. 运行这套增量模块，核对实际窗口可用数与各切分数量。
2. 审计 finalized funding 原始格式并接入结算现金流；冻结手续费、滑点、止损距离和日内重置时区。
3. 实现确定性持仓状态回放，生成 Long/Short/Hold/Close 的 1h 成本后价值目标；先检查 always-flat 和固定方向基线、回撤门槛及成本敏感性。
4. 前三步通过后，才在同一 V1 notebook 恢复 T4 配置并启动随机初始化监督训练；只用验证段调参，最后评估封存前向集。
