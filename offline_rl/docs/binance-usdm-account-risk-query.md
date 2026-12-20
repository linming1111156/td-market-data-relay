# Binance USDⓈ-M 账户风险参数查询

运行：

```bash
python3 offline_rl/scripts/query_binance_usdm_leverage_bracket.py
```

脚本在终端隐藏输入 Binance API Key 和 Secret，仅使用只读 GET 请求。Key 需要读取 USDⓈ-M Futures 账户信息的权限，不需要下单权限。凭证、签名 URL 和账户响应不会写入文件。

它会查询并打印：

- BTCUSDT 账户维持保证金档位：杠杆上限、notional floor/cap、`maintMarginRatio`、`cum` 及账户系数。
- 账户普通 maker/taker 费率。
- BTCUSDT 当前交易对配置：保证金模式、自动追加保证金状态、杠杆和最大名义额。
- 当前持仓的逐仓保证金、维持保证金、标记价和强平价。无仓位时 Binance 可能不返回 position-risk 行，因此不会有当前强平价；此时交易对设置仍由 symbolConfig 查询。

`commissionRate` 是普通成交费率，不能直接视为强平手续费。Binance 这些查询接口不返回强平手续费率；若要把强平事件成本记到训练账本，还需另找该费率的官方/账户来源，不能用普通 taker 费率代替。

其他交易对的持仓和强平价不能用于 BTCUSDT：价格、持仓名义额、杠杆、保证金模式及风险档位都可能不同。当前没有 BTCUSDT 持仓时，不推算 BTC 强平价。

在拿到 BTCUSDT 强平费率的官方来源前，模拟器可暂用 **100 bps（名义额的 1%）强平成本压力假设**，仅在模拟强平时计一次。它是偏保守的占位参数，不是 Binance 报出的实际费率；报表和结果中必须标成 `assumed_liquidation_surcharge_bps=100`，不得混同普通 taker 费率。Laya V1 当前设计的逐仓 2x 仍独立于账户查询到的实时设置。

Laya V1 环境使用 **5% 固定维持保证金率**作为额外保守模拟假设。它不是账户档位数据，也不是 Binance 对 BTCUSDT 的实际维持保证金率。清算触发以 mark-price 分钟 OHLC 是否越过逐仓边界判断；模拟结果需单独标识该假设，并在正式训练报告中保留这两项假设参数。

档位按 `notionalFloor <= position_notional < notionalCap` 选择。`cum` 与档位上限均以 USDT 计；若模拟账户使用归一化权益，需要先明确 USDT 尺度再计算维持保证金。账户档位属于用户账户数据，不要写进公开仓库或公开数据集；保留在私有配置或运行时输入中。
