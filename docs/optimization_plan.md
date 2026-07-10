# Binance Futures 多策略优化方案

## 1. 目标定位

原始目标：

- 年化收益 `>= 30%`
- Sharpe `>= 4`
- 最大回撤 `< 2%`

这个目标只能作为长期研究目标，不能作为当前已达成结论。当前系统的职责是：用可复现的 Python 研究框架，持续寻找是否存在能通过严格样本外验证的多策略组合；如果没有通过，就明确输出失败原因和下一步研究方向。

阶段性推广门槛：

- Median OOS 年化收益 `>= 10%`
- Median OOS Sharpe `>= 3`
- Worst OOS 最大回撤 `<= 3%`
- Median OOS 胜率 `>= 65%`
- 至少 `70%` walk-forward 窗口通过阶段门槛
- 数据来源必须可追溯到 Binance 公开数据或可信本地缓存
- 压力测试、交易成本、换手、交易数、参数稳定性不得阻塞推广

## 2. 当前真实状态

最新默认 3 年左右组合结果：

- 年化收益：`0.94%`
- Sharpe：`0.52`
- 最大回撤：`2.12%`
- 胜率：`38.65%`
- OOS pass windows：`0/8`
- OOS stable windows：`0/8`
- 推广结论：`reject`

当前结论：

- 回撤控制接近阶段性要求，但收益、Sharpe、胜率和样本外稳定性明显不足。
- 当前不是简单加杠杆的问题；如果 alpha 不稳定，加杠杆只会放大不稳定性。
- 默认 profile 不能因为某个单次全样本表现好就推广，必须通过 WFO、stress、provenance 和 readiness gate。

## 3. 已具备的基础能力

框架已经包含：

- Binance USDT-M futures 多币种历史数据、本地缓存和数据来源记录
- 多策略、多因子信号库 `FactorLibrary`
- `RegimeAwareSignalMixer` 市场状态感知混合器
- cross-sectional 因子、funding、open interest、premium index 等公开数据特征
- 费用、滑点、目标波动、ATR trailing stop、drawdown guard、loss-streak cooldown
- 成本感知交易过滤、交易质量过滤、相关性敞口限制
- Optuna walk-forward 优化、OOS 稳定性过滤、压力测试、promotion readiness
- Dashboard：回测、验证、优化、审计、readiness、data provenance
- 自动化测试覆盖数据、回测、优化、报告、Dashboard 和审计逻辑

重要约束：

- 不使用固定止盈。
- 退出只允许来自 ATR trailing stop、信号反转、regime 风控、drawdown guard、cooldown 等动态机制。
- 不使用未来函数，不用全样本反向挑参数。
- 不把 synthetic/unknown 数据当成可推广证据。

## 4. 当前主要阻塞

推广阻塞项：

- `summary_targets`：核心指标远未达阶段性门槛。
- `data_provenance`：部分 feature cache 来源仍是 `cache_unknown`，不能作为正式推广证据。
- `oos_stability`：严格 WFO 稳定窗口为 `0/8`。
- `stress_resilience`：候选参数仍需通过成本、滑点、波动目标和币种移除压力测试。

数据溯源现状示例：

```text
BTCUSDT:kline=cache_binance,funding=cache_unknown,open_interest=cache_unknown,premium_index=cache_unknown
ETHUSDT:kline=cache_binance,funding=cache_unknown,open_interest=cache_unknown,premium_index=cache_unknown
BNBUSDT:kline=cache_binance,funding=cache_unknown,open_interest=cache_unknown,premium_index=cache_unknown
SOLUSDT:kline=cache_binance,funding=cache_unknown,open_interest=cache_unknown,premium_index=cache_unknown
```

这意味着：K 线缓存可信，但 funding、open interest、premium index 等旧 feature cache 需要重新从 Binance 公共端点刷新并写入 metadata。未完成前，即使某次指标变好，也不能推广。

## 5. 优化路线

### Phase 0：数据溯源和缓存安全

目的：先保证研究证据可信，避免 refresh 失败时用 synthetic fallback 覆盖已有真实缓存。

执行项：

- `refresh_data=True` 时，如果 Binance 下载失败且已有缓存存在，优先保留并读取已有缓存。
- 只有在没有任何缓存可用时，才允许生成 synthetic 或 neutral fallback，并明确标记来源。
- 为 kline、funding、open interest、premium index、global long/short ratio、top trader account ratio 统一 metadata 读取和写入。
- provenance report 中任何 `cache_unknown`、`synthetic`、`missing` 都必须阻塞推广。

验收命令：

```bash
PYTHONPATH=src pytest tests/test_data.py -q
PYTHONPATH=src pytest tests/test_backtest.py tests/test_reporting.py tests/test_audit.py -q
PYTHONPATH=src python3 -m compileall -q src tests
PYTHONPATH=src python3 -m binance_futures_strategy.cli provenance \
  --symbol BTCUSDT \
  --interval 1h \
  --lookback-days 1095 \
  --strategy-profile default
```

### Phase A：先提升信号选择性

目的：当前胜率和 Sharpe 太低，优先减少低质量交易，而不是继续堆暴露。

优化方向：

- 对每笔入场计算 after-cost edge：信号强度必须覆盖 maker/taker fee、slippage 和预期换手成本。
- 用 WFO-safe meta-filter 学习负期望桶位，只在 train window 学习，下一段 test window 应用。
- 特征包括 combined signal、confidence、regime、volatility percentile、funding z-score、premium z-score、open-interest divergence、session bucket、recent after-cost spread。
- 第一阶段保持可解释：分箱统计或轻量 logistic regression，避免黑箱过拟合。

推广条件：

- Median OOS Sharpe 提升至少 `0.5`
- Worst OOS drawdown 不变差
- 交易数不低于稳定性门槛
- 换手下降或不明显恶化
- 至少 `70%` OOS 窗口改善或持平

### Phase B：Regime Exposure 动态风险预算

目的：在高质量 regime 中提高资金使用效率，在低质量 regime 中主动降风险。

优化方向：

- 低波动趋势一致时提高 target volatility 或 max gross exposure。
- 高波动、crowded funding、premium 极端、trend failure 时降低仓位。
- 将 cooldown 从全局扩展到 symbol-level 和 regime-level。
- correlation cap 根据 BTC/ETH/SOL/BNB 近期相关性动态收缩同向敞口。
- carry/funding 不直接作为方向信号，而作为仓位 overlay 或过滤器。

硬约束：

- 阶段门槛最大回撤不得超过 `3%`。
- 原始目标最大回撤仍以 `<2%` 为约束。
- 如果收益改善只来自更高杠杆，而 Sharpe 没改善，不推广。

### Phase C：因子消融与稳定性筛选

目的：只保留样本外真正有贡献的因子。

执行方式：

- 每个新增因子必须先单独 ablation，再测试组合贡献。
- 每个因子输出收益贡献、回撤贡献、胜率贡献、turnover 贡献和失败窗口。
- 因子分为 `promote`、`keep_experimental`、`disable/remove`。
- default profile 只接受 `promote` 类因子。

优先实验：

- funding/premium carry overlay
- open-interest divergence 与 trend failure 交互
- volatility breakout quality 作为 breakout filter
- cross-sectional strength 仅在 dispersion 足够高时启用
- 多周期趋势一致性：`1h/4h/1d`

### Phase D：Optuna 目标函数升级

目的：优化跨窗口稳定性，而不是单窗口冠军。

建议 score：

- 主项：median OOS Sharpe
- 次项：median OOS annual return
- 稳定性奖励：多市场状态、多币种、多窗口均为正贡献
- 惩罚项：drawdown 超标、胜率不足、交易数不足、换手过高、参数漂移过大、成本压力失败、数据来源不可信

禁止：

- 用全样本最高 Sharpe 直接作为默认参数。
- 让单个窗口或单个币种决定默认 profile。
- 在 test window 上重复调参。

### Phase E：压力和推广验收

目的：任何候选参数必须证明不是成本、币种、窗口或数据缓存偶然性。

必须通过：

- baseline
- 手续费加倍
- 滑点加倍
- 手续费和滑点同时加倍
- target volatility 上下调
- 移除单个非主币种
- 不同 WFO train/test 切分
- data provenance 无阻塞

验收命令：

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli optuna \
  --symbol BTCUSDT \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT \
  --interval 1h \
  --lookback-days 1095 \
  --strategy-profile default \
  --train-days 365 \
  --test-days 90 \
  --trials 24

PYTHONPATH=src python3 -m binance_futures_strategy.cli stress \
  --symbol BTCUSDT \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT \
  --interval 1h \
  --lookback-days 1095 \
  --strategy-profile default

PYTHONPATH=src python3 -m binance_futures_strategy.cli readiness \
  --symbol BTCUSDT \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT \
  --interval 1h \
  --lookback-days 1095 \
  --strategy-profile default
```

## 6. 推荐执行顺序

1. 修复 refresh 失败覆盖真实缓存的问题，补齐 feature cache metadata。
2. 重新刷新 Binance public feature 数据，生成无阻塞 data provenance report。
3. 跑一次 3 年默认回测，确认 summary 和 audit 仍然诚实输出未达标。
4. 跑 WFO-safe meta-filter，先看 Sharpe、胜率和交易数是否有稳定改善。
5. 做 regime exposure 和 dynamic correlation cap 实验。
6. 对新增因子和规则做 ablation。
7. 用 Optuna 搜稳定参数，而不是搜单次最高收益。
8. 通过 stress、OOS stability、readiness 后，才考虑推广到 default profile。

## 7. 停止条件

满足任一条件时，停止强行调参，输出失败分析：

- 连续 3 个新因子家族都不能让 median OOS Sharpe 提升至少 `0.5`。
- WFO 仍然是 `0/8` pass windows。
- 收益提升主要来自提高杠杆，而 Sharpe、胜率和回撤质量没有改善。
- 成本或滑点加倍后收益被完全抹掉。
- 移除单个币种后结果明显失效。
- data provenance 无法证明关键特征来自 Binance 或可信缓存。

如果触发停止条件，诚实结论应是：在仅使用 Binance 免费公开 1h 数据、无固定止盈、严格回撤约束的条件下，当前特征可能不足以支持原始目标。下一步需要扩大研究范围，例如更低周期、order book、liquidation flow、盘口快照、成交主动性数据、paper trading 实盘采集，或者引入可审计的第三方数据源。

## 8. 最小下一步

当前最值得先做的是 Phase 0：

- 保证刷新失败不会污染已有真实缓存。
- 把旧 feature cache 的 `cache_unknown` 全部替换为带 metadata 的 Binance 来源缓存。
- 只有数据可信后，再继续比较 alpha、WFO 和 stress。

这是后续优化的地基；没有它，任何漂亮回测都不能作为推广证据。
