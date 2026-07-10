# 候选因子实测结果（2026-07-09）

测试脚本：`scripts/factor_research.py`（离线，复用 `MarketDataLoader` + `FactorLibrary`）
数据：BTC/ETH/BNB/SOL，1h，2023-07-07 → 2026-07-06，每品种 26280 根。
方法：单因子 Spearman rank IC（factor_t vs 未来 1/6/24/72h 收益，4 品种池化）+ 月度 IC 的 IR/t 统计 + 与现有 9 因子的相关矩阵。

---

## ⚠️ 最重要的发现：OI 数据只有 20 天真实值

`open_interest` 在 1095 天窗口里**只有 500 根（20 天）是真实数据**，其余 98% 是 0/ffill。
Binance 的 OI 历史端点被 `data.py` 的 `LATEST_DATA_ENDPOINT_LOOKBACK_DAYS=29` 截断。

**后果：**
1. 所有依赖 OI 的候选因子（`oi_saturation`、`oi_acceleration`）的 IC **全部无效**——那几个看起来很亮眼的数（oi_saturation IC 24h = -0.10、72h = 0.16）是在 98% 的 0 上算出来的噪声，IR/t 直接 NaN。
2. **现有的 `open_interest_divergence` 因子同样受影响**——它在 default 配置里权重 0.55、balanced 里 0.15，等于长期在喂噪声。这是一个存量问题，建议尽快单独核实。

funding / premium 覆盖完整（1094 天，无缺口），依赖它们的因子结论可信。

---

## 有效因子的 IC 结果（full 1094d，可信）

| 因子 | 类型 | IC 1h | IC 6h | IC 24h | IC 72h | IR 24h | 判定 |
|------|------|-------|-------|--------|--------|--------|------|
| taker_flow_exhaustion | 现有 | **0.081** | 0.035 | 0.010 | 0.012 | 0.15 | 现有最强短周期 |
| vwap_deviation | 候选 | 0.024 | 0.020 | 0.008 | 0.006 | 0.12 | ✅ 方向一致、正 IC |
| premium_zscore | 现有 | 0.013 | 0.016 | 0.011 | 0.017 | 0.23 | 稳定 |
| funding_zscore | 现有 | 0.007 | 0.015 | 0.011 | 0.013 | 0.12 | 稳定 |
| basis_carry_risk_adjusted | 候选 | 0.001 | 0.003 | -0.006 | -0.002 | 0.30 | IR 最高但 IC 近零 |
| candle_conviction | 候选 | -0.027 | -0.010 | -0.006 | 0.001 | -0.46 | ❌ 反向（1h 动量是反转的）|
| kaufman_efficiency_ratio | 候选 | -0.025 | -0.032 | -0.001 | -0.009 | -0.22 | 方向信号无效（本应作闸门）|
| macd_histogram_acceleration | 候选 | -0.022 | 0.000 | -0.006 | 0.000 | -0.21 | ❌ 无边际 |

## 元/闸门因子（IC 近零属正常，看相关性）

| 因子 | IC 24h | IC 72h | 与现有最大相关 | 备注 |
|------|--------|--------|----------------|------|
| variance_ratio | -0.039 | -0.080 | 0.068 (volatility_regime) | 长周期负 IC 显著，可作 regime 输入 |
| hurst_exponent | -0.026 | -0.031 | 0.055 (trend_alignment) | 与 variance_ratio 同向，互验 |
| amihud_illiquidity | 0.007 | 0.007 | 0.073 (trend_alignment) | 低相关，适合做质量闸门 |
| time_to_funding | -0.001 | 0.001 | 0.015 | 无独立预测力 |

---

## 冗余性：全部候选因子 |rho| < 0.7，无一冗余

最高相关也只有 `basis_carry_risk_adjusted` vs `funding_zscore` = 0.46、
`kaufman_efficiency_ratio` vs `absolute_momentum` = 0.30，其余全部 < 0.16。
说明这些候选吃的是**新信息**，正交性很好——问题在预测力，不在冗余。

---

## 结论与建议

**值得推进的（1 个）：**
- `vwap_deviation` — 唯一一个方向一致、正 IC、低冗余的候选。IC 不算大（1h 0.024），但对 1h crypto 已属可用，且和现有因子正交。建议进 `factors.py` 走 walk-forward。

**转为闸门/regime 用途，不做方向信号（3 个）：**
- `amihud_illiquidity` — 做流动性质量闸门（乘到 confidence）。
- `variance_ratio` + `hurst_exponent` — 接到 `RegimeAwareSignalMixer` 的 regime 权重，长周期负 IC 说明这段样本偏均值回归。

**淘汰（3 个）：**
- `candle_conviction`、`macd_histogram_acceleration`、`kaufman_efficiency_ratio(作方向)` — IC 反向或无边际。

**无法判定、待补数据（2 个）：**
- `oi_saturation`、`oi_acceleration` — 必须先解决 OI 只有 20 天的问题才能测。

**独立于因子的存量风险：**
- `open_interest_divergence` 在真实 OI 缺失下带权重运行，建议单独验证它对现有回测的实际贡献。

---

## 方法学提醒

- 单因子 IC 只是第一道筛。通过的因子仍需：(a) walk-forward OOS IC 稳定性，(b) 加入组合后的边际夏普，(c) 成本后是否仍为正。
- IC 的绝对值在 1h crypto 普遍偏低（现有最强 taker_flow 也就 0.08），不要用股票日频的直觉（>0.05 才算好）去卡。
- 本测试是 3 年单一样本池化，未做时间外验证；负 IC 的均值回归倾向可能是这段样本特性，换样本需复核。
