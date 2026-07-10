# Candidate New Factors

> 现有因子一览（11 个）：`absolute_momentum`, `trend_alignment`, `volatility_regime`,
> `funding_zscore`, `premium_zscore`, `open_interest_divergence`, `taker_flow_exhaustion`,
> `volatility_breakout_quality`, `kline_volume_pattern`, `cross_sectional_momentum`,
> `cross_sectional_spread`。
>
> 下列候选因子均**不与现有因子重叠**，所需数据均可从当前缓存（OHLCV、funding、open_interest、
> premium_index、taker_flow_imbalance）中直接计算，少数需要扩展数据列。

---

## 一、衍生品 / 资金费率类

### 1. `funding_momentum`

**直觉**：资金费率的水平（zscore）已有，但方向尚未捕捉。资金费率从负转正意味着市场情绪
从空头主导切换为多头主导，其变化趋势本身有预测价值，独立于当前绝对水平。

**计算**：
```
ema_fast = EMA(funding_rate, span=24)        # ~1天
ema_slow = EMA(funding_rate, span=168)       # ~7天
momentum_raw = ema_fast - ema_slow
score = tanh(momentum_raw / rolling_std(momentum_raw, 168)).clip(-1, 1)
```
- 正分：资金费率快速上升 → 多头情绪升温 → 可配合 trend 做多或做空（contrarian 时看绝对水平）
- 负分：资金费率快速下降 → 空头情绪升温

**方向性**：可做顺势（与 trend 配合）或逆势（与 funding_zscore 配合）——建议先做 trend 跟随版本。

**所需列**：`funding_rate`（已有）

**reason_codes**：`funding_rate_rising`, `funding_rate_falling`, `funding_momentum_neutral`

---

### 2. `oi_acceleration`

**直觉**：现有 `open_interest_divergence` 用的是 OI 变化量的方向，但没有捕捉 OI 变化的加速度。
OI 加速增长 + 价格上涨 = 新资金涌入的强势趋势；OI 加速下降 = 平仓去杠杆，方向不可信。

**计算**：
```
oi_change   = open_interest.pct_change().fillna(0)       # 一阶差分
oi_accel    = oi_change - oi_change.shift(momentum_window)  # 二阶差分
price_dir   = sign(close.pct_change(momentum_window))
accel_z     = zscore(oi_accel, zscore_window)

score = tanh(accel_z * price_dir).clip(-1, 1)
```
- 正分：OI 加速扩张 + 价格上涨 / OI 加速收缩 + 价格下跌（去杠杆底部）
- 负分：OI 加速扩张 + 价格下跌（死亡螺旋信号）

**所需列**：`open_interest`（已有 `open_interest_change`，可反推）

**reason_codes**：`oi_expanding_with_price`, `oi_collapsing_warning`, `oi_neutral_acceleration`

---

### 3. `funding_oi_composite`

**直觉**：资金费率和 OI 单独都有噪声，联合来看更可靠。极高资金费率 + OI 同步飙升 = 高杠杆多头拥挤，
挤压风险最大；负资金费率 + OI 收缩 = 空头主导去杠杆后的超卖。

**计算**：
```
f_z  = zscore(funding_rate, zscore_window)    # 已有
oi_z = zscore(open_interest, zscore_window)
composite = f_z * oi_z                         # 正 × 正 = 多头拥挤; 负 × 正 = 空头拥挤
score = -tanh(composite / 4).clip(-1, 1)       # contrarian
```
- 分数 < 0：多头极度拥挤，做空信号
- 分数 > 0：空头极度拥挤，做多信号
- 绝对值小：无明显拥挤

**所需列**：`funding_rate`, `open_interest`（均已有）

**reason_codes**：`long_crowding_extreme`, `short_crowding_extreme`, `funding_oi_neutral`

---

## 二、价格行为 / 微结构类

### 4. `candle_conviction`

**直觉**：一根 K 线实体（close-open）占总 range（high-low）的比例反映了这根 K 线的"方向性确信度"。
配合成交量：大实体 + 放量 = 有效方向性；小实体（十字星）+ 大量 = 犹豫或反转。

**计算**：
```
body          = (close - open).abs()
range_        = (high - low).replace(0, nan)
body_ratio    = (body / range_).fillna(0).clip(0, 1)
direction     = sign(close - open)
volume_rel    = volume / EMA(volume, 24).shift(1)           # 相对成交量

body_score    = body_ratio * volume_rel.clip(0, 3) / 3
score         = direction * tanh(body_score * 2).clip(-1, 1)
# 向后平移 1 bar，无未来泄漏
score         = score.shift(1)
```
- 正分：收阳 + 大实体 + 放量
- 负分：收阴 + 大实体 + 放量
- 接近 0：十字星 / 缩量

**所需列**：`open`, `high`, `low`, `close`, `volume`（均已有）

**reason_codes**：`strong_bull_candle`, `strong_bear_candle`, `indecision_candle`, `neutral_candle`

---

### 5. `vwap_deviation`

**直觉**：价格偏离 VWAP 越远，均值回归压力越大。VWAP 在日内机构交易中是重要参考基准；
持续偏离 + 资金费率高 = 过度拉伸，趋势不可持续。

**计算**：
```
# 滚动 VWAP（anchor = 24h 窗口）
typical_price = (high + low + close) / 3
vwap_rolling  = (typical_price * volume).rolling(24).sum() / volume.rolling(24).sum()
deviation     = (close - vwap_rolling) / vwap_rolling.replace(0, nan)
deviation_z   = zscore(deviation, zscore_window)

score = -tanh(deviation_z / 2).clip(-1, 1)   # contrarian
```
- 正分：价格大幅低于 VWAP → 均值回归做多
- 负分：价格大幅高于 VWAP → 均值回归做空

**注意**：在强趋势中会频繁逆势，需配合 `trend_alignment` 做 regime gate。

**所需列**：`high`, `low`, `close`, `volume`（均已有）

**reason_codes**：`price_below_vwap_oversold`, `price_above_vwap_overbought`, `price_near_vwap`

---

### 6. `return_autocorrelation`

**直觉**：收益率的短期自相关系数反映当前是动量市还是均值回归市。正自相关 → 追势有效；
负自相关 → 反转更优。这个信号本身不做方向，而是作为其他因子的**置信度调节器**（regime signal）。

**计算**：
```
r       = close.pct_change().fillna(0)
lag     = 4                                           # 4h lag on 1h bars
window  = 96                                          # 4天窗口
# 滚动 Pearson 相关
r_lag   = r.shift(lag)
autocorr = r.rolling(window).corr(r_lag).fillna(0)

score = tanh(autocorr * 3).clip(-1, 1)
# 正分 → 动量市，顺势因子权重应上升
# 负分 → 均值回归市，反转因子权重应上升
```
- **用途**：不直接用于下单，而是在 `RegimeAwareSignalMixer` 中动态调节
  `trend_alignment` / `absolute_momentum` vs `funding_zscore` / `premium_zscore` 的权重

**所需列**：`close`（已有）

**reason_codes**：`momentum_regime_autocorr`, `mean_reversion_regime_autocorr`, `neutral_autocorr`

---

### 7. `higher_tf_level_proximity`

**直觉**：价格接近周级别高点或低点时，成功突破的概率和阻力都更大。价格突破月度高点 = 很强；
价格在月度高点下方 1% = 可能受阻。

**计算**：
```
weekly_high   = high.resample("7D").max().shift(1).reindex(frame.index, method="ffill")
weekly_low    = low.resample("7D").min().shift(1).reindex(frame.index, method="ffill")
monthly_high  = high.resample("30D").max().shift(1).reindex(frame.index, method="ffill")
monthly_low   = low.resample("30D").min().shift(1).reindex(frame.index, method="ffill")

dist_to_weekly_high  = (weekly_high - close) / close       # 正 = 低于阻力
dist_to_weekly_low   = (close - weekly_low) / close        # 正 = 高于支撑

# 刚突破周高：做多
up_break   = (close > weekly_high) & (close.shift(1) <= weekly_high)
down_break = (close < weekly_low) & (close.shift(1) >= weekly_low)

score = 0 by default
score[up_break]   = +0.70
score[down_break] = -0.70
# 靠近但未突破：减弱趋势因子置信度（作为 confidence 调节器）
```

**所需列**：`high`, `low`, `close`（均已有）

**reason_codes**：`weekly_high_breakout`, `weekly_low_breakdown`, `near_weekly_resistance`, `near_weekly_support`, `no_key_level_event`

---

## 三、成交量 / Flow 类

### 8. `volume_price_divergence`

**直觉**：价格上涨但成交量萎缩 = 上涨缺乏支撑，动能衰竭；价格下跌 + 缩量 = 空头力量减弱，
潜在底部。这是 `taker_flow_exhaustion` 的量价版本补充（taker_flow 用的是 imbalance，
这个用的是总量的收缩）。

**计算**：
```
price_change  = close.pct_change(momentum_window)
volume_change = volume.pct_change(momentum_window).fillna(0)

# 量价背离：价格升但量降，或价格降但量升（即将反转）
divergence = sign(price_change) * (-sign(volume_change))
# 正 = 量价同向（确认），负 = 背离（警告）
magnitude  = abs(price_change) * abs(volume_change).clip(0, 3)
score      = divergence * tanh(magnitude * 5).clip(-1, 1)
```
- 负分：量价背离（价格涨但量缩），做空倾向
- 正分：量价同向确认（价格涨 + 量增），做多倾向

**所需列**：`close`, `volume`（均已有）

**reason_codes**：`volume_confirms_price`, `volume_diverges_from_price`, `volume_price_neutral`

---

### 9. `cumulative_delta_trend`

**直觉**：将 `taker_flow_imbalance`（单 bar 净主动买卖量）累计形成 cumulative delta，
类似期货的 delta 图。Cumulative delta 与价格反向走势（price 新高但 delta 新低）是经典的
市场主力派发信号。

**计算**：
```
taker_flow  = frame.get("taker_flow_imbalance", Series(0))
cum_delta   = taker_flow.rolling(momentum_window).sum()      # 滚动累积 delta

# 量价背离检测（使用 zscore 对齐尺度）
price_z   = zscore(close, zscore_window)
delta_z   = zscore(cum_delta, zscore_window)
divergence = price_z - delta_z                                # 正 = price 超前 delta（看跌）

score = -tanh(divergence / 2).clip(-1, 1)
```

**所需列**：`taker_flow_imbalance`（已有）

**reason_codes**：`delta_price_divergence_bearish`, `delta_price_divergence_bullish`, `delta_confirming_price`

---

## 四、跨品种 / 市场广度类

### 10. `btc_relative_strength`

**直觉**：对于 ETH/SOL/BNB，相对 BTC 的超额表现有独立预测力。当某个 altcoin 相对 BTC 连续
跑赢，说明有特定资金流入；跑输则可能是轮动出逃。

**计算**（只对非 BTC 品种计算）：
```
btc_return   = btc_close.pct_change(momentum_window)
asset_return = close.pct_change(momentum_window)
relative_ret = asset_return - btc_return

rel_z = zscore(relative_ret, zscore_window)
score = tanh(rel_z / 2).clip(-1, 1)    # 顺势：相对强则做多
```
- 正分：该品种相对 BTC 超额表现，做多倾向
- 负分：相对 BTC 明显落后，做空倾向

**所需列**：需同时加载 BTC close（cross-sectional 数据，已有）

**reason_codes**：`altcoin_outperforming_btc`, `altcoin_underperforming_btc`, `btc_relative_neutral`

---

### 11. `market_breadth`

**直觉**：如果 BTC、ETH、SOL、BNB 四个品种的 `trend_alignment` 评分全部为正 = 牛市广度充分，
可以适当放大仓位；如果只有 1 个品种在趋势 = 结构性分化，信号可信度低。

**计算**（cross-sectional，需要跨品种 factor frame）：
```
trend_scores = [trend_alignment_score for each symbol]
breadth_mean = mean(trend_scores)                # -1 到 1
breadth_conf = std(trend_scores) 的倒数 clip     # 一致时置信度高

score      = breadth_mean.clip(-1, 1)
confidence = (1 - std(trend_scores).clip(0, 1)).clip(0, 1)
```
- 正分 + 高置信度：全市场趋势一致向上，trend 因子应提权
- 负分 + 高置信度：全市场趋势一致向下，space for short
- 低置信度：板块分化，信号可信度低

**所需列**：跨品种 factor frame（`CrossSectionalFactorLibrary` 已有框架，可扩展）

**reason_codes**：`broad_market_up`, `broad_market_down`, `market_breadth_mixed`

---

### 12. `correlation_regime`

**直觉**：当所有品种相关性接近 1（风险关闭模式）时，alpha 因子失效，Cross-sectional 分散无意义；
当相关性低时，个股/品种 alpha 更有效。这是一个**meta-regime**信号。

**计算**：
```
returns = close_frame.pct_change().fillna(0)   # 多品种 DataFrame
# 滚动平均两两相关系数
pairwise_corr = returns.rolling(zscore_window).corr()  # MultiIndex
mean_corr = pairwise_corr.groupby(level=0).mean().mean(axis=1)  # 每个时间点的均值

corr_z = zscore(mean_corr, zscore_window)
# 高相关 → 降低 cross-sectional 因子置信度
score = -(mean_corr - 0.5).clip(-0.5, 0.5) * 2   # 中性相关=0, 高相关=负
```

**所需列**：多品种 close（已有）

**reason_codes**：`high_correlation_regime`, `low_correlation_regime`, `normal_correlation`

---

## 五、波动率 / 风险类

### 13. `volatility_of_volatility`

**直觉**：Vol-of-vol（已实现波动率的波动率）高 = 波动率制度正在切换，参数不稳定，所有因子
可信度应下降。Vol-of-vol 低 = 环境稳定，信号更可靠。

**计算**：
```
returns   = close.pct_change().fillna(0)
realized  = realized_volatility(returns, volatility_window, annualization)  # 已有指标
vvol      = realized.rolling(zscore_window, min_periods=zscore_window//4).std()
vvol_z    = zscore(vvol, zscore_window)

# 当 vvol 高时，这个 factor 输出负分（降低整体置信度）
score      = -tanh(vvol_z / 2).clip(-1, 1)
confidence = (vvol_z.abs() / 2.5).clip(0, 1)
```
- 负分：vol-of-vol 高，制度不稳，建议 `RegimeAwareSignalMixer` 整体降权
- 正分：vol-of-vol 低，环境稳定，可适当提权

**所需列**：`close`（已有）

**reason_codes**：`volatility_regime_unstable`, `volatility_regime_stable`, `vvol_neutral`

---

### 14. `downside_vol_skew`

**直觉**：下行波动率 > 上行波动率（skew 为负）说明尾部风险偏向下行，市场参与者对下跌更敏感。
这个信号在 regime 识别中有辅助作用：negative skew = 市场脆弱，慎做多。

**计算**：
```
returns   = close.pct_change().fillna(0)
downside  = returns.where(returns < 0, 0).rolling(volatility_window).std()
upside    = returns.where(returns > 0, 0).rolling(volatility_window).std()
skew_ratio = (upside - downside) / (upside + downside).replace(0, nan)
# 正 = upside vol > downside vol（偏乐观）
# 负 = downside vol > upside vol（恐慌结构）

skew_z = zscore(skew_ratio, zscore_window)
score  = tanh(skew_z / 2).clip(-1, 1)   # 正分 = 偏乐观结构，可做多
```

**所需列**：`close`（已有）

**reason_codes**：`bearish_vol_skew`, `bullish_vol_skew`, `neutral_vol_skew`

---

## 六、时间 / 季节性类

### 15. `session_bias`

**直觉**：加密市场有日内节律：亚洲盘（UTC 0-8）通常流动性低、波动小；欧美盘（UTC 13-21）
往往是当日高点/低点的形成窗口。用历史统计估计每小时的均值收益，作为先验 bias。

**计算**：
```
returns         = close.pct_change().fillna(0)
hour_of_day     = frame.index.hour
# 滚动历史均值（避免前视偏差：只用过去 N 天同一小时数据）
historical_mean = returns.groupby(hour_of_day).transform(
    lambda x: x.expanding(min_periods=24).mean().shift(1)
)
bias_z = zscore(historical_mean, zscore_window)
score  = tanh(bias_z * 2).clip(-1, 1)
```
- 正分：该小时历史上平均为正收益 → 小幅做多 bias
- 负分：该小时历史上平均为负收益 → 小幅做空 bias

**注意**：这个信号权重应极低（~0.1），仅作为 tie-breaker，不做主信号。
需要足够多历史数据（>1000 小时/小时位置）才能稳定。

**所需列**：`close`（已有），需要时间戳索引（已有）

**reason_codes**：`historically_strong_session`, `historically_weak_session`, `session_neutral`

---

## 七、实现优先级建议

| 优先级 | 因子 | 理由 | 数据依赖 |
|--------|------|------|----------|
| 🔴 高 | `candle_conviction` | 全量数据可用，计算简单，与现有因子低相关 | 已有 |
| 🔴 高 | `oi_acceleration` | 直接扩展现有 OI 信号，捕捉动态信息 | 已有 |
| 🔴 高 | `vwap_deviation` | 机构常用基准，均值回归补充 | 已有 |
| 🟡 中 | `funding_momentum` | 资金费率趋势 vs 水平的独立性 | 已有 |
| 🟡 中 | `volume_price_divergence` | 量价背离的纯价格侧补充 | 已有 |
| 🟡 中 | `volatility_of_volatility` | regime meta-signal，提升整体信号质量 | 已有 |
| 🟡 中 | `market_breadth` | 跨品种一致性，直接强化 cross-sectional 框架 | 已有 |
| 🟢 低 | `btc_relative_strength` | 有效但与 cross_sectional_momentum 部分重叠 | 已有 |
| 🟢 低 | `cumulative_delta_trend` | 有效但依赖 taker_flow 质量 | 已有 |
| 🟢 低 | `correlation_regime` | 偏 meta，需要 cross-sectional 基础稳定后再加 | 已有 |
| 🟢 低 | `downside_vol_skew` | 有意义但与 volatility_regime 部分相关 | 已有 |
| 🔵 研究 | `higher_tf_level_proximity` | 有效但实现较复杂，需 weekly resample 逻辑 | 已有 |
| 🔵 研究 | `return_autocorrelation` | 偏 regime detector，不直接输出方向信号 | 已有 |
| 🔵 研究 | `funding_oi_composite` | 与 funding_zscore + oi_divergence 有相关性，需消重 | 已有 |
| 🔵 研究 | `session_bias` | 需要大量历史数据验证，权重应极低 | 已有 |

---

## 八、集成到现有框架的注意事项

1. **接口一致性**：所有新因子返回 `FactorObservation`（`score`, `confidence`, `direction`, `reason_code`），
   得分在 `[-1, 1]`，置信度在 `[0, 1]`，向后平移 1 bar（避免未来泄漏）。

2. **Regime 调整**：建议将 `volatility_of_volatility` 和 `correlation_regime` 作为
   `RegimeAwareSignalMixer.classify_regime()` 的新 regime 类别（如 `unstable_regime`），
   统一降低所有因子的 regime 权重。

3. **消重检验**：新因子加入前，计算与现有因子的滚动相关性（Pearson），相关性 > 0.7 的
   不应重复添加，应选择信息量更高的一个。

4. **WFO 验证**：优先级 🔴 的因子加入后，必须重新跑 Walk-Forward Optimization（至少 3 折），
   确认 OOS Sharpe 不下降。

5. **默认权重 = 0**：新因子加入 `FACTOR_NAMES` 后，在 `config.py` 中初始权重设为 0，
   通过 Optuna 优化后才调整。与现有 `kline_volume_pattern` 和 `volatility_breakout_quality`
   的上线流程一致。
