# 候选因子 · 第三批（新领域，避免与批 1/2 冗余）

前两批已覆盖：动量/趋势方向、资金费率、OI、成交量背离、跨截面、regime 元信号（Hurst/VR）、流动性闸门、经典技术信号。

本批刻意开辟**新赛道**，主线五条：趋势质量、crypto 结构性红利、高效波动率估计、高阶矩、跨资产领先滞后。共 9 个。约定同前：`score ∈ [-1,1]`，`confidence ∈ [0,1]`，输出前 `.shift(1)` 防泄漏。

---

## 一、趋势质量（正交于趋势方向）

### 1. `kaufman_efficiency_ratio` — 考夫曼效率比
**依据**：ER = |净位移| / Σ|逐bar位移|，∈[0,1]。ER→1 = 干净单边趋势；ER→0 = 来回震荡。它不给方向，只给**趋势的"纯度"**——是 `trend_alignment` 的天然乘子：趋势方向 × 效率 = 可交易的趋势。

**数据**：仅 `close`。

**实现要点**：
```
net = |close - close.shift(n)|
path = |close.diff()|.rolling(n).sum()
er = net / path.replace(0, nan)          # n 如 24
score = 0（元信号，不给方向）
confidence = er                          # 作为 trend 类因子的质量乘子
reason: clean_trend / choppy
```
**与已有区别**：Hurst/VR 判"该信动量还是反转"，ER 判"当前趋势值不值得追"，粒度更细、响应更快。

### 2. `kama_slope` — 自适应均线斜率
**依据**：KAMA 用 ER 动态调整平滑系数——趋势里快、噪声里慢。其斜率比固定 EMA 更少假拐点。

**数据**：仅 `close`。

**实现要点**：
```
sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2   # fast=2/(2+1), slow=2/(30+1)
kama[t] = kama[t-1] + sc * (close - kama[t-1])
slope = kama.diff() / close
score = tanh(zscore(slope, W) / 2)
confidence = er（斜率在干净趋势里才可信）
```

---

## 二、Crypto 结构性红利（真·结构性低效）

### 3. `time_to_funding` — 距资金费结算的相位
**依据**：永续每 8h 结算一次（UTC 00/08/16）。结算前多空为**规避/收取**资金费会调仓，结算后有释放，存在可复现的相位性价格行为。这是纯 crypto、股票没有的结构性 edge。

**数据**：时间戳 + `funding_rate`。

**实现要点**：
```
hours_to = (8 - (utc_hour % 8))          # 距下次结算小时数
沉重正 funding 且逼近结算 → 多头有动机结算前减仓 → 短空偏置
score = -sign(funding_rate) * proximity_weight(hours_to)
confidence = |funding_rate| 归一化 * proximity
reason: pre_funding_crowded_long / pre_funding_crowded_short / post_funding
```
**注意**：这是 8h 周期效应，务必用 walk-forward 确认它不是某段行情的偶然。

### 4. `funding_dispersion` — 篮子内资金费离散度
**依据**：跨截面因子。当某币 funding 相对篮子（BTC/ETH/SOL/BNB）异常偏离，该 spread 存在均值回归。是 `funding_zscore`（按自身历史）之外的**横向**维度。

**数据**：全篮子 `funding_rate`（走 `CrossSectionalFactorLibrary`）。

**实现要点**：
```
每根bar: z = (coin_funding - basket_median) / basket_std
score = -tanh(z / 2)                     # 相对篮子过贵 → 偏空该币
confidence = |z| / 2.5
```

---

## 三、更高效的波动率估计（改善所有下游 vol 缩放）

### 5. `yang_zhang_volatility` — Yang-Zhang 波动率
**依据**：用 OHLC 而非仅收盘，含隔夜跳空 + 日内漂移无偏项，比 close-to-close 效率高约 5–8 倍（同样窗口更少噪声）。可直接替换 `volatility_regime` 的输入，提升所有 vol 相关判断。

**数据**：`open, high, low, close`。

**实现要点**：
```
σ²_YZ = σ²_overnight + k·σ²_open + σ²_RS   # RS = Rogers-Satchell
rank = σ_YZ 的滚动百分位
score = 同 volatility_regime 逻辑（高波动降分）
confidence = |rank - 0.5| * 2
```
**建议**：与其新增因子，不如作为 `indicators.py` 的新函数升级现有 `realized_volatility`。

### 6. `jump_detection` — 跳跃识别（Bipower Variation）
**依据**：Barndorff-Nielsen & Shephard。RV（已实现方差）− BV（双幂变差）≈ 跳跃部分。区分"连续波动"与"跳跃"很关键：跳跃后的行为（延续 vs 回补）与普通高波动不同。

**数据**：`close`。

**实现要点**：
```
RV = Σ r²;  BV = (π/2) Σ |r_t||r_{t-1}|
jump = (RV - BV).clip(lower=0)
score = -tanh(jump_zscore)               # 大跳后偏均值回归（可选方向）
confidence = jump / RV                   # 跳跃占比
reason: jump_up / jump_down / continuous
```

---

## 四、高阶矩（风险溢价维度）

### 7. `realized_skewness` — 已实现偏度
**依据**：滚动窗口收益的三阶矩。crypto 里负偏（左尾厚）预示崩盘风险；横截面上**低偏度币种有正的偏度风险溢价**。这是与波动率完全正交的风险维度。

**数据**：`close`。

**实现要点**：
```
skew = returns.rolling(W).skew()         # W 如 168
score = tanh(skew * k)                   # 正偏 → 右尾 → 温和看多（或反向，需实证）
confidence = |skew| 归一化 * (样本量足够)
reason: left_tail_crash_risk / right_tail_lottery / symmetric
```
**注意**：方向符号需用 IC 检验定，别拍脑袋。可同时输出 `realized_kurtosis` 判尾部厚度。

---

## 五、跨资产 & 微结构（预测性 + 深度）

### 8. `btc_lead_lag` — BTC 领先效应
**依据**：BTC 是市场 beta 龙头，山寨收益常滞后 BTC N 根 bar。用 BTC 的近期收益预测其他币的下一步，是有方向的**跨资产预测**信号（区别于 `cross_sectional_momentum` 的同期排名）。

**数据**：全篮子 `close`（BTC 必须在列）。

**实现要点**：
```
btc_ret = btc_close.pct_change(k)
对每个非 BTC 币: score = tanh(beta * btc_ret.shift(lag) * k2)
lag 用滚动互相关估计最优滞后（1–3 bar）
confidence = |滚动 corr(coin, btc_lagged)|
```
**防泄漏**：只用 `.shift(lag>=1)` 的 BTC 收益，绝不用当期。

### 9. `kyle_lambda` — 价格冲击系数
**依据**：Kyle (1985)。把收益对**带符号成交量**（taker flow）回归，斜率 λ = 单位净流造成的价格冲击 = 市场深度/知情交易强度。λ 高 = 少量流即推动价格 = 存在知情交易/深度薄。

**数据**：`close`, `taker_flow_imbalance`（已有）, `volume`。

**实现要点**：
```
signed_vol = taker_flow_imbalance * volume
λ = 滚动 Cov(return, signed_vol) / Var(signed_vol)
score = 0（元/质量信号）或 sign 用于判知情方向
confidence = λ 的滚动百分位（深度差 → 降低其他信号仓位）
```
**与 amihud 区别**：amihud 用 |return|/volume（无方向、无回归），Kyle λ 是**带符号回归斜率**，能分辨知情买/卖，信息量更大。

---

## 优先级建议（本批）

**第一梯队（新颖 × 实盘价值高）**
1. `kaufman_efficiency_ratio` — 趋势质量乘子，只用 close，立刻能给 `trend_alignment` 加质量维度
2. `time_to_funding` — 纯 crypto 结构性红利，别家没有，成本低
3. `yang_zhang_volatility` — 建议直接升级 `indicators.py`，改善全部下游

**第二梯队（正交新维度）**
4. `realized_skewness` — 与 vol 正交的风险维度
5. `btc_lead_lag` — 跨资产预测，走已有 cross-sectional 框架
6. `funding_dispersion` — funding 的横向维度

**第三梯队（深度/研究向）**
7. `kyle_lambda` — 比 amihud 更强的微结构信号，但需要 taker 数据质量高
8. `jump_detection` — 跳跃 vs 连续波动，研究价值高
9. `kama_slope` — 依赖 ER，可与 #1 打包

---

## 三批因子总览（去重视角）

到目前为止三批共提出 **32 个候选因子**，按信息来源归类，方便你判断组合冗余：

| 信息源 | 因子 |
|--------|------|
| 纯价格/趋势 | absolute_momentum*, trend_alignment*, return_autocorrelation, hurst, variance_ratio, ER, kama_slope, macd_accel |
| 波动率 | volatility_regime*, vol_of_vol, downside_skew, yang_zhang, jump, realized_skewness |
| 成交量/flow | taker_flow*, kline_volume*, vol_price_divergence, cum_delta, kyle_lambda, amihud, roll_spread |
| 资金费/基差 | funding*, premium*, funding_momentum, basis_carry, funding_dispersion, time_to_funding |
| OI | oi_divergence*, oi_accel, oi_saturation |
| 跨截面/跨资产 | cross_sectional_momentum*, cross_sectional_spread*, btc_relative, btc_lead_lag, market_breadth, correlation_regime |
| 价格结构/水平 | vwap_deviation, higher_tf_level, candle_conviction, rsi_divergence, session_bias |

（* = 已在 `factors.py` 中实现）

**关键判断**：新增因子的价值 = 增量 IC × (1 − 与现有因子最大相关)。上线任何一个前，务必先跑与这 11 个已实现因子的相关矩阵，>0.7 的直接砍。质量闸门类（amihud/roll/kyle/ER）例外——它们不追求方向 IC，追求的是过滤假信号后的夏普提升。
