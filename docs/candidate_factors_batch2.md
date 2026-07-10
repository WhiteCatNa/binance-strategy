# 候选因子 · 第二批（高确信度）

本批筛选标准更严：每个因子都要有**明确的经济学/统计学依据**、与现有因子**低相关**、在**多种市场状态下稳健**。分四类，共 8 个。

约定同现有 `FactorLibrary`：`score ∈ [-1, 1]`（正=看多），`confidence ∈ [0, 1]`，`reason_code` 为字符串，输出前统一 `.shift(1)` 防止未来函数。

---

## 一、统计学 regime 检测（元信号，决定该给谁加权）

### 1. `hurst_exponent` — 赫斯特指数
**依据**：R/S 分析度量收益率的长记忆性。H > 0.5 → 趋势持续（动量有效）；H < 0.5 → 均值回归（反转有效）；H ≈ 0.5 → 随机游走。这是一个**元因子**：它不直接给方向，而是告诉 mixer 当前该重仓动量类还是反转类因子。

**数据**：仅 `close`。

**实现要点**：
```
对数收益 r，滚动窗口 W（如 168=7d）
对多个子区间长度 n 计算 R/S = range(累积离差) / std
H = log(R/S) 对 log(n) 回归的斜率
score = tanh((H - 0.5) * 4)   # >0 趋势, <0 反转
confidence = |H - 0.5| * 2
```
**与现有因子关系**：`return_autocorrelation`（批1）只看 lag-1，Hurst 用多尺度 R/S，更稳健。可作为 regime 分类器的输入，替代/增强 `classify_regime`。

### 2. `variance_ratio` — 方差比检验
**依据**：Lo-MacKinlay (1988)。VR(k) = Var(k期收益) / (k × Var(1期收益))。VR > 1 → 收益正自相关（动量）；VR < 1 → 负自相关（反转）。比 Hurst 更有明确的统计检验（可算 z 统计量判显著性）。

**数据**：仅 `close`。

**实现要点**：
```
r = 对数收益
对 k ∈ {2, 4, 8} 计算 VR(k)，滚动窗口 W
score = tanh((mean(VR) - 1) * 3)
confidence = 用 M2 统计量的 |z| / 2，clip[0,1]  # 显著性即置信度
```
**与现有因子关系**：和 `hurst_exponent` 是互补的两种测度，可取二者一致时才触发（降噪）。二者都属"该信谁"的元信号，**不应**直接进方向打分，建议接到 mixer 的 regime 权重上。

---

## 二、微结构 / 流动性（决定信号质量与可执行性）

### 3. `amihud_illiquidity` — Amihud 非流动性
**依据**：Amihud (2002)。ILLIQ = |return| / dollar_volume，衡量单位成交额造成的价格冲击。高 ILLIQ = 市场薄、滑点大、信号质量差。用于**降低薄市中的仓位/置信度**，而非直接给方向。

**数据**：`close`, `volume`（dollar_volume ≈ close × volume）。

**实现要点**：
```
illiq = |pct_change| / (close * volume)
rank = illiq 的滚动百分位（zscore_window）
score = 0（本身不给方向）
confidence = 1 - rank   # 流动性越好置信度越高，用作其他因子的乘子
reason: thin_liquidity / normal_liquidity / deep_liquidity
```
**用法**：作为**质量闸门**乘到 `combined_confidence` 上，或单独作为仓位缩放器。这是最容易被忽视但对实盘最有用的一类。

### 4. `roll_spread` — Roll 有效价差估计
**依据**：Roll (1984)。有效买卖价差 ≈ 2√(−Cov(Δp_t, Δp_{t−1}))，当相邻价格变动负相关时成立。价差高 = 交易成本高 = 反转类因子要更大的触发阈值才划算。

**数据**：仅 `close`。

**实现要点**：
```
dp = close.diff()
cov = dp 与 dp.shift(1) 的滚动协方差
spread = 2 * sqrt(-cov.clip(upper=0)) / close
rank = spread 滚动百分位
confidence = 1 - rank，作为反转类因子的成本闸门
```
**与现有因子关系**：和 `amihud` 都是成本/质量类，二者可合成一个 `execution_quality` 复合闸门。

---

## 三、经典技术信号（未入库、研究充分）

### 5. `rsi_divergence` — RSI 背离
**依据**：价格创新低但 RSI 未创新低（底背离，看多）；价格创新高但 RSI 未创新高（顶背离，看空）。是动量衰竭的经典领先信号，`indicators.py` 已有 `rsi()` 可直接复用。

**数据**：`close`（RSI 已有函数）。

**实现要点**：
```
在滚动窗口内找 price 的 swing low/high 与 RSI 对应值
底背离: price_low2 < price_low1 且 rsi_low2 > rsi_low1 → score>0
顶背离: price_high2 > price_high1 且 rsi_high2 < rsi_high1 → score<0
confidence 用背离幅度归一化
```
**注意**：swing 检测要用 `.shift()` 确认过的极值点，避免未来函数。这是本批实现最需小心防泄漏的一个。

### 6. `macd_histogram_acceleration` — MACD 柱状加速度
**依据**：`indicators.py` 已有 `macd()`。柱状图的**变化率**（二阶导）比金叉/死叉更早反映动量拐点。柱状连续放大 = 动量加速；连续收缩 = 动量衰减（即使还没变号）。

**数据**：`close`。

**实现要点**：
```
_, _, hist = macd(close)
accel = hist.diff()
score = tanh(zscore(accel, window) / 2)
confidence = |zscore| / 2.5
```
**与现有因子关系**：`trend_alignment` 给趋势方向，本因子给**趋势的边际变化**，正交性好。

---

## 四、衍生品定位（crypto 特有 alpha）

### 7. `basis_carry_risk_adjusted` — 风险调整套利收益
**依据**：funding_rate / realized_vol，即"每单位波动的资金费收益"（carry 的夏普）。高正 carry + 低波动 = 优质做空 perp / 收 carry 机会。与 `funding_zscore` 不同：后者按自身历史标准化，本因子按**当前风险**标准化。

**数据**：`funding_rate`, `close`（算 realized vol）。

**实现要点**：
```
carry = funding_rate（年化）
vol = realized_volatility(returns, window, annualization)
ratio = carry / vol.replace(0, nan)
score = -tanh(ratio * k)   # 正 carry → 拥挤多头 → 偏空，与现有 funding 逻辑一致
confidence = |ratio| 归一化
```

### 8. `oi_saturation` — 持仓量饱和度
**依据**：open_interest / rolling_max(open_interest, 30-60d)。OI 逼近历史高位 = 定位拥挤、杠杆堆积，反转/去杠杆风险高。与 `open_interest_divergence`（看 OI 变化方向）不同，本因子看**绝对水平的极端度**。

**数据**：`open_interest`。

**实现要点**：
```
oi = open_interest
rank = oi 在滚动窗口的百分位
saturation = rank
# 高饱和 + 强动量同向 → 衰竭警告，方向取动量反向
score = where(rank>0.9, -sign(price_momentum)*(rank-0.9)*10, 0)
confidence = rank when extreme
```

---

## 优先级建议（本批）

**第一梯队（立即做，实盘价值最高）**
1. `amihud_illiquidity` — 质量闸门，只用 OHLCV，防止在薄市里被打脸
2. `variance_ratio` — 严谨的动量/反转开关，直接改善 mixer 的 regime 加权
3. `basis_carry_risk_adjusted` — crypto 特有，和现有 funding 因子正交

**第二梯队（增量 alpha）**
4. `macd_histogram_acceleration` — 复用已有 `macd()`，实现最快
5. `oi_saturation` — 拥挤度预警
6. `hurst_exponent` — 和 variance_ratio 互为验证

**第三梯队（实现需谨慎防泄漏）**
7. `rsi_divergence` — swing 检测复杂，价值高但要仔细测试
8. `roll_spread` — 与 amihud 功能重叠，二选一或合成

---

## 关于"有效性"的三点提醒

1. **元信号 vs 方向信号要分开**：`hurst_exponent`、`variance_ratio` 不该直接进方向打分，应接到 `RegimeAwareSignalMixer` 的 regime 权重上——它们决定"信谁"，不决定"做多做空"。

2. **质量闸门是被低估的 alpha**：`amihud`、`roll_spread` 不产生信号，但能过滤掉低质量环境下的假信号，实盘夏普提升往往比新方向因子更大。

3. **上线前必须做的验证**：每个新因子都要过 (a) IC/IR 单因子检验，(b) 与现有 9 个因子的相关矩阵（>0.7 视为冗余），(c) walk-forward OOS 稳定性——沿用 `optimization_plan.md` 里的 phase-C 流程。

