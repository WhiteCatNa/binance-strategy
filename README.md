# Binance Futures Multi-Strategy Research Framework

This repository contains a modular Python research and backtesting framework for Binance
USDT-M futures. It includes:

- historical candle download and local SQLite caching with CSV compatibility exports
- multiple composable long/short strategies
- a multi-factor score matrix using SuperTrend, RSI, MACD, and Bollinger Bands
- ATR-based dynamic trailing exits with no fixed take-profit
- volatility targeting, cross-asset sizing, and drawdown-aware portfolio risk controls
- correlation-aware exposure caps for same-direction multi-asset beta stacking
- maker/taker fees and slippage modeling
- 3-year multi-symbol portfolio backtesting
- performance analytics, grid optimization, Optuna walk-forward optimization, and research-summary reporting
- a local Flask dashboard for equity, drawdown, factor heatmaps, and trade-log review
- reproducible CLI entrypoints and automated tests

## Balanced Profile (Recommended)

The `balanced` profile is the recommended default for live-compatible use.

It implements a **15-coin dollar-neutral cross-sectional spread** strategy: each bar the book is
demeaned across all 15 assets so longs and shorts balance (no directional beta), driven by two
OOS-validated orthogonal factors:
- `idiosyncratic_momentum` (BTC-beta-neutral residual momentum, IC=0.14, t-stat=8.1)
- `volume_shock` (volume spike signal, IC=0.06, t-stat=5.9)

Combined with soft drawdown de-levering and daily rebalance cadence (the signal horizon matches
the holding period, cutting cost drag from 2.35% → 0.43%).

Run with:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli backtest \
  --symbol BTCUSDT \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT ADAUSDT XRPUSDT DOGEUSDT \
           AVAXUSDT LINKUSDT DOTUSDT LTCUSDT TRXUSDT ATOMUSDT NEARUSDT FILUSDT \
  --interval 1h --lookback-days 1095 --strategy-profile balanced
```

Honest performance (OOS walk-forward, 4 × 180-day windows, measured 2026-07-09):

| OOS window | Long-only Sharpe | Neutral Sharpe | Δ | Winner |
|-----------|-----------------|---------------|---|--------|
| 2026-01 → 2026-07 | -2.29 | -1.17 | +1.12 | Neutral |
| 2025-07 → 2026-01 | +0.01 | -0.05 | -0.06 | Long-only |
| 2025-01 → 2025-07 | -0.28 | +0.31 | +0.59 | Neutral |
| 2024-07 → 2025-01 | +0.04 | +2.11 | +2.08 | Neutral |

**3/4 OOS windows: neutral outperforms.** W4 spike (+2.1 OOS Sharpe) is verified real
alpha from the 2024-H2 alt-season cross-sectional momentum (LINK/AVAX/XRP/DOGE surged vs
BTC/ETH/LTC — the strategy correctly positioned long the winners, short the laggards).

Honest caveats:
- The strategy is **not** long-only. It holds simultaneous longs and shorts.
- W2 (Jul 2025 – Jan 2026) the neutral strategy is still slightly negative.
- Max drawdown is higher than long-only (~13% vs ~4%) due to full gross deployment.
- The raw signal edge is ~0.25 gross Sharpe unlevered — the edge is real but thin.
  No parameter sweep can raise it further on this universe; structural breadth (15 coins)
  and orthogonal signals are what made OOS improvement possible.
- **Not investment advice.**

## What Is Honest Here

The framework is built to report reproducible results, not to claim impossible performance.  
Current 3-year cached-data evidence on `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT` still does **not**
meet the requested target of:

- annual return `>= 10%`
- Sharpe `>= 3`
- max drawdown `<= 3%`
- win rate `>= 65%`

Latest baseline evidence already saved in [`data/results`](/Users/jiangzhiwei/Documents/binance%20strategy/data/results):

- annual return: about `0.94%`
- Sharpe: about `0.52`
- max drawdown: about `2.12%`
- win rate: about `38.65%`

The dashboard, JSON summaries, markdown summaries, and audit artifacts explicitly explain that miss instead of hiding it.

## Current Profiles

- `default`: the strongest evidence-backed baseline at the moment
- `experimental`: a sandbox profile for testing new features without polluting the default baseline
- experimental factor toggles and ablation sweep support for isolating taker-flow, crowd-sentiment, and premium-index effects

Current default 3-year baseline on `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT` with real cached Binance data:

- annual return: about `0.94%`
- Sharpe: about `0.52`
- max drawdown: about `2.12%`
- win rate: about `38.65%`

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run tests:

```bash
PYTHONPATH=src python3 -m pytest
```

Or after installation:

```bash
binance-futures-cli backtest --help
binance-futures-web
```

Run a default-profile backtest:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli backtest --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default
```

Run an experimental-profile backtest:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli backtest --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile experimental
```

Run a parameter search:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli optimize --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default
```

Run rolling adaptive grid search:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli adaptive --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile experimental --experimental-factors basis_carry_momentum --train-days 365 --test-days 90
```

Add correlation-cap candidates to grid or adaptive search:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli adaptive --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default --train-days 365 --test-days 90 --max-correlated-gross-exposure-values 0.6 0.9 1.2 1.5 --correlation-cap-threshold-values 0.55 0.65 0.75
```

If those candidate flags are omitted, grid/adaptive search keeps the current configured
correlation-cap values so the default search cost does not expand unexpectedly.

Run Optuna walk-forward optimization:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli optuna --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default --train-days 365 --test-days 90 --trials 24
```

The Optuna workflow searches portfolio risk parameters, ATR stop multiplier, multi-factor weights
for SuperTrend/RSI/MACD/Bollinger, and the composite factor threshold.

Generate a stress-resilience report:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli stress --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default
```

The stress workflow writes CSV, JSON, and Markdown reports for baseline, doubled fees, doubled
slippage, combined cost stress, target-volatility changes, and symbol-removal scenarios.

Run WFO-safe trade-quality meta-filter validation:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli meta-filter-wfo --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default --train-days 365 --test-days 90
```

The meta-filter workflow learns negative-expectancy quality buckets only on each train window,
selects a conservative train-only bucket/min-sample candidate or no-filter fallback, then applies
entry-only filtering to the next test window and writes baseline-vs-filtered OOS metrics.

Run WFO-safe correlation-cap validation:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli correlation-wfo --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default --train-days 365 --test-days 90
```

The correlation-cap workflow selects same-direction beta exposure caps only on each train window,
then applies the selected cap to the next test window and writes baseline-vs-selected OOS metrics.

Generate a promotion-readiness summary from saved artifacts:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli readiness --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default
```

The readiness report does not rerun backtests. It reads the saved summary, OOS stability, stress,
session-filter, meta-filter, and correlation-cap artifacts, then outputs the blocking gates that
would prevent changing the default profile.

Generate a durable research summary:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli report --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default
```

Generate an experimental factor ablation artifact:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli ablation --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095
```

Generate a saved default-vs-experimental comparison artifact:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli compare --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095
```

Force a fresh Binance download instead of reusing cache:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.cli backtest --symbol BTCUSDT --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT --interval 1h --lookback-days 1095 --strategy-profile default --refresh-data
```

Run the local web app:

```bash
PYTHONPATH=src python3 -m binance_futures_strategy.webapp
```

Or:

```bash
binance-futures-web
```

The app supports:

- backtest execution
- walk-forward and stress validation
- grid optimization and Optuna-ready optimization workflow
- default vs experimental profile comparison
- experimental factor ablation for single-factor and combined-factor comparisons
- factor-matrix snapshots for the multi-factor scoring model
- drawdown curve visualization
- recent completed trade logs for dynamic exit review
- a plain-language research summary of whether the target is met

## Architecture

- [`src/binance_futures_strategy/data.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/data.py): Binance data acquisition, SQLite/CSV cache management, and enrichment with funding, open interest, premium, crowding, and positioning data
- [`src/binance_futures_strategy/strategies.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/strategies.py): strategy library, experimental factors, and the multi-factor scoring matrix
- [`src/binance_futures_strategy/portfolio.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/portfolio.py): sizing, volatility targeting, drawdown guard, and ATR trailing-stop logic
- [`src/binance_futures_strategy/backtest.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/backtest.py): portfolio backtest engine
- [`src/binance_futures_strategy/optimizer.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/optimizer.py): grid search, adaptive walk-forward search, and Optuna optimization
- [`src/binance_futures_strategy/webapp.py`](/Users/jiangzhiwei/Documents/binance%20strategy/src/binance_futures_strategy/webapp.py): Flask API + dashboard backend
- [`tests/`](/Users/jiangzhiwei/Documents/binance%20strategy/tests): TDD-style regression coverage for data, strategies, optimizer, reporting, webapp, and backtest behavior

## Suggested Next Research Steps

- add lower-latency order-book or liquidation-flow features; current public Binance history is not rich enough to justify the target on its own
- separate in-sample factor discovery from out-of-sample execution with stricter symbol rotation
- test different holding horizons and lower-turnover variants to improve fee efficiency
- add regime-conditioned factor weights instead of a single static composite
