import numpy as np
import pandas as pd

from binance_futures_strategy.analytics import (
    compute_metrics,
    extract_closed_trades,
)


def test_extract_closed_trades_long_round() -> None:
    close = pd.Series([100.0, 110.0, 120.0, 130.0], index=pd.RangeIndex(4))
    position = pd.Series([0.0, 1.0, 1.0, 0.0], index=pd.RangeIndex(4))
    trades = extract_closed_trades(position, close, symbol="TEST")
    assert len(trades) == 1
    trade = trades[0]
    assert trade.side == "long"
    assert trade.entry_price == 110.0
    assert trade.exit_price == 130.0
    # (130/110 - 1) for a long.
    assert trade.pnl_pct == (130.0 / 110.0 - 1.0)
    assert trade.holding_bars == 2


def test_extract_closed_trades_reversal_opens_new_round() -> None:
    close = pd.Series([100.0, 100.0, 90.0, 80.0], index=pd.RangeIndex(4))
    position = pd.Series([0.0, 1.0, -1.0, 0.0], index=pd.RangeIndex(4))
    trades = extract_closed_trades(position, close, symbol="TEST")
    # Long round closes on reversal at bar 2, short round opens same bar and closes at bar 3.
    assert [t.side for t in trades] == ["long", "short"]
    long_trade, short_trade = trades
    assert long_trade.pnl_pct == (90.0 / 100.0 - 1.0)
    # Short profits as price falls 90 -> 80.
    assert short_trade.pnl_pct == (80.0 / 90.0 - 1.0) * -1.0
    assert short_trade.pnl_pct > 0.0


def test_trade_win_rate_differs_from_bar_hit_rate() -> None:
    close = pd.Series([100.0, 110.0, 105.0, 120.0, 120.0], index=pd.RangeIndex(5))
    position = pd.Series([1.0, 1.0, 1.0, 1.0, 0.0], index=pd.RangeIndex(5))
    returns = close.pct_change().fillna(0.0) * position.shift(1).fillna(0.0)
    trades = extract_closed_trades(position, close, symbol="TEST")
    metrics = compute_metrics(returns, periods_per_year=8760, initial_capital=1000.0, trades=trades)
    # One winning trade -> 100% trade win rate, but not every bar is positive.
    assert metrics.trade_count == 1
    assert metrics.win_rate == 1.0
    assert metrics.bar_hit_rate < 1.0


def test_standardized_sharpe_matches_manual_formula() -> None:
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.0004, 0.01, size=2000))
    metrics = compute_metrics(returns, periods_per_year=8760, initial_capital=1000.0)
    expected = (returns.mean() / returns.std(ddof=0)) * np.sqrt(8760)
    assert abs(metrics.sharpe - expected) < 1e-9


def test_compute_metrics_without_trades_falls_back_to_bar_hit_rate() -> None:
    returns = pd.Series([0.01, -0.02, 0.03, 0.0])
    metrics = compute_metrics(returns, periods_per_year=8760, initial_capital=1000.0)
    assert metrics.win_rate == metrics.bar_hit_rate
    assert metrics.trade_count == 0
