from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class ClosedTrade:
    """One completed holding round for a single asset (entry -> flat/reverse)."""

    symbol: str
    side: str
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    pnl_pct: float
    holding_bars: int


@dataclass(slots=True)
class BacktestMetrics:
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    ending_equity: float
    # Trade-level diagnostics (populated when trades are supplied to compute_metrics).
    bar_hit_rate: float = 0.0
    trade_count: int = 0
    avg_trade_pnl: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_holding_bars: float = 0.0


def extract_closed_trades(position: pd.Series, close: pd.Series, symbol: str = "") -> list[ClosedTrade]:
    """Split a per-asset position path into completed holding rounds.

    A trade opens when the position leaves flat (|pos| > eps) and closes when it
    returns to flat or reverses sign. On a reversal the closing bar immediately
    opens the opposite-side trade, mirroring the trade-log logic in the web app.
    """
    eps = 1e-12
    pos = position.to_numpy(dtype=float)
    px = close.to_numpy(dtype=float)
    trades: list[ClosedTrade] = []

    previous = 0.0
    entry_idx: int | None = None
    entry_price: float | None = None
    for i in range(len(pos)):
        current = float(pos[i])
        price = float(px[i])
        opening = abs(previous) < eps and abs(current) > eps
        closing = abs(previous) > eps and (abs(current) < eps or previous * current < 0.0)

        if closing and entry_idx is not None and entry_price is not None and entry_price != 0.0:
            side = "long" if previous > 0 else "short"
            direction = 1.0 if previous > 0 else -1.0
            pnl_pct = ((price / entry_price) - 1.0) * direction
            trades.append(
                ClosedTrade(
                    symbol=symbol,
                    side=side,
                    entry_index=entry_idx,
                    exit_index=i,
                    entry_price=entry_price,
                    exit_price=price,
                    pnl_pct=float(pnl_pct),
                    holding_bars=i - entry_idx,
                )
            )
            # Reversal reopens on the same bar; flat close clears the round.
            if abs(current) > eps:
                entry_idx = i
                entry_price = price
            else:
                entry_idx = None
                entry_price = None
        elif opening:
            entry_idx = i
            entry_price = price

        previous = current
    return trades


def compute_metrics(
    returns: pd.Series,
    periods_per_year: int,
    initial_capital: float,
    trades: list[ClosedTrade] | None = None,
) -> BacktestMetrics:
    clean = returns.fillna(0.0)
    equity_curve = initial_capital * (1.0 + clean).cumprod()
    total_return = equity_curve.iloc[-1] / initial_capital - 1.0
    years = max(len(clean) / periods_per_year, 1 / periods_per_year)
    annual_return = (1.0 + total_return) ** (1.0 / years) - 1.0
    annual_volatility = clean.std(ddof=0) * np.sqrt(periods_per_year)
    # Standard Sharpe: annualized mean of period returns over annualized volatility.
    mean_period = float(clean.mean())
    std_period = float(clean.std(ddof=0))
    sharpe = (mean_period / std_period) * np.sqrt(periods_per_year) if std_period > 0 else 0.0
    running_peak = equity_curve.cummax()
    drawdown = equity_curve / running_peak - 1.0
    bar_hit_rate = float((clean > 0).mean())

    if trades is not None:
        trade_pnls = np.array([trade.pnl_pct for trade in trades], dtype=float)
        holding = np.array([trade.holding_bars for trade in trades], dtype=float)
        trade_count = int(trade_pnls.size)
        wins = trade_pnls[trade_pnls > 0.0]
        losses = trade_pnls[trade_pnls < 0.0]
        win_rate = float(wins.size / trade_count) if trade_count else 0.0
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
        avg_trade_pnl = float(trade_pnls.mean()) if trade_count else 0.0
        avg_win = float(wins.mean()) if wins.size else 0.0
        avg_loss = float(losses.mean()) if losses.size else 0.0
        avg_holding_bars = float(holding.mean()) if trade_count else 0.0
    else:
        # Backward-compatible bar-level fallback (no per-asset positions available).
        win_rate = bar_hit_rate
        gross_profit = clean[clean > 0].sum()
        gross_loss = abs(clean[clean < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        trade_count = 0
        avg_trade_pnl = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        avg_holding_bars = 0.0

    return BacktestMetrics(
        annual_return=float(annual_return),
        annual_volatility=float(annual_volatility),
        sharpe=float(sharpe),
        max_drawdown=float(abs(drawdown.min())),
        win_rate=float(win_rate),
        profit_factor=float(profit_factor),
        ending_equity=float(equity_curve.iloc[-1]),
        bar_hit_rate=bar_hit_rate,
        trade_count=trade_count,
        avg_trade_pnl=avg_trade_pnl,
        avg_win=avg_win,
        avg_loss=avg_loss,
        avg_holding_bars=avg_holding_bars,
    )


def metrics_to_frame(metrics: BacktestMetrics) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metric": [
                "annual_return",
                "annual_volatility",
                "sharpe",
                "max_drawdown",
                "win_rate",
                "profit_factor",
                "ending_equity",
                "bar_hit_rate",
                "trade_count",
                "avg_trade_pnl",
                "avg_win",
                "avg_loss",
                "avg_holding_bars",
            ],
            "value": [
                metrics.annual_return,
                metrics.annual_volatility,
                metrics.sharpe,
                metrics.max_drawdown,
                metrics.win_rate,
                metrics.profit_factor,
                metrics.ending_equity,
                metrics.bar_hit_rate,
                metrics.trade_count,
                metrics.avg_trade_pnl,
                metrics.avg_win,
                metrics.avg_loss,
                metrics.avg_holding_bars,
            ],
        }
    )
