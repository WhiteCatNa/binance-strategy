from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


def realized_volatility(returns: pd.Series, window: int, annualization: float) -> pd.Series:
    return returns.rolling(window).std(ddof=0) * np.sqrt(annualization)


def average_true_range(frame: pd.DataFrame, window: int) -> pd.Series:
    prev_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = losses.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast_line = ema(series, fast)
    slow_line = ema(series, slow)
    macd_line = fast_line - slow_line
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(series: pd.Series, window: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    middle = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=0)
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    return lower, middle, upper


def supertrend_direction(frame: pd.DataFrame, atr_window: int = 10, multiplier: float = 3.0) -> pd.Series:
    hl2 = (frame["high"] + frame["low"]) / 2.0
    atr = average_true_range(frame, atr_window).fillna(0.0)
    upper_band = hl2 + multiplier * atr
    lower_band = hl2 - multiplier * atr

    final_upper = upper_band.copy()
    final_lower = lower_band.copy()
    trend = pd.Series(1.0, index=frame.index, dtype=float)

    for i in range(1, len(frame)):
        prev_idx = frame.index[i - 1]
        idx = frame.index[i]
        close_prev = frame["close"].iloc[i - 1]
        close_now = frame["close"].iloc[i]

        if close_prev <= final_upper.loc[prev_idx]:
            final_upper.loc[idx] = min(upper_band.loc[idx], final_upper.loc[prev_idx])
        if close_prev >= final_lower.loc[prev_idx]:
            final_lower.loc[idx] = max(lower_band.loc[idx], final_lower.loc[prev_idx])

        if close_now > final_upper.loc[prev_idx]:
            trend.loc[idx] = 1.0
        elif close_now < final_lower.loc[prev_idx]:
            trend.loc[idx] = -1.0
        else:
            trend.loc[idx] = trend.loc[prev_idx]

    return trend.fillna(0.0)
