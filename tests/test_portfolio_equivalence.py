"""Equivalence checks: vectorized portfolio functions vs. reference loop implementations.

These reference implementations are the pre-optimization versions (scalar .loc loops).
They exist only to prove the numpy rewrites preserve exact numerical behavior.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from binance_futures_strategy.indicators import average_true_range
from binance_futures_strategy.portfolio import (
    apply_atr_trailing_stop,
    apply_correlation_exposure_cap,
    apply_drawdown_guard,
    apply_loss_streak_cooldown,
    apply_trade_quality_filters,
    smooth_rebalance,
)


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")


# ---- reference (original) implementations ----
def ref_smooth_rebalance(target_position, smoothing, min_trade_threshold):
    smoothed = target_position.copy().astype(float)
    previous = 0.0
    for idx, target in smoothed.items():
        adjusted = previous + smoothing * (target - previous)
        if abs(adjusted - previous) < min_trade_threshold:
            adjusted = previous
        smoothed.loc[idx] = adjusted
        previous = adjusted
    return smoothed


def ref_drawdown_guard(desired_position, pnl_returns, max_drawdown_limit, cooldown_bars):
    equity_curve = (1.0 + pnl_returns.fillna(0.0)).cumprod()
    rolling_peak = equity_curve.cummax().replace(0.0, np.nan)
    drawdown = equity_curve / rolling_peak - 1.0
    guarded = desired_position.copy()
    cooldown = 0
    for idx in guarded.index:
        if cooldown > 0:
            guarded.loc[idx] = 0.0
            cooldown -= 1
            continue
        if drawdown.loc[idx] <= -max_drawdown_limit:
            guarded.loc[idx] = 0.0
            cooldown = cooldown_bars
    return guarded


def ref_loss_streak(desired_position, pnl_returns, loss_streak_limit, cooldown_bars):
    guarded = desired_position.copy().astype(float)
    streak = 0
    cooldown = 0
    for idx in guarded.index:
        pnl = float(pnl_returns.reindex(guarded.index).fillna(0.0).loc[idx])
        if cooldown > 0:
            guarded.loc[idx] = 0.0
            cooldown -= 1
        if pnl < 0.0:
            streak += 1
        else:
            streak = 0
        if streak >= loss_streak_limit:
            cooldown = cooldown_bars
            streak = 0
    return guarded.fillna(0.0)


def ref_trade_quality(target_position, confidence, expected_edge, cost_rate, min_holding_bars,
                      max_turnover_per_bar, low_confidence_threshold, low_confidence_scale):
    aligned_confidence = confidence.reindex(target_position.index).fillna(0.0).clip(0.0, 1.0)
    aligned_edge = expected_edge.reindex(target_position.index).fillna(0.0)
    scaled_target = target_position.copy().astype(float)
    scaled_target.loc[aligned_confidence < low_confidence_threshold] *= low_confidence_scale
    filtered = scaled_target.copy()
    previous = 0.0
    holding_bars = 0
    for idx, desired_value in scaled_target.items():
        desired = float(desired_value)
        if abs(desired - previous) > 1e-12:
            if abs(aligned_edge.loc[idx]) < cost_rate and abs(desired) > abs(previous):
                desired = previous
            if previous != 0.0 and desired != 0.0 and np.sign(previous) != np.sign(desired) and holding_bars < min_holding_bars:
                desired = previous
        delta = desired - previous
        if abs(delta) > max_turnover_per_bar:
            desired = previous + np.sign(delta) * max_turnover_per_bar
        filtered.loc[idx] = desired
        if abs(desired) < 1e-12:
            holding_bars = 0
        elif previous != 0.0 and np.sign(previous) == np.sign(desired):
            holding_bars += 1
        else:
            holding_bars = 1
        previous = desired
    return filtered.fillna(0.0)


def ref_atr_stop(position, frame, atr_window, atr_multiplier):
    atr = average_true_range(frame, atr_window).bfill().fillna(0.0)
    close = frame["close"]
    stopped = position.copy().astype(float)
    live_position = 0.0
    stop_level = np.nan
    for idx in stopped.index:
        target = float(position.loc[idx])
        price = float(close.loc[idx])
        atr_value = float(atr.loc[idx])
        if abs(target) < 1e-12:
            live_position = 0.0
            stop_level = np.nan
            stopped.loc[idx] = 0.0
            continue
        direction = np.sign(target)
        if live_position == 0.0 or np.sign(live_position) != direction:
            live_position = target
            stop_level = price - direction * atr_multiplier * atr_value
            stopped.loc[idx] = target
            continue
        if direction > 0:
            stop_level = max(float(stop_level), price - atr_multiplier * atr_value)
            if price <= stop_level:
                live_position = 0.0
                stop_level = np.nan
                stopped.loc[idx] = 0.0
            else:
                live_position = target
                stopped.loc[idx] = target
            continue
        stop_level = min(float(stop_level), price + atr_multiplier * atr_value)
        if price >= stop_level:
            live_position = 0.0
            stop_level = np.nan
            stopped.loc[idx] = 0.0
        else:
            live_position = target
            stopped.loc[idx] = target
    return stopped


def test_smooth_rebalance_matches_reference():
    rng = np.random.default_rng(0)
    idx = _index(500)
    target = pd.Series(rng.normal(0, 0.5, 500), index=idx)
    a = smooth_rebalance(target, smoothing=0.35, min_trade_threshold=0.03)
    b = ref_smooth_rebalance(target, smoothing=0.35, min_trade_threshold=0.03)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_drawdown_guard_matches_reference():
    rng = np.random.default_rng(1)
    idx = _index(500)
    pnl = pd.Series(rng.normal(0, 0.01, 500), index=idx)
    desired = pd.Series(1.0, index=idx)
    a = apply_drawdown_guard(desired, pnl, max_drawdown_limit=0.02, cooldown_bars=48)
    b = ref_drawdown_guard(desired, pnl, max_drawdown_limit=0.02, cooldown_bars=48)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_loss_streak_matches_reference():
    rng = np.random.default_rng(2)
    idx = _index(500)
    pnl = pd.Series(rng.normal(0, 0.01, 500), index=idx)
    desired = pd.Series(1.0, index=idx)
    a = apply_loss_streak_cooldown(desired, pnl, loss_streak_limit=5, cooldown_bars=6)
    b = ref_loss_streak(desired, pnl, loss_streak_limit=5, cooldown_bars=6)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_trade_quality_matches_reference():
    rng = np.random.default_rng(3)
    idx = _index(500)
    target = pd.Series(rng.normal(0, 0.6, 500), index=idx)
    confidence = pd.Series(rng.random(500), index=idx)
    edge = pd.Series(rng.random(500) * 0.001, index=idx)
    kwargs = dict(cost_rate=0.0005, min_holding_bars=2, max_turnover_per_bar=0.6,
                  low_confidence_threshold=0.15, low_confidence_scale=0.75)
    a = apply_trade_quality_filters(target, confidence, edge, **kwargs)
    b = ref_trade_quality(target, confidence, edge, **kwargs)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_atr_stop_matches_reference():
    rng = np.random.default_rng(4)
    idx = _index(500)
    price = 100 + np.cumsum(rng.normal(0, 1, 500))
    frame = pd.DataFrame({
        "open": price, "high": price + np.abs(rng.normal(0, 1, 500)),
        "low": price - np.abs(rng.normal(0, 1, 500)), "close": price,
        "volume": rng.random(500) * 1000,
    }, index=idx)
    position = pd.Series(np.where(rng.random(500) > 0.5, 1.0, -1.0), index=idx)
    position[rng.random(500) < 0.2] = 0.0
    a = apply_atr_trailing_stop(position, frame, atr_window=24, atr_multiplier=2.4)
    b = ref_atr_stop(position, frame, atr_window=24, atr_multiplier=2.4)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_correlation_cap_matches_reference():
    rng = np.random.default_rng(5)
    idx = _index(400)
    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
    base = rng.normal(0, 0.01, (400, 1))
    returns = pd.DataFrame(base + rng.normal(0, 0.003, (400, 4)), index=idx, columns=symbols)
    positions = pd.DataFrame(rng.choice([-0.8, 0.8], size=(400, 4)), index=idx, columns=symbols)
    a = apply_correlation_exposure_cap(positions, returns, 1.2, 0.5, 168)
    b = ref_correlation_cap(positions, returns, 1.2, 0.5, 168)
    pd.testing.assert_frame_equal(a, b, check_names=False)


def ref_correlation_cap(position_frame, return_frame, max_correlated_gross_exposure, correlation_threshold, window):
    from binance_futures_strategy.portfolio import _mean_pairwise_correlation
    capped = position_frame.copy().astype(float).fillna(0.0)
    lagged_returns = return_frame.reindex(capped.index).shift(1).fillna(0.0)
    min_periods = min(window, max(2, window // 3))
    rolling_corr = lagged_returns.rolling(window=window, min_periods=min_periods).corr()
    for idx in capped.index:
        try:
            corr_matrix = rolling_corr.loc[idx]
        except KeyError:
            continue
        row = capped.loc[idx].copy()
        for side in (1.0, -1.0):
            side_symbols = row.index[np.sign(row) == side].tolist()
            if len(side_symbols) < 2:
                continue
            side_gross = float(row[side_symbols].abs().sum())
            if side_gross <= max_correlated_gross_exposure:
                continue
            side_corr = corr_matrix.reindex(index=side_symbols, columns=side_symbols).astype(float)
            mean_corr = _mean_pairwise_correlation(side_corr)
            if mean_corr < correlation_threshold:
                continue
            scale = max_correlated_gross_exposure / side_gross
            row.loc[side_symbols] = row.loc[side_symbols] * scale
        capped.loc[idx] = row
    return capped.fillna(0.0)
