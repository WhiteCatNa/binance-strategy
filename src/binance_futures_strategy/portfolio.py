from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import average_true_range, realized_volatility


def combine_signals(signals: list[pd.Series]) -> pd.Series:
    if not signals:
        raise ValueError("At least one signal is required")
    aligned = pd.concat(signals, axis=1).fillna(0.0)
    combined = aligned.mean(axis=1)
    return combined.clip(-1.0, 1.0)


def apply_volatility_target(
    signal: pd.Series,
    returns: pd.Series,
    annualization: float,
    target_annual_volatility: float,
    max_leverage: float,
    window: int = 48,
) -> pd.Series:
    realized = realized_volatility(returns, window=window, annualization=annualization)
    scaler = target_annual_volatility / realized.replace(0.0, np.nan)
    scaled = signal * scaler.clip(upper=max_leverage)
    return scaled.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-max_leverage, max_leverage)


def apply_drawdown_guard(
    desired_position: pd.Series,
    pnl_returns: pd.Series,
    max_drawdown_limit: float,
    cooldown_bars: int,
) -> pd.Series:
    equity_curve = (1.0 + pnl_returns.fillna(0.0)).cumprod()
    rolling_peak = equity_curve.cummax().replace(0.0, np.nan)
    drawdown = (equity_curve / rolling_peak - 1.0).to_numpy(dtype=float)

    out = desired_position.to_numpy(dtype=float).copy()
    cooldown = 0
    for i in range(out.size):
        if cooldown > 0:
            out[i] = 0.0
            cooldown -= 1
            continue
        if drawdown[i] <= -max_drawdown_limit:
            out[i] = 0.0
            cooldown = cooldown_bars
    return pd.Series(out, index=desired_position.index, dtype=float)


def soft_drawdown_delever(
    pnl_returns: pd.Series,
    soft_start: float,
    hard_limit: float,
    min_scale: float = 0.0,
) -> pd.Series:
    """Continuous de-lever multiplier in [min_scale, 1] based on live drawdown.

    Above ``soft_start`` (e.g. 6%) the book runs full size; between ``soft_start``
    and ``hard_limit`` it scales down linearly; at/below ``hard_limit`` it holds
    at ``min_scale``. Unlike the binary guard this preserves compounding and does
    not whipsaw the book flat, so winners are not cut alongside losers.

    Drawdown at bar t is computed from returns through t (already realized), and
    the returned scale is applied to bar t's target — the position is then lagged
    by the engine before it earns bar t+1's return, so there is no look-ahead.
    """
    equity = (1.0 + pnl_returns.fillna(0.0)).cumprod()
    peak = equity.cummax().replace(0.0, np.nan)
    drawdown = (equity / peak - 1.0).fillna(0.0)
    depth = (-drawdown).clip(lower=0.0)
    span = max(hard_limit - soft_start, 1e-9)
    scale = 1.0 - (depth - soft_start).clip(lower=0.0) / span
    return scale.clip(lower=min_scale, upper=1.0)


def apply_portfolio_volatility_target(
    position_frame: pd.DataFrame,
    return_frame: pd.DataFrame,
    annualization: float,
    target_annual_volatility: float,
    max_scale: float,
    window: int = 72,
) -> pd.DataFrame:
    """Scale the whole book so realized *portfolio* vol tracks the target.

    Per-asset vol targeting followed by risk-parity renormalization shrinks the
    book far below target (each asset is sized to target vol, then weights are
    divided across N assets and diversification cuts realized vol again). This
    rescales the combined position by target/realized_portfolio_vol so the
    deployed book actually reaches the intended risk budget.

    The scaler uses only past returns (rolling std shifted by one bar) to avoid
    look-ahead: bar t's scale is derived from portfolio pnl up to t-1.
    """
    if position_frame.empty:
        return position_frame
    lagged_returns = return_frame.reindex(position_frame.index).fillna(0.0)
    # Portfolio pnl proxy: yesterday's weights on today's returns is the realized
    # series; for scaling we use the trailing realized vol of that proxy.
    proxy_returns = (position_frame.shift(1).fillna(0.0) * lagged_returns).sum(axis=1)
    realized = realized_volatility(proxy_returns, window=window, annualization=annualization).shift(1)
    scaler = (target_annual_volatility / realized.replace(0.0, np.nan)).clip(upper=max_scale)
    scaler = scaler.replace([np.inf, -np.inf], np.nan).ffill().fillna(1.0).clip(lower=0.0, upper=max_scale)
    return position_frame.mul(scaler, axis=0).fillna(0.0)


def apply_adaptive_asset_weights(
    position_frame: pd.DataFrame,
    return_frame: pd.DataFrame,
    maker_fee_bps: float,
    taker_fee_bps: float,
    slippage_bps: float,
    window: int,
    floor: float,
    sharpe_cap: float,
) -> pd.DataFrame:
    """De-weight assets whose OWN recent net-of-cost performance is poor.

    After risk-parity weighting the book is balanced by *volatility* but not by
    *how well each asset's signal is actually working*. An asset trading the
    wrong direction (negative gross pnl) or churning its edge away in costs drags
    the portfolio even though its vol contribution looks fine. This layer scales
    each asset by a multiplier in ``[floor, 1]`` derived from its trailing
    risk-adjusted net-of-cost return: full size when the trailing per-bar Sharpe
    is at/above ``sharpe_cap``, linearly down to ``floor`` at zero-or-negative.

    No look-ahead: the per-asset net series is built from ``position.shift(1)``
    (the position that actually earned bar t's return) and the resulting rolling
    performance is itself shifted one bar, so bar t's scale depends only on
    returns realized through t-1.
    """
    if position_frame.empty:
        return position_frame
    costs = estimate_transaction_costs(
        position_frame,
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
        slippage_bps=slippage_bps,
    )
    per_asset_net = position_frame.shift(1).fillna(0.0) * return_frame - costs
    min_periods = max(2, window // 3)
    roll_mean = per_asset_net.rolling(window, min_periods=min_periods).mean()
    roll_std = per_asset_net.rolling(window, min_periods=min_periods).std(ddof=0)
    trailing_sharpe = (roll_mean / roll_std.replace(0.0, np.nan)).fillna(0.0)
    trailing_sharpe = trailing_sharpe.shift(1).fillna(0.0)
    cap = sharpe_cap if sharpe_cap > 0 else 1e-9
    ratio = (trailing_sharpe.clip(lower=0.0, upper=cap)) / cap
    scale = (floor + (1.0 - floor) * ratio).clip(lower=floor, upper=1.0)
    return position_frame.mul(scale).fillna(0.0)


def gross_exposure_cap(position: pd.Series, max_gross_exposure: float) -> pd.Series:
    return position.clip(-max_gross_exposure, max_gross_exposure)


def smooth_rebalance(target_position: pd.Series, smoothing: float, min_trade_threshold: float) -> pd.Series:
    targets = target_position.to_numpy(dtype=float)
    out = np.empty_like(targets)
    previous = 0.0
    for i in range(targets.size):
        adjusted = previous + smoothing * (targets[i] - previous)
        if abs(adjusted - previous) < min_trade_threshold:
            adjusted = previous
        out[i] = adjusted
        previous = adjusted
    return pd.Series(out, index=target_position.index, dtype=float)


def apply_trade_quality_filters(
    target_position: pd.Series,
    confidence: pd.Series,
    expected_edge: pd.Series,
    cost_rate: float,
    min_holding_bars: int,
    max_turnover_per_bar: float,
    low_confidence_threshold: float,
    low_confidence_scale: float,
) -> pd.Series:
    if target_position.empty:
        return target_position
    aligned_confidence = confidence.reindex(target_position.index).fillna(0.0).clip(0.0, 1.0)
    aligned_edge = expected_edge.reindex(target_position.index).fillna(0.0)
    scaled_target = target_position.astype(float).to_numpy()
    scaled_target = np.where(
        aligned_confidence.to_numpy() < low_confidence_threshold,
        scaled_target * low_confidence_scale,
        scaled_target,
    )
    edge = aligned_edge.to_numpy(dtype=float)

    out = np.empty_like(scaled_target)
    previous = 0.0
    holding_bars = 0
    for i in range(scaled_target.size):
        desired = float(scaled_target[i])
        if abs(desired - previous) > 1e-12:
            if abs(edge[i]) < cost_rate and abs(desired) > abs(previous):
                desired = previous
            if previous != 0.0 and desired != 0.0 and np.sign(previous) != np.sign(desired) and holding_bars < min_holding_bars:
                desired = previous

        delta = desired - previous
        if abs(delta) > max_turnover_per_bar:
            desired = previous + np.sign(delta) * max_turnover_per_bar

        out[i] = desired
        if abs(desired) < 1e-12:
            holding_bars = 0
        elif previous != 0.0 and np.sign(previous) == np.sign(desired):
            holding_bars += 1
        else:
            holding_bars = 1
        previous = desired
    return pd.Series(out, index=target_position.index, dtype=float).fillna(0.0)


def apply_loss_streak_cooldown(
    desired_position: pd.Series,
    pnl_returns: pd.Series,
    loss_streak_limit: int,
    cooldown_bars: int,
) -> pd.Series:
    guarded = desired_position.astype(float).to_numpy()
    pnl_values = pnl_returns.reindex(desired_position.index).fillna(0.0).to_numpy(dtype=float)
    streak = 0
    cooldown = 0
    for i in range(guarded.size):
        if cooldown > 0:
            guarded[i] = 0.0
            cooldown -= 1
        if pnl_values[i] < 0.0:
            streak += 1
        else:
            streak = 0
        if streak >= loss_streak_limit:
            cooldown = cooldown_bars
            streak = 0
    return pd.Series(guarded, index=desired_position.index, dtype=float).fillna(0.0)


def apply_entry_session_filter(
    target_position: pd.Series,
    disabled_utc_hours: tuple[int, ...] = (),
    disabled_utc_days: tuple[str, ...] = (),
) -> pd.Series:
    if target_position.empty or (not disabled_utc_hours and not disabled_utc_days):
        return target_position
    if not isinstance(target_position.index, pd.DatetimeIndex):
        raise ValueError("target_position must have a DatetimeIndex for session filtering")

    filtered = target_position.copy().astype(float)
    index = filtered.index
    if index.tz is None:
        utc_index = index.tz_localize("UTC")
    else:
        utc_index = index.tz_convert("UTC")
    disabled_hours = {int(hour) for hour in disabled_utc_hours}
    disabled_days = {str(day).lower() for day in disabled_utc_days}

    previous = 0.0
    for original_idx, utc_idx in zip(index, utc_index):
        desired = float(filtered.loc[original_idx])
        disabled = int(utc_idx.hour) in disabled_hours or utc_idx.day_name().lower() in disabled_days
        if disabled:
            if abs(previous) < 1e-12:
                desired = 0.0
            elif abs(desired) < 1e-12:
                desired = 0.0
            elif np.sign(desired) != np.sign(previous):
                desired = 0.0
            elif abs(desired) > abs(previous):
                desired = previous
        filtered.loc[original_idx] = desired
        previous = desired
    return filtered.fillna(0.0)


def risk_parity_scale(position_frame: pd.DataFrame, return_frame: pd.DataFrame, window: int = 72) -> pd.DataFrame:
    rolling_vol = return_frame.rolling(window).std(ddof=0).replace(0.0, np.nan)
    inverse_vol = 1.0 / rolling_vol
    normalized = inverse_vol.div(inverse_vol.sum(axis=1), axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return position_frame.mul(normalized, axis=0).fillna(0.0)


def apply_cross_sectional_neutralization(
    position_frame: pd.DataFrame,
    max_gross_exposure: float,
    reverse: bool = False,
) -> pd.DataFrame:
    """Turn a per-asset directional book into a dollar-neutral long/short book.

    Each bar's positions are demeaned across assets (``pos - row_mean``) so the
    row sum is zero: assets scoring above the cross-sectional average go long,
    those below go short, in proportion to how far they sit from the mean. This
    replaces the long-only clip — instead of throwing away every short (which
    left the book directionally exposed and structurally long-biased in a bear
    regime), it expresses the SAME ranking as a market-neutral spread.

    After demeaning, the long and short legs are scaled together so total gross
    (|long| + |short|) tracks ``max_gross_exposure`` while staying dollar
    neutral (long gross == short gross by construction of the demean). A bar
    with fewer than two active names, or all-equal scores, neutralizes to flat
    — there is no cross-section to trade, which is the correct answer.

    ``reverse=True`` flips the spread (long the bottom-ranked, short the
    top-ranked) — a cross-sectional MEAN-REVERSION book rather than momentum.
    Which sign wins is an empirical question settled by walk-forward, not here.

    No look-ahead: this is a pure per-row transform of positions already formed
    from lagged signals; it introduces no new time dependency.
    """
    if position_frame.empty or position_frame.shape[1] < 2:
        return position_frame * 0.0 if not position_frame.empty else position_frame
    positions = position_frame.to_numpy(dtype=float)
    positions = np.nan_to_num(positions, nan=0.0)
    # Demean each row -> dollar-neutral (row sum == 0).
    demeaned = positions - positions.mean(axis=1, keepdims=True)
    if reverse:
        demeaned = -demeaned
    # Per-row gross; scale each row so gross == max_gross_exposure (long gross
    # == short gross since the row is demeaned). Rows with ~zero gross stay flat.
    gross = np.abs(demeaned).sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaler = np.where(gross > 1e-12, max_gross_exposure / gross, 0.0)
    neutral = demeaned * scaler
    return pd.DataFrame(neutral, index=position_frame.index, columns=position_frame.columns).fillna(0.0)


def apply_correlation_exposure_cap(
    position_frame: pd.DataFrame,
    return_frame: pd.DataFrame,
    max_correlated_gross_exposure: float,
    correlation_threshold: float,
    window: int,
) -> pd.DataFrame:
    if position_frame.empty or max_correlated_gross_exposure <= 0.0:
        return position_frame
    capped = position_frame.copy().astype(float).fillna(0.0)
    n_symbols = capped.shape[1]
    if n_symbols < 2:
        return capped

    lagged_returns = return_frame.reindex(capped.index).shift(1).fillna(0.0)
    min_periods = min(window, max(2, window // 3))
    rolling_corr = lagged_returns.rolling(window=window, min_periods=min_periods).corr()
    # rolling().corr() yields n_symbols rows per timestamp (all symbol pairs), in
    # column order — reshape to a [T, N, N] cube so we can index it without the
    # expensive per-row MultiIndex .loc lookup.
    n_rows = capped.shape[0]
    corr_cube = rolling_corr.to_numpy(dtype=float).reshape(n_rows, n_symbols, n_symbols)

    positions = capped.to_numpy(dtype=float)
    # Precompute the upper-triangle index pairs once for mean pairwise correlation.
    triu_i, triu_j = np.triu_indices(n_symbols, k=1)
    for t in range(n_rows):
        row = positions[t]
        corr_matrix = corr_cube[t]
        signs = np.sign(row)
        for side in (1.0, -1.0):
            mask = signs == side
            if mask.sum() < 2:
                continue
            side_gross = float(np.abs(row[mask]).sum())
            if side_gross <= max_correlated_gross_exposure:
                continue
            members = np.where(mask)[0]
            pair_i = members[:, None]
            pair_j = members[None, :]
            sub = corr_matrix[pair_i, pair_j]
            # Mean of the strict upper triangle of the sub-matrix.
            m = members.size
            ui, uj = np.triu_indices(m, k=1)
            pair_vals = sub[ui, uj]
            finite = pair_vals[np.isfinite(pair_vals)]
            mean_corr = float(finite.mean()) if finite.size else 0.0
            if mean_corr < correlation_threshold:
                continue
            row[mask] = row[mask] * (max_correlated_gross_exposure / side_gross)
        positions[t] = row
    return pd.DataFrame(positions, index=capped.index, columns=capped.columns).fillna(0.0)


def _mean_pairwise_correlation(corr_matrix: pd.DataFrame) -> float:
    if corr_matrix.shape[0] < 2:
        return 0.0
    values = []
    columns = list(corr_matrix.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = corr_matrix.loc[left, right]
            if pd.notna(value):
                values.append(float(value))
    return float(np.mean(values)) if values else 0.0


def estimate_transaction_costs(
    position_frame: pd.DataFrame,
    maker_fee_bps: float,
    taker_fee_bps: float,
    slippage_bps: float,
) -> pd.DataFrame:
    previous = position_frame.shift(1).fillna(0.0)
    current = position_frame.fillna(0.0)
    same_direction = previous * current >= 0
    previous_abs = previous.abs()
    current_abs = current.abs()

    taker_turnover = (current_abs - previous_abs).clip(lower=0.0).where(same_direction, current_abs)
    maker_turnover = (previous_abs - current_abs).clip(lower=0.0).where(same_direction, previous_abs)
    all_turnover = taker_turnover + maker_turnover

    maker_rate = maker_fee_bps / 10_000.0
    taker_rate = taker_fee_bps / 10_000.0
    slippage_rate = slippage_bps / 10_000.0
    return taker_turnover * taker_rate + maker_turnover * maker_rate + all_turnover * slippage_rate


def apply_atr_trailing_stop(
    position: pd.Series,
    frame: pd.DataFrame,
    atr_window: int,
    atr_multiplier: float,
) -> pd.Series:
    atr = average_true_range(frame, atr_window).bfill().fillna(0.0)
    targets = position.to_numpy(dtype=float)
    prices = frame["close"].to_numpy(dtype=float)
    atr_values = atr.to_numpy(dtype=float)
    out = np.empty_like(targets)

    live_position = 0.0
    stop_level = np.nan
    for i in range(targets.size):
        target = float(targets[i])
        price = float(prices[i])
        atr_value = float(atr_values[i])

        if abs(target) < 1e-12:
            live_position = 0.0
            stop_level = np.nan
            out[i] = 0.0
            continue

        direction = np.sign(target)
        if live_position == 0.0 or np.sign(live_position) != direction:
            live_position = target
            stop_level = price - direction * atr_multiplier * atr_value
            out[i] = target
            continue

        if direction > 0:
            stop_level = max(float(stop_level), price - atr_multiplier * atr_value)
            if price <= stop_level:
                live_position = 0.0
                stop_level = np.nan
                out[i] = 0.0
            else:
                live_position = target
                out[i] = target
            continue

        stop_level = min(float(stop_level), price + atr_multiplier * atr_value)
        if price >= stop_level:
            live_position = 0.0
            stop_level = np.nan
            out[i] = 0.0
        else:
            live_position = target
            out[i] = target
    return pd.Series(out, index=position.index, dtype=float)


def apply_cross_sectional_weight_adjustment(
    position_frame: pd.DataFrame,
    weight_adjustment: pd.DataFrame,
) -> pd.DataFrame:
    adjusted = position_frame.mul(weight_adjustment, axis=0).fillna(0.0)
    gross = adjusted.abs().sum(axis=1).replace(0.0, np.nan)
    renormalized = adjusted.div(gross, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return renormalized
