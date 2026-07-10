import pandas as pd

from binance_futures_strategy.portfolio import (
    apply_correlation_exposure_cap,
    apply_drawdown_guard,
    apply_entry_session_filter,
    apply_loss_streak_cooldown,
    apply_trade_quality_filters,
    estimate_transaction_costs,
    smooth_rebalance,
)


def test_smooth_rebalance_reduces_small_trades() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    target = pd.Series([0.0, 0.02, 0.05, 1.0], index=idx)
    smoothed = smooth_rebalance(target, smoothing=0.5, min_trade_threshold=0.03)
    assert smoothed.iloc[1] == 0.0
    assert smoothed.iloc[-1] > 0.0
    assert smoothed.iloc[-1] < 1.0


def test_drawdown_guard_cools_down_after_breach() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    desired = pd.Series([1.0] * 6, index=idx)
    pnl = pd.Series([0.0, -0.03, 0.01, 0.01, 0.01, 0.01], index=idx)
    guarded = apply_drawdown_guard(desired, pnl, max_drawdown_limit=0.02, cooldown_bars=2)
    assert guarded.iloc[2] == 0.0
    assert guarded.iloc[3] == 0.0


def test_transaction_costs_split_maker_and_taker_turnover() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    positions = pd.DataFrame({"BTCUSDT": [0.0, 1.0, 0.5, -0.5]}, index=idx)
    costs = estimate_transaction_costs(positions, maker_fee_bps=2.0, taker_fee_bps=4.0, slippage_bps=1.0)

    assert round(costs["BTCUSDT"].iloc[1], 6) == 0.0005
    assert round(costs["BTCUSDT"].iloc[2], 6) == 0.00015
    assert round(costs["BTCUSDT"].iloc[3], 6) == 0.0004


def test_trade_quality_filters_reduce_low_confidence_and_clamp_turnover() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    target = pd.Series([0.0, 1.0, -1.0, -1.0], index=idx)
    confidence = pd.Series([1.0, 0.1, 1.0, 1.0], index=idx)
    edge = pd.Series([0.0, 0.01, 0.01, 0.01], index=idx)
    filtered = apply_trade_quality_filters(
        target,
        confidence=confidence,
        expected_edge=edge,
        cost_rate=0.001,
        min_holding_bars=2,
        max_turnover_per_bar=0.4,
        low_confidence_threshold=0.25,
        low_confidence_scale=0.5,
    )
    assert filtered.iloc[1] <= 0.4
    assert filtered.diff().abs().max() <= 0.4000001


def test_loss_streak_cooldown_zeros_position_after_repeated_losses() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    desired = pd.Series(1.0, index=idx)
    pnl = pd.Series([0.0, -0.01, -0.02, -0.01, 0.01, 0.01], index=idx)
    guarded = apply_loss_streak_cooldown(desired, pnl, loss_streak_limit=2, cooldown_bars=2)
    assert guarded.iloc[3] == 0.0
    assert guarded.iloc[4] == 0.0


def test_entry_session_filter_blocks_entries_but_allows_exits() -> None:
    idx = pd.date_range("2024-01-01 00:00", periods=5, freq="h", tz="UTC")
    target = pd.Series([0.0, 1.0, 0.5, -1.0, 0.0], index=idx)
    filtered = apply_entry_session_filter(target, disabled_utc_hours=(1, 2, 3))
    assert filtered.iloc[1] == 0.0
    assert filtered.iloc[2] == 0.0
    assert filtered.iloc[3] == 0.0

    target_with_live_position = pd.Series([1.0, 1.5, 0.5, -1.0, 0.0], index=idx)
    filtered_live = apply_entry_session_filter(target_with_live_position, disabled_utc_hours=(1, 2, 3))
    assert filtered_live.iloc[1] == 1.0
    assert filtered_live.iloc[2] == 0.5
    assert filtered_live.iloc[3] == 0.0


def test_correlation_exposure_cap_scales_same_side_correlated_positions() -> None:
    idx = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    positions = pd.DataFrame(
        {
            "BTCUSDT": [0.6] * 8,
            "ETHUSDT": [0.6] * 8,
            "SOLUSDT": [-0.2] * 8,
        },
        index=idx,
    )
    returns = pd.DataFrame(
        {
            "BTCUSDT": [0.00, 0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02],
            "ETHUSDT": [0.00, 0.011, -0.009, 0.019, -0.021, 0.012, -0.011, 0.018],
            "SOLUSDT": [0.00, -0.01, 0.01, -0.02, 0.02, -0.01, 0.01, -0.02],
        },
        index=idx,
    )
    capped = apply_correlation_exposure_cap(
        positions,
        returns,
        max_correlated_gross_exposure=0.8,
        correlation_threshold=0.5,
        window=3,
    )
    assert round(capped[["BTCUSDT", "ETHUSDT"]].iloc[-1].abs().sum(), 6) == 0.8
    assert capped["SOLUSDT"].iloc[-1] == -0.2
