import pandas as pd
import numpy as np

from binance_futures_strategy.portfolio import (
    apply_adaptive_asset_weights,
    apply_correlation_exposure_cap,
    apply_cross_sectional_neutralization,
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


# ── apply_adaptive_asset_weights ────────────────────────────────────────────

def _make_adaptive_inputs(n: int = 200):
    """Return (positions, returns) DataFrames: one good asset, one bad asset."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    good_ret = rng.normal(0.002, 0.01, n)   # consistently positive
    bad_ret  = rng.normal(-0.002, 0.01, n)  # consistently negative
    positions = pd.DataFrame({"good": np.ones(n) * 0.5, "bad": np.ones(n) * 0.5}, index=idx)
    returns   = pd.DataFrame({"good": good_ret, "bad": bad_ret}, index=idx)
    return positions, returns


def test_adaptive_weights_no_op_when_all_positive():
    """With sufficiently positive returns both scales should stay near 1.0."""
    n = 300
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    returns = pd.DataFrame({
        "A": rng.normal(0.005, 0.01, n),
        "B": rng.normal(0.004, 0.01, n),
    }, index=idx)
    pos = pd.DataFrame({"A": np.ones(n), "B": np.ones(n)}, index=idx)
    out = apply_adaptive_asset_weights(pos, returns, 2.0, 4.0, 1.0, window=120, floor=0.25, sharpe_cap=0.05)
    # After warm-up, healthy assets should be scaled close to 1 (not near floor).
    assert out["A"].iloc[-1] > 0.6
    assert out["B"].iloc[-1] > 0.6


def test_adaptive_weights_downweights_losing_asset():
    """The consistently-losing 'bad' asset should be scaled lower than 'good'."""
    positions, returns = _make_adaptive_inputs(n=300)
    out = apply_adaptive_asset_weights(
        positions, returns,
        maker_fee_bps=2.0, taker_fee_bps=4.0, slippage_bps=1.0,
        window=100, floor=0.25, sharpe_cap=0.05,
    )
    # After warm-up (last quarter of bars), bad should be scaled lower than good.
    good_late = out["good"].iloc[-50:].mean()
    bad_late  = out["bad"].iloc[-50:].mean()
    assert good_late > bad_late, f"good={good_late:.3f} bad={bad_late:.3f}"


def test_adaptive_weights_respects_floor():
    """Even the worst asset should never go below floor."""
    n = 300
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    returns = pd.DataFrame({"sink": np.full(n, -0.01)}, index=idx)
    pos = pd.DataFrame({"sink": np.ones(n)}, index=idx)
    out = apply_adaptive_asset_weights(pos, returns, 2.0, 4.0, 1.0, window=100, floor=0.30, sharpe_cap=0.05)
    assert (out["sink"] >= 0.30 - 1e-9).all(), "floor breached"


def test_adaptive_weights_is_no_op_on_empty():
    """Empty DataFrame must return empty without error."""
    empty = pd.DataFrame()
    out = apply_adaptive_asset_weights(empty, empty, 2.0, 4.0, 1.0, 100, 0.25, 0.05)
    assert out.empty


def test_adaptive_weights_no_look_ahead():
    """Scale at bar t must depend only on data through t-1 (shift(1) guarantee).

    We inject a single catastrophic bar; the scale AT that bar must not drop
    (it uses only prior data). Bars after it should be penalised.
    Uses noisy returns to avoid std=0 (which would make trailing_sharpe=0 via
    roll_mean/roll_std division and collapse scale to floor everywhere).
    """
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    shock_bar = 300
    rng = np.random.default_rng(7)
    ret = rng.normal(0.003, 0.008, n)   # small positive drift, nonzero std
    ret[shock_bar] = -2.0               # severe single-bar loss

    returns = pd.DataFrame({"A": ret}, index=idx)
    pos = pd.DataFrame({"A": np.ones(n)}, index=idx)
    out = apply_adaptive_asset_weights(
        pos, returns, 2.0, 4.0, 1.0, window=60, floor=0.10, sharpe_cap=0.05
    )
    scale = out["A"].to_numpy()
    # Bar at shock_bar itself is computed from rolling data through shock_bar-1
    # (no shock yet) — scale should be roughly healthy (well above floor).
    # The mean scale over the 30 bars after the shock should be much lower.
    pre_shock_scale = float(scale[shock_bar])
    post_shock_mean = float(scale[shock_bar + 10 : shock_bar + 40].mean())
    assert pre_shock_scale > post_shock_mean + 0.05, (
        f"look-ahead suspected: pre-shock scale {pre_shock_scale:.3f} "
        f"not clearly above post-shock mean {post_shock_mean:.3f}"
    )


def test_cross_sectional_neutralization_is_dollar_neutral() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    # Rows with a clear cross-sectional ranking; demeaning must zero the row sum
    # and equalize long vs short gross.
    positions = pd.DataFrame(
        {
            "BTCUSDT": [1.0, 0.8, 0.2],
            "ETHUSDT": [0.5, 0.4, 0.1],
            "SOLUSDT": [0.0, -0.2, -0.6],
        },
        index=idx,
    )
    neutral = apply_cross_sectional_neutralization(positions, max_gross_exposure=1.5)
    # Dollar-neutral: each row sums to ~0.
    assert neutral.sum(axis=1).abs().max() < 1e-12
    # Long gross == short gross per active row, and total gross tracks the cap.
    longs = neutral.clip(lower=0.0).sum(axis=1)
    shorts = (-neutral.clip(upper=0.0)).sum(axis=1)
    active = neutral.abs().sum(axis=1) > 1e-12
    assert (longs[active] - shorts[active]).abs().max() < 1e-12
    assert (neutral.abs().sum(axis=1)[active] - 1.5).abs().max() < 1e-9


def test_cross_sectional_neutralization_reverse_flips_sign() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    positions = pd.DataFrame(
        {"BTCUSDT": [1.0, 0.6], "ETHUSDT": [0.2, 0.5], "SOLUSDT": [-0.4, -0.3]},
        index=idx,
    )
    fwd = apply_cross_sectional_neutralization(positions, max_gross_exposure=1.5, reverse=False)
    rev = apply_cross_sectional_neutralization(positions, max_gross_exposure=1.5, reverse=True)
    # Reverse is the exact negation of forward (long the losers, short the winners).
    assert ((fwd + rev).abs().to_numpy() < 1e-12).all()


def test_cross_sectional_neutralization_single_asset_flattens() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    positions = pd.DataFrame({"BTCUSDT": [1.0, -0.5, 0.7]}, index=idx)
    neutral = apply_cross_sectional_neutralization(positions, max_gross_exposure=1.5)
    # No cross-section with one asset -> flat (nothing to spread against).
    assert neutral["BTCUSDT"].abs().max() < 1e-12
