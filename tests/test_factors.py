import numpy as np
import pandas as pd

from binance_futures_strategy.factors import SINGLE_ASSET_FACTOR_NAMES, CrossSectionalFactorLibrary, FactorLibrary, RegimeAwareSignalMixer


def sample_factor_frame(periods: int = 360) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    close = pd.Series(range(100, 100 + periods), index=idx, dtype=float)
    return pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
            "taker_flow_imbalance": 0.10,
            "funding_rate": 0.00001,
            "premium_index": 0.0001,
            "open_interest_change": 0.01,
        },
        index=idx,
    )


def test_factor_library_outputs_bounded_observations() -> None:
    table = FactorLibrary().compute_frame(sample_factor_frame(), annualization=365 * 24)
    for name in SINGLE_ASSET_FACTOR_NAMES:
        assert table[f"{name}_score"].between(-1.0, 1.0).all()
        assert table[f"{name}_confidence"].between(0.0, 1.0).all()
        assert table[f"{name}_direction"].between(-1.0, 1.0).all()
        assert table[f"{name}_reason_code"].notna().all()


def test_factor_library_completed_resample_does_not_react_to_future_tail_change() -> None:
    base = sample_factor_frame()
    changed = base.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] *= 10
    base_table = FactorLibrary().compute_frame(base, annualization=365 * 24)
    changed_table = FactorLibrary().compute_frame(changed, annualization=365 * 24)
    assert base_table["trend_alignment_score"].iloc[:-1].equals(changed_table["trend_alignment_score"].iloc[:-1])


def test_factor_library_resample_warmup_does_not_backfill_future_completed_bar() -> None:
    base = sample_factor_frame(periods=120).iloc[1:].copy()
    changed = base.copy()
    changed.iloc[3, changed.columns.get_loc("close")] *= 25

    base_table = FactorLibrary().compute_frame(base, annualization=365 * 24)
    changed_table = FactorLibrary().compute_frame(changed, annualization=365 * 24)

    assert base_table["trend_alignment_score"].iloc[:3].equals(changed_table["trend_alignment_score"].iloc[:3])
    assert base_table["trend_alignment_confidence"].iloc[:3].equals(changed_table["trend_alignment_confidence"].iloc[:3])


def test_volatility_breakout_quality_detects_confirmed_compression_breakout() -> None:
    idx = pd.date_range("2024-01-01", periods=260, freq="h", tz="UTC")
    close = pd.Series(100.0, index=idx)
    close.iloc[180:] = 100.0 + np.linspace(0.0, 0.25, len(close.iloc[180:]))
    close.iloc[-1] = 104.0
    high = close + 1.5
    low = close - 1.5
    high.iloc[150:] = close.iloc[150:] + 0.05
    low.iloc[150:] = close.iloc[150:] - 0.05
    frame = pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000.0,
            "open_interest_change": 0.0,
            "funding_rate": 0.0,
            "premium_index": 0.0,
            "taker_flow_imbalance": 0.0,
        },
        index=idx,
    )
    frame.iloc[-1, frame.columns.get_loc("volume")] = 4000.0
    frame.iloc[-1, frame.columns.get_loc("open_interest_change")] = 0.03
    table = FactorLibrary().compute_frame(frame, annualization=365 * 24)
    assert table["volatility_breakout_quality_score"].iloc[-1] > 0.0
    assert table["volatility_breakout_quality_confidence"].iloc[-1] > 0.0
    assert table["volatility_breakout_quality_reason_code"].iloc[-1] == "confirmed_upside_compression_breakout"


def test_kline_volume_pattern_factor_outputs_bounded_observations() -> None:
    frame = sample_factor_frame()
    table = FactorLibrary().compute_frame(frame, annualization=365 * 24, symbol="SOLUSDT")

    assert table["kline_volume_pattern_score"].between(-1.0, 1.0).all()
    assert table["kline_volume_pattern_confidence"].between(0.0, 1.0).all()
    assert table["kline_volume_pattern_direction"].between(-1.0, 1.0).all()
    assert table["kline_volume_pattern_reason_code"].notna().all()


def test_kline_volume_pattern_factor_is_symbol_gated() -> None:
    frame = sample_factor_frame()
    frame.iloc[-2, frame.columns.get_loc("volume")] = 5000.0
    sol = FactorLibrary().compute_frame(frame, annualization=365 * 24, symbol="SOLUSDT")
    btc = FactorLibrary().compute_frame(frame, annualization=365 * 24, symbol="BTCUSDT")

    assert sol["kline_volume_pattern_score"].abs().max() > 0.0
    assert btc["kline_volume_pattern_score"].eq(0.0).all()
    assert btc["kline_volume_pattern_reason_code"].eq("no_stable_kline_volume_pattern").all()


def test_kline_volume_pattern_factor_does_not_react_to_future_tail_change() -> None:
    base = sample_factor_frame(periods=180)
    base.iloc[120, base.columns.get_loc("volume")] = 5000.0
    changed = base.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] *= 4.0
    changed.iloc[-1, changed.columns.get_loc("volume")] *= 10.0

    base_table = FactorLibrary().compute_frame(base, annualization=365 * 24, symbol="SOLUSDT")
    changed_table = FactorLibrary().compute_frame(changed, annualization=365 * 24, symbol="SOLUSDT")

    pd.testing.assert_series_equal(
        base_table["kline_volume_pattern_score"].iloc[:-1],
        changed_table["kline_volume_pattern_score"].iloc[:-1],
    )


def test_regime_mixer_returns_signal_confidence_and_labels() -> None:
    factors = FactorLibrary().compute_frame(sample_factor_frame(), annualization=365 * 24)
    legacy = pd.Series(0.5, index=factors.index)
    mixed = RegimeAwareSignalMixer().mix(factors, legacy_signal=legacy)
    assert {"combined_signal", "combined_confidence", "regime_label", "regime_weight_source"}.issubset(mixed.columns)
    assert mixed["combined_signal"].between(-1.0, 1.0).all()
    assert mixed["combined_confidence"].between(0.0, 1.0).all()


def test_regime_mixer_applies_regime_specific_weights() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    factors = pd.DataFrame(
        {
            "trend_alignment_score": [0.8, 0.1, 0.1],
            "trend_alignment_confidence": [0.8, 0.1, 0.1],
            "volatility_regime_score": [0.0, -0.6, 0.0],
            "volatility_regime_confidence": [0.1, 0.8, 0.1],
            "funding_zscore_confidence": [0.0, 0.0, 0.7],
            "premium_zscore_confidence": [0.0, 0.0, 0.0],
        },
        index=idx,
    )
    mixer = RegimeAwareSignalMixer(
        factor_weights={"trend_alignment": 1.0, "legacy_signal": 1.0},
        regime_weights={
            "trend": {"trend_alignment": 2.0},
            "high_volatility": {"legacy_signal": 0.5},
            "crowded_carry": {"trend_alignment": 0.25},
            "neutral": {},
        },
        signal_threshold=0.0,
    )
    mixed = mixer.mix(factors, legacy_signal=pd.Series(0.5, index=idx))

    assert mixed["regime_label"].tolist() == ["trend", "high_volatility", "crowded_carry"]
    assert mixed["regime_weight_source"].tolist() == [
        "trend_alignment:2.00,legacy_signal:1.00",
        "trend_alignment:1.00,legacy_signal:0.50",
        "trend_alignment:0.25,legacy_signal:1.00",
    ]


def test_regime_mixer_zero_weight_kline_pattern_does_not_change_output() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    base = pd.DataFrame(
        {
            "trend_alignment_score": [0.6, 0.6, 0.6, 0.6],
            "trend_alignment_confidence": [0.8, 0.8, 0.8, 0.8],
        },
        index=idx,
    )
    with_pattern = base.copy()
    with_pattern["kline_volume_pattern_score"] = [1.0, -1.0, 1.0, -1.0]
    with_pattern["kline_volume_pattern_confidence"] = 1.0
    mixer = RegimeAwareSignalMixer(
        factor_weights={"trend_alignment": 1.0, "kline_volume_pattern": 0.0},
        signal_threshold=0.0,
    )

    without_result = mixer.mix(base)
    with_result = mixer.mix(with_pattern)

    pd.testing.assert_series_equal(without_result["combined_signal"], with_result["combined_signal"])
    pd.testing.assert_series_equal(without_result["combined_confidence"], with_result["combined_confidence"])
    assert not with_result["regime_weight_source"].str.contains("kline_volume_pattern").any()


def test_cross_sectional_factor_library_outputs_bounded_symbol_frames() -> None:
    idx = pd.date_range("2024-01-01", periods=240, freq="h", tz="UTC")
    closes = pd.DataFrame(
        {
            "BTCUSDT": 100.0 + np.arange(len(idx)) * 0.4,
            "ETHUSDT": 100.0 + np.arange(len(idx)) * 0.2,
            "BNBUSDT": 100.0 - np.arange(len(idx)) * 0.1,
        },
        index=idx,
    )
    tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(closes)
    assert set(tables) == {"BTCUSDT", "ETHUSDT", "BNBUSDT"}
    for table in tables.values():
        assert table["cross_sectional_momentum_score"].between(-1.0, 1.0).all()
        assert table["cross_sectional_momentum_confidence"].between(0.0, 1.0).all()
        assert table["cross_sectional_spread_score"].between(-1.0, 1.0).all()
        assert table["cross_sectional_spread_confidence"].between(0.0, 1.0).all()
        assert table["cross_sectional_momentum_reason_code"].notna().all()
        assert table["cross_sectional_spread_reason_code"].notna().all()


def test_cross_sectional_factor_library_single_symbol_is_neutral() -> None:
    idx = pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC")
    tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(pd.DataFrame({"BTCUSDT": range(120)}, index=idx))
    table = tables["BTCUSDT"]
    assert table["cross_sectional_momentum_score"].eq(0.0).all()
    assert table["cross_sectional_spread_score"].eq(0.0).all()
    assert table["cross_sectional_momentum_reason_code"].eq("single_symbol_no_cross_section").all()


def test_cross_sectional_factor_library_does_not_react_to_future_tail_change() -> None:
    idx = pd.date_range("2024-01-01", periods=260, freq="h", tz="UTC")
    closes = pd.DataFrame(
        {
            "BTCUSDT": 100.0 + np.arange(len(idx)) * 0.3,
            "ETHUSDT": 100.0 + np.arange(len(idx)) * 0.1,
            "BNBUSDT": 100.0 - np.arange(len(idx)) * 0.1,
        },
        index=idx,
    )
    changed = closes.copy()
    changed.iloc[-1, changed.columns.get_loc("BTCUSDT")] *= 4.0
    base_tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(closes)
    changed_tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(changed)
    for symbol in closes.columns:
        assert base_tables[symbol].iloc[:-1].equals(changed_tables[symbol].iloc[:-1])


# ── volume_shock ─────────────────────────────────────────────────────────────

def test_volume_shock_in_single_asset_factor_names() -> None:
    """volume_shock must be in SINGLE_ASSET_FACTOR_NAMES so the bounds check covers it."""
    from binance_futures_strategy.factors import SINGLE_ASSET_FACTOR_NAMES
    assert "volume_shock" in SINGLE_ASSET_FACTOR_NAMES


def test_volume_shock_score_bounded() -> None:
    table = FactorLibrary().compute_frame(sample_factor_frame(), annualization=365 * 24)
    assert table["volume_shock_score"].between(-1.0, 1.0).all()
    assert table["volume_shock_confidence"].between(0.0, 1.0).all()


def test_volume_shock_neutral_when_no_volume() -> None:
    """If volume is zero/absent the factor must return a flat (0) score."""
    frame = sample_factor_frame()
    frame["volume"] = 0.0
    table = FactorLibrary().compute_frame(frame, annualization=365 * 24)
    assert table["volume_shock_score"].eq(0.0).all()


def test_volume_shock_no_look_ahead() -> None:
    """Spike on last bar must not affect earlier bars."""
    frame = sample_factor_frame(200)
    spiked = frame.copy()
    spiked["volume"] = spiked["volume"] * 50.0  # inflate last bar volume
    spiked.iloc[:-1, spiked.columns.get_loc("volume")] = frame["volume"].iloc[:-1]
    base = FactorLibrary().compute_frame(frame, annualization=365 * 24)
    changed = FactorLibrary().compute_frame(spiked, annualization=365 * 24)
    # All rows except the last must be identical.
    assert base["volume_shock_score"].iloc[:-1].equals(changed["volume_shock_score"].iloc[:-1])


# ── idiosyncratic_momentum ────────────────────────────────────────────────────

def test_idiosyncratic_momentum_bounded() -> None:
    """Output must be in [-1,1] and confidence in [0,1]."""
    idx = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    closes = pd.DataFrame(
        {
            "BTCUSDT": np.cumprod(1 + rng.normal(0.001, 0.02, 400)),
            "ETHUSDT": np.cumprod(1 + rng.normal(0.0005, 0.025, 400)),
            "BNBUSDT": np.cumprod(1 + rng.normal(0.0008, 0.022, 400)),
        },
        index=idx,
    )
    tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(closes)
    for sym, t in tables.items():
        assert t["idiosyncratic_momentum_score"].between(-1.0, 1.0).all(), sym
        assert t["idiosyncratic_momentum_confidence"].between(0.0, 1.0).all(), sym


def test_idiosyncratic_momentum_single_symbol_is_neutral() -> None:
    """Single-symbol has no cross-section — must be flat."""
    idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
    closes = pd.DataFrame({"BTCUSDT": np.arange(1, 301, dtype=float)}, index=idx)
    tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(closes)
    assert tables["BTCUSDT"]["idiosyncratic_momentum_score"].eq(0.0).all()


def test_idiosyncratic_momentum_no_look_ahead() -> None:
    """Shock on last bar must not affect earlier bars."""
    idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    base_c = {
        "BTCUSDT": np.cumprod(1 + rng.normal(0.001, 0.02, 300)),
        "ETHUSDT": np.cumprod(1 + rng.normal(0.0, 0.02, 300)),
    }
    base_closes = pd.DataFrame(base_c, index=idx)
    shocked = base_closes.copy()
    shocked.iloc[-1, shocked.columns.get_loc("BTCUSDT")] *= 10.0
    base_tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(base_closes)
    shock_tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(shocked)
    for sym in base_closes.columns:
        assert base_tables[sym]["idiosyncratic_momentum_score"].iloc[:-1].equals(
            shock_tables[sym]["idiosyncratic_momentum_score"].iloc[:-1]
        ), f"look-ahead in {sym}"
