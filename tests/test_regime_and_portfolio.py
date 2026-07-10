import pandas as pd

from binance_futures_strategy.portfolio import apply_cross_sectional_weight_adjustment, risk_parity_scale
from binance_futures_strategy.strategies import build_open_interest_filter, build_regime_filter


def test_regime_filter_stays_in_unit_interval() -> None:
    idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
    close = pd.Series(range(100, 400), index=idx, dtype=float)
    frame = pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        }
    )
    regime = build_regime_filter(frame, annualization=24 * 365)
    assert ((regime >= 0.0) & (regime <= 1.0)).all()


def test_risk_parity_scale_normalizes_cross_section() -> None:
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    positions = pd.DataFrame({"A": 1.0, "B": 1.0}, index=idx)
    returns = pd.DataFrame(
        {
            "A": [0.01 + (i % 5) * 0.001 for i in range(100)],
            "B": [0.02 - (i % 7) * 0.001 for i in range(100)],
        },
        index=idx,
    )
    scaled = risk_parity_scale(positions, returns, window=10)
    valid = scaled.sum(axis=1)
    valid = valid[valid > 0]
    assert not valid.empty
    assert (valid.round(6) == 1.0).all()


def test_open_interest_filter_stays_in_unit_interval() -> None:
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    close = pd.Series(range(100, 300), index=idx, dtype=float)
    frame = pd.DataFrame(
        {
            "close": close,
            "open_interest_change": 0.02,
        }
    )
    oi_filter = build_open_interest_filter(frame)
    assert ((oi_filter >= 0.0) & (oi_filter <= 1.0)).all()


def test_cross_sectional_adjustment_renormalizes_weights() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    positions = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=idx)
    adjustment = pd.DataFrame({"A": [1.0, 0.5, 1.0], "B": [1.0, 1.0, 0.5]}, index=idx)
    adjusted = apply_cross_sectional_weight_adjustment(positions, adjustment)
    sums = adjusted.abs().sum(axis=1)
    assert (sums.round(6) == 1.0).all()
