import pandas as pd
import pytest

from binance_futures_strategy.strategies import build_default_strategies, build_experimental_strategies, compute_multifactor_score_matrix


def sample_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
    close = pd.Series(range(100, 400), index=idx, dtype=float)
    frame = pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1_000.0,
            "quote_asset_volume": close * 1000.0,
            "taker_buy_base_asset_volume": 650.0,
            "taker_buy_quote_asset_volume": close * 650.0,
            "taker_sell_base_asset_volume": 350.0,
            "taker_buy_ratio": 0.65,
            "taker_flow_imbalance": 0.30,
            "funding_rate": 0.00002,
            "open_interest_change": 0.02,
        }
    )
    return frame


def test_default_strategies_return_aligned_signal_series() -> None:
    frame = sample_frame()
    strategies = build_default_strategies()
    assert len(strategies) >= 4
    for strategy in strategies:
        signal = strategy.generate(frame)
        assert signal.weights.index.equals(frame.index)
        assert signal.weights.notna().all()


def test_multifactor_score_matrix_contains_expected_columns() -> None:
    matrix = compute_multifactor_score_matrix(sample_frame())
    assert {
        "supertrend_score",
        "rsi_score",
        "macd_score",
        "bollinger_score",
        "composite_score",
    }.issubset(matrix.columns)
    assert matrix["composite_score"].dropna().between(-1.0, 1.0).all()


def test_multifactor_score_matrix_uses_supplied_weights() -> None:
    frame = sample_frame()
    trend_heavy = compute_multifactor_score_matrix(frame, supertrend_weight=1.0, rsi_weight=0.0, macd_weight=0.0, bollinger_weight=0.0)
    rsi_heavy = compute_multifactor_score_matrix(frame, supertrend_weight=0.0, rsi_weight=1.0, macd_weight=0.0, bollinger_weight=0.0)
    assert not trend_heavy["composite_score"].equals(rsi_heavy["composite_score"])


def test_multifactor_score_matrix_rejects_zero_total_weight() -> None:
    with pytest.raises(ValueError):
        compute_multifactor_score_matrix(sample_frame(), supertrend_weight=0.0, rsi_weight=0.0, macd_weight=0.0, bollinger_weight=0.0)


def test_experimental_strategy_selection_supports_open_interest_factor() -> None:
    strategies = build_experimental_strategies(("open_interest_divergence",))
    assert [strategy.name for strategy in strategies] == ["open_interest_divergence"]


def test_experimental_strategy_selection_supports_basis_carry_factor() -> None:
    strategies = build_experimental_strategies(("basis_carry_momentum",))
    assert [strategy.name for strategy in strategies] == ["basis_carry_momentum"]


def test_experimental_strategy_selection_supports_basis_carry_defensive_factor() -> None:
    strategies = build_experimental_strategies(("basis_carry_defensive",))
    assert [strategy.name for strategy in strategies] == ["basis_carry_defensive"]


def test_experimental_strategy_selection_respects_enabled_factor_list() -> None:
    strategies = build_experimental_strategies(("premium_index_reversion",))
    assert [strategy.name for strategy in strategies] == ["premium_index_reversion"]


def test_experimental_strategy_selection_supports_top_trader_factor() -> None:
    strategies = build_experimental_strategies(("top_trader_account_ratio",))
    assert [strategy.name for strategy in strategies] == ["top_trader_account_ratio"]
