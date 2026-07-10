from pathlib import Path

from binance_futures_strategy.backtest import BacktestEngine
from binance_futures_strategy.config import BacktestConfig


def test_backtest_runs_and_produces_metrics(tmp_path: Path) -> None:
    config = BacktestConfig(
        symbol="BTCUSDT",
        interval="1h",
        lookback_days=20,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    engine = BacktestEngine(config)
    result = engine.run()
    assert not result.frame.empty
    assert result.metrics.ending_equity > 0
    assert 0 <= result.metrics.max_drawdown < 1
    assert "kline=" in result.data_source
    assert "funding=" in result.data_source
    assert "open_interest=" in result.data_source
    assert "premium_index=" in result.data_source
    assert {
        "signal",
        "position",
        "turnover",
        "strategy_return",
        "portfolio_equity",
        "portfolio_trading_cost",
        "trading_cost",
        "symbol",
        "composite_score",
        "supertrend_score",
        "trend_alignment_score",
        "combined_signal",
        "combined_confidence",
        "regime_label",
        "pre_atr_position",
        "atr_position",
        "drawdown_guard",
        "loss_streak_guard",
        "portfolio_guard",
    }.issubset(result.frame.columns)


def test_default_long_window_disables_open_interest_features(tmp_path: Path) -> None:
    config = BacktestConfig(
        strategy_profile="default",
        lookback_days=45,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    engine = BacktestEngine(config)

    assert not engine._open_interest_features_enabled()


def test_short_or_experimental_windows_enable_open_interest_features(tmp_path: Path) -> None:
    short_config = BacktestConfig(
        strategy_profile="default",
        lookback_days=20,
        cache_dir=tmp_path / "short_cache",
        results_dir=tmp_path / "short_results",
    )
    experimental_config = BacktestConfig(
        strategy_profile="experimental",
        lookback_days=1095,
        cache_dir=tmp_path / "experimental_cache",
        results_dir=tmp_path / "experimental_results",
    )

    assert BacktestEngine(short_config)._open_interest_features_enabled()
    assert BacktestEngine(experimental_config)._open_interest_features_enabled()


def test_backtest_respects_exposure_cap(tmp_path: Path) -> None:
    config = BacktestConfig(
        max_gross_exposure=0.8,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=20,
    )
    result = BacktestEngine(config).run()
    assert result.frame["position"].abs().max() <= 0.8000001


def test_experimental_profile_includes_long_short_ratio_columns(tmp_path: Path) -> None:
    config = BacktestConfig(
        strategy_profile="experimental",
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=20,
    )
    result = BacktestEngine(config).run()
    assert "global_long_short_ratio" in result.frame.columns
    assert "global_long_short_log_ratio" in result.frame.columns
    assert "premium_index" in result.frame.columns


def test_experimental_profile_can_limit_enabled_factors(tmp_path: Path) -> None:
    config = BacktestConfig(
        strategy_profile="experimental",
        experimental_factors=("premium_index_reversion",),
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=20,
    )
    result = BacktestEngine(config).run()
    assert "premium_index" in result.frame.columns
    assert "global_long_short_ratio" not in result.frame.columns


def test_experimental_profile_top_trader_factor_loads_positioning_columns(tmp_path: Path) -> None:
    config = BacktestConfig(
        strategy_profile="experimental",
        experimental_factors=("top_trader_account_ratio",),
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=20,
    )
    result = BacktestEngine(config).run()
    assert "top_trader_long_short_ratio" in result.frame.columns
    assert "global_long_short_ratio" in result.frame.columns


def test_kline_volume_pattern_factor_is_neutral_by_default(tmp_path: Path) -> None:
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=20,
    )
    result = BacktestEngine(config).run()

    assert config.factor_kline_volume_pattern_weight == 0.0
    assert "kline_volume_pattern_score" in result.frame.columns
    assert not result.frame["regime_weight_source"].fillna("").str.contains("kline_volume_pattern").any()
