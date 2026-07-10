import sys
import types

from binance_futures_strategy.analytics import BacktestMetrics
from binance_futures_strategy.config import BacktestConfig
import pandas as pd

from binance_futures_strategy.optimizer import (
    _fail_reasons_label,
    adaptive_parameter_search,
    optuna_walk_forward_search,
    parameter_search,
    stable_parameter_filter,
    summarize_oos_stability,
    write_oos_stability_report,
    write_optimization_report,
)


def test_parameter_search_returns_rows(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    report = parameter_search(
        config,
        target_vol_values=[0.06, 0.1],
        max_gross_exposure_values=[0.8],
        max_correlated_gross_exposure_values=[0.6, 0.8],
        correlation_cap_threshold_values=[0.6],
        rebalance_smoothing_values=[0.2],
        high_volatility_cutoff_values=[0.35, 0.55],
        fee_bps_values=[2.0],
        slippage_bps_values=[1.0],
        refresh_data=False,
    )
    assert len(report) == 8
    assert {
        "annual_return",
        "sharpe",
        "max_drawdown",
        "max_gross_exposure",
        "max_correlated_gross_exposure",
        "correlation_cap_threshold",
        "pass_fail",
        "fail_reasons",
        "target_gap",
    }.issubset(report.columns)
    assert report["fail_reasons"].notna().all()


def test_adaptive_parameter_search_returns_window_rows(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=30,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
        experimental_factors=("basis_carry_momentum",),
    )
    report = adaptive_parameter_search(
        config,
        train_days=10,
        test_days=5,
        target_vol_values=[0.06, 0.1],
        max_gross_exposure_values=[0.8],
        max_correlated_gross_exposure_values=[0.6],
        correlation_cap_threshold_values=[0.6],
        rebalance_smoothing_values=[0.2],
        high_volatility_cutoff_values=[0.35],
        fee_bps_values=[2.0],
        slippage_bps_values=[1.0],
        refresh_data=False,
    )
    assert len(report) >= 1
    assert {
        "window_index",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "train_sharpe",
        "test_sharpe",
        "train_score",
        "max_correlated_gross_exposure",
        "correlation_cap_threshold",
        "fail_reasons",
    }.issubset(report.columns)
    first = report.iloc[0]
    assert pd.Timestamp(first["train_end"]) == pd.Timestamp(first["test_start"])
    assert pd.Timestamp(first["train_start"]) < pd.Timestamp(first["train_end"]) < pd.Timestamp(first["test_end"])


def test_optuna_walk_forward_search_returns_window_rows_with_stub(tmp_path, monkeypatch) -> None:
    class DummyTrial:
        def suggest_float(self, name, low, high):
            return (low + high) / 2

        def suggest_int(self, name, low, high):
            return (low + high) // 2

    class DummyStudy:
        def __init__(self):
            self.best_params = {}
            self.best_value = 0.0

        def optimize(self, objective, n_trials, show_progress_bar=False):
            score = objective(DummyTrial())
            self.best_params = {
                "target_annual_volatility": 0.105,
                "max_gross_exposure": 1.1,
                "max_correlated_gross_exposure": 0.95,
                "correlation_cap_threshold": 0.65,
                "rebalance_smoothing": 0.375,
                "high_volatility_cutoff": 0.5,
                "atr_stop_multiplier": 2.5,
                "multifactor_supertrend_weight": 0.3,
                "multifactor_rsi_weight": 0.2,
                "multifactor_macd_weight": 0.3,
                "multifactor_bollinger_weight": 0.2,
                "multifactor_threshold": 0.15,
                "factor_trend_alignment_weight": 1.0,
                "factor_volatility_regime_weight": 0.5,
                "factor_funding_zscore_weight": 0.75,
                "factor_premium_zscore_weight": 0.75,
                "factor_open_interest_divergence_weight": 0.75,
                "factor_taker_flow_exhaustion_weight": 0.75,
                "factor_volatility_breakout_quality_weight": 0.65,
                "factor_cross_sectional_momentum_weight": 0.75,
                "factor_cross_sectional_spread_weight": 0.55,
                "factor_legacy_signal_weight": 0.75,
                "regime_trend_weight": 1.0,
                "regime_range_weight": 1.0,
                "regime_high_volatility_weight": 0.75,
                "regime_crowded_carry_weight": 1.0,
                "regime_signal_threshold": 0.05,
                "low_confidence_threshold": 0.25,
                "low_confidence_scale": 0.45,
                "min_holding_bars": 4,
                "max_turnover_per_bar": 0.35,
                "expected_edge_cost_multiplier": 1.25,
                "turnover_penalty": 0.15,
                "loss_streak_limit": 3,
                "loss_streak_cooldown_bars": 12,
            }
            self.best_value = score

    stub_optuna = types.SimpleNamespace(
        samplers=types.SimpleNamespace(TPESampler=lambda seed: object()),
        create_study=lambda direction, sampler: DummyStudy(),
    )
    monkeypatch.setitem(sys.modules, "optuna", stub_optuna)

    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=30,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    report = optuna_walk_forward_search(
        config,
        train_days=10,
        test_days=5,
        n_trials=2,
        refresh_data=False,
        seed=7,
    )
    assert len(report) >= 1
    assert {
        "n_trials",
        "test_sharpe",
        "atr_stop_multiplier",
        "multifactor_supertrend_weight",
        "multifactor_threshold",
        "factor_trend_alignment_weight",
        "factor_volatility_breakout_quality_weight",
        "factor_cross_sectional_momentum_weight",
        "factor_cross_sectional_spread_weight",
        "max_correlated_gross_exposure",
        "correlation_cap_threshold",
        "regime_trend_weight",
        "train_start",
        "test_start",
        "pass_fail",
        "fail_reasons",
    }.issubset(report.columns)
    first = report.iloc[0]
    assert pd.Timestamp(first["train_end"]) == pd.Timestamp(first["test_start"])


def test_write_optimization_report_creates_csv_json_and_markdown(tmp_path) -> None:
    config = BacktestConfig(symbols=("BTCUSDT",), cache_dir=tmp_path / "cache", results_dir=tmp_path / "results")
    report = parameter_search(
        config,
        target_vol_values=[0.06],
        max_gross_exposure_values=[0.8],
        max_correlated_gross_exposure_values=None,
        correlation_cap_threshold_values=None,
        rebalance_smoothing_values=[0.2],
        high_volatility_cutoff_values=[0.35],
        refresh_data=False,
    )
    paths = write_optimization_report(report, config, label="test")
    assert all(path.exists() for path in paths)
    assert "fail_reasons" in paths[2].read_text(encoding="utf-8")


def test_stable_parameter_filter_marks_oos_stable_rows() -> None:
    config = BacktestConfig()
    report = pd.DataFrame(
        [
            {
                "test_annual_return": 0.12,
                "test_sharpe": 3.2,
                "test_max_drawdown": 0.02,
                "test_win_rate": 0.70,
                "test_turnover": 0.10,
                "test_trade_count": 18,
                "pass_fail": "pass",
            },
            {
                "test_annual_return": 0.12,
                "test_sharpe": 3.2,
                "test_max_drawdown": 0.02,
                "test_win_rate": 0.70,
                "test_turnover": 0.10,
                "test_trade_count": 18,
                "pass_fail": "fail:win_rate",
            },
        ]
    )
    filtered = stable_parameter_filter(report, config)
    assert filtered["is_oos_stable"].tolist() == [True, False]


def test_fail_reasons_include_high_turnover_without_other_metric_failures() -> None:
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC"), ["BTCUSDT"]],
        names=["timestamp", "symbol"],
    )
    frame = pd.DataFrame(
        {
            "portfolio_turnover": 0.30,
            "position": [1.0, -1.0] * 6,
        },
        index=idx,
    )
    metrics = BacktestMetrics(
        annual_return=0.12,
        annual_volatility=0.04,
        sharpe=3.2,
        max_drawdown=0.02,
        win_rate=0.70,
        profit_factor=2.0,
        ending_equity=112000.0,
    )

    assert _fail_reasons_label(metrics, BacktestConfig(), frame) == "turnover"


def test_summarize_oos_stability_counts_fail_reasons_and_rejects_failed_wfo() -> None:
    config = BacktestConfig()
    report = pd.DataFrame(
        [
            {
                "test_annual_return": 0.01,
                "test_sharpe": 0.4,
                "test_max_drawdown": 0.01,
                "test_win_rate": 0.40,
                "test_turnover": 0.05,
                "test_trade_count": 12,
                "pass_fail": "fail:annual_return,sharpe,win_rate",
                "is_oos_stable": True,
            },
            {
                "test_annual_return": -0.01,
                "test_sharpe": -0.2,
                "test_max_drawdown": 0.02,
                "test_win_rate": 0.30,
                "test_turnover": 0.04,
                "test_trade_count": 4,
                "pass_fail": "fail:annual_return,sharpe,win_rate,too_few_trades",
                "is_oos_stable": False,
            },
            {
                "test_annual_return": 0.02,
                "test_sharpe": 0.8,
                "test_max_drawdown": 0.01,
                "test_win_rate": 0.50,
                "test_turnover": 0.03,
                "test_trade_count": 16,
                "pass_fail": "fail:annual_return,sharpe,win_rate",
                "is_oos_stable": True,
            },
        ]
    )

    summary = summarize_oos_stability(report, config)
    row = summary.iloc[0]
    assert row["total_windows"] == 3
    assert row["pass_windows"] == 0
    assert row["stable_windows"] == 0
    assert bool(row["promotion_eligible"]) is False
    assert row["decision"] == "reject"
    assert "insufficient_pass_ratio" in row["promotion_blockers"]
    assert '"annual_return": 3' in row["fail_reason_counts"]
    assert '"too_few_trades": 1' in row["fail_reason_counts"]


def test_summarize_oos_stability_promotes_only_stable_passing_windows() -> None:
    config = BacktestConfig()
    report = pd.DataFrame(
        [
            {
                "test_annual_return": 0.12,
                "test_sharpe": 3.4,
                "test_max_drawdown": 0.02,
                "test_win_rate": 0.68,
                "test_turnover": 0.08,
                "test_trade_count": 24,
                "pass_fail": "pass",
                "is_oos_stable": True,
            },
            {
                "test_annual_return": 0.11,
                "test_sharpe": 3.1,
                "test_max_drawdown": 0.025,
                "test_win_rate": 0.66,
                "test_turnover": 0.07,
                "test_trade_count": 20,
                "pass_fail": "pass",
                "is_oos_stable": True,
            },
            {
                "test_annual_return": 0.14,
                "test_sharpe": 3.8,
                "test_max_drawdown": 0.018,
                "test_win_rate": 0.70,
                "test_turnover": 0.06,
                "test_trade_count": 28,
                "pass_fail": "pass",
                "is_oos_stable": True,
            },
        ]
    )

    summary = summarize_oos_stability(report, config)
    row = summary.iloc[0]
    assert bool(row["promotion_eligible"]) is True
    assert row["decision"] == "promote"
    assert row["promotion_blockers"] == "none"


def test_write_oos_stability_report_creates_csv_json_and_markdown(tmp_path) -> None:
    config = BacktestConfig(symbols=("BTCUSDT",), cache_dir=tmp_path / "cache", results_dir=tmp_path / "results")
    report = pd.DataFrame(
        [
            {
                "test_annual_return": 0.01,
                "test_sharpe": 0.4,
                "test_max_drawdown": 0.01,
                "test_win_rate": 0.40,
                "test_turnover": 0.05,
                "test_trade_count": 12,
                "pass_fail": "fail:annual_return,sharpe,win_rate",
                "is_oos_stable": True,
            }
        ]
    )
    paths = write_oos_stability_report(report, config, label="test_oos")
    assert all(path.exists() for path in paths)
    assert "OOS Stability Summary" in paths[2].read_text(encoding="utf-8")
