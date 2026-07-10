from pathlib import Path

import pandas as pd

import binance_futures_strategy.validation as validation
from binance_futures_strategy.analytics import BacktestMetrics
from binance_futures_strategy.backtest import BacktestResult
from binance_futures_strategy.config import BacktestConfig
from binance_futures_strategy.validation import (
    build_stress_resilience_table,
    correlation_cap_walk_forward_validation,
    kline_pattern_factor_stress_validation,
    kline_pattern_factor_walk_forward_validation,
    meta_filter_walk_forward_validation,
    quality_gate_walk_forward_validation,
    regime_exposure_walk_forward_validation,
    session_filter_walk_forward_validation,
    stress_test_parameters,
    walk_forward_validation,
    write_correlation_cap_validation_report,
    write_kline_pattern_factor_stress_report,
    write_kline_pattern_factor_validation_report,
    write_meta_filter_validation_report,
    write_quality_gate_validation_report,
    write_regime_exposure_validation_report,
    write_session_filter_validation_report,
    write_stress_resilience_report,
)


def test_walk_forward_validation_returns_expected_rows(tmp_path: Path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=20)
    report = walk_forward_validation(config, windows=[10, 20])
    assert len(report) == 2
    assert {"label", "lookback_days", "annual_return", "sharpe", "max_drawdown"}.issubset(report.columns)


def test_stress_test_parameters_returns_grid(tmp_path: Path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=15)
    report = stress_test_parameters(config, fee_bps_values=[2.0, 4.0], slippage_bps_values=[1.0], target_vol_values=[0.08, 0.12])
    assert len(report) == 4
    assert {"fee_bps", "slippage_bps", "target_annual_volatility", "annual_return", "sharpe", "max_drawdown"}.issubset(report.columns)


class FastBacktestEngine:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config

    def run(self, refresh_data: bool = False) -> BacktestResult:
        del refresh_data
        return BacktestResult(
            frame=pd.DataFrame(),
            metrics=BacktestMetrics(
                annual_return=0.02,
                annual_volatility=0.10,
                sharpe=0.20,
                max_drawdown=0.01,
                win_rate=0.40,
                profit_factor=1.10,
                ending_equity=102000.0,
            ),
            data_source=f"fake:{','.join(self.config.symbols)}",
        )


class MetaFilterBacktestEngine:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config

    def run(self, refresh_data: bool = False) -> BacktestResult:
        del refresh_data
        start = pd.Timestamp(self.config.start_at or "2024-01-01")
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        idx = pd.date_range(start, periods=24, freq="h")
        rows = []
        for symbol in self.config.symbols:
            rows.append(
                pd.DataFrame(
                    {
                        "symbol": symbol,
                        "position": [0.0, 0.5, 0.7, 0.4] * 6,
                        "asset_return": [0.0, -0.002, -0.001, 0.001] * 6,
                        "strategy_return": [0.0, -0.001, -0.0007, 0.0004] * 6,
                        "portfolio_strategy_return": [0.0, -0.001, -0.0007, 0.0004] * 6,
                        "combined_confidence": [0.1, 0.1, 0.1, 0.8] * 6,
                        "combined_signal": [0.02, 0.02, 0.02, 0.4] * 6,
                        "regime_label": ["range", "range", "range", "trend"] * 6,
                    },
                    index=idx,
                )
            )
        frame = pd.concat(rows).sort_index()
        metrics = BacktestMetrics(
            annual_return=0.01,
            annual_volatility=0.10,
            sharpe=0.10,
            max_drawdown=0.02,
            win_rate=0.25,
            profit_factor=0.90,
            ending_equity=101000.0,
        )
        return BacktestResult(frame=frame, metrics=metrics, data_source="fake-meta")


class CorrelationCapBacktestEngine:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config

    def run(self, refresh_data: bool = False) -> BacktestResult:
        del refresh_data
        idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
        frame = pd.DataFrame(
            {
                "portfolio_turnover": [0.01] * 6,
                "portfolio_strategy_return": [0.0] * 6,
                "symbol": ["BTCUSDT"] * 6,
            },
            index=idx,
        )
        improvement = 0.4 if self.config.max_correlated_gross_exposure == 0.8 else 0.0
        metrics = BacktestMetrics(
            annual_return=0.02 + improvement * 0.01,
            annual_volatility=0.10,
            sharpe=0.20 + improvement,
            max_drawdown=0.01,
            win_rate=0.45,
            profit_factor=1.10,
            ending_equity=102000.0,
        )
        return BacktestResult(frame=frame, metrics=metrics, data_source="fake-correlation")


class RegimeExposureBacktestEngine:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config

    def run(self, refresh_data: bool = False) -> BacktestResult:
        del refresh_data
        idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
        frame = pd.DataFrame(
            {
                "portfolio_turnover": [0.01] * 6,
                "portfolio_strategy_return": [0.0] * 6,
                "symbol": ["BTCUSDT"] * 6,
            },
            index=idx,
        )
        improvement = 0.3 if self.config.regime_high_volatility_weight == 0.5 else 0.0
        metrics = BacktestMetrics(
            annual_return=0.02 + improvement * 0.01,
            annual_volatility=0.10,
            sharpe=0.20 + improvement,
            max_drawdown=0.01,
            win_rate=0.45,
            profit_factor=1.10,
            ending_equity=102000.0,
        )
        return BacktestResult(frame=frame, metrics=metrics, data_source="fake-regime")


class KlinePatternFactorBacktestEngine:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config

    def run(self, refresh_data: bool = False) -> BacktestResult:
        del refresh_data
        idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
        frame = pd.DataFrame(
            {
                "portfolio_turnover": [0.01] * 6,
                "portfolio_strategy_return": [0.0] * 6,
                "symbol": ["BTCUSDT"] * 6,
            },
            index=idx,
        )
        improvement = 0.35 if self.config.factor_kline_volume_pattern_weight == 0.10 else 0.0
        metrics = BacktestMetrics(
            annual_return=0.02 + improvement * 0.01,
            annual_volatility=0.10,
            sharpe=0.20 + improvement,
            max_drawdown=0.01,
            win_rate=0.45,
            profit_factor=1.10,
            ending_equity=102000.0,
        )
        return BacktestResult(frame=frame, metrics=metrics, data_source="fake-kline-pattern")


def test_build_stress_resilience_table_includes_required_scenarios(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", FastBacktestEngine)
    symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=15, symbols=symbols)
    report = build_stress_resilience_table(config)
    assert config.symbols == symbols
    assert {
        "baseline",
        "double_fees",
        "double_slippage",
        "double_fees_and_slippage",
        "lower_target_volatility",
        "higher_target_volatility",
        "remove_ethusdt",
        "remove_bnbusdt",
    }.issubset(set(report["scenario"]))
    assert {
        "scenario",
        "scenario_type",
        "removed_symbol",
        "symbols",
        "annual_return",
        "sharpe",
        "max_drawdown",
        "win_rate",
        "passes_stage_gate",
        "fail_reasons",
    }.issubset(report.columns)


def test_write_stress_resilience_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", FastBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=15,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    csv_path, json_path, md_path = write_stress_resilience_report(config)
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Stress Resilience Report" in md_path.read_text(encoding="utf-8")


def test_meta_filter_walk_forward_validation_returns_oos_comparison(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", MetaFilterBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=30,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    report = meta_filter_walk_forward_validation(config, train_days=10, test_days=5, min_observations=5)
    assert len(report) >= 1
    assert {
        "disabled_meta_buckets",
        "selected_max_disabled_buckets",
        "selected_min_observations",
        "train_selection_reason",
        "train_filtered_trade_count",
        "train_delta_sharpe",
        "baseline_sharpe",
        "filtered_sharpe",
        "delta_sharpe",
        "filtered_passes_baseline",
    }.issubset(report.columns)


def test_meta_filter_candidate_rejects_too_few_filtered_trades(tmp_path: Path) -> None:
    idx = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(idx),
            "position": [0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5],
            "asset_return": [-0.001] * len(idx),
            "strategy_return": [-0.0005] * len(idx),
            "portfolio_strategy_return": [-0.0005] * len(idx),
            "combined_confidence": [0.1] * len(idx),
            "combined_signal": [0.02] * len(idx),
            "regime_label": ["range"] * len(idx),
        },
        index=idx,
    )
    result = BacktestResult(
        frame=frame,
        metrics=BacktestMetrics(
            annual_return=-0.10,
            annual_volatility=0.10,
            sharpe=-1.0,
            max_drawdown=0.05,
            win_rate=0.0,
            profit_factor=0.0,
            ending_equity=90_000.0,
        ),
        data_source="fake-meta",
    )
    selected = validation._select_meta_filter_candidate(
        BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results"),
        result,
        max_disabled_buckets=1,
        min_observations=1,
        candidate_max_disabled_buckets=(1,),
        candidate_min_observations=(1,),
    )

    assert selected["disabled_buckets"] == ()
    assert selected["selection_reason"] == "internal_validation_no_filter"


def test_write_meta_filter_validation_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", MetaFilterBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=30,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    csv_path, json_path, md_path = write_meta_filter_validation_report(config, train_days=10, test_days=5)
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Meta Filter Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_quality_gate_walk_forward_validation_returns_oos_comparison(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", MetaFilterBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=30,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    report = quality_gate_walk_forward_validation(config, train_days=10, test_days=5)
    assert len(report) >= 1
    assert {
        "disabled_meta_buckets",
        "baseline_trade_count",
        "filtered_trade_count",
        "delta_trade_count",
        "baseline_sharpe",
        "filtered_sharpe",
        "filtered_passes_baseline",
    }.issubset(report.columns)


def test_write_quality_gate_validation_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", MetaFilterBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=30,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    csv_path, json_path, md_path = write_quality_gate_validation_report(config, train_days=10, test_days=5)
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Quality Gate Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_correlation_cap_walk_forward_validation_selects_train_candidate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", CorrelationCapBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    report = correlation_cap_walk_forward_validation(
        config,
        train_days=10,
        test_days=5,
        candidate_max_correlated_gross_exposure=(1.5, 0.8),
        candidate_correlation_threshold=(0.65,),
    )
    assert len(report) >= 1
    assert {
        "selected_max_correlated_gross_exposure",
        "selected_correlation_cap_threshold",
        "train_delta_sharpe",
        "baseline_sharpe",
        "selected_sharpe",
        "delta_sharpe",
        "selected_passes_baseline",
    }.issubset(report.columns)
    assert set(report["selected_max_correlated_gross_exposure"]) == {0.8}


def test_write_correlation_cap_validation_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", CorrelationCapBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    csv_path, json_path, md_path = write_correlation_cap_validation_report(
        config,
        train_days=10,
        test_days=5,
        candidate_max_correlated_gross_exposure=(1.5, 0.8),
        candidate_correlation_threshold=(0.65,),
    )
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Correlation Cap Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_regime_exposure_walk_forward_validation_selects_train_candidate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", RegimeExposureBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    report = regime_exposure_walk_forward_validation(
        config,
        train_days=10,
        test_days=5,
        candidate_high_volatility_weight=(1.0, 0.5),
        candidate_crowded_carry_weight=(1.0,),
    )
    assert len(report) >= 1
    assert {
        "selected_regime_high_volatility_weight",
        "selected_regime_crowded_carry_weight",
        "selected_passes_baseline",
    }.issubset(report.columns)
    assert (report["selected_regime_high_volatility_weight"] == 0.5).any()


def test_write_regime_exposure_validation_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", RegimeExposureBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    csv_path, json_path, md_path = write_regime_exposure_validation_report(
        config,
        train_days=10,
        test_days=5,
        candidate_high_volatility_weight=(1.0, 0.5),
        candidate_crowded_carry_weight=(1.0,),
    )
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Regime Exposure Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_kline_pattern_factor_walk_forward_validation_selects_train_candidate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", KlinePatternFactorBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    report = kline_pattern_factor_walk_forward_validation(
        config,
        train_days=10,
        test_days=5,
        candidate_weights=(0.0, 0.10, 0.20),
    )

    assert len(report) >= 1
    assert {
        "selected_kline_volume_pattern_weight",
        "train_delta_sharpe",
        "baseline_sharpe",
        "selected_sharpe",
        "delta_sharpe",
        "selected_passes_baseline",
    }.issubset(report.columns)
    assert set(report["selected_kline_volume_pattern_weight"]) == {0.10}


def test_write_kline_pattern_factor_validation_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", KlinePatternFactorBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    csv_path, json_path, md_path = write_kline_pattern_factor_validation_report(
        config,
        train_days=10,
        test_days=5,
        candidate_weights=(0.0, 0.10),
    )

    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Kline Pattern Factor Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_kline_pattern_factor_stress_validation_compares_weight_against_zero(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", KlinePatternFactorBacktestEngine)
    config = BacktestConfig(
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        lookback_days=30,
        symbols=("BTCUSDT", "ETHUSDT"),
    )
    report = kline_pattern_factor_stress_validation(config, selected_weight=0.10)

    assert {
        "scenario",
        "scenario_type",
        "selected_kline_volume_pattern_weight",
        "baseline_sharpe",
        "selected_sharpe",
        "delta_sharpe",
        "delta_max_drawdown",
        "selected_passes_baseline",
    }.issubset(report.columns)
    assert {"baseline", "double_fees", "double_slippage", "remove_ethusdt"}.issubset(set(report["scenario"]))
    assert set(report["selected_kline_volume_pattern_weight"]) == {0.10}
    assert bool(report.loc[report["scenario"] == "baseline", "selected_passes_baseline"].iloc[0])


def test_write_kline_pattern_factor_stress_report_creates_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(validation, "BacktestEngine", KlinePatternFactorBacktestEngine)
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    csv_path, json_path, md_path = write_kline_pattern_factor_stress_report(config, selected_weight=0.10)

    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Kline Pattern Factor Stress Validation" in md_path.read_text(encoding="utf-8")


def test_session_filter_walk_forward_validation_returns_window_rows(tmp_path: Path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    report = session_filter_walk_forward_validation(config, train_days=10, test_days=5)
    assert len(report) >= 1
    assert {
        "disabled_utc_hours",
        "disabled_utc_days",
        "baseline_sharpe",
        "filtered_sharpe",
        "delta_sharpe",
        "filtered_passes_baseline",
    }.issubset(report.columns)


def test_write_session_filter_validation_report_creates_files(tmp_path: Path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results", lookback_days=30)
    csv_path, json_path, md_path = write_session_filter_validation_report(config, train_days=10, test_days=5)
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Session Filter Walk-Forward Validation" in md_path.read_text(encoding="utf-8")
