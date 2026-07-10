from types import SimpleNamespace

from binance_futures_strategy.analytics import BacktestMetrics
from binance_futures_strategy.config import BacktestConfig
import binance_futures_strategy.reporting as reporting
from binance_futures_strategy.reporting import (
    build_ablation_table,
    build_data_provenance_table,
    build_promotion_readiness_table,
    build_profile_comparison_table,
    build_research_summary,
    build_session_performance_table,
    write_ablation_report,
    write_data_provenance_report,
    write_promotion_readiness_report,
    write_profile_comparison_report,
    write_research_summary,
    write_session_performance_report,
)


def test_build_research_summary_returns_expected_fields(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    summary = build_research_summary(config, refresh_data=False)
    assert summary.strategy_profile == "default"
    assert isinstance(summary.failure_reasons, list)
    assert isinstance(summary.next_steps, list)
    assert summary.coverage_notes == []
    assert summary.target_annual_return == 0.10
    assert summary.target_sharpe == 3.0
    assert summary.target_max_drawdown == 0.03
    assert summary.target_win_rate == 0.65
    assert isinstance(summary.win_rate, float)
    assert {row["metric"] for row in summary.target_gap_rows} == {
        "annual_return",
        "sharpe",
        "max_drawdown",
        "win_rate",
    }
    assert all("gap" in row and "status" in row for row in summary.target_gap_rows)


def test_research_summary_rejects_synthetic_data_source_even_when_metrics_pass(monkeypatch, tmp_path) -> None:
    class FakeEngine:
        def __init__(self, config) -> None:
            self.config = config

        def run(self, refresh_data=False):
            return SimpleNamespace(
                metrics=BacktestMetrics(
                    annual_return=0.12,
                    annual_volatility=0.03,
                    sharpe=4.0,
                    max_drawdown=0.01,
                    win_rate=0.70,
                    profit_factor=2.0,
                    ending_equity=112000.0,
                ),
                data_source="BTCUSDT:kline=cache_binance,funding=synthetic_fallback",
            )

    monkeypatch.setattr(reporting, "BacktestEngine", FakeEngine)
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )

    summary = build_research_summary(config, refresh_data=False)

    assert summary.target_met is False
    assert any("synthetic" in reason for reason in summary.failure_reasons)


def test_write_research_summary_creates_files(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    json_path, md_path = write_research_summary(config, refresh_data=False)
    assert json_path.exists()
    assert md_path.exists()
    markdown = md_path.read_text(encoding="utf-8")
    assert "| Metric | Current | Target | Gap | Status |" in markdown
    assert "Annual return" in markdown


def test_write_ablation_report_creates_files(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
    )
    csv_path, md_path = write_ablation_report(config, refresh_data=False)
    assert csv_path.exists()
    assert md_path.exists()


def test_build_ablation_table_contains_default_and_all_experimental(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
    )
    ablation = build_ablation_table(config, refresh_data=False)
    assert "default_only" in set(ablation["label"])
    assert "all_experimental" in set(ablation["label"])


def test_experimental_summary_includes_coverage_notes(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
        experimental_factors=("top_trader_account_ratio", "crowd_sentiment_long_short"),
    )
    summary = build_research_summary(config, refresh_data=False)
    assert len(summary.coverage_notes) >= 2


def test_profile_comparison_report_creates_files(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
    )
    csv_path, md_path = write_profile_comparison_report(config, refresh_data=False)
    assert csv_path.exists()
    assert md_path.exists()


def test_profile_comparison_table_has_two_profiles(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="experimental",
    )
    comparison = build_profile_comparison_table(config, refresh_data=False)
    assert set(comparison["strategy_profile"]) == {"default", "experimental"}


def test_build_session_performance_table_contains_hour_and_day_rows(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    sessions = build_session_performance_table(config, refresh_data=False)
    assert {"utc_hour", "utc_day_of_week"}.issubset(set(sessions["session_type"]))
    assert {
        "session_key",
        "observations",
        "mean_return",
        "session_score",
        "win_rate",
        "mean_turnover",
        "mean_trading_cost",
        "negative_expectancy",
    }.issubset(sessions.columns)


def test_write_session_performance_report_creates_files(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    csv_path, json_path, md_path = write_session_performance_report(config, refresh_data=False)
    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Session Performance" in md_path.read_text(encoding="utf-8")


def test_promotion_readiness_rejects_missing_artifacts(tmp_path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results")
    table = build_promotion_readiness_table(config)
    assert table["decision"].iloc[0] == "reject"
    assert "summary_targets" in table["promotion_blockers"].iloc[0]
    assert "data_provenance" in table["promotion_blockers"].iloc[0]
    assert "missing" in set(table["status"])
    kline_gate = table.loc[table["gate_name"] == "kline_pattern_factor_wfo"].iloc[0]
    assert kline_gate["status"] == "missing"
    assert kline_gate["blocks_promotion"]


def test_data_provenance_table_flags_feature_cache_without_metadata(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    config.ensure_directories()
    (config.cache_dir / "btcusdt_1h_10d.sqlite").write_text("placeholder", encoding="utf-8")
    (config.cache_dir / "btcusdt_1h_10d.meta.json").write_text('{"source": "binance"}', encoding="utf-8")
    (config.cache_dir / "btcusdt_funding_10d.csv").write_text("funding_time,funding_rate\n1,0.0\n", encoding="utf-8")

    table = build_data_provenance_table(config)
    kline = table.loc[(table["symbol"] == "BTCUSDT") & (table["feature"] == "kline")].iloc[0]
    funding = table.loc[(table["symbol"] == "BTCUSDT") & (table["feature"] == "funding")].iloc[0]

    assert kline["status"] == "met"
    assert funding["status"] == "not_met"
    assert funding["source"] == "cache_unknown"
    paths = write_data_provenance_report(config)
    assert all(path.exists() for path in paths)
    assert "Data Provenance" in paths[2].read_text(encoding="utf-8")


def test_data_provenance_table_blocks_partial_binance_feature_cache(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=1095,
        strategy_profile="experimental",
        experimental_factors=("open_interest_divergence",),
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    config.ensure_directories()
    (config.cache_dir / "btcusdt_open_interest_1095d.csv").write_text(
        "timestamp,sum_open_interest,sum_open_interest_value\n1,10,20\n",
        encoding="utf-8",
    )
    (config.cache_dir / "btcusdt_open_interest_1095d.meta.json").write_text(
        '{"source": "binance_partial", "lookback_days": 1095, "coverage_lookback_days": 29}',
        encoding="utf-8",
    )

    table = build_data_provenance_table(config)
    row = table.loc[(table["symbol"] == "BTCUSDT") & (table["feature"] == "open_interest")].iloc[0]

    assert row["status"] == "not_met"
    assert row["source"] == "cache_binance_partial"
    assert row["blocks_promotion"]
    assert "29" in row["evidence"]
    assert "1095" in row["evidence"]


def test_data_provenance_table_excludes_default_long_window_open_interest(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=1095,
        strategy_profile="default",
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )
    config.ensure_directories()

    table = build_data_provenance_table(config)

    assert "open_interest" not in set(table["feature"])


def test_promotion_readiness_promotes_when_required_gates_pass(tmp_path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results")
    config.ensure_directories()
    prefix = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}"
    (prefix.parent / f"{prefix.name}_summary.json").write_text(
        '{"target_met": true, "failure_reasons": [], "data_source": "BTCUSDT:kline=cache_binance,funding=cache_binance,open_interest=cache_binance,premium_index=cache_binance"}',
        encoding="utf-8",
    )
    (prefix.parent / f"{prefix.name}_optuna_oos_stability.json").write_text(
        '[{"promotion_eligible": true, "decision": "promote", "promotion_blockers": "none", "pass_ratio": 1.0, "stable_ratio": 1.0}]',
        encoding="utf-8",
    )
    (prefix.parent / f"{prefix.name}_stress.json").write_text(
        '[{"scenario": "baseline", "passes_stage_gate": true}]',
        encoding="utf-8",
    )
    for suffix, column in (
        ("session_filter_wfo", "filtered_passes_baseline"),
        ("meta_filter_wfo", "filtered_passes_baseline"),
        ("correlation_cap_wfo", "selected_passes_baseline"),
        ("kline_pattern_factor_wfo", "selected_passes_baseline"),
    ):
        (prefix.parent / f"{prefix.name}_{suffix}.json").write_text(
            f'[{{"{column}": true, "delta_sharpe": 0.1}}]',
            encoding="utf-8",
        )

    table = build_promotion_readiness_table(config)
    assert table["decision"].iloc[0] == "promote"
    assert table["promotion_blockers"].iloc[0] == "none"
    kline_gate = table.loc[table["gate_name"] == "kline_pattern_factor_wfo"].iloc[0]
    assert kline_gate["status"] == "advisory"
    assert "1/1 K-line pattern factor windows" in kline_gate["evidence"]
    paths = write_promotion_readiness_report(config)
    assert all(path.exists() for path in paths)
    assert "Promotion Readiness" in paths[2].read_text(encoding="utf-8")


def test_promotion_readiness_rejects_dirty_data_provenance_even_when_targets_pass(tmp_path) -> None:
    config = BacktestConfig(cache_dir=tmp_path / "cache", results_dir=tmp_path / "results")
    config.ensure_directories()
    prefix = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}"
    (prefix.parent / f"{prefix.name}_summary.json").write_text(
        '{"target_met": true, "failure_reasons": [], "data_source": "BTCUSDT:kline=cache_binance,funding=cache_unknown"}',
        encoding="utf-8",
    )
    (prefix.parent / f"{prefix.name}_optuna_oos_stability.json").write_text(
        '[{"promotion_eligible": true, "decision": "promote", "promotion_blockers": "none", "pass_ratio": 1.0, "stable_ratio": 1.0}]',
        encoding="utf-8",
    )
    (prefix.parent / f"{prefix.name}_stress.json").write_text(
        '[{"scenario": "baseline", "passes_stage_gate": true}]',
        encoding="utf-8",
    )
    for suffix, column in (
        ("session_filter_wfo", "filtered_passes_baseline"),
        ("meta_filter_wfo", "filtered_passes_baseline"),
        ("correlation_cap_wfo", "selected_passes_baseline"),
        ("kline_pattern_factor_wfo", "selected_passes_baseline"),
    ):
        (prefix.parent / f"{prefix.name}_{suffix}.json").write_text(
            f'[{{"{column}": true, "delta_sharpe": 0.1}}]',
            encoding="utf-8",
        )

    table = build_promotion_readiness_table(config)

    assert table["decision"].iloc[0] == "reject"
    assert "data_provenance" in table["promotion_blockers"].iloc[0]
    data_gate = table.loc[table["gate_name"] == "data_provenance"].iloc[0]
    assert data_gate["status"] == "not_met"
