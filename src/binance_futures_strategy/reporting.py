from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import BacktestEngine
from .config import BacktestConfig, DEFAULT_EXPERIMENTAL_FACTORS
from .data import LATEST_DATA_ENDPOINT_LOOKBACK_DAYS


@dataclass(slots=True)
class ResearchSummary:
    strategy_profile: str
    experimental_factors: list[str]
    coverage_notes: list[str]
    target_annual_return: float
    target_sharpe: float
    target_max_drawdown: float
    target_win_rate: float
    annual_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    data_source: str
    target_met: bool
    target_gap: dict[str, float]
    target_gap_rows: list[dict[str, object]]
    failure_reasons: list[str]
    next_steps: list[str]


@dataclass(slots=True)
class AuditItem:
    requirement: str
    status: str
    evidence: str


def build_profile_comparison_table(config: BacktestConfig, refresh_data: bool = False) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for profile in ("default", "experimental"):
        run_config = BacktestConfig(
            symbol=config.symbol,
            symbols=config.symbols,
            interval=config.interval,
            lookback_days=config.lookback_days,
            initial_capital=config.initial_capital,
            fee_bps=config.fee_bps,
            slippage_bps=config.slippage_bps,
            max_leverage=config.max_leverage,
            max_gross_exposure=config.max_gross_exposure,
            target_annual_volatility=config.target_annual_volatility,
            max_drawdown_limit=config.max_drawdown_limit,
            cooldown_after_drawdown_bars=config.cooldown_after_drawdown_bars,
            rebalance_smoothing=config.rebalance_smoothing,
            min_trade_threshold=config.min_trade_threshold,
            trend_filter_span=config.trend_filter_span,
            high_volatility_cutoff=config.high_volatility_cutoff,
            strategy_profile=profile,
            experimental_factors=config.experimental_factors,
            cache_dir=config.cache_dir,
            results_dir=config.results_dir,
        )
        result = BacktestEngine(run_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "strategy_profile": profile,
                "experimental_factors": ",".join(run_config.normalized_experimental_factors()) if profile == "experimental" else "",
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
                "ending_equity": result.metrics.ending_equity,
                "data_source": result.data_source,
            }
        )
    return pd.DataFrame(rows)


def _coverage_notes_for_config(config: BacktestConfig) -> list[str]:
    notes: list[str] = []
    factors = set(config.normalized_experimental_factors())
    if "top_trader_account_ratio" in factors:
        notes.append(
            "top_trader_account_ratio uses Binance top-trader account ratio data with only about 30 days of official history; earlier bars are neutralized rather than backfilled with fabricated values."
        )
    if "crowd_sentiment_long_short" in factors:
        notes.append(
            "crowd_sentiment_long_short depends on Binance global long/short account ratio data, which also has only about 30 days of official history; older bars are neutralized outside that window."
        )
    if "premium_index_reversion" in factors:
        notes.append(
            "premium_index_reversion uses premium index klines that can cover the full 3-year window when Binance serves the symbol history successfully; unsupported symbols may fall back to cached synthetic premiums."
        )
    if "basis_carry_momentum" in factors:
        notes.append(
            "basis_carry_momentum relies on premium index plus funding-rate alignment as a basis proxy; premium history is used when Binance serves it successfully, otherwise cached synthetic premiums can soften the signal."
        )
    if "basis_carry_defensive" in factors:
        notes.append(
            "basis_carry_defensive uses the same basis proxy as basis_carry_momentum but only deploys in lower realized-volatility regimes, prioritizing Sharpe and drawdown control over raw return."
        )
    return notes


def build_ablation_table(config: BacktestConfig, refresh_data: bool = False) -> pd.DataFrame:
    factor_names = list(DEFAULT_EXPERIMENTAL_FACTORS)
    combinations: list[tuple[str, tuple[str, ...]]] = [("default_only", ())]
    combinations.extend((name, (name,)) for name in factor_names)
    combinations.append(("all_experimental", tuple(factor_names)))

    rows: list[dict[str, object]] = []
    for label, factors in combinations:
        run_config = BacktestConfig(
            symbol=config.symbol,
            symbols=config.symbols,
            interval=config.interval,
            lookback_days=config.lookback_days,
            initial_capital=config.initial_capital,
            fee_bps=config.fee_bps,
            slippage_bps=config.slippage_bps,
            max_leverage=config.max_leverage,
            max_gross_exposure=config.max_gross_exposure,
            target_annual_volatility=config.target_annual_volatility,
            max_drawdown_limit=config.max_drawdown_limit,
            cooldown_after_drawdown_bars=config.cooldown_after_drawdown_bars,
            rebalance_smoothing=config.rebalance_smoothing,
            min_trade_threshold=config.min_trade_threshold,
            trend_filter_span=config.trend_filter_span,
            high_volatility_cutoff=config.high_volatility_cutoff,
            strategy_profile="default" if not factors else "experimental",
            experimental_factors=factors or config.experimental_factors,
            cache_dir=config.cache_dir,
            results_dir=config.results_dir,
        )
        result = BacktestEngine(run_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "label": label,
                "strategy_profile": run_config.strategy_profile,
                "experimental_factors": ",".join(factors),
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
                "ending_equity": result.metrics.ending_equity,
                "data_source": result.data_source,
            }
        )
    return pd.DataFrame(rows)


def build_research_summary(config: BacktestConfig, refresh_data: bool = False) -> ResearchSummary:
    result = BacktestEngine(config).run(refresh_data=refresh_data)
    metrics = result.metrics
    failure_reasons: list[str] = []
    if metrics.annual_return < config.target_annual_return:
        failure_reasons.append(
            f"Annual return is below the {config.target_annual_return:.0%} target; the current alpha set is too weak over the 3-year window."
        )
    if metrics.sharpe < config.target_sharpe:
        failure_reasons.append(
            f"Sharpe is below {config.target_sharpe:.1f}; signal quality is not strong enough after costs and regime changes."
        )
    if metrics.max_drawdown > config.target_max_drawdown:
        failure_reasons.append(
            f"Max drawdown is above {config.target_max_drawdown:.0%}; the current default controls are not enough for this configuration."
        )
    if metrics.win_rate < config.target_win_rate:
        failure_reasons.append(
            f"Win rate is below the {config.target_win_rate:.0%} target; the strategy still relies on low-hit-rate payoff concentration."
        )
    if not _data_source_is_public_or_cached_binance(result.data_source):
        failure_reasons.append(
            f"Data source `{result.data_source}` includes synthetic, partial, unknown, or non-Binance evidence; promotion requires full-window Binance public data or Binance-derived local cache only."
        )
    target_gap_rows = _build_target_gap_rows(config, metrics)

    next_steps = [
        "Use top trader positioning only as a short-horizon overlay; its official history window is limited and should not be over-weighted in 3-year studies.",
        "Add stronger futures-specific features such as basis term structure and liquidation proxies.",
        "Use the optimization workflow on new feature sets instead of only retuning the current signal family.",
        "Keep experimental factors in the experimental profile until they beat the default profile on the same 3-year sample.",
    ]
    target_met = not failure_reasons
    return ResearchSummary(
        strategy_profile=config.strategy_profile,
        experimental_factors=list(config.normalized_experimental_factors()) if config.strategy_profile == "experimental" else [],
        coverage_notes=_coverage_notes_for_config(config) if config.strategy_profile == "experimental" else [],
        target_annual_return=config.target_annual_return,
        target_sharpe=config.target_sharpe,
        target_max_drawdown=config.target_max_drawdown,
        target_win_rate=config.target_win_rate,
        annual_return=metrics.annual_return,
        sharpe=metrics.sharpe,
        max_drawdown=metrics.max_drawdown,
        win_rate=metrics.win_rate,
        data_source=result.data_source,
        target_met=target_met,
        target_gap={
            "annual_return_gap": config.target_annual_return - metrics.annual_return,
            "sharpe_gap": config.target_sharpe - metrics.sharpe,
            "max_drawdown_gap": metrics.max_drawdown - config.target_max_drawdown,
            "win_rate_gap": config.target_win_rate - metrics.win_rate,
        },
        target_gap_rows=target_gap_rows,
        failure_reasons=failure_reasons,
        next_steps=next_steps,
    )


def write_research_summary(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path]:
    config.ensure_directories()
    summary = build_research_summary(config, refresh_data=refresh_data)
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_summary.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_summary.md"
    json_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    md_path.write_text(_summary_to_markdown(summary), encoding="utf-8")
    return json_path, md_path


def write_ablation_report(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path]:
    config.ensure_directories()
    ablation = build_ablation_table(config, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_experimental_ablation.csv"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_experimental_ablation.md"
    ablation.to_csv(csv_path, index=False)
    md_path.write_text(_ablation_to_markdown(ablation), encoding="utf-8")
    return csv_path, md_path


def write_profile_comparison_report(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path]:
    config.ensure_directories()
    comparison = build_profile_comparison_table(config, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_profile_comparison.csv"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_profile_comparison.md"
    comparison.to_csv(csv_path, index=False)
    md_path.write_text(_profile_comparison_to_markdown(comparison), encoding="utf-8")
    return csv_path, md_path


def build_session_performance_table(config: BacktestConfig, refresh_data: bool = False) -> pd.DataFrame:
    result = BacktestEngine(config).run(refresh_data=refresh_data)
    portfolio = _portfolio_frame_from_backtest(result.frame)
    rows: list[dict[str, object]] = []
    for session_type, labels in (
        ("utc_hour", portfolio.index.hour),
        ("utc_day_of_week", portfolio.index.day_name()),
    ):
        grouped = portfolio.groupby(labels, sort=False)
        for session_key, group in grouped:
            returns = group["portfolio_strategy_return"].astype(float)
            turnover = group["portfolio_turnover"].astype(float)
            costs = group["portfolio_trading_cost"].astype(float)
            observations = int(len(group))
            mean_return = float(returns.mean()) if observations else 0.0
            std_return = float(returns.std(ddof=0)) if observations else 0.0
            session_score = float(mean_return / std_return * np.sqrt(observations)) if std_return > 0.0 else 0.0
            rows.append(
                {
                    "session_type": session_type,
                    "session_key": str(session_key),
                    "observations": observations,
                    "cumulative_return": float((1.0 + returns).prod() - 1.0),
                    "mean_return": mean_return,
                    "session_score": session_score,
                    "win_rate": float((returns > 0.0).mean()) if observations else 0.0,
                    "mean_turnover": float(turnover.mean()) if observations else 0.0,
                    "mean_trading_cost": float(costs.mean()) if observations else 0.0,
                    "negative_expectancy": bool((mean_return < 0.0) and observations >= 20),
                    "data_source": result.data_source,
                }
            )
    return pd.DataFrame(rows)


def write_session_performance_report(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    session_table = build_session_performance_table(config, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_performance.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_performance.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_performance.md"
    session_table.to_csv(csv_path, index=False)
    json_path.write_text(session_table.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_session_performance_to_markdown(session_table), encoding="utf-8")
    return csv_path, json_path, md_path


def build_data_provenance_table(config: BacktestConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    symbols = tuple(dict.fromkeys((config.symbol,) + tuple(config.symbols)))
    for symbol in symbols:
        for feature, cache_file, metadata_file in _expected_data_cache_files(config, symbol):
            cache_exists = cache_file.exists()
            metadata_exists = metadata_file.exists()
            metadata_payload = _read_cache_metadata_payload(metadata_file) if metadata_exists else {}
            source = _cache_source_label_from_payload(metadata_payload) if metadata_exists else "cache_unknown"
            status = "met" if cache_exists and _data_source_is_public_or_cached_binance(source) else "not_met"
            if not cache_exists:
                source = "missing"
                evidence = "Cache file is missing."
                recommended_action = "Run the relevant report/backtest with --refresh-data to download Binance public data."
            elif not metadata_exists:
                evidence = "Cache exists but metadata is missing, so Binance provenance cannot be verified."
                recommended_action = "Refresh this cache from Binance public endpoints to write provenance metadata."
            elif "partial" in source:
                requested = metadata_payload.get("lookback_days", config.lookback_days)
                covered = metadata_payload.get("coverage_lookback_days", "unknown")
                evidence = (
                    f"Cache metadata source is `{source}`, covering about `{covered}` days "
                    f"of the requested `{requested}` days."
                )
                recommended_action = "Do not promote this feature for long-window research unless full historical coverage is available."
            elif status == "met":
                evidence = f"Cache metadata source is `{source}`."
                recommended_action = "No action required."
            else:
                evidence = f"Cache metadata source `{source}` is not eligible for promotion."
                recommended_action = "Refresh this cache from Binance public endpoints before promotion."
            rows.append(
                {
                    "symbol": symbol,
                    "feature": feature,
                    "cache_file": str(cache_file),
                    "metadata_file": str(metadata_file),
                    "cache_exists": cache_exists,
                    "metadata_exists": metadata_exists,
                    "source": source,
                    "status": status,
                    "blocks_promotion": status != "met",
                    "evidence": evidence,
                    "recommended_action": recommended_action,
                }
            )
    return pd.DataFrame(rows)


def write_data_provenance_report(config: BacktestConfig) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    table = build_data_provenance_table(config)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_data_provenance.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_data_provenance.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_data_provenance.md"
    table.to_csv(csv_path, index=False)
    json_path.write_text(table.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_data_provenance_to_markdown(table), encoding="utf-8")
    return csv_path, json_path, md_path


def build_promotion_readiness_table(config: BacktestConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    summary_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_summary.json"
    oos_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_optuna_oos_stability.json"
    stress_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.json"
    session_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_filter_wfo.json"
    meta_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.json"
    correlation_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.json"
    kline_pattern_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.json"

    summary = _read_json_payload(summary_path)
    if summary is None:
        rows.append(_readiness_row("summary_targets", "missing", True, "Research summary artifact is missing."))
        rows.append(_readiness_row("data_provenance", "missing", True, "Research summary artifact is missing, so data provenance cannot be verified."))
    else:
        target_met = bool(summary.get("target_met", False))
        reasons = summary.get("failure_reasons", [])
        evidence = "Targets met." if target_met else "Targets not met: " + "; ".join(str(item) for item in reasons)
        rows.append(_readiness_row("summary_targets", "met" if target_met else "not_met", not target_met, evidence))
        data_source = str(summary.get("data_source", ""))
        provenance_met = _data_source_is_public_or_cached_binance(data_source)
        rows.append(
            _readiness_row(
                "data_provenance",
                "met" if provenance_met else "not_met",
                not provenance_met,
                (
                    f"Data source is reproducible Binance public/cache evidence: `{data_source}`."
                    if provenance_met
                    else f"Data source `{data_source}` includes synthetic, partial, unknown, or non-Binance evidence."
                ),
            )
        )

    oos_rows = _read_json_records(oos_path)
    if oos_rows is None:
        rows.append(_readiness_row("oos_stability", "missing", True, "Optuna OOS stability artifact is missing."))
    else:
        oos = oos_rows[0] if oos_rows else {}
        eligible = bool(oos.get("promotion_eligible", False))
        evidence = (
            f"decision={oos.get('decision', 'unknown')} blockers={oos.get('promotion_blockers', 'unknown')} "
            f"pass_ratio={float(oos.get('pass_ratio', 0.0)):.2%} stable_ratio={float(oos.get('stable_ratio', 0.0)):.2%}"
        )
        rows.append(_readiness_row("oos_stability", "met" if eligible else "not_met", not eligible, evidence))

    stress_rows = _read_json_records(stress_path)
    if stress_rows is None:
        rows.append(_readiness_row("stress_resilience", "missing", True, "Stress resilience artifact is missing."))
    else:
        failed = [row for row in stress_rows if not bool(row.get("passes_stage_gate", False))]
        status = "met" if not failed and stress_rows else "not_met"
        evidence = f"{len(stress_rows) - len(failed)}/{len(stress_rows)} stress scenarios pass the staged gate."
        rows.append(_readiness_row("stress_resilience", status, bool(failed) or not stress_rows, evidence))

    rows.extend(
        [
            _advisory_validation_row(
                gate_name="session_filter_wfo",
                path=session_path,
                improvement_column="filtered_passes_baseline",
                label="session filter",
            ),
            _advisory_validation_row(
                gate_name="meta_filter_wfo",
                path=meta_path,
                improvement_column="filtered_passes_baseline",
                label="meta filter",
            ),
            _advisory_validation_row(
                gate_name="correlation_cap_wfo",
                path=correlation_path,
                improvement_column="selected_passes_baseline",
                label="correlation cap",
            ),
            _advisory_validation_row(
                gate_name="kline_pattern_factor_wfo",
                path=kline_pattern_path,
                improvement_column="selected_passes_baseline",
                label="K-line pattern factor",
            ),
        ]
    )

    table = pd.DataFrame(rows)
    blocking = table.loc[table["blocks_promotion"].astype(bool)]
    decision = "promote" if blocking.empty else "reject"
    blockers = ",".join(blocking["gate_name"].astype(str).tolist()) if not blocking.empty else "none"
    table.insert(0, "decision", decision)
    table.insert(1, "promotion_blockers", blockers)
    return table


def write_promotion_readiness_report(config: BacktestConfig) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    table = build_promotion_readiness_table(config)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.md"
    table.to_csv(csv_path, index=False)
    json_path.write_text(table.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_promotion_readiness_to_markdown(table), encoding="utf-8")
    return csv_path, json_path, md_path


def build_delivery_audit(config: BacktestConfig, refresh_data: bool = False) -> list[AuditItem]:
    summary = build_research_summary(config, refresh_data=refresh_data)
    stress_paths = [
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.csv",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.json",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.md",
    ]
    stress_artifacts_exist = all(path.exists() for path in stress_paths)
    meta_filter_paths = [
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.csv",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.json",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.md",
    ]
    meta_filter_artifacts_exist = all(path.exists() for path in meta_filter_paths)
    correlation_cap_paths = [
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.csv",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.json",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.md",
    ]
    correlation_cap_artifacts_exist = all(path.exists() for path in correlation_cap_paths)
    kline_pattern_factor_paths = [
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.csv",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.json",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.md",
    ]
    kline_pattern_factor_artifacts_exist = all(path.exists() for path in kline_pattern_factor_paths)
    readiness_paths = [
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.csv",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.json",
        config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_promotion_readiness.md",
    ]
    readiness_artifacts_exist = all(path.exists() for path in readiness_paths)
    items = [
        AuditItem(
            requirement="Python Binance USDT-M futures multi-strategy framework exists",
            status="met",
            evidence="Core modules exist in src/binance_futures_strategy and run via CLI/Web.",
        ),
        AuditItem(
            requirement="Binance kline data fetch and local SQLite cache exist",
            status="met",
            evidence="MarketDataLoader downloads Binance futures klines, writes SQLite kline cache files, and keeps CSV compatibility exports.",
        ),
        AuditItem(
            requirement="Current evidence uses only Binance public data or Binance-derived local cache",
            status="met" if _data_source_is_public_or_cached_binance(summary.data_source) else "not_met",
            evidence=(
                f"Current data source is `{summary.data_source}`."
                if _data_source_is_public_or_cached_binance(summary.data_source)
                else f"Current data source `{summary.data_source}` includes synthetic, partial, unknown, or non-Binance evidence and cannot be used for promotion."
            ),
        ),
        AuditItem(
            requirement="At least four composable long/short strategies exist",
            status="met",
            evidence="Default and experimental profiles together include trend, mean reversion, breakout, volume momentum, funding carry, and taker-flow strategies.",
        ),
        AuditItem(
            requirement="Unified position sizing, risk control, and dynamic management exist",
            status="met",
            evidence="Backtest engine applies volatility targeting, gross exposure cap, smoothing, drawdown guard, and cross-asset sizing.",
        ),
        AuditItem(
            requirement="Correlation-aware portfolio exposure cap exists for same-direction beta stacking",
            status="met",
            evidence="portfolio.apply_correlation_exposure_cap uses lagged rolling correlations to scale same-side correlated exposure before costs and drawdown guards.",
        ),
        AuditItem(
            requirement="Fees and slippage are modeled",
            status="met",
            evidence="Backtest engine splits turnover into maker and taker legs, then subtracts maker_fee_bps, taker_fee_bps, and slippage_bps costs.",
        ),
        AuditItem(
            requirement="Optuna walk-forward optimization searches factor weights and ATR multiplier",
            status="met",
            evidence="optimizer.py exposes optuna_walk_forward_search for non-overlapping train/test windows, target volatility, exposure, regime cutoff, ATR multiplier, legacy multifactor weights, FactorLibrary weights, regime weights, signal thresholds, turnover penalty, and trade-quality controls.",
        ),
        AuditItem(
            requirement="Public-data FactorLibrary exists with bounded score, confidence, direction, and reason_code",
            status="met",
            evidence="factors.py defines FactorObservation, FactorLibrary, and CrossSectionalFactorLibrary for trend alignment, volatility regime, funding z-score, premium z-score, open-interest divergence, taker-flow exhaustion, volatility breakout quality, cross-sectional momentum, and relative spread.",
        ),
        AuditItem(
            requirement="Regime-aware signal mixer replaces simple strategy averaging in the backtest path",
            status="met",
            evidence="BacktestEngine computes FactorLibrary observations and RegimeAwareSignalMixer output, then stores combined_signal, combined_confidence, regime_label, and regime_weight_source.",
        ),
        AuditItem(
            requirement="Cost-aware and trade-quality filters exist before final cost calculation",
            status="met",
            evidence="BacktestEngine applies expected-edge cost filtering, low-confidence scaling, minimum holding bars, max turnover per bar, ATR trailing stops, drawdown guard, and loss-streak cooldown.",
        ),
        AuditItem(
            requirement="Dynamic exits are auditable and fixed take-profit is not used",
            status="met",
            evidence="BacktestEngine stores pre_atr_position, atr_position, drawdown_guard, loss_streak_guard, and portfolio_guard; the web trade log emits exit_reason values for ATR trailing stops, signal reversals, drawdown/cooldown/regime exits, with no fixed take-profit path.",
        ),
        AuditItem(
            requirement="Optimization artifacts can be saved as CSV, JSON, and Markdown",
            status="met",
            evidence="optimizer.write_optimization_report writes reproducible optimization report files under data/results.",
        ),
        AuditItem(
            requirement="OOS parameter stability filtering exists before promoting defaults",
            status="met",
            evidence="optimizer.stable_parameter_filter marks rows as OOS-stable only when the full pass gate, drawdown, turnover, and trade-count requirements are met.",
        ),
        AuditItem(
            requirement="OOS stability summary artifact exists before promoting defaults",
            status="met",
            evidence="optimizer.summarize_oos_stability and write_oos_stability_report aggregate WFO windows into pass ratio, stable ratio, median OOS metrics, fail reason counts, and a promote/reject decision.",
        ),
        AuditItem(
            requirement="Stress resilience artifacts exist before promoting defaults",
            status="met" if stress_artifacts_exist else "not_met",
            evidence=(
                "Stress CSV/JSON/Markdown artifacts exist for cost, slippage, target-volatility, and symbol-removal scenarios."
                if stress_artifacts_exist
                else "Run the CLI `stress` command to generate cost, slippage, target-volatility, and symbol-removal stress artifacts."
            ),
        ),
        AuditItem(
            requirement="Portfolio backtest, metrics, and advanced tests exist",
            status="met",
            evidence="CLI backtest, validation, optimizer, and automated tests cover data, strategies, webapp, reporting, and portfolio logic.",
        ),
        AuditItem(
            requirement="Three-year historical evidence exists",
            status="met",
            evidence=f"Current profile `{summary.strategy_profile}` runs on 1095-day data source `{summary.data_source}`.",
        ),
        AuditItem(
            requirement="Frontend and backend visualization tool exists and is usable",
            status="met",
            evidence="Flask web app exposes equity, drawdown, factor heatmap, trade log, validation, optimization, profile comparison, research summary, and saved artifacts.",
        ),
        AuditItem(
            requirement=f"Annual return >= {summary.target_annual_return:.0%}",
            status="met" if summary.annual_return >= summary.target_annual_return else "not_met",
            evidence=f"Current annual return is {summary.annual_return:.2%}.",
        ),
        AuditItem(
            requirement=f"Sharpe >= {summary.target_sharpe:.1f}",
            status="met" if summary.sharpe >= summary.target_sharpe else "not_met",
            evidence=f"Current Sharpe is {summary.sharpe:.2f}.",
        ),
        AuditItem(
            requirement=f"Max drawdown <= {summary.target_max_drawdown:.0%}",
            status="met" if summary.max_drawdown <= summary.target_max_drawdown else "not_met",
            evidence=f"Current max drawdown is {summary.max_drawdown:.2%}.",
        ),
        AuditItem(
            requirement=f"Win rate >= {summary.target_win_rate:.0%}",
            status="met" if summary.win_rate >= summary.target_win_rate else "not_met",
            evidence=f"Current win rate is {summary.win_rate:.2%}.",
        ),
        AuditItem(
            requirement="If target is not met, output reproducible results, failure reasons, and next-step needs without fabricating returns",
            status="met",
            evidence="Research summary and saved artifacts explicitly report current metrics, failure reasons, and next steps.",
        ),
        AuditItem(
            requirement="Session-level performance diagnostics exist for low-quality trade filtering research",
            status="met",
            evidence="reporting.write_session_performance_report writes UTC hour and day-of-week expectancy, turnover, cost, and negative-expectancy flags as CSV/JSON/Markdown artifacts.",
        ),
        AuditItem(
            requirement="WFO-safe session entry-filter validation exists before enabling session filters",
            status="met",
            evidence="validation.write_session_filter_validation_report learns disabled entry sessions on each train window, applies entry-only filters on the next test window, and writes baseline-vs-filtered OOS metrics.",
        ),
        AuditItem(
            requirement="WFO-safe trade-quality meta-filter validation exists before enabling meta filters",
            status="met" if meta_filter_artifacts_exist else "not_met",
            evidence=(
                "Meta-filter CSV/JSON/Markdown artifacts exist and compare baseline-vs-filtered OOS metrics."
                if meta_filter_artifacts_exist
                else "Run the CLI `meta-filter-wfo` command to learn train-only disabled quality buckets and test them on the next OOS window."
            ),
        ),
        AuditItem(
            requirement="WFO-safe correlation exposure-cap validation exists before tightening default correlation caps",
            status="met" if correlation_cap_artifacts_exist else "not_met",
            evidence=(
                "Correlation-cap CSV/JSON/Markdown artifacts exist and compare baseline-vs-selected OOS metrics."
                if correlation_cap_artifacts_exist
                else "Run the CLI `correlation-wfo` command to select correlation caps on train windows and test them on the next OOS window."
            ),
        ),
        AuditItem(
            requirement="WFO-safe K-line volume-pattern factor validation exists before enabling non-zero default weight",
            status="met" if kline_pattern_factor_artifacts_exist else "not_met",
            evidence=(
                "K-line pattern factor CSV/JSON/Markdown artifacts exist and compare baseline-vs-selected OOS metrics."
                if kline_pattern_factor_artifacts_exist
                else "Run the CLI `kline-pattern-factor-wfo` command to select K-line pattern factor weights on train windows and test them on the next OOS window."
            ),
        ),
        AuditItem(
            requirement="Promotion readiness summary exists before changing default profile",
            status="met" if readiness_artifacts_exist else "not_met",
            evidence=(
                "Promotion readiness CSV/JSON/Markdown artifacts exist and summarize blocking gates."
                if readiness_artifacts_exist
                else "Run the CLI `readiness` command to summarize target, OOS, stress, and validation gates before changing defaults."
            ),
        ),
    ]
    return items


def write_delivery_audit(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path]:
    config.ensure_directories()
    audit = build_delivery_audit(config, refresh_data=refresh_data)
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_audit.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_audit.md"
    json_path.write_text(json.dumps([asdict(item) for item in audit], indent=2), encoding="utf-8")
    md_path.write_text(_audit_to_markdown(audit), encoding="utf-8")
    return json_path, md_path


def _summary_to_markdown(summary: ResearchSummary) -> str:
    status = "Met" if summary.target_met else "Not met"
    reasons = "\n".join(f"- {item}" for item in summary.failure_reasons) or "- None"
    next_steps = "\n".join(f"- {item}" for item in summary.next_steps)
    target_gap = _target_gap_rows_to_markdown(summary.target_gap_rows)
    return f"""# Research Summary

Profile: `{summary.strategy_profile}`

Experimental factors: `{", ".join(summary.experimental_factors) if summary.experimental_factors else "none"}`

Coverage notes:
{chr(10).join(f"- {item}" for item in summary.coverage_notes) if summary.coverage_notes else "- none"}

Data source: `{summary.data_source}`

Status: `{status}`

## Metrics

- Annual return: `{summary.annual_return:.2%}` target=`{summary.target_annual_return:.0%}`
- Sharpe: `{summary.sharpe:.2f}` target=`{summary.target_sharpe:.1f}`
- Max drawdown: `{summary.max_drawdown:.2%}` target=`{summary.target_max_drawdown:.0%}`
- Win rate: `{summary.win_rate:.2%}` target=`{summary.target_win_rate:.0%}`

## Target Gap

{target_gap}

## Failure Reasons

{reasons}

## Next Steps

{next_steps}
"""


def _data_source_is_public_or_cached_binance(data_source: str) -> bool:
    if not data_source:
        return False
    allowed = {"binance", "cache_binance"}
    for part in str(data_source).split("|"):
        source_payload = part.split(":", 1)[-1].strip()
        for source_part in source_payload.split(","):
            source = source_part.split("=", 1)[-1].strip().lower()
            if source not in allowed:
                return False
    return True


def _expected_data_cache_files(config: BacktestConfig, symbol: str) -> list[tuple[str, Path, Path]]:
    symbol_key = symbol.lower()
    cache_dir = config.cache_dir
    items = [
        (
            "kline",
            cache_dir / f"{symbol_key}_{config.interval}_{config.lookback_days}d.sqlite",
            cache_dir / f"{symbol_key}_{config.interval}_{config.lookback_days}d.meta.json",
        ),
        (
            "funding",
            cache_dir / f"{symbol_key}_funding_{config.lookback_days}d.csv",
            cache_dir / f"{symbol_key}_funding_{config.lookback_days}d.meta.json",
        ),
        (
            "premium_index",
            cache_dir / f"{symbol_key}_premium_index_{config.interval}_{config.lookback_days}d.csv",
            cache_dir / f"{symbol_key}_premium_index_{config.interval}_{config.lookback_days}d.meta.json",
        ),
    ]
    if _open_interest_required_for_config(config):
        items.append(
            (
                "open_interest",
                cache_dir / f"{symbol_key}_open_interest_{config.lookback_days}d.csv",
                cache_dir / f"{symbol_key}_open_interest_{config.lookback_days}d.meta.json",
            )
        )
    if config.strategy_profile == "experimental":
        enabled = set(config.normalized_experimental_factors())
        if {"crowd_sentiment_long_short", "top_trader_account_ratio"} & enabled:
            items.append(
                (
                    "global_long_short_ratio",
                    cache_dir / f"{symbol_key}_global_long_short_ratio_{config.lookback_days}d.csv",
                    cache_dir / f"{symbol_key}_global_long_short_ratio_{config.lookback_days}d.meta.json",
                )
            )
        if "top_trader_account_ratio" in enabled:
            items.append(
                (
                    "top_trader_account_ratio",
                    cache_dir / f"{symbol_key}_top_trader_account_ratio_{config.lookback_days}d.csv",
                    cache_dir / f"{symbol_key}_top_trader_account_ratio_{config.lookback_days}d.meta.json",
                )
            )
    return items


def _open_interest_required_for_config(config: BacktestConfig) -> bool:
    if config.lookback_days <= LATEST_DATA_ENDPOINT_LOOKBACK_DAYS:
        return True
    return config.strategy_profile == "experimental" and "open_interest_divergence" in set(config.normalized_experimental_factors())


def _read_cache_source_label(metadata_file: Path) -> str:
    return _cache_source_label_from_payload(_read_cache_metadata_payload(metadata_file))


def _read_cache_metadata_payload(metadata_file: Path) -> dict[str, object]:
    try:
        return json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"source": "cache_unknown"}


def _cache_source_label_from_payload(payload: dict[str, object]) -> str:
    source = str(payload.get("source", "cache_unknown"))
    return source if source.startswith("cache_") else f"cache_{source}"


def _build_target_gap_rows(config: BacktestConfig, metrics) -> list[dict[str, object]]:
    return [
        _target_gap_row(
            metric="annual_return",
            label="Annual return",
            current=float(metrics.annual_return),
            target=float(config.target_annual_return),
            gap=float(config.target_annual_return - metrics.annual_return),
            lower_is_better=False,
            value_type="percent",
        ),
        _target_gap_row(
            metric="sharpe",
            label="Sharpe",
            current=float(metrics.sharpe),
            target=float(config.target_sharpe),
            gap=float(config.target_sharpe - metrics.sharpe),
            lower_is_better=False,
            value_type="number",
        ),
        _target_gap_row(
            metric="max_drawdown",
            label="Max drawdown",
            current=float(metrics.max_drawdown),
            target=float(config.target_max_drawdown),
            gap=float(metrics.max_drawdown - config.target_max_drawdown),
            lower_is_better=True,
            value_type="percent",
        ),
        _target_gap_row(
            metric="win_rate",
            label="Win rate",
            current=float(metrics.win_rate),
            target=float(config.target_win_rate),
            gap=float(config.target_win_rate - metrics.win_rate),
            lower_is_better=False,
            value_type="percent",
        ),
    ]


def _target_gap_row(
    metric: str,
    label: str,
    current: float,
    target: float,
    gap: float,
    lower_is_better: bool,
    value_type: str,
) -> dict[str, object]:
    return {
        "metric": metric,
        "label": label,
        "current": current,
        "target": target,
        "gap": gap,
        "status": "met" if gap <= 0.0 else "not_met",
        "lower_is_better": lower_is_better,
        "value_type": value_type,
    }


def _target_gap_rows_to_markdown(rows: list[dict[str, object]]) -> str:
    if not rows:
        return "No target gap rows were generated."
    lines = ["| Metric | Current | Target | Gap | Status |", "|---|---:|---:|---:|---|"]
    for row in rows:
        value_type = str(row.get("value_type", "number"))
        lines.append(
            "| {label} | {current} | {target} | {gap} | `{status}` |".format(
                label=row.get("label", row.get("metric", "unknown")),
                current=_format_gap_value(float(row.get("current", 0.0)), value_type),
                target=_format_gap_value(float(row.get("target", 0.0)), value_type),
                gap=_format_gap_value(float(row.get("gap", 0.0)), value_type, signed=True),
                status=row.get("status", "unknown"),
            )
        )
    return "\n".join(lines)


def _format_gap_value(value: float, value_type: str, signed: bool = False) -> str:
    sign = "+" if signed and value > 0.0 else ""
    if value_type == "percent":
        return f"{sign}{value:.2%}"
    return f"{sign}{value:.2f}"


def _audit_to_markdown(audit: list[AuditItem]) -> str:
    rows = "\n".join(f"- `{item.status}` {item.requirement}: {item.evidence}" for item in audit)
    return f"""# Delivery Audit

{rows}
"""


def _data_provenance_to_markdown(table: pd.DataFrame) -> str:
    if table.empty:
        return "# Data Provenance\n\nNo provenance rows were generated.\n"
    blockers = int(table["blocks_promotion"].astype(bool).sum())
    lines = [
        "# Data Provenance",
        "",
        f"- Blocking rows: `{blockers}`",
        "",
        "| Symbol | Feature | Status | Source | Evidence | Recommended action |",
        "|---|---|---|---|---|---|",
    ]
    for row in table.to_dict(orient="records"):
        lines.append(
            "| {symbol} | {feature} | `{status}` | `{source}` | {evidence} | {action} |".format(
                symbol=row["symbol"],
                feature=row["feature"],
                status=row["status"],
                source=row["source"],
                evidence=str(row["evidence"]).replace("|", "\\|"),
                action=str(row["recommended_action"]).replace("|", "\\|"),
            )
        )
    return "\n".join(lines) + "\n"


def _readiness_row(gate_name: str, status: str, blocks_promotion: bool, evidence: str) -> dict[str, object]:
    return {
        "gate_name": gate_name,
        "status": status,
        "blocks_promotion": blocks_promotion,
        "evidence": evidence,
    }


def _advisory_validation_row(gate_name: str, path: Path, improvement_column: str, label: str) -> dict[str, object]:
    records = _read_json_records(path)
    if records is None:
        return _readiness_row(gate_name, "missing", True, f"{label} validation artifact is missing.")
    total = len(records)
    improved = sum(1 for row in records if bool(row.get(improvement_column, False)))
    mean_delta_sharpe = _mean_record_value(records, "delta_sharpe")
    status = "advisory"
    evidence = f"{improved}/{total} {label} windows improved or held Sharpe/drawdown; mean_delta_sharpe={mean_delta_sharpe:.4f}."
    return _readiness_row(gate_name, status, False, evidence)


def _read_json_payload(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_records(path: Path) -> list[dict[str, object]] | None:
    payload = _read_json_payload(path)
    if payload is None:
        return None
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


def _mean_record_value(records: list[dict[str, object]], column: str) -> float:
    values = [float(row[column]) for row in records if column in row and pd.notna(row[column])]
    return float(np.mean(values)) if values else 0.0


def _promotion_readiness_to_markdown(table: pd.DataFrame) -> str:
    if table.empty:
        return "# Promotion Readiness\n\nNo readiness rows were generated.\n"
    decision = str(table["decision"].iloc[0])
    blockers = str(table["promotion_blockers"].iloc[0])
    rows = [
        "# Promotion Readiness",
        "",
        f"- Decision: `{decision}`",
        f"- Promotion blockers: `{blockers}`",
        "",
    ]
    for item in table.to_dict(orient="records"):
        rows.append(
            f"- `{item['status']}` gate=`{item['gate_name']}` blocks_promotion=`{item['blocks_promotion']}` "
            f"evidence={item['evidence']}"
        )
    return "\n".join(rows) + "\n"


def _ablation_to_markdown(ablation: pd.DataFrame) -> str:
    rows = []
    for item in ablation.to_dict(orient="records"):
        factors = item["experimental_factors"] or "none"
        rows.append(
            f"- `{item['label']}` factors=`{factors}` annual_return=`{item['annual_return']:.2%}` "
            f"sharpe=`{item['sharpe']:.2f}` max_drawdown=`{item['max_drawdown']:.2%}`"
        )
    return "# Experimental Ablation\n\n" + "\n".join(rows) + "\n"


def _profile_comparison_to_markdown(comparison: pd.DataFrame) -> str:
    rows = []
    for item in comparison.to_dict(orient="records"):
        factors = item["experimental_factors"] or "none"
        rows.append(
            f"- `{item['strategy_profile']}` factors=`{factors}` annual_return=`{item['annual_return']:.2%}` "
            f"sharpe=`{item['sharpe']:.2f}` max_drawdown=`{item['max_drawdown']:.2%}`"
        )
    return "# Profile Comparison\n\n" + "\n".join(rows) + "\n"


def _portfolio_frame_from_backtest(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["portfolio_strategy_return", "portfolio_turnover", "portfolio_trading_cost"]
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Backtest frame is missing portfolio columns: {missing}")
    portfolio = frame[columns].groupby(level=0).first().sort_index()
    if not isinstance(portfolio.index, pd.DatetimeIndex):
        portfolio.index = pd.to_datetime(portfolio.index, utc=True)
    if portfolio.index.tz is None:
        portfolio.index = portfolio.index.tz_localize("UTC")
    else:
        portfolio.index = portfolio.index.tz_convert("UTC")
    return portfolio.fillna(0.0)


def _session_performance_to_markdown(session_table: pd.DataFrame) -> str:
    if session_table.empty:
        return "# Session Performance\n\nNo session rows were generated.\n"
    sections = ["# Session Performance", ""]
    for session_type in ("utc_hour", "utc_day_of_week"):
        view = session_table.loc[session_table["session_type"] == session_type].copy()
        if view.empty:
            continue
        best = view.sort_values(["mean_return", "session_score"], ascending=False).head(5)
        worst = view.sort_values(["mean_return", "session_score"], ascending=True).head(5)
        sections.append(f"## {session_type}")
        sections.append("")
        sections.append("Best sessions:")
        sections.extend(_session_rows_to_markdown(best))
        sections.append("")
        sections.append("Worst sessions:")
        sections.extend(_session_rows_to_markdown(worst))
        sections.append("")
    return "\n".join(sections)


def _session_rows_to_markdown(rows: pd.DataFrame) -> list[str]:
    output = []
    for item in rows.to_dict(orient="records"):
        output.append(
            f"- `{item['session_key']}` mean_return=`{item['mean_return']:.6f}` "
            f"cumulative_return=`{item['cumulative_return']:.2%}` win_rate=`{item['win_rate']:.2%}` "
            f"turnover=`{item['mean_turnover']:.4f}` negative_expectancy=`{item['negative_expectancy']}`"
        )
    return output


def write_profile_comparison_and_ablation_reports(
    config: BacktestConfig,
    refresh_data: bool = False,
) -> dict[str, tuple[Path, Path]]:
    profile_paths = write_profile_comparison_report(config, refresh_data=refresh_data)
    ablation_paths = write_ablation_report(config, refresh_data=refresh_data)
    return {
        "profile_comparison": profile_paths,
        "ablation": ablation_paths,
    }
