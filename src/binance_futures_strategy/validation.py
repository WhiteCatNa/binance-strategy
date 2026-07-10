from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
import json
from pathlib import Path

import pandas as pd

from .analytics import compute_metrics
from .backtest import BacktestEngine, BacktestResult
from .config import BacktestConfig
from .data import INTERVAL_TO_MINUTES
from .optimizer import _rolling_windows
from .portfolio import estimate_transaction_costs


@dataclass(slots=True)
class ValidationRun:
    label: str
    result: BacktestResult


def walk_forward_validation(
    base_config: BacktestConfig,
    windows: list[int],
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for lookback in windows:
        config = replace(base_config, lookback_days=lookback)
        result = BacktestEngine(config).run(refresh_data=refresh_data)
        rows.append(
            {
                "label": f"wf_{lookback}d",
                "lookback_days": lookback,
                "data_source": result.data_source,
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
            }
        )
    return pd.DataFrame(rows)


def stress_test_parameters(
    base_config: BacktestConfig,
    fee_bps_values: list[float],
    slippage_bps_values: list[float],
    target_vol_values: list[float],
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fee_bps, slippage_bps, target_vol in product(fee_bps_values, slippage_bps_values, target_vol_values):
        config = replace(
            base_config,
            fee_bps=fee_bps,
            maker_fee_bps=max(0.0, fee_bps - 1.0),
            taker_fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            target_annual_volatility=target_vol,
        )
        result = BacktestEngine(config).run(refresh_data=refresh_data)
        rows.append(
            {
                "fee_bps": fee_bps,
                "maker_fee_bps": max(0.0, fee_bps - 1.0),
                "taker_fee_bps": fee_bps,
                "slippage_bps": slippage_bps,
                "target_annual_volatility": target_vol,
                "data_source": result.data_source,
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
            }
        )
    return pd.DataFrame(rows)


def build_stress_resilience_table(base_config: BacktestConfig, refresh_data: bool = False) -> pd.DataFrame:
    scenarios = _stress_scenario_configs(base_config)
    rows: list[dict[str, object]] = []
    for scenario_name, scenario_config, scenario_type, removed_symbol in scenarios:
        result = BacktestEngine(scenario_config).run(refresh_data=refresh_data)
        fail_reasons = _gate_fail_reasons(scenario_config, result)
        rows.append(
            {
                "scenario": scenario_name,
                "scenario_type": scenario_type,
                "removed_symbol": removed_symbol,
                "symbols": ",".join(scenario_config.symbols),
                "fee_bps": scenario_config.fee_bps,
                "maker_fee_bps": scenario_config.maker_fee_bps,
                "taker_fee_bps": scenario_config.taker_fee_bps,
                "slippage_bps": scenario_config.slippage_bps,
                "target_annual_volatility": scenario_config.target_annual_volatility,
                "data_source": result.data_source,
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
                "win_rate": result.metrics.win_rate,
                "profit_factor": result.metrics.profit_factor,
                "ending_equity": result.metrics.ending_equity,
                "passes_stage_gate": not fail_reasons,
                "fail_reasons": ",".join(fail_reasons),
            }
        )
    return pd.DataFrame(rows)


def _stress_scenario_configs(base_config: BacktestConfig) -> list[tuple[str, BacktestConfig, str, str]]:
    scenarios: list[tuple[str, BacktestConfig, str, str]] = [
        ("baseline", replace(base_config), "baseline", ""),
        (
            "double_fees",
            replace(
                base_config,
                fee_bps=base_config.fee_bps * 2.0,
                maker_fee_bps=base_config.maker_fee_bps * 2.0,
                taker_fee_bps=base_config.taker_fee_bps * 2.0,
            ),
            "cost",
            "",
        ),
        ("double_slippage", replace(base_config, slippage_bps=base_config.slippage_bps * 2.0), "cost", ""),
        (
            "double_fees_and_slippage",
            replace(
                base_config,
                fee_bps=base_config.fee_bps * 2.0,
                maker_fee_bps=base_config.maker_fee_bps * 2.0,
                taker_fee_bps=base_config.taker_fee_bps * 2.0,
                slippage_bps=base_config.slippage_bps * 2.0,
            ),
            "cost",
            "",
        ),
        (
            "lower_target_volatility",
            replace(base_config, target_annual_volatility=base_config.target_annual_volatility * 0.75),
            "risk",
            "",
        ),
        (
            "higher_target_volatility",
            replace(base_config, target_annual_volatility=base_config.target_annual_volatility * 1.25),
            "risk",
            "",
        ),
    ]
    for symbol in base_config.symbols:
        if symbol == base_config.symbol:
            continue
        remaining_symbols = tuple(item for item in base_config.symbols if item != symbol)
        if remaining_symbols:
            scenarios.append((f"remove_{symbol.lower()}", replace(base_config, symbols=remaining_symbols), "symbol_removal", symbol))
    return scenarios


def write_stress_resilience_report(config: BacktestConfig, refresh_data: bool = False) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = build_stress_resilience_table(config, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_stress.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_stress_resilience_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def correlation_cap_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_max_correlated_gross_exposure: tuple[float, ...] | None = None,
    candidate_correlation_threshold: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)
    max_corr_candidates = tuple(
        dict.fromkeys(candidate_max_correlated_gross_exposure or (base_config.max_correlated_gross_exposure, 0.9))
    )
    threshold_candidates = tuple(dict.fromkeys(candidate_correlation_threshold or (base_config.correlation_cap_threshold,)))

    for window_idx, window in enumerate(windows):
        train_baseline_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"])
        train_baseline = BacktestEngine(train_baseline_config).run(refresh_data=refresh_data)
        best_config = train_baseline_config
        best_result = train_baseline
        best_score = _validation_selection_score(train_baseline.metrics, train_baseline_config, train_baseline.frame)
        train_cache = {
            (train_baseline_config.max_correlated_gross_exposure, train_baseline_config.correlation_cap_threshold): train_baseline
        }

        for max_corr_gross, corr_threshold in product(max_corr_candidates, threshold_candidates):
            train_config = replace(
                train_baseline_config,
                max_correlated_gross_exposure=float(max_corr_gross),
                correlation_cap_threshold=float(corr_threshold),
            )
            cache_key = (train_config.max_correlated_gross_exposure, train_config.correlation_cap_threshold)
            train_result = train_cache.get(cache_key)
            if train_result is None:
                train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
                train_cache[cache_key] = train_result
            score = _validation_selection_score(train_result.metrics, train_config, train_result.frame)
            if score > best_score:
                best_score = score
                best_config = train_config
                best_result = train_result

        test_baseline_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"])
        test_baseline = BacktestEngine(test_baseline_config).run(refresh_data=refresh_data)
        test_selected_config = replace(
            test_baseline_config,
            max_correlated_gross_exposure=best_config.max_correlated_gross_exposure,
            correlation_cap_threshold=best_config.correlation_cap_threshold,
        )
        test_selected = BacktestEngine(test_selected_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "selected_max_correlated_gross_exposure": best_config.max_correlated_gross_exposure,
                "selected_correlation_cap_threshold": best_config.correlation_cap_threshold,
                "selected_differs_from_baseline": best_config.max_correlated_gross_exposure != base_config.max_correlated_gross_exposure
                or best_config.correlation_cap_threshold != base_config.correlation_cap_threshold,
                "train_baseline_annual_return": train_baseline.metrics.annual_return,
                "train_baseline_sharpe": train_baseline.metrics.sharpe,
                "train_baseline_max_drawdown": train_baseline.metrics.max_drawdown,
                "train_selected_annual_return": best_result.metrics.annual_return,
                "train_selected_sharpe": best_result.metrics.sharpe,
                "train_selected_max_drawdown": best_result.metrics.max_drawdown,
                "train_delta_sharpe": best_result.metrics.sharpe - train_baseline.metrics.sharpe,
                "train_selection_score": best_score,
                "baseline_annual_return": test_baseline.metrics.annual_return,
                "baseline_sharpe": test_baseline.metrics.sharpe,
                "baseline_max_drawdown": test_baseline.metrics.max_drawdown,
                "baseline_win_rate": test_baseline.metrics.win_rate,
                "selected_annual_return": test_selected.metrics.annual_return,
                "selected_sharpe": test_selected.metrics.sharpe,
                "selected_max_drawdown": test_selected.metrics.max_drawdown,
                "selected_win_rate": test_selected.metrics.win_rate,
                "delta_annual_return": test_selected.metrics.annual_return - test_baseline.metrics.annual_return,
                "delta_sharpe": test_selected.metrics.sharpe - test_baseline.metrics.sharpe,
                "delta_max_drawdown": test_selected.metrics.max_drawdown - test_baseline.metrics.max_drawdown,
                "delta_win_rate": test_selected.metrics.win_rate - test_baseline.metrics.win_rate,
                "selected_passes_baseline": test_selected.metrics.sharpe >= test_baseline.metrics.sharpe
                and test_selected.metrics.max_drawdown <= test_baseline.metrics.max_drawdown,
                "baseline_data_source": test_baseline.data_source,
                "selected_data_source": test_selected.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_correlation_cap_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_max_correlated_gross_exposure: tuple[float, ...] | None = None,
    candidate_correlation_threshold: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = correlation_cap_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        candidate_max_correlated_gross_exposure=candidate_max_correlated_gross_exposure,
        candidate_correlation_threshold=candidate_correlation_threshold,
        refresh_data=refresh_data,
    )
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_correlation_cap_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_correlation_cap_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def regime_exposure_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_high_volatility_weight: tuple[float, ...] | None = None,
    candidate_crowded_carry_weight: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)
    high_vol_candidates = tuple(dict.fromkeys(candidate_high_volatility_weight or (base_config.regime_high_volatility_weight, 0.75, 0.50)))
    crowded_candidates = tuple(dict.fromkeys(candidate_crowded_carry_weight or (base_config.regime_crowded_carry_weight, 0.75, 0.50)))

    for window_idx, window in enumerate(windows):
        train_baseline_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"])
        train_baseline = BacktestEngine(train_baseline_config).run(refresh_data=refresh_data)
        best_config = train_baseline_config
        best_result = train_baseline
        best_score = _validation_selection_score(train_baseline.metrics, train_baseline_config, train_baseline.frame)
        train_cache = {
            (train_baseline_config.regime_high_volatility_weight, train_baseline_config.regime_crowded_carry_weight): train_baseline
        }

        for high_vol_weight, crowded_weight in product(high_vol_candidates, crowded_candidates):
            train_config = replace(
                train_baseline_config,
                regime_high_volatility_weight=float(high_vol_weight),
                regime_crowded_carry_weight=float(crowded_weight),
            )
            cache_key = (train_config.regime_high_volatility_weight, train_config.regime_crowded_carry_weight)
            train_result = train_cache.get(cache_key)
            if train_result is None:
                train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
                train_cache[cache_key] = train_result
            score = _validation_selection_score(train_result.metrics, train_config, train_result.frame)
            if score > best_score:
                best_score = score
                best_config = train_config
                best_result = train_result

        test_baseline_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"])
        test_baseline = BacktestEngine(test_baseline_config).run(refresh_data=refresh_data)
        test_selected_config = replace(
            test_baseline_config,
            regime_high_volatility_weight=best_config.regime_high_volatility_weight,
            regime_crowded_carry_weight=best_config.regime_crowded_carry_weight,
        )
        test_selected = BacktestEngine(test_selected_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "selected_regime_high_volatility_weight": best_config.regime_high_volatility_weight,
                "selected_regime_crowded_carry_weight": best_config.regime_crowded_carry_weight,
                "selected_differs_from_baseline": best_config.regime_high_volatility_weight != base_config.regime_high_volatility_weight
                or best_config.regime_crowded_carry_weight != base_config.regime_crowded_carry_weight,
                "train_baseline_annual_return": train_baseline.metrics.annual_return,
                "train_baseline_sharpe": train_baseline.metrics.sharpe,
                "train_baseline_max_drawdown": train_baseline.metrics.max_drawdown,
                "train_selected_annual_return": best_result.metrics.annual_return,
                "train_selected_sharpe": best_result.metrics.sharpe,
                "train_selected_max_drawdown": best_result.metrics.max_drawdown,
                "train_delta_sharpe": best_result.metrics.sharpe - train_baseline.metrics.sharpe,
                "train_selection_score": best_score,
                "baseline_annual_return": test_baseline.metrics.annual_return,
                "baseline_sharpe": test_baseline.metrics.sharpe,
                "baseline_max_drawdown": test_baseline.metrics.max_drawdown,
                "baseline_win_rate": test_baseline.metrics.win_rate,
                "selected_annual_return": test_selected.metrics.annual_return,
                "selected_sharpe": test_selected.metrics.sharpe,
                "selected_max_drawdown": test_selected.metrics.max_drawdown,
                "selected_win_rate": test_selected.metrics.win_rate,
                "delta_annual_return": test_selected.metrics.annual_return - test_baseline.metrics.annual_return,
                "delta_sharpe": test_selected.metrics.sharpe - test_baseline.metrics.sharpe,
                "delta_max_drawdown": test_selected.metrics.max_drawdown - test_baseline.metrics.max_drawdown,
                "delta_win_rate": test_selected.metrics.win_rate - test_baseline.metrics.win_rate,
                "selected_passes_baseline": test_selected.metrics.sharpe >= test_baseline.metrics.sharpe
                and test_selected.metrics.max_drawdown <= test_baseline.metrics.max_drawdown,
                "baseline_data_source": test_baseline.data_source,
                "selected_data_source": test_selected.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_regime_exposure_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_high_volatility_weight: tuple[float, ...] | None = None,
    candidate_crowded_carry_weight: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = regime_exposure_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        candidate_high_volatility_weight=candidate_high_volatility_weight,
        candidate_crowded_carry_weight=candidate_crowded_carry_weight,
        refresh_data=refresh_data,
    )
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_regime_exposure_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_regime_exposure_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_regime_exposure_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_regime_exposure_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def factor_weight_walk_forward_validation(
    base_config: BacktestConfig,
    weight_field: str,
    weight_label: str,
    train_days: int,
    test_days: int,
    candidate_weights: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    """Generic baseline-vs-candidate WFO for a single factor-weight config field.

    Isolates one factor weight: on each train window it picks the weight (from a
    candidate set, always including the 0.0 baseline) that maximizes the selection
    score, then measures that weight's OOS marginal effect against the 0.0 baseline
    on the paired test window. The selected-weight column is named
    ``selected_{weight_label}`` so callers keep stable, factor-specific schemas.
    """
    if not hasattr(base_config, weight_field):
        raise ValueError(f"未知的因子权重字段: {weight_field}")
    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)
    weight_candidates = tuple(dict.fromkeys(candidate_weights or (0.0, 0.05, 0.10, 0.20)))

    for window_idx, window in enumerate(windows):
        train_baseline_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"], **{weight_field: 0.0})
        train_baseline = BacktestEngine(train_baseline_config).run(refresh_data=refresh_data)
        best_weight = 0.0
        best_result = train_baseline
        best_score = _validation_selection_score(train_baseline.metrics, train_baseline_config, train_baseline.frame)
        train_cache = {0.0: train_baseline}

        for weight in weight_candidates:
            train_config = replace(train_baseline_config, **{weight_field: float(weight)})
            cache_key = float(weight)
            train_result = train_cache.get(cache_key)
            if train_result is None:
                train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
                train_cache[cache_key] = train_result
            score = _validation_selection_score(train_result.metrics, train_config, train_result.frame)
            if score > best_score:
                best_score = score
                best_weight = float(weight)
                best_result = train_result

        test_baseline_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"], **{weight_field: 0.0})
        test_baseline = BacktestEngine(test_baseline_config).run(refresh_data=refresh_data)
        test_selected_config = replace(test_baseline_config, **{weight_field: best_weight})
        test_selected = BacktestEngine(test_selected_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "selected_kline_volume_pattern_weight": best_weight,
                "selected_differs_from_baseline": best_weight != 0.0,
                "train_baseline_annual_return": train_baseline.metrics.annual_return,
                "train_baseline_sharpe": train_baseline.metrics.sharpe,
                "train_baseline_max_drawdown": train_baseline.metrics.max_drawdown,
                "train_selected_annual_return": best_result.metrics.annual_return,
                "train_selected_sharpe": best_result.metrics.sharpe,
                "train_selected_max_drawdown": best_result.metrics.max_drawdown,
                "train_delta_sharpe": best_result.metrics.sharpe - train_baseline.metrics.sharpe,
                "train_selection_score": best_score,
                "baseline_annual_return": test_baseline.metrics.annual_return,
                "baseline_sharpe": test_baseline.metrics.sharpe,
                "baseline_max_drawdown": test_baseline.metrics.max_drawdown,
                "baseline_win_rate": test_baseline.metrics.win_rate,
                "selected_annual_return": test_selected.metrics.annual_return,
                "selected_sharpe": test_selected.metrics.sharpe,
                "selected_max_drawdown": test_selected.metrics.max_drawdown,
                "selected_win_rate": test_selected.metrics.win_rate,
                "delta_annual_return": test_selected.metrics.annual_return - test_baseline.metrics.annual_return,
                "delta_sharpe": test_selected.metrics.sharpe - test_baseline.metrics.sharpe,
                "delta_max_drawdown": test_selected.metrics.max_drawdown - test_baseline.metrics.max_drawdown,
                "delta_win_rate": test_selected.metrics.win_rate - test_baseline.metrics.win_rate,
                "selected_passes_baseline": test_selected.metrics.sharpe >= test_baseline.metrics.sharpe
                and test_selected.metrics.max_drawdown <= test_baseline.metrics.max_drawdown,
                "baseline_data_source": test_baseline.data_source,
                "selected_data_source": test_selected.data_source,
            }
        )
    return pd.DataFrame(rows)


def kline_pattern_factor_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_weights: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    """Backward-compatible wrapper: WFO isolated on the kline-volume-pattern weight.

    Delegates to the generic :func:`factor_weight_walk_forward_validation`, which
    already emits the ``selected_kline_volume_pattern_weight`` column that callers
    and tests depend on.
    """
    return factor_weight_walk_forward_validation(
        base_config,
        weight_field="factor_kline_volume_pattern_weight",
        weight_label="kline_volume_pattern_weight",
        train_days=train_days,
        test_days=test_days,
        candidate_weights=candidate_weights,
        refresh_data=refresh_data,
    )


def write_kline_pattern_factor_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    candidate_weights: tuple[float, ...] | None = None,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = kline_pattern_factor_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        candidate_weights=candidate_weights,
        refresh_data=refresh_data,
    )
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_kline_pattern_factor_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def kline_pattern_factor_stress_validation(
    base_config: BacktestConfig,
    selected_weight: float,
    refresh_data: bool = False,
) -> pd.DataFrame:
    scenarios = _stress_scenario_configs(base_config)
    rows: list[dict[str, object]] = []
    for scenario_name, scenario_config, scenario_type, removed_symbol in scenarios:
        baseline_config = replace(scenario_config, factor_kline_volume_pattern_weight=0.0)
        selected_config = replace(scenario_config, factor_kline_volume_pattern_weight=float(selected_weight))
        baseline = BacktestEngine(baseline_config).run(refresh_data=refresh_data)
        selected = BacktestEngine(selected_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "scenario": scenario_name,
                "scenario_type": scenario_type,
                "removed_symbol": removed_symbol,
                "symbols": ",".join(scenario_config.symbols),
                "fee_bps": scenario_config.fee_bps,
                "maker_fee_bps": scenario_config.maker_fee_bps,
                "taker_fee_bps": scenario_config.taker_fee_bps,
                "slippage_bps": scenario_config.slippage_bps,
                "target_annual_volatility": scenario_config.target_annual_volatility,
                "selected_kline_volume_pattern_weight": float(selected_weight),
                "baseline_annual_return": baseline.metrics.annual_return,
                "baseline_sharpe": baseline.metrics.sharpe,
                "baseline_max_drawdown": baseline.metrics.max_drawdown,
                "baseline_win_rate": baseline.metrics.win_rate,
                "selected_annual_return": selected.metrics.annual_return,
                "selected_sharpe": selected.metrics.sharpe,
                "selected_max_drawdown": selected.metrics.max_drawdown,
                "selected_win_rate": selected.metrics.win_rate,
                "delta_annual_return": selected.metrics.annual_return - baseline.metrics.annual_return,
                "delta_sharpe": selected.metrics.sharpe - baseline.metrics.sharpe,
                "delta_max_drawdown": selected.metrics.max_drawdown - baseline.metrics.max_drawdown,
                "delta_win_rate": selected.metrics.win_rate - baseline.metrics.win_rate,
                "selected_passes_baseline": selected.metrics.sharpe >= baseline.metrics.sharpe
                and selected.metrics.max_drawdown <= baseline.metrics.max_drawdown,
                "baseline_data_source": baseline.data_source,
                "selected_data_source": selected.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_kline_pattern_factor_stress_report(
    config: BacktestConfig,
    selected_weight: float,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = kline_pattern_factor_stress_validation(config, selected_weight=selected_weight, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_stress.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_stress.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_pattern_factor_stress.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_kline_pattern_factor_stress_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def meta_filter_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    max_disabled_buckets: int = 8,
    min_observations: int = 30,
    candidate_max_disabled_buckets: tuple[int, ...] | None = None,
    candidate_min_observations: tuple[int, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)
    for window_idx, window in enumerate(windows):
        train_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"])
        train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
        selected = _select_meta_filter_candidate(
            train_config,
            train_result,
            max_disabled_buckets=max_disabled_buckets,
            min_observations=min_observations,
            candidate_max_disabled_buckets=candidate_max_disabled_buckets,
            candidate_min_observations=candidate_min_observations,
        )
        disabled_buckets = selected["disabled_buckets"]

        test_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"])
        baseline_result = BacktestEngine(test_config).run(refresh_data=refresh_data)
        filtered_metrics = _metrics_after_meta_entry_filter(test_config, baseline_result.frame, disabled_buckets)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "disabled_meta_buckets": json.dumps(disabled_buckets),
                "disabled_bucket_count": len(disabled_buckets),
                "selected_max_disabled_buckets": selected["max_disabled_buckets"],
                "selected_min_observations": selected["min_observations"],
                "train_baseline_sharpe": selected["baseline_sharpe"],
                "train_baseline_annual_return": selected["baseline_annual_return"],
                "train_filtered_sharpe": selected["filtered_sharpe"],
                "train_filtered_annual_return": selected["filtered_annual_return"],
                "train_delta_sharpe": selected["delta_sharpe"],
                "train_filtered_trade_count": selected["filtered_trade_count"],
                "train_baseline_max_drawdown": train_result.metrics.max_drawdown,
                "train_filtered_max_drawdown": selected["filtered_max_drawdown"],
                "train_selection_score": selected["selection_score"],
                "train_selection_reason": selected["selection_reason"],
                "baseline_annual_return": baseline_result.metrics.annual_return,
                "baseline_sharpe": baseline_result.metrics.sharpe,
                "baseline_max_drawdown": baseline_result.metrics.max_drawdown,
                "baseline_win_rate": baseline_result.metrics.win_rate,
                "filtered_annual_return": filtered_metrics.annual_return,
                "filtered_sharpe": filtered_metrics.sharpe,
                "filtered_max_drawdown": filtered_metrics.max_drawdown,
                "filtered_win_rate": filtered_metrics.win_rate,
                "delta_annual_return": filtered_metrics.annual_return - baseline_result.metrics.annual_return,
                "delta_sharpe": filtered_metrics.sharpe - baseline_result.metrics.sharpe,
                "delta_max_drawdown": filtered_metrics.max_drawdown - baseline_result.metrics.max_drawdown,
                "delta_win_rate": filtered_metrics.win_rate - baseline_result.metrics.win_rate,
                "filtered_passes_baseline": filtered_metrics.sharpe >= baseline_result.metrics.sharpe
                and filtered_metrics.max_drawdown <= baseline_result.metrics.max_drawdown,
                "baseline_data_source": baseline_result.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_meta_filter_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    max_disabled_buckets: int = 8,
    min_observations: int = 30,
    candidate_max_disabled_buckets: tuple[int, ...] | None = None,
    candidate_min_observations: tuple[int, ...] | None = None,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = meta_filter_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        max_disabled_buckets=max_disabled_buckets,
        min_observations=min_observations,
        candidate_max_disabled_buckets=candidate_max_disabled_buckets,
        candidate_min_observations=candidate_min_observations,
        refresh_data=refresh_data,
    )
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_meta_filter_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_meta_filter_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def quality_gate_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    disabled_buckets: tuple[str, ...] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    gate_buckets = disabled_buckets or _default_quality_gate_buckets()
    windows = _rolling_windows(base_config, train_days, test_days)
    for window_idx, window in enumerate(windows):
        test_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"])
        baseline_result = BacktestEngine(test_config).run(refresh_data=refresh_data)
        filtered_metrics = _metrics_after_meta_entry_filter(test_config, baseline_result.frame, gate_buckets)
        baseline_trade_count = _trade_count_after_meta_entry_filter(baseline_result.frame, ())
        filtered_trade_count = _trade_count_after_meta_entry_filter(baseline_result.frame, gate_buckets)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "disabled_meta_buckets": json.dumps(gate_buckets),
                "disabled_bucket_count": len(gate_buckets),
                "baseline_annual_return": baseline_result.metrics.annual_return,
                "baseline_sharpe": baseline_result.metrics.sharpe,
                "baseline_max_drawdown": baseline_result.metrics.max_drawdown,
                "baseline_win_rate": baseline_result.metrics.win_rate,
                "baseline_trade_count": baseline_trade_count,
                "filtered_annual_return": filtered_metrics.annual_return,
                "filtered_sharpe": filtered_metrics.sharpe,
                "filtered_max_drawdown": filtered_metrics.max_drawdown,
                "filtered_win_rate": filtered_metrics.win_rate,
                "filtered_trade_count": filtered_trade_count,
                "delta_annual_return": filtered_metrics.annual_return - baseline_result.metrics.annual_return,
                "delta_sharpe": filtered_metrics.sharpe - baseline_result.metrics.sharpe,
                "delta_max_drawdown": filtered_metrics.max_drawdown - baseline_result.metrics.max_drawdown,
                "delta_win_rate": filtered_metrics.win_rate - baseline_result.metrics.win_rate,
                "delta_trade_count": filtered_trade_count - baseline_trade_count,
                "filtered_passes_baseline": filtered_metrics.sharpe >= baseline_result.metrics.sharpe
                and filtered_metrics.max_drawdown <= baseline_result.metrics.max_drawdown,
                "baseline_data_source": baseline_result.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_quality_gate_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    disabled_buckets: tuple[str, ...] | None = None,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = quality_gate_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        disabled_buckets=disabled_buckets,
        refresh_data=refresh_data,
    )
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_quality_gate_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_quality_gate_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_quality_gate_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_quality_gate_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def session_filter_walk_forward_validation(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    max_disabled_hours: int = 6,
    max_disabled_days: int = 2,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)
    for window_idx, window in enumerate(windows):
        train_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"])
        train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
        disabled_hours, disabled_days = _learn_negative_sessions(
            train_result.frame,
            max_disabled_hours=max_disabled_hours,
            max_disabled_days=max_disabled_days,
        )

        test_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"])
        baseline_result = BacktestEngine(test_config).run(refresh_data=refresh_data)
        filtered_config = replace(
            test_config,
            disabled_entry_utc_hours=disabled_hours,
            disabled_entry_utc_days=disabled_days,
        )
        filtered_result = BacktestEngine(filtered_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "disabled_utc_hours": json.dumps(disabled_hours),
                "disabled_utc_days": json.dumps(disabled_days),
                "baseline_annual_return": baseline_result.metrics.annual_return,
                "baseline_sharpe": baseline_result.metrics.sharpe,
                "baseline_max_drawdown": baseline_result.metrics.max_drawdown,
                "baseline_win_rate": baseline_result.metrics.win_rate,
                "filtered_annual_return": filtered_result.metrics.annual_return,
                "filtered_sharpe": filtered_result.metrics.sharpe,
                "filtered_max_drawdown": filtered_result.metrics.max_drawdown,
                "filtered_win_rate": filtered_result.metrics.win_rate,
                "delta_annual_return": filtered_result.metrics.annual_return - baseline_result.metrics.annual_return,
                "delta_sharpe": filtered_result.metrics.sharpe - baseline_result.metrics.sharpe,
                "delta_max_drawdown": filtered_result.metrics.max_drawdown - baseline_result.metrics.max_drawdown,
                "delta_win_rate": filtered_result.metrics.win_rate - baseline_result.metrics.win_rate,
                "filtered_passes_baseline": filtered_result.metrics.sharpe >= baseline_result.metrics.sharpe
                and filtered_result.metrics.max_drawdown <= baseline_result.metrics.max_drawdown,
                "baseline_data_source": baseline_result.data_source,
                "filtered_data_source": filtered_result.data_source,
            }
        )
    return pd.DataFrame(rows)


def write_session_filter_validation_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    report = session_filter_walk_forward_validation(config, train_days=train_days, test_days=test_days, refresh_data=refresh_data)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_filter_wfo.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_filter_wfo.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_session_filter_wfo.md"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_session_filter_validation_to_markdown(report), encoding="utf-8")
    return csv_path, json_path, md_path


def _gate_fail_reasons(config: BacktestConfig, result: BacktestResult) -> list[str]:
    reasons: list[str] = []
    if result.metrics.annual_return < config.target_annual_return:
        reasons.append("annual_return")
    if result.metrics.sharpe < config.target_sharpe:
        reasons.append("sharpe")
    if result.metrics.max_drawdown > config.target_max_drawdown:
        reasons.append("max_drawdown")
    if result.metrics.win_rate < config.target_win_rate:
        reasons.append("win_rate")
    return reasons


def _stress_resilience_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Stress Resilience Report\n\nNo stress scenarios were generated.\n"
    pass_count = int(report["passes_stage_gate"].sum())
    total = int(len(report))
    median_sharpe = float(report["sharpe"].median())
    worst_drawdown = float(report["max_drawdown"].max())
    rows = [
        "# Stress Resilience Report",
        "",
        f"- Scenarios: `{total}`",
        f"- Stage-gate pass scenarios: `{pass_count}`",
        f"- Median Sharpe: `{median_sharpe:.4f}`",
        f"- Worst max drawdown: `{worst_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        fail_reasons = item["fail_reasons"] or "none"
        removed_symbol = item["removed_symbol"] or "none"
        rows.append(
            "- "
            f"`{item['scenario']}` type=`{item['scenario_type']}` removed_symbol=`{removed_symbol}` "
            f"annual_return=`{item['annual_return']:.2%}` sharpe=`{item['sharpe']:.4f}` "
            f"max_drawdown=`{item['max_drawdown']:.2%}` win_rate=`{item['win_rate']:.2%}` "
            f"passes_stage_gate=`{item['passes_stage_gate']}` fail_reasons=`{fail_reasons}`"
        )
    return "\n".join(rows) + "\n"


def _validation_selection_score(metrics, config: BacktestConfig, frame: pd.DataFrame | None = None) -> float:
    score = metrics.sharpe * 3.0 + metrics.annual_return * 8.0
    score -= max(0.0, metrics.max_drawdown - config.target_max_drawdown) * 20.0
    score -= max(0.0, config.target_win_rate - metrics.win_rate) * 4.0
    if frame is not None and "portfolio_turnover" in frame:
        turnover = float(frame["portfolio_turnover"].groupby(level=0).first().mean())
        score -= turnover * config.turnover_penalty * 10.0
    return float(score)


def _correlation_cap_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Correlation Cap Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["selected_passes_baseline"].sum())
    total = int(len(report))
    changed_count = int(report["selected_differs_from_baseline"].sum())
    mean_delta_return = float(report["delta_annual_return"].mean())
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    worst_selected_drawdown = float(report["selected_max_drawdown"].max())
    rows = [
        "# Correlation Cap Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Selected non-baseline cap windows: `{changed_count}`",
        f"- Selected cap improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst selected max drawdown: `{worst_selected_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} max_corr_gross=`{item['selected_max_correlated_gross_exposure']:.2f}` "
            f"corr_threshold=`{item['selected_correlation_cap_threshold']:.2f}` "
            f"train_delta_sharpe=`{item['train_delta_sharpe']:.4f}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` selected_sharpe=`{item['selected_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` delta_return=`{item['delta_annual_return']:.2%}`"
        )
    return "\n".join(rows) + "\n"


def _regime_exposure_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Regime Exposure Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["selected_passes_baseline"].sum())
    total = int(len(report))
    changed_count = int(report["selected_differs_from_baseline"].sum())
    mean_delta_return = float(report["delta_annual_return"].mean())
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    worst_selected_drawdown = float(report["selected_max_drawdown"].max())
    rows = [
        "# Regime Exposure Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Selected non-baseline exposure windows: `{changed_count}`",
        f"- Selected exposure improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst selected max drawdown: `{worst_selected_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} high_vol_weight=`{item['selected_regime_high_volatility_weight']:.2f}` "
            f"crowded_carry_weight=`{item['selected_regime_crowded_carry_weight']:.2f}` "
            f"train_delta_sharpe=`{item['train_delta_sharpe']:.4f}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` selected_sharpe=`{item['selected_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` delta_return=`{item['delta_annual_return']:.2%}`"
        )
    return "\n".join(rows) + "\n"


def _kline_pattern_factor_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Kline Pattern Factor Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["selected_passes_baseline"].sum())
    total = int(len(report))
    changed_count = int(report["selected_differs_from_baseline"].sum())
    mean_delta_return = float(report["delta_annual_return"].mean())
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    worst_selected_drawdown = float(report["selected_max_drawdown"].max())
    rows = [
        "# Kline Pattern Factor Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Selected non-zero factor windows: `{changed_count}`",
        f"- Selected factor improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst selected max drawdown: `{worst_selected_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} weight=`{item['selected_kline_volume_pattern_weight']:.2f}` "
            f"train_delta_sharpe=`{item['train_delta_sharpe']:.4f}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` selected_sharpe=`{item['selected_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` delta_return=`{item['delta_annual_return']:.2%}` "
            f"delta_drawdown=`{item['delta_max_drawdown']:.2%}` passes=`{item['selected_passes_baseline']}`"
        )
    rows.extend(
        [
            "",
            "## Promotion Note",
            "",
            "Keep `factor_kline_volume_pattern_weight` at 0.0 unless this report shows stable OOS improvement and later stress/readiness gates pass.",
        ]
    )
    return "\n".join(rows) + "\n"


def _kline_pattern_factor_stress_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Kline Pattern Factor Stress Validation\n\nNo stress scenarios were generated.\n"
    pass_count = int(report["selected_passes_baseline"].sum())
    total = int(len(report))
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    worst_selected_drawdown = float(report["selected_max_drawdown"].max())
    selected_weight = float(report["selected_kline_volume_pattern_weight"].iloc[0])
    rows = [
        "# Kline Pattern Factor Stress Validation",
        "",
        f"- Selected candidate weight: `{selected_weight:.2f}`",
        f"- Stress scenarios: `{total}`",
        f"- Selected factor improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst selected max drawdown: `{worst_selected_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        removed_symbol = item["removed_symbol"] or "none"
        rows.append(
            "- "
            f"`{item['scenario']}` type=`{item['scenario_type']}` removed_symbol=`{removed_symbol}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` selected_sharpe=`{item['selected_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` delta_return=`{item['delta_annual_return']:.2%}` "
            f"delta_drawdown=`{item['delta_max_drawdown']:.2%}` passes=`{item['selected_passes_baseline']}`"
        )
    rows.extend(
        [
            "",
            "## Promotion Note",
            "",
            "This stress report compares a candidate non-zero factor weight against the 0.0 baseline. It is supporting evidence only; default promotion still requires WFO, full stress, readiness, and target gates to pass.",
        ]
    )
    return "\n".join(rows) + "\n"


def _select_meta_filter_candidate(
    train_config: BacktestConfig,
    train_result: BacktestResult,
    max_disabled_buckets: int,
    min_observations: int,
    candidate_max_disabled_buckets: tuple[int, ...] | None,
    candidate_min_observations: tuple[int, ...] | None,
) -> dict[str, object]:
    bucket_candidates = tuple(dict.fromkeys(candidate_max_disabled_buckets or (2, 4, max_disabled_buckets)))
    observation_candidates = tuple(dict.fromkeys(candidate_min_observations or (min_observations, 60, 120)))
    learn_frame, validation_frame = _split_meta_train_frame(train_result.frame)
    validation_baseline_metrics = _metrics_after_meta_entry_filter(train_config, validation_frame, ())
    baseline = {
        "disabled_buckets": (),
        "max_disabled_buckets": 0,
        "min_observations": 0,
        "baseline_annual_return": validation_baseline_metrics.annual_return,
        "baseline_sharpe": validation_baseline_metrics.sharpe,
        "baseline_max_drawdown": validation_baseline_metrics.max_drawdown,
        "filtered_annual_return": validation_baseline_metrics.annual_return,
        "filtered_sharpe": validation_baseline_metrics.sharpe,
        "filtered_max_drawdown": validation_baseline_metrics.max_drawdown,
        "delta_sharpe": 0.0,
        "filtered_trade_count": _position_change_count_from_frame(validation_frame),
        "selection_score": 0.0,
        "selection_reason": "internal_validation_no_filter",
    }
    best = baseline
    for bucket_count in bucket_candidates:
        for min_obs in observation_candidates:
            disabled_buckets = _learn_negative_meta_buckets(
                learn_frame,
                max_disabled_buckets=int(bucket_count),
                min_observations=int(min_obs),
            )
            if not disabled_buckets:
                continue
            filtered_metrics = _metrics_after_meta_entry_filter(train_config, validation_frame, disabled_buckets)
            delta_sharpe = filtered_metrics.sharpe - validation_baseline_metrics.sharpe
            delta_return = filtered_metrics.annual_return - validation_baseline_metrics.annual_return
            filtered_trade_count = _trade_count_after_meta_entry_filter(validation_frame, disabled_buckets)
            if delta_sharpe <= 0.0:
                continue
            if delta_return < 0.0:
                continue
            if filtered_metrics.max_drawdown > validation_baseline_metrics.max_drawdown:
                continue
            if filtered_trade_count < 10:
                continue
            selection_score = delta_sharpe + delta_return * 2.0
            if selection_score > float(best["selection_score"]):
                best = {
                    "disabled_buckets": disabled_buckets,
                    "max_disabled_buckets": int(bucket_count),
                    "min_observations": int(min_obs),
                    "baseline_annual_return": validation_baseline_metrics.annual_return,
                    "baseline_sharpe": validation_baseline_metrics.sharpe,
                    "baseline_max_drawdown": validation_baseline_metrics.max_drawdown,
                    "filtered_annual_return": filtered_metrics.annual_return,
                    "filtered_sharpe": filtered_metrics.sharpe,
                    "filtered_max_drawdown": filtered_metrics.max_drawdown,
                    "delta_sharpe": delta_sharpe,
                    "filtered_trade_count": filtered_trade_count,
                    "selection_score": selection_score,
                    "selection_reason": "internal_validation_sharpe_return_drawdown_trade_gate",
                }
    return best


def _split_meta_train_frame(frame: pd.DataFrame, train_fraction: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return frame, frame
    timestamps = pd.Index(frame.index).drop_duplicates().sort_values()
    if len(timestamps) < 4:
        return frame, frame
    split_at = int(len(timestamps) * train_fraction)
    split_at = min(max(split_at, 1), len(timestamps) - 1)
    learn_index = timestamps[:split_at]
    validation_index = timestamps[split_at:]
    learn_frame = frame.loc[frame.index.isin(learn_index)]
    validation_frame = frame.loc[frame.index.isin(validation_index)]
    if learn_frame.empty or validation_frame.empty:
        return frame, frame
    return learn_frame.copy(), validation_frame.copy()


def _learn_negative_meta_buckets(
    frame: pd.DataFrame,
    max_disabled_buckets: int,
    min_observations: int,
) -> tuple[str, ...]:
    if frame.empty or "strategy_return" not in frame:
        return ()
    working = frame.copy()
    working["meta_quality_bucket"] = _meta_quality_bucket(working)
    grouped = working.groupby("meta_quality_bucket", sort=False)["strategy_return"]
    stats = grouped.agg(observations="count", mean_return="mean").reset_index()
    disabled = (
        stats.loc[(stats["observations"] >= min_observations) & (stats["mean_return"] < 0.0)]
        .sort_values(["mean_return", "observations"], ascending=[True, False])
        .head(max_disabled_buckets)["meta_quality_bucket"]
        .astype(str)
        .tolist()
    )
    return tuple(disabled)


def _metrics_after_meta_entry_filter(config: BacktestConfig, frame: pd.DataFrame, disabled_buckets: tuple[str, ...]):
    if frame.empty or not disabled_buckets:
        portfolio_returns = _portfolio_returns_from_frame(frame)
        return compute_metrics(portfolio_returns, _periods_per_year(config), config.initial_capital)

    working = frame.copy()
    working["meta_quality_bucket"] = _meta_quality_bucket(working)
    position_frame = _wide_from_symbol_frame(working, "position")
    return_frame = _wide_from_symbol_frame(working, "asset_return").reindex(position_frame.index).fillna(0.0)
    bucket_frame = _wide_from_symbol_frame(working, "meta_quality_bucket").reindex(position_frame.index)

    filtered_positions = pd.DataFrame(index=position_frame.index)
    for symbol in position_frame.columns:
        filtered_positions[symbol] = _apply_disabled_meta_entry_filter(
            position_frame[symbol].fillna(0.0),
            bucket_frame[symbol].fillna(""),
            disabled_buckets,
        )
    costs = estimate_transaction_costs(
        filtered_positions,
        maker_fee_bps=config.maker_fee_bps,
        taker_fee_bps=config.taker_fee_bps,
        slippage_bps=config.slippage_bps,
    )
    portfolio_returns = (filtered_positions.shift(1).fillna(0.0) * return_frame - costs).sum(axis=1)
    return compute_metrics(portfolio_returns, _periods_per_year(config), config.initial_capital)


def _trade_count_after_meta_entry_filter(frame: pd.DataFrame, disabled_buckets: tuple[str, ...]) -> int:
    if frame.empty:
        return 0
    if not disabled_buckets:
        return _position_change_count_from_frame(frame)
    working = frame.copy()
    working["meta_quality_bucket"] = _meta_quality_bucket(working)
    position_frame = _wide_from_symbol_frame(working, "position")
    bucket_frame = _wide_from_symbol_frame(working, "meta_quality_bucket").reindex(position_frame.index)
    filtered_positions = pd.DataFrame(index=position_frame.index)
    for symbol in position_frame.columns:
        filtered_positions[symbol] = _apply_disabled_meta_entry_filter(
            position_frame[symbol].fillna(0.0),
            bucket_frame[symbol].fillna(""),
            disabled_buckets,
        )
    return _position_change_count_from_wide(filtered_positions)


def _default_quality_gate_buckets() -> tuple[str, ...]:
    regimes = ("trend", "range", "high_volatility", "crowded_carry", "neutral")
    confidence_buckets = ("low_confidence", "mid_confidence")
    return tuple(f"{regime}|{confidence}|weak_signal" for regime in regimes for confidence in confidence_buckets)


def _position_change_count_from_frame(frame: pd.DataFrame) -> int:
    if frame.empty or "position" not in frame or "symbol" not in frame:
        return 0
    return int(frame.groupby("symbol")["position"].apply(lambda series: series.diff().abs().gt(1e-9).sum()).sum())


def _position_change_count_from_wide(position_frame: pd.DataFrame) -> int:
    if position_frame.empty:
        return 0
    return int(position_frame.fillna(0.0).diff().abs().gt(1e-9).sum().sum())


def _portfolio_returns_from_frame(frame: pd.DataFrame) -> pd.Series:
    if frame.empty or "portfolio_strategy_return" not in frame:
        return pd.Series(dtype=float)
    returns = frame["portfolio_strategy_return"].groupby(level=0).first().sort_index()
    return returns.fillna(0.0)


def _wide_from_symbol_frame(frame: pd.DataFrame, value_column: str) -> pd.DataFrame:
    if value_column not in frame or "symbol" not in frame:
        raise ValueError(f"Backtest frame must contain `symbol` and `{value_column}` columns")
    prepared = frame[[value_column, "symbol"]].copy()
    prepared["_timestamp"] = prepared.index
    return prepared.pivot_table(index="_timestamp", columns="symbol", values=value_column, aggfunc="last").sort_index()


def _apply_disabled_meta_entry_filter(
    target_position: pd.Series,
    quality_bucket: pd.Series,
    disabled_buckets: tuple[str, ...],
) -> pd.Series:
    disabled = set(disabled_buckets)
    filtered = target_position.copy().astype(float)
    previous = 0.0
    for idx, desired_value in target_position.items():
        desired = float(desired_value)
        if str(quality_bucket.loc[idx]) in disabled:
            if abs(previous) < 1e-12:
                desired = 0.0
            elif abs(desired) < 1e-12:
                desired = 0.0
            elif desired * previous < 0.0:
                desired = 0.0
            elif abs(desired) > abs(previous):
                desired = previous
        filtered.loc[idx] = desired
        previous = desired
    return filtered.fillna(0.0)


def _meta_quality_bucket(frame: pd.DataFrame) -> pd.Series:
    confidence = frame.get("combined_confidence", pd.Series(0.0, index=frame.index)).fillna(0.0).astype(float)
    signal = frame.get("combined_signal", frame.get("signal", pd.Series(0.0, index=frame.index))).fillna(0.0).astype(float).abs()
    regime = frame.get("regime_label", pd.Series("unknown", index=frame.index)).fillna("unknown").astype(str)
    confidence_bucket = pd.cut(
        confidence.clip(0.0, 1.0),
        bins=[-0.001, 0.20, 0.50, 1.001],
        labels=["low_confidence", "mid_confidence", "high_confidence"],
    ).astype(str)
    signal_bucket = pd.cut(
        signal.clip(0.0, 1.0),
        bins=[-0.001, 0.05, 0.15, 1.001],
        labels=["weak_signal", "medium_signal", "strong_signal"],
    ).astype(str)
    return regime + "|" + confidence_bucket + "|" + signal_bucket


def _periods_per_year(config: BacktestConfig) -> int:
    return int((365 * 24 * 60) / INTERVAL_TO_MINUTES[config.interval])


def _meta_filter_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Meta Filter Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["filtered_passes_baseline"].sum())
    total = int(len(report))
    mean_delta_return = float(report["delta_annual_return"].mean())
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    worst_filtered_drawdown = float(report["filtered_max_drawdown"].max())
    rows = [
        "# Meta Filter Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Filter improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst filtered max drawdown: `{worst_filtered_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} disabled_bucket_count=`{item['disabled_bucket_count']}` "
            f"selected_max_buckets=`{item.get('selected_max_disabled_buckets', 0)}` "
            f"selected_min_obs=`{item.get('selected_min_observations', 0)}` "
            f"selection_reason=`{item.get('train_selection_reason', 'unknown')}` "
            f"train_delta_sharpe=`{item.get('train_delta_sharpe', 0.0):.4f}` "
            f"train_trades=`{item.get('train_filtered_trade_count', 0)}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` filtered_sharpe=`{item['filtered_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` "
            f"delta_return=`{item['delta_annual_return']:.2%}`"
        )
    return "\n".join(rows) + "\n"


def _quality_gate_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Quality Gate Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["filtered_passes_baseline"].sum())
    total = int(len(report))
    mean_delta_return = float(report["delta_annual_return"].mean())
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    mean_delta_trades = float(report["delta_trade_count"].mean())
    worst_filtered_drawdown = float(report["filtered_max_drawdown"].max())
    rows = [
        "# Quality Gate Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Gate improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Mean delta trade count: `{mean_delta_trades:.1f}`",
        f"- Worst filtered max drawdown: `{worst_filtered_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} disabled_bucket_count=`{item['disabled_bucket_count']}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` filtered_sharpe=`{item['filtered_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}` delta_return=`{item['delta_annual_return']:.2%}` "
            f"delta_trades=`{int(item['delta_trade_count'])}`"
        )
    return "\n".join(rows) + "\n"


def _learn_negative_sessions(
    frame: pd.DataFrame,
    max_disabled_hours: int,
    max_disabled_days: int,
    min_observations: int = 20,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    portfolio = _portfolio_frame(frame)
    hour_stats = _session_stats(portfolio, portfolio.index.hour)
    day_stats = _session_stats(portfolio, portfolio.index.day_name())
    disabled_hours = tuple(
        int(value)
        for value in hour_stats.loc[
            (hour_stats["observations"] >= min_observations) & (hour_stats["mean_return"] < 0.0)
        ]
        .sort_values("mean_return")
        .head(max_disabled_hours)["session_key"]
        .tolist()
    )
    disabled_days = tuple(
        str(value)
        for value in day_stats.loc[
            (day_stats["observations"] >= min_observations) & (day_stats["mean_return"] < 0.0)
        ]
        .sort_values("mean_return")
        .head(max_disabled_days)["session_key"]
        .tolist()
    )
    return disabled_hours, disabled_days


def _portfolio_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["portfolio_strategy_return", "portfolio_turnover", "portfolio_trading_cost"]
    portfolio = frame[columns].groupby(level=0).first().sort_index()
    if not isinstance(portfolio.index, pd.DatetimeIndex):
        portfolio.index = pd.to_datetime(portfolio.index, utc=True)
    if portfolio.index.tz is None:
        portfolio.index = portfolio.index.tz_localize("UTC")
    else:
        portfolio.index = portfolio.index.tz_convert("UTC")
    return portfolio.fillna(0.0)


def _session_stats(portfolio: pd.DataFrame, labels) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for label, group in portfolio.groupby(labels, sort=False):
        returns = group["portfolio_strategy_return"].astype(float)
        rows.append(
            {
                "session_key": label,
                "observations": int(len(group)),
                "mean_return": float(returns.mean()) if len(group) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _session_filter_validation_to_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Session Filter Walk-Forward Validation\n\nNo rows were generated.\n"
    pass_count = int(report["filtered_passes_baseline"].sum())
    total = int(len(report))
    mean_delta_sharpe = float(report["delta_sharpe"].mean())
    mean_delta_return = float(report["delta_annual_return"].mean())
    worst_filtered_drawdown = float(report["filtered_max_drawdown"].max())
    rows = [
        "# Session Filter Walk-Forward Validation",
        "",
        f"- Windows: `{total}`",
        f"- Filter improved/held Sharpe and drawdown: `{pass_count}`",
        f"- Mean delta annual return: `{mean_delta_return:.2%}`",
        f"- Mean delta Sharpe: `{mean_delta_sharpe:.4f}`",
        f"- Worst filtered max drawdown: `{worst_filtered_drawdown:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} disabled_hours=`{item['disabled_utc_hours']}` "
            f"disabled_days=`{item['disabled_utc_days']}` "
            f"baseline_sharpe=`{item['baseline_sharpe']:.4f}` filtered_sharpe=`{item['filtered_sharpe']:.4f}` "
            f"delta_sharpe=`{item['delta_sharpe']:.4f}`"
        )
    return "\n".join(rows) + "\n"
