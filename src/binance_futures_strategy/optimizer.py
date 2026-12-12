from __future__ import annotations

from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path

import pandas as pd

from .backtest import BacktestEngine
from .config import BacktestConfig


MAX_OOS_TURNOVER = 0.25
MIN_OOS_TRADES = 10

# Config fields consumed by the signal layer (BacktestEngine.build_signals). Two
# configs sharing these values produce an identical SignalBundle, so the bundle
# can be built once and reused across every portfolio-layer grid point.
_SIGNAL_LAYER_FIELDS = (
    "symbol",
    "symbols",
    "interval",
    "lookback_days",
    "start_at",
    "end_at",
    "strategy_profile",
    "experimental_factors",
    "multifactor_supertrend_weight",
    "multifactor_rsi_weight",
    "multifactor_macd_weight",
    "multifactor_bollinger_weight",
    "multifactor_threshold",
    "factor_trend_alignment_weight",
    "factor_volatility_regime_weight",
    "factor_funding_zscore_weight",
    "factor_premium_zscore_weight",
    "factor_open_interest_divergence_weight",
    "factor_taker_flow_exhaustion_weight",
    "factor_volatility_breakout_quality_weight",
    "factor_kline_volume_pattern_weight",
    "factor_cross_sectional_momentum_weight",
    "factor_cross_sectional_spread_weight",
    "factor_idiosyncratic_momentum_weight",
    "factor_volume_shock_weight",
    "factor_legacy_signal_weight",
    "regime_trend_weight",
    "regime_range_weight",
    "regime_high_volatility_weight",
    "regime_crowded_carry_weight",
    "regime_signal_threshold",
)


def _signal_signature(config: BacktestConfig) -> tuple:
    return tuple(getattr(config, field_name) for field_name in _SIGNAL_LAYER_FIELDS)


class _BundleCache:
    """Memoizes SignalBundles across grid points that share signal-layer config."""

    def __init__(self, refresh_data: bool = False) -> None:
        self._cache: dict[tuple, object] = {}
        self._refresh_data = refresh_data

    def run(self, config: BacktestConfig):
        engine = BacktestEngine(config)
        # Key the cache on the engine's post-profile-apply config so the
        # signature always matches the config that actually builds the bundle.
        signature = _signal_signature(engine.config)
        bundle = self._cache.get(signature)
        if bundle is None:
            bundle = engine.build_signals(refresh_data=self._refresh_data)
            self._cache[signature] = bundle
            self._refresh_data = False  # only the first build may hit the network
        return engine.construct_portfolio(bundle)


def parameter_search(
    base_config: BacktestConfig,
    target_vol_values: list[float],
    max_gross_exposure_values: list[float],
    max_correlated_gross_exposure_values: list[float] | None,
    correlation_cap_threshold_values: list[float] | None,
    rebalance_smoothing_values: list[float],
    high_volatility_cutoff_values: list[float],
    fee_bps_values: list[float] | None = None,
    slippage_bps_values: list[float] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    fee_bps_values = fee_bps_values or [base_config.fee_bps]
    slippage_bps_values = slippage_bps_values or [base_config.slippage_bps]
    max_correlated_gross_exposure_values = max_correlated_gross_exposure_values or [base_config.max_correlated_gross_exposure]
    correlation_cap_threshold_values = correlation_cap_threshold_values or [base_config.correlation_cap_threshold]
    cache = _BundleCache(refresh_data=refresh_data)

    for target_vol, max_gross, max_corr_gross, corr_threshold, smoothing, high_vol_cutoff, fee_bps, slippage_bps in product(
        target_vol_values,
        max_gross_exposure_values,
        max_correlated_gross_exposure_values,
        correlation_cap_threshold_values,
        rebalance_smoothing_values,
        high_volatility_cutoff_values,
        fee_bps_values,
        slippage_bps_values,
    ):
        config = replace(
            base_config,
            target_annual_volatility=target_vol,
            max_gross_exposure=max_gross,
            max_correlated_gross_exposure=max_corr_gross,
            correlation_cap_threshold=corr_threshold,
            rebalance_smoothing=smoothing,
            high_volatility_cutoff=high_vol_cutoff,
            fee_bps=fee_bps,
            maker_fee_bps=max(0.0, fee_bps - 1.0),
            taker_fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        result = cache.run(config)
        rows.append(
            {
                "target_annual_volatility": target_vol,
                "max_gross_exposure": max_gross,
                "max_correlated_gross_exposure": max_corr_gross,
                "correlation_cap_threshold": corr_threshold,
                "rebalance_smoothing": smoothing,
                "high_volatility_cutoff": high_vol_cutoff,
                "fee_bps": fee_bps,
                "slippage_bps": slippage_bps,
                "annual_return": result.metrics.annual_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
                "win_rate": result.metrics.win_rate,
                "turnover": _mean_portfolio_turnover(result.frame),
                "pass_fail": _pass_fail_label(result.metrics, config, result.frame),
                "fail_reasons": _fail_reasons_label(result.metrics, config, result.frame),
                "target_gap": _target_gap(result.metrics, config),
                "data_source": result.data_source,
            }
        )
    return pd.DataFrame(rows)


def adaptive_parameter_search(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    target_vol_values: list[float],
    max_gross_exposure_values: list[float],
    max_correlated_gross_exposure_values: list[float] | None,
    correlation_cap_threshold_values: list[float] | None,
    rebalance_smoothing_values: list[float],
    high_volatility_cutoff_values: list[float],
    fee_bps_values: list[float] | None = None,
    slippage_bps_values: list[float] | None = None,
    refresh_data: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    fee_bps_values = fee_bps_values or [base_config.fee_bps]
    slippage_bps_values = slippage_bps_values or [base_config.slippage_bps]
    max_correlated_gross_exposure_values = max_correlated_gross_exposure_values or [base_config.max_correlated_gross_exposure]
    correlation_cap_threshold_values = correlation_cap_threshold_values or [base_config.correlation_cap_threshold]
    windows = _rolling_windows(base_config, train_days, test_days)

    for window_idx, window in enumerate(windows):

        window_cache = _BundleCache(refresh_data=refresh_data)
        best_row: dict[str, object] | None = None
        best_score = -math.inf
        for target_vol, max_gross, max_corr_gross, corr_threshold, smoothing, high_vol_cutoff, fee_bps, slippage_bps in product(
            target_vol_values,
            max_gross_exposure_values,
            max_correlated_gross_exposure_values,
            correlation_cap_threshold_values,
            rebalance_smoothing_values,
            high_volatility_cutoff_values,
            fee_bps_values,
            slippage_bps_values,
        ):
            train_config = replace(
                base_config,
                start_at=window["train_start"],
                end_at=window["train_end"],
                target_annual_volatility=target_vol,
                max_gross_exposure=max_gross,
                max_correlated_gross_exposure=max_corr_gross,
                correlation_cap_threshold=corr_threshold,
                rebalance_smoothing=smoothing,
                high_volatility_cutoff=high_vol_cutoff,
                fee_bps=fee_bps,
                maker_fee_bps=max(0.0, fee_bps - 1.0),
                taker_fee_bps=fee_bps,
                slippage_bps=slippage_bps,
            )
            train_result = window_cache.run(train_config)
            score = _selection_score(train_result.metrics, train_config, train_result.frame)
            if score > best_score:
                best_score = score
                best_row = {
                    "target_annual_volatility": target_vol,
                    "max_gross_exposure": max_gross,
                    "max_correlated_gross_exposure": max_corr_gross,
                    "correlation_cap_threshold": corr_threshold,
                    "rebalance_smoothing": smoothing,
                    "high_volatility_cutoff": high_vol_cutoff,
                    "fee_bps": fee_bps,
                    "slippage_bps": slippage_bps,
                    "train_annual_return": train_result.metrics.annual_return,
                    "train_sharpe": train_result.metrics.sharpe,
                    "train_max_drawdown": train_result.metrics.max_drawdown,
                    "train_win_rate": train_result.metrics.win_rate,
                    "train_turnover": _mean_portfolio_turnover(train_result.frame),
                    "train_score": score,
                    "train_data_source": train_result.data_source,
                }

        if best_row is None:
            continue

        test_config = replace(
            base_config,
            start_at=window["test_start"],
            end_at=window["test_end"],
            target_annual_volatility=float(best_row["target_annual_volatility"]),
            max_gross_exposure=float(best_row["max_gross_exposure"]),
            max_correlated_gross_exposure=float(best_row["max_correlated_gross_exposure"]),
            correlation_cap_threshold=float(best_row["correlation_cap_threshold"]),
            rebalance_smoothing=float(best_row["rebalance_smoothing"]),
            high_volatility_cutoff=float(best_row["high_volatility_cutoff"]),
            fee_bps=float(best_row["fee_bps"]),
            maker_fee_bps=max(0.0, float(best_row["fee_bps"]) - 1.0),
            taker_fee_bps=float(best_row["fee_bps"]),
            slippage_bps=float(best_row["slippage_bps"]),
        )
        test_result = window_cache.run(test_config)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                **best_row,
                "test_annual_return": test_result.metrics.annual_return,
                "test_sharpe": test_result.metrics.sharpe,
                "test_max_drawdown": test_result.metrics.max_drawdown,
                "test_win_rate": test_result.metrics.win_rate,
                "test_turnover": _mean_portfolio_turnover(test_result.frame),
                "test_trade_count": _position_change_count(test_result.frame),
                "pass_fail": _pass_fail_label(test_result.metrics, test_config, test_result.frame),
                "fail_reasons": _fail_reasons_label(test_result.metrics, test_config, test_result.frame),
                "target_gap": _target_gap(test_result.metrics, test_config),
                "test_data_source": test_result.data_source,
            }
        )

    return pd.DataFrame(rows)


def optuna_walk_forward_search(
    base_config: BacktestConfig,
    train_days: int,
    test_days: int,
    n_trials: int = 24,
    refresh_data: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("optuna is required for optuna_walk_forward_search; install requirements.txt dependencies first") from exc

    rows: list[dict[str, object]] = []
    windows = _rolling_windows(base_config, train_days, test_days)

    for window_idx, window in enumerate(windows):

        def objective(trial) -> float:
            config = replace(
                base_config,
                start_at=window["train_start"],
                end_at=window["train_end"],
                target_annual_volatility=trial.suggest_float("target_annual_volatility", 0.05, 0.16),
                max_gross_exposure=trial.suggest_float("max_gross_exposure", 0.7, 1.5),
                max_correlated_gross_exposure=trial.suggest_float("max_correlated_gross_exposure", 0.4, 1.5),
                correlation_cap_threshold=trial.suggest_float("correlation_cap_threshold", 0.45, 0.85),
                rebalance_smoothing=trial.suggest_float("rebalance_smoothing", 0.15, 0.60),
                high_volatility_cutoff=trial.suggest_float("high_volatility_cutoff", 0.30, 0.70),
                atr_stop_multiplier=trial.suggest_float("atr_stop_multiplier", 1.5, 3.5),
                multifactor_supertrend_weight=trial.suggest_float("multifactor_supertrend_weight", 0.05, 0.60),
                multifactor_rsi_weight=trial.suggest_float("multifactor_rsi_weight", 0.05, 0.60),
                multifactor_macd_weight=trial.suggest_float("multifactor_macd_weight", 0.05, 0.60),
                multifactor_bollinger_weight=trial.suggest_float("multifactor_bollinger_weight", 0.05, 0.60),
                multifactor_threshold=trial.suggest_float("multifactor_threshold", 0.05, 0.35),
                factor_trend_alignment_weight=trial.suggest_float("factor_trend_alignment_weight", 0.25, 2.0),
                factor_volatility_regime_weight=trial.suggest_float("factor_volatility_regime_weight", 0.10, 1.5),
                factor_funding_zscore_weight=trial.suggest_float("factor_funding_zscore_weight", 0.10, 1.8),
                factor_premium_zscore_weight=trial.suggest_float("factor_premium_zscore_weight", 0.10, 1.8),
                factor_open_interest_divergence_weight=trial.suggest_float("factor_open_interest_divergence_weight", 0.10, 1.8),
                factor_taker_flow_exhaustion_weight=trial.suggest_float("factor_taker_flow_exhaustion_weight", 0.10, 1.8),
                factor_volatility_breakout_quality_weight=trial.suggest_float("factor_volatility_breakout_quality_weight", 0.05, 1.8),
                factor_cross_sectional_momentum_weight=trial.suggest_float("factor_cross_sectional_momentum_weight", 0.10, 1.8),
                factor_cross_sectional_spread_weight=trial.suggest_float("factor_cross_sectional_spread_weight", 0.05, 1.5),
                factor_legacy_signal_weight=trial.suggest_float("factor_legacy_signal_weight", 0.10, 1.8),
                regime_trend_weight=trial.suggest_float("regime_trend_weight", 0.50, 1.75),
                regime_range_weight=trial.suggest_float("regime_range_weight", 0.50, 1.75),
                regime_high_volatility_weight=trial.suggest_float("regime_high_volatility_weight", 0.25, 1.25),
                regime_crowded_carry_weight=trial.suggest_float("regime_crowded_carry_weight", 0.50, 1.75),
                regime_signal_threshold=trial.suggest_float("regime_signal_threshold", 0.02, 0.20),
                low_confidence_threshold=trial.suggest_float("low_confidence_threshold", 0.10, 0.45),
                low_confidence_scale=trial.suggest_float("low_confidence_scale", 0.15, 0.75),
                min_holding_bars=trial.suggest_int("min_holding_bars", 1, 12),
                max_turnover_per_bar=trial.suggest_float("max_turnover_per_bar", 0.15, 0.75),
                expected_edge_cost_multiplier=trial.suggest_float("expected_edge_cost_multiplier", 0.75, 2.50),
                turnover_penalty=trial.suggest_float("turnover_penalty", 0.05, 0.40),
                loss_streak_limit=trial.suggest_int("loss_streak_limit", 2, 6),
                loss_streak_cooldown_bars=trial.suggest_int("loss_streak_cooldown_bars", 4, 36),
            )
            result = BacktestEngine(config).run(refresh_data=refresh_data)
            return _selection_score(result.metrics, config, result.frame)

        sampler = optuna.samplers.TPESampler(seed=seed + window_idx)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_params = study.best_params
        train_config = replace(base_config, start_at=window["train_start"], end_at=window["train_end"], **best_params)
        train_result = BacktestEngine(train_config).run(refresh_data=refresh_data)
        test_config = replace(base_config, start_at=window["test_start"], end_at=window["test_end"], **best_params)
        test_result = BacktestEngine(test_config).run(refresh_data=refresh_data)
        rows.append(
            {
                "window_index": window_idx + 1,
                "train_start": window["train_start"],
                "train_end": window["train_end"],
                "test_start": window["test_start"],
                "test_end": window["test_end"],
                "train_days": train_days,
                "test_days": test_days,
                "n_trials": n_trials,
                **best_params,
                "train_score": study.best_value,
                "train_annual_return": train_result.metrics.annual_return,
                "train_sharpe": train_result.metrics.sharpe,
                "train_max_drawdown": train_result.metrics.max_drawdown,
                "train_win_rate": train_result.metrics.win_rate,
                "train_turnover": _mean_portfolio_turnover(train_result.frame),
                "test_annual_return": test_result.metrics.annual_return,
                "test_sharpe": test_result.metrics.sharpe,
                "test_max_drawdown": test_result.metrics.max_drawdown,
                "test_win_rate": test_result.metrics.win_rate,
                "test_turnover": _mean_portfolio_turnover(test_result.frame),
                "test_trade_count": _position_change_count(test_result.frame),
                "pass_fail": _pass_fail_label(test_result.metrics, test_config, test_result.frame),
                "fail_reasons": _fail_reasons_label(test_result.metrics, test_config, test_result.frame),
                "target_gap": _target_gap(test_result.metrics, test_config),
            }
        )
    return pd.DataFrame(rows)


def write_optimization_report(results: pd.DataFrame, config: BacktestConfig, label: str = "optimization_report") -> tuple[Path, Path, Path]:
    config.ensure_directories()
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.md"
    results.to_csv(csv_path, index=False)
    json_path.write_text(results.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_optimization_to_markdown(results), encoding="utf-8")
    return csv_path, json_path, md_path


def summarize_oos_stability(
    results: pd.DataFrame,
    config: BacktestConfig,
    min_pass_ratio: float = 0.70,
    min_stable_ratio: float = 0.70,
    min_windows: int = 3,
    max_turnover: float = MAX_OOS_TURNOVER,
) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame(
            [
                {
                    "symbol": config.symbol,
                    "interval": config.interval,
                    "strategy_profile": config.strategy_profile,
                    "total_windows": 0,
                    "pass_windows": 0,
                    "pass_ratio": 0.0,
                    "stable_windows": 0,
                    "stable_ratio": 0.0,
                    "median_oos_annual_return": 0.0,
                    "mean_oos_annual_return": 0.0,
                    "median_oos_sharpe": 0.0,
                    "mean_oos_sharpe": 0.0,
                    "worst_oos_max_drawdown": 0.0,
                    "median_oos_win_rate": 0.0,
                    "median_oos_turnover": 0.0,
                    "median_oos_trade_count": 0.0,
                    "fail_reason_counts": "{}",
                    "promotion_eligible": False,
                    "promotion_blockers": "no_windows",
                    "decision": "reject",
                }
            ]
        )

    evaluated = stable_parameter_filter(results, config)
    total_windows = int(len(evaluated))
    pass_mask = evaluated.get("pass_fail", pd.Series("", index=evaluated.index)).astype(str).eq("pass")
    stable_mask = evaluated.get("is_oos_stable", pd.Series(False, index=evaluated.index)).fillna(False).astype(bool)
    pass_windows = int(pass_mask.sum())
    stable_windows = int(stable_mask.sum())
    pass_ratio = pass_windows / total_windows if total_windows else 0.0
    stable_ratio = stable_windows / total_windows if total_windows else 0.0
    fail_reason_counts = _fail_reason_counts(evaluated)

    median_return = _median_column(evaluated, "test_annual_return")
    mean_return = _mean_column(evaluated, "test_annual_return")
    median_sharpe = _median_column(evaluated, "test_sharpe")
    mean_sharpe = _mean_column(evaluated, "test_sharpe")
    worst_drawdown = _max_column(evaluated, "test_max_drawdown")
    median_win_rate = _median_column(evaluated, "test_win_rate")
    median_turnover = _median_column(evaluated, "test_turnover")
    median_trade_count = _median_column(evaluated, "test_trade_count")

    blockers: list[str] = []
    if total_windows < min_windows:
        blockers.append("too_few_windows")
    if pass_ratio < min_pass_ratio:
        blockers.append("insufficient_pass_ratio")
    if stable_ratio < min_stable_ratio:
        blockers.append("insufficient_stable_ratio")
    if median_return < config.target_annual_return:
        blockers.append("median_annual_return_below_target")
    if median_sharpe < config.target_sharpe:
        blockers.append("median_sharpe_below_target")
    if worst_drawdown > config.target_max_drawdown:
        blockers.append("worst_drawdown_above_target")
    if median_win_rate < config.target_win_rate:
        blockers.append("median_win_rate_below_target")
    if median_turnover > max_turnover:
        blockers.append("median_turnover_above_limit")
    if "too_few_trades" in fail_reason_counts:
        blockers.append("too_few_trades")

    promotion_eligible = not blockers
    return pd.DataFrame(
        [
            {
                "symbol": config.symbol,
                "interval": config.interval,
                "strategy_profile": config.strategy_profile,
                "total_windows": total_windows,
                "pass_windows": pass_windows,
                "pass_ratio": pass_ratio,
                "stable_windows": stable_windows,
                "stable_ratio": stable_ratio,
                "median_oos_annual_return": median_return,
                "mean_oos_annual_return": mean_return,
                "median_oos_sharpe": median_sharpe,
                "mean_oos_sharpe": mean_sharpe,
                "worst_oos_max_drawdown": worst_drawdown,
                "median_oos_win_rate": median_win_rate,
                "median_oos_turnover": median_turnover,
                "median_oos_trade_count": median_trade_count,
                "fail_reason_counts": json.dumps(fail_reason_counts, sort_keys=True),
                "promotion_eligible": promotion_eligible,
                "promotion_blockers": "none" if promotion_eligible else ",".join(blockers),
                "decision": "promote" if promotion_eligible else "reject",
            }
        ]
    )


def write_oos_stability_report(results: pd.DataFrame, config: BacktestConfig, label: str = "oos_stability") -> tuple[Path, Path, Path]:
    config.ensure_directories()
    summary = summarize_oos_stability(results, config)
    csv_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.csv"
    json_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.json"
    md_path = config.results_dir / f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_{label}.md"
    summary.to_csv(csv_path, index=False)
    json_path.write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_oos_stability_to_markdown(summary), encoding="utf-8")
    return csv_path, json_path, md_path


def stable_parameter_filter(results: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    if results.empty:
        return results.copy()
    filtered = results.copy()
    if "pass_fail" in filtered:
        pass_gate = filtered["pass_fail"].fillna("").astype(str).eq("pass")
    else:
        pass_gate = (
            (_numeric_column(filtered, "test_annual_return", default=-math.inf) >= config.target_annual_return)
            & (_numeric_column(filtered, "test_sharpe", default=-math.inf) >= config.target_sharpe)
            & (_numeric_column(filtered, "test_max_drawdown", default=math.inf) <= config.target_max_drawdown)
            & (_numeric_column(filtered, "test_win_rate", default=-math.inf) >= config.target_win_rate)
        )
    filtered["is_oos_stable"] = (
        pass_gate
        & (_numeric_column(filtered, "test_max_drawdown", default=math.inf) <= config.target_max_drawdown)
        & (_numeric_column(filtered, "test_turnover", default=math.inf) <= MAX_OOS_TURNOVER)
        & (_numeric_column(filtered, "test_trade_count", default=0.0) >= MIN_OOS_TRADES)
    )
    return filtered


def _selection_score(metrics, config: BacktestConfig, frame: pd.DataFrame | None = None) -> float:
    score = metrics.sharpe * 3.0 + metrics.annual_return * 8.0
    score -= max(0.0, metrics.max_drawdown - config.target_max_drawdown) * 20.0
    score -= max(0.0, config.target_win_rate - metrics.win_rate) * 4.0
    if frame is not None:
        turnover = _mean_portfolio_turnover(frame)
        trades = _position_change_count(frame)
        score -= turnover * config.turnover_penalty * 10.0
        if turnover > MAX_OOS_TURNOVER:
            score -= (turnover - MAX_OOS_TURNOVER) * 10.0
        if trades < MIN_OOS_TRADES:
            score -= (MIN_OOS_TRADES - trades) * 0.25
    return float(score)


def _rolling_windows(base_config: BacktestConfig, train_days: int, test_days: int) -> list[dict[str, str]]:
    end = _window_end_timestamp(base_config)
    start = end - pd.Timedelta(days=base_config.lookback_days)
    windows: list[dict[str, str]] = []
    train_start = start
    while True:
        train_end = train_start + pd.Timedelta(days=train_days)
        test_end = train_end + pd.Timedelta(days=test_days)
        if test_end > end:
            break
        windows.append(
            {
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": train_end.isoformat(),
                "test_end": test_end.isoformat(),
            }
        )
        train_start = train_start + pd.Timedelta(days=test_days)
    return windows


def _window_end_timestamp(base_config: BacktestConfig) -> pd.Timestamp:
    if base_config.end_at:
        end = pd.Timestamp(base_config.end_at)
    else:
        end = pd.Timestamp.utcnow().floor(base_config.interval)
        cache_file = base_config.cache_dir / f"{base_config.symbol.lower()}_{base_config.interval}_{base_config.lookback_days}d.csv"
        if cache_file.exists():
            try:
                cached = pd.read_csv(cache_file, usecols=["open_time"])
                if not cached.empty:
                    end = pd.to_datetime(cached["open_time"].max(), unit="ms", utc=True) + pd.Timedelta(minutes=_interval_minutes(base_config.interval))
            except Exception:
                pass
    return end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")


def _interval_minutes(interval: str) -> int:
    if interval.endswith("m"):
        return int(interval[:-1])
    if interval.endswith("h"):
        return int(interval[:-1]) * 60
    if interval.endswith("d"):
        return int(interval[:-1]) * 24 * 60
    raise ValueError(f"Unsupported interval for WFO windowing: {interval}")


def _mean_portfolio_turnover(frame: pd.DataFrame) -> float:
    if frame.empty or "portfolio_turnover" not in frame:
        return 0.0
    return float(frame["portfolio_turnover"].groupby(level=0).first().mean())


def _numeric_column(frame: pd.DataFrame, column: str, default: float) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(default)


def _position_change_count(frame: pd.DataFrame) -> int:
    if frame.empty or "position" not in frame:
        return 0
    return int(frame.groupby("symbol")["position"].apply(lambda series: series.diff().abs().gt(1e-9).sum()).sum())


def _pass_fail_label(metrics, config: BacktestConfig, frame: pd.DataFrame) -> str:
    reasons = _fail_reasons(metrics, config, frame)
    return "pass" if not reasons else "fail:" + ",".join(reasons)


def _fail_reasons_label(metrics, config: BacktestConfig, frame: pd.DataFrame) -> str:
    reasons = _fail_reasons(metrics, config, frame)
    return "none" if not reasons else ",".join(reasons)


def _fail_reasons(metrics, config: BacktestConfig, frame: pd.DataFrame) -> list[str]:
    reasons: list[str] = []
    if metrics.annual_return < config.target_annual_return:
        reasons.append("annual_return")
    if metrics.sharpe < config.target_sharpe:
        reasons.append("sharpe")
    if metrics.max_drawdown > config.target_max_drawdown:
        reasons.append("max_drawdown")
    if metrics.win_rate < config.target_win_rate:
        reasons.append("win_rate")
    if _mean_portfolio_turnover(frame) > MAX_OOS_TURNOVER:
        reasons.append("turnover")
    if _position_change_count(frame) < MIN_OOS_TRADES:
        reasons.append("too_few_trades")
    return reasons


def _fail_reason_counts(results: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    if "fail_reasons" in results:
        for value in results["fail_reasons"].fillna("").astype(str):
            for reason in value.split(","):
                clean = reason.strip()
                if clean and clean != "none":
                    counts[clean] = counts.get(clean, 0) + 1
        return counts
    if "pass_fail" not in results:
        return counts
    for value in results["pass_fail"].fillna("").astype(str):
        if not value.startswith("fail:"):
            continue
        for reason in value.removeprefix("fail:").split(","):
            clean = reason.strip()
            if clean:
                counts[clean] = counts.get(clean, 0) + 1
    return counts


def _median_column(frame: pd.DataFrame, column: str) -> float:
    if column not in frame or frame[column].empty:
        return 0.0
    value = pd.to_numeric(frame[column], errors="coerce").median()
    return 0.0 if pd.isna(value) else float(value)


def _mean_column(frame: pd.DataFrame, column: str) -> float:
    if column not in frame or frame[column].empty:
        return 0.0
    value = pd.to_numeric(frame[column], errors="coerce").mean()
    return 0.0 if pd.isna(value) else float(value)


def _max_column(frame: pd.DataFrame, column: str) -> float:
    if column not in frame or frame[column].empty:
        return 0.0
    value = pd.to_numeric(frame[column], errors="coerce").max()
    return 0.0 if pd.isna(value) else float(value)


def _target_gap(metrics, config: BacktestConfig) -> str:
    payload = {
        "annual_return_gap": config.target_annual_return - metrics.annual_return,
        "sharpe_gap": config.target_sharpe - metrics.sharpe,
        "max_drawdown_gap": metrics.max_drawdown - config.target_max_drawdown,
        "win_rate_gap": config.target_win_rate - metrics.win_rate,
    }
    return json.dumps(payload, sort_keys=True)


def _optimization_to_markdown(results: pd.DataFrame) -> str:
    if results.empty:
        return "# Optimization Report\n\nNo optimization rows were generated.\n"
    rows = []
    sortable = [col for col in ("test_sharpe", "test_annual_return") if col in results]
    view = results.sort_values(sortable, ascending=False).head(20) if sortable else results.head(20)
    for row in view.to_dict(orient="records"):
        rows.append(
            "- "
            + ", ".join(
                f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
                for key, value in row.items()
                if key in {
                    "window_index",
                    "train_start",
                    "test_start",
                    "train_sharpe",
                    "test_sharpe",
                    "test_annual_return",
                    "test_max_drawdown",
                    "test_win_rate",
                    "test_turnover",
                    "pass_fail",
                    "fail_reasons",
                    "is_oos_stable",
                    "target_gap",
                }
            )
        )
    return "# Optimization Report\n\n" + "\n".join(rows) + "\n"


def _oos_stability_to_markdown(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "# OOS Stability Summary\n\nNo stability rows were generated.\n"
    row = summary.iloc[0].to_dict()
    lines = [
        "# OOS Stability Summary",
        "",
        f"- Decision: `{row.get('decision', 'reject')}`",
        f"- Promotion eligible: `{row.get('promotion_eligible', False)}`",
        f"- Promotion blockers: `{row.get('promotion_blockers', 'unknown')}`",
        f"- Total windows: `{int(row.get('total_windows', 0))}`",
        f"- Pass windows: `{int(row.get('pass_windows', 0))}` ({float(row.get('pass_ratio', 0.0)):.2%})",
        f"- OOS stable windows: `{int(row.get('stable_windows', 0))}` ({float(row.get('stable_ratio', 0.0)):.2%})",
        f"- Median OOS annual return: `{float(row.get('median_oos_annual_return', 0.0)):.2%}`",
        f"- Median OOS Sharpe: `{float(row.get('median_oos_sharpe', 0.0)):.4f}`",
        f"- Worst OOS max drawdown: `{float(row.get('worst_oos_max_drawdown', 0.0)):.2%}`",
        f"- Median OOS win rate: `{float(row.get('median_oos_win_rate', 0.0)):.2%}`",
        f"- Median OOS turnover: `{float(row.get('median_oos_turnover', 0.0)):.4f}`",
        f"- Median OOS trade count: `{float(row.get('median_oos_trade_count', 0.0)):.1f}`",
        f"- Fail reason counts: `{row.get('fail_reason_counts', '{}')}`",
        "",
    ]
    return "\n".join(lines)
