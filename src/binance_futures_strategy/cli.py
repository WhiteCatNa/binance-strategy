from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .analytics import metrics_to_frame
from .backtest import BacktestEngine
from .config import BacktestConfig, DEFAULT_EXPERIMENTAL_FACTORS, apply_strategy_profile
from .optimizer import (
    adaptive_parameter_search,
    optuna_walk_forward_search,
    parameter_search,
    stable_parameter_filter,
    write_oos_stability_report,
    write_optimization_report,
)
from .pattern_mining import (
    write_kline_volume_pattern_report,
    write_kline_volume_pattern_stability_report,
    write_kline_volume_pattern_wfo_report,
)
from .reporting import (
    write_ablation_report,
    write_delivery_audit,
    write_data_provenance_report,
    write_promotion_readiness_report,
    write_profile_comparison_report,
    write_research_summary,
    write_session_performance_report,
)
from .validation import (
    write_quality_gate_validation_report,
    write_correlation_cap_validation_report,
    write_kline_pattern_factor_stress_report,
    write_kline_pattern_factor_validation_report,
    write_meta_filter_validation_report,
    write_regime_exposure_validation_report,
    write_session_filter_validation_report,
    write_stress_resilience_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Binance futures multi-strategy backtesting CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    backtest = subparsers.add_parser("backtest", help="Run a multi-strategy backtest")
    backtest.add_argument("--symbol", default="BTCUSDT")
    backtest.add_argument("--symbols", nargs="*", default=None)
    backtest.add_argument("--interval", default="1h")
    backtest.add_argument("--lookback-days", type=int, default=1095)
    backtest.add_argument("--initial-capital", type=float, default=100000.0)
    backtest.add_argument("--fee-bps", type=float, default=3.0)
    backtest.add_argument("--maker-fee-bps", type=float, default=2.0)
    backtest.add_argument("--taker-fee-bps", type=float, default=4.0)
    backtest.add_argument("--slippage-bps", type=float, default=1.0)
    backtest.add_argument("--max-leverage", type=float, default=2.0)
    backtest.add_argument("--max-gross-exposure", type=float, default=1.5)
    backtest.add_argument("--max-correlated-gross-exposure", type=float, default=1.5)
    backtest.add_argument("--correlation-cap-threshold", type=float, default=0.65)
    backtest.add_argument("--correlation-cap-window", type=int, default=168)
    backtest.add_argument("--target-annual-volatility", type=float, default=0.12)
    backtest.add_argument("--max-drawdown-limit", type=float, default=0.02)
    backtest.add_argument("--cooldown-after-drawdown-bars", type=int, default=48)
    backtest.add_argument("--rebalance-smoothing", type=float, default=0.35)
    backtest.add_argument("--min-trade-threshold", type=float, default=0.03)
    backtest.add_argument("--trend-filter-span", type=int, default=200)
    backtest.add_argument("--high-volatility-cutoff", type=float, default=0.55)
    backtest.add_argument("--atr-stop-window", type=int, default=24)
    backtest.add_argument("--atr-stop-multiplier", type=float, default=2.4)
    backtest.add_argument("--multifactor-supertrend-weight", type=float, default=0.30)
    backtest.add_argument("--multifactor-rsi-weight", type=float, default=0.20)
    backtest.add_argument("--multifactor-macd-weight", type=float, default=0.30)
    backtest.add_argument("--multifactor-bollinger-weight", type=float, default=0.20)
    backtest.add_argument("--multifactor-threshold", type=float, default=0.15)
    backtest.add_argument("--min-holding-bars", type=int, default=2)
    backtest.add_argument("--max-turnover-per-bar", type=float, default=0.60)
    backtest.add_argument("--low-confidence-threshold", type=float, default=0.15)
    backtest.add_argument("--low-confidence-scale", type=float, default=0.75)
    backtest.add_argument("--expected-edge-cost-multiplier", type=float, default=0.75)
    backtest.add_argument("--turnover-penalty", type=float, default=0.15)
    backtest.add_argument("--loss-streak-limit", type=int, default=5)
    backtest.add_argument("--loss-streak-cooldown-bars", type=int, default=6)
    backtest.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    backtest.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    backtest.add_argument("--refresh-data", action="store_true")

    optimize = subparsers.add_parser("optimize", help="Run a parameter grid search")
    optimize.add_argument("--symbol", default="BTCUSDT")
    optimize.add_argument("--symbols", nargs="*", default=None)
    optimize.add_argument("--interval", default="1h")
    optimize.add_argument("--lookback-days", type=int, default=1095)
    optimize.add_argument("--initial-capital", type=float, default=100000.0)
    optimize.add_argument("--fee-bps", type=float, default=3.0)
    optimize.add_argument("--maker-fee-bps", type=float, default=2.0)
    optimize.add_argument("--taker-fee-bps", type=float, default=4.0)
    optimize.add_argument("--slippage-bps", type=float, default=1.0)
    optimize.add_argument("--max-leverage", type=float, default=2.0)
    optimize.add_argument("--max-correlated-gross-exposure-values", nargs="*", type=float, default=None)
    optimize.add_argument("--correlation-cap-threshold-values", nargs="*", type=float, default=None)
    optimize.add_argument("--max-drawdown-limit", type=float, default=0.02)
    optimize.add_argument("--cooldown-after-drawdown-bars", type=int, default=48)
    optimize.add_argument("--min-trade-threshold", type=float, default=0.03)
    optimize.add_argument("--trend-filter-span", type=int, default=200)
    optimize.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    optimize.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    optimize.add_argument("--refresh-data", action="store_true")

    adaptive = subparsers.add_parser("adaptive", help="Run rolling self-optimization across train/test windows")
    adaptive.add_argument("--symbol", default="BTCUSDT")
    adaptive.add_argument("--symbols", nargs="*", default=None)
    adaptive.add_argument("--interval", default="1h")
    adaptive.add_argument("--lookback-days", type=int, default=1095)
    adaptive.add_argument("--initial-capital", type=float, default=100000.0)
    adaptive.add_argument("--fee-bps", type=float, default=3.0)
    adaptive.add_argument("--maker-fee-bps", type=float, default=2.0)
    adaptive.add_argument("--taker-fee-bps", type=float, default=4.0)
    adaptive.add_argument("--slippage-bps", type=float, default=1.0)
    adaptive.add_argument("--max-leverage", type=float, default=2.0)
    adaptive.add_argument("--max-gross-exposure", type=float, default=1.5)
    adaptive.add_argument("--max-correlated-gross-exposure-values", nargs="*", type=float, default=None)
    adaptive.add_argument("--correlation-cap-threshold-values", nargs="*", type=float, default=None)
    adaptive.add_argument("--target-annual-volatility", type=float, default=0.12)
    adaptive.add_argument("--max-drawdown-limit", type=float, default=0.02)
    adaptive.add_argument("--cooldown-after-drawdown-bars", type=int, default=48)
    adaptive.add_argument("--rebalance-smoothing", type=float, default=0.35)
    adaptive.add_argument("--min-trade-threshold", type=float, default=0.03)
    adaptive.add_argument("--trend-filter-span", type=int, default=200)
    adaptive.add_argument("--high-volatility-cutoff", type=float, default=0.55)
    adaptive.add_argument("--strategy-profile", default="experimental", choices=["default", "balanced", "experimental"])
    adaptive.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    adaptive.add_argument("--train-days", type=int, default=365)
    adaptive.add_argument("--test-days", type=int, default=90)
    adaptive.add_argument("--refresh-data", action="store_true")

    optuna_cmd = subparsers.add_parser("optuna", help="Run Optuna walk-forward self-optimization")
    optuna_cmd.add_argument("--symbol", default="BTCUSDT")
    optuna_cmd.add_argument("--symbols", nargs="*", default=None)
    optuna_cmd.add_argument("--interval", default="1h")
    optuna_cmd.add_argument("--lookback-days", type=int, default=1095)
    optuna_cmd.add_argument("--initial-capital", type=float, default=100000.0)
    optuna_cmd.add_argument("--fee-bps", type=float, default=3.0)
    optuna_cmd.add_argument("--maker-fee-bps", type=float, default=2.0)
    optuna_cmd.add_argument("--taker-fee-bps", type=float, default=4.0)
    optuna_cmd.add_argument("--slippage-bps", type=float, default=1.0)
    optuna_cmd.add_argument("--max-leverage", type=float, default=2.0)
    optuna_cmd.add_argument("--max-gross-exposure", type=float, default=1.5)
    optuna_cmd.add_argument("--target-annual-volatility", type=float, default=0.12)
    optuna_cmd.add_argument("--max-drawdown-limit", type=float, default=0.02)
    optuna_cmd.add_argument("--cooldown-after-drawdown-bars", type=int, default=48)
    optuna_cmd.add_argument("--rebalance-smoothing", type=float, default=0.35)
    optuna_cmd.add_argument("--min-trade-threshold", type=float, default=0.03)
    optuna_cmd.add_argument("--trend-filter-span", type=int, default=200)
    optuna_cmd.add_argument("--high-volatility-cutoff", type=float, default=0.55)
    optuna_cmd.add_argument("--atr-stop-window", type=int, default=24)
    optuna_cmd.add_argument("--atr-stop-multiplier", type=float, default=2.4)
    optuna_cmd.add_argument("--multifactor-supertrend-weight", type=float, default=0.30)
    optuna_cmd.add_argument("--multifactor-rsi-weight", type=float, default=0.20)
    optuna_cmd.add_argument("--multifactor-macd-weight", type=float, default=0.30)
    optuna_cmd.add_argument("--multifactor-bollinger-weight", type=float, default=0.20)
    optuna_cmd.add_argument("--multifactor-threshold", type=float, default=0.15)
    optuna_cmd.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    optuna_cmd.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    optuna_cmd.add_argument("--train-days", type=int, default=365)
    optuna_cmd.add_argument("--test-days", type=int, default=90)
    optuna_cmd.add_argument("--trials", type=int, default=24)
    optuna_cmd.add_argument("--seed", type=int, default=42)
    optuna_cmd.add_argument("--refresh-data", action="store_true")

    report = subparsers.add_parser("report", help="Generate a durable research summary report")
    report.add_argument("--symbol", default="BTCUSDT")
    report.add_argument("--symbols", nargs="*", default=None)
    report.add_argument("--interval", default="1h")
    report.add_argument("--lookback-days", type=int, default=1095)
    report.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    report.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    report.add_argument("--refresh-data", action="store_true")

    audit = subparsers.add_parser("audit", help="Generate a delivery audit against the requested requirements")
    audit.add_argument("--symbol", default="BTCUSDT")
    audit.add_argument("--symbols", nargs="*", default=None)
    audit.add_argument("--interval", default="1h")
    audit.add_argument("--lookback-days", type=int, default=1095)
    audit.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    audit.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    audit.add_argument("--refresh-data", action="store_true")

    readiness = subparsers.add_parser("readiness", help="Summarize promotion readiness from saved artifacts")
    readiness.add_argument("--symbol", default="BTCUSDT")
    readiness.add_argument("--symbols", nargs="*", default=None)
    readiness.add_argument("--interval", default="1h")
    readiness.add_argument("--lookback-days", type=int, default=1095)
    readiness.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    readiness.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))

    provenance = subparsers.add_parser("provenance", help="Scan local cache metadata for promotion-eligible data provenance")
    provenance.add_argument("--symbol", default="BTCUSDT")
    provenance.add_argument("--symbols", nargs="*", default=None)
    provenance.add_argument("--interval", default="1h")
    provenance.add_argument("--lookback-days", type=int, default=1095)
    provenance.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    provenance.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))

    ablation = subparsers.add_parser("ablation", help="Generate an experimental factor ablation report")
    ablation.add_argument("--symbol", default="BTCUSDT")
    ablation.add_argument("--symbols", nargs="*", default=None)
    ablation.add_argument("--interval", default="1h")
    ablation.add_argument("--lookback-days", type=int, default=1095)
    ablation.add_argument("--strategy-profile", default="experimental", choices=["default", "balanced", "experimental"])
    ablation.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    ablation.add_argument("--refresh-data", action="store_true")

    compare = subparsers.add_parser("compare", help="Generate a default-vs-experimental profile comparison report")
    compare.add_argument("--symbol", default="BTCUSDT")
    compare.add_argument("--symbols", nargs="*", default=None)
    compare.add_argument("--interval", default="1h")
    compare.add_argument("--lookback-days", type=int, default=1095)
    compare.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    compare.add_argument("--refresh-data", action="store_true")

    session = subparsers.add_parser("session", help="Generate UTC hour and day-of-week session diagnostics")
    session.add_argument("--symbol", default="BTCUSDT")
    session.add_argument("--symbols", nargs="*", default=None)
    session.add_argument("--interval", default="1h")
    session.add_argument("--lookback-days", type=int, default=1095)
    session.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    session.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    session.add_argument("--refresh-data", action="store_true")

    session_wfo = subparsers.add_parser("session-wfo", help="Run WFO-safe session entry-filter validation")
    session_wfo.add_argument("--symbol", default="BTCUSDT")
    session_wfo.add_argument("--symbols", nargs="*", default=None)
    session_wfo.add_argument("--interval", default="1h")
    session_wfo.add_argument("--lookback-days", type=int, default=1095)
    session_wfo.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    session_wfo.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    session_wfo.add_argument("--train-days", type=int, default=365)
    session_wfo.add_argument("--test-days", type=int, default=90)
    session_wfo.add_argument("--refresh-data", action="store_true")

    stress = subparsers.add_parser("stress", help="Generate cost, risk, and symbol-removal stress reports")
    stress.add_argument("--symbol", default="BTCUSDT")
    stress.add_argument("--symbols", nargs="*", default=None)
    stress.add_argument("--interval", default="1h")
    stress.add_argument("--lookback-days", type=int, default=1095)
    stress.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    stress.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    stress.add_argument("--refresh-data", action="store_true")

    meta_filter = subparsers.add_parser("meta-filter-wfo", help="Run WFO-safe trade-quality meta-filter validation")
    meta_filter.add_argument("--symbol", default="BTCUSDT")
    meta_filter.add_argument("--symbols", nargs="*", default=None)
    meta_filter.add_argument("--interval", default="1h")
    meta_filter.add_argument("--lookback-days", type=int, default=1095)
    meta_filter.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    meta_filter.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    meta_filter.add_argument("--train-days", type=int, default=365)
    meta_filter.add_argument("--test-days", type=int, default=90)
    meta_filter.add_argument("--max-disabled-buckets", type=int, default=8)
    meta_filter.add_argument("--min-observations", type=int, default=30)
    meta_filter.add_argument("--candidate-max-disabled-buckets", nargs="*", type=int, default=[2, 4, 8])
    meta_filter.add_argument("--candidate-min-observations", nargs="*", type=int, default=[30, 60, 120])
    meta_filter.add_argument("--refresh-data", action="store_true")

    quality_gate = subparsers.add_parser("quality-gate-wfo", help="Run fixed low-quality entry gate walk-forward validation")
    quality_gate.add_argument("--symbol", default="BTCUSDT")
    quality_gate.add_argument("--symbols", nargs="*", default=None)
    quality_gate.add_argument("--interval", default="1h")
    quality_gate.add_argument("--lookback-days", type=int, default=1095)
    quality_gate.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    quality_gate.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    quality_gate.add_argument("--train-days", type=int, default=365)
    quality_gate.add_argument("--test-days", type=int, default=90)
    quality_gate.add_argument("--refresh-data", action="store_true")

    regime_exposure = subparsers.add_parser("regime-exposure-wfo", help="Run WFO-safe regime exposure validation")
    regime_exposure.add_argument("--symbol", default="BTCUSDT")
    regime_exposure.add_argument("--symbols", nargs="*", default=None)
    regime_exposure.add_argument("--interval", default="1h")
    regime_exposure.add_argument("--lookback-days", type=int, default=1095)
    regime_exposure.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    regime_exposure.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    regime_exposure.add_argument("--train-days", type=int, default=365)
    regime_exposure.add_argument("--test-days", type=int, default=90)
    regime_exposure.add_argument("--candidate-high-volatility-weight", nargs="*", type=float, default=[1.0, 0.75, 0.50])
    regime_exposure.add_argument("--candidate-crowded-carry-weight", nargs="*", type=float, default=[1.0, 0.75, 0.50])
    regime_exposure.add_argument("--refresh-data", action="store_true")

    correlation_wfo = subparsers.add_parser("correlation-wfo", help="Run WFO-safe correlation exposure-cap validation")
    correlation_wfo.add_argument("--symbol", default="BTCUSDT")
    correlation_wfo.add_argument("--symbols", nargs="*", default=None)
    correlation_wfo.add_argument("--interval", default="1h")
    correlation_wfo.add_argument("--lookback-days", type=int, default=1095)
    correlation_wfo.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    correlation_wfo.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    correlation_wfo.add_argument("--train-days", type=int, default=365)
    correlation_wfo.add_argument("--test-days", type=int, default=90)
    correlation_wfo.add_argument("--candidate-max-correlated-gross-exposure", nargs="*", type=float, default=[1.5, 0.9])
    correlation_wfo.add_argument("--candidate-correlation-threshold", nargs="*", type=float, default=[0.65])
    correlation_wfo.add_argument("--refresh-data", action="store_true")

    mine_patterns = subparsers.add_parser("mine-patterns", help="Mine K-line, volume, and taker-flow pattern candidates")
    mine_patterns.add_argument("--symbol", default="BTCUSDT")
    mine_patterns.add_argument("--symbols", nargs="*", default=None)
    mine_patterns.add_argument("--interval", default="1h")
    mine_patterns.add_argument("--lookback-days", type=int, default=1095)
    mine_patterns.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    mine_patterns.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    mine_patterns.add_argument("--horizons", nargs="*", type=int, default=[1, 4, 12, 24])
    mine_patterns.add_argument("--min-observations", type=int, default=80)
    mine_patterns.add_argument("--refresh-data", action="store_true")

    pattern_wfo = subparsers.add_parser("pattern-wfo", help="Run WFO-safe K-line/volume pattern validation")
    pattern_wfo.add_argument("--symbol", default="BTCUSDT")
    pattern_wfo.add_argument("--symbols", nargs="*", default=None)
    pattern_wfo.add_argument("--interval", default="1h")
    pattern_wfo.add_argument("--lookback-days", type=int, default=1095)
    pattern_wfo.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    pattern_wfo.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    pattern_wfo.add_argument("--train-days", type=int, default=365)
    pattern_wfo.add_argument("--test-days", type=int, default=90)
    pattern_wfo.add_argument("--horizons", nargs="*", type=int, default=[1, 4, 12, 24])
    pattern_wfo.add_argument("--min-observations", type=int, default=80)
    pattern_wfo.add_argument("--top-n", type=int, default=5)
    pattern_wfo.add_argument("--refresh-data", action="store_true")

    pattern_stability = subparsers.add_parser("pattern-stability", help="Summarize repeated K-line/volume WFO candidates")
    pattern_stability.add_argument("--symbol", default="BTCUSDT")
    pattern_stability.add_argument("--symbols", nargs="*", default=None)
    pattern_stability.add_argument("--interval", default="1h")
    pattern_stability.add_argument("--lookback-days", type=int, default=1095)
    pattern_stability.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    pattern_stability.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    pattern_stability.add_argument("--train-days", type=int, default=365)
    pattern_stability.add_argument("--test-days", type=int, default=90)
    pattern_stability.add_argument("--horizons", nargs="*", type=int, default=[1, 4, 12, 24])
    pattern_stability.add_argument("--min-observations", type=int, default=80)
    pattern_stability.add_argument("--top-n", type=int, default=5)
    pattern_stability.add_argument("--refresh-data", action="store_true")

    kline_factor_wfo = subparsers.add_parser("kline-pattern-factor-wfo", help="Run WFO-safe validation for the K-line volume pattern factor weight")
    kline_factor_wfo.add_argument("--symbol", default="BTCUSDT")
    kline_factor_wfo.add_argument("--symbols", nargs="*", default=None)
    kline_factor_wfo.add_argument("--interval", default="1h")
    kline_factor_wfo.add_argument("--lookback-days", type=int, default=1095)
    kline_factor_wfo.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    kline_factor_wfo.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    kline_factor_wfo.add_argument("--train-days", type=int, default=365)
    kline_factor_wfo.add_argument("--test-days", type=int, default=90)
    kline_factor_wfo.add_argument("--candidate-weights", nargs="*", type=float, default=[0.0, 0.05, 0.10, 0.20])
    kline_factor_wfo.add_argument("--refresh-data", action="store_true")

    kline_factor_stress = subparsers.add_parser(
        "kline-pattern-factor-stress",
        help="Stress-test a candidate non-zero K-line volume pattern factor weight against the zero-weight baseline",
    )
    kline_factor_stress.add_argument("--symbol", default="BTCUSDT")
    kline_factor_stress.add_argument("--symbols", nargs="*", default=None)
    kline_factor_stress.add_argument("--interval", default="1h")
    kline_factor_stress.add_argument("--lookback-days", type=int, default=1095)
    kline_factor_stress.add_argument("--strategy-profile", default="default", choices=["default", "balanced", "experimental"])
    kline_factor_stress.add_argument("--experimental-factors", nargs="*", default=list(DEFAULT_EXPERIMENTAL_FACTORS))
    kline_factor_stress.add_argument("--selected-weight", type=float, default=0.10)
    kline_factor_stress.add_argument("--refresh-data", action="store_true")
    return parser


def run_backtest(args: argparse.Namespace) -> int:
    defaults = BacktestConfig()
    config = BacktestConfig(
        symbol=args.symbol,
        symbols=tuple(args.symbols) if args.symbols else defaults.symbols,
        interval=args.interval,
        lookback_days=args.lookback_days,
        initial_capital=args.initial_capital,
        fee_bps=args.fee_bps,
        maker_fee_bps=args.maker_fee_bps,
        taker_fee_bps=args.taker_fee_bps,
        slippage_bps=args.slippage_bps,
        max_leverage=args.max_leverage,
        max_gross_exposure=args.max_gross_exposure,
        max_correlated_gross_exposure=getattr(args, "max_correlated_gross_exposure", defaults.max_correlated_gross_exposure),
        correlation_cap_threshold=getattr(args, "correlation_cap_threshold", defaults.correlation_cap_threshold),
        correlation_cap_window=getattr(args, "correlation_cap_window", defaults.correlation_cap_window),
        target_annual_volatility=args.target_annual_volatility,
        max_drawdown_limit=args.max_drawdown_limit,
        cooldown_after_drawdown_bars=args.cooldown_after_drawdown_bars,
        rebalance_smoothing=args.rebalance_smoothing,
        min_trade_threshold=args.min_trade_threshold,
        trend_filter_span=args.trend_filter_span,
        high_volatility_cutoff=args.high_volatility_cutoff,
        atr_stop_window=getattr(args, "atr_stop_window", defaults.atr_stop_window),
        atr_stop_multiplier=getattr(args, "atr_stop_multiplier", defaults.atr_stop_multiplier),
        multifactor_supertrend_weight=getattr(args, "multifactor_supertrend_weight", defaults.multifactor_supertrend_weight),
        multifactor_rsi_weight=getattr(args, "multifactor_rsi_weight", defaults.multifactor_rsi_weight),
            multifactor_macd_weight=getattr(args, "multifactor_macd_weight", defaults.multifactor_macd_weight),
            multifactor_bollinger_weight=getattr(args, "multifactor_bollinger_weight", defaults.multifactor_bollinger_weight),
            multifactor_threshold=getattr(args, "multifactor_threshold", defaults.multifactor_threshold),
            min_holding_bars=getattr(args, "min_holding_bars", defaults.min_holding_bars),
            max_turnover_per_bar=getattr(args, "max_turnover_per_bar", defaults.max_turnover_per_bar),
            low_confidence_threshold=getattr(args, "low_confidence_threshold", defaults.low_confidence_threshold),
            low_confidence_scale=getattr(args, "low_confidence_scale", defaults.low_confidence_scale),
            expected_edge_cost_multiplier=getattr(args, "expected_edge_cost_multiplier", defaults.expected_edge_cost_multiplier),
            turnover_penalty=getattr(args, "turnover_penalty", defaults.turnover_penalty),
            loss_streak_limit=getattr(args, "loss_streak_limit", defaults.loss_streak_limit),
            loss_streak_cooldown_bars=getattr(args, "loss_streak_cooldown_bars", defaults.loss_streak_cooldown_bars),
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
    engine = BacktestEngine(config)
    result = engine.run(refresh_data=args.refresh_data)
    result.frame.to_csv(config.results_dir / f"{config.symbol.lower()}_{config.interval}_report.csv")
    metrics_to_frame(result.metrics).to_csv(config.results_dir / f"{config.symbol.lower()}_{config.interval}_metrics.csv", index=False)
    payload = asdict(result.metrics)
    payload["data_source"] = result.data_source
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "backtest":
        return run_backtest(args)
    if args.command == "optimize":
        defaults = BacktestConfig()
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else defaults.symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            initial_capital=args.initial_capital,
            fee_bps=args.fee_bps,
            maker_fee_bps=args.maker_fee_bps,
            taker_fee_bps=args.taker_fee_bps,
            slippage_bps=args.slippage_bps,
            max_leverage=args.max_leverage,
            max_drawdown_limit=args.max_drawdown_limit,
            cooldown_after_drawdown_bars=args.cooldown_after_drawdown_bars,
            min_trade_threshold=args.min_trade_threshold,
            trend_filter_span=args.trend_filter_span,
            atr_stop_window=defaults.atr_stop_window,
            atr_stop_multiplier=defaults.atr_stop_multiplier,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        results = parameter_search(
            config,
            target_vol_values=[0.06, 0.08, 0.10, 0.12],
            max_gross_exposure_values=[0.8, 1.0, 1.2, 1.5],
            max_correlated_gross_exposure_values=args.max_correlated_gross_exposure_values,
            correlation_cap_threshold_values=args.correlation_cap_threshold_values,
            rebalance_smoothing_values=[0.2, 0.35, 0.5],
            high_volatility_cutoff_values=[0.35, 0.45, 0.55],
            fee_bps_values=[2.0, 3.0],
            slippage_bps_values=[1.0, 2.0],
            refresh_data=args.refresh_data,
        )
        top = results.sort_values(["sharpe", "annual_return"], ascending=False).head(20)
        csv_path, json_path, md_path = write_optimization_report(results, config, label="grid")
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path), "top_results": json.loads(top.to_json(orient="records"))}, indent=2))
        return 0
    if args.command == "adaptive":
        defaults = BacktestConfig()
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else defaults.symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            initial_capital=args.initial_capital,
            fee_bps=args.fee_bps,
            maker_fee_bps=args.maker_fee_bps,
            taker_fee_bps=args.taker_fee_bps,
            slippage_bps=args.slippage_bps,
            max_leverage=args.max_leverage,
            max_gross_exposure=args.max_gross_exposure,
            target_annual_volatility=args.target_annual_volatility,
            max_drawdown_limit=args.max_drawdown_limit,
            cooldown_after_drawdown_bars=args.cooldown_after_drawdown_bars,
            rebalance_smoothing=args.rebalance_smoothing,
            min_trade_threshold=args.min_trade_threshold,
            trend_filter_span=args.trend_filter_span,
            high_volatility_cutoff=args.high_volatility_cutoff,
            atr_stop_window=defaults.atr_stop_window,
            atr_stop_multiplier=defaults.atr_stop_multiplier,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        results = adaptive_parameter_search(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            target_vol_values=[0.06, 0.08, 0.10, 0.12],
            max_gross_exposure_values=[0.8, 1.0, 1.2, 1.5],
            max_correlated_gross_exposure_values=args.max_correlated_gross_exposure_values,
            correlation_cap_threshold_values=args.correlation_cap_threshold_values,
            rebalance_smoothing_values=[0.2, 0.35, 0.5],
            high_volatility_cutoff_values=[0.35, 0.45, 0.55],
            fee_bps_values=[2.0, 3.0],
            slippage_bps_values=[1.0, 2.0],
            refresh_data=args.refresh_data,
        )
        results = stable_parameter_filter(results, config)
        csv_path, json_path, md_path = write_optimization_report(results, config, label="adaptive")
        stability_csv, stability_json, stability_md = write_oos_stability_report(results, config, label="adaptive_oos_stability")
        print(
            json.dumps(
                {
                    "csv_report": str(csv_path),
                    "json_report": str(json_path),
                    "markdown_report": str(md_path),
                    "stability_csv": str(stability_csv),
                    "stability_json": str(stability_json),
                    "stability_markdown": str(stability_md),
                    "rows": json.loads(results.to_json(orient="records")),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "optuna":
        defaults = BacktestConfig()
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else defaults.symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            initial_capital=args.initial_capital,
            fee_bps=args.fee_bps,
            maker_fee_bps=args.maker_fee_bps,
            taker_fee_bps=args.taker_fee_bps,
            slippage_bps=args.slippage_bps,
            max_leverage=args.max_leverage,
            max_gross_exposure=args.max_gross_exposure,
            target_annual_volatility=args.target_annual_volatility,
            max_drawdown_limit=args.max_drawdown_limit,
            cooldown_after_drawdown_bars=args.cooldown_after_drawdown_bars,
            rebalance_smoothing=args.rebalance_smoothing,
            min_trade_threshold=args.min_trade_threshold,
            trend_filter_span=args.trend_filter_span,
            high_volatility_cutoff=args.high_volatility_cutoff,
            atr_stop_window=args.atr_stop_window,
            atr_stop_multiplier=args.atr_stop_multiplier,
            multifactor_supertrend_weight=args.multifactor_supertrend_weight,
            multifactor_rsi_weight=args.multifactor_rsi_weight,
            multifactor_macd_weight=args.multifactor_macd_weight,
            multifactor_bollinger_weight=args.multifactor_bollinger_weight,
            multifactor_threshold=args.multifactor_threshold,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        results = optuna_walk_forward_search(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            n_trials=args.trials,
            refresh_data=args.refresh_data,
            seed=args.seed,
        )
        results = stable_parameter_filter(results, config)
        csv_path, json_path, md_path = write_optimization_report(results, config, label="optuna")
        stability_csv, stability_json, stability_md = write_oos_stability_report(results, config, label="optuna_oos_stability")
        print(
            json.dumps(
                {
                    "csv_report": str(csv_path),
                    "json_report": str(json_path),
                    "markdown_report": str(md_path),
                    "stability_csv": str(stability_csv),
                    "stability_json": str(stability_json),
                    "stability_markdown": str(stability_md),
                    "rows": json.loads(results.to_json(orient="records")),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "report":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        json_path, md_path = write_research_summary(config, refresh_data=args.refresh_data)
        print(json.dumps({"json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "audit":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        json_path, md_path = write_delivery_audit(config, refresh_data=args.refresh_data)
        print(json.dumps({"json_audit": str(json_path), "markdown_audit": str(md_path)}, indent=2))
        return 0
    if args.command == "readiness":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_promotion_readiness_report(config)
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "provenance":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_data_provenance_report(config)
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "ablation":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, md_path = write_ablation_report(config, refresh_data=args.refresh_data)
        print(json.dumps({"csv_report": str(csv_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "compare":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile="experimental",
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, md_path = write_profile_comparison_report(config, refresh_data=args.refresh_data)
        print(json.dumps({"csv_report": str(csv_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "session":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_session_performance_report(config, refresh_data=args.refresh_data)
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "session-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_session_filter_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "stress":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_stress_resilience_report(config, refresh_data=args.refresh_data)
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "meta-filter-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_meta_filter_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            max_disabled_buckets=args.max_disabled_buckets,
            min_observations=args.min_observations,
            candidate_max_disabled_buckets=tuple(args.candidate_max_disabled_buckets),
            candidate_min_observations=tuple(args.candidate_min_observations),
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "quality-gate-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_quality_gate_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "regime-exposure-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_regime_exposure_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            candidate_high_volatility_weight=tuple(args.candidate_high_volatility_weight),
            candidate_crowded_carry_weight=tuple(args.candidate_crowded_carry_weight),
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "correlation-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_correlation_cap_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            candidate_max_correlated_gross_exposure=tuple(args.candidate_max_correlated_gross_exposure),
            candidate_correlation_threshold=tuple(args.candidate_correlation_threshold),
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "mine-patterns":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path, png_path = write_kline_volume_pattern_report(
            config,
            horizons=tuple(args.horizons),
            min_observations=args.min_observations,
            refresh_data=args.refresh_data,
        )
        print(
            json.dumps(
                {
                    "csv_report": str(csv_path),
                    "json_report": str(json_path),
                    "markdown_report": str(md_path),
                    "png_report": str(png_path),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "pattern-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path, png_path = write_kline_volume_pattern_wfo_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            horizons=tuple(args.horizons),
            min_observations=args.min_observations,
            top_n=args.top_n,
            refresh_data=args.refresh_data,
        )
        print(
            json.dumps(
                {
                    "csv_report": str(csv_path),
                    "json_report": str(json_path),
                    "markdown_report": str(md_path),
                    "png_report": str(png_path),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "pattern-stability":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_kline_volume_pattern_stability_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            horizons=tuple(args.horizons),
            min_observations=args.min_observations,
            top_n=args.top_n,
            refresh_data=args.refresh_data,
        )
        print(
            json.dumps(
                {
                    "csv_report": str(csv_path),
                    "json_report": str(json_path),
                    "markdown_report": str(md_path),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "kline-pattern-factor-wfo":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_kline_pattern_factor_validation_report(
            config,
            train_days=args.train_days,
            test_days=args.test_days,
            candidate_weights=tuple(args.candidate_weights),
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    if args.command == "kline-pattern-factor-stress":
        config = BacktestConfig(
            symbol=args.symbol,
            symbols=tuple(args.symbols) if args.symbols else BacktestConfig().symbols,
            interval=args.interval,
            lookback_days=args.lookback_days,
            strategy_profile=args.strategy_profile,
            experimental_factors=tuple(args.experimental_factors),
        )
        csv_path, json_path, md_path = write_kline_pattern_factor_stress_report(
            config,
            selected_weight=args.selected_weight,
            refresh_data=args.refresh_data,
        )
        print(json.dumps({"csv_report": str(csv_path), "json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
        return 0
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
