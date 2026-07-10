from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
from threading import Lock
from time import time
from traceback import format_exc
from uuid import uuid4

from flask import Flask, jsonify, render_template, request

from .backtest import BacktestEngine
from .config import BALANCED_PROFILE_OVERRIDES, BacktestConfig, DEFAULT_EXPERIMENTAL_FACTORS
from .optimizer import adaptive_parameter_search, stable_parameter_filter, write_optimization_report
from .reporting import (
    build_ablation_table,
    build_data_provenance_table,
    build_delivery_audit,
    build_profile_comparison_table,
    build_promotion_readiness_table,
    build_research_summary,
)
from .validation import stress_test_parameters, walk_forward_validation


BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="strategy-lab")
JOB_LOCK = Lock()
JOB_STORE: dict[str, dict] = {}
JOB_TTL_SECONDS = 3600


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/defaults")
    def defaults():
        config = BacktestConfig()
        return jsonify(
            {
                "symbol": config.symbol,
                "symbols": list(config.symbols),
                "interval": config.interval,
                "lookback_days": config.lookback_days,
                "start_at": config.start_at,
                "end_at": config.end_at,
                "initial_capital": config.initial_capital,
                "fee_bps": config.fee_bps,
                "maker_fee_bps": config.maker_fee_bps,
                "taker_fee_bps": config.taker_fee_bps,
                "slippage_bps": config.slippage_bps,
                "max_leverage": config.max_leverage,
                "max_gross_exposure": config.max_gross_exposure,
                "target_annual_volatility": config.target_annual_volatility,
                "max_drawdown_limit": config.max_drawdown_limit,
                "cooldown_after_drawdown_bars": config.cooldown_after_drawdown_bars,
                "rebalance_smoothing": config.rebalance_smoothing,
                "min_trade_threshold": config.min_trade_threshold,
                "trend_filter_span": config.trend_filter_span,
                "high_volatility_cutoff": config.high_volatility_cutoff,
                "atr_stop_window": config.atr_stop_window,
                "atr_stop_multiplier": config.atr_stop_multiplier,
                "multifactor_supertrend_weight": config.multifactor_supertrend_weight,
                "multifactor_rsi_weight": config.multifactor_rsi_weight,
                "multifactor_macd_weight": config.multifactor_macd_weight,
                "multifactor_bollinger_weight": config.multifactor_bollinger_weight,
                "multifactor_threshold": config.multifactor_threshold,
                "factor_trend_alignment_weight": config.factor_trend_alignment_weight,
                "factor_volatility_regime_weight": config.factor_volatility_regime_weight,
                "factor_funding_zscore_weight": config.factor_funding_zscore_weight,
                "factor_premium_zscore_weight": config.factor_premium_zscore_weight,
                "factor_open_interest_divergence_weight": config.factor_open_interest_divergence_weight,
                "factor_taker_flow_exhaustion_weight": config.factor_taker_flow_exhaustion_weight,
                "factor_legacy_signal_weight": config.factor_legacy_signal_weight,
                "regime_trend_weight": config.regime_trend_weight,
                "regime_range_weight": config.regime_range_weight,
                "regime_high_volatility_weight": config.regime_high_volatility_weight,
                "regime_crowded_carry_weight": config.regime_crowded_carry_weight,
                "regime_signal_threshold": config.regime_signal_threshold,
                "low_confidence_threshold": config.low_confidence_threshold,
                "low_confidence_scale": config.low_confidence_scale,
                "min_holding_bars": config.min_holding_bars,
                "max_turnover_per_bar": config.max_turnover_per_bar,
                "expected_edge_cost_multiplier": config.expected_edge_cost_multiplier,
                "turnover_penalty": config.turnover_penalty,
                "loss_streak_limit": config.loss_streak_limit,
                "loss_streak_cooldown_bars": config.loss_streak_cooldown_bars,
                "target_annual_return": config.target_annual_return,
                "target_sharpe": config.target_sharpe,
                "target_max_drawdown": config.target_max_drawdown,
                "target_win_rate": config.target_win_rate,
                "strategy_profile": config.strategy_profile,
                "long_only": config.long_only,
                "experimental_factors": list(config.experimental_factors),
                "experimental_factor_options": list(DEFAULT_EXPERIMENTAL_FACTORS),
                "balanced_overrides": BALANCED_PROFILE_OVERRIDES,
            }
        )

    @app.post("/api/backtest")
    def run_backtest():
        payload = request.get_json(force=True)
        config = _config_from_payload(payload)
        refresh_data = bool(payload.get("refresh_data", False))
        result = BacktestEngine(config).run(refresh_data=refresh_data)
        frame = result.frame.reset_index()
        portfolio = (
            frame[["timestamp", "portfolio_strategy_return", "portfolio_equity", "portfolio_turnover", "portfolio_exposure", "portfolio_trading_cost"]]
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
        )
        equity_peak = portfolio["portfolio_equity"].cummax()
        drawdown = portfolio["portfolio_equity"] / equity_peak - 1.0
        symbols = []
        for symbol, group in frame.groupby("symbol", sort=False):
            symbols.append(
                {
                    "symbol": symbol,
                    "long_count": int((group["position"] > 0).sum()),
                    "short_count": int((group["position"] < 0).sum()),
                    "latest_signal": float(group["signal"].iloc[-1]),
                    "latest_position": float(group["position"].iloc[-1]),
                }
            )
        factor_snapshot = (
            frame.sort_values("timestamp")
            .groupby("symbol", sort=False)
            .tail(24)[
                [
                    "timestamp",
                    "symbol",
                    "supertrend_score",
                    "rsi_score",
                    "macd_score",
                    "bollinger_score",
                    "composite_score",
                    "trend_alignment_score",
                    "volatility_regime_score",
                    "funding_zscore_score",
                    "premium_zscore_score",
                    "open_interest_divergence_score",
                    "taker_flow_exhaustion_score",
                    "combined_confidence",
                    "regime_label",
                ]
            ]
        )
        trades = _extract_trade_log(frame)
        return jsonify(
            {
                "metrics": _json_safe(asdict(result.metrics)),
                "data_source": result.data_source,
                "portfolio": {
                    "timestamps": portfolio["timestamp"].astype(str).tolist(),
                    "equity": portfolio["portfolio_equity"].round(4).tolist(),
                    "returns": portfolio["portfolio_strategy_return"].round(8).tolist(),
                    "turnover": portfolio["portfolio_turnover"].round(6).tolist(),
                    "exposure": portfolio["portfolio_exposure"].round(6).tolist(),
                    "trading_cost": portfolio["portfolio_trading_cost"].round(8).tolist(),
                    "drawdown": drawdown.round(8).tolist(),
                },
                "symbols": _json_safe(symbols),
                "factor_matrix": _json_safe(factor_snapshot.to_dict(orient="records")),
                "factor_attribution": _json_safe(_factor_attribution(frame)),
                "trades": _json_safe(trades),
            }
        )

    @app.post("/api/validation")
    def run_validation():
        payload = request.get_json(force=True)
        return jsonify(_start_job("validation", payload, _run_validation_job)), 202

    @app.get("/api/validation/<job_id>")
    def validation_status(job_id: str):
        return jsonify(_job_response(job_id, "validation"))

    @app.get("/api/validation-latest")
    def validation_latest():
        symbol = str(request.args.get("symbol", "BTCUSDT"))
        interval = str(request.args.get("interval", "1h"))
        return jsonify(_latest_job_artifact("validation", symbol, interval))

    @app.post("/api/validation-latest-match")
    def validation_latest_match():
        payload = request.get_json(force=True)
        return jsonify(_latest_job_artifact_for_payload("validation", payload))

    @app.post("/api/optimize")
    def run_optimization():
        payload = request.get_json(force=True)
        return jsonify(_start_job("optimization", payload, _run_optimization_job)), 202

    @app.get("/api/optimize/<job_id>")
    def optimization_status(job_id: str):
        return jsonify(_job_response(job_id, "optimization"))

    @app.get("/api/optimize-latest")
    def optimization_latest():
        symbol = str(request.args.get("symbol", "BTCUSDT"))
        interval = str(request.args.get("interval", "1h"))
        return jsonify(_latest_job_artifact("optimization", symbol, interval))

    @app.post("/api/optimize-latest-match")
    def optimization_latest_match():
        payload = request.get_json(force=True)
        return jsonify(_latest_job_artifact_for_payload("optimization", payload))

    @app.post("/api/compare-profiles")
    def compare_profiles():
        payload = request.get_json(force=True)
        refresh_data = bool(payload.get("refresh_data", False))
        base_config = _config_from_payload(payload)
        comparison = build_profile_comparison_table(base_config, refresh_data=refresh_data)
        rows = comparison.copy()
        rows["experimental_factors"] = rows["experimental_factors"].fillna("").map(lambda value: value.split(",") if value else [])
        return jsonify({"profiles": rows.to_dict(orient="records")})

    @app.post("/api/research-summary")
    def research_summary():
        payload = request.get_json(force=True)
        refresh_data = bool(payload.get("refresh_data", False))
        config = _config_from_payload(payload)
        summary = build_research_summary(config, refresh_data=refresh_data)
        return jsonify(asdict(summary))

    @app.post("/api/ablation")
    def ablation():
        payload = request.get_json(force=True)
        refresh_data = bool(payload.get("refresh_data", False))
        base_config = _config_from_payload(payload)
        ablation = build_ablation_table(base_config, refresh_data=refresh_data)
        rows = ablation.copy()
        rows["experimental_factors"] = rows["experimental_factors"].fillna("").map(lambda value: value.split(",") if value else [])
        return jsonify({"rows": rows.to_dict(orient="records")})

    @app.get("/api/artifacts")
    def artifacts():
        results_dir = Path("data/results")
        items = []
        if results_dir.exists():
            for path in sorted(results_dir.glob("*")):
                if path.is_file():
                    items.append(
                        {
                            "name": path.name,
                            "path": str(path),
                            "size_bytes": path.stat().st_size,
                        }
                    )
        return jsonify({"artifacts": items})

    @app.post("/api/delivery-audit")
    def delivery_audit():
        payload = request.get_json(force=True)
        refresh_data = bool(payload.get("refresh_data", False))
        config = _config_from_payload(payload)
        audit = build_delivery_audit(config, refresh_data=refresh_data)
        return jsonify({"audit": [asdict(item) for item in audit]})

    @app.post("/api/promotion-readiness")
    def promotion_readiness():
        payload = request.get_json(force=True)
        config = _config_from_payload(payload)
        readiness = build_promotion_readiness_table(config)
        return jsonify({"readiness": readiness.to_dict(orient="records")})

    @app.post("/api/data-provenance")
    def data_provenance():
        payload = request.get_json(force=True)
        config = _config_from_payload(payload)
        provenance = build_data_provenance_table(config)
        return jsonify({"provenance": provenance.to_dict(orient="records")})

    return app


def _run_validation_job(payload: dict) -> dict:
    config = _config_from_payload(payload)
    refresh_data = bool(payload.get("refresh_data", False))
    walk_forward = walk_forward_validation(config, windows=[365, 730, config.lookback_days], refresh_data=refresh_data)
    stress = stress_test_parameters(
        config,
        fee_bps_values=[2.0, 3.0, 5.0],
        slippage_bps_values=[1.0, 2.0],
        target_vol_values=[0.06, 0.10, 0.12],
        refresh_data=False,
    )
    best_stress = stress.sort_values(["sharpe", "annual_return"], ascending=False).head(1).to_dict(orient="records")
    return {
        "walk_forward": walk_forward.to_dict(orient="records"),
        "stress": stress.to_dict(orient="records"),
        "best_stress": best_stress,
    }


def _run_optimization_job(payload: dict) -> dict:
    config = _config_from_payload(payload)
    refresh_data = bool(payload.get("refresh_data", False))
    train_days = int(payload.get("train_days", 365 if config.lookback_days >= 455 else max(5, config.lookback_days // 2)))
    test_days = int(payload.get("test_days", 90 if config.lookback_days >= 455 else max(3, config.lookback_days // 4)))
    results = adaptive_parameter_search(
        config,
        train_days=train_days,
        test_days=test_days,
        target_vol_values=[0.06, 0.10, 0.12],
        max_gross_exposure_values=[0.8, 1.2],
        max_correlated_gross_exposure_values=[config.max_correlated_gross_exposure],
        correlation_cap_threshold_values=[config.correlation_cap_threshold],
        rebalance_smoothing_values=[0.2, 0.35],
        high_volatility_cutoff_values=[0.35, 0.55],
        fee_bps_values=[config.fee_bps],
        slippage_bps_values=[config.slippage_bps],
        refresh_data=refresh_data,
    )
    results = stable_parameter_filter(results, config)
    csv_path, json_path, md_path = write_optimization_report(results, config, label="web_wfo")
    sortable = [col for col in ("test_sharpe", "test_annual_return") if col in results]
    top = results.sort_values(sortable, ascending=False).head(15) if sortable else results.head(15)
    return {
        "protocol": {"train_days": train_days, "test_days": test_days},
        "artifact_paths": {"csv": str(csv_path), "json": str(json_path), "markdown": str(md_path)},
        "wfo_results": top.to_dict(orient="records"),
    }


def _start_job(job_type: str, payload: dict, runner) -> dict:
    _prune_jobs()
    job_id = uuid4().hex[:12]
    submitted_at = time()
    artifact_path, _ = _job_artifact_paths(job_type, payload, submitted_at)
    future = JOB_EXECUTOR.submit(runner, payload)
    with JOB_LOCK:
        JOB_STORE[job_id] = {
            "job_id": job_id,
            "job_type": job_type,
            "submitted_at": submitted_at,
            "payload": payload,
            "artifact_path": str(artifact_path),
            "future": future,
        }
    future.add_done_callback(lambda done_future, jid=job_id: _persist_job_completion(jid, done_future))
    return _job_snapshot(job_id, JOB_STORE[job_id])


def _job_response(job_id: str, expected_type: str) -> dict:
    _prune_jobs()
    with JOB_LOCK:
        job = JOB_STORE.get(job_id)
    if job is None or job.get("job_type") != expected_type:
        return {"job_id": job_id, "status": "missing", "error": "Job not found or expired."}
    return _job_snapshot(job_id, job)


def _job_snapshot(job_id: str, job: dict) -> dict:
    future: Future = job["future"]
    snapshot = {
        "job_id": job_id,
        "job_type": job["job_type"],
        "submitted_at": job["submitted_at"],
    }
    if job.get("artifact_path"):
        snapshot["artifact_path"] = job["artifact_path"]
    if future.cancelled():
        snapshot.update({"status": "cancelled", "error": "Job was cancelled."})
    elif not future.done():
        snapshot["status"] = "running"
    else:
        try:
            snapshot["result"] = future.result()
            snapshot["status"] = "completed"
        except Exception as exc:  # pragma: no cover - defensive status path
            snapshot.update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "traceback": format_exc(limit=8),
                }
            )
    return snapshot


def _prune_jobs() -> None:
    cutoff = time() - JOB_TTL_SECONDS
    with JOB_LOCK:
        expired = [job_id for job_id, job in JOB_STORE.items() if job["submitted_at"] < cutoff]
        for job_id in expired:
            JOB_STORE.pop(job_id, None)


def _persist_job_completion(job_id: str, future: Future) -> None:
    with JOB_LOCK:
        job = JOB_STORE.get(job_id)
    if job is None:
        return

    payload = job.get("payload", {})
    config = _config_from_payload(payload)
    config.ensure_directories()
    artifact_path, latest_path = _job_artifact_paths(job["job_type"], payload, job["submitted_at"])

    artifact = {
        "job_id": job_id,
        "job_type": job["job_type"],
        "submitted_at": job["submitted_at"],
        "payload": payload,
    }
    try:
        artifact["result"] = future.result()
        artifact["status"] = "completed"
    except Exception as exc:  # pragma: no cover - defensive persistence path
        artifact["status"] = "failed"
        artifact["error"] = str(exc)
        artifact["traceback"] = format_exc(limit=8)

    artifact_text = json.dumps(artifact, indent=2)
    artifact_path.write_text(artifact_text, encoding="utf-8")
    latest_path.write_text(artifact_text, encoding="utf-8")

    with JOB_LOCK:
        if job_id in JOB_STORE:
            JOB_STORE[job_id]["artifact_path"] = str(artifact_path)


def _latest_job_artifact(job_type: str, symbol: str, interval: str) -> dict:
    with JOB_LOCK:
        candidates = [
            job for job in JOB_STORE.values()
            if job.get("job_type") == job_type
            and str(job.get("payload", {}).get("symbol", "")).upper() == symbol.upper()
            and str(job.get("payload", {}).get("interval", "1h")) == interval
        ]
    if candidates:
        latest_job = max(candidates, key=lambda job: job["submitted_at"])
        snapshot = _job_snapshot(latest_job["job_id"], latest_job)
        if snapshot.get("status") == "completed" and snapshot.get("artifact_path"):
            return snapshot

    config = BacktestConfig(symbol=symbol, interval=interval)
    latest_path = config.results_dir / f"web_{job_type}_{symbol.lower()}_{interval}_latest.json"
    if not latest_path.exists():
        return {"status": "missing", "job_type": job_type, "symbol": symbol, "interval": interval}
    artifact = json.loads(latest_path.read_text(encoding="utf-8"))
    artifact["artifact_path"] = str(latest_path)
    return artifact


def _latest_job_artifact_for_payload(job_type: str, payload: dict) -> dict:
    config = _config_from_payload(payload)
    target_signature = _payload_signature(payload)

    with JOB_LOCK:
        candidates = [
            job for job in JOB_STORE.values()
            if job.get("job_type") == job_type
            and _payload_signature(job.get("payload", {})) == target_signature
        ]
    if candidates:
        latest_job = max(candidates, key=lambda job: job["submitted_at"])
        snapshot = _job_snapshot(latest_job["job_id"], latest_job)
        if snapshot.get("status") == "completed":
            snapshot["signature_match"] = True
            return snapshot

    latest = _latest_job_artifact(job_type, config.symbol, config.interval)
    if latest.get("status") != "completed":
        latest["signature_match"] = False
        return latest

    latest_payload = latest.get("payload", {})
    if _payload_signature(latest_payload) != target_signature:
        return {
            "status": "missing",
            "job_type": job_type,
            "symbol": config.symbol,
            "interval": config.interval,
            "signature_match": False,
        }
    latest["signature_match"] = True
    return latest


def _payload_signature(payload: dict) -> dict:
    config = _config_from_payload(payload)
    return {
        "symbol": config.symbol,
        "symbols": list(config.symbols),
        "interval": config.interval,
        "lookback_days": config.lookback_days,
        "initial_capital": config.initial_capital,
        "fee_bps": config.fee_bps,
        "maker_fee_bps": config.maker_fee_bps,
        "taker_fee_bps": config.taker_fee_bps,
        "slippage_bps": config.slippage_bps,
        "max_leverage": config.max_leverage,
        "max_gross_exposure": config.max_gross_exposure,
        "target_annual_volatility": config.target_annual_volatility,
        "max_drawdown_limit": config.max_drawdown_limit,
        "cooldown_after_drawdown_bars": config.cooldown_after_drawdown_bars,
        "rebalance_smoothing": config.rebalance_smoothing,
        "min_trade_threshold": config.min_trade_threshold,
        "trend_filter_span": config.trend_filter_span,
        "high_volatility_cutoff": config.high_volatility_cutoff,
        "atr_stop_window": config.atr_stop_window,
        "atr_stop_multiplier": config.atr_stop_multiplier,
        "multifactor_supertrend_weight": config.multifactor_supertrend_weight,
        "multifactor_rsi_weight": config.multifactor_rsi_weight,
        "multifactor_macd_weight": config.multifactor_macd_weight,
        "multifactor_bollinger_weight": config.multifactor_bollinger_weight,
        "multifactor_threshold": config.multifactor_threshold,
        "strategy_profile": config.strategy_profile,
        "experimental_factors": list(config.normalized_experimental_factors()),
    }


def _job_artifact_paths(job_type: str, payload: dict, submitted_at: float) -> tuple[Path, Path]:
    config = _config_from_payload(payload)
    timestamp = int(submitted_at)
    artifact_path = config.results_dir / f"web_{job_type}_{config.symbol.lower()}_{config.interval}_{timestamp}.json"
    latest_path = config.results_dir / f"web_{job_type}_{config.symbol.lower()}_{config.interval}_latest.json"
    return artifact_path, latest_path


def _config_from_payload(payload: dict) -> BacktestConfig:
    defaults = BacktestConfig()
    symbols = payload.get("symbols") or defaults.symbols
    return BacktestConfig(
        symbol=payload.get("symbol", defaults.symbol),
        symbols=tuple(symbols),
        interval=payload.get("interval", defaults.interval),
        lookback_days=int(payload.get("lookback_days", defaults.lookback_days)),
        start_at=payload.get("start_at", defaults.start_at),
        end_at=payload.get("end_at", defaults.end_at),
        initial_capital=float(payload.get("initial_capital", defaults.initial_capital)),
        fee_bps=float(payload.get("fee_bps", defaults.fee_bps)),
        maker_fee_bps=float(payload.get("maker_fee_bps", defaults.maker_fee_bps)),
        taker_fee_bps=float(payload.get("taker_fee_bps", defaults.taker_fee_bps)),
        slippage_bps=float(payload.get("slippage_bps", defaults.slippage_bps)),
        max_leverage=float(payload.get("max_leverage", defaults.max_leverage)),
        max_gross_exposure=float(payload.get("max_gross_exposure", defaults.max_gross_exposure)),
        max_correlated_gross_exposure=float(payload.get("max_correlated_gross_exposure", defaults.max_correlated_gross_exposure)),
        correlation_cap_threshold=float(payload.get("correlation_cap_threshold", defaults.correlation_cap_threshold)),
        correlation_cap_window=int(payload.get("correlation_cap_window", defaults.correlation_cap_window)),
        target_annual_volatility=float(payload.get("target_annual_volatility", defaults.target_annual_volatility)),
        max_drawdown_limit=float(payload.get("max_drawdown_limit", defaults.max_drawdown_limit)),
        cooldown_after_drawdown_bars=int(payload.get("cooldown_after_drawdown_bars", defaults.cooldown_after_drawdown_bars)),
        rebalance_smoothing=float(payload.get("rebalance_smoothing", defaults.rebalance_smoothing)),
        min_trade_threshold=float(payload.get("min_trade_threshold", defaults.min_trade_threshold)),
        trend_filter_span=int(payload.get("trend_filter_span", defaults.trend_filter_span)),
        high_volatility_cutoff=float(payload.get("high_volatility_cutoff", defaults.high_volatility_cutoff)),
        atr_stop_window=int(payload.get("atr_stop_window", defaults.atr_stop_window)),
        atr_stop_multiplier=float(payload.get("atr_stop_multiplier", defaults.atr_stop_multiplier)),
        multifactor_supertrend_weight=float(payload.get("multifactor_supertrend_weight", defaults.multifactor_supertrend_weight)),
        multifactor_rsi_weight=float(payload.get("multifactor_rsi_weight", defaults.multifactor_rsi_weight)),
        multifactor_macd_weight=float(payload.get("multifactor_macd_weight", defaults.multifactor_macd_weight)),
        multifactor_bollinger_weight=float(payload.get("multifactor_bollinger_weight", defaults.multifactor_bollinger_weight)),
        multifactor_threshold=float(payload.get("multifactor_threshold", defaults.multifactor_threshold)),
        factor_trend_alignment_weight=float(payload.get("factor_trend_alignment_weight", defaults.factor_trend_alignment_weight)),
        factor_volatility_regime_weight=float(payload.get("factor_volatility_regime_weight", defaults.factor_volatility_regime_weight)),
        factor_funding_zscore_weight=float(payload.get("factor_funding_zscore_weight", defaults.factor_funding_zscore_weight)),
        factor_premium_zscore_weight=float(payload.get("factor_premium_zscore_weight", defaults.factor_premium_zscore_weight)),
        factor_open_interest_divergence_weight=float(payload.get("factor_open_interest_divergence_weight", defaults.factor_open_interest_divergence_weight)),
        factor_taker_flow_exhaustion_weight=float(payload.get("factor_taker_flow_exhaustion_weight", defaults.factor_taker_flow_exhaustion_weight)),
        factor_legacy_signal_weight=float(payload.get("factor_legacy_signal_weight", defaults.factor_legacy_signal_weight)),
        regime_trend_weight=float(payload.get("regime_trend_weight", defaults.regime_trend_weight)),
        regime_range_weight=float(payload.get("regime_range_weight", defaults.regime_range_weight)),
        regime_high_volatility_weight=float(payload.get("regime_high_volatility_weight", defaults.regime_high_volatility_weight)),
        regime_crowded_carry_weight=float(payload.get("regime_crowded_carry_weight", defaults.regime_crowded_carry_weight)),
        regime_signal_threshold=float(payload.get("regime_signal_threshold", defaults.regime_signal_threshold)),
        low_confidence_threshold=float(payload.get("low_confidence_threshold", defaults.low_confidence_threshold)),
        low_confidence_scale=float(payload.get("low_confidence_scale", defaults.low_confidence_scale)),
        min_holding_bars=int(payload.get("min_holding_bars", defaults.min_holding_bars)),
        max_turnover_per_bar=float(payload.get("max_turnover_per_bar", defaults.max_turnover_per_bar)),
        expected_edge_cost_multiplier=float(payload.get("expected_edge_cost_multiplier", defaults.expected_edge_cost_multiplier)),
        turnover_penalty=float(payload.get("turnover_penalty", defaults.turnover_penalty)),
        loss_streak_limit=int(payload.get("loss_streak_limit", defaults.loss_streak_limit)),
        loss_streak_cooldown_bars=int(payload.get("loss_streak_cooldown_bars", defaults.loss_streak_cooldown_bars)),
        target_annual_return=float(payload.get("target_annual_return", defaults.target_annual_return)),
        target_sharpe=float(payload.get("target_sharpe", defaults.target_sharpe)),
        target_max_drawdown=float(payload.get("target_max_drawdown", defaults.target_max_drawdown)),
        target_win_rate=float(payload.get("target_win_rate", defaults.target_win_rate)),
        strategy_profile=str(payload.get("strategy_profile", defaults.strategy_profile)),
        long_only=bool(payload.get("long_only", defaults.long_only)),
        experimental_factors=tuple(payload.get("experimental_factors", DEFAULT_EXPERIMENTAL_FACTORS)),
    )


def _extract_trade_log(frame):
    trades = []
    for symbol, group in frame.sort_values(["symbol", "timestamp"]).groupby("symbol", sort=False):
        previous = 0.0
        entry_timestamp = None
        entry_price = None
        for row in group.itertuples(index=False):
            position = float(row.position)
            if abs(previous) < 1e-12 and abs(position) > 1e-12:
                entry_timestamp = str(row.timestamp)
                entry_price = float(row.close)
            elif (
                abs(previous) > 1e-12
                and (abs(position) < 1e-12 or previous * position < 0.0)
                and entry_timestamp is not None
                and entry_price is not None
            ):
                side = "long" if previous > 0 else "short"
                exit_price = float(row.close)
                pnl_pct = ((exit_price / entry_price) - 1.0) * (1.0 if previous > 0 else -1.0)
                trades.append(
                    {
                        "symbol": symbol,
                        "side": side,
                        "entry_timestamp": entry_timestamp,
                        "exit_timestamp": str(row.timestamp),
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "pnl_pct": pnl_pct,
                        "exit_reason": _infer_exit_reason(row, previous, position),
                    }
                )
                entry_timestamp = str(row.timestamp) if abs(position) > 1e-12 else None
                entry_price = exit_price if abs(position) > 1e-12 else None
            previous = position
    return trades[-200:]


def _infer_exit_reason(row, previous_position: float, current_position: float) -> str:
    if previous_position * current_position < 0.0:
        return "signal_reversal"

    portfolio_guard = float(getattr(row, "portfolio_guard", 1.0))
    if portfolio_guard <= 1e-12:
        drawdown_guard = float(getattr(row, "drawdown_guard", 1.0))
        loss_streak_guard = float(getattr(row, "loss_streak_guard", 1.0))
        if drawdown_guard <= 1e-12:
            return "drawdown_guard"
        if loss_streak_guard <= 1e-12:
            return "loss_streak_cooldown"
        return "portfolio_guard"

    pre_atr_position = float(getattr(row, "pre_atr_position", 0.0))
    atr_position = float(getattr(row, "atr_position", current_position))
    if abs(pre_atr_position) > 1e-12 and abs(atr_position) < 1e-12:
        return "atr_trailing_stop"

    regime_filter = float(getattr(row, "regime_filter", 1.0))
    if abs(regime_filter) <= 1e-12:
        return "regime_filter_exit"

    signal = float(getattr(row, "signal", 0.0))
    if previous_position * signal < 0.0:
        return "signal_reversal"

    return "signal_or_trade_quality_exit"


def _factor_attribution(frame):
    factor_cols = [
        "trend_alignment_score",
        "volatility_regime_score",
        "funding_zscore_score",
        "premium_zscore_score",
        "open_interest_divergence_score",
        "taker_flow_exhaustion_score",
        "legacy_signal",
    ]
    rows = []
    for factor in factor_cols:
        if factor not in frame:
            continue
        contributions = []
        hit_rates = []
        drawdown_contributions = []
        turnover_pressures = []
        turnover_correlations = []
        for _, group in frame.groupby("symbol", sort=False):
            signal = group[factor].astype(float).fillna(0.0)
            factor_return = signal.shift(1).fillna(0.0) * group["asset_return"].astype(float).fillna(0.0)
            active = signal.abs() > 1e-9
            turnover = group["turnover"].astype(float).fillna(0.0) if "turnover" in group else signal.diff().abs().fillna(signal.abs())
            equity = group["portfolio_equity"].astype(float) if "portfolio_equity" in group else (1.0 + group["asset_return"].astype(float).fillna(0.0)).cumprod()
            drawdown = equity / equity.cummax() - 1.0
            drawdown_bars = drawdown < -1e-9

            contributions.append(_safe_mean(factor_return))
            hit_rates.append(_safe_mean((factor_return[active] > 0.0).astype(float)) if active.any() else 0.0)
            drawdown_contributions.append(_safe_mean(factor_return[drawdown_bars]) if drawdown_bars.any() else 0.0)
            turnover_pressures.append(_safe_mean(signal.diff().abs().fillna(signal.abs())))
            turnover_correlations.append(_safe_corr(signal.diff().abs().fillna(signal.abs()), turnover))
        rows.append(
            {
                "factor": factor.replace("_score", ""),
                "mean_contribution": float(sum(contributions) / max(len(contributions), 1)),
                "hit_rate": float(sum(hit_rates) / max(len(hit_rates), 1)),
                "drawdown_contribution": float(sum(drawdown_contributions) / max(len(drawdown_contributions), 1)),
                "turnover_pressure": float(sum(turnover_pressures) / max(len(turnover_pressures), 1)),
                "turnover_correlation": float(sum(turnover_correlations) / max(len(turnover_correlations), 1)),
                "active_share": float((frame[factor].abs() > 1e-9).mean()),
            }
        )
    return rows


def _safe_mean(series) -> float:
    value = float(series.mean()) if len(series) else 0.0
    return value if math.isfinite(value) else 0.0


def _safe_corr(left, right) -> float:
    if len(left) < 2 or len(right) < 2:
        return 0.0
    if float(left.std(ddof=0)) <= 0.0 or float(right.std(ddof=0)) <= 0.0:
        return 0.0
    value = float(left.corr(right))
    return value if math.isfinite(value) else 0.0


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


app = create_app()


def main() -> None:
    app.run(host="127.0.0.1", port=5050, debug=False)


if __name__ == "__main__":
    main()
