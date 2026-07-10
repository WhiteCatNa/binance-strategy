import time
from pathlib import Path

import pandas as pd

from binance_futures_strategy.backtest import BacktestEngine
from binance_futures_strategy.config import BacktestConfig
from binance_futures_strategy import webapp
from binance_futures_strategy.webapp import _extract_trade_log, create_app


def test_webapp_endpoints_return_success() -> None:
    app = create_app()
    client = app.test_client()

    defaults = client.get("/api/defaults")
    assert defaults.status_code == 200
    defaults_payload = defaults.get_json()
    assert "experimental_factor_options" in defaults_payload

    backtest = client.post(
        "/api/backtest",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert backtest.status_code == 200
    payload = backtest.get_json()
    assert "metrics" in payload
    assert "portfolio" in payload
    assert "drawdown" in payload["portfolio"]
    assert "trading_cost" in payload["portfolio"]
    assert "factor_matrix" in payload
    assert "trades" in payload
    assert "factor_attribution" in payload
    assert payload["factor_attribution"]
    attribution_row = payload["factor_attribution"][0]
    assert {
        "mean_contribution",
        "hit_rate",
        "drawdown_contribution",
        "turnover_pressure",
        "turnover_correlation",
    }.issubset(attribution_row)

    validation = client.post(
        "/api/validation",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert validation.status_code == 202
    validation_payload = validation.get_json()
    assert validation_payload["status"] in {"running", "completed"}
    validation_status = client.get(f"/api/validation/{validation_payload['job_id']}")
    assert validation_status.status_code == 200
    assert validation_status.get_json()["status"] in {"running", "completed"}

    optimization = client.post(
        "/api/optimize",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert optimization.status_code == 202
    optimization_payload = optimization.get_json()
    assert optimization_payload["status"] in {"running", "completed"}
    optimization_status = client.get(f"/api/optimize/{optimization_payload['job_id']}")
    assert optimization_status.status_code == 200
    assert optimization_status.get_json()["status"] in {"running", "completed"}

    comparison = client.post(
        "/api/compare-profiles",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert comparison.status_code == 200
    comparison_payload = comparison.get_json()
    assert "profiles" in comparison_payload

    ablation = client.post(
        "/api/ablation",
        json={
            "symbol": "BTCUSDT",
            "symbols": ["BTCUSDT"],
            "lookback_days": 10,
            "refresh_data": False,
            "strategy_profile": "experimental",
            "experimental_factors": ["premium_index_reversion"],
        },
    )
    assert ablation.status_code == 200
    ablation_payload = ablation.get_json()
    assert "rows" in ablation_payload
    assert len(ablation_payload["rows"]) == len(defaults_payload["experimental_factor_options"]) + 2

    summary = client.post(
        "/api/research-summary",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert summary.status_code == 200
    summary_payload = summary.get_json()
    assert "target_met" in summary_payload
    assert "target_gap_rows" in summary_payload
    assert len(summary_payload["target_gap_rows"]) == 4

    artifacts = client.get("/api/artifacts")
    assert artifacts.status_code == 200
    artifacts_payload = artifacts.get_json()
    assert "artifacts" in artifacts_payload

    audit = client.post(
        "/api/delivery-audit",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert audit.status_code == 200
    audit_payload = audit.get_json()
    assert "audit" in audit_payload

    readiness = client.post(
        "/api/promotion-readiness",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert readiness.status_code == 200
    readiness_payload = readiness.get_json()
    assert "readiness" in readiness_payload
    assert readiness_payload["readiness"]

    provenance = client.post(
        "/api/data-provenance",
        json={"symbol": "BTCUSDT", "symbols": ["BTCUSDT"], "lookback_days": 10, "refresh_data": False, "strategy_profile": "default"},
    )
    assert provenance.status_code == 200
    provenance_payload = provenance.get_json()
    assert "provenance" in provenance_payload
    assert provenance_payload["provenance"]


def test_trade_log_reports_dynamic_exit_reasons() -> None:
    frame = pd.DataFrame(
        [
            _trade_row("2024-01-01 00:00", 100.0, 0.0, pre_atr=0.0, atr=0.0, signal=0.0),
            _trade_row("2024-01-01 01:00", 101.0, 1.0, pre_atr=1.0, atr=1.0, signal=1.0),
            _trade_row("2024-01-01 02:00", 99.0, 0.0, pre_atr=1.0, atr=0.0, signal=1.0),
            _trade_row("2024-01-01 03:00", 100.0, 1.0, pre_atr=1.0, atr=1.0, signal=1.0),
            _trade_row("2024-01-01 04:00", 102.0, -1.0, pre_atr=-1.0, atr=-1.0, signal=-1.0),
        ]
    )

    trades = _extract_trade_log(frame)

    assert [trade["exit_reason"] for trade in trades] == ["atr_trailing_stop", "signal_reversal"]
    assert "fixed_take_profit" not in {trade["exit_reason"] for trade in trades}


def _trade_row(timestamp: str, close: float, position: float, pre_atr: float, atr: float, signal: float) -> dict[str, object]:
    return {
        "timestamp": pd.Timestamp(timestamp, tz="UTC"),
        "symbol": "BTCUSDT",
        "close": close,
        "position": position,
        "pre_atr_position": pre_atr,
        "atr_position": atr,
        "portfolio_guard": 1.0,
        "drawdown_guard": 1.0,
        "loss_streak_guard": 1.0,
        "regime_filter": 1.0,
        "signal": signal,
    }


def test_web_defaults_match_direct_backtest_metrics() -> None:
    app = create_app()
    client = app.test_client()

    defaults = client.get("/api/defaults")
    payload = defaults.get_json()

    api_backtest = client.post("/api/backtest", json=payload)
    assert api_backtest.status_code == 200
    api_metrics = api_backtest.get_json()["metrics"]

    config = BacktestConfig(
        symbol=payload["symbol"],
        symbols=tuple(payload["symbols"]),
        interval=payload["interval"],
        lookback_days=payload["lookback_days"],
        initial_capital=payload["initial_capital"],
        fee_bps=payload["fee_bps"],
        maker_fee_bps=payload["maker_fee_bps"],
        taker_fee_bps=payload["taker_fee_bps"],
        slippage_bps=payload["slippage_bps"],
        max_leverage=payload["max_leverage"],
        max_gross_exposure=payload["max_gross_exposure"],
        target_annual_volatility=payload["target_annual_volatility"],
        max_drawdown_limit=payload["max_drawdown_limit"],
        cooldown_after_drawdown_bars=payload["cooldown_after_drawdown_bars"],
        rebalance_smoothing=payload["rebalance_smoothing"],
        min_trade_threshold=payload["min_trade_threshold"],
        trend_filter_span=payload["trend_filter_span"],
        high_volatility_cutoff=payload["high_volatility_cutoff"],
        atr_stop_window=payload["atr_stop_window"],
        atr_stop_multiplier=payload["atr_stop_multiplier"],
        multifactor_supertrend_weight=payload["multifactor_supertrend_weight"],
        multifactor_rsi_weight=payload["multifactor_rsi_weight"],
        multifactor_macd_weight=payload["multifactor_macd_weight"],
        multifactor_bollinger_weight=payload["multifactor_bollinger_weight"],
        multifactor_threshold=payload["multifactor_threshold"],
        strategy_profile=payload["strategy_profile"],
        experimental_factors=tuple(payload["experimental_factors"]),
    )
    direct_metrics = BacktestEngine(config).run(refresh_data=False).metrics

    assert round(api_metrics["annual_return"], 10) == round(direct_metrics.annual_return, 10)
    assert round(api_metrics["sharpe"], 10) == round(direct_metrics.sharpe, 10)
    assert round(api_metrics["max_drawdown"], 10) == round(direct_metrics.max_drawdown, 10)


def test_async_job_endpoints_persist_artifacts(tmp_path: Path, monkeypatch) -> None:
    webapp.JOB_STORE.clear()

    def fake_validation_job(payload: dict) -> dict:
        time.sleep(0.05)
        return {"best_stress": [{"sharpe": 1.23}], "stress": [], "walk_forward": []}

    original_config_from_payload = webapp._config_from_payload

    def fake_config_from_payload(payload: dict) -> BacktestConfig:
        config = original_config_from_payload(payload)
        return BacktestConfig(
            symbol=config.symbol,
            symbols=config.symbols,
            interval=config.interval,
            lookback_days=config.lookback_days,
            initial_capital=config.initial_capital,
            fee_bps=config.fee_bps,
            maker_fee_bps=config.maker_fee_bps,
            taker_fee_bps=config.taker_fee_bps,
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
            atr_stop_window=config.atr_stop_window,
            atr_stop_multiplier=config.atr_stop_multiplier,
            multifactor_supertrend_weight=config.multifactor_supertrend_weight,
            multifactor_rsi_weight=config.multifactor_rsi_weight,
            multifactor_macd_weight=config.multifactor_macd_weight,
            multifactor_bollinger_weight=config.multifactor_bollinger_weight,
            multifactor_threshold=config.multifactor_threshold,
            strategy_profile=config.strategy_profile,
            experimental_factors=config.experimental_factors,
            cache_dir=tmp_path / "cache",
            results_dir=tmp_path / "results",
        )

    monkeypatch.setattr(webapp, "_run_validation_job", fake_validation_job)
    monkeypatch.setattr(webapp, "_config_from_payload", fake_config_from_payload)

    app = create_app()
    client = app.test_client()
    payload = {
        "symbol": "BTCUSDT",
        "symbols": ["BTCUSDT"],
        "lookback_days": 10,
        "refresh_data": False,
        "strategy_profile": "default",
        "interval": "1h",
    }
    results_dir = tmp_path / "results"
    before = set(results_dir.glob("web_validation_btcusdt_1h_*.json"))

    queued = client.post("/api/validation", json=payload)
    assert queued.status_code == 202
    job_id = queued.get_json()["job_id"]

    final = None
    for _ in range(20):
        polled = client.get(f"/api/validation/{job_id}")
        final = polled.get_json()
        if final["status"] == "completed":
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "completed"
    assert final["result"]["best_stress"][0]["sharpe"] == 1.23
    assert final["artifact_path"].endswith(".json")

    new_files = set()
    for _ in range(20):
        after = set(results_dir.glob("web_validation_btcusdt_1h_*.json"))
        new_files = after - before
        if new_files:
            break
        time.sleep(0.05)
    assert new_files
    latest_path = results_dir / "web_validation_btcusdt_1h_latest.json"
    for _ in range(20):
        if latest_path.exists():
            break
        time.sleep(0.05)
    assert latest_path.exists()
    assert job_id in latest_path.read_text(encoding="utf-8")

    latest_validation = client.post("/api/validation-latest-match", json=payload)
    assert latest_validation.status_code == 200
    latest_payload = latest_validation.get_json()
    assert latest_payload["status"] == "completed"
    assert latest_payload["result"]["best_stress"][0]["sharpe"] == 1.23
    assert latest_payload["signature_match"] is True

    mismatched_validation = client.post(
        "/api/validation-latest-match",
        json={**payload, "lookback_days": 25},
    )
    assert mismatched_validation.status_code == 200
    mismatch_payload = mismatched_validation.get_json()
    assert mismatch_payload["status"] == "missing"
    assert mismatch_payload["signature_match"] is False


def test_latest_job_artifact_missing_when_no_saved_result(tmp_path: Path, monkeypatch) -> None:
    app = create_app()
    client = app.test_client()

    latest_validation = client.get("/api/validation-latest?symbol=NOSUCHPAIRUSDT&interval=1h")
    assert latest_validation.status_code == 200
    assert latest_validation.get_json()["status"] == "missing"

    latest_optimization = client.get("/api/optimize-latest?symbol=NOSUCHPAIRUSDT&interval=1h")
    assert latest_optimization.status_code == 200
    assert latest_optimization.get_json()["status"] == "missing"

    latest_validation_match = client.post(
        "/api/validation-latest-match",
        json={"symbol": "NOSUCHPAIRUSDT", "symbols": ["NOSUCHPAIRUSDT"], "interval": "1h", "lookback_days": 10},
    )
    assert latest_validation_match.status_code == 200
    assert latest_validation_match.get_json()["status"] == "missing"
