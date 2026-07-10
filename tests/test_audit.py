from binance_futures_strategy.config import BacktestConfig
from binance_futures_strategy.reporting import build_delivery_audit, write_delivery_audit


def test_build_delivery_audit_returns_items(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    audit = build_delivery_audit(config, refresh_data=False)
    assert len(audit) >= 5
    assert all(item.requirement for item in audit)
    requirements = {item.requirement for item in audit}
    assert "Annual return >= 10%" in requirements
    assert "Sharpe >= 3.0" in requirements
    assert "Max drawdown <= 3%" in requirements
    assert "Win rate >= 65%" in requirements
    assert "Current evidence uses only Binance public data or Binance-derived local cache" in requirements
    assert "Correlation-aware portfolio exposure cap exists for same-direction beta stacking" in requirements
    assert "OOS stability summary artifact exists before promoting defaults" in requirements
    assert "Stress resilience artifacts exist before promoting defaults" in requirements
    assert "Session-level performance diagnostics exist for low-quality trade filtering research" in requirements
    assert "WFO-safe session entry-filter validation exists before enabling session filters" in requirements
    assert "WFO-safe trade-quality meta-filter validation exists before enabling meta filters" in requirements
    assert "WFO-safe correlation exposure-cap validation exists before tightening default correlation caps" in requirements
    assert "WFO-safe K-line volume-pattern factor validation exists before enabling non-zero default weight" in requirements
    assert "Promotion readiness summary exists before changing default profile" in requirements
    assert "Dynamic exits are auditable and fixed take-profit is not used" in requirements


def test_write_delivery_audit_creates_files(tmp_path) -> None:
    config = BacktestConfig(
        symbols=("BTCUSDT",),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        strategy_profile="default",
    )
    json_path, md_path = write_delivery_audit(config, refresh_data=False)
    assert json_path.exists()
    assert md_path.exists()
