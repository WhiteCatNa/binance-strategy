import sys

from binance_futures_strategy import cli
from binance_futures_strategy.config import BacktestConfig


def test_audit_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_delivery_audit(config, refresh_data=False):
        captured["symbols"] = config.symbols
        captured["refresh_data"] = refresh_data
        return tmp_path / "audit.json", tmp_path / "audit.md"

    monkeypatch.setattr(cli, "write_delivery_audit", fake_write_delivery_audit)
    monkeypatch.setattr(sys, "argv", ["cli.py", "audit", "--lookback-days", "10"])

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["refresh_data"] is False


def test_provenance_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_data_provenance_report(config):
        captured["symbols"] = config.symbols
        captured["lookback_days"] = config.lookback_days
        return tmp_path / "provenance.csv", tmp_path / "provenance.json", tmp_path / "provenance.md"

    monkeypatch.setattr(cli, "write_data_provenance_report", fake_write_data_provenance_report)
    monkeypatch.setattr(sys, "argv", ["cli.py", "provenance", "--lookback-days", "10"])

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["lookback_days"] == 10


def test_quality_gate_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_quality_gate_validation_report(config, train_days, test_days, refresh_data=False):
        captured["symbols"] = config.symbols
        captured["train_days"] = train_days
        captured["test_days"] = test_days
        captured["refresh_data"] = refresh_data
        return tmp_path / "quality.csv", tmp_path / "quality.json", tmp_path / "quality.md"

    monkeypatch.setattr(cli, "write_quality_gate_validation_report", fake_write_quality_gate_validation_report)
    monkeypatch.setattr(sys, "argv", ["cli.py", "quality-gate-wfo", "--lookback-days", "10", "--train-days", "6", "--test-days", "3"])

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["train_days"] == 6
    assert captured["test_days"] == 3
    assert captured["refresh_data"] is False


def test_regime_exposure_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_regime_exposure_validation_report(
        config,
        train_days,
        test_days,
        candidate_high_volatility_weight,
        candidate_crowded_carry_weight,
        refresh_data=False,
    ):
        captured["symbols"] = config.symbols
        captured["train_days"] = train_days
        captured["test_days"] = test_days
        captured["high_vol_candidates"] = candidate_high_volatility_weight
        captured["crowded_candidates"] = candidate_crowded_carry_weight
        captured["refresh_data"] = refresh_data
        return tmp_path / "regime.csv", tmp_path / "regime.json", tmp_path / "regime.md"

    monkeypatch.setattr(cli, "write_regime_exposure_validation_report", fake_write_regime_exposure_validation_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "regime-exposure-wfo",
            "--lookback-days",
            "10",
            "--train-days",
            "6",
            "--test-days",
            "3",
            "--candidate-high-volatility-weight",
            "1.0",
            "0.5",
            "--candidate-crowded-carry-weight",
            "1.0",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["train_days"] == 6
    assert captured["test_days"] == 3
    assert captured["high_vol_candidates"] == (1.0, 0.5)
    assert captured["crowded_candidates"] == (1.0,)
    assert captured["refresh_data"] is False


def test_mine_patterns_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_kline_volume_pattern_report(config, horizons, min_observations, refresh_data=False):
        captured["symbols"] = config.symbols
        captured["lookback_days"] = config.lookback_days
        captured["horizons"] = horizons
        captured["min_observations"] = min_observations
        captured["refresh_data"] = refresh_data
        return tmp_path / "patterns.csv", tmp_path / "patterns.json", tmp_path / "patterns.md", tmp_path / "patterns.png"

    monkeypatch.setattr(cli, "write_kline_volume_pattern_report", fake_write_kline_volume_pattern_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "mine-patterns",
            "--lookback-days",
            "10",
            "--horizons",
            "1",
            "4",
            "--min-observations",
            "20",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["lookback_days"] == 10
    assert captured["horizons"] == (1, 4)
    assert captured["min_observations"] == 20
    assert captured["refresh_data"] is False


def test_pattern_wfo_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_kline_volume_pattern_wfo_report(
        config,
        train_days,
        test_days,
        horizons,
        min_observations,
        top_n,
        refresh_data=False,
    ):
        captured["symbols"] = config.symbols
        captured["train_days"] = train_days
        captured["test_days"] = test_days
        captured["horizons"] = horizons
        captured["min_observations"] = min_observations
        captured["top_n"] = top_n
        captured["refresh_data"] = refresh_data
        return tmp_path / "pattern_wfo.csv", tmp_path / "pattern_wfo.json", tmp_path / "pattern_wfo.md", tmp_path / "pattern_wfo.png"

    monkeypatch.setattr(cli, "write_kline_volume_pattern_wfo_report", fake_write_kline_volume_pattern_wfo_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "pattern-wfo",
            "--lookback-days",
            "20",
            "--train-days",
            "10",
            "--test-days",
            "5",
            "--horizons",
            "1",
            "4",
            "--min-observations",
            "15",
            "--top-n",
            "3",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["train_days"] == 10
    assert captured["test_days"] == 5
    assert captured["horizons"] == (1, 4)
    assert captured["min_observations"] == 15
    assert captured["top_n"] == 3
    assert captured["refresh_data"] is False


def test_pattern_stability_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_kline_volume_pattern_stability_report(
        config,
        train_days,
        test_days,
        horizons,
        min_observations,
        top_n,
        refresh_data=False,
    ):
        captured["symbols"] = config.symbols
        captured["train_days"] = train_days
        captured["test_days"] = test_days
        captured["horizons"] = horizons
        captured["min_observations"] = min_observations
        captured["top_n"] = top_n
        captured["refresh_data"] = refresh_data
        return tmp_path / "pattern_stability.csv", tmp_path / "pattern_stability.json", tmp_path / "pattern_stability.md"

    monkeypatch.setattr(cli, "write_kline_volume_pattern_stability_report", fake_write_kline_volume_pattern_stability_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "pattern-stability",
            "--lookback-days",
            "20",
            "--train-days",
            "10",
            "--test-days",
            "5",
            "--horizons",
            "1",
            "24",
            "--min-observations",
            "30",
            "--top-n",
            "4",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["train_days"] == 10
    assert captured["test_days"] == 5
    assert captured["horizons"] == (1, 24)
    assert captured["min_observations"] == 30
    assert captured["top_n"] == 4
    assert captured["refresh_data"] is False


def test_kline_pattern_factor_wfo_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_kline_pattern_factor_validation_report(
        config,
        train_days,
        test_days,
        candidate_weights,
        refresh_data=False,
    ):
        captured["symbols"] = config.symbols
        captured["train_days"] = train_days
        captured["test_days"] = test_days
        captured["candidate_weights"] = candidate_weights
        captured["refresh_data"] = refresh_data
        return tmp_path / "kline_factor.csv", tmp_path / "kline_factor.json", tmp_path / "kline_factor.md"

    monkeypatch.setattr(cli, "write_kline_pattern_factor_validation_report", fake_write_kline_pattern_factor_validation_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "kline-pattern-factor-wfo",
            "--lookback-days",
            "20",
            "--train-days",
            "10",
            "--test-days",
            "5",
            "--candidate-weights",
            "0.0",
            "0.1",
            "0.2",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["train_days"] == 10
    assert captured["test_days"] == 5
    assert captured["candidate_weights"] == (0.0, 0.1, 0.2)
    assert captured["refresh_data"] is False


def test_kline_pattern_factor_stress_command_uses_default_symbols_when_not_provided(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_write_kline_pattern_factor_stress_report(
        config,
        selected_weight,
        refresh_data=False,
    ):
        captured["symbols"] = config.symbols
        captured["selected_weight"] = selected_weight
        captured["refresh_data"] = refresh_data
        return tmp_path / "kline_factor_stress.csv", tmp_path / "kline_factor_stress.json", tmp_path / "kline_factor_stress.md"

    monkeypatch.setattr(cli, "write_kline_pattern_factor_stress_report", fake_write_kline_pattern_factor_stress_report)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli.py",
            "kline-pattern-factor-stress",
            "--lookback-days",
            "20",
            "--selected-weight",
            "0.1",
        ],
    )

    assert cli.main() == 0
    assert captured["symbols"] == BacktestConfig().symbols
    assert captured["selected_weight"] == 0.1
    assert captured["refresh_data"] is False
