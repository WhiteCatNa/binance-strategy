import numpy as np
import pandas as pd

import binance_futures_strategy.pattern_mining as pattern_mining
from binance_futures_strategy.config import BacktestConfig
from binance_futures_strategy.pattern_mining import (
    build_kline_volume_features,
    build_pattern_stability_table,
    kline_volume_pattern_walk_forward_validation,
    mine_kline_volume_patterns_for_frame,
    write_kline_volume_pattern_stability_report,
    write_kline_volume_pattern_wfo_report,
    write_kline_volume_pattern_report,
)


def _sample_kline_frame(rows: int = 96) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    base = 100.0 + np.linspace(0.0, 8.0, rows)
    open_ = base
    close = base + np.sin(np.arange(rows) / 3.0) * 0.8
    high = np.maximum(open_, close) + 0.6
    low = np.minimum(open_, close) - 0.6
    volume = np.full(rows, 1000.0)
    volume[30::17] = 2800.0
    taker_buy = volume * 0.5
    taker_buy[30::17] = volume[30::17] * 0.72
    taker_buy[45::19] = volume[45::19] * 0.28
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_asset_volume": volume * close,
            "taker_buy_base_asset_volume": taker_buy,
            "taker_buy_quote_asset_volume": taker_buy * close,
            "taker_sell_base_asset_volume": volume - taker_buy,
            "taker_buy_ratio": taker_buy / volume,
            "taker_flow_imbalance": (taker_buy / volume - 0.5) * 2.0,
        },
        index=index,
    )


def test_build_kline_volume_features_does_not_depend_on_future_rows() -> None:
    frame = _sample_kline_frame(96)
    baseline = build_kline_volume_features(frame)
    changed_future = frame.copy()
    changed_future.iloc[70:, changed_future.columns.get_loc("close")] *= 1.25
    changed_future.iloc[70:, changed_future.columns.get_loc("volume")] *= 4.0

    changed = build_kline_volume_features(changed_future)

    compared_columns = [
        "candle_direction",
        "volume_regime",
        "taker_flow_bucket",
        "wick_shape",
        "bullish_large_body_high_volume",
        "bearish_large_body_high_volume",
        "long_upper_wick_high_volume",
        "long_lower_wick_high_volume",
    ]
    pd.testing.assert_frame_equal(
        baseline.loc[baseline.index[:65], compared_columns],
        changed.loc[changed.index[:65], compared_columns],
    )


def test_mine_kline_volume_patterns_for_frame_returns_expected_columns() -> None:
    table = mine_kline_volume_patterns_for_frame(
        _sample_kline_frame(),
        symbol="BTCUSDT",
        horizons=(1, 4),
        data_source="kline=cache_binance",
        min_observations=3,
    )

    assert {
        "symbol",
        "pattern_family",
        "pattern_name",
        "horizon_bars",
        "observations",
        "mean_forward_return",
        "edge_vs_baseline",
        "win_rate",
        "t_stat",
        "edge_direction",
        "status",
        "promotion_status",
        "data_source",
    }.issubset(table.columns)
    assert set(table["horizon_bars"]) == {1, 4}
    assert "candidate_only" in set(table["promotion_status"])


def test_write_kline_volume_pattern_report_creates_csv_json_md_and_png(monkeypatch, tmp_path) -> None:
    class FakeLoader:
        def __init__(self, cache_dir):
            self.cache_dir = cache_dir

        def load_klines(self, symbol, interval, lookback_days, refresh=False):
            return _sample_kline_frame()

        def current_data_source_label(self):
            return "kline=cache_binance"

    monkeypatch.setattr(pattern_mining, "MarketDataLoader", FakeLoader)
    config = BacktestConfig(
        symbol="BTCUSDT",
        symbols=("BTCUSDT", "ETHUSDT"),
        lookback_days=10,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )

    paths = write_kline_volume_pattern_report(config, horizons=(1, 4), min_observations=3)

    assert all(path.exists() for path in paths)
    assert paths[0].suffix == ".csv"
    assert paths[1].suffix == ".json"
    assert "Kline Volume Pattern Mining" in paths[2].read_text(encoding="utf-8")
    assert paths[3].suffix == ".png"
    assert paths[3].stat().st_size > 0


def test_kline_volume_pattern_walk_forward_validation_selects_on_train_only(monkeypatch, tmp_path) -> None:
    class FakeLoader:
        def __init__(self, cache_dir):
            self.cache_dir = cache_dir

        def load_klines(self, symbol, interval, lookback_days, refresh=False):
            return _sample_kline_frame(144)

        def current_data_source_label(self):
            return "kline=cache_binance"

    monkeypatch.setattr(pattern_mining, "MarketDataLoader", FakeLoader)
    config = BacktestConfig(
        symbol="BTCUSDT",
        symbols=("BTCUSDT",),
        lookback_days=6,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )

    report = kline_volume_pattern_walk_forward_validation(
        config,
        train_days=3,
        test_days=1,
        horizons=(1, 4),
        min_observations=3,
        top_n=2,
    )

    assert len(report) >= 1
    assert {
        "window_index",
        "train_start",
        "test_start",
        "selected_pattern_count",
        "selected_patterns",
        "train_mean_edge",
        "test_mean_edge",
        "test_passes_train_direction",
        "promotion_status",
    }.issubset(report.columns)
    assert report["selected_pattern_count"].max() <= 2
    assert set(report["promotion_status"]) == {"research_candidate_only"}


def test_write_kline_volume_pattern_wfo_report_creates_files(monkeypatch, tmp_path) -> None:
    class FakeLoader:
        def __init__(self, cache_dir):
            self.cache_dir = cache_dir

        def load_klines(self, symbol, interval, lookback_days, refresh=False):
            return _sample_kline_frame(144)

        def current_data_source_label(self):
            return "kline=cache_binance"

    monkeypatch.setattr(pattern_mining, "MarketDataLoader", FakeLoader)
    config = BacktestConfig(
        symbol="BTCUSDT",
        symbols=("BTCUSDT",),
        lookback_days=6,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )

    csv_path, json_path, md_path, png_path = write_kline_volume_pattern_wfo_report(
        config,
        train_days=3,
        test_days=1,
        horizons=(1, 4),
        min_observations=3,
        top_n=2,
    )

    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert png_path.exists()
    assert "Kline Volume Pattern Walk-Forward Validation" in md_path.read_text(encoding="utf-8")


def test_build_pattern_stability_table_aggregates_repeated_selected_patterns() -> None:
    wfo = pd.DataFrame(
        [
            {
                "window_index": 1,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"volume_regime=volume_climax","horizon_bars":24,"direction":"long_candidate","train_edge":0.01,"train_t_stat":3.0}]',
                "evaluated_patterns": '[{"symbol":"BTCUSDT","pattern":"volume_regime=volume_climax","horizon_bars":24,"direction":"long_candidate","test_observations":30,"directional_test_edge":0.002,"direction_holds":true}]',
            },
            {
                "window_index": 2,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"volume_regime=volume_climax","horizon_bars":24,"direction":"long_candidate","train_edge":0.02,"train_t_stat":4.0}]',
                "evaluated_patterns": '[{"symbol":"BTCUSDT","pattern":"volume_regime=volume_climax","horizon_bars":24,"direction":"long_candidate","test_observations":25,"directional_test_edge":0.001,"direction_holds":true}]',
            },
            {
                "window_index": 3,
                "selected_patterns": '[{"symbol":"ETHUSDT","pattern":"volume_regime=low_volume","horizon_bars":12,"direction":"short_candidate","train_edge":-0.01,"train_t_stat":-2.5}]',
                "evaluated_patterns": '[{"symbol":"ETHUSDT","pattern":"volume_regime=low_volume","horizon_bars":12,"direction":"short_candidate","test_observations":30,"directional_test_edge":-0.001,"direction_holds":false}]',
            },
        ]
    )

    stability = build_pattern_stability_table(wfo)

    top = stability.iloc[0]
    assert top["symbol"] == "BTCUSDT"
    assert top["pattern_name"] == "volume_regime=volume_climax"
    assert top["selected_window_count"] == 2
    assert top["selection_frequency"] == 2 / 3
    assert top["oos_direction_hold_ratio"] == 1.0
    assert top["candidate_status"] == "factor_candidate_needs_portfolio_wfo"


def test_build_pattern_stability_table_rejects_repeated_train_pattern_when_oos_fails() -> None:
    wfo = pd.DataFrame(
        [
            {
                "window_index": 1,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","train_edge":0.01,"train_t_stat":3.0}]',
                "evaluated_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","test_observations":40,"directional_test_edge":-0.002,"direction_holds":false}]',
            },
            {
                "window_index": 2,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","train_edge":0.02,"train_t_stat":4.0}]',
                "evaluated_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","test_observations":35,"directional_test_edge":-0.001,"direction_holds":false}]',
            },
        ]
    )

    stability = build_pattern_stability_table(wfo)

    assert stability.iloc[0]["selected_window_count"] == 2
    assert stability.iloc[0]["oos_direction_hold_ratio"] == 0.0
    assert stability.iloc[0]["candidate_status"] == "unstable_research_only"


def test_write_kline_volume_pattern_stability_report_creates_files(monkeypatch, tmp_path) -> None:
    fake_wfo = pd.DataFrame(
        [
            {
                "window_index": 1,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","train_edge":0.01,"train_t_stat":3.0}]',
            },
            {
                "window_index": 2,
                "selected_patterns": '[{"symbol":"BTCUSDT","pattern":"up_breakout_high_volume","horizon_bars":24,"direction":"long_candidate","train_edge":0.02,"train_t_stat":4.0}]',
            },
        ]
    )

    def fake_wfo_validation(*args, **kwargs):
        return fake_wfo

    monkeypatch.setattr(pattern_mining, "kline_volume_pattern_walk_forward_validation", fake_wfo_validation)
    config = BacktestConfig(
        symbol="BTCUSDT",
        symbols=("BTCUSDT",),
        lookback_days=6,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
    )

    csv_path, json_path, md_path = write_kline_volume_pattern_stability_report(
        config,
        train_days=3,
        test_days=1,
        horizons=(1, 4),
        min_observations=3,
        top_n=2,
    )

    assert csv_path.exists()
    assert json_path.exists()
    assert md_path.exists()
    assert "Kline Volume Pattern Stability" in md_path.read_text(encoding="utf-8")
