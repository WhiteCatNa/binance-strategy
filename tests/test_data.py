from pathlib import Path

import json

from binance_futures_strategy import data as data_module
from binance_futures_strategy.data import MarketDataLoader


def test_loader_falls_back_to_synthetic_and_caches(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    assert not frame.empty
    assert loader.last_data_source in {"synthetic_fallback", "cache"}
    assert (tmp_path / "btcusdt_1h_5d.sqlite").exists()
    assert (tmp_path / "btcusdt_1h_5d.csv").exists()
    assert (tmp_path / "btcusdt_1h_5d.meta.json").exists()


def test_loader_reads_cache_metadata_source(tmp_path: Path) -> None:
    csv_file = tmp_path / "btcusdt_1h_5d.csv"
    meta_file = tmp_path / "btcusdt_1h_5d.meta.json"
    csv_file.write_text(
        "open_time,open,high,low,close,volume,quote_asset_volume,taker_buy_base_asset_volume,taker_buy_quote_asset_volume\n"
        "1704067200000,1,2,0.5,1.5,10,15,6,9\n",
        encoding="utf-8",
    )
    meta_file.write_text(json.dumps({"source": "binance"}), encoding="utf-8")
    loader = MarketDataLoader(cache_dir=tmp_path)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    assert not frame.empty
    assert loader.last_data_source == "cache_binance"


def test_loader_refresh_failure_preserves_existing_kline_cache(tmp_path: Path, monkeypatch) -> None:
    csv_file = tmp_path / "btcusdt_1h_5d.csv"
    meta_file = tmp_path / "btcusdt_1h_5d.meta.json"
    cached_payload = (
        "open_time,open,high,low,close,volume,quote_asset_volume,taker_buy_base_asset_volume,taker_buy_quote_asset_volume\n"
        "1704067200000,10,11,9,10.5,100,1050,55,577.5\n"
        "1704070800000,10.5,12,10,11,120,1320,60,660\n"
    )
    csv_file.write_text(cached_payload, encoding="utf-8")
    meta_file.write_text(json.dumps({"source": "binance"}), encoding="utf-8")

    def fail_download(self, symbol: str, interval: str, lookback_days: int):
        raise RuntimeError("offline")

    monkeypatch.setattr(MarketDataLoader, "_download_klines", fail_download)

    loader = MarketDataLoader(cache_dir=tmp_path)
    frame = loader.load_klines("BTCUSDT", "1h", 5, refresh=True)

    assert len(frame) == 2
    assert loader.last_data_source == "cache_binance"
    assert csv_file.read_text(encoding="utf-8") == cached_payload
    assert (tmp_path / "btcusdt_1h_5d.sqlite").exists()


def test_loader_reads_sqlite_cache_before_legacy_csv(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    first = loader.load_klines("BTCUSDT", "1h", 5, refresh=True)

    csv_file = tmp_path / "btcusdt_1h_5d.csv"
    csv_file.unlink()
    second = loader.load_klines("BTCUSDT", "1h", 5)

    assert len(second) == len(first)
    assert loader.last_data_source.startswith("cache_")


def test_loader_enriches_frame_with_funding(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    enriched = loader.enrich_with_funding(frame, "BTCUSDT", 5, refresh=True)
    assert "funding_rate" in enriched.columns
    assert enriched["funding_rate"].notna().all()
    assert loader.last_feature_sources["funding"] == "synthetic_fallback"
    assert (tmp_path / "btcusdt_funding_5d.meta.json").exists()


def test_loader_enriches_frame_with_open_interest(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    enriched = loader.enrich_with_open_interest(frame, "BTCUSDT", 5, refresh=True)
    assert "open_interest" in enriched.columns
    assert "open_interest_change" in enriched.columns
    assert enriched["open_interest"].notna().all()


def test_loader_enriches_frame_with_global_long_short_ratio(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    enriched = loader.enrich_with_global_long_short_ratio(frame, "BTCUSDT", 5, refresh=True)
    assert "global_long_short_ratio" in enriched.columns
    assert "global_long_short_log_ratio" in enriched.columns
    assert "global_long_short_ratio_change" in enriched.columns
    assert enriched["global_long_short_ratio"].gt(0.0).all()


def test_loader_enriches_frame_with_premium_index(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    enriched = loader.enrich_with_premium_index(frame, "BTCUSDT", "1h", 5, refresh=True)
    assert "premium_index" in enriched.columns
    assert "premium_index_change" in enriched.columns
    assert "premium_index_abs" in enriched.columns
    assert enriched["premium_index"].notna().all()


def test_loader_reads_feature_cache_metadata_source(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    loader.enrich_with_funding(frame, "BTCUSDT", 5, refresh=True)

    second_loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    second_frame = second_loader.load_klines("BTCUSDT", "1h", 5)
    second_loader.enrich_with_funding(second_frame, "BTCUSDT", 5, refresh=False)

    assert second_loader.last_feature_sources["funding"] == "cache_synthetic_fallback"
    assert "funding=cache_synthetic_fallback" in second_loader.current_data_source_label()


def test_loader_refresh_failure_preserves_existing_feature_cache(tmp_path: Path, monkeypatch) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    funding_cache = tmp_path / "btcusdt_funding_5d.csv"
    metadata_file = tmp_path / "btcusdt_funding_5d.meta.json"
    funding_time = int(frame.index.min().value // 1_000_000)
    cached_payload = f"funding_time,funding_rate\n{funding_time},0.00123\n"
    funding_cache.write_text(cached_payload, encoding="utf-8")
    metadata_file.write_text(json.dumps({"source": "binance"}), encoding="utf-8")

    def fail_download(self, symbol: str, lookback_days: int):
        raise RuntimeError("offline")

    monkeypatch.setattr(MarketDataLoader, "_download_funding_rates", fail_download)

    enriched = loader.enrich_with_funding(frame, "BTCUSDT", 5, refresh=True)

    assert loader.last_feature_sources["funding"] == "cache_binance"
    assert funding_cache.read_text(encoding="utf-8") == cached_payload
    assert enriched["funding_rate"].iloc[0] == 0.00123


def test_loader_refresh_failure_preserves_existing_non_funding_feature_caches(tmp_path: Path, monkeypatch) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    timestamp_ms = int(frame.index.min().value // 1_000_000)
    cases = [
        (
            "btcusdt_open_interest_5d.csv",
            "open_interest",
            "_download_open_interest",
            lambda: loader.enrich_with_open_interest(frame, "BTCUSDT", 5, refresh=True),
            f"timestamp,sum_open_interest,sum_open_interest_value\n{timestamp_ms},12345,67890\n",
        ),
        (
            "btcusdt_global_long_short_ratio_5d.csv",
            "global_long_short_ratio",
            "_download_global_long_short_ratio",
            lambda: loader.enrich_with_global_long_short_ratio(frame, "BTCUSDT", 5, refresh=True),
            f"timestamp,long_short_ratio,long_account,short_account\n{timestamp_ms},1.2,0.545454545,0.454545455\n",
        ),
        (
            "btcusdt_premium_index_1h_5d.csv",
            "premium_index",
            "_download_premium_index",
            lambda: loader.enrich_with_premium_index(frame, "BTCUSDT", "1h", 5, refresh=True),
            f"open_time,premium_open,premium_high,premium_low,premium_close\n{timestamp_ms},0.001,0.0011,0.0009,0.001\n",
        ),
        (
            "btcusdt_top_trader_account_ratio_5d.csv",
            "top_trader_account_ratio",
            "_download_top_trader_account_ratio",
            lambda: loader.enrich_with_top_trader_account_ratio(frame, "BTCUSDT", 5, refresh=True),
            f"timestamp,top_long_short_ratio,top_long_account,top_short_account\n{timestamp_ms},0.8,0.444444444,0.555555556\n",
        ),
    ]

    def fail_download(self, *args, **kwargs):
        raise RuntimeError("offline")

    for cache_name, feature, download_method, enrich, cached_payload in cases:
        cache_file = tmp_path / cache_name
        cache_file.write_text(cached_payload, encoding="utf-8")
        cache_file.with_suffix(".meta.json").write_text(json.dumps({"source": "binance"}), encoding="utf-8")
        monkeypatch.setattr(MarketDataLoader, download_method, fail_download)

        enriched = enrich()

        assert not enriched.empty
        assert loader.last_feature_sources[feature] == "cache_binance"
        assert cache_file.read_text(encoding="utf-8") == cached_payload


def test_open_interest_download_uses_latest_data_window_limit(tmp_path: Path, monkeypatch) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path)
    calls: list[tuple[int, int]] = []
    now_ms = 1_783_329_400_000

    def fixed_time() -> float:
        return now_ms / 1000

    def fake_request(self, symbol: str, start_time: int, end_time: int):
        calls.append((start_time, end_time))
        return [
            {
                "timestamp": start_time,
                "sumOpenInterest": "123.4",
                "sumOpenInterestValue": "567.8",
            }
        ]

    monkeypatch.setattr(data_module.time, "time", fixed_time)
    monkeypatch.setattr(MarketDataLoader, "_request_open_interest", fake_request)

    frame = loader._download_open_interest("BTCUSDT", 1095)

    assert not frame.empty
    assert calls == [(now_ms - data_module.LATEST_DATA_ENDPOINT_LOOKBACK_DAYS * 24 * 60 * 60 * 1000, now_ms)]


def test_loader_enriches_frame_with_top_trader_account_ratio(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    enriched = loader.enrich_with_top_trader_account_ratio(frame, "BTCUSDT", 5, refresh=True)
    assert "top_trader_long_short_ratio" in enriched.columns
    assert "top_trader_long_short_log_ratio" in enriched.columns
    assert "top_trader_long_short_ratio_change" in enriched.columns
    assert enriched["top_trader_long_short_ratio"].gt(0.0).all()


def test_loader_prepares_taker_flow_columns(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, timeout_seconds=0)
    frame = loader.load_klines("BTCUSDT", "1h", 5)
    assert "taker_buy_ratio" in frame.columns
    assert "taker_flow_imbalance" in frame.columns
    assert frame["taker_buy_ratio"].between(0.0, 1.0).all()
