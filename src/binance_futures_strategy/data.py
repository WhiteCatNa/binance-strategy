from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests


BINANCE_FAPI_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
BINANCE_OPEN_INTEREST_URL = "https://fapi.binance.com/futures/data/openInterestHist"
BINANCE_GLOBAL_LONG_SHORT_RATIO_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
BINANCE_PREMIUM_INDEX_KLINES_URL = "https://fapi.binance.com/fapi/v1/premiumIndexKlines"
BINANCE_TOP_TRADER_ACCOUNT_RATIO_URL = "https://fapi.binance.com/futures/data/topLongShortAccountRatio"
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "num_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]

INTERVAL_TO_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}
LATEST_DATA_ENDPOINT_LOOKBACK_DAYS = 29


@dataclass(slots=True)
class MarketDataLoader:
    cache_dir: Path
    timeout_seconds: int = 20
    last_data_source: str = "unknown"
    last_feature_sources: dict[str, str] = field(default_factory=dict)
    max_retries: int = 4
    retry_sleep_seconds: float = 1.0

    def load_klines(self, symbol: str, interval: str, lookback_days: int, refresh: bool = False) -> pd.DataFrame:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_feature_sources = {}
        cache_file = self.cache_dir / f"{symbol.lower()}_{interval}_{lookback_days}d.csv"
        sqlite_cache_file = self.cache_dir / f"{symbol.lower()}_{interval}_{lookback_days}d.sqlite"
        metadata_file = self.cache_dir / f"{symbol.lower()}_{interval}_{lookback_days}d.meta.json"
        if sqlite_cache_file.exists() and not refresh:
            frame = self._read_sqlite_cache(sqlite_cache_file)
            self.last_data_source = self._read_cache_source(metadata_file)
            return self._prepare(frame)
        if cache_file.exists() and not refresh:
            frame = pd.read_csv(cache_file)
            if not sqlite_cache_file.exists():
                self._write_sqlite_cache(sqlite_cache_file, frame)
            self.last_data_source = self._read_cache_source(metadata_file)
            return self._prepare(frame)

        try:
            frame = self._download_klines(symbol=symbol, interval=interval, lookback_days=lookback_days)
            self._write_sqlite_cache(sqlite_cache_file, frame)
            frame.to_csv(cache_file, index=False)
            self.last_data_source = "binance"
            self._write_cache_metadata(metadata_file, symbol, interval, lookback_days, self.last_data_source)
            return self._prepare(frame)
        except Exception:
            cached = self._read_existing_kline_cache(sqlite_cache_file, cache_file, metadata_file)
            if cached is not None:
                frame, source = cached
                self.last_data_source = source
                return self._prepare(frame)
            synthetic = self._synthetic_klines(interval=interval, lookback_days=lookback_days)
            self._write_sqlite_cache(sqlite_cache_file, synthetic)
            synthetic.to_csv(cache_file, index=False)
            self.last_data_source = "synthetic_fallback"
            self._write_cache_metadata(metadata_file, symbol, interval, lookback_days, self.last_data_source)
            return self._prepare(synthetic)

    def _read_sqlite_cache(self, cache_file: Path) -> pd.DataFrame:
        with sqlite3.connect(cache_file) as connection:
            return pd.read_sql_query("SELECT * FROM klines ORDER BY open_time", connection)

    def _write_sqlite_cache(self, cache_file: Path, frame: pd.DataFrame) -> None:
        with sqlite3.connect(cache_file) as connection:
            frame.to_sql("klines", connection, if_exists="replace", index=False)

    def _read_existing_kline_cache(
        self,
        sqlite_cache_file: Path,
        cache_file: Path,
        metadata_file: Path,
    ) -> tuple[pd.DataFrame, str] | None:
        if sqlite_cache_file.exists():
            return self._read_sqlite_cache(sqlite_cache_file), self._read_cache_source(metadata_file)
        if cache_file.exists():
            frame = pd.read_csv(cache_file)
            self._write_sqlite_cache(sqlite_cache_file, frame)
            return frame, self._read_cache_source(metadata_file)
        return None

    def _read_existing_feature_cache(self, cache_file: Path, metadata_file: Path) -> tuple[pd.DataFrame, str] | None:
        if not cache_file.exists():
            return None
        return pd.read_csv(cache_file), self._read_cache_source(metadata_file)

    def current_data_source_label(self) -> str:
        parts = [f"kline={self.last_data_source}"]
        parts.extend(f"{name}={source}" for name, source in sorted(self.last_feature_sources.items()))
        return ",".join(parts)

    def enrich_with_funding(self, frame: pd.DataFrame, symbol: str, lookback_days: int, refresh: bool = False) -> pd.DataFrame:
        funding_cache = self.cache_dir / f"{symbol.lower()}_funding_{lookback_days}d.csv"
        metadata_file = self._feature_metadata_file(funding_cache)
        if funding_cache.exists() and not refresh:
            funding = pd.read_csv(funding_cache)
            self._set_feature_source("funding", self._read_cache_source(metadata_file))
        else:
            try:
                funding = self._download_funding_rates(symbol=symbol, lookback_days=lookback_days)
                funding.to_csv(funding_cache, index=False)
                self._write_feature_cache_metadata(metadata_file, symbol, "funding", lookback_days, "binance")
                self._set_feature_source("funding", "binance")
            except Exception:
                cached = self._read_existing_feature_cache(funding_cache, metadata_file)
                if cached is not None:
                    funding, source = cached
                    self._set_feature_source("funding", source)
                else:
                    funding = self._synthetic_funding_rates(frame.index)
                    funding.to_csv(funding_cache, index=False)
                    self._write_feature_cache_metadata(metadata_file, symbol, "funding", lookback_days, "synthetic_fallback")
                    self._set_feature_source("funding", "synthetic_fallback")

        prepared_funding = funding.copy()
        prepared_funding["funding_time"] = pd.to_datetime(prepared_funding["funding_time"], unit="ms", utc=True)
        prepared_funding["funding_rate"] = pd.to_numeric(prepared_funding["funding_rate"], errors="coerce")
        prepared_funding = prepared_funding.dropna().sort_values("funding_time")
        prepared_funding = prepared_funding.rename(columns={"funding_time": "timestamp"}).set_index("timestamp")

        enriched = frame.copy()
        enriched["funding_rate"] = prepared_funding["funding_rate"].reindex(enriched.index, method="ffill").fillna(0.0)
        return enriched

    def enrich_with_open_interest(self, frame: pd.DataFrame, symbol: str, lookback_days: int, refresh: bool = False) -> pd.DataFrame:
        oi_cache = self.cache_dir / f"{symbol.lower()}_open_interest_{lookback_days}d.csv"
        metadata_file = self._feature_metadata_file(oi_cache)
        if oi_cache.exists() and not refresh:
            oi_frame = pd.read_csv(oi_cache)
            self._set_feature_source("open_interest", self._read_cache_source(metadata_file))
        else:
            try:
                oi_frame = self._download_open_interest(symbol=symbol, lookback_days=lookback_days)
                oi_frame.to_csv(oi_cache, index=False)
                source = self._historical_endpoint_source(lookback_days)
                self._write_feature_cache_metadata(
                    metadata_file,
                    symbol,
                    "open_interest",
                    lookback_days,
                    source,
                    coverage_lookback_days=min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS),
                )
                self._set_feature_source("open_interest", source)
            except Exception:
                cached = self._read_existing_feature_cache(oi_cache, metadata_file)
                if cached is not None:
                    oi_frame, source = cached
                    self._set_feature_source("open_interest", source)
                else:
                    oi_frame = self._synthetic_open_interest(frame)
                    oi_frame.to_csv(oi_cache, index=False)
                    self._write_feature_cache_metadata(metadata_file, symbol, "open_interest", lookback_days, "synthetic_fallback")
                    self._set_feature_source("open_interest", "synthetic_fallback")

        prepared = oi_frame.copy()
        prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], unit="ms", utc=True)
        prepared["sum_open_interest"] = pd.to_numeric(prepared["sum_open_interest"], errors="coerce")
        prepared["sum_open_interest_value"] = pd.to_numeric(prepared["sum_open_interest_value"], errors="coerce")
        prepared = prepared.dropna().sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")

        enriched = frame.copy()
        enriched["open_interest"] = prepared["sum_open_interest"].reindex(enriched.index, method="ffill")
        enriched["open_interest_value"] = prepared["sum_open_interest_value"].reindex(enriched.index, method="ffill")
        enriched["open_interest_change"] = enriched["open_interest"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        enriched["open_interest_value_change"] = (
            enriched["open_interest_value"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )
        enriched[["open_interest", "open_interest_value"]] = enriched[["open_interest", "open_interest_value"]].ffill().fillna(0.0)
        return enriched

    def enrich_with_global_long_short_ratio(
        self,
        frame: pd.DataFrame,
        symbol: str,
        lookback_days: int,
        refresh: bool = False,
    ) -> pd.DataFrame:
        ratio_cache = self.cache_dir / f"{symbol.lower()}_global_long_short_ratio_{lookback_days}d.csv"
        metadata_file = self._feature_metadata_file(ratio_cache)
        if ratio_cache.exists() and not refresh:
            ratio_frame = pd.read_csv(ratio_cache)
            self._set_feature_source("global_long_short_ratio", self._read_cache_source(metadata_file))
        else:
            try:
                ratio_frame = self._download_global_long_short_ratio(symbol=symbol, lookback_days=lookback_days)
                ratio_frame.to_csv(ratio_cache, index=False)
                source = self._historical_endpoint_source(lookback_days)
                self._write_feature_cache_metadata(
                    metadata_file,
                    symbol,
                    "global_long_short_ratio",
                    lookback_days,
                    source,
                    coverage_lookback_days=min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS),
                )
                self._set_feature_source("global_long_short_ratio", source)
            except Exception:
                cached = self._read_existing_feature_cache(ratio_cache, metadata_file)
                if cached is not None:
                    ratio_frame, source = cached
                    self._set_feature_source("global_long_short_ratio", source)
                else:
                    ratio_frame = self._synthetic_global_long_short_ratio(frame)
                    ratio_frame.to_csv(ratio_cache, index=False)
                    self._write_feature_cache_metadata(
                        metadata_file,
                        symbol,
                        "global_long_short_ratio",
                        lookback_days,
                        "synthetic_fallback",
                    )
                    self._set_feature_source("global_long_short_ratio", "synthetic_fallback")

        prepared = ratio_frame.copy()
        prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], unit="ms", utc=True)
        for column in ("long_short_ratio", "long_account", "short_account"):
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared = prepared.dropna().sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")

        enriched = frame.copy()
        ratio = prepared["long_short_ratio"].reindex(enriched.index, method="ffill")
        enriched["global_long_short_ratio"] = ratio.ffill().fillna(1.0)
        enriched["global_long_account_share"] = prepared["long_account"].reindex(enriched.index, method="ffill").ffill().fillna(0.5)
        enriched["global_short_account_share"] = prepared["short_account"].reindex(enriched.index, method="ffill").ffill().fillna(0.5)
        log_ratio = np.log(enriched["global_long_short_ratio"].clip(lower=1e-6))
        enriched["global_long_short_log_ratio"] = log_ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        enriched["global_long_short_ratio_change"] = (
            enriched["global_long_short_ratio"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )
        return enriched

    def enrich_with_premium_index(
        self,
        frame: pd.DataFrame,
        symbol: str,
        interval: str,
        lookback_days: int,
        refresh: bool = False,
    ) -> pd.DataFrame:
        premium_cache = self.cache_dir / f"{symbol.lower()}_premium_index_{interval}_{lookback_days}d.csv"
        metadata_file = self._feature_metadata_file(premium_cache)
        if premium_cache.exists() and not refresh:
            premium_frame = pd.read_csv(premium_cache)
            self._set_feature_source("premium_index", self._read_cache_source(metadata_file))
        else:
            try:
                premium_frame = self._download_premium_index(symbol=symbol, interval=interval, lookback_days=lookback_days)
                premium_frame.to_csv(premium_cache, index=False)
                self._write_feature_cache_metadata(metadata_file, symbol, "premium_index", lookback_days, "binance")
                self._set_feature_source("premium_index", "binance")
            except Exception:
                cached = self._read_existing_feature_cache(premium_cache, metadata_file)
                if cached is not None:
                    premium_frame, source = cached
                    self._set_feature_source("premium_index", source)
                else:
                    premium_frame = self._synthetic_premium_index(frame)
                    premium_frame.to_csv(premium_cache, index=False)
                    self._write_feature_cache_metadata(metadata_file, symbol, "premium_index", lookback_days, "synthetic_fallback")
                    self._set_feature_source("premium_index", "synthetic_fallback")

        prepared = premium_frame.copy()
        prepared["open_time"] = pd.to_datetime(prepared["open_time"], unit="ms", utc=True)
        for column in ("premium_open", "premium_high", "premium_low", "premium_close"):
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared = prepared.dropna().sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last").set_index("open_time")

        enriched = frame.copy()
        enriched["premium_index"] = prepared["premium_close"].reindex(enriched.index, method="ffill").ffill().fillna(0.0)
        enriched["premium_index_change"] = enriched["premium_index"].diff().fillna(0.0)
        enriched["premium_index_abs"] = enriched["premium_index"].abs()
        return enriched

    def enrich_with_top_trader_account_ratio(
        self,
        frame: pd.DataFrame,
        symbol: str,
        lookback_days: int,
        refresh: bool = False,
    ) -> pd.DataFrame:
        ratio_cache = self.cache_dir / f"{symbol.lower()}_top_trader_account_ratio_{lookback_days}d.csv"
        metadata_file = self._feature_metadata_file(ratio_cache)
        if ratio_cache.exists() and not refresh:
            ratio_frame = pd.read_csv(ratio_cache)
            self._set_feature_source("top_trader_account_ratio", self._read_cache_source(metadata_file))
        else:
            try:
                ratio_frame = self._download_top_trader_account_ratio(symbol=symbol, lookback_days=lookback_days)
                ratio_frame.to_csv(ratio_cache, index=False)
                source = self._historical_endpoint_source(lookback_days)
                self._write_feature_cache_metadata(
                    metadata_file,
                    symbol,
                    "top_trader_account_ratio",
                    lookback_days,
                    source,
                    coverage_lookback_days=min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS),
                )
                self._set_feature_source("top_trader_account_ratio", source)
            except Exception:
                cached = self._read_existing_feature_cache(ratio_cache, metadata_file)
                if cached is not None:
                    ratio_frame, source = cached
                    self._set_feature_source("top_trader_account_ratio", source)
                else:
                    ratio_frame = self._neutral_top_trader_account_ratio(frame)
                    ratio_frame.to_csv(ratio_cache, index=False)
                    self._write_feature_cache_metadata(metadata_file, symbol, "top_trader_account_ratio", lookback_days, "neutral_fallback")
                    self._set_feature_source("top_trader_account_ratio", "neutral_fallback")

        prepared = ratio_frame.copy()
        prepared["timestamp"] = pd.to_datetime(prepared["timestamp"], unit="ms", utc=True)
        for column in ("top_long_short_ratio", "top_long_account", "top_short_account"):
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared = prepared.dropna().sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")

        enriched = frame.copy()
        ratio = prepared["top_long_short_ratio"].reindex(enriched.index, method="ffill")
        enriched["top_trader_long_short_ratio"] = ratio.ffill().fillna(1.0)
        enriched["top_trader_long_account_share"] = prepared["top_long_account"].reindex(enriched.index, method="ffill").ffill().fillna(0.5)
        enriched["top_trader_short_account_share"] = prepared["top_short_account"].reindex(enriched.index, method="ffill").ffill().fillna(0.5)
        log_ratio = np.log(enriched["top_trader_long_short_ratio"].clip(lower=1e-6))
        enriched["top_trader_long_short_log_ratio"] = log_ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        enriched["top_trader_long_short_ratio_change"] = (
            enriched["top_trader_long_short_ratio"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )
        return enriched

    def _download_klines(self, symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
        if interval not in INTERVAL_TO_MINUTES:
            raise ValueError(f"Unsupported interval: {interval}")

        end_time = int(time.time() * 1000)
        start_time = end_time - lookback_days * 24 * 60 * 60 * 1000
        rows: list[list[object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_klines(symbol=symbol, interval=interval, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_open_time = int(batch[-1][0])
            next_cursor = last_open_time + INTERVAL_TO_MINUTES[interval] * 60 * 1000
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 1000:
                break

        if not rows:
            raise RuntimeError("No data returned from Binance")

        return pd.DataFrame(rows, columns=KLINE_COLUMNS)

    def _request_klines(self, symbol: str, interval: str, start_time: int, end_time: int) -> list[list[object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_FAPI_URL,
                    params={
                        "symbol": symbol.upper(),
                        "interval": interval,
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 1000,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download klines after {self.max_retries} attempts") from last_error

    def _download_funding_rates(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end_time = int(time.time() * 1000)
        start_time = end_time - lookback_days * 24 * 60 * 60 * 1000
        rows: list[dict[str, object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_funding(symbol=symbol, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_funding_time = int(batch[-1]["fundingTime"])
            next_cursor = last_funding_time + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 1000:
                break
        if not rows:
            raise RuntimeError("No funding data returned from Binance")
        return pd.DataFrame(
            {
                "funding_time": [row["fundingTime"] for row in rows],
                "funding_rate": [row["fundingRate"] for row in rows],
            }
        )

    def _download_open_interest(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end_time = int(time.time() * 1000)
        capped_lookback_days = min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS)
        start_time = end_time - capped_lookback_days * 24 * 60 * 60 * 1000
        rows: list[dict[str, object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_open_interest(symbol=symbol, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]["timestamp"])
            next_cursor = last_ts + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 500:
                break
        if not rows:
            raise RuntimeError("No open interest data returned from Binance")
        return pd.DataFrame(
            {
                "timestamp": [row["timestamp"] for row in rows],
                "sum_open_interest": [row["sumOpenInterest"] for row in rows],
                "sum_open_interest_value": [row["sumOpenInterestValue"] for row in rows],
            }
        )

    def _download_premium_index(self, symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
        end_time = int(time.time() * 1000)
        start_time = end_time - lookback_days * 24 * 60 * 60 * 1000
        rows: list[list[object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_premium_index(symbol=symbol, interval=interval, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_open_time = int(batch[-1][0])
            next_cursor = last_open_time + INTERVAL_TO_MINUTES[interval] * 60 * 1000
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 1500:
                break
        if not rows:
            raise RuntimeError("No premium index data returned from Binance")
        return pd.DataFrame(
            {
                "open_time": [row[0] for row in rows],
                "premium_open": [row[1] for row in rows],
                "premium_high": [row[2] for row in rows],
                "premium_low": [row[3] for row in rows],
                "premium_close": [row[4] for row in rows],
            }
        )

    def _download_top_trader_account_ratio(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end_time = int(time.time() * 1000)
        capped_lookback_days = min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS)
        start_time = end_time - capped_lookback_days * 24 * 60 * 60 * 1000
        rows: list[dict[str, object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_top_trader_account_ratio(symbol=symbol, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]["timestamp"])
            next_cursor = last_ts + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 500:
                break
        if not rows:
            raise RuntimeError("No top trader account ratio data returned from Binance")
        return pd.DataFrame(
            {
                "timestamp": [row["timestamp"] for row in rows],
                "top_long_short_ratio": [row["longShortRatio"] for row in rows],
                "top_long_account": [row["longAccount"] for row in rows],
                "top_short_account": [row["shortAccount"] for row in rows],
            }
        )

    def _request_funding(self, symbol: str, start_time: int, end_time: int) -> list[dict[str, object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_FUNDING_URL,
                    params={
                        "symbol": symbol.upper(),
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 1000,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download funding after {self.max_retries} attempts") from last_error

    def _request_open_interest(self, symbol: str, start_time: int, end_time: int) -> list[dict[str, object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_OPEN_INTEREST_URL,
                    params={
                        "symbol": symbol.upper(),
                        "period": "1h",
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 500,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download open interest after {self.max_retries} attempts") from last_error

    def _download_global_long_short_ratio(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        end_time = int(time.time() * 1000)
        capped_lookback_days = min(lookback_days, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS)
        start_time = end_time - capped_lookback_days * 24 * 60 * 60 * 1000
        rows: list[dict[str, object]] = []
        cursor = start_time
        while cursor < end_time:
            batch = self._request_global_long_short_ratio(symbol=symbol, start_time=cursor, end_time=end_time)
            if not batch:
                break
            rows.extend(batch)
            last_ts = int(batch[-1]["timestamp"])
            next_cursor = last_ts + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(batch) < 500:
                break
        if not rows:
            raise RuntimeError("No long/short ratio data returned from Binance")
        return pd.DataFrame(
            {
                "timestamp": [row["timestamp"] for row in rows],
                "long_short_ratio": [row["longShortRatio"] for row in rows],
                "long_account": [row["longAccount"] for row in rows],
                "short_account": [row["shortAccount"] for row in rows],
            }
        )

    def _request_global_long_short_ratio(self, symbol: str, start_time: int, end_time: int) -> list[dict[str, object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_GLOBAL_LONG_SHORT_RATIO_URL,
                    params={
                        "symbol": symbol.upper(),
                        "period": "1h",
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 500,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download global long/short ratio after {self.max_retries} attempts") from last_error

    def _request_premium_index(self, symbol: str, interval: str, start_time: int, end_time: int) -> list[list[object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_PREMIUM_INDEX_KLINES_URL,
                    params={
                        "symbol": symbol.upper(),
                        "interval": interval,
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 1500,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download premium index after {self.max_retries} attempts") from last_error

    def _request_top_trader_account_ratio(self, symbol: str, start_time: int, end_time: int) -> list[dict[str, object]]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    BINANCE_TOP_TRADER_ACCOUNT_RATIO_URL,
                    params={
                        "symbol": symbol.upper(),
                        "period": "1h",
                        "startTime": start_time,
                        "endTime": end_time,
                        "limit": 500,
                    },
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict):
                    raise RuntimeError(f"Unexpected Binance response: {payload}")
                return payload
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Failed to download top trader account ratio after {self.max_retries} attempts") from last_error

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        prepared = frame.copy()
        prepared["open_time"] = pd.to_datetime(prepared["open_time"], unit="ms", utc=True)
        numeric_cols = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_asset_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
        for col in numeric_cols:
            prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
        prepared = prepared[
            [
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_asset_volume",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
            ]
        ]
        prepared = prepared.dropna().drop_duplicates(subset=["open_time"]).sort_values("open_time")
        prepared = prepared.rename(columns={"open_time": "timestamp"}).set_index("timestamp")
        prepared["taker_sell_base_asset_volume"] = (prepared["volume"] - prepared["taker_buy_base_asset_volume"]).clip(lower=0.0)
        prepared["taker_buy_ratio"] = (
            prepared["taker_buy_base_asset_volume"] / prepared["volume"].replace(0.0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).fillna(0.5)
        prepared["taker_flow_imbalance"] = (prepared["taker_buy_ratio"] - 0.5) * 2.0
        return prepared

    def _write_cache_metadata(
        self,
        metadata_file: Path,
        symbol: str,
        interval: str,
        lookback_days: int,
        source: str,
    ) -> None:
        payload = {
            "symbol": symbol.upper(),
            "interval": interval,
            "lookback_days": lookback_days,
            "source": source,
            "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
        }
        metadata_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _read_cache_source(self, metadata_file: Path) -> str:
        if not metadata_file.exists():
            return "cache_unknown"
        try:
            payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return "cache_unknown"
        source = payload.get("source", "cache_unknown")
        return f"cache_{source}" if not str(source).startswith("cache_") else str(source)

    @staticmethod
    def _feature_metadata_file(cache_file: Path) -> Path:
        return cache_file.with_suffix(".meta.json")

    def _write_feature_cache_metadata(
        self,
        metadata_file: Path,
        symbol: str,
        feature: str,
        lookback_days: int,
        source: str,
        coverage_lookback_days: int | None = None,
    ) -> None:
        payload = {
            "symbol": symbol.upper(),
            "feature": feature,
            "lookback_days": lookback_days,
            "source": source,
            "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
        }
        if coverage_lookback_days is not None:
            payload["coverage_lookback_days"] = coverage_lookback_days
        metadata_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _set_feature_source(self, feature: str, source: str) -> None:
        self.last_feature_sources[feature] = source

    def _historical_endpoint_source(self, lookback_days: int) -> str:
        if lookback_days > LATEST_DATA_ENDPOINT_LOOKBACK_DAYS:
            return "binance_partial"
        return "binance"

    def _synthetic_klines(self, interval: str, lookback_days: int) -> pd.DataFrame:
        periods_per_day = int((24 * 60) / INTERVAL_TO_MINUTES[interval])
        periods = max(periods_per_day * lookback_days, 500)
        end = pd.Timestamp.utcnow().floor(interval.lower())
        idx = pd.date_range(end=end, periods=periods, freq=interval.lower(), tz="UTC")

        rng = np.random.default_rng(7)
        drift = 0.00015
        cycle = 0.0012 * np.sin(np.linspace(0, 18 * np.pi, periods))
        noise = rng.normal(0.0, 0.0035, periods)
        returns = drift + cycle + noise
        close = 100 * np.exp(np.cumsum(returns))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * (1 + rng.uniform(0.0002, 0.002, periods))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.0002, 0.002, periods))
        volume = rng.lognormal(mean=10.0, sigma=0.2, size=periods)

        synthetic = pd.DataFrame(
            {
                "open_time": (idx.view("int64") // 1_000_000).astype("int64"),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_asset_volume": volume * close,
                "taker_buy_base_asset_volume": volume * np.clip(0.5 + cycle, 0.1, 0.9),
                "taker_buy_quote_asset_volume": volume * np.clip(0.5 + cycle, 0.1, 0.9) * close,
            }
        )
        return synthetic

    def _synthetic_funding_rates(self, index: pd.Index) -> pd.DataFrame:
        funding_idx = pd.date_range(index.min(), index.max(), freq="8h", tz="UTC")
        rng = np.random.default_rng(11)
        rates = rng.normal(0.0, 0.00005, len(funding_idx))
        return pd.DataFrame(
            {
                "funding_time": (funding_idx.view("int64") // 1_000_000).astype("int64"),
                "funding_rate": rates,
            }
        )

    def _synthetic_open_interest(self, frame: pd.DataFrame) -> pd.DataFrame:
        idx = frame.index
        base = np.linspace(100_000, 150_000, len(idx))
        perturb = np.sin(np.linspace(0, 12 * np.pi, len(idx))) * 3_000
        oi = base + perturb
        oi_value = oi * frame["close"].to_numpy()
        return pd.DataFrame(
            {
                "timestamp": (idx.view("int64") // 1_000_000).astype("int64"),
                "sum_open_interest": oi,
                "sum_open_interest_value": oi_value,
            }
        )

    def _synthetic_global_long_short_ratio(self, frame: pd.DataFrame) -> pd.DataFrame:
        idx = frame.index
        cycle = 0.08 * np.sin(np.linspace(0, 10 * np.pi, len(idx)))
        long_share = np.clip(0.5 + cycle, 0.35, 0.65)
        short_share = 1.0 - long_share
        ratio = long_share / np.clip(short_share, 1e-6, None)
        return pd.DataFrame(
            {
                "timestamp": (idx.view("int64") // 1_000_000).astype("int64"),
                "long_short_ratio": ratio,
                "long_account": long_share,
                "short_account": short_share,
            }
        )

    def _synthetic_premium_index(self, frame: pd.DataFrame) -> pd.DataFrame:
        idx = frame.index
        cycle = 0.00025 * np.sin(np.linspace(0, 14 * np.pi, len(idx)))
        shock = 0.0001 * np.sign(frame["close"].pct_change().fillna(0.0)).to_numpy()
        premium = cycle + shock
        return pd.DataFrame(
            {
                "open_time": (idx.view("int64") // 1_000_000).astype("int64"),
                "premium_open": np.r_[premium[0], premium[:-1]],
                "premium_high": premium + 0.00005,
                "premium_low": premium - 0.00005,
                "premium_close": premium,
            }
        )

    def _neutral_top_trader_account_ratio(self, frame: pd.DataFrame) -> pd.DataFrame:
        idx = frame.index
        return pd.DataFrame(
            {
                "timestamp": (idx.view("int64") // 1_000_000).astype("int64"),
                "top_long_short_ratio": np.ones(len(idx)),
                "top_long_account": np.full(len(idx), 0.5),
                "top_short_account": np.full(len(idx), 0.5),
            }
        )
