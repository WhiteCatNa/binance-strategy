from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .data import MarketDataLoader
from .optimizer import _rolling_windows


DEFAULT_PATTERN_HORIZONS = (1, 4, 12, 24)
DEFAULT_MIN_OBSERVATIONS = 80


def build_kline_volume_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    close = data["close"].astype(float)
    volume = data["volume"].astype(float)

    price_range = (high - low).replace(0.0, np.nan)
    body = close - open_
    abs_body = body.abs()
    body_to_range = (abs_body / price_range).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    close_location = ((close - low) / price_range).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low
    upper_wick_ratio = (upper_wick / price_range).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lower_wick_ratio = (lower_wick / price_range).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rolling_body_q70 = abs_body.rolling(96, min_periods=24).quantile(0.70).shift(1)
    rolling_body_q30 = abs_body.rolling(96, min_periods=24).quantile(0.30).shift(1)
    rolling_range_q80 = price_range.rolling(96, min_periods=24).quantile(0.80).shift(1)
    rolling_volume_median = volume.rolling(96, min_periods=24).median().shift(1)
    rolling_volume_q80 = volume.rolling(96, min_periods=24).quantile(0.80).shift(1)
    rolling_volume_q95 = volume.rolling(96, min_periods=24).quantile(0.95).shift(1)
    rolling_high = high.rolling(48, min_periods=12).max().shift(1)
    rolling_low = low.rolling(48, min_periods=12).min().shift(1)

    taker_buy_ratio = data.get("taker_buy_ratio", pd.Series(0.5, index=data.index)).astype(float).fillna(0.5)

    features = pd.DataFrame(index=data.index)
    features["return_1"] = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    features["body_to_range"] = body_to_range
    features["close_location"] = close_location
    features["upper_wick_ratio"] = upper_wick_ratio
    features["lower_wick_ratio"] = lower_wick_ratio
    features["volume_ratio"] = (volume / rolling_volume_median).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    features["taker_buy_ratio"] = taker_buy_ratio
    features["candle_direction"] = np.select(
        [body_to_range <= 0.15, body > 0.0, body < 0.0],
        ["doji", "bullish", "bearish"],
        default="doji",
    )
    features["body_size"] = np.select(
        [abs_body >= rolling_body_q70, abs_body <= rolling_body_q30],
        ["large_body", "small_body"],
        default="normal_body",
    )
    features["volume_regime"] = np.select(
        [volume >= rolling_volume_q95, volume >= rolling_volume_q80, volume < rolling_volume_median],
        ["volume_climax", "high_volume", "low_volume"],
        default="normal_volume",
    )
    features["taker_flow_bucket"] = np.select(
        [taker_buy_ratio >= 0.62, taker_buy_ratio <= 0.38],
        ["buyer_dominant", "seller_dominant"],
        default="balanced_flow",
    )
    features["wick_shape"] = np.select(
        [upper_wick_ratio >= 0.45, lower_wick_ratio >= 0.45],
        ["long_upper_wick", "long_lower_wick"],
        default="balanced_wick",
    )
    features["range_regime"] = np.where(price_range >= rolling_range_q80, "range_expansion", "normal_range")
    features["breakout_state"] = np.select(
        [close > rolling_high, close < rolling_low],
        ["up_breakout", "down_breakout"],
        default="inside_range",
    )

    high_volume = features["volume_regime"].isin(["high_volume", "volume_climax"])
    large_body = features["body_size"].eq("large_body")
    features["bullish_large_body_high_volume"] = (
        features["candle_direction"].eq("bullish") & large_body & high_volume & (close_location >= 0.65)
    )
    features["bearish_large_body_high_volume"] = (
        features["candle_direction"].eq("bearish") & large_body & high_volume & (close_location <= 0.35)
    )
    features["long_upper_wick_high_volume"] = features["wick_shape"].eq("long_upper_wick") & high_volume
    features["long_lower_wick_high_volume"] = features["wick_shape"].eq("long_lower_wick") & high_volume
    features["buyer_climax_up_bar"] = (
        features["candle_direction"].eq("bullish")
        & features["volume_regime"].eq("volume_climax")
        & features["taker_flow_bucket"].eq("buyer_dominant")
    )
    features["seller_climax_down_bar"] = (
        features["candle_direction"].eq("bearish")
        & features["volume_regime"].eq("volume_climax")
        & features["taker_flow_bucket"].eq("seller_dominant")
    )
    return features


def mine_kline_volume_patterns_for_frame(
    frame: pd.DataFrame,
    symbol: str,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    data_source: str = "unknown",
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> pd.DataFrame:
    features = build_kline_volume_features(frame)
    close = frame["close"].astype(float)
    rows: list[dict[str, object]] = []
    pattern_masks = _pattern_masks(features)

    for horizon in horizons:
        forward_return = close.shift(-horizon) / close - 1.0
        baseline = forward_return.dropna()
        baseline_mean = float(baseline.mean()) if not baseline.empty else 0.0
        baseline_win_rate = float((baseline > 0.0).mean()) if not baseline.empty else 0.0
        for family, name, mask in pattern_masks:
            sample = forward_return.loc[mask].dropna()
            observations = int(sample.shape[0])
            mean_return = float(sample.mean()) if observations else 0.0
            median_return = float(sample.median()) if observations else 0.0
            std_return = float(sample.std(ddof=1)) if observations > 1 else 0.0
            t_stat = float(mean_return / (std_return / np.sqrt(observations))) if std_return > 0.0 and observations > 1 else 0.0
            win_rate = float((sample > 0.0).mean()) if observations else 0.0
            edge_vs_baseline = mean_return - baseline_mean
            rows.append(
                {
                    "symbol": symbol,
                    "pattern_family": family,
                    "pattern_name": name,
                    "horizon_bars": int(horizon),
                    "observations": observations,
                    "baseline_mean_forward_return": baseline_mean,
                    "mean_forward_return": mean_return,
                    "median_forward_return": median_return,
                    "edge_vs_baseline": edge_vs_baseline,
                    "win_rate": win_rate,
                    "baseline_win_rate": baseline_win_rate,
                    "t_stat": t_stat,
                    "mean_abs_forward_return": float(sample.abs().mean()) if observations else 0.0,
                    "edge_direction": _edge_direction(edge_vs_baseline, t_stat),
                    "status": "sufficient_sample" if observations >= min_observations else "thin_sample",
                    "promotion_status": "candidate_only",
                    "data_source": data_source,
                }
            )
    return pd.DataFrame(rows)


def build_kline_volume_pattern_table(
    config: BacktestConfig,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    refresh_data: bool = False,
) -> pd.DataFrame:
    config.ensure_directories()
    loader = MarketDataLoader(config.cache_dir)
    rows: list[pd.DataFrame] = []
    symbols = tuple(dict.fromkeys((config.symbol,) + tuple(config.symbols)))
    for symbol in symbols:
        frame = loader.load_klines(symbol, config.interval, config.lookback_days, refresh=refresh_data)
        rows.append(
            mine_kline_volume_patterns_for_frame(
                frame,
                symbol=symbol,
                horizons=horizons,
                data_source=loader.current_data_source_label(),
                min_observations=min_observations,
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_kline_volume_pattern_report(
    config: BacktestConfig,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path, Path]:
    config.ensure_directories()
    table = build_kline_volume_pattern_table(
        config,
        horizons=horizons,
        min_observations=min_observations,
        refresh_data=refresh_data,
    )
    stem = f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_volume_patterns"
    csv_path = config.results_dir / f"{stem}.csv"
    json_path = config.results_dir / f"{stem}.json"
    md_path = config.results_dir / f"{stem}.md"
    png_path = config.results_dir / f"{stem}.png"

    table.to_csv(csv_path, index=False)
    json_path.write_text(table.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_patterns_to_markdown(table, config, horizons, min_observations), encoding="utf-8")
    _write_pattern_chart(table, png_path)
    return csv_path, json_path, md_path, png_path


def kline_volume_pattern_walk_forward_validation(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    top_n: int = 5,
    refresh_data: bool = False,
) -> pd.DataFrame:
    config.ensure_directories()
    loader = MarketDataLoader(config.cache_dir)
    symbols = tuple(dict.fromkeys((config.symbol,) + tuple(config.symbols)))
    full_frames: dict[str, pd.DataFrame] = {
        symbol: loader.load_klines(symbol, config.interval, config.lookback_days, refresh=refresh_data)
        for symbol in symbols
    }
    data_sources = {symbol: loader.current_data_source_label() for symbol in symbols}
    rows: list[dict[str, object]] = []
    for window_idx, window in enumerate(_rolling_windows(config, train_days, test_days)):
        train_tables = []
        test_tables = []
        for symbol, frame in full_frames.items():
            train_frame = _slice_time_window(frame, window["train_start"], window["train_end"])
            test_frame = _slice_time_window(frame, window["test_start"], window["test_end"])
            if train_frame.empty or test_frame.empty:
                continue
            train_tables.append(
                mine_kline_volume_patterns_for_frame(
                    train_frame,
                    symbol=symbol,
                    horizons=horizons,
                    data_source=data_sources.get(symbol, "unknown"),
                    min_observations=min_observations,
                )
            )
            test_tables.append(
                mine_kline_volume_patterns_for_frame(
                    test_frame,
                    symbol=symbol,
                    horizons=horizons,
                    data_source=data_sources.get(symbol, "unknown"),
                    min_observations=max(5, min_observations // 3),
                )
            )
        train_table = pd.concat(train_tables, ignore_index=True) if train_tables else pd.DataFrame()
        test_table = pd.concat(test_tables, ignore_index=True) if test_tables else pd.DataFrame()
        selected = _select_pattern_candidates(train_table, min_observations=min_observations, top_n=top_n)
        evaluated = _evaluate_selected_patterns(selected, test_table)
        min_test_observations = max(5, min_observations // 3)
        summary = _summarize_wfo_window(window_idx + 1, window, train_days, test_days, selected, evaluated, min_test_observations)
        rows.append(summary)
    return pd.DataFrame(rows)


def write_kline_volume_pattern_wfo_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    top_n: int = 5,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path, Path]:
    config.ensure_directories()
    report = kline_volume_pattern_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        horizons=horizons,
        min_observations=min_observations,
        top_n=top_n,
        refresh_data=refresh_data,
    )
    stem = f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_volume_pattern_wfo"
    csv_path = config.results_dir / f"{stem}.csv"
    json_path = config.results_dir / f"{stem}.json"
    md_path = config.results_dir / f"{stem}.md"
    png_path = config.results_dir / f"{stem}.png"
    report.to_csv(csv_path, index=False)
    json_path.write_text(report.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_pattern_wfo_to_markdown(report, train_days, test_days, horizons, min_observations, top_n), encoding="utf-8")
    _write_pattern_wfo_chart(report, png_path)
    return csv_path, json_path, md_path, png_path


def build_pattern_stability_table(wfo_report: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    oos_rows: list[dict[str, object]] = []
    if wfo_report.empty or "selected_patterns" not in wfo_report:
        return pd.DataFrame(rows)
    total_windows = int(wfo_report["window_index"].nunique()) if "window_index" in wfo_report else int(len(wfo_report))
    for item in wfo_report.to_dict(orient="records"):
        window_index = int(item.get("window_index", 0))
        try:
            selected_patterns = json.loads(str(item.get("selected_patterns", "[]")))
        except json.JSONDecodeError:
            selected_patterns = []
        for selected in selected_patterns:
            rows.append(
                {
                    "window_index": window_index,
                    "symbol": str(selected.get("symbol", "")),
                    "pattern_name": str(selected.get("pattern", "")),
                    "horizon_bars": int(selected.get("horizon_bars", 0)),
                    "direction": str(selected.get("direction", "")),
                    "train_edge": float(selected.get("train_edge", 0.0)),
                    "train_t_stat": float(selected.get("train_t_stat", 0.0)),
                }
            )
        try:
            evaluated_patterns = json.loads(str(item.get("evaluated_patterns", "[]")))
        except json.JSONDecodeError:
            evaluated_patterns = []
        for evaluated in evaluated_patterns:
            test_observations = int(evaluated.get("test_observations", 0))
            oos_rows.append(
                {
                    "window_index": window_index,
                    "symbol": str(evaluated.get("symbol", "")),
                    "pattern_name": str(evaluated.get("pattern", "")),
                    "horizon_bars": int(evaluated.get("horizon_bars", 0)),
                    "direction": str(evaluated.get("direction", "")),
                    "test_observations": test_observations,
                    "directional_test_edge": float(evaluated.get("directional_test_edge", 0.0)),
                    "direction_holds": bool(evaluated.get("direction_holds", False)),
                    "valid_test": bool(evaluated.get("valid_test", test_observations > 0)),
                }
            )
    if not rows:
        return pd.DataFrame(rows)
    selected_table = pd.DataFrame(rows)
    group_cols = ["symbol", "pattern_name", "horizon_bars", "direction"]
    grouped = selected_table.groupby(group_cols, sort=False)
    stability = grouped.agg(
        selected_window_count=("window_index", "nunique"),
        first_selected_window=("window_index", "min"),
        last_selected_window=("window_index", "max"),
        mean_train_edge=("train_edge", "mean"),
        median_train_edge=("train_edge", "median"),
        mean_abs_train_edge=("train_edge", lambda series: float(series.abs().mean())),
        mean_abs_train_t_stat=("train_t_stat", lambda series: float(series.abs().mean())),
    ).reset_index()
    stability["total_wfo_windows"] = total_windows
    stability["selection_frequency"] = stability["selected_window_count"] / max(total_windows, 1)
    if oos_rows:
        oos_table = pd.DataFrame(oos_rows)
        oos_grouped = oos_table.groupby(group_cols, sort=False).agg(
            oos_evaluated_window_count=("window_index", "nunique"),
            valid_oos_window_count=("valid_test", "sum"),
            oos_direction_hold_count=("direction_holds", "sum"),
            mean_directional_test_edge=("directional_test_edge", "mean"),
            median_directional_test_edge=("directional_test_edge", "median"),
            mean_test_observations=("test_observations", "mean"),
        ).reset_index()
        stability = stability.merge(oos_grouped, on=group_cols, how="left")
    else:
        stability["oos_evaluated_window_count"] = 0
        stability["valid_oos_window_count"] = 0
        stability["oos_direction_hold_count"] = 0
        stability["mean_directional_test_edge"] = 0.0
        stability["median_directional_test_edge"] = 0.0
        stability["mean_test_observations"] = 0.0
    fill_values = {
        "oos_evaluated_window_count": 0,
        "valid_oos_window_count": 0,
        "oos_direction_hold_count": 0,
        "mean_directional_test_edge": 0.0,
        "median_directional_test_edge": 0.0,
        "mean_test_observations": 0.0,
    }
    stability = stability.fillna(value=fill_values)
    for column in ("oos_evaluated_window_count", "valid_oos_window_count", "oos_direction_hold_count"):
        stability[column] = stability[column].astype(int)
    stability["oos_direction_hold_ratio"] = (
        stability["oos_direction_hold_count"] / stability["valid_oos_window_count"].replace(0, np.nan)
    ).fillna(0.0)
    stability["candidate_status"] = np.where(
        (stability["selected_window_count"] >= 2)
        & (stability["selection_frequency"] >= 0.25)
        & (stability["valid_oos_window_count"] >= 2)
        & (stability["oos_direction_hold_ratio"] >= 0.60)
        & (stability["mean_directional_test_edge"] > 0.0),
        "factor_candidate_needs_portfolio_wfo",
        "unstable_research_only",
    )
    stability["_candidate_rank"] = np.where(stability["candidate_status"].eq("factor_candidate_needs_portfolio_wfo"), 1, 0)
    return stability.sort_values(
        [
            "_candidate_rank",
            "selected_window_count",
            "oos_direction_hold_ratio",
            "mean_directional_test_edge",
            "mean_abs_train_edge",
        ],
        ascending=False,
    ).drop(columns=["_candidate_rank"]).reset_index(drop=True)


def write_kline_volume_pattern_stability_report(
    config: BacktestConfig,
    train_days: int,
    test_days: int,
    horizons: tuple[int, ...] = DEFAULT_PATTERN_HORIZONS,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    top_n: int = 5,
    refresh_data: bool = False,
) -> tuple[Path, Path, Path]:
    config.ensure_directories()
    wfo_report = kline_volume_pattern_walk_forward_validation(
        config,
        train_days=train_days,
        test_days=test_days,
        horizons=horizons,
        min_observations=min_observations,
        top_n=top_n,
        refresh_data=refresh_data,
    )
    stability = build_pattern_stability_table(wfo_report)
    stem = f"{config.symbol.lower()}_{config.interval}_{config.strategy_profile}_kline_volume_pattern_stability"
    csv_path = config.results_dir / f"{stem}.csv"
    json_path = config.results_dir / f"{stem}.json"
    md_path = config.results_dir / f"{stem}.md"
    stability.to_csv(csv_path, index=False)
    json_path.write_text(stability.to_json(orient="records", indent=2), encoding="utf-8")
    md_path.write_text(_pattern_stability_to_markdown(stability, train_days, test_days, horizons, min_observations, top_n), encoding="utf-8")
    return csv_path, json_path, md_path


def _pattern_masks(features: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    masks: list[tuple[str, str, pd.Series]] = [
        ("candle", f"candle_direction={label}", features["candle_direction"].eq(label))
        for label in ("bullish", "bearish", "doji")
    ]
    masks.extend(
        ("volume", f"volume_regime={label}", features["volume_regime"].eq(label))
        for label in ("volume_climax", "high_volume", "low_volume")
    )
    masks.extend(
        ("taker_flow", f"taker_flow={label}", features["taker_flow_bucket"].eq(label))
        for label in ("buyer_dominant", "seller_dominant", "balanced_flow")
    )
    masks.extend(
        ("wick", f"wick_shape={label}", features["wick_shape"].eq(label))
        for label in ("long_upper_wick", "long_lower_wick")
    )
    masks.extend(
        [
            ("breakout", "up_breakout_high_volume", features["breakout_state"].eq("up_breakout") & features["volume_regime"].isin(["high_volume", "volume_climax"])),
            (
                "breakout",
                "down_breakout_high_volume",
                features["breakout_state"].eq("down_breakout") & features["volume_regime"].isin(["high_volume", "volume_climax"]),
            ),
            ("compound", "bullish_large_body_high_volume", features["bullish_large_body_high_volume"]),
            ("compound", "bearish_large_body_high_volume", features["bearish_large_body_high_volume"]),
            ("compound", "long_upper_wick_high_volume", features["long_upper_wick_high_volume"]),
            ("compound", "long_lower_wick_high_volume", features["long_lower_wick_high_volume"]),
            ("compound", "buyer_climax_up_bar", features["buyer_climax_up_bar"]),
            ("compound", "seller_climax_down_bar", features["seller_climax_down_bar"]),
        ]
    )
    return masks


def _slice_time_window(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    index = pd.DatetimeIndex(frame.index)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    mask = (index >= start_ts) & (index < end_ts)
    return frame.loc[mask].copy()


def _select_pattern_candidates(train_table: pd.DataFrame, min_observations: int, top_n: int) -> pd.DataFrame:
    if train_table.empty:
        return train_table
    eligible = train_table.loc[
        (train_table["observations"].astype(int) >= min_observations)
        & train_table["edge_direction"].isin(["long_candidate", "short_candidate"])
    ].copy()
    if eligible.empty:
        return eligible
    eligible["selection_score"] = eligible["edge_vs_baseline"].astype(float).abs() * eligible["t_stat"].astype(float).abs()
    return eligible.sort_values(["selection_score", "observations"], ascending=False).head(top_n).copy()


def _evaluate_selected_patterns(selected: pd.DataFrame, test_table: pd.DataFrame) -> pd.DataFrame:
    if selected.empty or test_table.empty:
        return pd.DataFrame()
    key_columns = ["symbol", "pattern_family", "pattern_name", "horizon_bars"]
    selected_view = selected.loc[
        :,
        key_columns + ["edge_direction", "edge_vs_baseline", "mean_forward_return", "observations", "t_stat"],
    ].rename(
        columns={
            "edge_direction": "train_edge_direction",
            "edge_vs_baseline": "train_edge_vs_baseline",
            "mean_forward_return": "train_mean_forward_return",
            "observations": "train_observations",
            "t_stat": "train_t_stat",
        }
    )
    test_view = test_table.loc[
        :,
        key_columns + ["edge_vs_baseline", "mean_forward_return", "observations", "t_stat", "win_rate", "data_source"],
    ].rename(
        columns={
            "edge_vs_baseline": "test_edge_vs_baseline",
            "mean_forward_return": "test_mean_forward_return",
            "observations": "test_observations",
            "t_stat": "test_t_stat",
            "win_rate": "test_win_rate",
            "data_source": "test_data_source",
        }
    )
    evaluated = selected_view.merge(test_view, on=key_columns, how="left")
    evaluated["test_edge_vs_baseline"] = evaluated["test_edge_vs_baseline"].fillna(0.0)
    evaluated["test_t_stat"] = evaluated["test_t_stat"].fillna(0.0)
    evaluated["test_observations"] = evaluated["test_observations"].fillna(0).astype(int)
    expected_sign = np.where(evaluated["train_edge_direction"].eq("long_candidate"), 1.0, -1.0)
    evaluated["directional_test_edge"] = evaluated["test_edge_vs_baseline"].astype(float) * expected_sign
    evaluated["direction_holds"] = evaluated["directional_test_edge"] > 0.0
    return evaluated


def _summarize_wfo_window(
    window_index: int,
    window: dict[str, str],
    train_days: int,
    test_days: int,
    selected: pd.DataFrame,
    evaluated: pd.DataFrame,
    min_test_observations: int,
) -> dict[str, object]:
    selected_count = int(len(selected))
    valid_evaluated = evaluated.loc[evaluated["test_observations"].astype(int) >= min_test_observations].copy() if not evaluated.empty else evaluated
    evaluated_count = int(len(valid_evaluated))
    missing_test_count = int(len(evaluated) - len(valid_evaluated)) if not evaluated.empty else 0
    test_pass_count = int(valid_evaluated["direction_holds"].sum()) if not valid_evaluated.empty else 0
    selected_patterns = []
    if not selected.empty:
        for item in selected.to_dict(orient="records"):
            selected_patterns.append(
                {
                    "symbol": item["symbol"],
                    "pattern": item["pattern_name"],
                    "horizon_bars": int(item["horizon_bars"]),
                    "direction": item["edge_direction"],
                    "train_edge": float(item["edge_vs_baseline"]),
                    "train_t_stat": float(item["t_stat"]),
                }
            )
    evaluated_patterns = []
    if not evaluated.empty:
        for item in evaluated.to_dict(orient="records"):
            test_observations = int(item.get("test_observations", 0))
            evaluated_patterns.append(
                {
                    "symbol": item["symbol"],
                    "pattern": item["pattern_name"],
                    "horizon_bars": int(item["horizon_bars"]),
                    "direction": item["train_edge_direction"],
                    "test_observations": test_observations,
                    "test_edge_vs_baseline": float(item.get("test_edge_vs_baseline", 0.0)),
                    "directional_test_edge": float(item.get("directional_test_edge", 0.0)),
                    "test_t_stat": float(item.get("test_t_stat", 0.0)),
                    "direction_holds": bool(item.get("direction_holds", False)),
                    "valid_test": bool(test_observations >= min_test_observations),
                }
            )
    return {
        "window_index": window_index,
        "train_start": window["train_start"],
        "train_end": window["train_end"],
        "test_start": window["test_start"],
        "test_end": window["test_end"],
        "train_days": train_days,
        "test_days": test_days,
        "selected_pattern_count": selected_count,
        "evaluated_pattern_count": evaluated_count,
        "missing_or_thin_test_pattern_count": missing_test_count,
        "min_test_observations": min_test_observations,
        "selected_patterns": json.dumps(selected_patterns),
        "evaluated_patterns": json.dumps(evaluated_patterns),
        "train_mean_edge": float(selected["edge_vs_baseline"].astype(float).mean()) if selected_count else 0.0,
        "train_mean_abs_edge": float(selected["edge_vs_baseline"].astype(float).abs().mean()) if selected_count else 0.0,
        "train_mean_abs_t_stat": float(selected["t_stat"].astype(float).abs().mean()) if selected_count else 0.0,
        "test_mean_edge": float(valid_evaluated["test_edge_vs_baseline"].astype(float).mean()) if evaluated_count else 0.0,
        "test_mean_directional_edge": float(valid_evaluated["directional_test_edge"].astype(float).mean()) if evaluated_count else 0.0,
        "test_mean_abs_t_stat": float(valid_evaluated["test_t_stat"].astype(float).abs().mean()) if evaluated_count else 0.0,
        "test_direction_hold_ratio": float(test_pass_count / evaluated_count) if evaluated_count else 0.0,
        "test_passes_train_direction": bool(evaluated_count > 0 and test_pass_count >= max(1, int(np.ceil(evaluated_count * 0.60)))),
        "promotion_status": "research_candidate_only",
    }


def _edge_direction(edge_vs_baseline: float, t_stat: float) -> str:
    if edge_vs_baseline > 0.0 and t_stat > 0.5:
        return "long_candidate"
    if edge_vs_baseline < 0.0 and t_stat < -0.5:
        return "short_candidate"
    return "neutral"


def _patterns_to_markdown(
    table: pd.DataFrame,
    config: BacktestConfig,
    horizons: tuple[int, ...],
    min_observations: int,
) -> str:
    lines = [
        "# Kline Volume Pattern Mining",
        "",
        "This report mines candidate relationships between current-bar K-line/volume/taker-flow shapes and later returns. It is research evidence only; no pattern is promoted until it passes walk-forward validation.",
        "",
        f"- Symbol universe: {', '.join(tuple(dict.fromkeys((config.symbol,) + tuple(config.symbols))))}",
        f"- Interval: {config.interval}",
        f"- Lookback days: {config.lookback_days}",
        f"- Forward horizons: {', '.join(str(item) for item in horizons)} bars",
        f"- Minimum sufficient observations: {min_observations}",
        "",
    ]
    if table.empty:
        lines.append("No rows were generated.")
        return "\n".join(lines)

    sufficient = table.loc[table["status"].eq("sufficient_sample")].copy()
    if sufficient.empty:
        sufficient = table.copy()
    positive = sufficient.sort_values(["t_stat", "edge_vs_baseline"], ascending=False).head(10)
    negative = sufficient.sort_values(["t_stat", "edge_vs_baseline"], ascending=True).head(10)
    lines.extend(["## Top Positive Candidates", "", _markdown_table(positive), "", "## Top Negative Candidates", "", _markdown_table(negative)])
    lines.extend(
        [
            "",
            "## Cautions",
            "",
            "- These are multiple-comparison candidates, not tradable signals.",
            "- Pattern labels use only current and lagged bars; forward returns are calculated with future close shifts for evaluation only.",
            "- Next step: convert the strongest stable candidates into factors and validate with walk-forward out-of-sample windows.",
            "",
        ]
    )
    return "\n".join(lines)


def _markdown_table(table: pd.DataFrame) -> str:
    columns = [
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
    ]
    display = table.loc[:, columns].copy()
    for column in ("mean_forward_return", "edge_vs_baseline", "win_rate"):
        display[column] = display[column].map(lambda value: f"{float(value):.4%}")
    display["t_stat"] = display["t_stat"].map(lambda value: f"{float(value):.2f}")
    return display.to_markdown(index=False)


def _pattern_wfo_to_markdown(
    report: pd.DataFrame,
    train_days: int,
    test_days: int,
    horizons: tuple[int, ...],
    min_observations: int,
    top_n: int,
) -> str:
    if report.empty:
        return "# Kline Volume Pattern Walk-Forward Validation\n\nNo windows were generated.\n"
    pass_count = int(report["test_passes_train_direction"].sum())
    total = int(len(report))
    mean_directional_edge = float(report["test_mean_directional_edge"].mean())
    mean_hold_ratio = float(report["test_direction_hold_ratio"].mean())
    rows = [
        "# Kline Volume Pattern Walk-Forward Validation",
        "",
        "This report selects K-line/volume pattern candidates only on each train window, then evaluates the same selected patterns on the next test window.",
        "",
        f"- Train days: `{train_days}`",
        f"- Test days: `{test_days}`",
        f"- Horizons: `{', '.join(str(item) for item in horizons)}` bars",
        f"- Minimum train observations: `{min_observations}`",
        f"- Top patterns per window: `{top_n}`",
        f"- Direction-hold windows: `{pass_count}/{total}`",
        f"- Mean test directional edge: `{mean_directional_edge:.4%}`",
        f"- Mean direction hold ratio: `{mean_hold_ratio:.2%}`",
        "",
    ]
    for item in report.to_dict(orient="records"):
        rows.append(
            "- "
            f"window={item['window_index']} selected=`{item['selected_pattern_count']}` "
            f"train_abs_edge=`{item['train_mean_abs_edge']:.4%}` "
            f"test_directional_edge=`{item['test_mean_directional_edge']:.4%}` "
            f"hold_ratio=`{item['test_direction_hold_ratio']:.2%}` "
            f"passes=`{item['test_passes_train_direction']}`"
        )
    rows.extend(
        [
            "",
            "## Promotion Note",
            "",
            "These windows are still research evidence only. A pattern should become a real factor only after it shows stable OOS directional edge and then improves the full portfolio backtest after costs.",
            "",
        ]
    )
    return "\n".join(rows)


def _pattern_stability_to_markdown(
    stability: pd.DataFrame,
    train_days: int,
    test_days: int,
    horizons: tuple[int, ...],
    min_observations: int,
    top_n: int,
) -> str:
    lines = [
        "# Kline Volume Pattern Stability",
        "",
        "This report summarizes which train-selected K-line/volume candidates recur across walk-forward windows. It is a pre-factorization screen, not a portfolio result.",
        "",
        f"- Train days: `{train_days}`",
        f"- Test days: `{test_days}`",
        f"- Horizons: `{', '.join(str(item) for item in horizons)}` bars",
        f"- Minimum train observations: `{min_observations}`",
        f"- Top train candidates per window: `{top_n}`",
        "",
    ]
    if stability.empty:
        lines.append("No repeated pattern candidates were found.")
        return "\n".join(lines) + "\n"
    candidates = stability.loc[stability["candidate_status"].eq("factor_candidate_needs_portfolio_wfo")]
    lines.extend(
        [
            f"- Stable factor candidates needing portfolio WFO: `{len(candidates)}`",
            "",
            "## Top Stability Candidates",
            "",
            _stability_markdown_table(stability.head(15)),
            "",
            "## Promotion Note",
            "",
            "Only `factor_candidate_needs_portfolio_wfo` rows should be considered for factor implementation, and even those must improve the full portfolio after costs before default use.",
            "",
        ]
    )
    return "\n".join(lines)


def _stability_markdown_table(stability: pd.DataFrame) -> str:
    columns = [
        "symbol",
        "pattern_name",
        "horizon_bars",
        "direction",
        "selected_window_count",
        "selection_frequency",
        "mean_train_edge",
        "valid_oos_window_count",
        "oos_direction_hold_ratio",
        "mean_directional_test_edge",
        "mean_abs_train_t_stat",
        "candidate_status",
    ]
    display = stability.loc[:, columns].copy()
    display["selection_frequency"] = display["selection_frequency"].map(lambda value: f"{float(value):.2%}")
    display["mean_train_edge"] = display["mean_train_edge"].map(lambda value: f"{float(value):.4%}")
    display["oos_direction_hold_ratio"] = display["oos_direction_hold_ratio"].map(lambda value: f"{float(value):.2%}")
    display["mean_directional_test_edge"] = display["mean_directional_test_edge"].map(lambda value: f"{float(value):.4%}")
    display["mean_abs_train_t_stat"] = display["mean_abs_train_t_stat"].map(lambda value: f"{float(value):.2f}")
    return display.to_markdown(index=False)


def _write_pattern_chart(table: pd.DataFrame, png_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        png_path.write_bytes(b"")
        return

    sufficient = table.loc[table["status"].eq("sufficient_sample")].copy()
    chart_data = sufficient if not sufficient.empty else table.copy()
    chart_data = chart_data.sort_values("t_stat", key=lambda series: series.abs(), ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(12, 7))
    if chart_data.empty:
        ax.text(0.5, 0.5, "No pattern rows generated", ha="center", va="center")
        ax.axis("off")
    else:
        labels = (
            chart_data["symbol"].astype(str)
            + " | "
            + chart_data["pattern_name"].astype(str)
            + " | "
            + chart_data["horizon_bars"].astype(str)
            + "b"
        )
        colors = np.where(chart_data["edge_vs_baseline"].astype(float) >= 0.0, "#0f9f6e", "#c2410c")
        ax.barh(labels, chart_data["t_stat"].astype(float), color=colors)
        ax.axvline(0.0, color="#222222", linewidth=0.8)
        ax.set_title("K-line / Volume Pattern Candidate t-stat")
        ax.set_xlabel("t-stat of forward return")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)


def _write_pattern_wfo_chart(report: pd.DataFrame, png_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        png_path.write_bytes(b"")
        return

    fig, ax = plt.subplots(figsize=(11, 5.5))
    if report.empty:
        ax.text(0.5, 0.5, "No WFO rows generated", ha="center", va="center")
        ax.axis("off")
    else:
        labels = report["window_index"].astype(int).astype(str)
        colors = np.where(report["test_mean_directional_edge"].astype(float) >= 0.0, "#0f9f6e", "#c2410c")
        ax.bar(labels, report["test_mean_directional_edge"].astype(float) * 10000.0, color=colors)
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.set_title("Pattern WFO Test Directional Edge")
        ax.set_xlabel("WFO window")
        ax.set_ylabel("Directional edge vs baseline (bps)")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
