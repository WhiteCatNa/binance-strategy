"""Candidate-factor research: single-factor rank IC + redundancy vs existing factors.

Offline only. Reads cached klines/funding/OI/premium through MarketDataLoader
(never hits the network with refresh=False) and evaluates the top candidate
factors from docs/candidate_factors*.md on two axes:

  1. Predictive power  — Spearman rank IC of factor_t vs forward return over
     several horizons, pooled across symbols, plus a monthly-IC IR / t-stat.
  2. Redundancy        — Spearman correlation of each candidate against the 9
     existing single-asset factors (|rho| > 0.7 => likely redundant).

Directional factors get a meaningful IC. Meta/gate factors (variance_ratio,
hurst, amihud, time_to_funding) are flagged: their IC is expected near zero
because they are conditioners, not direction signals — read their row in the
correlation table instead.

Run:  python scripts/factor_research.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

from binance_futures_strategy.data import MarketDataLoader  # noqa: E402
from binance_futures_strategy.factors import (  # noqa: E402
    SINGLE_ASSET_FACTOR_NAMES,
    FactorLibrary,
)
from binance_futures_strategy.indicators import (  # noqa: E402
    ema,
    macd,
    realized_volatility,
    zscore,
)

SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
INTERVAL = "1h"
LOOKBACK_DAYS = 1095
ANNUALIZATION = int((365 * 24 * 60) / 60)  # hourly bars per year
FORWARD_HORIZONS = (1, 6, 24, 72)
ZWIN = 168
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"

# Factors whose single-factor IC is NOT the right test (conditioners/gates).
META_OR_GATE = {"variance_ratio", "hurst_exponent", "amihud_illiquidity", "time_to_funding"}

def candle_conviction(frame: pd.DataFrame) -> pd.Series:
    """Signed body/range ratio scaled by relative volume (batch1)."""
    open_ = frame["open"].astype(float)
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    volume = frame["volume"].astype(float)
    rng = (high - low).replace(0.0, np.nan)
    body_ratio = ((close - open_) / rng).clip(-1.0, 1.0)
    vol_baseline = volume.rolling(24, min_periods=6).mean()
    vol_rel = (volume / vol_baseline.replace(0.0, np.nan)).clip(0.0, 3.0) / 3.0
    score = (body_ratio * vol_rel).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def oi_acceleration(frame: pd.DataFrame) -> pd.Series:
    """Second derivative of open interest, signed by contemporaneous price move (batch1)."""
    oi = frame.get("open_interest", pd.Series(np.nan, index=frame.index)).astype(float)
    oi_change = oi.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    accel = oi_change.diff().fillna(0.0)
    accel_z = zscore(accel, ZWIN).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    price_dir = np.sign(frame["close"].pct_change(6).fillna(0.0))
    score = (np.tanh(accel_z / 2.0) * price_dir).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def vwap_deviation(frame: pd.DataFrame) -> pd.Series:
    """Mean-reversion: negative z-score of price deviation from rolling 24h VWAP (batch1)."""
    close = frame["close"].astype(float)
    volume = frame["volume"].astype(float)
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    pv = (typical * volume).rolling(24, min_periods=6).sum()
    vv = volume.rolling(24, min_periods=6).sum().replace(0.0, np.nan)
    vwap = pv / vv
    deviation = (close - vwap) / vwap
    dev_z = zscore(deviation, ZWIN).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    score = (-np.tanh(dev_z / 2.0)).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def macd_histogram_acceleration(frame: pd.DataFrame) -> pd.Series:
    """Rate of change of MACD histogram — momentum second derivative (batch2)."""
    close = frame["close"].astype(float)
    _, _, hist = macd(close)
    accel = hist.diff()
    accel_z = zscore(accel, ZWIN).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    score = np.tanh(accel_z / 2.0).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def basis_carry_risk_adjusted(frame: pd.DataFrame) -> pd.Series:
    """Funding rate per unit realized vol; positive carry => crowded longs => short bias (batch2)."""
    funding = frame.get("funding_rate", pd.Series(0.0, index=frame.index)).astype(float)
    returns = frame["close"].pct_change().fillna(0.0)
    vol = realized_volatility(returns, 72, ANNUALIZATION).replace(0.0, np.nan)
    # annualize the 8h funding (3 per day * 365)
    carry = funding * 3.0 * 365.0
    ratio = (carry / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    score = (-np.tanh(ratio)).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def kaufman_efficiency_ratio(frame: pd.DataFrame, window: int = 24) -> pd.Series:
    """Trend quality (0..1) signed by direction: net move / summed abs moves (batch3)."""
    close = frame["close"].astype(float)
    net = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window, min_periods=window // 2).sum().replace(0.0, np.nan)
    er = (net / path).clip(0.0, 1.0)
    direction = np.sign(close - close.shift(window)).fillna(0.0)
    score = (er * direction).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def oi_saturation(frame: pd.DataFrame) -> pd.Series:
    """Extreme OI percentile => crowded positioning => fade the prevailing move (batch2)."""
    oi = frame.get("open_interest", pd.Series(np.nan, index=frame.index)).astype(float)
    rank = oi.rolling(ZWIN, min_periods=ZWIN // 4).rank(pct=True)
    price_mom = frame["close"].pct_change(24).fillna(0.0)
    score = pd.Series(0.0, index=frame.index)
    extreme = rank >= 0.90
    score.loc[extreme] = (-np.sign(price_mom.loc[extreme]) * ((rank.loc[extreme] - 0.90) * 10.0)).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


# --- meta / gate factors (IC near zero is expected; judged on redundancy) ---

def variance_ratio(frame: pd.DataFrame, k: int = 8, window: int = 168) -> pd.Series:
    """Lo-MacKinlay VR(k)-1: >0 momentum regime, <0 mean-reversion regime (batch2)."""
    r = np.log(frame["close"].astype(float)).diff().fillna(0.0)
    var_1 = r.rolling(window, min_periods=window // 2).var(ddof=0)
    rk = r.rolling(k).sum()
    var_k = rk.rolling(window, min_periods=window // 2).var(ddof=0)
    vr = (var_k / (k * var_1.replace(0.0, np.nan))) - 1.0
    score = np.tanh(vr.replace([np.inf, -np.inf], np.nan).fillna(0.0) * 3.0).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def hurst_exponent(frame: pd.DataFrame, window: int = 168) -> pd.Series:
    """Rolling Hurst via R/S regression; centered at 0 (>0 trending, <0 reverting) (batch2)."""
    log_price = np.log(frame["close"].astype(float))
    r = log_price.diff().fillna(0.0)
    lags = (8, 16, 32, 64)

    def _h(x: np.ndarray) -> float:
        if np.std(x) < 1e-12:
            return 0.5
        rs = []
        for lag in lags:
            if lag >= len(x):
                continue
            segments = len(x) // lag
            vals = []
            for s in range(segments):
                seg = x[s * lag:(s + 1) * lag]
                mean = seg.mean()
                dev = np.cumsum(seg - mean)
                spread = dev.max() - dev.min()
                sd = seg.std(ddof=0)
                if sd > 1e-12:
                    vals.append(spread / sd)
            if vals:
                rs.append((np.log(lag), np.log(np.mean(vals))))
        if len(rs) < 2:
            return 0.5
        xs, ys = zip(*rs)
        return float(np.polyfit(xs, ys, 1)[0])

    hurst = r.rolling(window, min_periods=window // 2).apply(lambda x: _h(x.values), raw=False)
    score = np.tanh((hurst.fillna(0.5) - 0.5) * 4.0).clip(-1.0, 1.0)
    return score.shift(1).fillna(0.0)


def amihud_illiquidity(frame: pd.DataFrame) -> pd.Series:
    """Illiquidity gate: |ret|/dollar-volume percentile, sign-free (batch2)."""
    ret = frame["close"].pct_change().abs()
    dollar_vol = (frame["close"] * frame["volume"]).replace(0.0, np.nan)
    illiq = (ret / dollar_vol).replace([np.inf, -np.inf], np.nan)
    rank = illiq.rolling(ZWIN, min_periods=ZWIN // 4).rank(pct=True).fillna(0.5)
    return rank.shift(1).fillna(0.5)


def time_to_funding(frame: pd.DataFrame) -> pd.Series:
    """Hours until next 8h funding settlement (00/08/16 UTC), scaled 0..1 (batch3)."""
    hours = frame.index.hour + frame.index.minute / 60.0
    to_next = (8.0 - (hours % 8.0)) % 8.0
    return pd.Series(to_next / 8.0, index=frame.index)


CANDIDATES = {
    "candle_conviction": candle_conviction,
    "oi_acceleration": oi_acceleration,
    "vwap_deviation": vwap_deviation,
    "macd_histogram_acceleration": macd_histogram_acceleration,
    "basis_carry_risk_adjusted": basis_carry_risk_adjusted,
    "kaufman_efficiency_ratio": kaufman_efficiency_ratio,
    "oi_saturation": oi_saturation,
    "variance_ratio": variance_ratio,
    "hurst_exponent": hurst_exponent,
    "amihud_illiquidity": amihud_illiquidity,
    "time_to_funding": time_to_funding,
}


def load_symbol_frame(loader: MarketDataLoader, symbol: str) -> pd.DataFrame:
    """Offline load + enrich for one symbol (no network; refresh=False)."""
    market = loader.load_klines(symbol=symbol, interval=INTERVAL, lookback_days=LOOKBACK_DAYS, refresh=False)
    market = loader.enrich_with_funding(frame=market, symbol=symbol, lookback_days=LOOKBACK_DAYS, refresh=False)
    market = loader.enrich_with_open_interest(frame=market, symbol=symbol, lookback_days=LOOKBACK_DAYS, refresh=False)
    market = loader.enrich_with_premium_index(
        frame=market, symbol=symbol, interval=INTERVAL, lookback_days=LOOKBACK_DAYS, refresh=False
    )
    return market


def build_factor_panel(market: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """All existing single-asset factor scores + candidate scores for one symbol."""
    library = FactorLibrary()
    existing = library.compute_frame(market, annualization=ANNUALIZATION, symbol=symbol)
    columns: dict[str, pd.Series] = {}
    for name in SINGLE_ASSET_FACTOR_NAMES:
        columns[name] = existing[f"{name}_score"]
    for name, fn in CANDIDATES.items():
        columns[name] = fn(market).reindex(market.index).fillna(0.0)
    return pd.DataFrame(columns, index=market.index)


def forward_returns(market: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward log return over `horizon` bars, aligned to decision time t."""
    close = market["close"].astype(float)
    fwd = np.log(close.shift(-horizon) / close)
    return fwd


def rank_ic(factor: pd.Series, fwd: pd.Series) -> float:
    aligned = pd.concat([factor, fwd], axis=1).dropna()
    aligned = aligned[aligned.iloc[:, 0].abs() > 1e-9]  # ignore flat/no-signal bars
    if len(aligned) < 100:
        return float("nan")
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman"))


def monthly_ic_stats(factor: pd.Series, fwd: pd.Series) -> tuple[float, float, float]:
    """Return (mean monthly IC, IR = mean/std, t-stat) for IC stability."""
    aligned = pd.concat([factor.rename("f"), fwd.rename("r")], axis=1).dropna()
    aligned = aligned[aligned["f"].abs() > 1e-9]
    if len(aligned) < 200:
        return float("nan"), float("nan"), float("nan")
    monthly = aligned.groupby(pd.Grouper(freq="MS")).apply(
        lambda g: g["f"].corr(g["r"], method="spearman") if len(g) >= 30 else np.nan
    ).dropna()
    if len(monthly) < 6:
        return float("nan"), float("nan"), float("nan")
    mean_ic = float(monthly.mean())
    std_ic = float(monthly.std(ddof=1))
    ir = mean_ic / std_ic if std_ic > 1e-12 else float("nan")
    t_stat = ir * np.sqrt(len(monthly)) if np.isfinite(ir) else float("nan")
    return mean_ic, ir, t_stat


def main() -> None:
    loader = MarketDataLoader(cache_dir=CACHE_DIR)
    panels: dict[str, pd.DataFrame] = {}
    markets: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        market = load_symbol_frame(loader, symbol)
        markets[symbol] = market
        panels[symbol] = build_factor_panel(market, symbol)
        print(f"[loaded] {symbol}: {len(market)} bars  {market.index.min()} -> {market.index.max()}", flush=True)

    all_factor_names = list(SINGLE_ASSET_FACTOR_NAMES) + list(CANDIDATES.keys())

    # ---- 1. Pooled rank IC across symbols, per horizon ----
    ic_rows: list[dict[str, object]] = []
    for name in all_factor_names:
        row: dict[str, object] = {"factor": name, "is_candidate": name in CANDIDATES}
        for horizon in FORWARD_HORIZONS:
            pooled_factor: list[pd.Series] = []
            pooled_fwd: list[pd.Series] = []
            for symbol in SYMBOLS:
                pooled_factor.append(panels[symbol][name])
                pooled_fwd.append(forward_returns(markets[symbol], horizon))
            f = pd.concat(pooled_factor, ignore_index=True)
            r = pd.concat(pooled_fwd, ignore_index=True)
            row[f"ic_{horizon}h"] = rank_ic(f, r)
        # IC stability at the 24h horizon (per-symbol monthly, then averaged)
        irs, ts = [], []
        for symbol in SYMBOLS:
            _, ir, t = monthly_ic_stats(panels[symbol][name], forward_returns(markets[symbol], 24))
            if np.isfinite(ir):
                irs.append(ir)
            if np.isfinite(t):
                ts.append(t)
        row["ic_ir_24h"] = float(np.mean(irs)) if irs else float("nan")
        row["ic_t_24h"] = float(np.mean(ts)) if ts else float("nan")
        ic_rows.append(row)
    ic_table = pd.DataFrame(ic_rows)

    # ---- 2. Redundancy: candidate vs existing factor |rho| (pooled) ----
    corr_rows: list[dict[str, object]] = []
    pooled_panel = pd.concat([panels[s] for s in SYMBOLS], ignore_index=True)
    corr_matrix = pooled_panel.corr(method="spearman")
    for name in CANDIDATES:
        existing_corr = corr_matrix.loc[name, list(SINGLE_ASSET_FACTOR_NAMES)].abs()
        top_factor = existing_corr.idxmax()
        corr_rows.append(
            {
                "candidate": name,
                "max_abs_corr_vs_existing": float(existing_corr.max()),
                "closest_existing_factor": top_factor,
                "redundant(|rho|>0.7)": bool(existing_corr.max() > 0.7),
            }
        )
    corr_table = pd.DataFrame(corr_rows).sort_values("max_abs_corr_vs_existing")

    # ---- report ----
    results_dir = Path(__file__).resolve().parents[1] / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ic_path = results_dir / "candidate_factor_ic.csv"
    corr_path = results_dir / "candidate_factor_redundancy.csv"
    ic_table.to_csv(ic_path, index=False)
    corr_table.to_csv(corr_path, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n================ SINGLE-FACTOR RANK IC (pooled across 4 symbols) ================")
    print("Positive IC => factor predicts same-direction forward return. |IC|>0.02 is")
    print("already meaningful on hourly crypto; meta/gate factors are marked and expected ~0.\n")
    show = ic_table.copy()
    show["kind"] = np.where(show["factor"].isin(META_OR_GATE), "META/GATE", np.where(show["is_candidate"], "candidate", "existing"))
    cols = ["factor", "kind"] + [f"ic_{h}h" for h in FORWARD_HORIZONS] + ["ic_ir_24h", "ic_t_24h"]
    print(show[cols].round(4).to_string(index=False))

    print("\n================ REDUNDANCY VS EXISTING 9 FACTORS ================")
    print(corr_table.round(4).to_string(index=False))
    print(f"\n[saved] {ic_path}")
    print(f"[saved] {corr_path}")


if __name__ == "__main__":
    main()

