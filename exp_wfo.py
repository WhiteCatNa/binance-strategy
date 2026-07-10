"""Unbiased multi-window walk-forward on the momentum-led robust config vs baseline.
Uses the (now fast) bundle cache. Re-selects portfolio params per train window,
scores on the paired OOS test window — the honest test, not one brutal split."""
from __future__ import annotations
import time
from dataclasses import replace
import numpy as np
from binance_futures_strategy.config import BacktestConfig
from binance_futures_strategy.optimizer import adaptive_parameter_search

robust = dict(
    factor_absolute_momentum_weight=1.20,
    factor_trend_alignment_weight=0.90,
    factor_funding_zscore_weight=0.45,
    factor_premium_zscore_weight=0.40,
    factor_taker_flow_exhaustion_weight=0.35,
    factor_volatility_regime_weight=0.10,
    factor_open_interest_divergence_weight=0.15,
    factor_cross_sectional_momentum_weight=0.0,
    factor_cross_sectional_spread_weight=0.0,
    factor_legacy_signal_weight=0.30,
    soft_drawdown_delever_enabled=True,
    soft_drawdown_start=0.05, soft_drawdown_hard_limit=0.15,
    max_drawdown_limit=0.15, soft_drawdown_min_scale=0.30,
)

grids = dict(
    target_vol_values=[0.10, 0.15],
    max_gross_exposure_values=[1.0, 1.5],
    max_correlated_gross_exposure_values=None,
    correlation_cap_threshold_values=None,
    rebalance_smoothing_values=[0.25, 0.40],
    high_volatility_cutoff_values=[0.55],
)

for label, cfg in [
    ("baseline", BacktestConfig(lookback_days=1095)),
    ("momentum_robust", BacktestConfig(lookback_days=1095, **robust)),
]:
    t = time.time()
    df = adaptive_parameter_search(cfg, train_days=365, test_days=90, **grids)
    dt = time.time() - t
    oos_sh = df["test_sharpe"].to_numpy()
    oos_ann = df["test_annual_return"].to_numpy()
    oos_dd = df["test_max_drawdown"].to_numpy()
    oos_win = df["test_win_rate"].to_numpy()
    print(f"\n=== {label}  ({len(df)} OOS windows, {dt:.0f}s) ===")
    print(f"  OOS mean Sharpe : {np.nanmean(oos_sh):+.3f}   median {np.nanmedian(oos_sh):+.3f}")
    print(f"  OOS mean ann    : {np.nanmean(oos_ann):+.4f}")
    print(f"  OOS mean dd     : {np.nanmean(oos_dd):.4f}")
    print(f"  OOS mean win    : {np.nanmean(oos_win):.3f}")
    print(f"  windows OOS Sharpe>0: {int((oos_sh>0).sum())}/{len(df)}")
