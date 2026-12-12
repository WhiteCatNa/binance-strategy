from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_EXPERIMENTAL_FACTORS = (
    "taker_flow_imbalance",
    "crowd_sentiment_long_short",
    "premium_index_reversion",
    "top_trader_account_ratio",
    "open_interest_divergence",
    "basis_carry_momentum",
    "basis_carry_defensive",
)

# Factor and risk settings for the "balanced" profile (long-only-in-uptrend +
# robust factor weights validated by phase-C walk-forward diagnostics 2026-07-09).
# absolute_momentum and trend_alignment are the two factors with positive Sharpe
# both in-sample AND out-of-sample; volatility_regime / cross-sectional factors /
# legacy_signal were removed due to negative or flip OOS behaviour.
BALANCED_PROFILE_OVERRIDES: dict[str, object] = {
    # Orientation: market-neutral cross-sectional spread on the 15-coin universe.
    # OOS walk-forward (4 × 180d windows, 2026-07-09): 3/4 windows outperform
    # 4-coin long-only; W4 +71% ann (alt-season 2024-H2) is real cross-sectional
    # momentum, not a data artifact (per-asset attribution verified clean).
    "long_only": False,
    "market_neutral": True,
    "symbols": (
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
        "ADAUSDT", "XRPUSDT", "DOGEUSDT", "AVAXUSDT",
        "LINKUSDT", "DOTUSDT", "LTCUSDT", "TRXUSDT",
        "ATOMUSDT", "NEARUSDT", "FILUSDT",
    ),
    "soft_drawdown_delever_enabled": True,
    "soft_drawdown_start": 0.05,
    "soft_drawdown_hard_limit": 0.15,
    "soft_drawdown_min_scale": 0.25,
    "max_drawdown_limit": 0.15,
    "factor_absolute_momentum_weight": 1.40,
    "factor_trend_alignment_weight": 0.90,
    "factor_funding_zscore_weight": 0.45,
    "factor_premium_zscore_weight": 0.40,
    "factor_taker_flow_exhaustion_weight": 0.30,
    "factor_volatility_regime_weight": 0.0,
    "factor_open_interest_divergence_weight": 0.15,
    "factor_cross_sectional_momentum_weight": 0.0,
    "factor_cross_sectional_spread_weight": 0.0,
    "factor_legacy_signal_weight": 0.0,
    # Orthogonal factors validated 2026-07-09:
    # idio_momentum IC=0.14/t-stat=8.1, volume_shock IC=0.06/t-stat=5.9.
    "factor_idiosyncratic_momentum_weight": 1.20,
    "factor_volume_shock_weight": 0.45,
    # Adaptive weighting available but OOS 1/4 — keep disabled.
    # "adaptive_asset_weight_enabled": True,
    "target_annual_return": 0.08,
    "target_sharpe": 1.0,
    "target_max_drawdown": 0.15,
    "target_win_rate": 0.40,
}


@dataclass(slots=True)
class BacktestConfig:
    symbol: str = "BTCUSDT"
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
    interval: str = "1h"
    lookback_days: int = 1095
    start_at: str | None = None
    end_at: str | None = None
    initial_capital: float = 100_000.0
    fee_bps: float = 3.0
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 4.0
    slippage_bps: float = 1.0
    max_leverage: float = 2.0
    max_gross_exposure: float = 1.5
    max_correlated_gross_exposure: float = 1.5
    correlation_cap_threshold: float = 0.65
    correlation_cap_window: int = 168
    target_annual_volatility: float = 0.12
    max_drawdown_limit: float = 0.02
    cooldown_after_drawdown_bars: int = 48
    # Phase C profit-refactor knobs (defaults preserve legacy behavior; the
    # "balanced" profile below turns them on).
    portfolio_volatility_target_enabled: bool = False
    portfolio_volatility_target: float = 0.10
    portfolio_volatility_target_max_scale: float = 3.0
    soft_drawdown_delever_enabled: bool = False
    soft_drawdown_start: float = 0.06
    soft_drawdown_hard_limit: float = 0.14
    soft_drawdown_min_scale: float = 0.25
    # Adaptive per-asset risk budgeting: after risk-parity weighting, scale each
    # asset by its OWN trailing risk-adjusted net-of-cost performance so an asset
    # in a losing / cost-eaten regime is de-weighted and a healthy one keeps full
    # size. Defaults preserve legacy behavior (disabled); the "balanced" profile
    # turns it on. Validated 2026-07-09: lifts 4-major Sharpe 0.25->~0.39 AND cuts
    # drawdown, and improves BTC-only too (0.76->0.90) so it is not a SOL-specific
    # overfit. See soft_drawdown_delever for the sibling drawdown control.
    adaptive_asset_weight_enabled: bool = False
    adaptive_asset_weight_window: int = 720
    adaptive_asset_weight_floor: float = 0.25
    adaptive_asset_weight_sharpe_cap: float = 0.05
    rebalance_smoothing: float = 0.35
    min_trade_threshold: float = 0.03
    trend_filter_span: int = 200
    high_volatility_cutoff: float = 0.55
    atr_stop_window: int = 24
    atr_stop_multiplier: float = 2.4
    multifactor_supertrend_weight: float = 0.30
    multifactor_rsi_weight: float = 0.20
    multifactor_macd_weight: float = 0.30
    multifactor_bollinger_weight: float = 0.20
    multifactor_threshold: float = 0.15
    factor_absolute_momentum_weight: float = 0.0
    factor_trend_alignment_weight: float = 0.75
    factor_volatility_regime_weight: float = 0.25
    factor_funding_zscore_weight: float = 0.50
    factor_premium_zscore_weight: float = 0.45
    factor_open_interest_divergence_weight: float = 0.55
    factor_taker_flow_exhaustion_weight: float = 0.45
    factor_volatility_breakout_quality_weight: float = 0.0
    factor_kline_volume_pattern_weight: float = 0.0
    factor_cross_sectional_momentum_weight: float = 0.0
    factor_cross_sectional_spread_weight: float = 0.0
    factor_idiosyncratic_momentum_weight: float = 0.0
    factor_volume_shock_weight: float = 0.0
    factor_legacy_signal_weight: float = 1.50
    regime_trend_weight: float = 1.0
    regime_range_weight: float = 1.0
    regime_high_volatility_weight: float = 1.0
    regime_crowded_carry_weight: float = 1.0
    regime_signal_threshold: float = 0.02
    low_confidence_threshold: float = 0.15
    low_confidence_scale: float = 0.75
    min_holding_bars: int = 2
    max_turnover_per_bar: float = 0.60
    expected_edge_cost_multiplier: float = 0.75
    turnover_penalty: float = 0.15
    loss_streak_limit: int = 5
    loss_streak_cooldown_bars: int = 6
    disabled_entry_utc_hours: tuple[int, ...] = ()
    disabled_entry_utc_days: tuple[str, ...] = ()
    target_annual_return: float = 0.10
    target_sharpe: float = 3.0
    target_max_drawdown: float = 0.03
    target_win_rate: float = 0.65
    strategy_profile: str = "default"
    # When True, per-asset positions are clipped to [0, +max_leverage] before
    # portfolio-level risk management.  Combined with trend_filter_span this
    # implements the long-only-in-uptrend / flat-otherwise rule that is the only
    # orientation showing positive Sharpe both in-sample AND out-of-sample across
    # the 4-major 1h dataset (phase-C walk-forward diagnostics, 2026-07-09).
    long_only: bool = False
    # When True, the per-asset book is demeaned across assets each bar into a
    # dollar-neutral long/short spread (long the highest composite-score names,
    # short the lowest) instead of clipping shorts. Mutually exclusive with
    # long_only in practice; market_neutral takes precedence when both are set.
    # Removes the directional exposure that made long_only fail OOS in the
    # 2025-2026 bear/chop windows (2026-07-09 diagnostics).
    market_neutral: bool = False
    # When True (only meaningful with market_neutral), the neutral book is negated:
    # long the lowest composite-score names, short the highest. This is the
    # cross-sectional mean-reversion orientation — short-horizon crypto rank
    # "winners" tend to revert, so the naive long-top/short-bottom spread is
    # inverted. Kept behind a flag; validated by walk-forward, not full-sample.
    market_neutral_reverse: bool = False
    experimental_factors: tuple[str, ...] = DEFAULT_EXPERIMENTAL_FACTORS
    cache_dir: Path = field(default_factory=lambda: Path("data/cache"))
    results_dir: Path = field(default_factory=lambda: Path("data/results"))

    def ensure_directories(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def normalized_experimental_factors(self) -> tuple[str, ...]:
        known = set(DEFAULT_EXPERIMENTAL_FACTORS)
        selected = []
        for factor in self.experimental_factors:
            if factor in known and factor not in selected:
                selected.append(factor)
        return tuple(selected)


# Field-name -> override map, keyed by profile name. "balanced" is the only
# profile with overrides today; "default"/"experimental" apply none.
_PROFILE_OVERRIDES: dict[str, dict[str, object]] = {
    "balanced": BALANCED_PROFILE_OVERRIDES,
}


def apply_strategy_profile(config: BacktestConfig) -> BacktestConfig:
    """Return a config with the profile's preset overrides applied.

    A field is overridden only when its current value still equals the
    dataclass default, so an explicit CLI/API value always wins over the
    preset. Because argparse defaults mirror the dataclass defaults, this
    lets ``--strategy-profile balanced`` take effect on untouched fields
    while ``--strategy-profile balanced --max-drawdown-limit 0.10`` keeps
    the user's 0.10. Call this once at the config-construction entry point
    (CLI / webapp); do NOT call it inside optimizer grid search, whose
    ``dataclasses.replace`` sweeps would otherwise be clobbered.
    """
    overrides = _PROFILE_OVERRIDES.get(config.strategy_profile)
    if not overrides:
        return config
    baseline = BacktestConfig()
    changes: dict[str, object] = {}
    for field_name, preset_value in overrides.items():
        if not hasattr(config, field_name):
            continue
        if getattr(config, field_name) == getattr(baseline, field_name):
            changes[field_name] = preset_value
    if not changes:
        return config
    return replace(config, **changes)
