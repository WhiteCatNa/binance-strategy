"""Tests for strategy-profile preset application (config.apply_strategy_profile).

The "balanced" profile is the README-recommended default, so these tests pin
the contract that selecting it actually mutates the config (long_only, drawdown
band, factor weights) rather than being an inert label — the exact gap that
made the profile a no-op before it was wired through BacktestEngine.
"""
from __future__ import annotations

from dataclasses import replace

from binance_futures_strategy.config import (
    BALANCED_PROFILE_OVERRIDES,
    BacktestConfig,
    apply_strategy_profile,
)


def test_default_profile_is_unchanged():
    config = BacktestConfig(strategy_profile="default")
    assert apply_strategy_profile(config) is config


def test_experimental_profile_has_no_preset_overrides():
    config = BacktestConfig(strategy_profile="experimental")
    assert apply_strategy_profile(config) is config


def test_balanced_profile_applies_overrides():
    config = BacktestConfig(strategy_profile="balanced")
    applied = apply_strategy_profile(config)

    # Every override key must be reflected on the applied config.
    for field_name, expected in BALANCED_PROFILE_OVERRIDES.items():
        assert getattr(applied, field_name) == expected, field_name

    # Spot-check the headline behavioural switches.
    assert applied.long_only is False        # balanced is now market-neutral, not long-only
    assert applied.market_neutral is True    # OOS-validated 2026-07-09: 3/4 windows
    assert applied.soft_drawdown_delever_enabled is True
    assert applied.max_drawdown_limit == 0.15
    assert applied.factor_absolute_momentum_weight == 1.40
    assert applied.factor_legacy_signal_weight == 0.0
    assert applied.factor_idiosyncratic_momentum_weight == 1.20
    assert applied.factor_volume_shock_weight == 0.45


def test_balanced_does_not_mutate_input():
    config = BacktestConfig(strategy_profile="balanced")
    apply_strategy_profile(config)
    # Original instance is untouched; apply returns a new config.
    assert config.long_only is False
    assert config.max_drawdown_limit == 0.02


def test_explicit_value_wins_over_preset():
    # A user who passes --max-drawdown-limit 0.10 alongside balanced keeps 0.10.
    config = BacktestConfig(strategy_profile="balanced", max_drawdown_limit=0.10)
    applied = apply_strategy_profile(config)
    assert applied.max_drawdown_limit == 0.10
    # ...but untouched fields still get the preset.
    assert applied.market_neutral is True


def test_apply_is_idempotent():
    config = BacktestConfig(strategy_profile="balanced")
    once = apply_strategy_profile(config)
    twice = apply_strategy_profile(once)
    assert once == twice


def test_optimizer_style_replace_survives_reapply():
    # Mirrors optimizer grid sweep: apply profile, then replace a swept field.
    # Re-applying must not clobber the swept value (field is now non-default).
    base = apply_strategy_profile(BacktestConfig(strategy_profile="balanced"))
    swept = replace(base, target_annual_volatility=0.20)
    reapplied = apply_strategy_profile(swept)
    assert reapplied.target_annual_volatility == 0.20
    assert reapplied.market_neutral is True  # balanced is now market-neutral
