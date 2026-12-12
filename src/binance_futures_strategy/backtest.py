from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .analytics import BacktestMetrics, compute_metrics, extract_closed_trades
from .config import BacktestConfig, apply_strategy_profile
from .data import INTERVAL_TO_MINUTES, LATEST_DATA_ENDPOINT_LOOKBACK_DAYS, MarketDataLoader
from .portfolio import (
    apply_adaptive_asset_weights,
    apply_atr_trailing_stop,
    apply_correlation_exposure_cap,
    apply_cross_sectional_neutralization,
    apply_cross_sectional_weight_adjustment,
    apply_drawdown_guard,
    apply_entry_session_filter,
    apply_loss_streak_cooldown,
    apply_portfolio_volatility_target,
    soft_drawdown_delever,
    apply_trade_quality_filters,
    apply_volatility_target,
    combine_signals,
    estimate_transaction_costs,
    gross_exposure_cap,
    risk_parity_scale,
    smooth_rebalance,
)
from .factors import CrossSectionalFactorLibrary, FactorLibrary, RegimeAwareSignalMixer
from .strategies import BaseStrategy, build_default_strategies, build_experimental_strategies, build_regime_filter, compute_multifactor_score_matrix


@dataclass(slots=True)
class BacktestResult:
    frame: pd.DataFrame
    metrics: BacktestMetrics
    data_source: str


@dataclass(slots=True)
class SignalBundle:
    """Signal-layer output that is independent of the optimizer grid parameters.

    Everything here depends only on market data plus factor/regime/multifactor
    weights (none of which the grid search varies), so it can be built once and
    reused across many portfolio-layer parameter combinations.
    """

    periods_per_year: int
    common_index: pd.Index
    data_source: str
    # Per-asset dicts: symbol, market, returns, legacy_signal, factor_table,
    # factor_matrix, mixer_table (all reindexed to common_index).
    assets: list[dict[str, object]]


class BacktestEngine:
    def __init__(self, config: BacktestConfig, strategies: list[BaseStrategy] | None = None) -> None:
        # Apply strategy-profile preset overrides (e.g. "balanced") exactly once,
        # at the single choke point every code path funnels through. apply_strategy_profile
        # only touches fields still at their dataclass default, so it is idempotent
        # and never clobbers optimizer replace() sweeps (whose swept fields do not
        # overlap the profile override keys).
        self.config = apply_strategy_profile(config)
        self.config.ensure_directories()
        self.loader = MarketDataLoader(cache_dir=self.config.cache_dir)
        self.strategies = strategies or self._build_strategies_for_profile(self.config.strategy_profile)

    def run(self, refresh_data: bool = False) -> BacktestResult:
        bundle = self.build_signals(refresh_data=refresh_data)
        return self.construct_portfolio(bundle)

    def build_signals(self, refresh_data: bool = False) -> SignalBundle:
        periods_per_year = int((365 * 24 * 60) / INTERVAL_TO_MINUTES[self.config.interval])
        symbols = tuple(dict.fromkeys((self.config.symbol,) + tuple(self.config.symbols)))
        asset_contexts: list[dict[str, object]] = []
        data_sources: list[str] = []
        factor_library = FactorLibrary()

        for symbol in symbols:
            market = self.loader.load_klines(
                symbol=symbol,
                interval=self.config.interval,
                lookback_days=self.config.lookback_days,
                refresh=refresh_data,
            )
            market = self._slice_market_window(market)
            market = self.loader.enrich_with_funding(
                frame=market,
                symbol=symbol,
                lookback_days=self.config.lookback_days,
                refresh=refresh_data,
            )
            open_interest_enabled = self._open_interest_features_enabled()
            if open_interest_enabled:
                market = self.loader.enrich_with_open_interest(
                    frame=market,
                    symbol=symbol,
                    lookback_days=self.config.lookback_days,
                    refresh=refresh_data,
                )
            market = self.loader.enrich_with_premium_index(
                frame=market,
                symbol=symbol,
                interval=self.config.interval,
                lookback_days=self.config.lookback_days,
                refresh=refresh_data,
            )
            if self.config.strategy_profile == "experimental":
                enabled = set(self.config.normalized_experimental_factors())
                if {"crowd_sentiment_long_short", "top_trader_account_ratio"} & enabled:
                    market = self.loader.enrich_with_global_long_short_ratio(
                        frame=market,
                        symbol=symbol,
                        lookback_days=self.config.lookback_days,
                        refresh=refresh_data,
                    )
                if "top_trader_account_ratio" in enabled:
                    market = self.loader.enrich_with_top_trader_account_ratio(
                        frame=market,
                        symbol=symbol,
                        lookback_days=self.config.lookback_days,
                        refresh=refresh_data,
                    )
            returns = market["close"].pct_change().fillna(0.0)
            strategy_signals = [strategy.generate(market).weights for strategy in self.strategies]
            legacy_signal = combine_signals(strategy_signals)
            factor_table = factor_library.compute_frame(market, annualization=periods_per_year, symbol=symbol)
            factor_matrix = compute_multifactor_score_matrix(
                market,
                supertrend_weight=self.config.multifactor_supertrend_weight,
                rsi_weight=self.config.multifactor_rsi_weight,
                macd_weight=self.config.multifactor_macd_weight,
                bollinger_weight=self.config.multifactor_bollinger_weight,
            )
            asset_contexts.append(
                {
                    "symbol": symbol,
                    "market": market,
                    "returns": returns,
                    "legacy_signal": legacy_signal,
                    "factor_table": factor_table,
                    "factor_matrix": factor_matrix,
                }
            )
            data_sources.append(f"{symbol}:{self.loader.current_data_source_label()}")

        common_index = pd.Index(asset_contexts[0]["market"].index)
        for context in asset_contexts[1:]:
            common_index = common_index.intersection(context["market"].index)

        close_frame = pd.concat(
            [
                context["market"].loc[common_index, "close"].rename(str(context["symbol"]))
                for context in asset_contexts
            ],
            axis=1,
        ).ffill()
        cross_sectional_tables = CrossSectionalFactorLibrary().compute_frame_by_symbol(close_frame)

        bundle_assets: list[dict[str, object]] = []
        for context in asset_contexts:
            symbol = str(context["symbol"])
            market = context["market"].loc[common_index].copy()
            returns = context["returns"].loc[common_index].copy()
            legacy_signal = context["legacy_signal"].loc[common_index].copy()
            factor_matrix = context["factor_matrix"].loc[common_index]
            factor_table = context["factor_table"].loc[common_index].join(cross_sectional_tables[symbol].loc[common_index])
            mixer = RegimeAwareSignalMixer(
                factor_weights={
                    "absolute_momentum": self.config.factor_absolute_momentum_weight,
                    "trend_alignment": self.config.factor_trend_alignment_weight,
                    "volatility_regime": self.config.factor_volatility_regime_weight,
                    "funding_zscore": self.config.factor_funding_zscore_weight,
                    "premium_zscore": self.config.factor_premium_zscore_weight,
                    "open_interest_divergence": self.config.factor_open_interest_divergence_weight
                    if self._open_interest_features_enabled()
                    else 0.0,
                    "taker_flow_exhaustion": self.config.factor_taker_flow_exhaustion_weight,
                    "volatility_breakout_quality": self.config.factor_volatility_breakout_quality_weight,
                    "kline_volume_pattern": self.config.factor_kline_volume_pattern_weight,
                    "cross_sectional_momentum": self.config.factor_cross_sectional_momentum_weight,
                    "cross_sectional_spread": self.config.factor_cross_sectional_spread_weight,
                    "idiosyncratic_momentum": self.config.factor_idiosyncratic_momentum_weight,
                    "volume_shock": self.config.factor_volume_shock_weight,
                    "legacy_signal": self.config.factor_legacy_signal_weight,
                },
                regime_weights=self._regime_weights(),
                signal_threshold=self.config.regime_signal_threshold,
            )
            mixer_table = mixer.mix(factor_table, legacy_signal=legacy_signal)
            bundle_assets.append(
                {
                    "symbol": symbol,
                    "market": market,
                    "returns": returns,
                    "legacy_signal": legacy_signal,
                    "factor_matrix": factor_matrix,
                    "factor_table": factor_table,
                    "mixer_table": mixer_table,
                    "combined_signal": mixer_table["combined_signal"],
                }
            )

        return SignalBundle(
            periods_per_year=periods_per_year,
            common_index=common_index,
            data_source="|".join(data_sources),
            assets=bundle_assets,
        )

    def construct_portfolio(self, bundle: SignalBundle) -> BacktestResult:
        periods_per_year = bundle.periods_per_year
        common_index = bundle.common_index
        asset_reports: list[pd.DataFrame] = []
        asset_returns: list[pd.Series] = []
        for asset in bundle.assets:
            symbol = str(asset["symbol"])
            market = asset["market"]
            returns = asset["returns"]
            legacy_signal = asset["legacy_signal"]
            factor_table = asset["factor_table"]
            mixer_table = asset["mixer_table"]
            combined_signal = asset["combined_signal"]
            regime_filter = build_regime_filter(
                market,
                annualization=periods_per_year,
                trend_span=self.config.trend_filter_span,
                high_volatility_cutoff=self.config.high_volatility_cutoff,
            )
            filtered_signal = combined_signal * regime_filter
            vol_targeted = apply_volatility_target(
                signal=filtered_signal,
                returns=returns,
                annualization=periods_per_year,
                target_annual_volatility=self.config.target_annual_volatility,
                max_leverage=self.config.max_leverage,
            )
            preliminary_position = gross_exposure_cap(vol_targeted, self.config.max_gross_exposure)
            managed_position = smooth_rebalance(
                preliminary_position,
                smoothing=self.config.rebalance_smoothing,
                min_trade_threshold=self.config.min_trade_threshold,
            )
            expected_edge = returns.abs().rolling(24).mean().shift(1).fillna(0.0) * filtered_signal.abs()
            cost_rate = ((self.config.taker_fee_bps + self.config.slippage_bps) / 10_000.0) * self.config.expected_edge_cost_multiplier
            managed_position = apply_trade_quality_filters(
                target_position=managed_position,
                confidence=mixer_table["combined_confidence"],
                expected_edge=expected_edge,
                cost_rate=cost_rate,
                min_holding_bars=self.config.min_holding_bars,
                max_turnover_per_bar=self.config.max_turnover_per_bar,
                low_confidence_threshold=self.config.low_confidence_threshold,
                low_confidence_scale=self.config.low_confidence_scale,
            )
            pre_atr_position = managed_position.copy()
            managed_position = apply_atr_trailing_stop(
                managed_position,
                market,
                atr_window=self.config.atr_stop_window,
                atr_multiplier=self.config.atr_stop_multiplier,
            )

            asset_report = market.join(asset["factor_matrix"])
            asset_report = asset_report.join(factor_table)
            asset_report = asset_report.join(mixer_table)
            asset_report["asset_return"] = returns
            asset_report["legacy_signal"] = legacy_signal
            asset_report["signal"] = combined_signal
            asset_report["regime_filter"] = regime_filter
            asset_report["pre_atr_position"] = pre_atr_position
            asset_report["atr_position"] = managed_position
            asset_report["position"] = managed_position
            asset_report["symbol"] = symbol
            asset_reports.append(asset_report)
            asset_returns.append(returns.rename(symbol))

        returns_frame = pd.concat([series.loc[common_index] for series in asset_returns], axis=1).fillna(0.0)
        position_frame = pd.concat(
            [report["position"].rename(report["symbol"].iloc[0]) for report in asset_reports],
            axis=1,
        ).fillna(0.0)
        risk_scaled_positions = risk_parity_scale(position_frame, returns_frame)
        per_asset_position = risk_scaled_positions.mul(self.config.max_gross_exposure).fillna(0.0)
        per_asset_position = apply_correlation_exposure_cap(
            per_asset_position,
            returns_frame,
            max_correlated_gross_exposure=self.config.max_correlated_gross_exposure,
            correlation_threshold=self.config.correlation_cap_threshold,
            window=self.config.correlation_cap_window,
        )
        if self.config.disabled_entry_utc_hours or self.config.disabled_entry_utc_days:
            per_asset_position = per_asset_position.apply(
                lambda series: apply_entry_session_filter(
                    series,
                    disabled_utc_hours=self.config.disabled_entry_utc_hours,
                    disabled_utc_days=self.config.disabled_entry_utc_days,
                )
            )

        # Orientation gate. market_neutral takes precedence and is applied later
        # (after adaptive weighting) as the final orientation step so the book is
        # guaranteed dollar-neutral. long_only clips shorts to flat here.
        if self.config.long_only and not self.config.market_neutral:
            per_asset_position = per_asset_position.clip(lower=0.0)

        # Adaptive per-asset risk budgeting: de-weight an asset that is in its own
        # losing / cost-eaten regime, keep a healthy one at full size. Uses only
        # trailing net-of-cost performance (lagged) so there is no look-ahead. Runs
        # after long_only so the performance proxy reflects the actual long-or-flat
        # book, and before the portfolio vol target so the re-scale sizes the final
        # risk-budgeted book.
        if self.config.adaptive_asset_weight_enabled:
            per_asset_position = apply_adaptive_asset_weights(
                per_asset_position,
                returns_frame,
                maker_fee_bps=self.config.maker_fee_bps,
                taker_fee_bps=self.config.taker_fee_bps,
                slippage_bps=self.config.slippage_bps,
                window=self.config.adaptive_asset_weight_window,
                floor=self.config.adaptive_asset_weight_floor,
                sharpe_cap=self.config.adaptive_asset_weight_sharpe_cap,
            )

        # Market-neutral orientation: demean the book across assets so it is
        # dollar-neutral (long the top-ranked, short the bottom-ranked) instead of
        # long-or-flat. Applied AFTER adaptive weighting so the demean is the final
        # word on orientation and the long/short legs stay balanced; the downstream
        # vol target only scales rows, preserving neutrality.
        if self.config.market_neutral:
            per_asset_position = apply_cross_sectional_neutralization(
                per_asset_position,
                max_gross_exposure=self.config.max_gross_exposure,
                reverse=self.config.market_neutral_reverse,
            )

        # Portfolio-level vol target: after per-asset vol targeting + risk-parity
        # weighting the book is heavily under-deployed, so re-scale the whole book
        # to the portfolio vol target (bounded) so realized vol tracks the goal.
        if self.config.portfolio_volatility_target_enabled:
            per_asset_position = apply_portfolio_volatility_target(
                per_asset_position,
                returns_frame,
                annualization=periods_per_year,
                target_annual_volatility=self.config.portfolio_volatility_target,
                max_scale=self.config.portfolio_volatility_target_max_scale,
            )

        turnover_frame = per_asset_position.diff().abs().fillna(per_asset_position.abs())
        preliminary_costs = estimate_transaction_costs(
            per_asset_position,
            maker_fee_bps=self.config.maker_fee_bps,
            taker_fee_bps=self.config.taker_fee_bps,
            slippage_bps=self.config.slippage_bps,
        )
        preliminary_returns_frame = per_asset_position.shift(1).fillna(0.0) * returns_frame - preliminary_costs
        preliminary_portfolio_returns = preliminary_returns_frame.sum(axis=1)
        if self.config.soft_drawdown_delever_enabled:
            # Continuous de-lever as drawdown approaches the limit — preserves
            # compounding instead of the binary flatten + cooldown whipsaw.
            drawdown_guard = soft_drawdown_delever(
                pnl_returns=preliminary_portfolio_returns,
                soft_start=self.config.soft_drawdown_start,
                hard_limit=self.config.soft_drawdown_hard_limit,
                min_scale=self.config.soft_drawdown_min_scale,
            )
        else:
            drawdown_guard = apply_drawdown_guard(
                desired_position=pd.Series(1.0, index=common_index),
                pnl_returns=preliminary_portfolio_returns,
                max_drawdown_limit=self.config.max_drawdown_limit,
                cooldown_bars=self.config.cooldown_after_drawdown_bars,
            )
        loss_streak_guard = apply_loss_streak_cooldown(
            desired_position=pd.Series(1.0, index=common_index),
            pnl_returns=preliminary_portfolio_returns,
            loss_streak_limit=self.config.loss_streak_limit,
            cooldown_bars=self.config.loss_streak_cooldown_bars,
        )
        portfolio_guard = (drawdown_guard * loss_streak_guard).clip(0.0, 1.0)
        guarded_positions = per_asset_position.mul(portfolio_guard, axis=0)
        final_turnover = guarded_positions.diff().abs().fillna(guarded_positions.abs())
        final_costs = estimate_transaction_costs(
            guarded_positions,
            maker_fee_bps=self.config.maker_fee_bps,
            taker_fee_bps=self.config.taker_fee_bps,
            slippage_bps=self.config.slippage_bps,
        )
        strategy_returns_frame = guarded_positions.shift(1).fillna(0.0) * returns_frame - final_costs
        strategy_returns = strategy_returns_frame.sum(axis=1)
        equity = self.config.initial_capital * (1.0 + strategy_returns).cumprod()

        summary = pd.DataFrame(index=common_index)
        summary["strategy_return"] = strategy_returns
        summary["equity"] = equity
        summary["portfolio_turnover"] = final_turnover.sum(axis=1)
        summary["portfolio_trading_cost"] = final_costs.sum(axis=1)
        summary["portfolio_exposure"] = guarded_positions.abs().sum(axis=1)
        summary["drawdown_guard"] = drawdown_guard
        summary["loss_streak_guard"] = loss_streak_guard
        summary["portfolio_guard"] = portfolio_guard

        per_asset_reports: list[pd.DataFrame] = []
        for report in asset_reports:
            symbol = report["symbol"].iloc[0]
            asset_slice = report.loc[common_index].copy()
            asset_slice["position"] = guarded_positions[symbol]
            asset_slice["turnover"] = final_turnover[symbol]
            asset_slice["trading_cost"] = final_costs[symbol]
            asset_slice["strategy_return"] = strategy_returns_frame[symbol]
            asset_slice["drawdown_guard"] = drawdown_guard
            asset_slice["loss_streak_guard"] = loss_streak_guard
            per_asset_reports.append(asset_slice)

        report = pd.concat(per_asset_reports).sort_index()
        report["portfolio_strategy_return"] = report.index.map(summary["strategy_return"])
        report["portfolio_equity"] = report.index.map(summary["equity"])
        report["portfolio_turnover"] = report.index.map(summary["portfolio_turnover"])
        report["portfolio_trading_cost"] = report.index.map(summary["portfolio_trading_cost"])
        report["portfolio_exposure"] = report.index.map(summary["portfolio_exposure"])
        report["portfolio_guard"] = report.index.map(summary["portfolio_guard"])

        closed_trades = []
        for asset in bundle.assets:
            symbol = str(asset["symbol"])
            closed_trades.extend(
                extract_closed_trades(
                    guarded_positions[symbol],
                    asset["market"].loc[common_index, "close"],
                    symbol=symbol,
                )
            )
        metrics = compute_metrics(
            strategy_returns,
            periods_per_year,
            self.config.initial_capital,
            trades=closed_trades,
        )
        return BacktestResult(frame=report, metrics=metrics, data_source=bundle.data_source)

    def _build_strategies_for_profile(self, profile: str) -> list[BaseStrategy]:
        default_strategies = build_default_strategies(
            multifactor_supertrend_weight=self.config.multifactor_supertrend_weight,
            multifactor_rsi_weight=self.config.multifactor_rsi_weight,
            multifactor_macd_weight=self.config.multifactor_macd_weight,
            multifactor_bollinger_weight=self.config.multifactor_bollinger_weight,
            multifactor_threshold=self.config.multifactor_threshold,
        )
        if profile == "experimental":
            return default_strategies + build_experimental_strategies(self.config.normalized_experimental_factors())
        # "balanced" and "default" both use default strategies
        return default_strategies

    def _open_interest_features_enabled(self) -> bool:
        if self.config.lookback_days <= LATEST_DATA_ENDPOINT_LOOKBACK_DAYS:
            return True
        return self.config.strategy_profile == "experimental"

    def _slice_market_window(self, market: pd.DataFrame) -> pd.DataFrame:
        sliced = market
        if self.config.start_at:
            start_at = pd.Timestamp(self.config.start_at)
            start_at = start_at.tz_localize("UTC") if start_at.tzinfo is None else start_at.tz_convert("UTC")
            sliced = sliced.loc[sliced.index >= start_at]
        if self.config.end_at:
            end_at = pd.Timestamp(self.config.end_at)
            end_at = end_at.tz_localize("UTC") if end_at.tzinfo is None else end_at.tz_convert("UTC")
            sliced = sliced.loc[sliced.index < end_at]
        if sliced.empty:
            raise ValueError("Configured backtest time window produced no market rows")
        return sliced.copy()

    def _regime_weights(self) -> dict[str, dict[str, float]]:
        base = {
            "trend": {
                "trend_alignment": 1.35,
                "cross_sectional_momentum": 1.30,
                "open_interest_divergence": 1.15,
                "volatility_breakout_quality": 1.25,
                "legacy_signal": 1.10,
                "taker_flow_exhaustion": 0.70,
                "cross_sectional_spread": 0.70,
            },
            "range": {
                "funding_zscore": 1.20,
                "premium_zscore": 1.20,
                "cross_sectional_spread": 1.20,
                "taker_flow_exhaustion": 1.15,
                "volatility_breakout_quality": 0.80,
                "trend_alignment": 0.65,
                "cross_sectional_momentum": 0.70,
            },
            "high_volatility": {
                "volatility_regime": 1.50,
                "trend_alignment": 0.55,
                "legacy_signal": 0.60,
                "cross_sectional_momentum": 0.70,
                "volatility_breakout_quality": 0.35,
            },
            "crowded_carry": {"funding_zscore": 1.45, "premium_zscore": 1.35, "open_interest_divergence": 1.10, "cross_sectional_spread": 1.10},
            "neutral": {},
        }
        multipliers = {
            "trend": self.config.regime_trend_weight,
            "range": self.config.regime_range_weight,
            "high_volatility": self.config.regime_high_volatility_weight,
            "crowded_carry": self.config.regime_crowded_carry_weight,
            "neutral": 1.0,
        }
        return {
            regime: {name: weight * multipliers[regime] for name, weight in weights.items()}
            for regime, weights in base.items()
        }
