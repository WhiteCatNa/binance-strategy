from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import average_true_range, bollinger_bands, ema, macd, realized_volatility, rsi, supertrend_direction, zscore


@dataclass(slots=True)
class StrategySignal:
    name: str
    weights: pd.Series


class BaseStrategy:
    name = "base"

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        raise NotImplementedError


def compute_multifactor_score_matrix(
    frame: pd.DataFrame,
    supertrend_weight: float = 0.30,
    rsi_weight: float = 0.20,
    macd_weight: float = 0.30,
    bollinger_weight: float = 0.20,
) -> pd.DataFrame:
    weights_sum = supertrend_weight + rsi_weight + macd_weight + bollinger_weight
    if weights_sum <= 0:
        raise ValueError("Multi-factor weights must sum to a positive value")
    normalized = {
        "supertrend": supertrend_weight / weights_sum,
        "rsi": rsi_weight / weights_sum,
        "macd": macd_weight / weights_sum,
        "bollinger": bollinger_weight / weights_sum,
    }

    supertrend_score = supertrend_direction(frame, atr_window=10, multiplier=3.0)
    rsi_values = rsi(frame["close"], window=14)
    rsi_score = pd.Series(
        np.where(rsi_values < 35, 1.0, np.where(rsi_values > 65, -1.0, 0.0)),
        index=frame.index,
        dtype=float,
    )
    macd_line, signal_line, histogram = macd(frame["close"])
    macd_score = pd.Series(
        np.where((macd_line > signal_line) & (histogram > 0), 1.0, np.where((macd_line < signal_line) & (histogram < 0), -1.0, 0.0)),
        index=frame.index,
        dtype=float,
    )
    lower_band, middle_band, upper_band = bollinger_bands(frame["close"], window=20, std_mult=2.0)
    bollinger_score = pd.Series(
        np.where(frame["close"] < lower_band, 1.0, np.where(frame["close"] > upper_band, -1.0, np.where(frame["close"] >= middle_band, 0.25, -0.25))),
        index=frame.index,
        dtype=float,
    )

    matrix = pd.DataFrame(
        {
            "supertrend_score": supertrend_score.fillna(0.0),
            "rsi_score": rsi_score.fillna(0.0),
            "macd_score": macd_score.fillna(0.0),
            "bollinger_score": bollinger_score.fillna(0.0),
        },
        index=frame.index,
    )
    matrix["composite_score"] = (
        matrix["supertrend_score"] * normalized["supertrend"]
        + matrix["rsi_score"] * normalized["rsi"]
        + matrix["macd_score"] * normalized["macd"]
        + matrix["bollinger_score"] * normalized["bollinger"]
    ).clip(-1.0, 1.0)
    return matrix


class MultiFactorScoreStrategy(BaseStrategy):
    name = "multifactor_score"

    def __init__(
        self,
        supertrend_weight: float = 0.30,
        rsi_weight: float = 0.20,
        macd_weight: float = 0.30,
        bollinger_weight: float = 0.20,
        threshold: float = 0.15,
    ) -> None:
        self.supertrend_weight = supertrend_weight
        self.rsi_weight = rsi_weight
        self.macd_weight = macd_weight
        self.bollinger_weight = bollinger_weight
        self.threshold = threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        matrix = compute_multifactor_score_matrix(
            frame,
            supertrend_weight=self.supertrend_weight,
            rsi_weight=self.rsi_weight,
            macd_weight=self.macd_weight,
            bollinger_weight=self.bollinger_weight,
        )
        composite = matrix["composite_score"]
        weights = pd.Series(
            np.where(composite >= self.threshold, 1.0, np.where(composite <= -self.threshold, -1.0, 0.0)),
            index=frame.index,
            dtype=float,
        )
        return StrategySignal(self.name, weights.fillna(0.0))


class TrendEmaStrategy(BaseStrategy):
    name = "trend_ema"

    def __init__(self, fast: int = 24, slow: int = 96) -> None:
        self.fast = fast
        self.slow = slow

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        fast_ema = ema(frame["close"], self.fast)
        slow_ema = ema(frame["close"], self.slow)
        raw = np.sign(fast_ema - slow_ema)
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class MeanReversionZScoreStrategy(BaseStrategy):
    name = "mean_reversion_zscore"

    def __init__(self, window: int = 48, threshold: float = 1.6) -> None:
        self.window = window
        self.threshold = threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        deviations = zscore(frame["close"], self.window)
        raw = np.where(deviations > self.threshold, -1.0, np.where(deviations < -self.threshold, 1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class BreakoutAtrStrategy(BaseStrategy):
    name = "breakout_atr"

    def __init__(self, lookback: int = 72, atr_window: int = 24, buffer_mult: float = 0.4) -> None:
        self.lookback = lookback
        self.atr_window = atr_window
        self.buffer_mult = buffer_mult

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        atr = average_true_range(frame, self.atr_window)
        upper = frame["close"].rolling(self.lookback).max().shift(1) + atr * self.buffer_mult
        lower = frame["close"].rolling(self.lookback).min().shift(1) - atr * self.buffer_mult
        raw = np.where(frame["close"] > upper, 1.0, np.where(frame["close"] < lower, -1.0, np.nan))
        weights = pd.Series(raw, index=frame.index).ffill().fillna(0.0)
        return StrategySignal(self.name, weights)


class VolumeMomentumStrategy(BaseStrategy):
    name = "volume_momentum"

    def __init__(self, price_window: int = 36, volume_window: int = 24, confirmation_threshold: float = 1.1) -> None:
        self.price_window = price_window
        self.volume_window = volume_window
        self.confirmation_threshold = confirmation_threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        price_momentum = frame["close"].pct_change(self.price_window)
        volume_ratio = frame["volume"] / frame["volume"].rolling(self.volume_window).mean()
        long_signal = (price_momentum > 0) & (volume_ratio > self.confirmation_threshold)
        short_signal = (price_momentum < 0) & (volume_ratio > self.confirmation_threshold)
        raw = np.where(long_signal, 1.0, np.where(short_signal, -1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class FundingCarryStrategy(BaseStrategy):
    name = "funding_carry"

    def __init__(self, window: int = 21, threshold: float = 0.00001) -> None:
        self.window = window
        self.threshold = threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        funding_rate = frame.get("funding_rate", pd.Series(0.0, index=frame.index))
        smoothed = funding_rate.rolling(self.window).mean()
        raw = np.where(smoothed > self.threshold, -1.0, np.where(smoothed < -self.threshold, 1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class OpenInterestDivergenceStrategy(BaseStrategy):
    name = "open_interest_divergence"

    def __init__(self, momentum_window: int = 24, oi_window: int = 24, oi_threshold: float = 0.012) -> None:
        self.momentum_window = momentum_window
        self.oi_window = oi_window
        self.oi_threshold = oi_threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        price_momentum = frame["close"].pct_change(self.momentum_window).fillna(0.0)
        oi_change = frame.get("open_interest_change", pd.Series(0.0, index=frame.index)).rolling(self.oi_window).mean().fillna(0.0)
        funding_bias = frame.get("funding_rate", pd.Series(0.0, index=frame.index)).rolling(max(4, self.oi_window // 4)).mean().fillna(0.0)

        long_squeeze_reversal = (price_momentum > 0) & (oi_change < -self.oi_threshold) & (funding_bias <= 0)
        short_squeeze_reversal = (price_momentum < 0) & (oi_change < -self.oi_threshold) & (funding_bias >= 0)
        crowded_trend_long = (price_momentum > 0) & (oi_change > self.oi_threshold) & (funding_bias > 0)
        crowded_trend_short = (price_momentum < 0) & (oi_change > self.oi_threshold) & (funding_bias < 0)

        raw = np.where(
            crowded_trend_long,
            1.0,
            np.where(
                crowded_trend_short,
                -1.0,
                np.where(long_squeeze_reversal, -1.0, np.where(short_squeeze_reversal, 1.0, 0.0)),
            ),
        )
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class TakerFlowImbalanceStrategy(BaseStrategy):
    name = "taker_flow_imbalance"

    def __init__(self, window: int = 24, threshold: float = 0.08) -> None:
        self.window = window
        self.threshold = threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        imbalance = frame.get("taker_flow_imbalance", pd.Series(0.0, index=frame.index)).rolling(self.window).mean()
        raw = np.where(imbalance > self.threshold, 1.0, np.where(imbalance < -self.threshold, -1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class CrowdSentimentLongShortStrategy(BaseStrategy):
    name = "crowd_sentiment_long_short"

    def __init__(self, window: int = 48, zscore_threshold: float = 1.2, momentum_window: int = 12) -> None:
        self.window = window
        self.zscore_threshold = zscore_threshold
        self.momentum_window = momentum_window

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        crowding = zscore(frame.get("global_long_short_log_ratio", pd.Series(0.0, index=frame.index)), self.window)
        ratio_momentum = frame.get("global_long_short_ratio_change", pd.Series(0.0, index=frame.index)).rolling(self.momentum_window).mean()
        funding_bias = frame.get("funding_rate", pd.Series(0.0, index=frame.index)).rolling(self.momentum_window).mean()
        crowded_longs = (crowding > self.zscore_threshold) & (ratio_momentum > 0) & (funding_bias >= 0)
        crowded_shorts = (crowding < -self.zscore_threshold) & (ratio_momentum < 0) & (funding_bias <= 0)
        raw = np.where(crowded_longs, -1.0, np.where(crowded_shorts, 1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class PremiumIndexReversionStrategy(BaseStrategy):
    name = "premium_index_reversion"

    def __init__(self, window: int = 72, zscore_threshold: float = 1.5, momentum_window: int = 12) -> None:
        self.window = window
        self.zscore_threshold = zscore_threshold
        self.momentum_window = momentum_window

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        premium = frame.get("premium_index", pd.Series(0.0, index=frame.index))
        premium_z = zscore(premium, self.window)
        premium_momentum = frame.get("premium_index_change", pd.Series(0.0, index=frame.index)).rolling(self.momentum_window).mean()
        price_momentum = frame["close"].pct_change(self.momentum_window).fillna(0.0)

        expensive_and_stalling = (premium_z > self.zscore_threshold) & (premium_momentum <= 0) & (price_momentum >= 0)
        cheap_and_recovering = (premium_z < -self.zscore_threshold) & (premium_momentum >= 0) & (price_momentum <= 0)
        raw = np.where(expensive_and_stalling, -1.0, np.where(cheap_and_recovering, 1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class BasisCarryMomentumStrategy(BaseStrategy):
    name = "basis_carry_momentum"

    def __init__(self, basis_window: int = 24, funding_window: int = 36, momentum_window: int = 48) -> None:
        self.basis_window = basis_window
        self.funding_window = funding_window
        self.momentum_window = momentum_window

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        premium = frame.get("premium_index", pd.Series(0.0, index=frame.index))
        funding_rate = frame.get("funding_rate", pd.Series(0.0, index=frame.index))
        price_momentum = frame["close"].pct_change(self.momentum_window).fillna(0.0)

        basis_trend = premium.rolling(self.basis_window).mean().fillna(0.0)
        funding_trend = funding_rate.rolling(self.funding_window).mean().fillna(0.0)
        premium_momentum = frame.get("premium_index_change", pd.Series(0.0, index=frame.index)).rolling(self.funding_window).mean().fillna(0.0)

        bullish_carry = (basis_trend > 0) & (funding_trend > 0) & (price_momentum > 0) & (premium_momentum >= 0)
        bearish_carry = (basis_trend < 0) & (funding_trend < 0) & (price_momentum < 0) & (premium_momentum <= 0)
        basis_unwind_short = (basis_trend > 0) & (funding_trend > 0) & (premium_momentum < 0) & (price_momentum <= 0)
        basis_unwind_long = (basis_trend < 0) & (funding_trend < 0) & (premium_momentum > 0) & (price_momentum >= 0)

        raw = np.where(
            bullish_carry,
            1.0,
            np.where(
                bearish_carry,
                -1.0,
                np.where(basis_unwind_short, -1.0, np.where(basis_unwind_long, 1.0, 0.0)),
            ),
        )
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


class BasisCarryDefensiveStrategy(BaseStrategy):
    name = "basis_carry_defensive"

    def __init__(
        self,
        basis_window: int = 24,
        funding_window: int = 36,
        momentum_window: int = 48,
        volatility_window: int = 48,
        annualization: float = 365 * 24,
        max_annual_volatility: float = 0.20,
    ) -> None:
        self.inner = BasisCarryMomentumStrategy(
            basis_window=basis_window,
            funding_window=funding_window,
            momentum_window=momentum_window,
        )
        self.volatility_window = volatility_window
        self.annualization = annualization
        self.max_annual_volatility = max_annual_volatility

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        base = self.inner.generate(frame).weights
        returns = frame["close"].pct_change().fillna(0.0)
        realized = realized_volatility(returns, window=self.volatility_window, annualization=self.annualization)
        gate = (realized <= self.max_annual_volatility).astype(float).fillna(0.0)
        return StrategySignal(self.name, base * gate)


class TopTraderAccountRatioStrategy(BaseStrategy):
    name = "top_trader_account_ratio"

    def __init__(self, window: int = 48, zscore_threshold: float = 1.0, divergence_threshold: float = 0.08) -> None:
        self.window = window
        self.zscore_threshold = zscore_threshold
        self.divergence_threshold = divergence_threshold

    def generate(self, frame: pd.DataFrame) -> StrategySignal:
        top_log_ratio = frame.get("top_trader_long_short_log_ratio", pd.Series(0.0, index=frame.index))
        crowd_log_ratio = frame.get("global_long_short_log_ratio", pd.Series(0.0, index=frame.index))
        divergence = (top_log_ratio - crowd_log_ratio).fillna(0.0)
        top_crowding = zscore(top_log_ratio, self.window)
        funding_bias = frame.get("funding_rate", pd.Series(0.0, index=frame.index)).rolling(self.window // 4).mean()

        strong_top_longs = (top_crowding > self.zscore_threshold) & (divergence > self.divergence_threshold) & (funding_bias <= 0)
        strong_top_shorts = (top_crowding < -self.zscore_threshold) & (divergence < -self.divergence_threshold) & (funding_bias >= 0)
        raw = np.where(strong_top_longs, 1.0, np.where(strong_top_shorts, -1.0, 0.0))
        weights = pd.Series(raw, index=frame.index).fillna(0.0)
        return StrategySignal(self.name, weights)


def build_default_strategies(
    multifactor_supertrend_weight: float = 0.30,
    multifactor_rsi_weight: float = 0.20,
    multifactor_macd_weight: float = 0.30,
    multifactor_bollinger_weight: float = 0.20,
    multifactor_threshold: float = 0.15,
) -> list[BaseStrategy]:
    return [
        MultiFactorScoreStrategy(
            supertrend_weight=multifactor_supertrend_weight,
            rsi_weight=multifactor_rsi_weight,
            macd_weight=multifactor_macd_weight,
            bollinger_weight=multifactor_bollinger_weight,
            threshold=multifactor_threshold,
        ),
        TrendEmaStrategy(),
        MeanReversionZScoreStrategy(),
        BreakoutAtrStrategy(),
        VolumeMomentumStrategy(),
        FundingCarryStrategy(),
    ]


EXPERIMENTAL_STRATEGY_BUILDERS: dict[str, type[BaseStrategy]] = {
    TakerFlowImbalanceStrategy.name: TakerFlowImbalanceStrategy,
    CrowdSentimentLongShortStrategy.name: CrowdSentimentLongShortStrategy,
    PremiumIndexReversionStrategy.name: PremiumIndexReversionStrategy,
    TopTraderAccountRatioStrategy.name: TopTraderAccountRatioStrategy,
    OpenInterestDivergenceStrategy.name: OpenInterestDivergenceStrategy,
    BasisCarryMomentumStrategy.name: BasisCarryMomentumStrategy,
    BasisCarryDefensiveStrategy.name: BasisCarryDefensiveStrategy,
}


def build_experimental_strategies(enabled_factors: tuple[str, ...] | None = None) -> list[BaseStrategy]:
    factor_names = enabled_factors or tuple(EXPERIMENTAL_STRATEGY_BUILDERS)
    strategies: list[BaseStrategy] = []
    for name in factor_names:
        builder = EXPERIMENTAL_STRATEGY_BUILDERS.get(name)
        if builder is not None:
            strategies.append(builder())
    return strategies


def build_regime_filter(
    frame: pd.DataFrame,
    annualization: float,
    trend_span: int = 200,
    volatility_window: int = 72,
    high_volatility_cutoff: float = 0.55,
) -> pd.Series:
    trend = ema(frame["close"], trend_span)
    returns = frame["close"].pct_change().fillna(0.0)
    realized = realized_volatility(returns, window=volatility_window, annualization=annualization)
    trend_state = (frame["close"] >= trend).astype(float)
    trend_bias = trend_state * 1.0 + (1.0 - trend_state) * 0.35
    volatility_gate = (realized <= high_volatility_cutoff).astype(float)
    volatility_bias = volatility_gate * 1.0 + (1.0 - volatility_gate) * 0.4
    return (trend_bias * volatility_bias).clip(0.0, 1.0).fillna(0.0)


def build_open_interest_filter(
    frame: pd.DataFrame,
    window: int = 24,
    oi_threshold: float = 0.015,
    reduction_factor: float = 0.55,
) -> pd.Series:
    oi_change = frame.get("open_interest_change", pd.Series(0.0, index=frame.index)).rolling(window).mean()
    price_momentum = frame["close"].pct_change(window // 2).fillna(0.0)
    crowded = (oi_change.abs() > oi_threshold) & (oi_change * price_momentum > 0)
    filter_series = pd.Series(1.0, index=frame.index)
    filter_series.loc[crowded] = reduction_factor
    return filter_series.clip(0.0, 1.0).fillna(1.0)
