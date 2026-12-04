"""Causal indicators used for SL buffers and ML meta-labeling feature snapshots."""

from __future__ import annotations

from collections import deque

from stratum.models.market import Candle


class CausalATR:
    """Streaming Wilder ATR (causal, O(1) per closed bar, zero lookahead)."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("ATR period must be >= 1.")
        self._period = period
        self._prev_close: float | None = None
        self._seed_trs: list[float] = []
        self._atr: float | None = None

    @property
    def value(self) -> float | None:
        """Current ATR value, or None until `period` bars have closed."""
        return self._atr

    def update(self, candle: Candle) -> float | None:
        if self._prev_close is None:
            tr = candle.high - candle.low
        else:
            tr = max(
                candle.high - candle.low,
                abs(candle.high - self._prev_close),
                abs(candle.low - self._prev_close),
            )
        self._prev_close = candle.close

        if self._atr is None:
            self._seed_trs.append(tr)
            if len(self._seed_trs) == self._period:
                self._atr = sum(self._seed_trs) / self._period
        else:
            self._atr = ((self._atr * (self._period - 1)) + tr) / self._period

        return self._atr


class CausalRegimeTracker:
    """Tracks strictly causal HTF (4H) regime features from closed HTF bars only.

    Computes:
    - `efficiency_ratio`: Kaufman Efficiency Ratio over `er_period` closed bars ∈ [0, 1].
    - `atr_ratio`: `ATR(atr_period) / SMA(ATR, atr_ma_period)` (1.0 = neutral volatility).
    """

    def __init__(
        self,
        *,
        er_period: int = 10,
        atr_period: int = 14,
        atr_ma_period: int = 50,
    ) -> None:
        if er_period < 2:
            raise ValueError("er_period must be >= 2.")
        self._er_period = er_period
        self._closes: deque[float] = deque(maxlen=er_period + 1)
        self._atr = CausalATR(period=atr_period)
        self._atr_history: deque[float] = deque(maxlen=atr_ma_period)
        self._efficiency_ratio: float = 0.0
        self._atr_ratio: float = 1.0

    @property
    def efficiency_ratio(self) -> float:
        return self._efficiency_ratio

    @property
    def atr_ratio(self) -> float:
        return self._atr_ratio

    def update(self, candle: Candle) -> tuple[float, float]:
        """Update with one closed HTF candle and return `(efficiency_ratio, atr_ratio)`."""
        self._closes.append(candle.close)
        if len(self._closes) == self._er_period + 1:
            direction = abs(self._closes[-1] - self._closes[0])
            volatility = sum(
                abs(self._closes[i] - self._closes[i - 1]) for i in range(1, len(self._closes))
            )
            self._efficiency_ratio = (direction / volatility) if volatility > 1e-12 else 0.0

        atr_val = self._atr.update(candle)
        if atr_val is not None:
            self._atr_history.append(atr_val)
            mean_atr = sum(self._atr_history) / len(self._atr_history)
            self._atr_ratio = (atr_val / mean_atr) if mean_atr > 1e-12 else 1.0

        return self._efficiency_ratio, self._atr_ratio
