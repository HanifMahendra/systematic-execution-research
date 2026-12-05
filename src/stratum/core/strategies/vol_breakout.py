"""Track 3: HTF Volatility Compression Breakout (1H Breakout + 4H EMA Trend Filter).

Strictly causal, zero-lookahead strategy:
1. Compression (Squeeze) Filter: on bar `t-1` (strictly BEFORE breakout), 1H
   `ATR(14) / SMA(ATR(14), 50) < 0.90`.
2. Breakout Trigger: closed 1H bar `t` closes above Donchian High(20) (Long) or
   below Donchian Low(20) (Short) computed strictly over the prior 20 closed 1H bars.
3. HTF Trend Filter: aligned with closed 4H `EMA(50)` (`last_4h_close > ema50_4h`
   for Long; `< ema50_4h` for Short), updated ONLY when 4H candles close.
4. Exit Schemes:
   - `fixed_2_5r`: Initial SL = `2.0 * ATR(14)` 1H, TP = `2.5R`.
   - `atr_trailing`: Initial SL = `2.0 * ATR(14)` 1H, trailing stop `2.5 * ATR(14)`
     activated once profit reaches `+1.5R` (no hard TP).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from stratum.core.indicators import CausalATR
from stratum.core.resampler import ClosedBarResampler
from stratum.models.market import Candle, InstrumentSpec, Timeframe
from stratum.models.signal import OrderSide


class BreakoutExitMode(StrEnum):
    FIXED_2_5R = "fixed_2_5r"
    ATR_TRAILING = "atr_trailing"


class VolBreakoutConfig(BaseModel):
    """Configuration for Track 3 HTF Volatility Compression Breakout."""

    model_config = ConfigDict(frozen=True)

    donchian_period: int = Field(default=20, ge=5, le=100)
    atr_period: int = Field(default=14, ge=2, le=50)
    atr_ma_period: int = Field(default=50, ge=10, le=200)
    max_compression_atr_ratio: float = Field(default=0.90, gt=0.0, le=2.0)
    htf_ema_period: int = Field(default=50, ge=5, le=200)
    sl_atr_mult: float = Field(default=2.0, gt=0.0)
    exit_mode: BreakoutExitMode = BreakoutExitMode.FIXED_2_5R
    fixed_tp_r: float = Field(default=2.5, gt=0.0)
    trail_activation_r: float = Field(default=1.5, gt=0.0)
    trail_atr_mult: float = Field(default=2.5, gt=0.0)
    session_anchor_tz: str = "America/New_York"
    session_anchor_hour: int = Field(default=17, ge=0, le=23)
    price_epsilon: float = Field(default=1e-6, gt=0.0)


@dataclass(frozen=True, slots=True)
class VolBreakoutSignal:
    """Deterministic breakout signal emitted on closed 1H bar."""

    symbol: str
    side: OrderSide
    created_at: datetime
    reference_entry: float
    stop_loss: float
    take_profit: float | None
    atr_1h: float
    prev_atr_ratio: float
    htf_ema_4h: float


class _CausalEMA:
    """Streaming causal EMA seeded with SMA over the first `period` closed bars."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("EMA period must be >= 1.")
        self._period = period
        self._k = 2.0 / (period + 1)
        self._seed: list[float] = []
        self._ema: float | None = None

    @property
    def value(self) -> float | None:
        return self._ema

    def update(self, price: float) -> float | None:
        if self._ema is None:
            self._seed.append(price)
            if len(self._seed) == self._period:
                self._ema = sum(self._seed) / self._period
        else:
            self._ema = (price * self._k) + (self._ema * (1.0 - self._k))
        return self._ema


class VolBreakoutStrategy:
    """Bar-by-bar strictly causal 1H Volatility Compression Breakout + 4H EMA(50) strategy."""

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        config: VolBreakoutConfig | None = None,
    ) -> None:
        self._instrument = instrument
        self._cfg = config or VolBreakoutConfig()
        self._atr_1h = CausalATR(period=self._cfg.atr_period)
        self._atr_hist: deque[float] = deque(maxlen=self._cfg.atr_ma_period)
        self._prev_atr_ratio: float | None = None

        self._dc_highs: deque[float] = deque(maxlen=self._cfg.donchian_period)
        self._dc_lows: deque[float] = deque(maxlen=self._cfg.donchian_period)

        self._h4_resampler = ClosedBarResampler(
            target_tf=Timeframe.H4,
            anchor_tz=self._cfg.session_anchor_tz,
            anchor_hour=self._cfg.session_anchor_hour,
        )
        self._h4_ema = _CausalEMA(period=self._cfg.htf_ema_period)
        self._last_h4_close: float | None = None

    @property
    def current_atr_1h(self) -> float | None:
        return self._atr_1h.value

    @property
    def htf_ema_4h(self) -> float | None:
        return self._h4_ema.value

    def on_1h_bar(self, bar: Candle) -> VolBreakoutSignal | None:
        """Process one closed 1H bar; returns `VolBreakoutSignal` if all rules align."""
        if bar.timeframe != Timeframe.H1:
            raise ValueError(f"Expected 1H bar, got {bar.timeframe}.")

        # 1. Update closed 4H resampler & 4H EMA(50) ONLY when a 4H bucket finishes
        closed_h4 = self._h4_resampler.update(bar)
        if closed_h4 is not None:
            self._last_h4_close = closed_h4.close
            self._h4_ema.update(closed_h4.close)

        # 2. Capture prior-bar compression ratio & prior-20-bar Donchian bounds BEFORE updating
        prev_ratio = self._prev_atr_ratio
        dc_ready = len(self._dc_highs) == self._cfg.donchian_period
        dc_high = max(self._dc_highs) if dc_ready else 0.0
        dc_low = min(self._dc_lows) if dc_ready else 0.0

        # 3. Update 1H ATR & current ATR ratio (causal)
        atr_val = self._atr_1h.update(bar)
        cur_ratio: float | None = None
        if atr_val is not None:
            self._atr_hist.append(atr_val)
            if len(self._atr_hist) == self._cfg.atr_ma_period:
                mean_atr = sum(self._atr_hist) / len(self._atr_hist)
                cur_ratio = (atr_val / mean_atr) if mean_atr > 1e-12 else 1.0

        # 4. Evaluate breakout signal using strictly causal prior-bar state
        signal: VolBreakoutSignal | None = None
        ema4h = self._h4_ema.value
        h4_close = self._last_h4_close
        eps = self._cfg.price_epsilon

        if (
            dc_ready
            and prev_ratio is not None
            and atr_val is not None
            and atr_val > eps
            and ema4h is not None
            and h4_close is not None
            and prev_ratio < self._cfg.max_compression_atr_ratio
        ):
            side: OrderSide | None = None
            if bar.close > dc_high + eps and h4_close > ema4h + eps:
                side = OrderSide.BUY
            elif bar.close < dc_low - eps and h4_close < ema4h - eps:
                side = OrderSide.SELL

            if side is not None:
                entry = self._instrument.round_price(bar.close)
                sl_dist = self._cfg.sl_atr_mult * atr_val
                if side == OrderSide.BUY:
                    sl = self._instrument.round_price(entry - sl_dist)
                    tp = (
                        self._instrument.round_price(entry + self._cfg.fixed_tp_r * sl_dist)
                        if self._cfg.exit_mode == BreakoutExitMode.FIXED_2_5R
                        else None
                    )
                else:
                    sl = self._instrument.round_price(entry + sl_dist)
                    tp = (
                        self._instrument.round_price(entry - self._cfg.fixed_tp_r * sl_dist)
                        if self._cfg.exit_mode == BreakoutExitMode.FIXED_2_5R
                        else None
                    )

                signal = VolBreakoutSignal(
                    symbol=self._instrument.symbol,
                    side=side,
                    created_at=bar.close_time_utc,
                    reference_entry=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    atr_1h=round(atr_val, 6),
                    prev_atr_ratio=round(prev_ratio, 4),
                    htf_ema_4h=round(ema4h, 6),
                )

        # 5. Append current bar to Donchian window & store current ratio for NEXT bar
        self._dc_highs.append(bar.high)
        self._dc_lows.append(bar.low)
        self._prev_atr_ratio = cur_ratio

        return signal
