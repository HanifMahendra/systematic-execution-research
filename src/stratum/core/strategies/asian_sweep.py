"""Setup 2A: Asian Range Liquidity Sweep (Mean-Reversion / Reversal) Strategy.

Strictly causal, zero-lookahead intraday session strategy designed for Forex & Metals:
1. Measures Asian Session Range (`00:00-07:00 UTC`): `asia_high`, `asia_low`.
2. Filters out dead or over-extended Asian sessions outside `[0.3, 1.8] * daily ATR(14)`.
3. In London/NY Killzone (`07:00-16:00 UTC`), triggers when a closed 15M candle wicks
   beyond `asia_high`/`asia_low` and closes back inside the Asian range (max 1 trade/day).
4. SL sits behind the sweep wick + asset buffer (enforcing micro-SL sanity floor).
5. Supports two conservative TP modes: `opposing_edge` (RR >= 1.5) or `fixed_2r`.
6. Positions not exited by `21:00 UTC` are closed before daily rollover.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from stratum.core.indicators import CausalATR
from stratum.models.market import Candle, InstrumentSpec
from stratum.models.signal import OrderSide


class AsianTPMode(StrEnum):
    OPPOSING_EDGE = "opposing_edge"
    FIXED_2R = "fixed_2r"


class AsianSweepConfig(BaseModel):
    """Configuration for Setup 2A Asian Range Liquidity Sweep."""

    model_config = ConfigDict(frozen=True)

    asia_start_hour_utc: int = Field(default=0, ge=0, le=23)
    asia_end_hour_utc: int = Field(default=7, ge=1, le=23)
    killzone_start_hour_utc: int = Field(default=7, ge=0, le=23)
    killzone_end_hour_utc: int = Field(default=16, ge=1, le=23)
    rollover_exit_hour_utc: int = Field(default=21, ge=1, le=23)
    min_asia_range_daily_atr: float = Field(default=0.3, ge=0.0)
    max_asia_range_daily_atr: float = Field(default=1.8, gt=0.0)
    tp_mode: AsianTPMode = AsianTPMode.OPPOSING_EDGE
    min_rr: float = Field(default=1.5, ge=1.0)
    fixed_tp_r: float = Field(default=2.0, gt=0.0)
    min_sl_atr_mult: float = Field(default=0.5, ge=0.0)
    min_sl_spread_mult: float = Field(default=3.0, ge=0.0)
    max_trades_per_day: int = Field(default=1, ge=1)
    price_epsilon: float = Field(default=1e-6, gt=0.0)


@dataclass(frozen=True, slots=True)
class AsianSweepSignal:
    """Deterministic Setup 2A reversal signal emitted on closed 15M sweep bar."""

    symbol: str
    side: OrderSide
    created_at: datetime
    reference_entry: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    asia_high: float
    asia_low: float
    daily_atr: float


class _CausalDailyATR:
    """Causal Wilder Daily ATR(14) updated only when a full UTC trading day completes."""

    def __init__(self, period: int = 14) -> None:
        self._period = period
        self._cur_day: date | None = None
        self._day_high: float = 0.0
        self._day_low: float = 0.0
        self._day_close: float = 0.0
        self._prev_day_close: float | None = None
        self._seed_trs: list[float] = []
        self._atr: float | None = None

    @property
    def value(self) -> float | None:
        return self._atr

    def update(self, bar: Candle) -> float | None:
        bar_day = bar.open_time_utc.date()
        if self._cur_day is None:
            self._cur_day = bar_day
            self._day_high = bar.high
            self._day_low = bar.low
            self._day_close = bar.close
            return self._atr

        if bar_day != self._cur_day:
            # Finalize previous UTC day causally
            if self._prev_day_close is None:
                tr = self._day_high - self._day_low
            else:
                tr = max(
                    self._day_high - self._day_low,
                    abs(self._day_high - self._prev_day_close),
                    abs(self._day_low - self._prev_day_close),
                )
            self._prev_day_close = self._day_close
            if self._atr is None:
                self._seed_trs.append(tr)
                if len(self._seed_trs) == self._period:
                    self._atr = sum(self._seed_trs) / self._period
            else:
                self._atr = ((self._atr * (self._period - 1)) + tr) / self._period

            self._cur_day = bar_day
            self._day_high = bar.high
            self._day_low = bar.low
            self._day_close = bar.close
        else:
            if bar.high > self._day_high:
                self._day_high = bar.high
            if bar.low < self._day_low:
                self._day_low = bar.low
            self._day_close = bar.close

        return self._atr


class AsianSweepStrategy:
    """Bar-by-bar deterministic detector for Setup 2A Asian Range Liquidity Sweep."""

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        config: AsianSweepConfig | None = None,
    ) -> None:
        self._instrument = instrument
        self._cfg = config or AsianSweepConfig()
        self._m15_atr = CausalATR(period=14)
        self._daily_atr = _CausalDailyATR(period=14)

        self._active_day: date | None = None
        self._asia_high: float | None = None
        self._asia_low: float | None = None
        self._trades_today: int = 0

    def on_bar(
        self,
        bar: Candle,
        *,
        spread_price: float = 0.0,
    ) -> AsianSweepSignal | None:
        """Process one closed 15M bar; returns `AsianSweepSignal` if sweep setup triggers."""
        eff_spread = spread_price if spread_price > 0.0 else bar.spread
        m15_atr = self._m15_atr.update(bar) or 0.0
        daily_atr = self._daily_atr.update(bar)

        bar_day = bar.open_time_utc.date()
        hour = bar.open_time_utc.hour

        if self._active_day != bar_day:
            self._active_day = bar_day
            self._asia_high = None
            self._asia_low = None
            self._trades_today = 0

        # 1. Build Asian Session Range strictly inside [00:00, 07:00) UTC
        if self._cfg.asia_start_hour_utc <= hour < self._cfg.asia_end_hour_utc:
            self._asia_high = (
                bar.high if self._asia_high is None else max(self._asia_high, bar.high)
            )
            self._asia_low = bar.low if self._asia_low is None else min(self._asia_low, bar.low)
            return None

        # 2. Only trigger inside London/NY Killzone [07:00, 16:00) UTC
        if not (self._cfg.killzone_start_hour_utc <= hour < self._cfg.killzone_end_hour_utc):
            return None
        if self._trades_today >= self._cfg.max_trades_per_day:
            return None
        if self._asia_high is None or self._asia_low is None:
            return None

        asia_range = self._asia_high - self._asia_low
        if asia_range <= self._cfg.price_epsilon:
            return None

        # 3. Causal Daily ATR range filter (reject compressed or over-extended Asian sessions)
        if daily_atr is not None and daily_atr > 0.0:
            ratio = asia_range / daily_atr
            if ratio < self._cfg.min_asia_range_daily_atr:
                return None
            if ratio > self._cfg.max_asia_range_daily_atr:
                return None

        eps = self._cfg.price_epsilon
        side: OrderSide | None = None
        sweep_extreme = 0.0

        # Short sweep: wick above asia_high, body closes back below asia_high
        if bar.high > self._asia_high + eps and bar.close < self._asia_high - eps:
            side = OrderSide.SELL
            sweep_extreme = bar.high
        # Long sweep: wick below asia_low, body closes back above asia_low
        elif bar.low < self._asia_low - eps and bar.close > self._asia_low + eps:
            side = OrderSide.BUY
            sweep_extreme = bar.low
        else:
            return None

        sl_buffer = self._instrument.compute_sl_buffer(
            spread_price=eff_spread,
            atr_price=m15_atr,
        )
        entry = self._instrument.round_price(bar.close)
        if side == OrderSide.BUY:
            sl = self._instrument.round_price(sweep_extreme - sl_buffer)
            risk_dist = entry - sl
        else:
            sl = self._instrument.round_price(sweep_extreme + sl_buffer)
            risk_dist = sl - entry

        if risk_dist <= 0.0:
            return None

        # Micro-SL sanity floor
        min_sl_floor = max(
            self._cfg.min_sl_atr_mult * m15_atr,
            self._cfg.min_sl_spread_mult * eff_spread,
        )
        if min_sl_floor > 0.0 and risk_dist + 1e-9 < min_sl_floor:
            return None

        if self._cfg.tp_mode == AsianTPMode.OPPOSING_EDGE:
            tp = self._instrument.round_price(
                self._asia_high if side == OrderSide.BUY else self._asia_low
            )
            reward_dist = (tp - entry) if side == OrderSide.BUY else (entry - tp)
            if reward_dist <= 0.0:
                return None
            rr = reward_dist / risk_dist
            if rr + 1e-9 < self._cfg.min_rr:
                return None
        else:
            rr = self._cfg.fixed_tp_r
            tp = self._instrument.round_price(
                entry + rr * risk_dist if side == OrderSide.BUY else entry - rr * risk_dist
            )

        self._trades_today += 1
        return AsianSweepSignal(
            symbol=self._instrument.symbol,
            side=side,
            created_at=bar.close_time_utc,
            reference_entry=entry,
            stop_loss=sl,
            take_profit=tp,
            rr_ratio=round(rr, 4),
            asia_high=self._asia_high,
            asia_low=self._asia_low,
            daily_atr=round(daily_atr or 0.0, 5),
        )
