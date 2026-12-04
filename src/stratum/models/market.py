"""Core market data and multi-asset instrument specification contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Timeframe(StrEnum):
    """Supported chart timeframes in ascending order."""

    M5 = "5M"
    M15 = "15M"
    H1 = "1H"
    H4 = "4H"

    @property
    def minutes(self) -> int:
        return {
            Timeframe.M5: 5,
            Timeframe.M15: 15,
            Timeframe.H1: 60,
            Timeframe.H4: 240,
        }[self]


class AssetClass(StrEnum):
    """Supported instrument asset classes."""

    FOREX = "forex"
    METAL = "metal"
    CRYPTO = "crypto"


class SLBufferMode(StrEnum):
    """Method used to pad stop-loss distance beyond liquidity sweep extreme."""

    SPREAD = "spread"
    ATR = "atr"
    FIXED_POINTS = "fixed_points"


@dataclass(frozen=True, slots=True)
class Candle:
    """Immutable closed OHLCV bar used in the hot-path strategy and backtest engines.

    Timestamps are strictly timezone-aware UTC. `close_time` is the causal
    visibility boundary: no logic may inspect a bar before `close_time`.
    """

    symbol: str
    timeframe: Timeframe
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread: float = 0.0

    def __post_init__(self) -> None:
        if self.open_time.tzinfo is None or self.close_time.tzinfo is None:
            raise ValueError("Candle timestamps must be timezone-aware (UTC).")
        if self.close_time <= self.open_time:
            raise ValueError("Candle close_time must be strictly after open_time.")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError("Invalid OHLC bounds: low/high violate open/close range.")
        if min(self.open, self.high, self.low, self.close) <= 0.0:
            raise ValueError("Candle prices must be strictly positive.")
        if self.volume < 0.0:
            raise ValueError("Candle volume cannot be negative.")
        if self.spread < 0.0:
            raise ValueError("Candle spread cannot be negative.")

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def body_high(self) -> float:
        return max(self.open, self.close)

    @property
    def body_low(self) -> float:
        return min(self.open, self.close)

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def range_size(self) -> float:
        return self.high - self.low

    @property
    def open_time_utc(self) -> datetime:
        return self.open_time.astimezone(UTC)

    @property
    def close_time_utc(self) -> datetime:
        return self.close_time.astimezone(UTC)


class InstrumentSpec(BaseModel):
    """Per-symbol multi-asset specification for accurate sizing, precision, and SL buffers.

    Avoids hardcoding Forex pip formulas so USDJPY, EURUSD, XAUUSD, and BTCUSD
    all use the same deterministic tick/contract math.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(min_length=2)
    asset_class: AssetClass
    base_currency: str = Field(min_length=2, max_length=10)
    quote_currency: str = Field(min_length=2, max_length=10)
    digits: int = Field(ge=0, le=8)
    tick_size: float = Field(gt=0.0)
    tick_value: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Account-currency value of 1 tick for 1.0 lot. "
            "Set 0.0 for non-USD quote pairs (e.g. USDJPY) to derive dynamically from price."
        ),
    )
    pip_size: float = Field(gt=0.0)
    contract_size: float = Field(gt=0.0)
    min_lot: float = Field(gt=0.0)
    max_lot: float = Field(gt=0.0)
    lot_step: float = Field(gt=0.0)
    max_spread_points: float = Field(gt=0.0)
    sl_buffer_mode: SLBufferMode = SLBufferMode.SPREAD
    sl_buffer_multiplier: float = Field(default=1.5, ge=0.0)
    sl_buffer_fixed_points: float = Field(default=10.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> InstrumentSpec:
        if self.max_lot < self.min_lot:
            raise ValueError("max_lot must be >= min_lot.")
        if self.pip_size < self.tick_size:
            raise ValueError("pip_size must be >= tick_size.")
        return self

    def round_price(self, price: float) -> float:
        """Round price to the instrument's broker precision."""
        return round(price, self.digits)

    def price_to_ticks(self, price_distance: float) -> float:
        """Convert absolute price distance into ticks/points."""
        return abs(price_distance) / self.tick_size

    def price_to_pips(self, price_distance: float) -> float:
        """Convert absolute price distance into reporting pips/units."""
        return abs(price_distance) / self.pip_size

    def effective_tick_value(
        self,
        price: float,
        account_currency: str = "USD",
        quote_to_account_rate: float | None = None,
    ) -> float:
        """Return account-currency value of 1 tick for 1.0 standard lot.

        - If quote_currency == account_currency (EURUSD, XAUUSD, BTCUSD):
          uses explicit `tick_value` when provided (> 0), else `contract_size * tick_size`.
        - If base_currency == account_currency (e.g. USDJPY):
          `(contract_size * tick_size) / price`.
        - Otherwise (cross pairs like EURJPY):
          requires `quote_to_account_rate` and computes `(contract_size * tick_size) * rate`.
        """
        if price <= 0.0:
            raise ValueError("price must be strictly positive.")

        acct = account_currency.upper()
        quote = self.quote_currency.upper()
        base = self.base_currency.upper()

        if quote == acct:
            return self.tick_value if self.tick_value > 0.0 else self.contract_size * self.tick_size
        if base == acct:
            return (self.contract_size * self.tick_size) / price
        if quote_to_account_rate is None or quote_to_account_rate <= 0.0:
            raise ValueError(
                f"Cross pair {self.symbol} requires positive quote_to_account_rate "
                f"to convert {quote} -> {acct}."
            )
        return (self.contract_size * self.tick_size) * quote_to_account_rate

    def compute_sl_buffer(
        self,
        spread_price: float = 0.0,
        atr_price: float = 0.0,
    ) -> float:
        """Compute SL buffer distance in price units based on `sl_buffer_mode`."""
        if spread_price < 0.0 or atr_price < 0.0:
            raise ValueError("spread_price and atr_price cannot be negative.")

        if self.sl_buffer_mode == SLBufferMode.SPREAD:
            raw = spread_price * self.sl_buffer_multiplier
        elif self.sl_buffer_mode == SLBufferMode.ATR:
            raw = atr_price * self.sl_buffer_multiplier
        else:
            raw = self.sl_buffer_fixed_points * self.tick_size

        return self.round_price(raw)

    def normalize_lot(self, raw_lot: float) -> float:
        """Floor raw lot to `lot_step` so risk never exceeds budget; return 0.0 if < `min_lot`."""
        if raw_lot <= 0.0:
            return 0.0
        steps = math.floor((raw_lot + 1e-12) / self.lot_step)
        floored = steps * self.lot_step
        step_decimals = max(0, round(-math.log10(self.lot_step))) if self.lot_step < 1.0 else 0
        normalized = round(floored, step_decimals)
        if normalized < self.min_lot:
            return 0.0
        return min(normalized, self.max_lot)

    def calculate_lot_size(
        self,
        equity: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
        account_currency: str = "USD",
        quote_to_account_rate: float | None = None,
    ) -> float:
        """Calculate conservative lot size for fixed-percent equity risk."""
        if equity <= 0.0:
            raise ValueError("equity must be strictly positive.")
        if risk_pct <= 0.0:
            raise ValueError("risk_pct must be strictly positive.")

        stop_distance = abs(entry_price - stop_loss)
        if stop_distance <= 0.0:
            raise ValueError("entry_price and stop_loss cannot be equal.")

        risk_amount = equity * (risk_pct / 100.0)
        ticks_at_risk = self.price_to_ticks(stop_distance)
        val_per_tick = self.effective_tick_value(
            price=entry_price,
            account_currency=account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        loss_per_lot = ticks_at_risk * val_per_tick
        if loss_per_lot <= 0.0:
            return 0.0

        return self.normalize_lot(risk_amount / loss_per_lot)
