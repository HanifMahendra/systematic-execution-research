"""Structured trade signal and risk sizing contracts shared by L1, L2, and L3."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratum.models.smc import ConfirmationKind


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    BUY_LIMIT = "BUY_LIMIT"
    SELL_LIMIT = "SELL_LIMIT"


class PriceZone(BaseModel):
    """Price band (e.g., opposing HTF FVG for breakeven / partial profit)."""

    model_config = ConfigDict(frozen=True)

    low: float = Field(gt=0.0)
    high: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_range(self) -> PriceZone:
        if self.high <= self.low:
            raise ValueError("PriceZone high must be strictly greater than low.")
        return self


class RiskSizing(BaseModel):
    """Calculated position sizing and reward profile for a signal."""

    model_config = ConfigDict(frozen=True)

    equity: float = Field(gt=0.0)
    risk_pct: float = Field(gt=0.0, le=5.0)
    risk_amount: float = Field(gt=0.0)
    risk_pips: float = Field(gt=0.0)
    reward_pips: float = Field(gt=0.0)
    rr_ratio: float = Field(gt=0.0)
    lot_size: float = Field(gt=0.0)
    sl_buffer_price: float = Field(ge=0.0)


class TradeSignal(BaseModel):
    """Deterministic output of Level 1 consumed identically by L2 backtester and L3 bot."""

    model_config = ConfigDict(frozen=True)

    signal_id: str = Field(min_length=8)
    symbol: str = Field(min_length=2)
    side: OrderSide
    order_type: OrderType
    confirmation: ConfirmationKind
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    take_profit: float = Field(gt=0.0)
    be_trigger_zone: PriceZone | None = None
    sizing: RiskSizing
    created_at: datetime
    features: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_signal_geometry(self) -> TradeSignal:
        if self.created_at.tzinfo is None:
            raise ValueError("TradeSignal.created_at must be timezone-aware (UTC).")

        if self.side == OrderSide.BUY:
            if self.order_type != OrderType.BUY_LIMIT:
                raise ValueError("BUY signal must use BUY_LIMIT order_type.")
            if not (self.stop_loss < self.entry_price < self.take_profit):
                raise ValueError("BUY signal requires stop_loss < entry_price < take_profit.")
        else:
            if self.order_type != OrderType.SELL_LIMIT:
                raise ValueError("SELL signal must use SELL_LIMIT order_type.")
            if not (self.take_profit < self.entry_price < self.stop_loss):
                raise ValueError("SELL signal requires take_profit < entry_price < stop_loss.")
        return self

    @staticmethod
    def build_signal_id(
        symbol: str,
        side: OrderSide,
        created_at: datetime,
        entry_price: float,
    ) -> str:
        """Build deterministic idempotency key to prevent duplicate orders on the same candle."""
        raw = f"{symbol.upper()}|{side.value}|{created_at.isoformat()}|{entry_price:.8f}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
