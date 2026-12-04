"""Execution, broker state, and news blackout contracts for Level 2 and Level 3."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratum.models.signal import OrderSide, OrderType, PriceZone


class ExecutionMode(StrEnum):
    """Hard execution mode lock. Default is always DRY_RUN."""

    DRY_RUN = "DRY_RUN"
    DEMO_ONLY = "DEMO_ONLY"
    LIVE = "LIVE"


class OrderStatus(StrEnum):
    """Lifecycle status of a pending or executed order."""

    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class NewsImpact(StrEnum):
    """Economic calendar impact tier."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class NewsEvent(BaseModel):
    """Scheduled macroeconomic event used by the News Blackout Filter."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    currency: str = Field(min_length=2, max_length=10)
    impact: NewsImpact
    scheduled_at: datetime

    @model_validator(mode="after")
    def _validate_tz(self) -> NewsEvent:
        if self.scheduled_at.tzinfo is None:
            raise ValueError("NewsEvent.scheduled_at must be timezone-aware (UTC).")
        return self


class OrderRequest(BaseModel):
    """Normalized order instruction passed through Guardrails to any BrokerAdapter."""

    model_config = ConfigDict(frozen=True)

    idempotency_key: str = Field(min_length=8)
    symbol: str = Field(min_length=2)
    side: OrderSide
    order_type: OrderType
    lot_size: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    take_profit: float = Field(gt=0.0)
    be_trigger_zone: PriceZone | None = None
    magic_number: int = Field(default=20260701, ge=1)
    comment: str = ""


class OrderRecord(BaseModel):
    """Broker-acknowledged order record."""

    model_config = ConfigDict(frozen=True)

    broker_order_id: str
    idempotency_key: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    lot_size: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    take_profit: float = Field(gt=0.0)
    status: OrderStatus
    placed_at: datetime
    updated_at: datetime
    magic_number: int = 20260701
    cancel_reason: str | None = None


class Position(BaseModel):
    """Active open position tracked by simulator or broker adapter."""

    model_config = ConfigDict(frozen=True)

    position_id: str
    symbol: str
    side: OrderSide
    lot_size: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    take_profit: float = Field(gt=0.0)
    opened_at: datetime
    magic_number: int = 20260701
    be_moved: bool = False
    partial_taken: bool = False
    unrealized_pnl: float = 0.0


class AccountState(BaseModel):
    """Broker or simulated account snapshot for risk sizing and kill-switch checks."""

    model_config = ConfigDict(frozen=True)

    currency: str = "USD"
    balance: float = Field(gt=0.0)
    equity: float = Field(gt=0.0)
    daily_start_equity: float = Field(gt=0.0)
    realized_pnl_today: float = 0.0
    is_demo: bool = True

    @property
    def daily_drawdown_pct(self) -> float:
        """Current intraday equity drawdown percentage relative to `daily_start_equity`."""
        if self.equity >= self.daily_start_equity:
            return 0.0
        return ((self.daily_start_equity - self.equity) / self.daily_start_equity) * 100.0
