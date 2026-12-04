"""Data contracts for Level 2 Event-Driven Backtesting."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from stratum.models.signal import OrderSide
from stratum.models.smc import ConfirmationKind


class ExitReason(StrEnum):
    TP = "TP"
    SL = "SL"
    BE = "BE"
    GAP_SL = "GAP_SL"
    END_OF_DATA = "END_OF_DATA"


class CancelReason(StrEnum):
    NEWS_BLACKOUT = "NEWS_BLACKOUT"
    MISSED_TRADE_TP_HIT = "MISSED_TRADE_TP_HIT"
    EXPIRED_MAX_BARS = "EXPIRED_MAX_BARS"
    BIAS_FLIPPED = "BIAS_FLIPPED"
    END_OF_DATA = "END_OF_DATA"


class BacktestConfig(BaseModel):
    """Conservative execution assumptions for Level 2 historical replay."""

    model_config = ConfigDict(frozen=True)

    initial_equity: float = Field(default=10_000.0, gt=0.0)
    default_spread_points: float = Field(default=0.0, ge=0.0)
    sl_slippage_points: float = Field(default=0.0, ge=0.0)
    commission_per_lot_round_turn: float = Field(default=0.0, ge=0.0)
    max_pending_bars: int = Field(default=48, ge=1)
    cancel_on_tp_before_fill: bool = True
    allow_partial_close: bool = True


class SimulatedTrade(BaseModel):
    """Closed simulated trade with ML-ready feature snapshot and target labels."""

    model_config = ConfigDict(frozen=True)

    signal_id: str
    symbol: str
    side: OrderSide
    confirmation: ConfirmationKind
    placed_at: datetime
    filled_at: datetime
    exited_at: datetime
    entry_price: float
    initial_sl: float
    final_sl: float
    take_profit: float
    exit_price: float
    lot_size: float
    be_triggered: bool
    partial_taken: bool
    partial_pnl_usd: float
    gross_pnl_usd: float
    commission_usd: float
    pnl_usd: float
    r_multiple: float
    exit_reason: ExitReason
    is_win: bool
    features: dict[str, float] = Field(default_factory=dict)


class CancelledOrder(BaseModel):
    """Pending limit order that was cancelled before filling."""

    model_config = ConfigDict(frozen=True)

    signal_id: str
    symbol: str
    side: OrderSide
    placed_at: datetime
    cancelled_at: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    reason: CancelReason
    detail: str = ""


class BacktestMetrics(BaseModel):
    """Aggregate performance report for a backtest run."""

    model_config = ConfigDict(frozen=True)

    total_signals: int
    filled_trades: int
    cancelled_orders: int
    wins: int
    losses: int
    breakevens: int
    win_rate_pct: float
    avg_r: float
    expectancy_r: float
    profit_factor: float
    total_pnl_usd: float
    return_pct: float
    max_drawdown_usd: float
    max_drawdown_pct: float
    max_drawdown_r: float
    final_equity: float


class BacktestResult(BaseModel):
    """Complete output of an event-driven backtest run."""

    model_config = ConfigDict(frozen=True)

    metrics: BacktestMetrics
    trades: list[SimulatedTrade]
    cancelled_orders: list[CancelledOrder]
    equity_curve: list[tuple[datetime, float]]
