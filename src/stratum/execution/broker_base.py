"""Abstract broker adapter contract for Level 3 execution (OS-agnostic)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from stratum.models.execution import AccountState, OrderRecord, OrderRequest, Position


class BrokerAdapter(ABC):
    """Abstract base class for broker integrations (Paper, MT5, OANDA, CCXT)."""

    @abstractmethod
    def connect(self) -> None:
        """Establish and verify connection to the broker / terminal."""

    @abstractmethod
    def disconnect(self) -> None:
        """Cleanly close broker connection."""

    @abstractmethod
    def get_account_state(self) -> AccountState:
        """Return current account balance, equity, daily start equity, and demo flag."""

    @abstractmethod
    def get_current_spread_points(self, symbol: str) -> float:
        """Return current bid-ask spread in broker points/ticks for spread guardrail check."""

    @abstractmethod
    def place_limit_order(self, request: OrderRequest) -> OrderRecord:
        """Submit a Buy Limit or Sell Limit order with SL and TP."""

    @abstractmethod
    def cancel_order(self, broker_order_id: str, reason: str = "") -> OrderRecord:
        """Cancel an existing pending order."""

    @abstractmethod
    def modify_position_sl_tp(
        self,
        position_id: str,
        stop_loss: float,
        take_profit: float | None = None,
    ) -> Position:
        """Modify SL/TP of an open position (e.g., move SL to Breakeven)."""

    @abstractmethod
    def close_partial_position(self, position_id: str, lot_size: float) -> Position:
        """Partially close an open position (e.g., at opposing HTF FVG)."""

    @abstractmethod
    def get_pending_orders(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[OrderRecord]:
        """List active pending limit orders, optionally filtered by symbol and magic_number."""

    @abstractmethod
    def get_open_positions(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[Position]:
        """List active open positions, optionally filtered by symbol and magic_number."""
