"""In-memory PaperAdapter for safe Level 3 dry-run, demo simulation, and unit testing."""

from __future__ import annotations

from datetime import UTC, datetime

from stratum.execution.broker_base import BrokerAdapter
from stratum.models.execution import (
    AccountState,
    OrderRecord,
    OrderRequest,
    OrderStatus,
    Position,
)
from stratum.models.market import Candle
from stratum.models.signal import OrderSide


class PaperAdapter(BrokerAdapter):
    """Local simulated broker adapter with full magic_number isolation."""

    def __init__(
        self,
        *,
        initial_equity: float = 10_000.0,
        currency: str = "USD",
        is_demo: bool = True,
        default_spread_points: float = 10.0,
    ) -> None:
        self._account = AccountState(
            currency=currency,
            balance=initial_equity,
            equity=initial_equity,
            daily_start_equity=initial_equity,
            realized_pnl_today=0.0,
            is_demo=is_demo,
        )
        self._spreads: dict[str, float] = {}
        self._default_spread_points = default_spread_points
        self._pending: dict[str, OrderRecord] = {}
        self._positions: dict[str, Position] = {}
        self._connected = False
        self._seq = 0

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def set_account_state(self, account: AccountState) -> None:
        """Test/simulation helper to update account equity or demo flag."""
        self._account = account

    def set_spread_points(self, symbol: str, spread_points: float) -> None:
        self._spreads[symbol.upper()] = spread_points

    def add_external_position(self, position: Position) -> None:
        """Seed a pre-existing position (e.g. manual trade with different magic_number)."""
        self._positions[position.position_id] = position

    def add_external_pending_order(self, order: OrderRecord) -> None:
        """Seed a pre-existing pending order (e.g. from prior session or manual)."""
        self._pending[order.broker_order_id] = order

    def get_account_state(self) -> AccountState:
        return self._account

    def get_current_spread_points(self, symbol: str) -> float:
        return self._spreads.get(symbol.upper(), self._default_spread_points)

    def place_limit_order(self, request: OrderRequest) -> OrderRecord:
        self._seq += 1
        now = datetime.now(UTC)
        oid = f"PAPER_ORD_{self._seq}"
        rec = OrderRecord(
            broker_order_id=oid,
            idempotency_key=request.idempotency_key,
            symbol=request.symbol.upper(),
            side=request.side,
            order_type=request.order_type,
            lot_size=request.lot_size,
            entry_price=request.entry_price,
            stop_loss=request.stop_loss,
            take_profit=request.take_profit,
            status=OrderStatus.PENDING,
            placed_at=now,
            updated_at=now,
            magic_number=request.magic_number,
        )
        self._pending[oid] = rec
        return rec

    def cancel_order(self, broker_order_id: str, reason: str = "") -> OrderRecord:
        existing = self._pending.pop(broker_order_id)
        return existing.model_copy(
            update={
                "status": OrderStatus.CANCELLED,
                "updated_at": datetime.now(UTC),
                "cancel_reason": reason or "cancelled",
            }
        )

    def modify_position_sl_tp(
        self,
        position_id: str,
        stop_loss: float,
        take_profit: float | None = None,
    ) -> Position:
        pos = self._positions[position_id]
        updated = pos.model_copy(
            update={
                "stop_loss": stop_loss,
                "take_profit": take_profit if take_profit is not None else pos.take_profit,
                "be_moved": abs(stop_loss - pos.entry_price) < 1e-6 or pos.be_moved,
            }
        )
        self._positions[position_id] = updated
        return updated

    def close_partial_position(self, position_id: str, lot_size: float) -> Position:
        pos = self._positions[position_id]
        if lot_size <= 0.0 or lot_size >= pos.lot_size:
            raise ValueError("Partial lot_size must be strictly between 0 and position.lot_size.")
        updated = pos.model_copy(
            update={
                "lot_size": round(pos.lot_size - lot_size, 8),
                "partial_taken": True,
            }
        )
        self._positions[position_id] = updated
        return updated

    def get_pending_orders(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[OrderRecord]:
        result: list[OrderRecord] = []
        for o in self._pending.values():
            if symbol is not None and o.symbol.upper() != symbol.upper():
                continue
            if magic_number is not None and o.magic_number != magic_number:
                continue
            result.append(o)
        return result

    def get_open_positions(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[Position]:
        result: list[Position] = []
        for p in self._positions.values():
            if symbol is not None and p.symbol.upper() != symbol.upper():
                continue
            if magic_number is not None and p.magic_number != magic_number:
                continue
            result.append(p)
        return result

    def simulate_fill_on_bar(self, bar: Candle) -> list[Position]:
        """Simulation helper: fill any pending paper orders touched by `bar`."""
        filled_positions: list[Position] = []
        to_remove: list[str] = []
        for oid, ord_rec in self._pending.items():
            if ord_rec.symbol.upper() != bar.symbol.upper():
                continue
            touched = (
                bar.low <= ord_rec.entry_price
                if ord_rec.side == OrderSide.BUY
                else bar.high >= ord_rec.entry_price
            )
            if touched:
                pos = Position(
                    position_id=oid,  # Preserve ID so persisted BE target links cleanly
                    symbol=ord_rec.symbol,
                    side=ord_rec.side,
                    lot_size=ord_rec.lot_size,
                    entry_price=ord_rec.entry_price,
                    stop_loss=ord_rec.stop_loss,
                    take_profit=ord_rec.take_profit,
                    opened_at=bar.close_time_utc,
                    magic_number=ord_rec.magic_number,
                )
                self._positions[pos.position_id] = pos
                filled_positions.append(pos)
                to_remove.append(oid)

        for oid in to_remove:
            self._pending.pop(oid, None)
        return filled_positions
