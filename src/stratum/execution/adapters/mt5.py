"""MetaTrader 5 broker adapter with lazy OS-safe import, magic tagging, and demo lock.

Importing this module never imports `MetaTrader5` at module load time, so the
Core SMC Engine and Backtester remain 100% runnable on Linux/macOS/CI without
Windows-only MT5 dependencies.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from stratum.execution.broker_base import BrokerAdapter
from stratum.models.execution import (
    AccountState,
    OrderRecord,
    OrderRequest,
    OrderStatus,
    Position,
)
from stratum.models.signal import OrderSide, OrderType


class MT5UnavailableError(RuntimeError):
    """Raised when MetaTrader5 package is missing or terminal cannot be initialized."""


class MT5Adapter(BrokerAdapter):
    """MetaTrader 5 adapter for Forex (USDJPY), Metals (XAUUSD), and Crypto (BTCUSD).

    Demo-first by design:
    - `require_demo=True` by default.
    - Even if `require_demo=False` is passed, connecting to a non-DEMO server still
      requires explicit env var `STRATUM_ALLOW_LIVE=true` (dual opt-in).
    """

    def __init__(
        self,
        *,
        login: int | None = None,
        password: str | None = None,
        server: str | None = None,
        terminal_path: str | None = None,
        require_demo: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._login = login
        self._password = password
        self._server = server
        self._terminal_path = terminal_path
        self._require_demo = require_demo
        self._env = env if env is not None else os.environ
        self._mt5: Any | None = None
        self._connected = False

    @staticmethod
    def _import_mt5() -> Any:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MT5UnavailableError(
                "MetaTrader5 package is not installed. Install optional extra "
                "`pip install -e .[mt5]` on Windows with MT5 terminal installed."
            ) from exc
        return mt5

    def _require_connected(self) -> Any:
        if not self._connected or self._mt5 is None:
            raise RuntimeError("MT5Adapter is not connected. Call connect() first.")
        return self._mt5

    def connect(self) -> None:
        mt5 = self._import_mt5()
        init_kwargs: dict[str, Any] = {}
        if self._terminal_path:
            init_kwargs["path"] = self._terminal_path
        if self._login is not None:
            init_kwargs["login"] = self._login
        if self._password:
            init_kwargs["password"] = self._password
        if self._server:
            init_kwargs["server"] = self._server

        if not mt5.initialize(**init_kwargs):
            raise MT5UnavailableError(f"MT5 initialize() failed: {mt5.last_error()}")

        info = mt5.account_info()
        if info is None:
            mt5.shutdown()
            raise MT5UnavailableError("MT5 account_info() returned None after initialize().")

        is_demo = getattr(info, "trade_mode", None) == getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        allow_live_env = self._env.get("STRATUM_ALLOW_LIVE", "").strip().lower() == "true"

        if not is_demo and (self._require_demo or not allow_live_env):
            mt5.shutdown()
            raise PermissionError(
                "MT5Adapter safety lock: refused connection to non-DEMO account. "
                "Requires both require_demo=False and STRATUM_ALLOW_LIVE=true."
            )

        self._mt5 = mt5
        self._connected = True

    def disconnect(self) -> None:
        if self._mt5 is not None and self._connected:
            self._mt5.shutdown()
        self._connected = False

    def get_account_state(self) -> AccountState:
        mt5 = self._require_connected()
        info = mt5.account_info()
        if info is None:
            raise MT5UnavailableError("MT5 account_info() returned None.")
        is_demo = getattr(info, "trade_mode", None) == getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        balance = float(info.balance)
        equity = float(info.equity)
        return AccountState(
            currency=str(getattr(info, "currency", "USD")),
            balance=balance,
            equity=equity,
            daily_start_equity=balance,
            realized_pnl_today=float(getattr(info, "profit", 0.0)),
            is_demo=is_demo,
        )

    def get_current_spread_points(self, symbol: str) -> float:
        mt5 = self._require_connected()
        info = mt5.symbol_info(symbol.upper())
        if info is None:
            raise MT5UnavailableError(f"MT5 symbol_info({symbol!r}) returned None.")
        return float(info.spread)

    def place_limit_order(self, request: OrderRequest) -> OrderRecord:
        mt5 = self._require_connected()
        mt5_type = (
            mt5.ORDER_TYPE_BUY_LIMIT
            if request.order_type == OrderType.BUY_LIMIT
            else mt5.ORDER_TYPE_SELL_LIMIT
        )
        tag_comment = request.comment or f"stratum-smc|{request.idempotency_key[:8]}"
        payload = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": request.symbol.upper(),
            "volume": request.lot_size,
            "type": mt5_type,
            "price": request.entry_price,
            "sl": request.stop_loss,
            "tp": request.take_profit,
            "magic": request.magic_number,
            "comment": tag_comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,
        }
        res = mt5.order_send(payload)
        now = datetime.now(UTC)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(res, "retcode", "NONE")
            raise RuntimeError(f"MT5 place_limit_order failed (retcode={code}).")

        return OrderRecord(
            broker_order_id=str(res.order),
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

    def cancel_order(self, broker_order_id: str, reason: str = "") -> OrderRecord:
        mt5 = self._require_connected()
        ticket = int(broker_order_id)
        existing = mt5.orders_get(ticket=ticket)
        if not existing:
            raise KeyError(f"MT5 pending order {broker_order_id} not found.")
        raw = existing[0]
        res = mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": ticket})
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(res, "retcode", "NONE")
            raise RuntimeError(f"MT5 cancel_order failed (retcode={code}).")
        now = datetime.now(UTC)
        is_buy = raw.type == mt5.ORDER_TYPE_BUY_LIMIT
        return OrderRecord(
            broker_order_id=str(raw.ticket),
            idempotency_key=str(raw.comment or raw.ticket),
            symbol=str(raw.symbol),
            side=OrderSide.BUY if is_buy else OrderSide.SELL,
            order_type=OrderType.BUY_LIMIT if is_buy else OrderType.SELL_LIMIT,
            lot_size=float(raw.volume_current),
            entry_price=float(raw.price_open),
            stop_loss=float(raw.sl),
            take_profit=float(raw.tp),
            status=OrderStatus.CANCELLED,
            placed_at=datetime.fromtimestamp(int(raw.time_setup), tz=UTC),
            updated_at=now,
            magic_number=int(raw.magic),
            cancel_reason=reason or "cancelled",
        )

    def modify_position_sl_tp(
        self,
        position_id: str,
        stop_loss: float,
        take_profit: float | None = None,
    ) -> Position:
        mt5 = self._require_connected()
        ticket = int(position_id)
        existing = mt5.positions_get(ticket=ticket)
        if not existing:
            raise KeyError(f"MT5 position {position_id} not found.")
        raw = existing[0]
        new_tp = take_profit if take_profit is not None else float(raw.tp)
        res = mt5.order_send(
            {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": ticket,
                "symbol": str(raw.symbol),
                "sl": stop_loss,
                "tp": new_tp,
                "magic": int(raw.magic),
            }
        )
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(res, "retcode", "NONE")
            raise RuntimeError(f"MT5 modify_position_sl_tp failed (retcode={code}).")

        is_buy = raw.type == mt5.POSITION_TYPE_BUY
        return Position(
            position_id=str(raw.ticket),
            symbol=str(raw.symbol),
            side=OrderSide.BUY if is_buy else OrderSide.SELL,
            lot_size=float(raw.volume),
            entry_price=float(raw.price_open),
            stop_loss=stop_loss,
            take_profit=new_tp,
            opened_at=datetime.fromtimestamp(int(raw.time), tz=UTC),
            magic_number=int(raw.magic),
            be_moved=abs(stop_loss - float(raw.price_open)) < 1e-6,
            unrealized_pnl=float(raw.profit),
        )

    def close_partial_position(self, position_id: str, lot_size: float) -> Position:
        mt5 = self._require_connected()
        ticket = int(position_id)
        existing = mt5.positions_get(ticket=ticket)
        if not existing:
            raise KeyError(f"MT5 position {position_id} not found.")
        raw = existing[0]
        is_buy = raw.type == mt5.POSITION_TYPE_BUY
        tick = mt5.symbol_info_tick(str(raw.symbol))
        close_price = float(tick.bid if is_buy else tick.ask)
        close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
        res = mt5.order_send(
            {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": ticket,
                "symbol": str(raw.symbol),
                "volume": lot_size,
                "type": close_type,
                "price": close_price,
                "magic": int(raw.magic),
                "comment": "stratum-smc|partial",
            }
        )
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(res, "retcode", "NONE")
            raise RuntimeError(f"MT5 close_partial_position failed (retcode={code}).")

        return Position(
            position_id=str(raw.ticket),
            symbol=str(raw.symbol),
            side=OrderSide.BUY if is_buy else OrderSide.SELL,
            lot_size=round(float(raw.volume) - lot_size, 8),
            entry_price=float(raw.price_open),
            stop_loss=float(raw.sl),
            take_profit=float(raw.tp),
            opened_at=datetime.fromtimestamp(int(raw.time), tz=UTC),
            magic_number=int(raw.magic),
            partial_taken=True,
            unrealized_pnl=float(raw.profit),
        )

    def get_pending_orders(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[OrderRecord]:
        mt5 = self._require_connected()
        raw_orders = mt5.orders_get(symbol=symbol.upper()) if symbol else mt5.orders_get()
        if not raw_orders:
            return []
        result: list[OrderRecord] = []
        for raw in raw_orders:
            if magic_number is not None and int(raw.magic) != magic_number:
                continue
            is_buy = raw.type == mt5.ORDER_TYPE_BUY_LIMIT
            result.append(
                OrderRecord(
                    broker_order_id=str(raw.ticket),
                    idempotency_key=str(raw.comment or raw.ticket),
                    symbol=str(raw.symbol),
                    side=OrderSide.BUY if is_buy else OrderSide.SELL,
                    order_type=OrderType.BUY_LIMIT if is_buy else OrderType.SELL_LIMIT,
                    lot_size=float(raw.volume_current),
                    entry_price=float(raw.price_open),
                    stop_loss=float(raw.sl),
                    take_profit=float(raw.tp),
                    status=OrderStatus.PENDING,
                    placed_at=datetime.fromtimestamp(int(raw.time_setup), tz=UTC),
                    updated_at=datetime.now(UTC),
                    magic_number=int(raw.magic),
                )
            )
        return result

    def get_open_positions(
        self,
        symbol: str | None = None,
        magic_number: int | None = None,
    ) -> list[Position]:
        mt5 = self._require_connected()
        raw_positions = mt5.positions_get(symbol=symbol.upper()) if symbol else mt5.positions_get()
        if not raw_positions:
            return []
        result: list[Position] = []
        for raw in raw_positions:
            if magic_number is not None and int(raw.magic) != magic_number:
                continue
            is_buy = raw.type == mt5.POSITION_TYPE_BUY
            result.append(
                Position(
                    position_id=str(raw.ticket),
                    symbol=str(raw.symbol),
                    side=OrderSide.BUY if is_buy else OrderSide.SELL,
                    lot_size=float(raw.volume),
                    entry_price=float(raw.price_open),
                    stop_loss=float(raw.sl),
                    take_profit=float(raw.tp),
                    opened_at=datetime.fromtimestamp(int(raw.time), tz=UTC),
                    magic_number=int(raw.magic),
                    unrealized_pnl=float(raw.profit),
                )
            )
        return result
