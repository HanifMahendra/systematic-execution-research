"""Persistent StateStore abstraction with crash-safe SQLite default (stdlib sqlite3).

Stores idempotency locks (`signal_id`), daily loss kill-switch state, and
breakeven trigger zones across bot restarts, while keeping the interface clean
for future PostgreSQL migration.
"""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TrackedBETarget:
    """Persisted opposing HTF FVG breakeven target for an active order/position."""

    ref_id: str
    symbol: str
    be_low: float
    be_high: float
    entry_price: float


class StateStore(ABC):
    """Abstract persistent state store for Level 3 execution reliability."""

    @abstractmethod
    def has_executed_signal(self, signal_id: str) -> bool:
        """Return True if `signal_id` has already been submitted."""

    @abstractmethod
    def record_executed_signal(
        self,
        *,
        signal_id: str,
        symbol: str,
        broker_order_id: str,
        executed_at: datetime,
    ) -> None:
        """Persist `signal_id` to prevent duplicate order submission across restarts."""

    @abstractmethod
    def get_daily_start_equity(self, trading_date_utc: str) -> float | None:
        """Return stored starting equity for `YYYY-MM-DD` (UTC), or None if unset."""

    @abstractmethod
    def set_daily_start_equity(self, trading_date_utc: str, equity: float) -> None:
        """Persist starting equity for `YYYY-MM-DD` (UTC)."""

    @abstractmethod
    def get_kill_switch_state(self, trading_date_utc: str) -> tuple[bool, str]:
        """Return `(is_triggered, reason)` for `YYYY-MM-DD` (UTC)."""

    @abstractmethod
    def trigger_kill_switch(
        self,
        trading_date_utc: str,
        reason: str,
        triggered_at: datetime,
    ) -> None:
        """Latch daily loss kill-switch for `YYYY-MM-DD` (UTC)."""

    @abstractmethod
    def save_be_target(self, target: TrackedBETarget) -> None:
        """Persist opposing HTF FVG breakeven target for reconciliation across restarts."""

    @abstractmethod
    def get_be_target(self, ref_id: str) -> TrackedBETarget | None:
        """Retrieve persisted BE target by broker order/position ID."""

    @abstractmethod
    def delete_be_target(self, ref_id: str) -> None:
        """Remove BE target once position closes or BE is completed."""

    @abstractmethod
    def close(self) -> None:
        """Close underlying database connection cleanly."""


class SQLiteStateStore(StateStore):
    """Crash-safe SQLite implementation of `StateStore` using stdlib `sqlite3`."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS executed_signals (
                    signal_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    broker_order_id TEXT NOT NULL,
                    executed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS daily_risk_state (
                    trading_date TEXT PRIMARY KEY,
                    start_equity REAL NOT NULL,
                    kill_switch_triggered INTEGER NOT NULL DEFAULT 0,
                    kill_switch_reason TEXT NOT NULL DEFAULT '',
                    triggered_at TEXT
                );
                CREATE TABLE IF NOT EXISTS be_targets (
                    ref_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    be_low REAL NOT NULL,
                    be_high REAL NOT NULL,
                    entry_price REAL NOT NULL
                );
                """
            )

    def has_executed_signal(self, signal_id: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM executed_signals WHERE signal_id = ?",
            (signal_id,),
        )
        return cur.fetchone() is not None

    def record_executed_signal(
        self,
        *,
        signal_id: str,
        symbol: str,
        broker_order_id: str,
        executed_at: datetime,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO executed_signals
                    (signal_id, symbol, broker_order_id, executed_at)
                VALUES (?, ?, ?, ?)
                """,
                (signal_id, symbol.upper(), broker_order_id, executed_at.isoformat()),
            )

    def get_daily_start_equity(self, trading_date_utc: str) -> float | None:
        cur = self._conn.execute(
            "SELECT start_equity FROM daily_risk_state WHERE trading_date = ?",
            (trading_date_utc,),
        )
        row = cur.fetchone()
        return float(row[0]) if row is not None else None

    def set_daily_start_equity(self, trading_date_utc: str, equity: float) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO daily_risk_state (trading_date, start_equity)
                VALUES (?, ?)
                ON CONFLICT(trading_date) DO NOTHING
                """,
                (trading_date_utc, equity),
            )

    def get_kill_switch_state(self, trading_date_utc: str) -> tuple[bool, str]:
        cur = self._conn.execute(
            """
            SELECT kill_switch_triggered, kill_switch_reason
            FROM daily_risk_state
            WHERE trading_date = ?
            """,
            (trading_date_utc,),
        )
        row = cur.fetchone()
        if row is None:
            return False, ""
        return bool(row[0]), str(row[1])

    def trigger_kill_switch(
        self,
        trading_date_utc: str,
        reason: str,
        triggered_at: datetime,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO daily_risk_state
                    (trading_date, start_equity, kill_switch_triggered,
                     kill_switch_reason, triggered_at)
                VALUES (?, 0.0, 1, ?, ?)
                ON CONFLICT(trading_date) DO UPDATE SET
                    kill_switch_triggered = 1,
                    kill_switch_reason = excluded.kill_switch_reason,
                    triggered_at = excluded.triggered_at
                """,
                (trading_date_utc, reason, triggered_at.isoformat()),
            )

    def save_be_target(self, target: TrackedBETarget) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO be_targets
                    (ref_id, symbol, be_low, be_high, entry_price)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    target.ref_id,
                    target.symbol.upper(),
                    target.be_low,
                    target.be_high,
                    target.entry_price,
                ),
            )

    def get_be_target(self, ref_id: str) -> TrackedBETarget | None:
        cur = self._conn.execute(
            "SELECT ref_id, symbol, be_low, be_high, entry_price FROM be_targets WHERE ref_id = ?",
            (ref_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return TrackedBETarget(
            ref_id=str(row[0]),
            symbol=str(row[1]),
            be_low=float(row[2]),
            be_high=float(row[3]),
            entry_price=float(row[4]),
        )

    def delete_be_target(self, ref_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM be_targets WHERE ref_id = ?", (ref_id,))

    def close(self) -> None:
        self._conn.close()
