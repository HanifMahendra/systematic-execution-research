"""Hard Safety Guardrails for Level 3 auto-execution.

Enforces fail-closed protection:
1. DRY_RUN / DEMO_ONLY mode lock (LIVE requires config=LIVE + STRATUM_ALLOW_LIVE=true).
2. Persistent idempotency lock via `StateStore` (survives restart/crash).
3. Persistent Daily Loss Kill-Switch (e.g. 2.0% intraday drawdown).
4. Max spread filter per `InstrumentSpec`.
5. Max concurrent bot-owned positions & per-symbol exposure limit.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from stratum.execution.state_store import StateStore
from stratum.models.config import GuardrailConfig
from stratum.models.execution import (
    AccountState,
    ExecutionMode,
    OrderRecord,
    OrderRequest,
    Position,
)
from stratum.models.market import InstrumentSpec


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    """Result of evaluating all pre-execution safety guardrails."""

    allowed: bool
    reason: str
    dry_run: bool = False


class SafetyGuardrails:
    """Fail-closed pre-trade safety gatekeeper."""

    def __init__(
        self,
        *,
        config: GuardrailConfig,
        state_store: StateStore,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._config = config
        self._store = state_store
        self._env = env if env is not None else os.environ

    def is_live_unlocked(self) -> bool:
        """Return True ONLY when dual opt-in holds: mode == LIVE AND STRATUM_ALLOW_LIVE=true."""
        return (
            self._config.execution_mode == ExecutionMode.LIVE
            and self._env.get("STRATUM_ALLOW_LIVE", "").strip().lower() == "true"
        )

    def check_order(
        self,
        *,
        request: OrderRequest,
        instrument: InstrumentSpec,
        account: AccountState,
        current_spread_points: float,
        open_positions: Sequence[Position],
        pending_orders: Sequence[OrderRecord],
        now_utc: datetime | None = None,
    ) -> GuardrailDecision:
        """Evaluate every safety guardrail in strict fail-closed order."""
        ts = (now_utc or datetime.now(UTC)).astimezone(UTC)
        date_key = ts.date().isoformat()

        # 1. Execution Mode Lock (DRY_RUN / DEMO_ONLY / Dual-Opt-In LIVE)
        if self._config.execution_mode == ExecutionMode.DRY_RUN:
            return GuardrailDecision(allowed=False, reason="dry_run_mode", dry_run=True)

        if not account.is_demo:
            if self._config.execution_mode == ExecutionMode.DEMO_ONLY:
                return GuardrailDecision(
                    allowed=False,
                    reason="demo_only_refused_live_account",
                )
            if not self.is_live_unlocked():
                return GuardrailDecision(
                    allowed=False,
                    reason="live_mode_requires_STRATUM_ALLOW_LIVE_env",
                )

        # 2. Persistent Idempotency Lock (anti-duplicate across restarts)
        if self._store.has_executed_signal(request.idempotency_key):
            return GuardrailDecision(
                allowed=False,
                reason=f"duplicate_signal_id:{request.idempotency_key}",
            )

        # 3. Persistent Daily Loss Kill-Switch
        stored_start = self._store.get_daily_start_equity(date_key)
        if stored_start is None:
            start_equity = account.daily_start_equity
            self._store.set_daily_start_equity(date_key, start_equity)
        else:
            start_equity = stored_start

        triggered, ks_reason = self._store.get_kill_switch_state(date_key)
        if triggered:
            return GuardrailDecision(
                allowed=False,
                reason=f"daily_loss_kill_switch_active:{ks_reason}",
            )

        if start_equity > 0.0 and account.equity < start_equity:
            dd_pct = ((start_equity - account.equity) / start_equity) * 100.0
            if dd_pct >= self._config.max_daily_loss_pct:
                reason = (
                    f"daily_drawdown_{dd_pct:.2f}pct_reached_"
                    f"limit_{self._config.max_daily_loss_pct:.2f}pct"
                )
                self._store.trigger_kill_switch(date_key, reason, ts)
                return GuardrailDecision(
                    allowed=False,
                    reason=f"daily_loss_kill_switch_triggered:{reason}",
                )

        # 4. Max Spread Filter
        if (
            self._config.enforce_spread_filter
            and current_spread_points > instrument.max_spread_points
        ):
            return GuardrailDecision(
                allowed=False,
                reason=(
                    f"spread_too_wide:{current_spread_points:.1f}>"
                    f"{instrument.max_spread_points:.1f}"
                ),
            )

        # 5. Max Concurrent Positions & Per-Symbol Limit (bot-owned magic_number only)
        magic = self._config.magic_number
        bot_positions = [p for p in open_positions if p.magic_number == magic]
        bot_pending = [o for o in pending_orders if o.magic_number == magic]

        total_exposure = len(bot_positions) + len(bot_pending)
        if total_exposure >= self._config.max_concurrent_positions:
            return GuardrailDecision(
                allowed=False,
                reason=(
                    f"max_concurrent_positions_reached:"
                    f"{total_exposure}>={self._config.max_concurrent_positions}"
                ),
            )

        sym_upper = request.symbol.upper()
        symbol_exposure = sum(1 for p in bot_positions if p.symbol.upper() == sym_upper) + sum(
            1 for o in bot_pending if o.symbol.upper() == sym_upper
        )
        if symbol_exposure >= self._config.max_positions_per_symbol:
            return GuardrailDecision(
                allowed=False,
                reason=(
                    f"max_positions_per_symbol_reached:{sym_upper}:"
                    f"{symbol_exposure}>={self._config.max_positions_per_symbol}"
                ),
            )

        return GuardrailDecision(allowed=True, reason="all_guardrails_passed")
