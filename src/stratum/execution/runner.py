"""Level 3 Auto-Execution Runner with startup reconciliation, auto-BE, and news cancel."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

from stratum.core.filters import SignalFilter
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.core.state_machine import MTFStateMachine
from stratum.execution.broker_base import BrokerAdapter
from stratum.execution.guardrails import GuardrailDecision, SafetyGuardrails
from stratum.execution.state_store import StateStore, TrackedBETarget
from stratum.models.config import StrategyConfig
from stratum.models.execution import OrderRecord, OrderRequest, Position
from stratum.models.market import Candle, InstrumentSpec
from stratum.models.signal import OrderSide, TradeSignal
from stratum.notify.base import Notifier, NullNotifier

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReconciliationSummary:
    """Snapshot of bot-owned broker state synced at startup."""

    magic_number: int
    bot_pending_orders: list[OrderRecord]
    bot_open_positions: list[Position]
    tracked_be_targets: int


@dataclass(frozen=True, slots=True)
class RunnerStepResult:
    """Result of processing one closed minor-TF bar in the Level 3 runner."""

    signal: TradeSignal | None = None
    guardrail_decision: GuardrailDecision | None = None
    placed_order: OrderRecord | None = None
    cancelled_orders: list[OrderRecord] = field(default_factory=list)
    be_updated_positions: list[Position] = field(default_factory=list)


class ExecutionRunner:
    """Connects Level 1 `MTFStateMachine` -> `SafetyGuardrails` -> `BrokerAdapter`."""

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        strategy_config: StrategyConfig,
        broker: BrokerAdapter,
        state_store: StateStore,
        news_filter: NewsBlackoutFilter | None = None,
        signal_filter: SignalFilter | None = None,
        notifier: Notifier | None = None,
        env: Mapping[str, str] | None = None,
        use_internal_resampler: bool = True,
    ) -> None:
        self._instrument = instrument
        self._config = strategy_config
        self._broker = broker
        self._store = state_store
        self._notifier: Notifier = notifier or NullNotifier()
        self._guardrails = SafetyGuardrails(
            config=strategy_config.guardrails,
            state_store=state_store,
            env=env,
        )
        self._sm = MTFStateMachine(
            instrument=instrument,
            config=strategy_config,
            news_filter=news_filter,
            signal_filter=signal_filter,
            use_internal_resampler=use_internal_resampler,
        )
        self._magic = strategy_config.guardrails.magic_number
        self._eps = strategy_config.smc.price_epsilon

    @property
    def state_machine(self) -> MTFStateMachine:
        return self._sm

    def startup_reconcile(self) -> ReconciliationSummary:
        """Reconcile active bot-owned orders & positions on startup (ignores manual trades)."""
        bot_pending = self._broker.get_pending_orders(
            symbol=self._instrument.symbol,
            magic_number=self._magic,
        )
        bot_positions = self._broker.get_open_positions(
            symbol=self._instrument.symbol,
            magic_number=self._magic,
        )
        be_count = sum(
            1 for p in bot_positions if self._store.get_be_target(p.position_id) is not None
        )
        return ReconciliationSummary(
            magic_number=self._magic,
            bot_pending_orders=bot_pending,
            bot_open_positions=bot_positions,
            tracked_be_targets=be_count,
        )

    def on_closed_bar(
        self,
        bar: Candle,
        *,
        quote_to_account_rate: float | None = None,
    ) -> RunnerStepResult:
        """Process one closed minor-TF bar through signal, news cancel, auto-BE, and guardrails."""
        account = self._broker.get_account_state()
        step = self._sm.on_minor_bar(
            bar,
            equity=account.equity,
            quote_to_account_rate=quote_to_account_rate,
        )

        # 1. Auto-cancel bot-owned pending orders on News Blackout (30m pre-release)
        cancelled: list[OrderRecord] = []
        if step.cancel_pending_reason is not None:
            bot_pending = self._broker.get_pending_orders(
                symbol=self._instrument.symbol,
                magic_number=self._magic,
            )
            for ord_rec in bot_pending:
                rec = self._broker.cancel_order(
                    ord_rec.broker_order_id,
                    reason=step.cancel_pending_reason,
                )
                cancelled.append(rec)
                self._store.delete_be_target(ord_rec.broker_order_id)
                self._safe_alert(
                    "News Blackout Cancel",
                    f"Cancelled {ord_rec.symbol} order {ord_rec.broker_order_id}: "
                    f"{step.cancel_pending_reason}",
                )

        # 2. Auto-BE & optional partial close on bot-owned open positions touching opposing HTF FVG
        be_updated = self._manage_open_positions_be(bar)

        # 3. Signal evaluation & fail-closed guardrail submission
        if step.signal is None:
            return RunnerStepResult(
                cancelled_orders=cancelled,
                be_updated_positions=be_updated,
            )

        sig = step.signal
        self._safe_signal(sig)

        req = OrderRequest(
            idempotency_key=sig.signal_id,
            symbol=sig.symbol,
            side=sig.side,
            order_type=sig.order_type,
            lot_size=sig.sizing.lot_size,
            entry_price=sig.entry_price,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            be_trigger_zone=sig.be_trigger_zone,
            magic_number=self._magic,
            comment=f"stratum-smc|{sig.signal_id[:8]}",
        )

        spread_pts = self._broker.get_current_spread_points(sig.symbol)
        open_positions = self._broker.get_open_positions(magic_number=self._magic)
        pending_orders = self._broker.get_pending_orders(magic_number=self._magic)

        decision = self._guardrails.check_order(
            request=req,
            instrument=self._instrument,
            account=account,
            current_spread_points=spread_pts,
            open_positions=open_positions,
            pending_orders=pending_orders,
            now_utc=bar.close_time_utc,
        )

        if not decision.allowed:
            if not decision.dry_run:
                self._safe_alert(
                    "Guardrail Blocked Order",
                    f"{sig.symbol} {sig.order_type.value} blocked: {decision.reason}",
                )
            return RunnerStepResult(
                signal=sig,
                guardrail_decision=decision,
                cancelled_orders=cancelled,
                be_updated_positions=be_updated,
            )

        placed = self._broker.place_limit_order(req)
        self._store.record_executed_signal(
            signal_id=sig.signal_id,
            symbol=sig.symbol,
            broker_order_id=placed.broker_order_id,
            executed_at=bar.close_time_utc,
        )
        if sig.be_trigger_zone is not None:
            self._store.save_be_target(
                TrackedBETarget(
                    ref_id=placed.broker_order_id,
                    symbol=sig.symbol,
                    be_low=sig.be_trigger_zone.low,
                    be_high=sig.be_trigger_zone.high,
                    entry_price=sig.entry_price,
                )
            )

        return RunnerStepResult(
            signal=sig,
            guardrail_decision=decision,
            placed_order=placed,
            cancelled_orders=cancelled,
            be_updated_positions=be_updated,
        )

    def _manage_open_positions_be(self, bar: Candle) -> list[Position]:
        if not self._config.risk.move_sl_to_be_on_opposing_fvg:
            return []

        updated: list[Position] = []
        bot_positions = self._broker.get_open_positions(
            symbol=self._instrument.symbol,
            magic_number=self._magic,
        )
        for pos in bot_positions:
            if pos.be_moved:
                continue
            target = self._store.get_be_target(pos.position_id)
            if target is None:
                continue

            touched = (
                bar.high >= target.be_low - self._eps
                if pos.side == OrderSide.BUY
                else bar.low <= target.be_high + self._eps
            )
            if not touched:
                continue

            partial_pct = self._config.risk.partial_close_pct
            if partial_pct > 0.0 and not pos.partial_taken:
                partial_lot = self._instrument.normalize_lot(pos.lot_size * partial_pct)
                rem_lot = round(pos.lot_size - partial_lot, 8)
                if partial_lot >= self._instrument.min_lot and rem_lot >= self._instrument.min_lot:
                    self._broker.close_partial_position(pos.position_id, partial_lot)

            mod_pos = self._broker.modify_position_sl_tp(
                pos.position_id,
                stop_loss=pos.entry_price,
            )
            self._store.delete_be_target(pos.position_id)
            updated.append(mod_pos)
            self._safe_alert(
                "Auto-BE Triggered",
                f"Moved SL to BE ({pos.entry_price}) on {pos.symbol} pos {pos.position_id}",
            )

        return updated

    def _safe_signal(self, signal: TradeSignal) -> None:
        try:
            self._notifier.send_signal(signal)
        except Exception as exc:
            logger.warning("Notifier send_signal failed (isolated): %s", exc)

    def _safe_alert(self, title: str, message: str) -> None:
        try:
            self._notifier.send_alert(title, message)
        except Exception as exc:
            logger.warning("Notifier send_alert failed (isolated): %s", exc)
