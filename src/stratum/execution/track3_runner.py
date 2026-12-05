"""Level 3 Live Execution Runner for Track 3 (1H Volatility Compression Breakout)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

from stratum.core.strategies import BreakoutExitMode, VolBreakoutConfig, VolBreakoutStrategy
from stratum.execution.broker_base import BrokerAdapter
from stratum.execution.guardrails import GuardrailDecision, SafetyGuardrails
from stratum.execution.runner import ReconciliationSummary
from stratum.execution.state_store import StateStore
from stratum.models.config import StrategyConfig
from stratum.models.execution import OrderRecord, OrderRequest
from stratum.models.market import Candle, InstrumentSpec
from stratum.models.signal import OrderSide, OrderType, RiskSizing, TradeSignal
from stratum.models.smc import ConfirmationKind
from stratum.notify.base import Notifier, NullNotifier

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Track3StepResult:
    """Result of processing one closed 1H bar in `Track3ExecutionRunner`."""

    signal: TradeSignal | None = None
    guardrail_decision: GuardrailDecision | None = None
    placed_order: OrderRecord | None = None


class Track3ExecutionRunner:
    """Connects `VolBreakoutStrategy` (1H/4H) -> `SafetyGuardrails` -> `BrokerAdapter`."""

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        strategy_config: StrategyConfig,
        broker: BrokerAdapter,
        state_store: StateStore,
        breakout_config: VolBreakoutConfig | None = None,
        notifier: Notifier | None = None,
        env: Mapping[str, str] | None = None,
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
        self._breakout_cfg = breakout_config or VolBreakoutConfig(
            exit_mode=BreakoutExitMode.FIXED_2_5R
        )
        self._strategy = VolBreakoutStrategy(
            instrument=instrument,
            config=self._breakout_cfg,
        )
        self._magic = strategy_config.guardrails.magic_number

    def startup_reconcile(self) -> ReconciliationSummary:
        """Reconcile bot-owned orders & positions on startup (ignores manual trades)."""
        bot_pending = self._broker.get_pending_orders(
            symbol=self._instrument.symbol,
            magic_number=self._magic,
        )
        bot_positions = self._broker.get_open_positions(
            symbol=self._instrument.symbol,
            magic_number=self._magic,
        )
        return ReconciliationSummary(
            magic_number=self._magic,
            bot_pending_orders=bot_pending,
            bot_open_positions=bot_positions,
            tracked_be_targets=0,
        )

    def warmup_bar(self, bar: Candle) -> None:
        """Feed historical closed 1H bar to warm up ATR, Donchian, and 4H EMA without trading."""
        self._strategy.on_1h_bar(bar)

    def on_closed_1h_bar(
        self,
        bar: Candle,
        *,
        quote_to_account_rate: float | None = None,
    ) -> Track3StepResult:
        """Process one closed 1H bar through Track 3 strategy, guardrails, and broker."""
        vb_sig = self._strategy.on_1h_bar(bar)
        if vb_sig is None:
            return Track3StepResult()

        account = self._broker.get_account_state()
        entry = vb_sig.reference_entry
        sl = vb_sig.stop_loss
        risk_dist = abs(entry - sl)
        if risk_dist <= 0.0:
            return Track3StepResult()

        # For ATR trailing without hard TP, attach a wide protective TP (10R) for broker safety
        if vb_sig.take_profit is not None:
            tp = vb_sig.take_profit
            rr_ratio = abs(tp - entry) / risk_dist
        else:
            tp = self._instrument.round_price(
                entry + 10.0 * risk_dist
                if vb_sig.side == OrderSide.BUY
                else entry - 10.0 * risk_dist
            )
            rr_ratio = 10.0

        lot_size = self._instrument.calculate_lot_size(
            equity=account.equity,
            risk_pct=self._config.risk.risk_per_trade_pct,
            entry_price=entry,
            stop_loss=sl,
            account_currency=self._config.risk.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        if lot_size <= 0.0:
            return Track3StepResult()

        order_type = OrderType.BUY_LIMIT if vb_sig.side == OrderSide.BUY else OrderType.SELL_LIMIT
        signal_id = TradeSignal.build_signal_id(
            symbol=self._instrument.symbol,
            side=vb_sig.side,
            created_at=vb_sig.created_at,
            entry_price=entry,
        )
        sizing = RiskSizing(
            equity=account.equity,
            risk_pct=self._config.risk.risk_per_trade_pct,
            risk_amount=round(account.equity * (self._config.risk.risk_per_trade_pct / 100.0), 4),
            risk_pips=round(self._instrument.price_to_pips(risk_dist), 4),
            reward_pips=round(self._instrument.price_to_pips(abs(tp - entry)), 4),
            rr_ratio=round(rr_ratio, 4),
            lot_size=lot_size,
            sl_buffer_price=0.0,
        )
        trade_signal = TradeSignal(
            signal_id=signal_id,
            symbol=self._instrument.symbol,
            side=vb_sig.side,
            order_type=order_type,
            confirmation=ConfirmationKind.MSS,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            sizing=sizing,
            created_at=vb_sig.created_at,
            features={
                "atr_1h": vb_sig.atr_1h,
                "prev_atr_ratio": vb_sig.prev_atr_ratio,
                "htf_ema_4h": vb_sig.htf_ema_4h,
                "rr_ratio": round(rr_ratio, 4),
            },
            metadata={
                "strategy": "vol_breakout",
                "exit_mode": self._breakout_cfg.exit_mode.value,
            },
        )

        self._safe_signal(trade_signal)

        req = OrderRequest(
            idempotency_key=signal_id,
            symbol=trade_signal.symbol,
            side=trade_signal.side,
            order_type=trade_signal.order_type,
            lot_size=lot_size,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            magic_number=self._magic,
            comment=f"stratum-t3|{signal_id[:8]}",
        )

        spread_pts = self._broker.get_current_spread_points(trade_signal.symbol)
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
                    "Track 3 Guardrail Blocked",
                    f"{trade_signal.symbol} {trade_signal.order_type.value} blocked: "
                    f"{decision.reason}",
                )
            return Track3StepResult(signal=trade_signal, guardrail_decision=decision)

        placed = self._broker.place_limit_order(req)
        self._store.record_executed_signal(
            signal_id=signal_id,
            symbol=trade_signal.symbol,
            broker_order_id=placed.broker_order_id,
            executed_at=bar.close_time_utc,
        )
        return Track3StepResult(
            signal=trade_signal,
            guardrail_decision=decision,
            placed_order=placed,
        )

    def _safe_signal(self, signal: TradeSignal) -> None:
        try:
            self._notifier.send_signal(signal)
        except Exception as exc:
            logger.warning("Track3 Notifier send_signal failed (isolated): %s", exc)

    def _safe_alert(self, title: str, message: str) -> None:
        try:
            self._notifier.send_alert(title, message)
        except Exception as exc:
            logger.warning("Track3 Notifier send_alert failed (isolated): %s", exc)
