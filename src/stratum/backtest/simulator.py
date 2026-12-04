"""Conservative event-driven bar-by-bar backtesting simulator (Level 2).

Uses the exact Level 1 `MTFStateMachine` without duplicating any strategy logic.
Enforces strict zero lookahead and conservative intrabar assumptions:
1. Worst-case intrabar: if SL and TP (or Entry and SL) both touch in one bar, SL hits first.
2. Realistic spread on limit fills:
   - BUY_LIMIT fills iff `bar.low + spread <= limit_price`
   - SELL_LIMIT fills iff `bar.high - spread >= limit_price`
3. Configurable adverse slippage on SL / stop exits.
4. Auto-BE (and optional partial close) upon touching opposing HTF FVG (`be_trigger_zone`),
   effective from the NEXT bar.
5. Auto-cancel pending order on News Blackout (30m pre-release), Missed Trade (TP hit before
   entry fill), Max Pending Bars expiry, or Major Bias flip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from stratum.backtest.metrics import compute_backtest_metrics
from stratum.backtest.models import (
    BacktestConfig,
    BacktestResult,
    CancelledOrder,
    CancelReason,
    ExitReason,
    SimulatedTrade,
)
from stratum.core.filters import SignalFilter
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.core.state_machine import MTFStateMachine
from stratum.models.config import StrategyConfig
from stratum.models.execution import NewsEvent
from stratum.models.market import Candle, InstrumentSpec
from stratum.models.signal import OrderSide, TradeSignal
from stratum.models.smc import Direction


@dataclass(slots=True)
class _PendingOrder:
    signal: TradeSignal
    bars_waited: int = 0


@dataclass(slots=True)
class _OpenPosition:
    signal: TradeSignal
    filled_at: datetime
    initial_lot: float
    remaining_lot: float
    current_sl: float
    be_triggered: bool = False
    partial_taken: bool = False
    partial_pnl_usd: float = 0.0


class EventDrivenBacktester:
    """Bar-by-bar historical replay engine wrapping Level 1 `MTFStateMachine`."""

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        strategy_config: StrategyConfig,
        backtest_config: BacktestConfig | None = None,
        news_events: Sequence[NewsEvent] = (),
        signal_filter: SignalFilter | None = None,
        use_internal_resampler: bool = True,
    ) -> None:
        self._instrument = instrument
        self._strategy_config = strategy_config
        self._bt_config = backtest_config or BacktestConfig()
        self._news_filter = NewsBlackoutFilter(strategy_config.news_filter, events=news_events)
        self._signal_filter = signal_filter
        self._use_internal_resampler = use_internal_resampler
        self._eps = strategy_config.smc.price_epsilon

    def run(
        self,
        minor_bars: Sequence[Candle],
        *,
        major_bars: Sequence[Candle] = (),
        context_bars: Sequence[Candle] = (),
        quote_to_account_rate: float | None = None,
    ) -> BacktestResult:
        """Run bar-by-bar simulation over `minor_bars`.

        If `use_internal_resampler=False`, optional `major_bars` and `context_bars` are
        injected strictly causally (only when `htf.close_time <= bar.close_time`).
        """
        sm = MTFStateMachine(
            instrument=self._instrument,
            config=self._strategy_config,
            news_filter=self._news_filter,
            signal_filter=self._signal_filter,
            equity=self._bt_config.initial_equity,
            use_internal_resampler=self._use_internal_resampler,
        )

        equity = self._bt_config.initial_equity
        trades: list[SimulatedTrade] = []
        cancelled: list[CancelledOrder] = []
        equity_curve: list[tuple[datetime, float]] = []

        pending: _PendingOrder | None = None
        position: _OpenPosition | None = None

        maj_idx = 0
        ctx_idx = 0

        for bar in minor_bars:
            now_utc = bar.close_time_utc
            spread = self._effective_spread(bar)
            slippage = self._bt_config.sl_slippage_points * self._instrument.tick_size

            # 0. Inject any externally supplied closed HTF bars whose close_time <= bar.close_time
            if not self._use_internal_resampler:
                while maj_idx < len(major_bars) and major_bars[maj_idx].close_time_utc <= now_utc:
                    sm.on_major_bar(major_bars[maj_idx])
                    maj_idx += 1
                while (
                    ctx_idx < len(context_bars) and context_bars[ctx_idx].close_time_utc <= now_utc
                ):
                    sm.on_context_bar(context_bars[ctx_idx])
                    ctx_idx += 1

            # 1. Manage existing OPEN position on bar `t`
            if position is not None:
                closed_trade = self._step_open_position(
                    position=position,
                    bar=bar,
                    slippage=slippage,
                    quote_to_account_rate=quote_to_account_rate,
                )
                if closed_trade is not None:
                    trades.append(closed_trade)
                    equity += closed_trade.pnl_usd
                    equity_curve.append((now_utc, round(equity, 2)))
                    position = None

            # 2. Manage existing PENDING limit order on bar `t` (placed on a strictly earlier bar)
            elif pending is not None:
                cancel_order, new_pos, same_bar_closed = self._step_pending_order(
                    pending=pending,
                    bar=bar,
                    spread=spread,
                    slippage=slippage,
                    quote_to_account_rate=quote_to_account_rate,
                )
                if cancel_order is not None:
                    cancelled.append(cancel_order)
                    pending = None
                elif same_bar_closed is not None:
                    trades.append(same_bar_closed)
                    equity += same_bar_closed.pnl_usd
                    equity_curve.append((now_utc, round(equity, 2)))
                    pending = None
                elif new_pos is not None:
                    position = new_pos
                    pending = None

            # 3. Feed closed bar `t` into Level 1 MTFStateMachine
            step = sm.on_minor_bar(
                bar,
                equity=equity,
                spread_price=spread,
                quote_to_account_rate=quote_to_account_rate,
            )

            # Cancel pending order if news blackout or 4H bias flip occurred at bar close
            if pending is not None:
                if step.cancel_pending_reason is not None:
                    cancelled.append(
                        self._make_cancelled(
                            pending.signal,
                            now_utc,
                            CancelReason.NEWS_BLACKOUT,
                            step.cancel_pending_reason,
                        )
                    )
                    pending = None
                elif self._bias_contradicts(step.structure.bias, pending.signal.side):
                    cancelled.append(
                        self._make_cancelled(
                            pending.signal,
                            now_utc,
                            CancelReason.BIAS_FLIPPED,
                            f"major_bias={step.structure.bias.value}",
                        )
                    )
                    pending = None

            # Place new pending limit order if flat (becomes fillable from bar t+1 onward)
            if position is None and pending is None and step.signal is not None:
                pending = _PendingOrder(signal=step.signal)

        # Clean up any leftover pending order at end of dataset
        if pending is not None and minor_bars:
            cancelled.append(
                self._make_cancelled(
                    pending.signal,
                    minor_bars[-1].close_time_utc,
                    CancelReason.END_OF_DATA,
                    "end_of_dataset",
                )
            )

        metrics = compute_backtest_metrics(
            initial_equity=self._bt_config.initial_equity,
            trades=trades,
            cancelled_orders=cancelled,
        )
        return BacktestResult(
            metrics=metrics,
            trades=trades,
            cancelled_orders=cancelled,
            equity_curve=equity_curve,
        )

    def _effective_spread(self, bar: Candle) -> float:
        if bar.spread > 0.0:
            return bar.spread
        return self._bt_config.default_spread_points * self._instrument.tick_size

    def _step_pending_order(
        self,
        *,
        pending: _PendingOrder,
        bar: Candle,
        spread: float,
        slippage: float,
        quote_to_account_rate: float | None,
    ) -> tuple[CancelledOrder | None, _OpenPosition | None, SimulatedTrade | None]:
        sig = pending.signal
        now_utc = bar.close_time_utc

        # (a) News blackout pre-release cancel (30m before high-impact news)
        news_ev = self._news_filter.should_cancel_pending(self._instrument, now_utc)
        if news_ev is not None:
            return (
                self._make_cancelled(sig, now_utc, CancelReason.NEWS_BLACKOUT, news_ev.title),
                None,
                None,
            )

        # (b) Missed trade: price hits TP Major before filling entry (conservative: TP first)
        if self._bt_config.cancel_on_tp_before_fill:
            tp_touched = (
                bar.high >= sig.take_profit - self._eps
                if sig.side == OrderSide.BUY
                else bar.low <= sig.take_profit + self._eps
            )
            if tp_touched:
                return (
                    self._make_cancelled(
                        sig, now_utc, CancelReason.MISSED_TRADE_TP_HIT, "tp_touched_before_fill"
                    ),
                    None,
                    None,
                )

        # (c) Realistic limit fill with spread
        filled = (
            bar.low + spread <= sig.entry_price + self._eps
            if sig.side == OrderSide.BUY
            else bar.high - spread >= sig.entry_price - self._eps
        )

        if filled:
            pos = _OpenPosition(
                signal=sig,
                filled_at=now_utc,
                initial_lot=sig.sizing.lot_size,
                remaining_lot=sig.sizing.lot_size,
                current_sl=sig.stop_loss,
            )
            # Worst-case intrabar Rule 1: if SL is ALSO hit on the fill bar, stop out immediately!
            sl_hit_same_bar = (
                bar.low <= sig.stop_loss + self._eps
                if sig.side == OrderSide.BUY
                else bar.high >= sig.stop_loss - self._eps
            )
            if sl_hit_same_bar:
                exit_px = (
                    sig.stop_loss - slippage
                    if sig.side == OrderSide.BUY
                    else sig.stop_loss + slippage
                )
                trade = self._finalize_trade(
                    position=pos,
                    exit_price=self._instrument.round_price(exit_px),
                    exited_at=now_utc,
                    exit_reason=ExitReason.SL,
                    quote_to_account_rate=quote_to_account_rate,
                )
                return None, None, trade
            return None, pos, None

        # (d) Expiry after max_pending_bars
        pending.bars_waited += 1
        if pending.bars_waited >= self._bt_config.max_pending_bars:
            return (
                self._make_cancelled(
                    sig,
                    now_utc,
                    CancelReason.EXPIRED_MAX_BARS,
                    f"expired_after_{pending.bars_waited}_bars",
                ),
                None,
                None,
            )

        return None, None, None

    def _step_open_position(
        self,
        *,
        position: _OpenPosition,
        bar: Candle,
        slippage: float,
        quote_to_account_rate: float | None,
    ) -> SimulatedTrade | None:
        sig = position.signal
        now_utc = bar.close_time_utc

        if sig.side == OrderSide.BUY:
            # Gap open beyond SL -> exit at open - slippage
            if bar.open <= position.current_sl + self._eps:
                exit_px = self._instrument.round_price(bar.open - slippage)
                reason = ExitReason.BE if position.be_triggered else ExitReason.GAP_SL
                return self._finalize_trade(
                    position=position,
                    exit_price=exit_px,
                    exited_at=now_utc,
                    exit_reason=reason,
                    quote_to_account_rate=quote_to_account_rate,
                )

            sl_hit = bar.low <= position.current_sl + self._eps
            tp_hit = bar.high >= sig.take_profit - self._eps

            # Worst-case intrabar Rule 1: SL takes precedence over TP if both touch in same bar
            if sl_hit:
                exit_px = self._instrument.round_price(position.current_sl - slippage)
                reason = ExitReason.BE if position.be_triggered else ExitReason.SL
                return self._finalize_trade(
                    position=position,
                    exit_price=exit_px,
                    exited_at=now_utc,
                    exit_reason=reason,
                    quote_to_account_rate=quote_to_account_rate,
                )

            if tp_hit:
                return self._finalize_trade(
                    position=position,
                    exit_price=sig.take_profit,
                    exited_at=now_utc,
                    exit_reason=ExitReason.TP,
                    quote_to_account_rate=quote_to_account_rate,
                )

            # Opposing HTF FVG -> move SL to Breakeven (effective from NEXT bar) + optional partial
            if (
                not position.be_triggered
                and sig.be_trigger_zone is not None
                and self._strategy_config.risk.move_sl_to_be_on_opposing_fvg
                and bar.high >= sig.be_trigger_zone.low - self._eps
            ):
                self._apply_be_and_partial(
                    position=position,
                    trigger_price=sig.be_trigger_zone.low,
                    quote_to_account_rate=quote_to_account_rate,
                )
        else:
            # Exact mirror for SELL
            if bar.open >= position.current_sl - self._eps:
                exit_px = self._instrument.round_price(bar.open + slippage)
                reason = ExitReason.BE if position.be_triggered else ExitReason.GAP_SL
                return self._finalize_trade(
                    position=position,
                    exit_price=exit_px,
                    exited_at=now_utc,
                    exit_reason=reason,
                    quote_to_account_rate=quote_to_account_rate,
                )

            sl_hit = bar.high >= position.current_sl - self._eps
            tp_hit = bar.low <= sig.take_profit + self._eps

            if sl_hit:
                exit_px = self._instrument.round_price(position.current_sl + slippage)
                reason = ExitReason.BE if position.be_triggered else ExitReason.SL
                return self._finalize_trade(
                    position=position,
                    exit_price=exit_px,
                    exited_at=now_utc,
                    exit_reason=reason,
                    quote_to_account_rate=quote_to_account_rate,
                )

            if tp_hit:
                return self._finalize_trade(
                    position=position,
                    exit_price=sig.take_profit,
                    exited_at=now_utc,
                    exit_reason=ExitReason.TP,
                    quote_to_account_rate=quote_to_account_rate,
                )

            if (
                not position.be_triggered
                and sig.be_trigger_zone is not None
                and self._strategy_config.risk.move_sl_to_be_on_opposing_fvg
                and bar.low <= sig.be_trigger_zone.high + self._eps
            ):
                self._apply_be_and_partial(
                    position=position,
                    trigger_price=sig.be_trigger_zone.high,
                    quote_to_account_rate=quote_to_account_rate,
                )

        return None

    def _apply_be_and_partial(
        self,
        *,
        position: _OpenPosition,
        trigger_price: float,
        quote_to_account_rate: float | None,
    ) -> None:
        position.be_triggered = True
        position.current_sl = position.signal.entry_price

        partial_pct = self._strategy_config.risk.partial_close_pct
        if self._bt_config.allow_partial_close and partial_pct > 0.0:
            partial_lot = self._instrument.normalize_lot(position.initial_lot * partial_pct)
            rem_lot = round(position.initial_lot - partial_lot, 8)
            if partial_lot >= self._instrument.min_lot and rem_lot >= self._instrument.min_lot:
                position.partial_pnl_usd = self._compute_leg_pnl(
                    side=position.signal.side,
                    entry_price=position.signal.entry_price,
                    exit_price=trigger_price,
                    lot_size=partial_lot,
                    quote_to_account_rate=quote_to_account_rate,
                )
                position.remaining_lot = rem_lot
                position.partial_taken = True

    def _compute_leg_pnl(
        self,
        *,
        side: OrderSide,
        entry_price: float,
        exit_price: float,
        lot_size: float,
        quote_to_account_rate: float | None,
    ) -> float:
        delta = (exit_price - entry_price) if side == OrderSide.BUY else (entry_price - exit_price)
        ticks = delta / self._instrument.tick_size
        tick_val = self._instrument.effective_tick_value(
            price=exit_price,
            account_currency=self._strategy_config.risk.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        return ticks * tick_val * lot_size

    def _finalize_trade(
        self,
        *,
        position: _OpenPosition,
        exit_price: float,
        exited_at: datetime,
        exit_reason: ExitReason,
        quote_to_account_rate: float | None,
    ) -> SimulatedTrade:
        sig = position.signal
        rem_pnl = self._compute_leg_pnl(
            side=sig.side,
            entry_price=sig.entry_price,
            exit_price=exit_price,
            lot_size=position.remaining_lot,
            quote_to_account_rate=quote_to_account_rate,
        )
        gross_pnl = position.partial_pnl_usd + rem_pnl
        commission = self._bt_config.commission_per_lot_round_turn * position.initial_lot
        net_pnl = gross_pnl - commission

        # 1R in USD based on initial stop distance and initial lot
        init_risk_ticks = abs(sig.entry_price - sig.stop_loss) / self._instrument.tick_size
        init_tick_val = self._instrument.effective_tick_value(
            price=sig.entry_price,
            account_currency=self._strategy_config.risk.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        one_r_usd = init_risk_ticks * init_tick_val * position.initial_lot
        r_multiple = (net_pnl / one_r_usd) if one_r_usd > 0.0 else 0.0

        return SimulatedTrade(
            signal_id=sig.signal_id,
            symbol=sig.symbol,
            side=sig.side,
            confirmation=sig.confirmation,
            placed_at=sig.created_at,
            filled_at=position.filled_at,
            exited_at=exited_at,
            entry_price=sig.entry_price,
            initial_sl=sig.stop_loss,
            final_sl=position.current_sl,
            take_profit=sig.take_profit,
            exit_price=exit_price,
            lot_size=position.initial_lot,
            be_triggered=position.be_triggered,
            partial_taken=position.partial_taken,
            partial_pnl_usd=round(position.partial_pnl_usd, 2),
            gross_pnl_usd=round(gross_pnl, 2),
            commission_usd=round(commission, 2),
            pnl_usd=round(net_pnl, 2),
            r_multiple=round(r_multiple, 4),
            exit_reason=exit_reason,
            is_win=net_pnl > 0.0,
            features=dict(sig.features),
        )

    @staticmethod
    def _make_cancelled(
        sig: TradeSignal,
        cancelled_at: datetime,
        reason: CancelReason,
        detail: str,
    ) -> CancelledOrder:
        return CancelledOrder(
            signal_id=sig.signal_id,
            symbol=sig.symbol,
            side=sig.side,
            placed_at=sig.created_at,
            cancelled_at=cancelled_at,
            entry_price=sig.entry_price,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            reason=reason,
            detail=detail,
        )

    @staticmethod
    def _bias_contradicts(bias: Direction, side: OrderSide) -> bool:
        if side == OrderSide.BUY and bias == Direction.BEARISH:
            return True
        return side == OrderSide.SELL and bias == Direction.BULLISH
