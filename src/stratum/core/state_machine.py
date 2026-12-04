"""Top-Down 3-Layer Multi-Timeframe (4H -> 1H -> 15M/5M) SMC State Machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from stratum.core.entry_trigger import MinorTriggerDetector
from stratum.core.filters import PassThroughFilter, SignalFilter
from stratum.core.indicators import CausalATR, CausalRegimeTracker
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.core.poi import POITracker
from stratum.core.resampler import MTFResampler
from stratum.core.risk import RiskCalculator
from stratum.core.structure import MajorStructureTracker
from stratum.models.config import ConfirmationMode, EntryPOIMode, StrategyConfig
from stratum.models.market import Candle, InstrumentSpec, Timeframe
from stratum.models.signal import OrderSide, OrderType, PriceZone, TradeSignal
from stratum.models.smc import (
    ConfirmationEvent,
    ConfirmationKind,
    Direction,
    MTFPhase,
    POIStatus,
    POIZone,
    StructureState,
    SweepEvent,
)


def _utc_session_id(dt_utc: datetime) -> float:
    """Encode UTC trading session as a numeric ML feature (0=Asia, 1=London, 2=NY, 3=Rollover)."""
    hour = dt_utc.hour
    if 0 <= hour < 7:
        return 0.0
    if 7 <= hour < 13:
        return 1.0
    if 13 <= hour < 21:
        return 2.0
    return 3.0


@dataclass(frozen=True, slots=True)
class BarStepResult:
    """Deterministic output produced for every closed minor-TF bar processed."""

    phase: MTFPhase
    structure: StructureState
    closed_htf_bars: dict[Timeframe, Candle] = field(default_factory=dict)
    signal: TradeSignal | None = None
    cancel_pending_reason: str | None = None
    rejected_reason: str | None = None


class MTFStateMachine:
    """Core Level 1 Strategy Engine shared identically across Live (L1/L3) and Backtest (L2).

    Strict Zero-Lookahead Guarantee:
    - Higher-timeframe candles (4H, 1H) are only visible after their `close_time <= bar.close_time`.
    - No in-progress HTF High/Low/Close is ever read by the state machine.
    """

    def __init__(
        self,
        *,
        instrument: InstrumentSpec,
        config: StrategyConfig,
        news_filter: NewsBlackoutFilter | None = None,
        signal_filter: SignalFilter | None = None,
        equity: float = 10_000.0,
        use_internal_resampler: bool = True,
    ) -> None:
        self._instrument = instrument
        self._config = config
        self._equity = equity
        self._news_filter = news_filter or NewsBlackoutFilter(config.news_filter)
        self._signal_filter: SignalFilter = signal_filter or PassThroughFilter()
        self._risk = RiskCalculator(instrument, config.risk)

        tf = config.timeframes
        smc = config.smc
        min_fvg = smc.min_fvg_size_ticks * instrument.tick_size

        self._resampler: MTFResampler | None = (
            MTFResampler(
                minor_tf=tf.minor,
                context_tf=tf.context,
                major_tf=tf.major,
                anchor_tz=tf.session_anchor_tz,
                anchor_hour=tf.session_anchor_hour,
            )
            if use_internal_resampler
            else None
        )

        self._major_structure = MajorStructureTracker(
            timeframe=tf.major,
            lookback=smc.swing_lookback,
            eps=smc.price_epsilon,
        )
        self._context_poi = POITracker(
            timeframe=tf.context,
            min_fvg_size=min_fvg,
            min_fvg_size_atr=smc.min_fvg_size_atr,
            eps=smc.price_epsilon,
        )
        self._minor_poi = POITracker(
            timeframe=tf.minor,
            min_fvg_size=min_fvg,
            min_fvg_size_atr=smc.min_fvg_size_atr,
            eps=smc.price_epsilon,
        )
        self._minor_trigger = MinorTriggerDetector(
            timeframe=tf.minor,
            swing_lookback=smc.swing_lookback,
            eps=smc.price_epsilon,
        )
        self._minor_atr = CausalATR(period=14)
        self._major_regime = CausalRegimeTracker(er_period=10, atr_period=14, atr_ma_period=50)

        self._phase: MTFPhase = MTFPhase.WAIT_BIAS
        self._active_major_poi: POIZone | None = None
        self._last_bias: Direction = Direction.NEUTRAL

        # Post-CISD/MSS wait window for 3-candle Minor FVG formation
        self._pending_confirmation: ConfirmationEvent | None = None
        self._pending_sweep: SweepEvent | None = None
        self._pending_wait_bars: int = 0

    @property
    def phase(self) -> MTFPhase:
        return self._phase

    @property
    def structure(self) -> StructureState:
        return self._major_structure.state

    @property
    def context_poi_tracker(self) -> POITracker:
        return self._context_poi

    @property
    def minor_poi_tracker(self) -> POITracker:
        return self._minor_poi

    def on_major_bar(self, bar: Candle) -> StructureState:
        """Ingest an externally provided closed Major-TF bar (4H)."""
        self._major_regime.update(bar)
        state = self._major_structure.update(bar)
        if state.bias != self._last_bias:
            self._last_bias = state.bias
            self._reset_zoom_in()
        if self._config.timeframes.context == self._config.timeframes.major:
            self.on_context_bar(bar)
        return state

    def on_context_bar(self, bar: Candle) -> list[POIZone]:
        """Ingest an externally provided closed Context-TF bar (1H/4H)."""
        created = self._context_poi.update(bar)
        if self._active_major_poi is not None:
            # Refresh status of the latched major POI; reset zoom-in if invalidated on HTF close
            for z in self._context_poi.zones:
                if z.zone_id == self._active_major_poi.zone_id:
                    self._active_major_poi = z
                    if z.status == POIStatus.INVALIDATED:
                        self._reset_zoom_in()
                    break
        return created

    def on_minor_bar(
        self,
        bar: Candle,
        *,
        equity: float | None = None,
        spread_price: float | None = None,
        quote_to_account_rate: float | None = None,
    ) -> BarStepResult:
        """Process one closed Minor-TF candle (15M/5M) through the full 3-layer workflow."""
        if bar.timeframe != self._config.timeframes.minor:
            raise ValueError(f"Expected {self._config.timeframes.minor} bar, got {bar.timeframe}.")

        current_equity = equity if equity is not None else self._equity
        self._equity = current_equity
        effective_spread = spread_price if spread_price is not None else bar.spread
        now_utc = bar.close_time_utc

        # 1. Check news blackout pending-order cancellation trigger
        cancel_ev = self._news_filter.should_cancel_pending(self._instrument, now_utc)
        cancel_reason = (
            f"news_blackout_pre_release:{cancel_ev.title}" if cancel_ev is not None else None
        )

        # 2. Update causal ATR on minor timeframe
        atr_val = self._minor_atr.update(bar) or 0.0

        # 3. Strict closed-bar MTF resampling (HTF bars only become visible when closed)
        closed_htf: dict[Timeframe, Candle] = {}
        if self._resampler is not None:
            closed_htf = self._resampler.on_minor_bar(bar)
            ctx_tf = self._config.timeframes.context
            maj_tf = self._config.timeframes.major
            if ctx_tf in closed_htf and ctx_tf != maj_tf:
                self.on_context_bar(closed_htf[ctx_tf])
            if maj_tf in closed_htf:
                self.on_major_bar(closed_htf[maj_tf])

        # Always keep minor POI tracker updated causally
        self._minor_poi.update(bar)

        # 4. Evaluate Layer 1 (Major 4H Bias)
        struct = self._major_structure.state
        if struct.bias == Direction.NEUTRAL or struct.active_wave is None:
            self._phase = MTFPhase.WAIT_BIAS
            self._minor_trigger.update(bar, expected_direction=None)
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
            )

        bias = struct.bias
        wave = struct.active_wave

        # 5. Evaluate Layer 2 (Context POI Major touch -> Zoom-In trigger)
        if self._active_major_poi is None:
            self._phase = MTFPhase.WAIT_MAJOR_POI_TOUCH
            eligible_major_pois = self._context_poi.active_zones(
                direction=bias,
                fresh_only=self._config.smc.require_fresh_poi,
                wave=wave,
            )
            eligible_ids = {z.zone_id for z in eligible_major_pois}
            touched_pois = [
                z for z in self._context_poi.update_with_ltf_bar(bar) if z.zone_id in eligible_ids
            ]
            if touched_pois:
                # Latch the most recently formed touched POI in the active wave
                self._active_major_poi = max(touched_pois, key=lambda z: z.created_at)
                self._phase = MTFPhase.ZOOM_IN_WAIT_SWEEP

        # Always feed minor trigger detector so swings & candle runs remain causal and warm
        new_sweep, confirmations = self._minor_trigger.update(
            bar,
            expected_direction=bias if self._active_major_poi is not None else None,
        )

        if self._active_major_poi is None:
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
            )

        # 6. Evaluate Layer 3 (Minor Zoom-In: Sweep -> CISD/MSS -> Minor POI Wait -> Signal)
        accepted_conf: ConfirmationEvent | None = None
        active_sweep: SweepEvent | None = None

        if self._pending_confirmation is not None and self._pending_sweep is not None:
            psweep = self._pending_sweep
            eps = self._config.smc.price_epsilon
            invalidated = (
                psweep.direction == Direction.BULLISH and bar.close < psweep.sweep_extreme - eps
            ) or (psweep.direction == Direction.BEARISH and bar.close > psweep.sweep_extreme + eps)
            if invalidated:
                self._reset_zoom_in()
                return BarStepResult(
                    phase=self._phase,
                    structure=struct,
                    closed_htf_bars=closed_htf,
                    cancel_pending_reason=cancel_reason,
                    rejected_reason="sweep_invalidated_waiting_minor_poi",
                )

            self._pending_wait_bars += 1
            accepted_conf = self._pending_confirmation
            active_sweep = psweep
        else:
            if new_sweep is not None:
                self._phase = MTFPhase.ZOOM_IN_WAIT_CONFIRMATION
            elif self._minor_trigger.active_sweep is None:
                self._phase = MTFPhase.ZOOM_IN_WAIT_SWEEP

            accepted_conf = self._select_confirmation(confirmations)
            active_sweep = self._minor_trigger.active_sweep

        if accepted_conf is None or active_sweep is None:
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
            )

        # News blackout entry block
        blocked_ev = self._news_filter.is_entry_blocked(self._instrument, now_utc)
        if blocked_ev is not None:
            self._reset_zoom_in()
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
                rejected_reason=f"news_blackout:{blocked_ev.title}",
            )

        # Determine entry price from Minor POI / Context HTF POI (with post-CISD wait window)
        mode = self._config.smc.entry_poi_mode
        wait_limit = self._config.smc.minor_poi_wait_bars
        latest_minor = self._find_latest_minor_poi(
            bias=bias,
            sweep_time=active_sweep.candle_close_time,
        )

        entry_info: tuple[float, POIZone] | None = None
        if mode == EntryPOIMode.CONTEXT_HTF:
            entry_info = (self._active_major_poi.entry_edge, self._active_major_poi)
        elif latest_minor is not None:
            entry_info = (latest_minor.entry_edge, latest_minor)
        elif self._pending_confirmation is None and wait_limit > 0:
            self._pending_confirmation = accepted_conf
            self._pending_sweep = active_sweep
            self._pending_wait_bars = 0
            self._phase = MTFPhase.ZOOM_IN_WAIT_CONFIRMATION
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
            )
        elif self._pending_confirmation is not None and self._pending_wait_bars < wait_limit:
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
            )
        elif mode == EntryPOIMode.AUTO:
            entry_info = (self._active_major_poi.entry_edge, self._active_major_poi)
        else:
            self._reset_zoom_in()
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
                rejected_reason="no_valid_entry_poi",
            )

        assert entry_info is not None
        entry_price, entry_poi = entry_info

        side = OrderSide.BUY if bias == Direction.BULLISH else OrderSide.SELL
        order_type = OrderType.BUY_LIMIT if side == OrderSide.BUY else OrderType.SELL_LIMIT
        take_profit = wave.wave_extreme
        sweep = active_sweep

        risk_eval, risk_reject_reason = self._risk.evaluate_setup_with_reason(
            side=side,
            entry_price=entry_price,
            sweep_extreme=sweep.sweep_extreme,
            take_profit=take_profit,
            equity=current_equity,
            spread_price=effective_spread,
            atr_price=atr_val,
            quote_to_account_rate=quote_to_account_rate,
        )
        if risk_eval is None:
            self._reset_zoom_in()
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
                rejected_reason=risk_reject_reason or "rr_or_risk_filter_rejected",
            )

        stop_loss, sizing = risk_eval

        # Opposing HTF FVG between entry and TP for Breakeven / Partial Profit
        opposing_fvg = self._context_poi.find_opposing_fvg(
            trade_direction=bias,
            entry_price=entry_price,
            target_price=take_profit,
        )
        be_zone = (
            PriceZone(
                low=self._instrument.round_price(opposing_fvg.bottom),
                high=self._instrument.round_price(opposing_fvg.top),
            )
            if opposing_fvg is not None
            else None
        )

        # ML Meta-Labeling feature snapshot (includes strictly causal 4H regime features)
        wave_span = abs(wave.wave_extreme - wave.wave_origin)
        if wave_span > 1e-12:
            raw_pos = (
                (entry_price - wave.wave_origin) / wave_span
                if bias == Direction.BULLISH
                else (wave.wave_origin - entry_price) / wave_span
            )
            htf_range_pos = max(0.0, min(1.0, raw_pos))
        else:
            htf_range_pos = 0.5

        features = self._build_features(
            bar=bar,
            major_poi=self._active_major_poi,
            entry_price=entry_price,
            take_profit=take_profit,
            atr_val=atr_val,
            rr_ratio=sizing.rr_ratio,
            htf_er=self._major_regime.efficiency_ratio,
            htf_atr_ratio=self._major_regime.atr_ratio,
            htf_range_pos=htf_range_pos,
        )

        rounded_entry = self._instrument.round_price(entry_price)
        rounded_tp = self._instrument.round_price(take_profit)
        signal_id = TradeSignal.build_signal_id(
            symbol=self._instrument.symbol,
            side=side,
            created_at=now_utc,
            entry_price=rounded_entry,
        )

        signal = TradeSignal(
            signal_id=signal_id,
            symbol=self._instrument.symbol,
            side=side,
            order_type=order_type,
            confirmation=accepted_conf.kind,
            entry_price=rounded_entry,
            stop_loss=stop_loss,
            take_profit=rounded_tp,
            be_trigger_zone=be_zone,
            sizing=sizing,
            created_at=now_utc,
            features=features,
            metadata={
                "major_bias": bias.value,
                "major_wave_origin": wave.wave_origin,
                "major_wave_extreme": wave.wave_extreme,
                "major_poi_id": self._active_major_poi.zone_id,
                "entry_poi_id": entry_poi.zone_id,
                "entry_poi_tf": entry_poi.timeframe.value,
                "sweep_level": sweep.swept_level,
                "sweep_extreme": sweep.sweep_extreme,
                "confirmation_level": accepted_conf.broken_level,
            },
        )

        # Pass through plug-in SignalFilter (default PassThroughFilter)
        decision = self._signal_filter.evaluate(signal)
        if not decision.allowed:
            self._reset_zoom_in()
            return BarStepResult(
                phase=self._phase,
                structure=struct,
                closed_htf_bars=closed_htf,
                cancel_pending_reason=cancel_reason,
                rejected_reason=f"signal_filter:{decision.reason}",
            )

        self._phase = MTFPhase.SIGNAL_READY
        self._reset_zoom_in()
        return BarStepResult(
            phase=MTFPhase.SIGNAL_READY,
            structure=struct,
            closed_htf_bars=closed_htf,
            signal=signal,
            cancel_pending_reason=cancel_reason,
        )

    def _select_confirmation(
        self,
        confirmations: list[ConfirmationEvent],
    ) -> ConfirmationEvent | None:
        mode = self._config.smc.confirmation_mode
        for conf in confirmations:
            if mode == ConfirmationMode.BOTH:
                return conf
            if mode == ConfirmationMode.CISD and conf.kind == ConfirmationKind.CISD:
                return conf
            if mode == ConfirmationMode.MSS and conf.kind == ConfirmationKind.MSS:
                return conf
        return None

    def _find_latest_minor_poi(
        self,
        *,
        bias: Direction,
        sweep_time: datetime,
    ) -> POIZone | None:
        minor_candidates = [
            z
            for z in self._minor_poi.active_zones(direction=bias, fresh_only=True)
            if z.created_at >= sweep_time
        ]
        return max(minor_candidates, key=lambda z: z.created_at) if minor_candidates else None

    @staticmethod
    def _build_features(
        *,
        bar: Candle,
        major_poi: POIZone,
        entry_price: float,
        take_profit: float,
        atr_val: float,
        rr_ratio: float,
        htf_er: float,
        htf_atr_ratio: float,
        htf_range_pos: float,
    ) -> dict[str, float]:
        bar_range = bar.range_size
        lower_wick = bar.body_low - bar.low
        upper_wick = bar.high - bar.body_high
        dominant_wick = max(lower_wick, upper_wick)
        wick_ratio = (dominant_wick / bar_range) if bar_range > 0.0 else 0.0

        fvg_size_atr = (major_poi.height / atr_val) if atr_val > 0.0 else 0.0
        dist_to_target_atr = (abs(take_profit - entry_price) / atr_val) if atr_val > 0.0 else 0.0

        return {
            "fvg_size_atr": round(fvg_size_atr, 4),
            "sweep_wick_ratio": round(wick_ratio, 4),
            "dist_to_target_atr": round(dist_to_target_atr, 4),
            "rr_ratio": round(rr_ratio, 4),
            "session_id": _utc_session_id(bar.close_time_utc),
            "htf_4h_efficiency_ratio": round(htf_er, 4),
            "htf_4h_atr_ratio": round(htf_atr_ratio, 4),
            "htf_4h_range_pos": round(htf_range_pos, 4),
        }

    def _reset_zoom_in(self) -> None:
        self._active_major_poi = None
        self._pending_confirmation = None
        self._pending_sweep = None
        self._pending_wait_bars = 0
        self._minor_trigger.reset_sweep()
        if self._major_structure.state.bias == Direction.NEUTRAL:
            self._phase = MTFPhase.WAIT_BIAS
        else:
            self._phase = MTFPhase.WAIT_MAJOR_POI_TOUCH
