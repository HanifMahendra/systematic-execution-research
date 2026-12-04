"""Deterministic POI detector (FVG & Order Block) with FRESH/MITIGATED/INVALIDATED lifecycle."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

from stratum.core.indicators import CausalATR
from stratum.models.market import Candle, Timeframe
from stratum.models.smc import Direction, POIKind, POIStatus, POIZone, StructureWave


def evaluate_poi_transition(zone: POIZone, bar: Candle, eps: float = 1e-6) -> POIZone:
    """Evaluate how a closed candle updates a POI zone's lifecycle state.

    Rules:
    - Only bars closing strictly after `zone.created_at` may affect the zone.
    - Already INVALIDATED zones remain INVALIDATED.
    - Bullish POI:
      - Body close below distal edge (`bar.close < zone.bottom - eps`) -> INVALIDATED.
      - Wick/body enters box (`bar.low <= zone.top + eps`) with body closing inside/above
        -> MITIGATED (if currently FRESH).
    - Bearish POI (exact mirror):
      - Body close above distal edge (`bar.close > zone.top + eps`) -> INVALIDATED.
      - Wick/body enters box (`bar.high >= zone.bottom - eps`) with body closing inside/below
        -> MITIGATED (if currently FRESH).
    """
    if zone.status == POIStatus.INVALIDATED:
        return zone
    if bar.close_time_utc <= zone.created_at:
        return zone

    if zone.direction == Direction.BULLISH:
        if bar.close < zone.bottom - eps:
            return replace(
                zone,
                status=POIStatus.INVALIDATED,
                invalidated_at=bar.close_time_utc,
            )
        if bar.low <= zone.top + eps and zone.status == POIStatus.FRESH:
            return replace(
                zone,
                status=POIStatus.MITIGATED,
                touched_at=bar.close_time_utc,
            )
    else:
        if bar.close > zone.top + eps:
            return replace(
                zone,
                status=POIStatus.INVALIDATED,
                invalidated_at=bar.close_time_utc,
            )
        if bar.high >= zone.bottom - eps and zone.status == POIStatus.FRESH:
            return replace(
                zone,
                status=POIStatus.MITIGATED,
                touched_at=bar.close_time_utc,
            )
    return zone


class POITracker:
    """Tracks FVG and Order Block zones on a single timeframe with causal lifecycle updates."""

    def __init__(
        self,
        timeframe: Timeframe,
        min_fvg_size: float = 0.0,
        min_fvg_size_atr: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        self._timeframe = timeframe
        self._min_fvg_size = min_fvg_size
        self._min_fvg_size_atr = min_fvg_size_atr
        self._eps = eps
        self._atr = CausalATR(period=14)
        self._window: deque[Candle] = deque(maxlen=3)
        self._active: list[POIZone] = []
        self._invalidated: list[POIZone] = []
        self._seq = 0

    @property
    def zones(self) -> list[POIZone]:
        return [*self._invalidated, *self._active]

    def active_zones(
        self,
        direction: Direction | None = None,
        *,
        fresh_only: bool = False,
        kind: POIKind | None = None,
        wave: StructureWave | None = None,
    ) -> list[POIZone]:
        """Return non-invalidated zones optionally filtered by direction, freshness, and 1-wave."""
        result: list[POIZone] = []
        for z in self._active:
            if fresh_only and z.status != POIStatus.FRESH:
                continue
            if direction is not None and z.direction != direction:
                continue
            if kind is not None and z.kind != kind:
                continue
            if wave is not None:
                # Lookback filter: zone must belong to the active wave price & time range
                if z.created_at < wave.origin_time:
                    continue
                if z.top < wave.range_low - self._eps or z.bottom > wave.range_high + self._eps:
                    continue
            result.append(z)
        return result

    def update(self, bar: Candle) -> list[POIZone]:
        """Ingest one closed candle: update existing zones, then detect new FVG / OB zones."""
        if bar.timeframe != self._timeframe:
            raise ValueError(f"Expected {self._timeframe} bar, got {bar.timeframe}.")

        # 1. Update causal ATR and lifecycle of active zones only (O(active))
        atr_val = self._atr.update(bar) or 0.0
        still_active: list[POIZone] = []
        for z in self._active:
            updated = evaluate_poi_transition(z, bar, eps=self._eps)
            if updated.status == POIStatus.INVALIDATED:
                self._invalidated.append(updated)
            else:
                still_active.append(updated)
        self._active = still_active

        # 2. Detect new 3-candle FVG & associated displacement Order Block
        self._window.append(bar)
        created: list[POIZone] = []
        if len(self._window) == 3:
            c0, c1, c2 = self._window[0], self._window[1], self._window[2]
            effective_min_fvg = max(
                self._min_fvg_size,
                self._min_fvg_size_atr * atr_val,
                self._eps,
            )

            # Bullish FVG: gap between high[2] (c0.high) and low[0] (c2.low)
            bull_gap = c2.low - c0.high
            if c1.is_bullish and bull_gap > effective_min_fvg:
                fvg = self._make_zone(
                    kind=POIKind.FVG,
                    direction=Direction.BULLISH,
                    top=c2.low,
                    bottom=c0.high,
                    created_at=c2.close_time_utc,
                )
                self._active.append(fvg)
                created.append(fvg)

                # Bullish OB: last opposing (bearish) candle right before bullish displacement
                if c0.is_bearish and c0.high > c0.low + self._eps:
                    ob = self._make_zone(
                        kind=POIKind.OB,
                        direction=Direction.BULLISH,
                        top=c0.high,
                        bottom=c0.low,
                        created_at=c2.close_time_utc,
                    )
                    self._active.append(ob)
                    created.append(ob)

            # Bearish FVG: gap between low[2] (c0.low) and high[0] (c2.high)
            bear_gap = c0.low - c2.high
            if c1.is_bearish and bear_gap > effective_min_fvg:
                fvg = self._make_zone(
                    kind=POIKind.FVG,
                    direction=Direction.BEARISH,
                    top=c0.low,
                    bottom=c2.high,
                    created_at=c2.close_time_utc,
                )
                self._active.append(fvg)
                created.append(fvg)

                # Bearish OB: last opposing (bullish) candle right before bearish displacement
                if c0.is_bullish and c0.high > c0.low + self._eps:
                    ob = self._make_zone(
                        kind=POIKind.OB,
                        direction=Direction.BEARISH,
                        top=c0.high,
                        bottom=c0.low,
                        created_at=c2.close_time_utc,
                    )
                    self._active.append(ob)
                    created.append(ob)

        return created

    def update_with_ltf_bar(self, ltf_bar: Candle) -> list[POIZone]:
        """Check whether a closed LTF bar touched any FRESH HTF POI without invalidating it.

        Does NOT mutate HTF zone status on LTF wick (zone invalidation remains on HTF close),
        but returns the list of currently touched active zones so the MTF state machine
        can trigger Zoom-In deterministically.
        """
        touched: list[POIZone] = []
        for z in self._active:
            if ltf_bar.close_time_utc <= z.created_at:
                continue
            if z.direction == Direction.BULLISH:
                if ltf_bar.low <= z.top + self._eps and ltf_bar.close >= z.bottom - self._eps:
                    touched.append(z)
            else:
                if ltf_bar.high >= z.bottom - self._eps and ltf_bar.close <= z.top + self._eps:
                    touched.append(z)
        return touched

    def find_opposing_fvg(
        self,
        trade_direction: Direction,
        entry_price: float,
        target_price: float,
    ) -> POIZone | None:
        """Find nearest active opposing FVG lying strictly between entry and TP for BE/partial."""
        opposing_dir = (
            Direction.BEARISH if trade_direction == Direction.BULLISH else Direction.BULLISH
        )
        candidates: list[POIZone] = []
        for z in self.active_zones(direction=opposing_dir, kind=POIKind.FVG):
            if trade_direction == Direction.BULLISH:
                if entry_price + self._eps < z.bottom and z.top < target_price + self._eps:
                    candidates.append(z)
            else:
                if target_price - self._eps < z.bottom and z.top < entry_price - self._eps:
                    candidates.append(z)

        if not candidates:
            return None
        if trade_direction == Direction.BULLISH:
            return min(candidates, key=lambda z: z.bottom)
        return max(candidates, key=lambda z: z.top)

    def _make_zone(
        self,
        *,
        kind: POIKind,
        direction: Direction,
        top: float,
        bottom: float,
        created_at: object,
    ) -> POIZone:
        self._seq += 1
        return POIZone(
            zone_id=f"{self._timeframe.value}_{kind.value}_{self._seq}",
            timeframe=self._timeframe,
            kind=kind,
            direction=direction,
            top=top,
            bottom=bottom,
            created_at=created_at,  # type: ignore[arg-type]
            status=POIStatus.FRESH,
        )
