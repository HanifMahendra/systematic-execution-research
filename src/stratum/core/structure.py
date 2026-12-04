"""Deterministic market structure detector (Swings, BOS, HL/LH shift rule, 1-wave lookback)."""

from __future__ import annotations

from collections import deque
from datetime import datetime

from stratum.models.market import Candle, Timeframe
from stratum.models.smc import Direction, StructureState, StructureWave, SwingPoint, SwingType


class SwingDetector:
    """Causal fractal swing detector.

    A swing at index `i` is only emitted once `lookback` bars to its right have
    closed (`confirmed_at = right_bar.close_time`).
    """

    def __init__(self, timeframe: Timeframe, lookback: int = 1, eps: float = 1e-6) -> None:
        if lookback < 1:
            raise ValueError("lookback must be >= 1.")
        self._timeframe = timeframe
        self._lookback = lookback
        self._eps = eps
        self._window: deque[Candle] = deque(maxlen=2 * lookback + 1)

    def update(self, candle: Candle) -> list[SwingPoint]:
        """Ingest one closed candle and return any newly confirmed SwingPoints."""
        self._window.append(candle)
        if len(self._window) < 2 * self._lookback + 1:
            return []

        mid_idx = self._lookback
        mid = self._window[mid_idx]
        neighbors = [self._window[i] for i in range(len(self._window)) if i != mid_idx]

        swings: list[SwingPoint] = []
        if all(mid.high > nb.high + self._eps for nb in neighbors):
            swings.append(
                SwingPoint(
                    timeframe=self._timeframe,
                    swing_type=SwingType.HIGH,
                    price=mid.high,
                    anchor_time=mid.open_time_utc,
                    confirmed_at=candle.close_time_utc,
                )
            )
        if all(mid.low < nb.low - self._eps for nb in neighbors):
            swings.append(
                SwingPoint(
                    timeframe=self._timeframe,
                    swing_type=SwingType.LOW,
                    price=mid.low,
                    anchor_time=mid.open_time_utc,
                    confirmed_at=candle.close_time_utc,
                )
            )
        return swings


class MajorStructureTracker:
    """Tracks Major timeframe (4H) bias and the single active impulsive wave.

    HL/LH Shift Rule:
    - In a BULLISH trend, a correction low only becomes the new confirmed HL
      after a candle BODY closes above the previous HH (`BOS`).
    - In a BEARISH trend, a correction high only becomes the new confirmed LH
      after a candle BODY closes below the previous LL (`BOS`).
    - Only the latest active wave (`StructureWave`) is kept in scope.
    """

    def __init__(self, timeframe: Timeframe, lookback: int = 1, eps: float = 1e-6) -> None:
        self._timeframe = timeframe
        self._eps = eps
        self._swing_detector = SwingDetector(timeframe, lookback=lookback, eps=eps)

        self._bias: Direction = Direction.NEUTRAL
        self._active_wave: StructureWave | None = None
        self._last_swing_high: SwingPoint | None = None
        self._last_swing_low: SwingPoint | None = None

        # Candidate pullback extreme waiting for a body-close BOS to become new HL / LH
        self._pullback_extreme: float | None = None
        self._pullback_time: datetime | None = None

        # Running extreme of the current impulsive leg before any pullback
        self._leg_extreme: float | None = None
        self._leg_extreme_time: datetime | None = None

    @property
    def state(self) -> StructureState:
        return StructureState(
            timeframe=self._timeframe,
            bias=self._bias,
            active_wave=self._active_wave,
            last_swing_high=self._last_swing_high,
            last_swing_low=self._last_swing_low,
            pending_pullback_extreme=self._pullback_extreme,
        )

    def update(self, candle: Candle) -> StructureState:
        """Process one closed Major-timeframe candle and return updated StructureState."""
        if candle.timeframe != self._timeframe:
            raise ValueError(f"Expected {self._timeframe} bar, got {candle.timeframe}.")

        # 1. Evaluate structural breaks against existing confirmed levels BEFORE updating swings
        if self._bias == Direction.NEUTRAL:
            self._handle_neutral(candle)
        elif self._bias == Direction.BULLISH:
            self._handle_bullish(candle)
        elif self._bias == Direction.BEARISH:
            self._handle_bearish(candle)

        # 2. Update confirmed fractal swings
        for sp in self._swing_detector.update(candle):
            if sp.swing_type == SwingType.HIGH:
                self._last_swing_high = sp
            else:
                self._last_swing_low = sp

        return self.state

    def _handle_neutral(self, candle: Candle) -> None:
        if (
            self._last_swing_high is not None
            and self._last_swing_low is not None
            and candle.close > self._last_swing_high.price + self._eps
        ):
            self._bias = Direction.BULLISH
            hh = max(candle.high, self._last_swing_high.price)
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BULLISH,
                wave_origin=self._last_swing_low.price,
                wave_extreme=hh,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=self._last_swing_low.anchor_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = candle.low
            self._pullback_time = candle.open_time_utc
            self._leg_extreme = hh
            self._leg_extreme_time = candle.open_time_utc
        elif (
            self._last_swing_high is not None
            and self._last_swing_low is not None
            and candle.close < self._last_swing_low.price - self._eps
        ):
            self._bias = Direction.BEARISH
            ll = min(candle.low, self._last_swing_low.price)
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BEARISH,
                wave_origin=self._last_swing_high.price,
                wave_extreme=ll,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=self._last_swing_high.anchor_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = None
            self._pullback_time = None
            self._leg_extreme = ll
            self._leg_extreme_time = candle.open_time_utc

    def _handle_bullish(self, candle: Candle) -> None:
        assert self._active_wave is not None
        wave = self._active_wave

        # CHoCH / Bearish reversal: body closes below confirmed HL
        if candle.close < wave.wave_origin - self._eps:
            new_lh = self._leg_extreme if self._leg_extreme is not None else wave.wave_extreme
            new_lh_time = (
                self._leg_extreme_time if self._leg_extreme_time is not None else wave.extreme_time
            )
            self._bias = Direction.BEARISH
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BEARISH,
                wave_origin=new_lh,
                wave_extreme=candle.low,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=new_lh_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = None
            self._pullback_time = None
            self._leg_extreme = candle.low
            self._leg_extreme_time = candle.open_time_utc
            return

        # Bullish BOS: body closes above previous HH -> shift HL to deepest pullback low!
        if candle.close > wave.wave_extreme + self._eps:
            new_hl = (
                self._pullback_extreme
                if self._pullback_extreme is not None and self._pullback_extreme > wave.wave_origin
                else wave.wave_origin
            )
            new_hl_time = (
                self._pullback_time
                if self._pullback_time is not None and new_hl != wave.wave_origin
                else wave.origin_time
            )
            new_hh = max(candle.high, wave.wave_extreme)
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BULLISH,
                wave_origin=new_hl,
                wave_extreme=new_hh,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=new_hl_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = candle.low
            self._pullback_time = candle.open_time_utc
            self._leg_extreme = new_hh
            self._leg_extreme_time = candle.open_time_utc
            return

        # Still inside active wave: track highest high (wick expansion) and deepest pullback low
        if candle.high > wave.wave_extreme + self._eps:
            self._active_wave = StructureWave(
                timeframe=wave.timeframe,
                bias=wave.bias,
                wave_origin=wave.wave_origin,
                wave_extreme=candle.high,
                bos_confirmed_at=wave.bos_confirmed_at,
                origin_time=wave.origin_time,
                extreme_time=candle.open_time_utc,
            )
            self._leg_extreme = candle.high
            self._leg_extreme_time = candle.open_time_utc
            # Reset pullback candidate so only lows formed after this new peak count
            self._pullback_extreme = None
            self._pullback_time = None
        elif self._pullback_extreme is None or candle.low < self._pullback_extreme - self._eps:
            self._pullback_extreme = candle.low
            self._pullback_time = candle.open_time_utc

    def _handle_bearish(self, candle: Candle) -> None:
        assert self._active_wave is not None
        wave = self._active_wave

        # CHoCH / Bullish reversal: body closes above confirmed LH
        if candle.close > wave.wave_origin + self._eps:
            new_hl = self._leg_extreme if self._leg_extreme is not None else wave.wave_extreme
            new_hl_time = (
                self._leg_extreme_time if self._leg_extreme_time is not None else wave.extreme_time
            )
            self._bias = Direction.BULLISH
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BULLISH,
                wave_origin=new_hl,
                wave_extreme=candle.high,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=new_hl_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = candle.low
            self._pullback_time = candle.open_time_utc
            self._leg_extreme = candle.high
            self._leg_extreme_time = candle.open_time_utc
            return

        # Bearish BOS: body closes below previous LL -> shift LH to highest pullback high!
        if candle.close < wave.wave_extreme - self._eps:
            new_lh = (
                self._pullback_extreme
                if self._pullback_extreme is not None and self._pullback_extreme < wave.wave_origin
                else wave.wave_origin
            )
            new_lh_time = (
                self._pullback_time
                if self._pullback_time is not None and new_lh != wave.wave_origin
                else wave.origin_time
            )
            new_ll = min(candle.low, wave.wave_extreme)
            self._active_wave = StructureWave(
                timeframe=self._timeframe,
                bias=Direction.BEARISH,
                wave_origin=new_lh,
                wave_extreme=new_ll,
                bos_confirmed_at=candle.close_time_utc,
                origin_time=new_lh_time,
                extreme_time=candle.open_time_utc,
            )
            self._pullback_extreme = None
            self._pullback_time = None
            self._leg_extreme = new_ll
            self._leg_extreme_time = candle.open_time_utc
            return

        # Still inside active bearish wave
        if candle.low < wave.wave_extreme - self._eps:
            self._active_wave = StructureWave(
                timeframe=wave.timeframe,
                bias=wave.bias,
                wave_origin=wave.wave_origin,
                wave_extreme=candle.low,
                bos_confirmed_at=wave.bos_confirmed_at,
                origin_time=wave.origin_time,
                extreme_time=candle.open_time_utc,
            )
            self._leg_extreme = candle.low
            self._leg_extreme_time = candle.open_time_utc
            self._pullback_extreme = None
            self._pullback_time = None
        elif self._pullback_extreme is None or candle.high > self._pullback_extreme + self._eps:
            self._pullback_extreme = None
            self._pullback_time = None
