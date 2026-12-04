"""Minor-timeframe entry trigger detector: Liquidity Sweep, CISD, and MSS."""

from __future__ import annotations

from dataclasses import dataclass

from stratum.core.structure import SwingDetector
from stratum.models.market import Candle, Timeframe
from stratum.models.smc import (
    ConfirmationEvent,
    ConfirmationKind,
    Direction,
    SweepEvent,
    SwingPoint,
    SwingType,
)


@dataclass(slots=True)
class _ActiveRun:
    direction: Direction
    first_open: float


class MinorTriggerDetector:
    """Detects Liquidity Sweeps, CISD (aggressive), and MSS (conservative) on 15M/5M."""

    def __init__(
        self,
        timeframe: Timeframe,
        swing_lookback: int = 1,
        eps: float = 1e-6,
    ) -> None:
        self._timeframe = timeframe
        self._eps = eps
        self._swing_detector = SwingDetector(timeframe, lookback=swing_lookback, eps=eps)

        self._unswept_lows: list[SwingPoint] = []
        self._unswept_highs: list[SwingPoint] = []
        self._last_swing_high: SwingPoint | None = None
        self._last_swing_low: SwingPoint | None = None

        # Consecutive opposite-candle runs for CISD reference
        self._current_run: _ActiveRun | None = None
        self._last_bearish_run_open: float | None = None
        self._last_bullish_run_open: float | None = None

        # Active post-sweep confirmation watch
        self._active_sweep: SweepEvent | None = None
        self._cisd_reference_open: float | None = None
        self._mss_reference_level: float | None = None
        self._cisd_emitted: bool = False
        self._mss_emitted: bool = False

    @property
    def active_sweep(self) -> SweepEvent | None:
        return self._active_sweep

    def reset_sweep(self) -> None:
        """Clear active post-sweep state (e.g. after signal emission or bias invalidation)."""
        self._active_sweep = None
        self._cisd_reference_open = None
        self._mss_reference_level = None
        self._cisd_emitted = False
        self._mss_emitted = False

    def update(
        self,
        bar: Candle,
        expected_direction: Direction | None = None,
    ) -> tuple[SweepEvent | None, list[ConfirmationEvent]]:
        """Process one closed minor-TF candle.

        Returns `(new_sweep, new_confirmations)` causally confirmed at `bar.close_time`.
        """
        if bar.timeframe != self._timeframe:
            raise ValueError(f"Expected {self._timeframe} bar, got {bar.timeframe}.")

        # Track consecutive bearish/bullish runs BEFORE updating post-sweep checks
        self._update_candle_runs(bar)

        # 1. Check Liquidity Sweep against confirmed unswept swings
        new_sweep = self._detect_sweep(bar, expected_direction)
        if new_sweep is not None:
            self._active_sweep = new_sweep
            self._cisd_emitted = False
            self._mss_emitted = False
            if new_sweep.direction == Direction.BULLISH:
                self._cisd_reference_open = self._last_bearish_run_open
                self._mss_reference_level = (
                    self._last_swing_high.price if self._last_swing_high is not None else None
                )
            else:
                self._cisd_reference_open = self._last_bullish_run_open
                self._mss_reference_level = (
                    self._last_swing_low.price if self._last_swing_low is not None else None
                )

        # 2. Check post-sweep invalidation or CISD / MSS confirmation
        confirmations: list[ConfirmationEvent] = []
        if self._active_sweep is not None:
            sweep = self._active_sweep
            # Invalidation: body closes beyond the sweep extreme
            if (
                sweep.direction == Direction.BULLISH and bar.close < sweep.sweep_extreme - self._eps
            ) or (
                sweep.direction == Direction.BEARISH and bar.close > sweep.sweep_extreme + self._eps
            ):
                self.reset_sweep()
            else:
                # Allow confirmation on the sweep candle itself or any subsequent candle
                if sweep.direction == Direction.BULLISH:
                    if (
                        not self._cisd_emitted
                        and self._cisd_reference_open is not None
                        and bar.close > self._cisd_reference_open + self._eps
                    ):
                        self._cisd_emitted = True
                        confirmations.append(
                            ConfirmationEvent(
                                timeframe=self._timeframe,
                                kind=ConfirmationKind.CISD,
                                direction=Direction.BULLISH,
                                broken_level=self._cisd_reference_open,
                                confirmed_at=bar.close_time_utc,
                                trigger_close=bar.close,
                            )
                        )
                    mss_lvl = (
                        self._last_swing_high.price
                        if self._last_swing_high is not None
                        else self._mss_reference_level
                    )
                    if (
                        not self._mss_emitted
                        and mss_lvl is not None
                        and bar.close > mss_lvl + self._eps
                    ):
                        self._mss_emitted = True
                        confirmations.append(
                            ConfirmationEvent(
                                timeframe=self._timeframe,
                                kind=ConfirmationKind.MSS,
                                direction=Direction.BULLISH,
                                broken_level=mss_lvl,
                                confirmed_at=bar.close_time_utc,
                                trigger_close=bar.close,
                            )
                        )
                else:
                    if (
                        not self._cisd_emitted
                        and self._cisd_reference_open is not None
                        and bar.close < self._cisd_reference_open - self._eps
                    ):
                        self._cisd_emitted = True
                        confirmations.append(
                            ConfirmationEvent(
                                timeframe=self._timeframe,
                                kind=ConfirmationKind.CISD,
                                direction=Direction.BEARISH,
                                broken_level=self._cisd_reference_open,
                                confirmed_at=bar.close_time_utc,
                                trigger_close=bar.close,
                            )
                        )
                    mss_lvl = (
                        self._last_swing_low.price
                        if self._last_swing_low is not None
                        else self._mss_reference_level
                    )
                    if (
                        not self._mss_emitted
                        and mss_lvl is not None
                        and bar.close < mss_lvl - self._eps
                    ):
                        self._mss_emitted = True
                        confirmations.append(
                            ConfirmationEvent(
                                timeframe=self._timeframe,
                                kind=ConfirmationKind.MSS,
                                direction=Direction.BEARISH,
                                broken_level=mss_lvl,
                                confirmed_at=bar.close_time_utc,
                                trigger_close=bar.close,
                            )
                        )

        # 3. Update confirmed swings at the end of bar processing (strictly causal)
        for sp in self._swing_detector.update(bar):
            if sp.swing_type == SwingType.HIGH:
                self._last_swing_high = sp
                self._unswept_highs.append(sp)
            else:
                self._last_swing_low = sp
                self._unswept_lows.append(sp)

        return new_sweep, confirmations

    def _update_candle_runs(self, bar: Candle) -> None:
        if bar.close - bar.open > self._eps:
            bar_dir = Direction.BULLISH
        elif bar.open - bar.close > self._eps:
            bar_dir = Direction.BEARISH
        else:
            # Doji breaks the current run
            self._current_run = None
            return

        if self._current_run is None or self._current_run.direction != bar_dir:
            self._current_run = _ActiveRun(direction=bar_dir, first_open=bar.open)

        if bar_dir == Direction.BEARISH:
            self._last_bearish_run_open = self._current_run.first_open
        else:
            self._last_bullish_run_open = self._current_run.first_open

    def _detect_sweep(
        self,
        bar: Candle,
        expected_direction: Direction | None,
    ) -> SweepEvent | None:
        # Consume any swing lows traded through by this bar
        swept_lows: list[SwingPoint] = []
        remaining_lows: list[SwingPoint] = []
        for sp in self._unswept_lows:
            if bar.low < sp.price - self._eps:
                swept_lows.append(sp)
            else:
                remaining_lows.append(sp)
        self._unswept_lows = remaining_lows

        # Consume any swing highs traded through by this bar
        swept_highs: list[SwingPoint] = []
        remaining_highs: list[SwingPoint] = []
        for sp in self._unswept_highs:
            if bar.high > sp.price + self._eps:
                swept_highs.append(sp)
            else:
                remaining_highs.append(sp)
        self._unswept_highs = remaining_highs

        # Bullish Liquidity Sweep: wick below swingLow AND body closes back above swingLow
        if expected_direction in (None, Direction.BULLISH) and swept_lows:
            nearest_low = max(swept_lows, key=lambda s: s.price)
            if bar.close > nearest_low.price + self._eps:
                return SweepEvent(
                    timeframe=self._timeframe,
                    direction=Direction.BULLISH,
                    swept_level=nearest_low.price,
                    sweep_extreme=bar.low,
                    candle_close_time=bar.close_time_utc,
                )

        # Bearish Liquidity Sweep: wick above swingHigh AND body closes back below swingHigh
        if expected_direction in (None, Direction.BEARISH) and swept_highs:
            nearest_high = min(swept_highs, key=lambda s: s.price)
            if bar.close < nearest_high.price - self._eps:
                return SweepEvent(
                    timeframe=self._timeframe,
                    direction=Direction.BEARISH,
                    swept_level=nearest_high.price,
                    sweep_extreme=bar.high,
                    candle_close_time=bar.close_time_utc,
                )

        return None
