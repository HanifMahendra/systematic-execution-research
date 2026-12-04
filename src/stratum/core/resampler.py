"""Strict closed-bar Multi-Timeframe (MTF) resampler with zero lookahead bias.

Higher-timeframe (1H / 4H) candles are aligned to a configurable session anchor
(default: 17:00 America/New_York, matching TradingView forex/metals grids) and
are NEVER exposed while still forming. An HTF bar is emitted only once its
bucket `close_time` has been reached or passed by closed LTF bars.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from stratum.models.market import Candle, Timeframe


@dataclass(slots=True)
class _BucketAccumulator:
    symbol: str
    timeframe: Timeframe
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    spread: float

    def update(self, bar: Candle) -> None:
        if bar.high > self.high:
            self.high = bar.high
        if bar.low < self.low:
            self.low = bar.low
        self.close = bar.close
        self.volume += bar.volume
        self.spread = bar.spread

    def finalize(self) -> Candle:
        return Candle(
            symbol=self.symbol,
            timeframe=self.timeframe,
            open_time=self.open_time,
            close_time=self.close_time,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            spread=self.spread,
        )


def compute_bucket_bounds(
    bar_open_utc: datetime,
    target_tf: Timeframe,
    anchor_tz_name: str = "America/New_York",
    anchor_hour: int = 17,
) -> tuple[datetime, datetime]:
    """Compute UTC `(bucket_open, bucket_close)` aligned to `anchor_hour` in `anchor_tz_name`."""
    tz = ZoneInfo(anchor_tz_name)
    local_dt = bar_open_utc.astimezone(tz)

    session_start_local = local_dt.replace(hour=anchor_hour, minute=0, second=0, microsecond=0)
    if local_dt < session_start_local:
        session_start_local -= timedelta(days=1)

    session_start_utc = session_start_local.astimezone(UTC)
    elapsed_minutes = int((bar_open_utc.astimezone(UTC) - session_start_utc).total_seconds() // 60)
    bucket_index = elapsed_minutes // target_tf.minutes

    bucket_open_utc = session_start_utc + timedelta(minutes=bucket_index * target_tf.minutes)
    bucket_close_utc = bucket_open_utc + timedelta(minutes=target_tf.minutes)
    return bucket_open_utc, bucket_close_utc


class ClosedBarResampler:
    """Aggregates closed LTF bars into closed HTF bars with strict zero lookahead."""

    def __init__(
        self,
        target_tf: Timeframe,
        anchor_tz: str = "America/New_York",
        anchor_hour: int = 17,
    ) -> None:
        self._target_tf = target_tf
        self._anchor_tz = anchor_tz
        self._anchor_hour = anchor_hour
        self._current: _BucketAccumulator | None = None
        self._last_ltf_close: datetime | None = None

    @property
    def target_timeframe(self) -> Timeframe:
        return self._target_tf

    def update(self, bar: Candle) -> Candle | None:
        """Ingest one closed LTF candle.

        Returns a closed HTF `Candle` if and only if an HTF bucket has finished
        at or before `bar.close_time`. In-progress HTF state is never returned.
        """
        if bar.timeframe.minutes >= self._target_tf.minutes:
            raise ValueError(
                f"Input timeframe {bar.timeframe} must be strictly smaller than "
                f"target {self._target_tf}."
            )

        bar_open = bar.open_time_utc
        bar_close = bar.close_time_utc

        if self._last_ltf_close is not None and bar_open < self._last_ltf_close:
            raise ValueError("Resampler bars must be fed in non-overlapping chronological order.")
        self._last_ltf_close = bar_close

        bucket_open, bucket_close = compute_bucket_bounds(
            bar_open,
            self._target_tf,
            anchor_tz_name=self._anchor_tz,
            anchor_hour=self._anchor_hour,
        )

        emitted: Candle | None = None

        # If a new bucket started before the previous one saw its exact closing bar (gap),
        # finalize the previous bucket now (its close_time <= bar_open < bar_close).
        if self._current is not None and bucket_open >= self._current.close_time:
            emitted = self._current.finalize()
            self._current = None

        if self._current is None:
            self._current = _BucketAccumulator(
                symbol=bar.symbol,
                timeframe=self._target_tf,
                open_time=bucket_open,
                close_time=bucket_close,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                spread=bar.spread,
            )
        else:
            self._current.update(bar)

        # Strict closed-bar trigger: emit immediately when this bar completes the HTF bucket.
        if bar_close >= self._current.close_time:
            completed = self._current.finalize()
            self._current = None
            return completed

        return emitted


class MTFResampler:
    """Coordinates simultaneous closed-bar resampling from Minor TF to Context & Major TFs."""

    def __init__(
        self,
        *,
        minor_tf: Timeframe,
        context_tf: Timeframe,
        major_tf: Timeframe,
        anchor_tz: str = "America/New_York",
        anchor_hour: int = 17,
    ) -> None:
        self._minor_tf = minor_tf
        self._context_tf = context_tf
        self._major_tf = major_tf
        self._context_resampler = ClosedBarResampler(context_tf, anchor_tz, anchor_hour)
        self._major_resampler = (
            ClosedBarResampler(major_tf, anchor_tz, anchor_hour) if major_tf != context_tf else None
        )

    def on_minor_bar(self, bar: Candle) -> dict[Timeframe, Candle]:
        """Feed one closed minor-TF bar; returns newly closed HTF candles keyed by Timeframe."""
        if bar.timeframe != self._minor_tf:
            raise ValueError(f"Expected {self._minor_tf} bar, got {bar.timeframe}.")

        closed: dict[Timeframe, Candle] = {}
        ctx_bar = self._context_resampler.update(bar)
        if ctx_bar is not None:
            closed[self._context_tf] = ctx_bar
            if self._major_resampler is None:
                closed[self._major_tf] = ctx_bar

        if self._major_resampler is not None:
            maj_bar = self._major_resampler.update(bar)
            if maj_bar is not None:
                closed[self._major_tf] = maj_bar

        return closed
