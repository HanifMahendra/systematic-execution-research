"""Lazy OS-safe MetaTrader 5 live closed-bar poller (1H / 4H) for Forward Demo execution.

Importing this module never imports `MetaTrader5` at module load time, so Linux CI
and backtests remain 100% unaffected. Enforces strict UTC closed-bar filtering and
transient disconnect retry with logging.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from stratum.models.market import Candle, Timeframe

logger = logging.getLogger(__name__)

RatesFetcherFn = Callable[[str, Timeframe, int], Sequence[Any]]


class MT5FeedUnavailableError(RuntimeError):
    """Raised when MetaTrader5 package is missing or terminal fails to return rates."""


def seconds_until_next_hour_boundary(
    now_utc: datetime | None = None,
    *,
    buffer_seconds: int = 5,
) -> float:
    """Return seconds until next `xx:00:<buffer_seconds> UTC` closed-1H bar boundary."""
    ref = (now_utc or datetime.now(UTC)).astimezone(UTC)
    next_hour = ref.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    target = next_hour + timedelta(seconds=buffer_seconds)
    return max(1.0, (target - ref).total_seconds())


def _get_field(row: Any, name: str, fallback_idx: int) -> Any:
    if isinstance(row, Mapping):
        return row[name]
    try:
        return row[name]
    except (KeyError, TypeError, IndexError):
        return row[fallback_idx]


def parse_mt5_rate(
    raw: Any,
    *,
    symbol: str,
    timeframe: Timeframe,
    now_utc: datetime | None = None,
) -> Candle | None:
    """Parse one MT5 rate bar into a strictly closed UTC `Candle`, or None if still forming."""
    ref_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    open_epoch = int(_get_field(raw, "time", 0))
    open_time = datetime.fromtimestamp(open_epoch, tz=UTC)
    close_time = open_time + timedelta(minutes=timeframe.minutes)

    # Strict closed-bar guard (zero lookahead)
    if close_time > ref_now:
        return None

    o = float(_get_field(raw, "open", 1))
    h = float(_get_field(raw, "high", 2))
    low = float(_get_field(raw, "low", 3))
    c = float(_get_field(raw, "close", 4))
    try:
        vol = float(_get_field(raw, "tick_volume", 5))
    except (KeyError, TypeError, IndexError):
        vol = 0.0

    if min(o, h, low, c) <= 0.0:
        return None

    return Candle(
        symbol=symbol.upper(),
        timeframe=timeframe,
        open_time=open_time,
        close_time=close_time,
        open=o,
        high=max(h, o, c),
        low=min(low, o, c),
        close=c,
        volume=max(vol, 0.0),
    )


class MT5LiveFeed:
    """Closed-bar poller for local MetaTrader 5 terminal with retry and zero lookahead."""

    def __init__(
        self,
        *,
        symbol: str,
        timeframe: Timeframe = Timeframe.H1,
        max_retries: int = 3,
        retry_delay_seconds: float = 2.0,
        rates_fetcher: RatesFetcherFn | None = None,
    ) -> None:
        self._symbol = symbol.upper()
        self._timeframe = timeframe
        self._max_retries = max(1, max_retries)
        self._retry_delay = max(0.0, retry_delay_seconds)
        self._rates_fetcher = rates_fetcher or self._default_mt5_fetcher
        self._last_close_utc: datetime | None = None

    @staticmethod
    def _import_mt5() -> Any:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MT5FeedUnavailableError(
                "MetaTrader5 package is not installed. Install with `pip install -e .[mt5]` "
                "on Windows with MT5 terminal running."
            ) from exc
        return mt5

    @classmethod
    def _default_mt5_fetcher(cls, symbol: str, timeframe: Timeframe, limit: int) -> Sequence[Any]:
        mt5 = cls._import_mt5()
        tf_map = {
            Timeframe.M5: mt5.TIMEFRAME_M5,
            Timeframe.M15: mt5.TIMEFRAME_M15,
            Timeframe.H1: mt5.TIMEFRAME_H1,
            Timeframe.H4: mt5.TIMEFRAME_H4,
        }
        mt5_tf = tf_map[timeframe]
        # Start at shift=1 (latest completed bar), never shift=0 (forming bar)
        rates = mt5.copy_rates_from_pos(symbol.upper(), mt5_tf, 1, limit)
        if rates is None:
            raise MT5FeedUnavailableError(
                f"MT5 copy_rates_from_pos({symbol!r}, {timeframe.value}) returned None: "
                f"{mt5.last_error()}"
            )
        return list(rates)

    def fetch_closed_bars(
        self,
        *,
        limit: int = 250,
        now_utc: datetime | None = None,
    ) -> list[Candle]:
        """Fetch latest strictly closed UTC bars with transient disconnect retry."""
        last_exc: Exception | None = None
        raw_rates: Sequence[Any] | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                raw_rates = self._rates_fetcher(self._symbol, self._timeframe, limit)
                break
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "MT5LiveFeed fetch failed (attempt %d/%d) for %s %s: %s",
                    attempt,
                    self._max_retries,
                    self._symbol,
                    self._timeframe.value,
                    exc,
                )
                if attempt < self._max_retries and self._retry_delay > 0.0:
                    time.sleep(self._retry_delay)

        if raw_rates is None:
            raise MT5FeedUnavailableError(
                f"MT5LiveFeed failed after {self._max_retries} retries: {last_exc}"
            )

        by_open: dict[datetime, Candle] = {}
        for row in raw_rates:
            bar = parse_mt5_rate(
                row,
                symbol=self._symbol,
                timeframe=self._timeframe,
                now_utc=now_utc,
            )
            if bar is not None:
                by_open[bar.open_time_utc] = bar

        candles = [by_open[k] for k in sorted(by_open.keys())]
        if candles:
            self._last_close_utc = candles[-1].close_time_utc
        return candles

    def poll_new_closed_bars(
        self,
        *,
        limit: int = 10,
        now_utc: datetime | None = None,
    ) -> list[Candle]:
        """Return only newly closed bars strictly newer than the last processed bar."""
        prev = self._last_close_utc
        fetched = self.fetch_closed_bars(limit=limit, now_utc=now_utc)
        if prev is None:
            return fetched
        return [b for b in fetched if b.close_time_utc > prev]
