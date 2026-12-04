"""Live closed-bar Binance REST poller for zero-risk Forward OOS scanning & dry-run."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from stratum.models.market import Candle, Timeframe

HttpGetJsonFn = Callable[[str, float], Any]

_TF_TO_BINANCE: dict[Timeframe, str] = {
    Timeframe.M5: "5m",
    Timeframe.M15: "15m",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
}

_BINANCE_ENDPOINTS = (
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
)


def _default_http_get_json(url: str, timeout: float) -> Any:
    req = Request(
        url,
        headers={"User-Agent": "stratum-smc/0.1"},
        method="GET",
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_binance_kline(
    raw: Sequence[Any],
    *,
    symbol: str,
    timeframe: Timeframe,
    now_utc: datetime | None = None,
) -> Candle | None:
    """Parse one Binance kline array into a closed `Candle`, or return None if still forming.

    Strict closed-bar guard: any bar whose `close_time > now_utc` is dropped.
    """
    ref_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    open_ms = int(raw[0])
    open_time = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC)
    close_time = open_time + timedelta(minutes=timeframe.minutes)

    if close_time > ref_now:
        return None

    o = float(raw[1])
    h = float(raw[2])
    low = float(raw[3])
    c = float(raw[4])
    vol = float(raw[5])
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


class BinanceLiveFeed:
    """Public Binance REST poller (no API key required) emitting strictly closed bars."""

    def __init__(
        self,
        *,
        symbol: str = "BTCUSD",
        binance_symbol: str = "BTCUSDT",
        timeframe: Timeframe = Timeframe.M15,
        timeout_seconds: float = 10.0,
        http_get_json: HttpGetJsonFn | None = None,
    ) -> None:
        self._symbol = symbol.upper()
        self._binance_symbol = binance_symbol.upper()
        self._timeframe = timeframe
        self._interval = _TF_TO_BINANCE[timeframe]
        self._timeout = timeout_seconds
        self._http_get: HttpGetJsonFn = http_get_json or _default_http_get_json
        self._last_close_utc: datetime | None = None

    def fetch_closed_bars(
        self,
        *,
        limit: int = 250,
        now_utc: datetime | None = None,
    ) -> list[Candle]:
        """Fetch up to `limit` latest strictly closed bars in chronological UTC order."""
        last_err: Exception | None = None
        payload: Any = None
        for ep in _BINANCE_ENDPOINTS:
            url = (
                f"{ep}?symbol={self._binance_symbol}"
                f"&interval={self._interval}&limit={min(max(limit, 2), 1000)}"
            )
            try:
                payload = self._http_get(url, self._timeout)
                if isinstance(payload, list):
                    break
            except (URLError, TimeoutError, ValueError) as exc:
                last_err = exc
                continue

        if not isinstance(payload, list):
            raise RuntimeError(f"Failed to fetch Binance klines: {last_err}")

        candles: list[Candle] = []
        for item in payload:
            bar = parse_binance_kline(
                item,
                symbol=self._symbol,
                timeframe=self._timeframe,
                now_utc=now_utc,
            )
            if bar is not None:
                candles.append(bar)

        candles.sort(key=lambda b: b.open_time_utc)
        if candles:
            self._last_close_utc = candles[-1].close_time_utc
        return candles

    def poll_new_closed_bars(
        self,
        *,
        limit: int = 10,
        now_utc: datetime | None = None,
    ) -> list[Candle]:
        """Return only newly closed bars strictly newer than the last seen bar."""
        prev = self._last_close_utc
        fetched = self.fetch_closed_bars(limit=limit, now_utc=now_utc)
        if prev is None:
            return fetched
        return [b for b in fetched if b.close_time_utc > prev]
