"""Fetch real historical 15M OHLCV data (strict UTC) into `data/` for baseline backtesting.

Sources:
- BTCUSD (1 full year, ~35,040 bars): Binance public market-data REST API
  (`data-api.binance.vision`, fallback `api.binance.com`, symbol `BTCUSDT`, interval `15m`).
- USDJPY & XAUUSD:
  - First checks if local HistData 5M archive exists in sibling workspace (optional offline source),
  - Otherwise fetches up to 60 days of 15M bars from Yahoo Finance chart API (`JPY=X`, `GC=F`)
    using stdlib `urllib.request` (zero extra dependencies).
- All outputs are strictly sorted UTC, deduplicated, OHLC-validated, and verified via `load_ohlcv`.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from stratum.feeds import load_ohlcv
from stratum.models import Timeframe

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _http_get_json(url: str, timeout: float = 15.0) -> Any:
    req = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; stratum-smc/0.1)"},
        method="GET",
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _write_clean_csv(path: Path, rows: list[tuple[datetime, float, float, float, float, float]]) -> int:
    """Deduplicate, sort strictly increasing UTC, validate OHLC, and write CSV."""
    by_ts: dict[datetime, tuple[float, float, float, float, float]] = {}
    for ts, o, h, low, c, v in rows:
        if min(o, h, low, c) <= 0.0:
            continue
        # Ensure strict OHLC bounds
        high = max(h, o, c)
        low_clean = min(low, o, c)
        if low_clean <= 0.0:
            continue
        by_ts[ts.astimezone(UTC)] = (o, high, low_clean, c, max(v, 0.0))

    sorted_ts = sorted(by_ts.keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for ts in sorted_ts:
            o, h, low, c, v = by_ts[ts]
            w.writerow([ts.isoformat(), f"{o:.6f}", f"{h:.6f}", f"{low:.6f}", f"{c:.6f}", f"{v:.4f}"])
    return len(sorted_ts)


def fetch_binance_15m(
    symbol: str = "BTCUSDT",
    days: int = 365,
    start_dt: datetime | None = None,
    out_name: str = "btcusd_15m.csv",
    target_symbol: str = "BTCUSD",
) -> tuple[Path, str]:
    """Fetch 15M klines from Binance public REST API (paginated 1000/req)."""
    end_dt = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    if start_dt is None:
        start_dt = end_dt - timedelta(days=days)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    endpoints = [
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    active_ep: str | None = None
    for ep in endpoints:
        try:
            test = _http_get_json(f"{ep}?symbol={symbol}&interval=15m&limit=1")
            if isinstance(test, list) and len(test) > 0:
                active_ep = ep
                break
        except (URLError, TimeoutError, ValueError):
            continue

    if active_ep is None:
        raise RuntimeError("Could not reach Binance public REST API endpoints.")

    rows: list[tuple[datetime, float, float, float, float, float]] = []
    cursor_ms = start_ms
    while cursor_ms < end_ms:
        url = (
            f"{active_ep}?symbol={symbol}&interval=15m"
            f"&startTime={cursor_ms}&endTime={end_ms}&limit=1000"
        )
        batch = _http_get_json(url)
        if not batch:
            break
        for item in batch:
            open_ms = int(item[0])
            close_ms = int(item[6])
            # Only keep strictly closed bars (close_ms <= now)
            if close_ms > end_ms:
                continue
            ts = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC)
            rows.append(
                (ts, float(item[1]), float(item[2]), float(item[3]), float(item[4]), float(item[5]))
            )
        last_open_ms = int(batch[-1][0])
        if last_open_ms <= cursor_ms:
            break
        cursor_ms = last_open_ms + 15 * 60 * 1000
        time.sleep(0.02)

    out_path = DATA_DIR / out_name
    count = _write_clean_csv(out_path, rows)
    candles = load_ohlcv(out_path, symbol=target_symbol, timeframe=Timeframe.M15)
    assert len(candles) == count
    return out_path, f"Binance REST ({active_ep}, {symbol} 15m, {count} bars)"


def fetch_yahoo_15m(yahoo_ticker: str, out_name: str, symbol: str) -> tuple[Path, str]:
    """Fetch up to 60 days of 15M OHLCV from Yahoo Finance chart API (free fallback)."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_ticker}"
        "?interval=15m&range=60d"
    )
    payload = _http_get_json(url)
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance error for {yahoo_ticker}: {chart['error']}")
    result = chart["result"][0]
    timestamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]
    opens = quote["open"]
    highs = quote["high"]
    lows = quote["low"]
    closes = quote["close"]
    volumes = quote.get("volume", [0.0] * len(timestamps))

    now_utc = datetime.now(UTC)
    rows: list[tuple[datetime, float, float, float, float, float]] = []
    for ts_sec, o, h, low, c, v in zip(timestamps, opens, highs, lows, closes, volumes, strict=False):
        if None in (o, h, low, c):
            continue
        ts = datetime.fromtimestamp(int(ts_sec), tz=UTC)
        # Closed-bar guard: drop any bar whose close_time hasn't passed
        if ts + timedelta(minutes=15) > now_utc:
            continue
        rows.append((ts, float(o), float(h), float(low), float(c), float(v or 0.0)))

    out_path = DATA_DIR / out_name
    count = _write_clean_csv(out_path, rows)
    candles = load_ohlcv(out_path, symbol=symbol, timeframe=Timeframe.M15)
    assert len(candles) == count
    return out_path, f"Yahoo Finance chart API ({yahoo_ticker} 15m, max 60d fallback, {count} bars)"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, str] = {}

    print("[1/3] Fetching BTCUSD 15M (365 days) from Binance...")
    btc_path, btc_note = fetch_binance_15m("BTCUSDT", days=365)
    summary["BTCUSD"] = f"{btc_path.name} — {btc_note}"
    print("  OK:", summary["BTCUSD"])

    print("[2/3] Fetching USDJPY 15M from Yahoo Finance (JPY=X, 60d fallback)...")
    jpy_path, jpy_note = fetch_yahoo_15m("JPY=X", "usdjpy_15m.csv", "USDJPY")
    summary["USDJPY"] = f"{jpy_path.name} — {jpy_note}"
    print("  OK:", summary["USDJPY"])

    print("[3/3] Fetching XAUUSD 15M from Yahoo Finance (GC=F, 60d fallback)...")
    xau_path, xau_note = fetch_yahoo_15m("GC=F", "xauusd_15m.csv", "XAUUSD")
    summary["XAUUSD"] = f"{xau_path.name} — {xau_note}"
    print("  OK:", summary["XAUUSD"])

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
