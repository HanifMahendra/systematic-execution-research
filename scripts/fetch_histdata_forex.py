"""Fetch 5-year M1 Forex data (USDJPY & EURUSD, 2021-2026) from HistData.com and resample to 15M UTC.

Uses HistData.com's standard public ASCII M1 download form (no API key required),
converts HistData EST (UTC-5) timestamps to strict UTC, validates OHLC bounds,
deduplicates, resamples cleanly to 15M UTC, and verifies via `load_ohlcv`.
"""

from __future__ import annotations

import csv
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from stratum.feeds import load_ohlcv
from stratum.models import Timeframe

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_histdata"

_INPUT_RE = re.compile(
    r'<input[^>]*name=["\']([^"\']+)["\'][^>]*value=["\']([^"\']*)["\']',
    re.IGNORECASE,
)


def _download_histdata_zip(pair: str, year: int, month: int | None = None) -> bytes | None:
    """Download one HistData.com ASCII M1 ZIP archive (yearly or monthly for current year)."""
    pair_l = pair.lower()
    if month is None:
        page_url = (
            f"https://www.histdata.com/download-free-forex-historical-data/"
            f"?/ascii/1-minute-bar-quotes/{pair_l}/{year}"
        )
    else:
        page_url = (
            f"https://www.histdata.com/download-free-forex-historical-data/"
            f"?/ascii/1-minute-bar-quotes/{pair_l}/{year}/{month}"
        )

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    try:
        req = Request(page_url, headers=headers, method="GET")
        with urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except (HTTPError, URLError, TimeoutError):
        return None

    fields = dict(_INPUT_RE.findall(html))
    if "tk" not in fields or not fields["tk"]:
        return None

    post_data = urlencode(
        {
            "tk": fields["tk"],
            "date": fields.get("date", str(year)),
            "datemonth": fields.get("datemonth", f"{year}{month:02d}" if month else str(year)),
            "platform": fields.get("platform", "ASCII"),
            "timeframe": fields.get("timeframe", "M1"),
            "fxpair": fields.get("fxpair", pair.upper()),
        }
    ).encode("utf-8")

    post_headers = {
        **headers,
        "Referer": page_url,
        "Origin": "https://www.histdata.com",
        "Content-Type": "application/x-www-form-urlencoded",
    }
    try:
        post_req = Request("https://www.histdata.com/get.php", data=post_data, headers=post_headers)
        with urlopen(post_req, timeout=45) as resp:
            blob = resp.read()
    except (HTTPError, URLError, TimeoutError):
        return None

    # Verify it is a valid ZIP archive (PK header)
    if not blob.startswith(b"PK"):
        return None
    return blob


def _parse_and_resample_pair(pair: str, out_csv: Path) -> tuple[int, str, int]:
    """Download 2021-2026 HistData M1 ZIPs for `pair` and resample to strict 15M UTC CSV."""
    pair_u = pair.upper()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 2021-2025 yearly archives + 2026 monthly archives (Jan..Nov)
    targets: list[tuple[int, int | None]] = [(y, None) for y in range(2021, 2026)] + [
        (2026, m) for m in range(1, 12)
    ]

    buckets: dict[datetime, list[float]] = {}
    zips_ok = 0

    for year, month in targets:
        tag = f"{year}{month:02d}" if month else str(year)
        cache_zip = RAW_DIR / f"HISTDATA_{pair_u}_M1_{tag}.zip"
        blob: bytes | None = None
        if cache_zip.exists() and cache_zip.stat().st_size > 100:
            blob = cache_zip.read_bytes()
        else:
            blob = _download_histdata_zip(pair_u, year, month)
            if blob is not None:
                cache_zip.write_bytes(blob)
            time.sleep(0.2)

        if blob is None:
            continue

        zips_ok += 1
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            for cname in csv_names:
                with zf.open(cname) as fh:
                    text = io.TextIOWrapper(fh, encoding="utf-8", errors="ignore")
                    for line in text:
                        line = line.strip()
                        if not line or ";" not in line:
                            continue
                        parts = line.split(";")
                        if len(parts) < 5:
                            continue
                        try:
                            # HistData ASCII format: YYYYMMDD HHMMSS in EST (UTC-5)
                            raw_dt = datetime.strptime(parts[0], "%Y%m%d %H%M%S")
                            utc_dt = (raw_dt + timedelta(hours=5)).replace(tzinfo=UTC)
                            o = float(parts[1])
                            h = float(parts[2])
                            low = float(parts[3])
                            c = float(parts[4])
                            v = float(parts[5]) if len(parts) > 5 else 0.0
                        except ValueError:
                            continue

                        if min(o, h, low, c) <= 0.0:
                            continue
                        b_open = utc_dt.replace(
                            minute=(utc_dt.minute // 15) * 15, second=0, microsecond=0
                        )
                        if b_open not in buckets:
                            buckets[b_open] = [o, max(h, o, c), min(low, o, c), c, max(v, 0.0)]
                        else:
                            acc = buckets[b_open]
                            acc[1] = max(acc[1], h, o, c)
                            acc[2] = min(acc[2], low, o, c)
                            acc[3] = c
                            acc[4] += max(v, 0.0)

    if not buckets:
        raise RuntimeError(f"Failed to download any valid HistData archives for {pair_u}.")

    sorted_ts = sorted(buckets.keys())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for ts in sorted_ts:
            o, h, low, c, v = buckets[ts]
            w.writerow(
                [ts.isoformat(), f"{o:.5f}", f"{h:.5f}", f"{low:.5f}", f"{c:.5f}", f"{v:.2f}"]
            )

    candles = load_ohlcv(out_csv, symbol=pair_u, timeframe=Timeframe.M15)
    assert len(candles) == len(sorted_ts)
    date_range = (
        f"{candles[0].open_time_utc.strftime('%Y-%m-%d')} to "
        f"{candles[-1].close_time_utc.strftime('%Y-%m-%d')}"
    )
    return len(candles), date_range, zips_ok


def main() -> None:
    tasks = [
        ("USDJPY", DATA_DIR / "usdjpy_5y_15m.csv"),
        ("EURUSD", DATA_DIR / "eurusd_5y_15m.csv"),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [(pair, pool.submit(_parse_and_resample_pair, pair, path)) for pair, path in tasks]
        for pair, fut in futs:
            n_bars, dr, n_zips = fut.result()
            print(f"OK {pair}: {n_bars} 15M bars ({dr}) from {n_zips} HistData ZIP archives")


if __name__ == "__main__":
    main()
