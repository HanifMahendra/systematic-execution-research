"""Zero-lookahead OHLCV data loader supporting CSV (stdlib) and Parquet (optional pyarrow)."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from stratum.models.market import Candle, Timeframe


def _parse_timestamp(raw: Any, source_tz: ZoneInfo, timestamp_format: str | None) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    else:
        text = str(raw).strip()
        if not text:
            raise ValueError("Encountered empty timestamp value.")
        if timestamp_format is not None:
            dt = datetime.strptime(text, timestamp_format)
        else:
            # Handle trailing 'Z' cleanly in Python 3.12+
            dt = datetime.fromisoformat(text)

    if dt.tzinfo is None:
        return dt.replace(tzinfo=source_tz).astimezone(UTC)
    return dt.astimezone(UTC)


def _rows_to_candles(
    rows: list[dict[str, Any]],
    *,
    symbol: str,
    timeframe: Timeframe,
    source_tz: str,
    timestamp_format: str | None,
    default_spread: float,
) -> list[Candle]:
    tz = ZoneInfo(source_tz)
    duration = timedelta(minutes=timeframe.minutes)
    candles: list[Candle] = []
    prev_open: datetime | None = None

    for idx, raw_row in enumerate(rows):
        row = {k.strip().lower(): v for k, v in raw_row.items() if k is not None}

        ts_key = next(
            (k for k in ("open_time", "timestamp", "time", "datetime", "date") if k in row),
            None,
        )
        if ts_key is None:
            raise ValueError(
                f"Row {idx}: missing timestamp column "
                "(expected one of: open_time, timestamp, time, datetime, date)."
            )

        open_time = _parse_timestamp(row[ts_key], tz, timestamp_format)
        if prev_open is not None and open_time <= prev_open:
            raise ValueError(
                f"Row {idx}: timestamps must be strictly increasing UTC "
                f"(got {open_time.isoformat()} <= {prev_open.isoformat()})."
            )
        prev_open = open_time

        if "close_time" in row and row["close_time"] not in (None, ""):
            close_time = _parse_timestamp(row["close_time"], tz, timestamp_format)
        else:
            close_time = open_time + duration

        volume = (
            float(row["volume"]) if "volume" in row and row["volume"] not in (None, "") else 0.0
        )
        spread = (
            float(row["spread"])
            if "spread" in row and row["spread"] not in (None, "")
            else default_spread
        )

        candles.append(
            Candle(
                symbol=symbol.upper(),
                timeframe=timeframe,
                open_time=open_time,
                close_time=close_time,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=volume,
                spread=spread,
            )
        )

    return candles


def load_ohlcv_csv(
    path: Path,
    *,
    symbol: str,
    timeframe: Timeframe,
    source_tz: str = "UTC",
    timestamp_format: str | None = None,
    default_spread: float = 0.0,
) -> list[Candle]:
    """Load and validate strictly-ordered UTC OHLCV candles from a CSV file."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, Any]] = [dict(r) for r in reader]

    return _rows_to_candles(
        rows,
        symbol=symbol,
        timeframe=timeframe,
        source_tz=source_tz,
        timestamp_format=timestamp_format,
        default_spread=default_spread,
    )


def load_ohlcv_parquet(
    path: Path,
    *,
    symbol: str,
    timeframe: Timeframe,
    source_tz: str = "UTC",
    timestamp_format: str | None = None,
    default_spread: float = 0.0,
) -> list[Candle]:
    """Load and validate strictly-ordered UTC OHLCV candles from a Parquet file."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading Parquet files requires `pyarrow`. Install optional extra: "
            "`pip install -e .[data]`."
        ) from exc

    table = pq.read_table(path)
    rows: list[dict[str, Any]] = table.to_pylist()
    return _rows_to_candles(
        rows,
        symbol=symbol,
        timeframe=timeframe,
        source_tz=source_tz,
        timestamp_format=timestamp_format,
        default_spread=default_spread,
    )


def load_ohlcv(
    path: Path,
    *,
    symbol: str,
    timeframe: Timeframe,
    source_tz: str = "UTC",
    timestamp_format: str | None = None,
    default_spread: float = 0.0,
) -> list[Candle]:
    """Auto-dispatch OHLCV loader for `.csv` and `.parquet` files."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_ohlcv_csv(
            path,
            symbol=symbol,
            timeframe=timeframe,
            source_tz=source_tz,
            timestamp_format=timestamp_format,
            default_spread=default_spread,
        )
    if suffix in (".parquet", ".pq"):
        return load_ohlcv_parquet(
            path,
            symbol=symbol,
            timeframe=timeframe,
            source_tz=source_tz,
            timestamp_format=timestamp_format,
            default_spread=default_spread,
        )
    raise ValueError(f"Unsupported OHLCV file extension: {suffix!r} (use .csv or .parquet).")
