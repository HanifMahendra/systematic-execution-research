"""OHLCV data feeds (historical CSV/Parquet and live closed-bar polling for Binance & MT5)."""

from stratum.feeds.binance_live import BinanceLiveFeed, parse_binance_kline
from stratum.feeds.data_loader import load_ohlcv, load_ohlcv_csv, load_ohlcv_parquet
from stratum.feeds.mt5_live import (
    MT5FeedUnavailableError,
    MT5LiveFeed,
    parse_mt5_rate,
    seconds_until_next_hour_boundary,
)

__all__ = [
    "BinanceLiveFeed",
    "MT5FeedUnavailableError",
    "MT5LiveFeed",
    "load_ohlcv",
    "load_ohlcv_csv",
    "load_ohlcv_parquet",
    "parse_binance_kline",
    "parse_mt5_rate",
    "seconds_until_next_hour_boundary",
]
