"""Unit tests for Track 3: HTF Volatility Compression Breakout + zero-lookahead invariance."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from stratum.core.strategies import (
    BreakoutExitMode,
    VolBreakoutConfig,
    VolBreakoutStrategy,
)
from stratum.models import Candle, OrderSide, Timeframe, load_instruments

ROOT = Path(__file__).resolve().parents[2]


def _h1(start: datetime, idx: int, o: float, h: float, low: float, c: float) -> Candle:
    t0 = start + timedelta(hours=idx)
    return Candle(
        symbol="BTCUSD",
        timeframe=Timeframe.H1,
        open_time=t0,
        close_time=t0 + timedelta(hours=1),
        open=o,
        high=h,
        low=low,
        close=c,
    )


def test_vol_breakout_triggers_after_compression_aligned_with_4h_ema() -> None:
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    cfg = VolBreakoutConfig(
        donchian_period=10,
        atr_period=5,
        atr_ma_period=15,
        max_compression_atr_ratio=0.90,
        htf_ema_period=5,
        exit_mode=BreakoutExitMode.FIXED_2_5R,
    )
    strat = VolBreakoutStrategy(instrument=btcusd, config=cfg)
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)  # Exact 17:00 NY anchor

    # Phase 1 (24 bars = 6 closed 4H bars): wide volatility uptrend to seed 4H EMA(5) & high ATR SMA
    for i in range(24):
        base = 90_000.0 + i * 50.0
        strat.on_1h_bar(_h1(start, i, base, base + 400.0, base - 400.0, base + 40.0))

    # Phase 2 (12 bars): tight volatility compression (range = 80 vs prior 800 -> ATR ratio << 0.90)
    for i in range(24, 36):
        base = 91_200.0
        assert strat.on_1h_bar(_h1(start, i, base, base + 40.0, base - 40.0, base + 10.0)) is None

    # Bar 36: Breakout close above Donchian High(10) = 91,240 while 4H trend is bullish!
    sig = strat.on_1h_bar(_h1(start, 36, 91_210.0, 91_600.0, 91_200.0, 91_550.0))
    assert sig is not None
    assert sig.side == OrderSide.BUY
    assert sig.prev_atr_ratio < 0.90
    assert sig.take_profit is not None
    assert sig.take_profit > sig.reference_entry > sig.stop_loss


def test_vol_breakout_zero_lookahead_future_mutation_invariance() -> None:
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    cfg = VolBreakoutConfig(
        donchian_period=10,
        atr_period=5,
        atr_ma_period=15,
        htf_ema_period=5,
    )
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    bars_a = [
        _h1(start, i, 90_000 + i * 20, 90_200 + i * 20, 89_800 + i * 20, 90_010 + i * 20)
        for i in range(40)
    ]
    bars_b = list(bars_a)
    # Wildly mutate future bars after index 25
    for i in range(25, 40):
        bars_b[i] = _h1(start, i, 50_000.0, 120_000.0, 40_000.0, 60_000.0)

    s_a = VolBreakoutStrategy(instrument=btcusd, config=cfg)
    s_b = VolBreakoutStrategy(instrument=btcusd, config=cfg)

    for i in range(25):
        assert s_a.on_1h_bar(bars_a[i]) == s_b.on_1h_bar(bars_b[i])
        assert s_a.htf_ema_4h == s_b.htf_ema_4h
        assert s_a.current_atr_1h == s_b.current_atr_1h
