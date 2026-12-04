"""Unit tests for strict closed-bar MTF resampling and zero-lookahead guarantees."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from stratum.core.resampler import MTFResampler, compute_bucket_bounds
from stratum.models import Candle, Timeframe


def _make_m15_bars(start_utc: datetime, count: int, base_price: float = 160.0) -> list[Candle]:
    bars: list[Candle] = []
    for i in range(count):
        t0 = start_utc + timedelta(minutes=15 * i)
        t1 = t0 + timedelta(minutes=15)
        o = base_price + i * 0.01
        bars.append(
            Candle(
                symbol="USDJPY",
                timeframe=Timeframe.M15,
                open_time=t0,
                close_time=t1,
                open=o,
                high=o + 0.05,
                low=o - 0.03,
                close=o + 0.02,
                volume=100.0,
            )
        )
    return bars


def test_strict_closed_bar_alignment_never_leaks_in_progress_htf() -> None:
    # 2026-01-05 22:00 UTC == 17:00 America/New_York (EST, UTC-5) -> exact 4H & 1H session anchor
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    bars = _make_m15_bars(start, count=16)  # Exactly 4 hours = 16 x 15M bars

    resampler = MTFResampler(
        minor_tf=Timeframe.M15,
        context_tf=Timeframe.H1,
        major_tf=Timeframe.H4,
    )

    h1_emitted: list[Candle] = []
    h4_emitted: list[Candle] = []

    for idx, bar in enumerate(bars, start=1):
        closed = resampler.on_minor_bar(bar)
        # Every emitted HTF bar MUST have close_time <= current minor bar close_time
        for htf_bar in closed.values():
            assert htf_bar.close_time_utc <= bar.close_time_utc

        if idx % 4 != 0:
            assert Timeframe.H1 not in closed
        else:
            assert Timeframe.H1 in closed
            h1_emitted.append(closed[Timeframe.H1])

        if idx < 16:
            assert Timeframe.H4 not in closed
        else:
            assert Timeframe.H4 in closed
            h4_emitted.append(closed[Timeframe.H4])

    assert len(h1_emitted) == 4
    assert len(h4_emitted) == 1
    h4 = h4_emitted[0]
    assert h4.open_time_utc == start
    assert h4.close_time_utc == start + timedelta(hours=4)
    assert h4.open == bars[0].open
    assert h4.close == bars[-1].close
    assert h4.high == max(b.high for b in bars)
    assert h4.low == min(b.low for b in bars)


def test_future_mutation_invariance_zero_lookahead() -> None:
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    bars_a = _make_m15_bars(start, count=20)
    bars_b = list(bars_a)

    # Wildly mutate bars after index 8 (after 2 hours)
    for i in range(8, 20):
        orig = bars_b[i]
        bars_b[i] = Candle(
            symbol=orig.symbol,
            timeframe=orig.timeframe,
            open_time=orig.open_time,
            close_time=orig.close_time,
            open=orig.open + 50.0,
            high=orig.high + 80.0,
            low=orig.low + 40.0,
            close=orig.close + 60.0,
            volume=orig.volume,
        )

    r_a = MTFResampler(minor_tf=Timeframe.M15, context_tf=Timeframe.H1, major_tf=Timeframe.H4)
    r_b = MTFResampler(minor_tf=Timeframe.M15, context_tf=Timeframe.H1, major_tf=Timeframe.H4)

    for i in range(8):
        assert r_a.on_minor_bar(bars_a[i]) == r_b.on_minor_bar(bars_b[i])


def test_ny_1700_anchor_adjusts_for_dst() -> None:
    # Winter (EST = UTC-5): 17:00 NY == 22:00 UTC
    winter_open, winter_close = compute_bucket_bounds(
        datetime(2026, 1, 6, 22, 15, tzinfo=UTC),
        Timeframe.H4,
    )
    assert winter_open == datetime(2026, 1, 6, 22, 0, tzinfo=UTC)
    assert winter_close == datetime(2026, 1, 7, 2, 0, tzinfo=UTC)

    # Summer (EDT = UTC-4): 17:00 NY == 21:00 UTC
    summer_open, summer_close = compute_bucket_bounds(
        datetime(2026, 7, 6, 21, 15, tzinfo=UTC),
        Timeframe.H4,
    )
    assert summer_open == datetime(2026, 7, 6, 21, 0, tzinfo=UTC)
    assert summer_close == datetime(2026, 7, 7, 1, 0, tzinfo=UTC)
