"""Unit tests for Setup 2A: Asian Range Liquidity Sweep strategy."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from stratum.core.strategies import AsianSweepConfig, AsianSweepStrategy, AsianTPMode
from stratum.models import Candle, OrderSide, Timeframe, load_instruments

ROOT = Path(__file__).resolve().parents[2]


def _m15(dt: datetime, o: float, h: float, low: float, c: float) -> Candle:
    return Candle(
        symbol="USDJPY",
        timeframe=Timeframe.M15,
        open_time=dt,
        close_time=dt + timedelta(minutes=15),
        open=o,
        high=h,
        low=low,
        close=c,
    )


def test_asian_sweep_short_and_max_one_trade_per_day() -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    strat = AsianSweepStrategy(
        instrument=usdjpy,
        config=AsianSweepConfig(tp_mode=AsianTPMode.OPPOSING_EDGE, min_rr=1.5),
    )

    day = datetime(2026, 7, 2, 0, 0, tzinfo=UTC)
    # Build Asian Range (00:00 - 07:00 UTC): high = 160.800, low = 160.200 (range = 0.600)
    for h in range(7):
        assert strat.on_bar(_m15(day + timedelta(hours=h), 160.50, 160.80, 160.20, 160.55)) is None

    # 08:00 UTC (London Killzone): sweeps asia_high (high=160.920) & closes back inside (160.750)
    # Risk = 160.920 - 160.750 = 0.170; Reward to asia_low (160.200) = 0.550 -> RR = 3.24 >= 1.5!
    sig = strat.on_bar(
        _m15(day + timedelta(hours=8), 160.70, 160.92, 160.68, 160.75),
        spread_price=0.015,
    )
    assert sig is not None
    assert sig.side == OrderSide.SELL
    assert sig.take_profit == 160.200
    assert sig.stop_loss > 160.920
    assert sig.rr_ratio >= 1.5

    # Second sweep on same day MUST be ignored (max 1 trade/day)
    sig2 = strat.on_bar(
        _m15(day + timedelta(hours=10), 160.30, 160.32, 160.10, 160.25),
        spread_price=0.015,
    )
    assert sig2 is None


def test_asian_sweep_fixed_2r_long_and_outside_killzone_ignored() -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    strat = AsianSweepStrategy(
        instrument=usdjpy,
        config=AsianSweepConfig(tp_mode=AsianTPMode.FIXED_2R, fixed_tp_r=2.0),
    )

    day = datetime(2026, 7, 3, 0, 0, tzinfo=UTC)
    for h in range(7):
        strat.on_bar(_m15(day + timedelta(hours=h), 160.50, 160.80, 160.20, 160.55))

    # 17:00 UTC is outside Killzone (07:00-16:00) -> MUST be ignored
    assert strat.on_bar(_m15(day + timedelta(hours=17), 160.25, 160.30, 160.10, 160.26)) is None

    # Next day: Long sweep inside NY Killzone (13:00 UTC)
    day2 = day + timedelta(days=1)
    for h in range(7):
        strat.on_bar(_m15(day2 + timedelta(hours=h), 160.50, 160.80, 160.20, 160.55))

    sig = strat.on_bar(
        _m15(day2 + timedelta(hours=13), 160.25, 160.35, 159.95, 160.28),
        spread_price=0.015,
    )
    assert sig is not None
    assert sig.side == OrderSide.BUY
    assert sig.rr_ratio == 2.0
    assert sig.take_profit > sig.reference_entry > sig.stop_loss
