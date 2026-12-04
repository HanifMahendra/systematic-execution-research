"""Unit tests for deterministic SMC detectors (Structure, POI lifecycle, Sweep/CISD/MSS)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from stratum.core.entry_trigger import MinorTriggerDetector
from stratum.core.poi import POITracker, evaluate_poi_transition
from stratum.core.structure import MajorStructureTracker
from stratum.models import (
    Candle,
    ConfirmationKind,
    Direction,
    POIKind,
    POIStatus,
    Timeframe,
)


def _bar(
    tf: Timeframe,
    idx: int,
    o: float,
    h: float,
    low: float,
    c: float,
    start: datetime | None = None,
) -> Candle:
    base = start or datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    t0 = base + timedelta(minutes=tf.minutes * idx)
    t1 = t0 + timedelta(minutes=tf.minutes)
    return Candle(
        symbol="USDJPY",
        timeframe=tf,
        open_time=t0,
        close_time=t1,
        open=o,
        high=h,
        low=low,
        close=c,
    )


def test_major_structure_hl_shifts_only_after_body_close_bos() -> None:
    tracker = MajorStructureTracker(Timeframe.H4, lookback=1)

    # Build initial swing low (158.0) and swing high (160.0), then BOS above 160.0
    candles = [
        _bar(Timeframe.H4, 0, 159.0, 159.2, 158.5, 158.7),
        _bar(Timeframe.H4, 1, 158.7, 159.0, 158.0, 158.8),  # Swing Low = 158.0
        _bar(Timeframe.H4, 2, 158.8, 160.0, 158.6, 159.8),  # Swing High = 160.0 (confirmed at 3)
        _bar(Timeframe.H4, 3, 159.8, 159.9, 159.1, 159.3),  # Confirms SH=160.0 & SL=158.0
        _bar(Timeframe.H4, 4, 159.3, 161.0, 159.2, 160.8),  # Body close > 160.0 -> BULLISH BOS!
    ]
    for c in candles:
        state = tracker.update(c)

    assert state.bias == Direction.BULLISH
    assert state.active_wave is not None
    assert state.active_wave.wave_origin == 158.0
    assert state.active_wave.wave_extreme == 161.0

    # Pullback to 159.5 WITHOUT body close above 161.0: HL must NOT shift yet!
    state = tracker.update(_bar(Timeframe.H4, 5, 160.8, 160.9, 159.5, 160.0))
    assert state.active_wave is not None
    assert state.active_wave.wave_origin == 158.0  # Still 158.0!

    # Wick above 161.0 (high=161.2) but body closes at 160.9 (below 161.0): still NO HL shift!
    state = tracker.update(_bar(Timeframe.H4, 6, 160.0, 161.2, 159.9, 160.9))
    assert state.active_wave is not None
    assert state.active_wave.wave_origin == 158.0
    assert state.active_wave.wave_extreme == 161.2

    # Pullback to 160.2, then body close above 161.2 -> HL shifts to 160.2!
    tracker.update(_bar(Timeframe.H4, 7, 160.9, 161.0, 160.2, 160.5))
    state = tracker.update(_bar(Timeframe.H4, 8, 160.5, 161.483, 160.4, 161.400))
    assert state.active_wave is not None
    assert state.active_wave.wave_origin == 160.2
    assert state.active_wave.wave_extreme == 161.483


def test_poi_zone_lifecycle_fresh_to_mitigated_to_invalidated() -> None:
    tracker = POITracker(Timeframe.H1, min_fvg_size=0.02)

    # 3-candle Bullish FVG + Bullish OB: c0 bearish (high=160.380), c1 displacement, c2 low=160.504
    tracker.update(_bar(Timeframe.H1, 0, 160.350, 160.380, 160.200, 160.250))
    tracker.update(_bar(Timeframe.H1, 1, 160.250, 160.600, 160.240, 160.580))
    created = tracker.update(_bar(Timeframe.H1, 2, 160.580, 160.800, 160.504, 160.750))

    fvgs = [z for z in created if z.kind == POIKind.FVG]
    obs = [z for z in created if z.kind == POIKind.OB]
    assert len(fvgs) == 1
    assert len(obs) == 1
    fvg = fvgs[0]
    assert fvg.direction == Direction.BULLISH
    assert fvg.bottom == 160.380
    assert fvg.top == 160.504
    assert fvg.status == POIStatus.FRESH

    # Bar 3: Wick dips into FVG (low=160.420), body closes above box (close=160.550) -> MITIGATED
    mitigated = evaluate_poi_transition(
        fvg,
        _bar(Timeframe.H1, 3, 160.750, 160.760, 160.420, 160.550),
    )
    assert mitigated.status == POIStatus.MITIGATED
    assert mitigated.touched_at is not None

    # Bar 4: Body closes below bottom edge (close=160.300 < 160.380) -> INVALIDATED (jebol/basi)
    invalidated = evaluate_poi_transition(
        mitigated,
        _bar(Timeframe.H1, 4, 160.550, 160.560, 160.280, 160.300),
    )
    assert invalidated.status == POIStatus.INVALIDATED
    assert invalidated.invalidated_at is not None


def test_minor_liquidity_sweep_cisd_and_mss() -> None:
    det = MinorTriggerDetector(Timeframe.M15, swing_lookback=1)

    # Create a confirmed minor swing low at 160.250 and minor swing high at 160.460
    bars = [
        _bar(Timeframe.M15, 0, 160.420, 160.450, 160.350, 160.360),
        _bar(Timeframe.M15, 1, 160.360, 160.380, 160.250, 160.320),  # Swing Low = 160.250
        _bar(Timeframe.M15, 2, 160.320, 160.460, 160.310, 160.440),  # Swing High = 160.460
        # Bearish run starts at bar 3 (open = 160.440) and continues into bar 4 (sweep)
        _bar(Timeframe.M15, 3, 160.440, 160.450, 160.340, 160.350),  # Confirms SH=160.460
        # Bar 4: Liquidity Sweep below 160.250 (low=160.188) and closes back above 160.250!
        _bar(Timeframe.M15, 4, 160.350, 160.360, 160.188, 160.310),
        # Bar 5: CISD — body closes above bearish run open (160.440) -> 160.455
        _bar(Timeframe.M15, 5, 160.310, 160.458, 160.300, 160.455),
        # Bar 6: MSS — body closes above minor swing high (160.460) -> 160.520
        _bar(Timeframe.M15, 6, 160.455, 160.540, 160.440, 160.520),
    ]

    sweeps = []
    confs = []
    for b in bars:
        sw, cf = det.update(b, expected_direction=Direction.BULLISH)
        if sw is not None:
            sweeps.append(sw)
        confs.extend(cf)

    assert len(sweeps) == 1
    assert sweeps[0].direction == Direction.BULLISH
    assert sweeps[0].swept_level == 160.250
    assert sweeps[0].sweep_extreme == 160.188

    kinds = [c.kind for c in confs]
    assert ConfirmationKind.CISD in kinds
    assert ConfirmationKind.MSS in kinds
    cisd = next(c for c in confs if c.kind == ConfirmationKind.CISD)
    mss = next(c for c in confs if c.kind == ConfirmationKind.MSS)
    assert cisd.broken_level == 160.440
    assert mss.broken_level == 160.460
