"""Unit tests for structural sanity guardrails: micro-SL, min_fvg_size_atr, minor_poi_wait_bars."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from stratum.core.filters import MetaLabelingFilter, RegimeRuleFilter
from stratum.core.indicators import CausalRegimeTracker
from stratum.core.poi import POITracker
from stratum.core.risk import RiskCalculator
from stratum.core.state_machine import MTFStateMachine
from stratum.models import (
    Candle,
    EntryPOIMode,
    OrderSide,
    POIKind,
    RiskConfig,
    StrategyConfig,
    Timeframe,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[2]


def _bar(
    tf: Timeframe,
    open_time: datetime,
    o: float,
    h: float,
    low: float,
    c: float,
) -> Candle:
    return Candle(
        symbol="USDJPY",
        timeframe=tf,
        open_time=open_time,
        close_time=open_time + timedelta(minutes=tf.minutes),
        open=o,
        high=h,
        low=low,
        close=c,
    )


def test_micro_sl_rejected_by_atr_and_spread_floors() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    btcusd = instruments["BTCUSD"]
    usdjpy = instruments["USDJPY"]

    # 1. BTCUSD: ATR = $400 -> min_sl_atr_mult=0.5 requires SL distance >= $200
    #    SL = $4.50 away (the exact audit artifact!) MUST be rejected with `micro_sl_rejected`
    btc_calc = RiskCalculator(
        btcusd,
        RiskConfig(risk_per_trade_pct=1.0, min_rr=3.0, min_sl_atr_mult=0.5, min_sl_spread_mult=3.0),
    )
    res, reason = btc_calc.evaluate_setup_with_reason(
        side=OrderSide.SELL,
        entry_price=94_012.30,
        sweep_extreme=94_016.80,
        take_profit=84_450.01,
        equity=10_000.0,
        spread_price=0.50,
        atr_price=400.0,
    )
    assert res is None
    assert reason == "micro_sl_rejected"

    # 2. USDJPY: spread = 0.015 (1.5 pips) -> min_sl_spread_mult=3.0 requires SL >= 0.045 (4.5 pips)
    #    SL = 0.020 away MUST be rejected with `micro_sl_rejected`
    jpy_calc = RiskCalculator(
        usdjpy,
        RiskConfig(risk_per_trade_pct=1.0, min_rr=3.0, min_sl_atr_mult=0.5, min_sl_spread_mult=3.0),
    )
    res2, reason2 = jpy_calc.evaluate_setup_with_reason(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.484,
        take_profit=161.483,
        equity=10_000.0,
        spread_price=0.015,
        atr_price=0.0,
    )
    assert res2 is None
    assert reason2 == "micro_sl_rejected"

    # 3. Healthy SL distance (0.339 JPY w/ spread buffer >= max(0.5*0.20, 3.0*0.015)) -> accepted!
    res3, reason3 = jpy_calc.evaluate_setup_with_reason(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.188,
        take_profit=161.600,
        equity=10_000.0,
        spread_price=0.015,
        atr_price=0.20,
    )
    assert res3 is not None
    assert reason3 is None


def test_poi_tracker_filters_micro_fvg_below_min_fvg_size_atr() -> None:
    tracker = POITracker(Timeframe.H1, min_fvg_size=0.001, min_fvg_size_atr=0.15)
    t0 = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)

    # Seed 14 bars with range = 1.00 so CausalATR(14) = 1.00 -> min FVG = 0.15
    for i in range(14):
        b = _bar(Timeframe.H1, t0 + timedelta(hours=i), 100.0, 100.5, 99.5, 100.2)
        tracker.update(b)

    # Micro Bullish FVG: gap = 0.05 (< 0.15 * ATR) -> MUST be ignored
    tracker.update(_bar(Timeframe.H1, t0 + timedelta(hours=14), 100.2, 100.40, 99.9, 100.1))
    tracker.update(_bar(Timeframe.H1, t0 + timedelta(hours=15), 100.1, 100.90, 100.0, 100.8))
    micro_created = tracker.update(
        _bar(Timeframe.H1, t0 + timedelta(hours=16), 100.8, 101.20, 100.45, 101.1)
    )
    assert [z for z in micro_created if z.kind == POIKind.FVG] == []

    # Valid Bullish FVG: gap = 101.60 - 101.20 = 0.40 (> 0.15 * ATR) -> MUST be created
    tracker.update(_bar(Timeframe.H1, t0 + timedelta(hours=17), 101.1, 102.00, 101.0, 101.9))
    valid_created = tracker.update(
        _bar(Timeframe.H1, t0 + timedelta(hours=18), 101.9, 102.40, 101.60, 102.3)
    )
    fvgs = [z for z in valid_created if z.kind == POIKind.FVG]
    assert len(fvgs) == 1
    assert fvgs[0].bottom == 101.20
    assert fvgs[0].top == 101.60


def test_minor_poi_wait_bars_captures_post_cisd_3_candle_fvg() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {
                **base_cfg.smc.model_dump(),
                "entry_poi_mode": EntryPOIMode.MINOR,
                "minor_poi_wait_bars": 2,
            },
        }
    )

    sm = MTFStateMachine(
        instrument=usdjpy,
        config=cfg,
        equity=10_000.0,
        use_internal_resampler=False,
    )
    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)

    # Seed 4H Bullish (HH = 161.483) and 1H Bullish FVG (160.380 - 160.504)
    for b in [
        _bar(Timeframe.H4, base_day + timedelta(hours=0), 159.2, 159.4, 158.8, 158.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=4), 158.9, 159.1, 158.2, 158.7),
        _bar(Timeframe.H4, base_day + timedelta(hours=8), 158.7, 160.1, 158.6, 159.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=12), 159.9, 160.0, 159.3, 159.5),
        _bar(Timeframe.H4, base_day + timedelta(hours=16), 159.5, 161.483, 159.4, 161.350),
    ]:
        sm.on_major_bar(b)

    h1_base = base_day + timedelta(hours=16)
    for b in [
        _bar(Timeframe.H1, h1_base + timedelta(hours=0), 160.340, 160.380, 160.220, 160.260),
        _bar(Timeframe.H1, h1_base + timedelta(hours=1), 160.260, 160.900, 160.250, 160.880),
        _bar(Timeframe.H1, h1_base + timedelta(hours=2), 160.880, 161.483, 160.504, 161.420),
    ]:
        sm.on_context_bar(b)

    m15_start = base_day + timedelta(hours=22)
    m15_bars = [
        # Bar 0: touches 1H FVG -> Zoom-In
        _bar(Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520),
        # Bar 1: minor swing low = 160.310
        _bar(Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400),
        # Bar 2: minor swing high = 160.470
        _bar(Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450),
        # Bar 3: bearish run open = 160.450
        _bar(Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340),
        # Bar 4 (c0): Liquidity Sweep (low=160.188, high=160.360)
        _bar(Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330),
        # Bar 5 (c1): CISD fires (close=160.480 > 160.450), NO Minor FVG yet -> MUST WAIT!
        _bar(Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.520, 160.320, 160.480),
        # Bar 6 (c2): 1 bar after CISD -> completes 3-candle Minor Bullish FVG (160.360 - 160.440)!
        _bar(Timeframe.M15, m15_start + timedelta(minutes=90), 160.480, 160.600, 160.440, 160.580),
    ]

    steps = [sm.on_minor_bar(b) for b in m15_bars]

    # On bar 5 (CISD bar): waiting for Minor FVG, NOT rejected and NO signal yet
    assert steps[5].signal is None
    assert steps[5].rejected_reason is None

    # On bar 6 (1 bar post-CISD): Minor Bullish FVG completes -> emits signal at 160.440!
    sig = steps[6].signal
    assert sig is not None
    assert sig.entry_price == 160.440
    assert sig.metadata["entry_poi_tf"] == "15M"
    assert {"htf_4h_efficiency_ratio", "htf_4h_atr_ratio", "htf_4h_range_pos"} <= set(
        sig.features.keys()
    )


def test_causal_regime_tracker_zero_lookahead_and_filters() -> None:
    t0 = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    bars_a = [
        _bar(
            Timeframe.H4,
            t0 + timedelta(hours=4 * i),
            100.0 + i * 0.5,
            101.0 + i * 0.5,
            99.5 + i * 0.5,
            100.5 + i * 0.5,
        )
        for i in range(25)
    ]
    bars_b = list(bars_a)
    # Wildly mutate future bars after index 16
    for i in range(16, 25):
        bars_b[i] = _bar(
            Timeframe.H4,
            bars_b[i].open_time_utc,
            200.0 + i,
            250.0 + i,
            150.0 + i,
            220.0 + i,
        )

    reg_a = CausalRegimeTracker(er_period=10, atr_period=14, atr_ma_period=50)
    reg_b = CausalRegimeTracker(er_period=10, atr_period=14, atr_ma_period=50)
    for i in range(16):
        assert reg_a.update(bars_a[i]) == reg_b.update(bars_b[i])

    # Pure uptrend has efficiency_ratio == 1.0
    assert reg_a.efficiency_ratio == 1.0
    assert reg_a.atr_ratio > 0.0

    # RegimeRuleFilter & MetaLabelingFilter smoke check
    class _DummyModel:
        def predict_proba(self, x: list[list[float]]) -> list[list[float]]:
            return [[0.3, 0.7] if x[0][0] >= 0.5 else [0.8, 0.2]]

    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    calc = RiskCalculator(instruments["USDJPY"], RiskConfig(min_sl_atr_mult=0.0))
    ev = calc.evaluate_setup(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.188,
        take_profit=161.483,
        equity=10_000.0,
    )
    assert ev is not None
    sl, sizing = ev
    from stratum.models import OrderType, TradeSignal

    sig = TradeSignal(
        signal_id=TradeSignal.build_signal_id("USDJPY", OrderSide.BUY, t0, 160.504),
        symbol="USDJPY",
        side=OrderSide.BUY,
        order_type=OrderType.BUY_LIMIT,
        confirmation="CISD",  # type: ignore[arg-type]
        entry_price=160.504,
        stop_loss=sl,
        take_profit=161.483,
        sizing=sizing,
        created_at=t0,
        features={
            "htf_4h_efficiency_ratio": 0.65,
            "htf_4h_atr_ratio": 1.15,
            "htf_4h_range_pos": 0.35,
        },
    )
    assert RegimeRuleFilter(min_efficiency_ratio=0.3, max_range_pos=0.6).evaluate(sig).allowed
    assert not RegimeRuleFilter(min_efficiency_ratio=0.8).evaluate(sig).allowed
    ml_f = MetaLabelingFilter(
        model=_DummyModel(),
        feature_names=["htf_4h_efficiency_ratio"],
        threshold=0.6,
    )
    assert ml_f.evaluate(sig).allowed
