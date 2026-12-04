"""End-to-End Reference Validation Case (USD/JPY) & State Machine News Blackout Test.

Reference Case Specification:
- Bias 4H: Bullish (HH Major at 161.483)
- Context 1H:
  - Fresh Bullish FVG with upper edge 160.504 (bottom 160.380, top 160.504)
  - Opposing Bearish FVG at 161.290 - 161.330 (BE / partial trigger zone)
- Minor 15M:
  - Price corrects into 1H Bullish FVG -> triggers Zoom-In
  - Liquidity Sweep with sweep_extreme = 160.188
  - CISD / MSS confirmation -> Buy Limit at 160.504, SL 160.188 (~31.6 pips),
    TP 161.483 (~97.9 pips, RR ~3.10 >= 3.0), Lot Size 0.50 on $10,000 @ 1% risk.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from stratum.core.filters import FilterDecision, SignalFilter
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.core.state_machine import MTFStateMachine
from stratum.models import (
    Candle,
    Direction,
    EntryPOIMode,
    MTFPhase,
    NewsEvent,
    NewsImpact,
    OrderSide,
    OrderType,
    PriceZone,
    StrategyConfig,
    Timeframe,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[2]


def _candle(
    tf: Timeframe,
    open_time: datetime,
    o: float,
    h: float,
    low: float,
    c: float,
    spread: float = 0.0,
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
        spread=spread,
    )


def _seed_usdjpy_htf_context(sm: MTFStateMachine, base_day: datetime) -> None:
    """Seed closed 4H bullish structure (HH=161.483) and 1H Bullish + Opposing Bearish FVGs."""
    # 1. Closed 4H candles establishing Bullish bias with HH = 161.483
    h4_bars = [
        _candle(Timeframe.H4, base_day + timedelta(hours=0), 159.2, 159.4, 158.8, 158.9),
        _candle(Timeframe.H4, base_day + timedelta(hours=4), 158.9, 159.1, 158.2, 158.7),  # SL
        _candle(Timeframe.H4, base_day + timedelta(hours=8), 158.7, 160.1, 158.6, 159.9),  # SH
        _candle(Timeframe.H4, base_day + timedelta(hours=12), 159.9, 160.0, 159.3, 159.5),
        _candle(
            Timeframe.H4, base_day + timedelta(hours=16), 159.5, 161.483, 159.4, 161.350
        ),  # BOS -> HH=161.483
    ]
    for b in h4_bars:
        sm.on_major_bar(b)

    assert sm.structure.bias == Direction.BULLISH
    assert sm.structure.active_wave is not None
    assert sm.structure.active_wave.wave_extreme == 161.483

    # 2. Closed 1H candles inside the active wave creating:
    #    - Bullish FVG: bottom=160.380, top=160.504
    #    - Opposing Bearish FVG: bottom=161.290, top=161.330
    h1_base = base_day + timedelta(hours=16)
    h1_bars = [
        # Bullish FVG formation (c0.high=160.380, c1 displacement, c2.low=160.504)
        _candle(Timeframe.H1, h1_base + timedelta(hours=0), 160.340, 160.380, 160.220, 160.260),
        _candle(Timeframe.H1, h1_base + timedelta(hours=1), 160.260, 160.900, 160.250, 160.880),
        _candle(Timeframe.H1, h1_base + timedelta(hours=2), 160.880, 161.483, 160.504, 161.420),
        # Opposing Bearish FVG formation on pullback (c0.low=161.330, c1 drop, c2.high=161.290)
        _candle(Timeframe.H1, h1_base + timedelta(hours=3), 161.420, 161.440, 161.330, 161.380),
        _candle(Timeframe.H1, h1_base + timedelta(hours=4), 161.380, 161.390, 160.900, 160.950),
        _candle(Timeframe.H1, h1_base + timedelta(hours=5), 160.950, 161.290, 160.620, 160.650),
    ]
    for b in h1_bars:
        sm.on_context_bar(b)


def test_usdjpy_reference_validation_case() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.CONTEXT_HTF},
        }
    )

    sm = MTFStateMachine(
        instrument=usdjpy,
        config=cfg,
        equity=10_000.0,
        use_internal_resampler=False,
    )
    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    _seed_usdjpy_htf_context(sm, base_day)

    # 3. Feed closed 15M bars starting after 1H context closes (base_day + 22h)
    m15_start = base_day + timedelta(hours=22)
    m15_bars = [
        # Pullback approaches and touches 1H Bullish FVG (top = 160.504) -> triggers Zoom-In!
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520
        ),
        # Minor swing low at 160.310
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400
        ),
        # Minor swing high at 160.470
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450
        ),
        # Bearish run open = 160.450 (also confirms minor swing high & low)
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340
        ),
        # Liquidity Sweep below 160.310 (low = 160.188) and closes back above 160.310!
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330
        ),
        # CISD confirmation: body closes above 160.450 -> emits TradeSignal!
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.500, 160.320, 160.480
        ),
    ]

    emitted_signal: TradeSignal | None = None
    for b in m15_bars:
        step = sm.on_minor_bar(b)
        if step.signal is not None:
            emitted_signal = step.signal

    assert emitted_signal is not None
    assert emitted_signal.symbol == "USDJPY"
    assert emitted_signal.side == OrderSide.BUY
    assert emitted_signal.order_type == OrderType.BUY_LIMIT
    assert emitted_signal.entry_price == 160.504
    assert emitted_signal.stop_loss == 160.188
    assert emitted_signal.take_profit == 161.483
    assert emitted_signal.be_trigger_zone == PriceZone(low=161.290, high=161.330)
    assert emitted_signal.sizing.risk_pips == pytest.approx(31.6, rel=1e-4)
    assert emitted_signal.sizing.reward_pips == pytest.approx(97.9, rel=1e-4)
    assert emitted_signal.sizing.rr_ratio == pytest.approx(3.0981, rel=1e-3)
    assert emitted_signal.sizing.rr_ratio >= 3.0
    assert emitted_signal.sizing.lot_size == 0.50

    # ML meta-labeling feature snapshot must be populated
    assert {"fvg_size_atr", "sweep_wick_ratio", "dist_to_target_atr", "rr_ratio", "session_id"} <= (
        set(emitted_signal.features.keys())
    )


def test_state_machine_cancels_pending_and_blocks_entry_30m_before_nfp() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.CONTEXT_HTF},
        }
    )

    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    m15_start = base_day + timedelta(hours=22)
    # Confirmation bar closes at m15_start + 90m; place NFP 25 minutes later -> inside 30m blackout!
    nfp_time = m15_start + timedelta(minutes=115)
    news_filter = NewsBlackoutFilter(
        cfg.news_filter,
        events=[
            NewsEvent(
                event_id="nfp_test",
                title="US Non-Farm Payrolls",
                currency="USD",
                impact=NewsImpact.HIGH,
                scheduled_at=nfp_time,
            )
        ],
    )

    sm = MTFStateMachine(
        instrument=usdjpy,
        config=cfg,
        news_filter=news_filter,
        equity=10_000.0,
        use_internal_resampler=False,
    )
    _seed_usdjpy_htf_context(sm, base_day)

    m15_bars = [
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.500, 160.320, 160.480
        ),
    ]

    last_step = None
    for b in m15_bars:
        last_step = sm.on_minor_bar(b)

    assert last_step is not None
    assert last_step.signal is None
    assert last_step.cancel_pending_reason is not None
    assert "Non-Farm Payrolls" in last_step.cancel_pending_reason
    assert last_step.rejected_reason is not None
    assert "news_blackout" in last_step.rejected_reason


class _DenyAllFilter(SignalFilter):
    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        return FilterDecision(allowed=False, reason="ml_veto", score=0.1)


def test_state_machine_respects_ml_signal_filter_hook() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.CONTEXT_HTF},
        }
    )

    sm = MTFStateMachine(
        instrument=usdjpy,
        config=cfg,
        signal_filter=_DenyAllFilter(),
        equity=10_000.0,
        use_internal_resampler=False,
    )
    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    _seed_usdjpy_htf_context(sm, base_day)

    m15_start = base_day + timedelta(hours=22)
    m15_bars = [
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330
        ),
        _candle(
            Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.500, 160.320, 160.480
        ),
    ]

    last_step = None
    for b in m15_bars:
        last_step = sm.on_minor_bar(b)

    assert last_step is not None
    assert last_step.signal is None
    assert last_step.rejected_reason == "signal_filter:ml_veto"
    assert last_step.phase == MTFPhase.WAIT_MAJOR_POI_TOUCH
