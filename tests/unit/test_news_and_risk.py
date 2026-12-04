"""Unit tests for NewsBlackoutFilter, RiskCalculator (RR >= 1:3), and SignalFilter hook."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from stratum.core.filters import FilterDecision, SignalFilter
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.core.risk import RiskCalculator
from stratum.models import (
    NewsEvent,
    NewsFilterConfig,
    NewsImpact,
    OrderSide,
    RiskConfig,
    TradeSignal,
    load_instruments,
)

ROOT = Path(__file__).resolve().parents[2]


def test_news_blackout_cancels_30m_before_nfp_and_blocks_post_release() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    xauusd = instruments["XAUUSD"]

    nfp_time = datetime(2026, 7, 3, 12, 30, tzinfo=UTC)
    nfp = NewsEvent(
        event_id="nfp_2026_07",
        title="US Non-Farm Payrolls",
        currency="USD",
        impact=NewsImpact.HIGH,
        scheduled_at=nfp_time,
    )
    low_impact = NewsEvent(
        event_id="low_1",
        title="Minor Speech",
        currency="USD",
        impact=NewsImpact.LOW,
        scheduled_at=nfp_time,
    )
    aud_news = NewsEvent(
        event_id="aud_cpi",
        title="AUD CPI",
        currency="AUD",
        impact=NewsImpact.HIGH,
        scheduled_at=nfp_time,
    )

    nf = NewsBlackoutFilter(
        NewsFilterConfig(
            enabled=True,
            cancel_pending_before_minutes=30,
            block_entry_before_minutes=30,
            block_entry_after_minutes=30,
            high_impact_only=True,
        ),
        events=[nfp, low_impact, aud_news],
    )

    # 31 min before NFP -> clear
    t_before = nfp_time - timedelta(minutes=31)
    assert nf.should_cancel_pending(usdjpy, t_before) is None
    assert nf.is_entry_blocked(usdjpy, t_before) is None

    # Exactly 30 min before NFP -> cancel pending AND block entry (for both USDJPY and XAUUSD)
    t_cancel = nfp_time - timedelta(minutes=30)
    assert nf.should_cancel_pending(usdjpy, t_cancel) == nfp
    assert nf.is_entry_blocked(usdjpy, t_cancel) == nfp
    assert nf.should_cancel_pending(xauusd, t_cancel) == nfp

    # 15 min after NFP -> entry still blocked
    t_post = nfp_time + timedelta(minutes=15)
    assert nf.is_entry_blocked(usdjpy, t_post) == nfp

    # 31 min after NFP -> blackout lifted
    t_clear = nfp_time + timedelta(minutes=31)
    assert nf.is_entry_blocked(usdjpy, t_clear) is None


def test_risk_calculator_hard_enforces_min_rr_3() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    usdjpy = instruments["USDJPY"]
    calc = RiskCalculator(usdjpy, RiskConfig(risk_per_trade_pct=1.0, min_rr=3.0))

    # RR = 2.5 (< 3.0) -> MUST be rejected
    rejected = calc.evaluate_setup(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.188,
        take_profit=161.294,  # reward 79 pips / risk 31.6 pips = 2.5
        equity=10_000.0,
        spread_price=0.0,
    )
    assert rejected is None

    # RR = 3.1 (>= 3.0) -> accepted with accurate JPY lot sizing
    accepted = calc.evaluate_setup(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.188,
        take_profit=161.483,  # reward 97.9 pips / risk 31.6 pips = 3.098
        equity=10_000.0,
        spread_price=0.0,
    )
    assert accepted is not None
    stop_loss, sizing = accepted
    assert stop_loss == 160.188
    assert sizing.rr_ratio >= 3.0
    assert sizing.lot_size == 0.50


class _RejectBelowScoreFilter(SignalFilter):
    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        if signal.features.get("rr_ratio", 0.0) < 4.0:
            return FilterDecision(allowed=False, reason="ml_prob_below_threshold", score=0.42)
        return FilterDecision(allowed=True, reason="ml_pass", score=0.81)


def test_custom_signal_filter_interface() -> None:
    flt = _RejectBelowScoreFilter()
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    calc = RiskCalculator(instruments["USDJPY"], RiskConfig())
    res = calc.evaluate_setup(
        side=OrderSide.BUY,
        entry_price=160.504,
        sweep_extreme=160.188,
        take_profit=161.483,
        equity=10_000.0,
    )
    assert res is not None
    sl, sizing = res
    ts = datetime(2026, 7, 1, 12, 15, tzinfo=UTC)
    sig = TradeSignal(
        signal_id=TradeSignal.build_signal_id("USDJPY", OrderSide.BUY, ts, 160.504),
        symbol="USDJPY",
        side=OrderSide.BUY,
        order_type="BUY_LIMIT",  # type: ignore[arg-type]
        confirmation="CISD",  # type: ignore[arg-type]
        entry_price=160.504,
        stop_loss=sl,
        take_profit=161.483,
        sizing=sizing,
        created_at=ts,
        features={"rr_ratio": sizing.rr_ratio},
    )
    decision = flt.evaluate(sig)
    assert not decision.allowed
    assert decision.reason == "ml_prob_below_threshold"
