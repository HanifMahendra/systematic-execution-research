"""Unit tests for RegimeSignalFilter, MetaLabelingFilter save/load, and BinanceLiveFeed."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]

from stratum.core.filters import (
    MetaLabelingFilter,
    PassThroughFilter,
    RegimeSignalFilter,
    build_signal_filter,
)
from stratum.feeds import BinanceLiveFeed, parse_binance_kline
from stratum.models import (
    ConfirmationKind,
    FilterConfig,
    OrderSide,
    OrderType,
    RiskSizing,
    SignalFilterMode,
    Timeframe,
    TradeSignal,
)


def _sample_signal(features: dict[str, float]) -> TradeSignal:
    ts = datetime(2026, 7, 1, 12, 15, tzinfo=UTC)
    return TradeSignal(
        signal_id=TradeSignal.build_signal_id("BTCUSD", OrderSide.BUY, ts, 90_000.0),
        symbol="BTCUSD",
        side=OrderSide.BUY,
        order_type=OrderType.BUY_LIMIT,
        confirmation=ConfirmationKind.CISD,
        entry_price=90_000.0,
        stop_loss=89_500.0,
        take_profit=92_000.0,
        sizing=RiskSizing(
            equity=10_000.0,
            risk_pct=1.0,
            risk_amount=100.0,
            risk_pips=500.0,
            reward_pips=2000.0,
            rr_ratio=4.0,
            lot_size=0.20,
            sl_buffer_price=50.0,
        ),
        created_at=ts,
        features=features,
    )


def test_regime_signal_filter_defaults_and_factory() -> None:
    flt = build_signal_filter(FilterConfig(mode=SignalFilterMode.REGIME))
    assert isinstance(flt, RegimeSignalFilter)

    strong_trend = _sample_signal(
        {"htf_4h_efficiency_ratio": 0.45, "htf_4h_atr_ratio": 1.05, "htf_4h_range_pos": 0.35}
    )
    choppy = _sample_signal(
        {"htf_4h_efficiency_ratio": 0.15, "htf_4h_atr_ratio": 1.05, "htf_4h_range_pos": 0.35}
    )
    low_vol = _sample_signal(
        {"htf_4h_efficiency_ratio": 0.45, "htf_4h_atr_ratio": 0.70, "htf_4h_range_pos": 0.35}
    )

    assert flt.evaluate(strong_trend).allowed is True
    assert flt.evaluate(choppy).allowed is False
    assert flt.evaluate(low_vol).allowed is False

    passthrough = build_signal_filter(FilterConfig(mode=SignalFilterMode.NONE))
    assert isinstance(passthrough, PassThroughFilter)


def test_meta_labeling_filter_save_load_roundtrip(tmp_path: Path) -> None:
    # Train tiny deterministic RF model
    x = [[0.1, 0.7], [0.2, 0.8], [0.6, 1.2], [0.7, 1.3]]
    y = [0, 0, 1, 1]
    clf = RandomForestClassifier(n_estimators=10, max_depth=2, random_state=42)
    clf.fit(x, y)

    feats = ["htf_4h_efficiency_ratio", "htf_4h_atr_ratio"]
    orig = MetaLabelingFilter(
        model=clf,
        feature_names=feats,
        threshold=0.40,
        metadata={"train_split": "IS_ONLY"},
    )
    model_path = tmp_path / "rf_test.joblib"
    orig.save(model_path)

    loaded = build_signal_filter(
        FilterConfig(mode=SignalFilterMode.META_ML, model_path=str(model_path))
    )
    assert isinstance(loaded, MetaLabelingFilter)
    assert loaded.feature_names == tuple(feats)
    assert loaded.threshold == 0.40
    assert loaded.metadata["train_split"] == "IS_ONLY"

    sig = _sample_signal({"htf_4h_efficiency_ratio": 0.7, "htf_4h_atr_ratio": 1.3})
    dec = loaded.evaluate(sig)
    assert dec.allowed is True
    assert dec.score is not None and dec.score >= 0.40


def test_binance_live_feed_drops_in_progress_bar_and_deduplicates_polls() -> None:
    t0 = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=15)
    t2 = t1 + timedelta(minutes=15)

    def _raw_kline(open_dt: datetime, o: float, h: float, low: float, c: float) -> list[Any]:
        open_ms = int(open_dt.timestamp() * 1000)
        close_ms = int((open_dt + timedelta(minutes=15)).timestamp() * 1000) - 1
        return [open_ms, str(o), str(h), str(low), str(c), "12.5", close_ms]

    # At now = 12:20 UTC: bar t0 (12:00-12:15) is CLOSED; bar t1 (12:15-12:30) is IN-PROGRESS!
    now_1 = datetime(2026, 7, 1, 12, 20, tzinfo=UTC)
    assert (
        parse_binance_kline(
            _raw_kline(t0, 90000, 90100, 89900, 90050),
            symbol="BTCUSD",
            timeframe=Timeframe.M15,
            now_utc=now_1,
        )
        is not None
    )
    assert (
        parse_binance_kline(
            _raw_kline(t1, 90050, 90200, 90000, 90150),
            symbol="BTCUSD",
            timeframe=Timeframe.M15,
            now_utc=now_1,
        )
        is None
    )

    # Simulate two sequential polls
    responses = [
        [_raw_kline(t0, 90000, 90100, 89900, 90050), _raw_kline(t1, 90050, 90200, 90000, 90150)],
        [
            _raw_kline(t0, 90000, 90100, 89900, 90050),
            _raw_kline(t1, 90050, 90200, 90000, 90150),
            _raw_kline(t2, 90150, 90300, 90100, 90250),
        ],
    ]
    call_idx = 0

    def fake_get(url: str, timeout: float) -> Any:
        nonlocal call_idx
        resp = responses[call_idx]
        call_idx += 1
        return resp

    feed = BinanceLiveFeed(
        symbol="BTCUSD",
        binance_symbol="BTCUSDT",
        timeframe=Timeframe.M15,
        http_get_json=fake_get,
    )
    warmup = feed.fetch_closed_bars(limit=10, now_utc=now_1)
    assert len(warmup) == 1
    assert warmup[0].open_time_utc == t0

    # At now = 12:31 UTC: t1 is now closed, t2 is still in progress -> only t1 returned!
    now_2 = datetime(2026, 7, 1, 12, 31, tzinfo=UTC)
    new_bars = feed.poll_new_closed_bars(limit=10, now_utc=now_2)
    assert len(new_bars) == 1
    assert new_bars[0].open_time_utc == t1
