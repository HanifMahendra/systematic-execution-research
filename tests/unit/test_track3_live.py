"""Unit tests for Track 3 MT5LiveFeed (mocked, OS-safe) and Track3ExecutionRunner guardrails."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from stratum.cli import main as cli_main
from stratum.core.strategies import BreakoutExitMode, VolBreakoutConfig
from stratum.execution import SQLiteStateStore, Track3ExecutionRunner
from stratum.execution.adapters import PaperAdapter
from stratum.feeds import (
    MT5LiveFeed,
    parse_mt5_rate,
    seconds_until_next_hour_boundary,
)
from stratum.models import (
    AccountState,
    Candle,
    ExecutionMode,
    StrategyConfig,
    Timeframe,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)
from stratum.notify import Notifier

ROOT = Path(__file__).resolve().parents[2]


def _h1_bar(start: datetime, idx: int, o: float, h: float, low: float, c: float) -> Candle:
    t0 = start + timedelta(hours=idx)
    return Candle(
        symbol="XAUUSD",
        timeframe=Timeframe.H1,
        open_time=t0,
        close_time=t0 + timedelta(hours=1),
        open=o,
        high=h,
        low=low,
        close=c,
    )


def _build_breakout_1h_sequence(start: datetime) -> list[Candle]:
    bars: list[Candle] = []
    # 24 wide-volatility uptrend bars -> warms up 4H EMA(5) & high 1H ATR SMA
    for i in range(24):
        base = 2600.0 + i * 2.0
        bars.append(_h1_bar(start, i, base, base + 12.0, base - 12.0, base + 1.5))
    # 12 compressed bars -> ATR ratio << 0.90
    for i in range(24, 36):
        base = 2650.0
        bars.append(_h1_bar(start, i, base, base + 1.5, base - 1.5, base + 0.3))
    # Bar 36: bullish Donchian breakout
    bars.append(_h1_bar(start, 36, 2650.5, 2665.0, 2650.0, 2662.0))
    return bars


def test_mt5_live_feed_strict_closed_bar_retry_and_dedup() -> None:
    t0 = datetime(2026, 7, 1, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)
    t2 = t1 + timedelta(hours=1)

    def _rate(dt: datetime, o: float, h: float, low: float, c: float) -> dict[str, Any]:
        return {
            "time": int(dt.timestamp()),
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "tick_volume": 150,
        }

    # At 11:15 UTC: t0 (10:00-11:00) is CLOSED; t1 (11:00-12:00) is STILL FORMING!
    now_1 = datetime(2026, 7, 1, 11, 15, tzinfo=UTC)
    assert (
        parse_mt5_rate(
            _rate(t0, 2650, 2655, 2648, 2652),
            symbol="XAUUSD",
            timeframe=Timeframe.H1,
            now_utc=now_1,
        )
        is not None
    )
    assert (
        parse_mt5_rate(
            _rate(t1, 2652, 2660, 2650, 2658),
            symbol="XAUUSD",
            timeframe=Timeframe.H1,
            now_utc=now_1,
        )
        is None
    )

    # Simulate transient disconnect on attempt 1, success on attempt 2, new closed bar on poll 2
    calls = 0

    def flaky_fetcher(symbol: str, tf: Timeframe, limit: int) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("transient MT5 terminal disconnect")
        if calls == 2:
            return [_rate(t0, 2650, 2655, 2648, 2652), _rate(t1, 2652, 2660, 2650, 2658)]
        return [
            _rate(t0, 2650, 2655, 2648, 2652),
            _rate(t1, 2652, 2660, 2650, 2658),
            _rate(t2, 2658, 2665, 2656, 2662),
        ]

    feed = MT5LiveFeed(
        symbol="XAUUSD",
        timeframe=Timeframe.H1,
        max_retries=3,
        retry_delay_seconds=0.0,
        rates_fetcher=flaky_fetcher,
    )
    warmup = feed.fetch_closed_bars(limit=10, now_utc=now_1)
    assert calls == 2  # Retried once and succeeded
    assert len(warmup) == 1
    assert warmup[0].open_time_utc == t0

    # At 12:00:05 UTC: t1 is now closed, t2 is forming -> only t1 returned
    now_2 = datetime(2026, 7, 1, 12, 0, 5, tzinfo=UTC)
    new_bars = feed.poll_new_closed_bars(limit=10, now_utc=now_2)
    assert len(new_bars) == 1
    assert new_bars[0].open_time_utc == t1

    # Hourly boundary helper check: at 12:59:50 UTC -> 15s until 13:00:05 UTC
    secs = seconds_until_next_hour_boundary(
        datetime(2026, 7, 1, 12, 59, 50, tzinfo=UTC),
        buffer_seconds=5,
    )
    assert secs == 15.0


class _CrashingNotifier(Notifier):
    def send_signal(self, signal: TradeSignal) -> bool:
        raise TimeoutError("webhook down")

    def send_alert(self, title: str, message: str) -> bool:
        raise TimeoutError("webhook down")


def test_track3_runner_guardrails_demo_idempotency_and_kill_switch(tmp_path: Path) -> None:
    xauusd = load_instruments(ROOT / "configs" / "instruments.toml")["XAUUSD"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    vb_cfg = VolBreakoutConfig(
        donchian_period=10,
        atr_period=5,
        atr_ma_period=15,
        htf_ema_period=5,
        exit_mode=BreakoutExitMode.FIXED_2_5R,
    )
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    bars = _build_breakout_1h_sequence(start)
    db_path = tmp_path / "t3.sqlite3"

    # 1. DRY_RUN mode never places order even when signal fires
    store_dry = SQLiteStateStore(":memory:")
    broker_dry = PaperAdapter(initial_equity=10_000.0, is_demo=True, default_spread_points=20.0)
    broker_dry.connect()
    dry_runner = Track3ExecutionRunner(
        instrument=xauusd,
        strategy_config=base_cfg,
        broker=broker_dry,
        state_store=store_dry,
        breakout_config=vb_cfg,
        notifier=_CrashingNotifier(),
    )
    for b in bars[:-1]:
        dry_runner.warmup_bar(b)
    dry_res = dry_runner.on_closed_1h_bar(bars[-1])
    assert dry_res.signal is not None
    assert dry_res.guardrail_decision is not None and dry_res.guardrail_decision.dry_run is True
    assert dry_res.placed_order is None
    store_dry.close()

    # 2. DEMO_ONLY places order on demo account and persists signal_id in SQLite
    demo_cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "guardrails": {
                **base_cfg.guardrails.model_dump(),
                "execution_mode": ExecutionMode.DEMO_ONLY,
            },
        }
    )
    store1 = SQLiteStateStore(db_path)
    broker = PaperAdapter(initial_equity=10_000.0, is_demo=True, default_spread_points=20.0)
    broker.connect()
    runner1 = Track3ExecutionRunner(
        instrument=xauusd,
        strategy_config=demo_cfg,
        broker=broker,
        state_store=store1,
        breakout_config=vb_cfg,
        notifier=_CrashingNotifier(),
    )
    for b in bars[:-1]:
        runner1.warmup_bar(b)
    res1 = runner1.on_closed_1h_bar(bars[-1])
    assert res1.placed_order is not None
    assert res1.placed_order.symbol == "XAUUSD"
    assert res1.placed_order.magic_number == demo_cfg.guardrails.magic_number
    store1.close()

    # 3. Restart runner on same SQLite DB -> duplicate signal_id blocked by idempotency!
    store2 = SQLiteStateStore(db_path)
    broker2 = PaperAdapter(initial_equity=10_000.0, is_demo=True, default_spread_points=20.0)
    broker2.connect()
    runner2 = Track3ExecutionRunner(
        instrument=xauusd,
        strategy_config=demo_cfg,
        broker=broker2,
        state_store=store2,
        breakout_config=vb_cfg,
    )
    for b in bars[:-1]:
        runner2.warmup_bar(b)
    res2 = runner2.on_closed_1h_bar(bars[-1])
    assert res2.placed_order is None
    assert res2.guardrail_decision is not None
    assert "duplicate_signal_id" in res2.guardrail_decision.reason
    store2.close()

    # 4. DEMO_ONLY refuses LIVE account (is_demo=False)
    store3 = SQLiteStateStore(":memory:")
    live_broker = PaperAdapter(initial_equity=10_000.0, is_demo=False, default_spread_points=20.0)
    live_broker.connect()
    runner3 = Track3ExecutionRunner(
        instrument=xauusd,
        strategy_config=demo_cfg,
        broker=live_broker,
        state_store=store3,
        breakout_config=vb_cfg,
    )
    for b in bars[:-1]:
        runner3.warmup_bar(b)
    res3 = runner3.on_closed_1h_bar(bars[-1])
    assert res3.placed_order is None
    assert res3.guardrail_decision is not None
    assert "demo_only" in res3.guardrail_decision.reason

    # 5. Daily loss kill-switch (2%) blocks order
    loss_broker = PaperAdapter(initial_equity=10_000.0, is_demo=True, default_spread_points=20.0)
    loss_broker.set_account_state(
        AccountState(balance=9_750.0, equity=9_750.0, daily_start_equity=10_000.0, is_demo=True)
    )
    loss_broker.connect()
    runner4 = Track3ExecutionRunner(
        instrument=xauusd,
        strategy_config=demo_cfg,
        broker=loss_broker,
        state_store=store3,
        breakout_config=vb_cfg,
    )
    for b in bars[:-1]:
        runner4.warmup_bar(b)
    res4 = runner4.on_closed_1h_bar(bars[-1])
    assert res4.placed_order is None
    assert res4.guardrail_decision is not None
    assert "daily_loss_kill_switch" in res4.guardrail_decision.reason
    store3.close()


def test_cli_vol_breakout_scan_and_run_smoke(tmp_path: Path) -> None:
    start = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
    csv_path = tmp_path / "xau_15m.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for i in range(16):
            t0 = start + timedelta(minutes=15 * i)
            w.writerow([t0.isoformat(), 2650.0, 2655.0, 2648.0, 2652.0, 100.0])

    rc_scan = cli_main(
        [
            "scan",
            "--strategy",
            "vol_breakout",
            "--exit-mode",
            "fixed_2_5r",
            "--data",
            str(csv_path),
            "--symbol",
            "XAUUSD",
            "--config",
            str(ROOT / "configs" / "strategy_default.toml"),
            "--instruments",
            str(ROOT / "configs" / "instruments.toml"),
        ]
    )
    assert rc_scan == 0

    rc_run = cli_main(
        [
            "run",
            "--strategy",
            "vol_breakout",
            "--exit-mode",
            "fixed_2_5r",
            "--broker",
            "paper",
            "--mode",
            "DRY_RUN",
            "--state-db",
            str(tmp_path / "t3_cli.sqlite3"),
            "--data",
            str(csv_path),
            "--symbol",
            "XAUUSD",
            "--config",
            str(ROOT / "configs" / "strategy_default.toml"),
            "--instruments",
            str(ROOT / "configs" / "instruments.toml"),
        ]
    )
    assert rc_run == 0
