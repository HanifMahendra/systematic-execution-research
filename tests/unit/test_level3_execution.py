"""Unit tests for Level 3: SafetyGuardrails, SQLiteStateStore, Runner, Notifiers, and CLI."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from stratum.cli import main as cli_main
from stratum.core.news_filter import NewsBlackoutFilter
from stratum.execution import ExecutionRunner, SafetyGuardrails, SQLiteStateStore
from stratum.execution.adapters import PaperAdapter
from stratum.models import (
    AccountState,
    Candle,
    EntryPOIMode,
    ExecutionMode,
    GuardrailConfig,
    NewsEvent,
    NewsImpact,
    OrderRecord,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    StrategyConfig,
    Timeframe,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)
from stratum.notify import CompositeNotifier, DiscordNotifier, Notifier, TelegramNotifier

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


def _usdjpy_setup_context() -> tuple[list[Candle], list[Candle], list[Candle], datetime]:
    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    h4 = [
        _bar(Timeframe.H4, base_day + timedelta(hours=0), 159.2, 159.4, 158.8, 158.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=4), 158.9, 159.1, 158.2, 158.7),
        _bar(Timeframe.H4, base_day + timedelta(hours=8), 158.7, 160.1, 158.6, 159.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=12), 159.9, 160.0, 159.3, 159.5),
        _bar(Timeframe.H4, base_day + timedelta(hours=16), 159.5, 161.483, 159.4, 161.350),
    ]
    h1_base = base_day + timedelta(hours=16)
    h1 = [
        _bar(Timeframe.H1, h1_base + timedelta(hours=0), 160.340, 160.380, 160.220, 160.260),
        _bar(Timeframe.H1, h1_base + timedelta(hours=1), 160.260, 160.900, 160.250, 160.880),
        _bar(Timeframe.H1, h1_base + timedelta(hours=2), 160.880, 161.483, 160.504, 161.420),
        _bar(Timeframe.H1, h1_base + timedelta(hours=3), 161.420, 161.440, 161.330, 161.380),
        _bar(Timeframe.H1, h1_base + timedelta(hours=4), 161.380, 161.390, 160.900, 160.950),
        _bar(Timeframe.H1, h1_base + timedelta(hours=5), 160.950, 161.290, 160.620, 160.650),
    ]
    m15_start = base_day + timedelta(hours=22)
    m15 = [
        _bar(Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.500, 160.320, 160.480),
    ]
    return h4, h1, m15, m15_start + timedelta(minutes=90)


def _sample_order_request(sig_id: str = "sig_usdjpy_0001") -> OrderRequest:
    return OrderRequest(
        idempotency_key=sig_id,
        symbol="USDJPY",
        side=OrderSide.BUY,
        order_type=OrderType.BUY_LIMIT,
        lot_size=0.50,
        entry_price=160.504,
        stop_loss=160.188,
        take_profit=161.483,
        magic_number=20260701,
    )


def test_guardrails_dry_run_demo_only_and_dual_live_opt_in() -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    store = SQLiteStateStore(":memory:")
    req = _sample_order_request()
    demo_acct = AccountState(balance=10_000, equity=10_000, daily_start_equity=10_000, is_demo=True)
    live_acct = AccountState(
        balance=10_000, equity=10_000, daily_start_equity=10_000, is_demo=False
    )

    # 1. DRY_RUN never sends orders
    g_dry = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.DRY_RUN),
        state_store=store,
    )
    dec = g_dry.check_order(
        request=req,
        instrument=usdjpy,
        account=demo_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
    )
    assert not dec.allowed
    assert dec.dry_run is True

    # 2. DEMO_ONLY accepts demo, refuses live
    g_demo = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.DEMO_ONLY),
        state_store=store,
    )
    assert g_demo.check_order(
        request=req,
        instrument=usdjpy,
        account=demo_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
    ).allowed
    live_dec = g_demo.check_order(
        request=req,
        instrument=usdjpy,
        account=live_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
    )
    assert not live_dec.allowed
    assert "demo_only" in live_dec.reason

    # 3. LIVE mode without STRATUM_ALLOW_LIVE=true STILL refuses live account!
    g_live_locked = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.LIVE),
        state_store=store,
        env={},
    )
    assert not g_live_locked.check_order(
        request=req,
        instrument=usdjpy,
        account=live_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
    ).allowed

    # 4. LIVE mode WITH STRATUM_ALLOW_LIVE=true unlocks live account
    g_live_unlocked = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.LIVE),
        state_store=store,
        env={"STRATUM_ALLOW_LIVE": "true"},
    )
    assert g_live_unlocked.check_order(
        request=req,
        instrument=usdjpy,
        account=live_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
    ).allowed
    store.close()


def test_sqlite_idempotency_and_daily_loss_kill_switch_survive_restart(tmp_path: Path) -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    db_path = tmp_path / "state.sqlite3"
    now = datetime(2026, 7, 1, 14, 0, tzinfo=UTC)
    req = _sample_order_request("sig_persist_001")

    # Session 1: record executed signal and trigger 2% daily loss kill-switch
    store1 = SQLiteStateStore(db_path)
    store1.record_executed_signal(
        signal_id=req.idempotency_key,
        symbol="USDJPY",
        broker_order_id="ORD_1",
        executed_at=now,
    )
    g1 = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.DEMO_ONLY, max_daily_loss_pct=2.0),
        state_store=store1,
    )
    # Trigger 2.1% daily loss on a second signal
    loss_acct = AccountState(balance=9_790, equity=9_790, daily_start_equity=10_000, is_demo=True)
    ks_dec = g1.check_order(
        request=_sample_order_request("sig_persist_002"),
        instrument=usdjpy,
        account=loss_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
        now_utc=now,
    )
    assert not ks_dec.allowed
    assert "daily_loss_kill_switch" in ks_dec.reason
    store1.close()

    # Session 2 (Simulated Crash/Restart): reopen SQLite DB
    store2 = SQLiteStateStore(db_path)
    g2 = SafetyGuardrails(
        config=GuardrailConfig(execution_mode=ExecutionMode.DEMO_ONLY, max_daily_loss_pct=2.0),
        state_store=store2,
    )
    healthy_acct = AccountState(
        balance=10_000, equity=10_000, daily_start_equity=10_000, is_demo=True
    )

    # Duplicate signal_id MUST still be blocked after restart
    dup_dec = g2.check_order(
        request=req,
        instrument=usdjpy,
        account=healthy_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
        now_utc=now,
    )
    assert not dup_dec.allowed
    assert "duplicate_signal_id" in dup_dec.reason

    # New signal on SAME day MUST still be blocked by persisted kill-switch!
    ks_after_restart = g2.check_order(
        request=_sample_order_request("sig_persist_003"),
        instrument=usdjpy,
        account=healthy_acct,
        current_spread_points=10.0,
        open_positions=[],
        pending_orders=[],
        now_utc=now,
    )
    assert not ks_after_restart.allowed
    assert "daily_loss_kill_switch_active" in ks_after_restart.reason
    store2.close()


def test_guardrails_max_spread_and_max_concurrent_with_magic_isolation() -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    store = SQLiteStateStore(":memory:")
    g = SafetyGuardrails(
        config=GuardrailConfig(
            execution_mode=ExecutionMode.DEMO_ONLY,
            max_concurrent_positions=1,
            max_positions_per_symbol=1,
            enforce_spread_filter=True,
            magic_number=20260701,
        ),
        state_store=store,
    )
    acct = AccountState(balance=10_000, equity=10_000, daily_start_equity=10_000, is_demo=True)
    req = _sample_order_request()
    now = datetime(2026, 7, 1, 14, 0, tzinfo=UTC)

    # 1. Wide spread (45 > 30 max_spread_points) -> blocked
    wide = g.check_order(
        request=req,
        instrument=usdjpy,
        account=acct,
        current_spread_points=45.0,
        open_positions=[],
        pending_orders=[],
        now_utc=now,
    )
    assert not wide.allowed
    assert "spread_too_wide" in wide.reason

    # 2. Manual position (different magic_number=999999) MUST NOT block bot!
    manual_pos = Position(
        position_id="MAN_1",
        symbol="USDJPY",
        side=OrderSide.BUY,
        lot_size=0.10,
        entry_price=160.0,
        stop_loss=159.5,
        take_profit=161.0,
        opened_at=now,
        magic_number=999999,
    )
    assert g.check_order(
        request=req,
        instrument=usdjpy,
        account=acct,
        current_spread_points=10.0,
        open_positions=[manual_pos],
        pending_orders=[],
        now_utc=now,
    ).allowed

    # 3. Bot-owned position (magic_number=20260701) hits max_concurrent_positions -> blocked
    bot_pos = manual_pos.model_copy(update={"position_id": "BOT_1", "magic_number": 20260701})
    max_dec = g.check_order(
        request=req,
        instrument=usdjpy,
        account=acct,
        current_spread_points=10.0,
        open_positions=[bot_pos],
        pending_orders=[],
        now_utc=now,
    )
    assert not max_dec.allowed
    assert "max_concurrent_positions" in max_dec.reason
    store.close()


class _CrashingNotifier(Notifier):
    def send_signal(self, signal: TradeSignal) -> bool:
        raise TimeoutError("simulated webhook timeout")

    def send_alert(self, title: str, message: str) -> bool:
        raise ConnectionError("simulated webhook outage")


def test_runner_reconciliation_auto_be_news_cancel_and_failsafe_notifier(tmp_path: Path) -> None:
    usdjpy = load_instruments(ROOT / "configs" / "instruments.toml")["USDJPY"]
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.CONTEXT_HTF},
            "guardrails": {
                **base_cfg.guardrails.model_dump(),
                "execution_mode": ExecutionMode.DEMO_ONLY,
            },
        }
    )

    h4, h1, m15, t_next = _usdjpy_setup_context()
    db_path = tmp_path / "runner.sqlite3"
    broker = PaperAdapter(initial_equity=10_000.0, is_demo=True, default_spread_points=10.0)
    broker.connect()

    # Seed a MANUAL pending order (different magic_number) to verify bot never touches it
    manual_order = OrderRecord(
        broker_order_id="MANUAL_ORD_1",
        idempotency_key="manual_12345678",
        symbol="USDJPY",
        side=OrderSide.BUY,
        order_type=OrderType.BUY_LIMIT,
        lot_size=0.10,
        entry_price=159.0,
        stop_loss=158.5,
        take_profit=161.0,
        status=OrderStatus.PENDING,
        placed_at=t_next - timedelta(hours=2),
        updated_at=t_next - timedelta(hours=2),
        magic_number=999999,
    )
    broker.add_external_pending_order(manual_order)

    # 1. Place order via ExecutionRunner with a CRASHING notifier (must NOT fail!)
    store1 = SQLiteStateStore(db_path)
    runner1 = ExecutionRunner(
        instrument=usdjpy,
        strategy_config=cfg,
        broker=broker,
        state_store=store1,
        notifier=_CrashingNotifier(),
        use_internal_resampler=False,
    )
    for b in h4:
        runner1.state_machine.on_major_bar(b)
    for b in h1:
        runner1.state_machine.on_context_bar(b)

    placed_order = None
    for b in m15:
        res = runner1.on_closed_bar(b)
        if res.placed_order is not None:
            placed_order = res.placed_order

    assert placed_order is not None
    assert placed_order.entry_price == 160.504
    assert placed_order.magic_number == cfg.guardrails.magic_number
    store1.close()

    # 2. Simulate fill on bar +0, then RESTART runner and reconcile from SQLiteStateStore!
    fill_bar = _bar(Timeframe.M15, t_next, 160.560, 160.700, 160.490, 160.680)
    filled = broker.simulate_fill_on_bar(fill_bar)
    assert len(filled) == 1

    store2 = SQLiteStateStore(db_path)
    runner2 = ExecutionRunner(
        instrument=usdjpy,
        strategy_config=cfg,
        broker=broker,
        state_store=store2,
        notifier=_CrashingNotifier(),
        use_internal_resampler=False,
    )
    recon = runner2.startup_reconcile()
    assert len(recon.bot_open_positions) == 1
    assert len(recon.bot_pending_orders) == 0  # Manual pending order excluded!
    assert recon.tracked_be_targets == 1  # Persisted opposing FVG BE target restored!

    # 3. Bar +1 touches opposing 1H Bearish FVG (161.290-161.330) -> Auto-BE + Partial!
    be_bar = _bar(Timeframe.M15, t_next + timedelta(minutes=15), 160.680, 161.310, 160.650, 161.250)
    be_res = runner2.on_closed_bar(be_bar)
    assert len(be_res.be_updated_positions) == 1
    assert be_res.be_updated_positions[0].stop_loss == 160.504
    assert be_res.be_updated_positions[0].be_moved is True
    assert be_res.be_updated_positions[0].partial_taken is True

    # 4. News blackout auto-cancel 30m before NFP: cancels ONLY bot pending order, keeps manual!
    bot_pending_2 = broker.place_limit_order(_sample_order_request("sig_news_cancel_01"))
    nfp_time = t_next + timedelta(minutes=65)
    nf = NewsBlackoutFilter(
        cfg.news_filter,
        events=[
            NewsEvent(
                event_id="nfp_l3",
                title="US Non-Farm Payrolls",
                currency="USD",
                impact=NewsImpact.HIGH,
                scheduled_at=nfp_time,
            )
        ],
    )
    runner3 = ExecutionRunner(
        instrument=usdjpy,
        strategy_config=cfg,
        broker=broker,
        state_store=store2,
        news_filter=nf,
        notifier=_CrashingNotifier(),
        use_internal_resampler=False,
    )
    # Bar closes at t_next + 45m -> 20m before NFP (inside 30m cancel window)
    pre_nfp_bar = _bar(
        Timeframe.M15, t_next + timedelta(minutes=30), 161.250, 161.280, 161.100, 161.200
    )
    cancel_res = runner3.on_closed_bar(pre_nfp_bar)
    assert len(cancel_res.cancelled_orders) == 1
    assert cancel_res.cancelled_orders[0].broker_order_id == bot_pending_2.broker_order_id
    # Manual pending order MUST remain untouched!
    remaining_all = broker.get_pending_orders(symbol="USDJPY")
    assert [o.broker_order_id for o in remaining_all] == ["MANUAL_ORD_1"]
    store2.close()


def test_webhook_notifiers_isolate_failures_and_deliver_on_200() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def ok_post(url: str, payload: dict[str, Any], timeout: float) -> int:
        calls.append((url, payload))
        return 200

    def fail_post(url: str, payload: dict[str, Any], timeout: float) -> int:
        raise TimeoutError("network unreachable")

    tg_ok = TelegramNotifier(bot_token="tok", chat_id="123", http_post=ok_post)
    dc_fail = DiscordNotifier(webhook_url="https://discord.test/wh", http_post=fail_post)
    comp = CompositeNotifier([tg_ok, dc_fail])

    assert tg_ok.send_alert("Test", "Hello") is True
    assert dc_fail.send_alert("Test", "Hello") is False
    # Composite delivers to tg_ok even when dc_fail throws TimeoutError
    assert comp.send_alert("Test", "Broadcast") is False
    assert len(calls) == 2


def test_cli_scan_and_run_smoke(tmp_path: Path) -> None:
    _, _, m15, _ = _usdjpy_setup_context()
    ohlcv_csv = tmp_path / "usdjpy_15m.csv"
    with ohlcv_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for b in m15:
            w.writerow([b.open_time_utc.isoformat(), b.open, b.high, b.low, b.close, b.volume])

    rc_scan = cli_main(
        [
            "scan",
            "--data",
            str(ohlcv_csv),
            "--symbol",
            "USDJPY",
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
            "--data",
            str(ohlcv_csv),
            "--symbol",
            "USDJPY",
            "--broker",
            "paper",
            "--mode",
            "DRY_RUN",
            "--state-db",
            str(tmp_path / "cli_state.sqlite3"),
            "--config",
            str(ROOT / "configs" / "strategy_default.toml"),
            "--instruments",
            str(ROOT / "configs" / "instruments.toml"),
        ]
    )
    assert rc_run == 0
    assert (tmp_path / "cli_state.sqlite3").exists()
