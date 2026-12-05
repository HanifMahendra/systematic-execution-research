"""Command-line interface for Stratum SMC (Level 1 scan, Level 2 backtest, Level 3 run)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from stratum.backtest import (
    BacktestConfig,
    EventDrivenBacktester,
    export_trades_csv,
    export_trades_parquet,
    format_metrics_summary,
)
from stratum.core.filters import build_signal_filter
from stratum.core.resampler import ClosedBarResampler
from stratum.core.state_machine import MTFStateMachine
from stratum.core.strategies import BreakoutExitMode, VolBreakoutConfig, VolBreakoutStrategy
from stratum.execution import ExecutionRunner, SQLiteStateStore, Track3ExecutionRunner
from stratum.execution.adapters import MT5Adapter, PaperAdapter
from stratum.feeds import (
    BinanceLiveFeed,
    MT5LiveFeed,
    load_ohlcv,
    seconds_until_next_hour_boundary,
)
from stratum.models import (
    AssetClass,
    Candle,
    ExecutionMode,
    InstrumentSpec,
    SignalFilterMode,
    StrategyConfig,
    Timeframe,
    load_instruments,
    load_strategy_config,
)
from stratum.notify import (
    CompositeNotifier,
    DiscordNotifier,
    Notifier,
    NullNotifier,
    TelegramNotifier,
    format_signal_text,
)


def _build_notifier_from_env() -> Notifier:
    sinks: list[Notifier] = []
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        sinks.append(TelegramNotifier(bot_token=tg_token, chat_id=tg_chat))
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        sinks.append(DiscordNotifier(webhook_url=discord_url))
    return CompositeNotifier(sinks) if sinks else NullNotifier()


def _apply_filter_overrides(
    strategy_cfg: StrategyConfig,
    filter_mode: str | None,
    model_path: Path | None,
) -> StrategyConfig:
    updates: dict[str, object] = {}
    if filter_mode is not None:
        updates["mode"] = SignalFilterMode(filter_mode)
    if model_path is not None:
        updates["model_path"] = str(model_path)
    if not updates:
        return strategy_cfg
    return strategy_cfg.model_copy(
        update={"filter": strategy_cfg.filter.model_copy(update=updates)}
    )


def _select_live_feed(
    *,
    feed_choice: str,
    broker_choice: str,
    instrument: InstrumentSpec,
    timeframe: Timeframe,
    binance_symbol: str,
) -> BinanceLiveFeed | MT5LiveFeed:
    use_mt5 = feed_choice == "mt5" or (
        feed_choice == "auto"
        and (
            broker_choice == "mt5" or instrument.asset_class in (AssetClass.FOREX, AssetClass.METAL)
        )
    )
    if use_mt5:
        return MT5LiveFeed(symbol=instrument.symbol, timeframe=timeframe)
    resolved_binance = (
        binance_symbol if binance_symbol != "AUTO" else f"{instrument.base_currency.upper()}USDT"
    )
    return BinanceLiveFeed(
        symbol=instrument.symbol,
        binance_symbol=resolved_binance,
        timeframe=timeframe,
    )


def _resample_to_1h(bars: list[Candle], strategy_cfg: StrategyConfig) -> list[Candle]:
    if not bars or bars[0].timeframe == Timeframe.H1:
        return bars
    resampler = ClosedBarResampler(
        target_tf=Timeframe.H1,
        anchor_tz=strategy_cfg.timeframes.session_anchor_tz,
        anchor_hour=strategy_cfg.timeframes.session_anchor_hour,
    )
    out: list[Candle] = []
    for b in bars:
        c = resampler.update(b)
        if c is not None:
            out.append(c)
    return out


def _add_common_args(subparser: argparse.ArgumentParser, *, data_required: bool = True) -> None:
    subparser.add_argument(
        "--data",
        type=Path,
        required=data_required,
        default=None,
        help="OHLCV CSV/Parquet file (omit when using --live).",
    )
    subparser.add_argument(
        "--symbol", type=str, required=True, help="Symbol (e.g. XAUUSD, BTCUSD)."
    )
    subparser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/strategy_default.toml"),
        help="Path to strategy TOML config.",
    )
    subparser.add_argument(
        "--instruments",
        type=Path,
        default=Path("configs/instruments.toml"),
        help="Path to instruments TOML registry.",
    )
    subparser.add_argument("--equity", type=float, default=10_000.0, help="Account equity.")
    subparser.add_argument("--source-tz", type=str, default="UTC", help="Naive timestamp TZ.")
    subparser.add_argument(
        "--filter",
        dest="filter_mode",
        choices=["none", "regime", "meta_ml"],
        default=None,
        help="Override Track 1 signal filter mode (none, regime, meta_ml).",
    )
    subparser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Override MetaLabelingFilter joblib/pickle path.",
    )


def _add_live_and_strategy_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--strategy",
        choices=["smc_mtf", "vol_breakout"],
        default="smc_mtf",
        help="Strategy engine: Track 1 (smc_mtf) or Track 3 (vol_breakout 1H/4H).",
    )
    subparser.add_argument(
        "--exit-mode",
        choices=["fixed_2_5r", "atr_trailing"],
        default="fixed_2_5r",
        help="Track 3 vol_breakout exit mode (default: fixed_2_5r).",
    )
    subparser.add_argument(
        "--live",
        action="store_true",
        help="Poll live closed bars (MT5 for FX/Gold, Binance REST for Crypto).",
    )
    subparser.add_argument(
        "--feed",
        choices=["auto", "binance", "mt5"],
        default="auto",
        help="Live data feed source (default: auto by broker/asset class).",
    )
    subparser.add_argument(
        "--binance-symbol",
        type=str,
        default="AUTO",
        help="Binance symbol for --live mode (default: AUTO -> <BASE>USDT).",
    )
    subparser.add_argument(
        "--warmup-bars",
        type=int,
        default=250,
        help="Initial closed bars fetched to warm up HTF indicators in --live mode.",
    )
    subparser.add_argument(
        "--poll-seconds",
        type=int,
        default=0,
        help="Polling interval seconds (0 = align to xx:00:05 UTC for 1H vol_breakout, else 60s).",
    )
    subparser.add_argument(
        "--max-polls",
        type=int,
        default=0,
        help="Stop after N poll cycles in --live mode (0 = run indefinitely).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratum",
        description="Stratum — Deterministic Multi-Timeframe Quantitative Trading Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Level 1: scan (read-only alert / dry-run, file or live polling)
    scan = sub.add_parser("scan", help="Level 1: Scan OHLCV or live feed for signals.")
    _add_common_args(scan, data_required=False)
    _add_live_and_strategy_args(scan)
    scan.add_argument("--notify", action="store_true", help="Send signals to Telegram/Discord env.")

    # Level 2: backtest
    bt = sub.add_parser("backtest", help="Level 2: Event-driven backtest on OHLCV CSV/Parquet.")
    _add_common_args(bt, data_required=True)
    bt.add_argument("--spread-points", type=float, default=0.0, help="Default spread in points.")
    bt.add_argument("--slippage-points", type=float, default=0.0, help="SL slippage in points.")
    bt.add_argument("--commission", type=float, default=0.0, help="Round-turn commission per lot.")
    bt.add_argument("--max-pending-bars", type=int, default=48, help="Pending order expiry bars.")
    bt.add_argument("--out-csv", type=Path, default=None, help="Optional ML-ready trades CSV path.")
    bt.add_argument(
        "--out-parquet",
        type=Path,
        default=None,
        help="Optional ML-ready trades Parquet path (requires pyarrow).",
    )

    # Level 3: run (paper / demo execution runner, file or live polling)
    run = sub.add_parser(
        "run",
        help="Level 3: Run ExecutionRunner with SafetyGuardrails and persistent SQLiteStateStore.",
    )
    _add_common_args(run, data_required=False)
    _add_live_and_strategy_args(run)
    run.add_argument(
        "--broker",
        choices=["paper", "mt5"],
        default="paper",
        help="Broker adapter (default: paper).",
    )
    run.add_argument(
        "--mode",
        choices=["DRY_RUN", "DEMO_ONLY", "LIVE"],
        default=None,
        help="Override guardrails.execution_mode (LIVE still requires STRATUM_ALLOW_LIVE=true).",
    )
    run.add_argument(
        "--state-db",
        type=Path,
        default=Path("artifacts/stratum_state.sqlite3"),
        help="Path to SQLiteStateStore database.",
    )
    run.add_argument("--notify", action="store_true", help="Send webhook alerts via env vars.")
    return parser


def _sleep_poll(poll_seconds: int, *, hourly_align: bool) -> None:
    if poll_seconds > 0:
        time.sleep(poll_seconds)
    elif hourly_align:
        time.sleep(seconds_until_next_hour_boundary(buffer_seconds=5))
    else:
        time.sleep(60)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    strategy_cfg = load_strategy_config(args.config)
    strategy_cfg = _apply_filter_overrides(strategy_cfg, args.filter_mode, args.model_path)
    instruments = load_instruments(args.instruments)
    symbol_key = args.symbol.upper()
    if symbol_key not in instruments:
        print(f"Error: symbol {symbol_key!r} not found in {args.instruments}", file=sys.stderr)
        return 2

    instrument = instruments[symbol_key]
    signal_filter = build_signal_filter(strategy_cfg.filter)

    if args.command == "scan":
        notifier = _build_notifier_from_env() if args.notify else NullNotifier()
        if args.strategy == "vol_breakout":
            vb_cfg = VolBreakoutConfig(exit_mode=BreakoutExitMode(args.exit_mode))
            vb_strat = VolBreakoutStrategy(instrument=instrument, config=vb_cfg)

            if args.live:
                feed = _select_live_feed(
                    feed_choice=args.feed,
                    broker_choice="paper",
                    instrument=instrument,
                    timeframe=Timeframe.H1,
                    binance_symbol=args.binance_symbol,
                )
                warmup = feed.fetch_closed_bars(limit=args.warmup_bars)
                for b in warmup:
                    vb_strat.on_1h_bar(b)
                print(
                    f"Live Track 3 scan warmed up with {len(warmup)} closed 1H bars "
                    f"(symbol={symbol_key}, exit={vb_cfg.exit_mode.value})."
                )
                polls = 0
                while args.max_polls == 0 or polls < args.max_polls:
                    polls += 1
                    for b in feed.poll_new_closed_bars():
                        sig = vb_strat.on_1h_bar(b)
                        if sig is not None:
                            msg = (
                                f"[Track 3] {sig.symbol} {sig.side.value} @ {sig.reference_entry} "
                                f"SL={sig.stop_loss} TP={sig.take_profit} "
                                f"(ATR_ratio={sig.prev_atr_ratio})"
                            )
                            print(msg)
                            notifier.send_alert("Track 3 Breakout Signal", msg)
                    if args.max_polls == 0 or polls < args.max_polls:
                        _sleep_poll(args.poll_seconds, hourly_align=True)
                return 0

            if args.data is None:
                print("Error: --data is required when --live is not set.", file=sys.stderr)
                return 2

            raw_bars = load_ohlcv(
                args.data,
                symbol=symbol_key,
                timeframe=strategy_cfg.timeframes.minor,
                source_tz=args.source_tz,
            )
            h1_bars = _resample_to_1h(raw_bars, strategy_cfg)
            emitted = 0
            for b in h1_bars:
                sig = vb_strat.on_1h_bar(b)
                if sig is not None:
                    emitted += 1
                    print(
                        f"[Track 3] {sig.created_at.isoformat()} {sig.symbol} {sig.side.value} "
                        f"@ {sig.reference_entry} SL={sig.stop_loss} TP={sig.take_profit}"
                    )
            print(f"Track 3 scan complete: {len(h1_bars)} 1H bars, {emitted} signal(s) found.")
            return 0

        # Default Track 1 (smc_mtf) scan
        sm = MTFStateMachine(
            instrument=instrument,
            config=strategy_cfg,
            signal_filter=signal_filter,
            equity=args.equity,
        )
        if args.live:
            feed = _select_live_feed(
                feed_choice=args.feed,
                broker_choice="paper",
                instrument=instrument,
                timeframe=strategy_cfg.timeframes.minor,
                binance_symbol=args.binance_symbol,
            )
            warmup = feed.fetch_closed_bars(limit=args.warmup_bars)
            for b in warmup:
                sm.on_minor_bar(b)
            print(
                f"Live scan warmed up with {len(warmup)} closed bars "
                f"(filter={strategy_cfg.filter.mode.value})."
            )
            polls = 0
            while args.max_polls == 0 or polls < args.max_polls:
                polls += 1
                for b in feed.poll_new_closed_bars():
                    step = sm.on_minor_bar(b)
                    if step.signal is not None:
                        print(format_signal_text(step.signal))
                        notifier.send_signal(step.signal)
                if args.max_polls == 0 or polls < args.max_polls:
                    _sleep_poll(args.poll_seconds, hourly_align=False)
            return 0

        if args.data is None:
            print("Error: --data is required when --live is not set.", file=sys.stderr)
            return 2

        bars = load_ohlcv(
            args.data,
            symbol=symbol_key,
            timeframe=strategy_cfg.timeframes.minor,
            source_tz=args.source_tz,
        )
        emitted = 0
        for bar in bars:
            step = sm.on_minor_bar(bar)
            if step.signal is not None:
                emitted += 1
                print(format_signal_text(step.signal))
                notifier.send_signal(step.signal)
        print(
            f"Scan complete (filter={strategy_cfg.filter.mode.value}): "
            f"{len(bars)} bars processed, {emitted} signal(s) found."
        )
        return 0

    if args.command == "backtest":
        bars = load_ohlcv(
            args.data,
            symbol=symbol_key,
            timeframe=strategy_cfg.timeframes.minor,
            source_tz=args.source_tz,
        )
        bt_cfg = BacktestConfig(
            initial_equity=args.equity,
            default_spread_points=args.spread_points,
            sl_slippage_points=args.slippage_points,
            commission_per_lot_round_turn=args.commission,
            max_pending_bars=args.max_pending_bars,
        )
        engine = EventDrivenBacktester(
            instrument=instrument,
            strategy_config=strategy_cfg,
            backtest_config=bt_cfg,
            signal_filter=signal_filter,
        )
        result = engine.run(bars)
        print(format_metrics_summary(result.metrics))

        if args.out_csv is not None:
            export_trades_csv(result.trades, args.out_csv)
            print(f"Exported ML-ready CSV -> {args.out_csv}")
        if args.out_parquet is not None:
            export_trades_parquet(result.trades, args.out_parquet)
            print(f"Exported ML-ready Parquet -> {args.out_parquet}")
        return 0

    if args.command == "run":
        if args.mode is not None:
            strategy_cfg = strategy_cfg.model_copy(
                update={
                    "guardrails": strategy_cfg.guardrails.model_copy(
                        update={"execution_mode": ExecutionMode(args.mode)}
                    )
                }
            )
        notifier = _build_notifier_from_env() if args.notify else NullNotifier()
        store = SQLiteStateStore(args.state_db)
        broker = (
            PaperAdapter(initial_equity=args.equity, is_demo=True)
            if args.broker == "paper"
            else MT5Adapter(
                require_demo=strategy_cfg.guardrails.execution_mode != ExecutionMode.LIVE
            )
        )
        broker.connect()
        try:
            if args.strategy == "vol_breakout":
                vb_cfg = VolBreakoutConfig(exit_mode=BreakoutExitMode(args.exit_mode))
                t3_runner = Track3ExecutionRunner(
                    instrument=instrument,
                    strategy_config=strategy_cfg,
                    broker=broker,
                    state_store=store,
                    breakout_config=vb_cfg,
                    notifier=notifier,
                )
                recon = t3_runner.startup_reconcile()
                print(
                    f"Track 3 reconciliation (magic={recon.magic_number}, "
                    f"mode={strategy_cfg.guardrails.execution_mode.value}, "
                    f"exit={vb_cfg.exit_mode.value}): "
                    f"{len(recon.bot_pending_orders)} pending, "
                    f"{len(recon.bot_open_positions)} open positions."
                )
                if args.live:
                    feed = _select_live_feed(
                        feed_choice=args.feed,
                        broker_choice=args.broker,
                        instrument=instrument,
                        timeframe=Timeframe.H1,
                        binance_symbol=args.binance_symbol,
                    )
                    warmup = feed.fetch_closed_bars(limit=args.warmup_bars)
                    for b in warmup:
                        t3_runner.warmup_bar(b)
                    print(
                        f"Live Track 3 runner warmed up with {len(warmup)} closed 1H bars. "
                        f"Waiting for hourly close (xx:00:05 UTC)..."
                    )
                    polls = 0
                    while args.max_polls == 0 or polls < args.max_polls:
                        polls += 1
                        for b in feed.poll_new_closed_bars():
                            t3_runner.on_closed_1h_bar(b)
                        if args.max_polls == 0 or polls < args.max_polls:
                            _sleep_poll(args.poll_seconds, hourly_align=True)
                    return 0

                if args.data is None:
                    print("Error: --data is required when --live is not set.", file=sys.stderr)
                    return 2

                raw_bars = load_ohlcv(
                    args.data,
                    symbol=symbol_key,
                    timeframe=strategy_cfg.timeframes.minor,
                    source_tz=args.source_tz,
                )
                h1_bars = _resample_to_1h(raw_bars, strategy_cfg)
                placed_count = 0
                for b in h1_bars:
                    t3_res = t3_runner.on_closed_1h_bar(b)
                    if t3_res.placed_order is not None:
                        placed_count += 1
                print(
                    f"Track 3 run complete (mode={strategy_cfg.guardrails.execution_mode.value}): "
                    f"{len(h1_bars)} 1H bars processed, {placed_count} order(s) placed."
                )
                return 0

            # Default Track 1 (smc_mtf) runner
            runner = ExecutionRunner(
                instrument=instrument,
                strategy_config=strategy_cfg,
                broker=broker,
                state_store=store,
                signal_filter=signal_filter,
                notifier=notifier,
            )
            recon = runner.startup_reconcile()
            print(
                f"Startup reconciliation (magic={recon.magic_number}, "
                f"filter={strategy_cfg.filter.mode.value}): "
                f"{len(recon.bot_pending_orders)} pending, "
                f"{len(recon.bot_open_positions)} open positions."
            )
            if args.live:
                feed = _select_live_feed(
                    feed_choice=args.feed,
                    broker_choice=args.broker,
                    instrument=instrument,
                    timeframe=strategy_cfg.timeframes.minor,
                    binance_symbol=args.binance_symbol,
                )
                warmup = feed.fetch_closed_bars(limit=args.warmup_bars)
                for b in warmup:
                    runner.state_machine.on_minor_bar(b)
                print(
                    f"Live runner warmed up with {len(warmup)} bars "
                    f"(mode={strategy_cfg.guardrails.execution_mode.value})."
                )
                polls = 0
                while args.max_polls == 0 or polls < args.max_polls:
                    polls += 1
                    for b in feed.poll_new_closed_bars():
                        runner.on_closed_bar(b)
                    if args.max_polls == 0 or polls < args.max_polls:
                        _sleep_poll(args.poll_seconds, hourly_align=False)
                return 0

            if args.data is None:
                print("Error: --data is required when --live is not set.", file=sys.stderr)
                return 2

            bars = load_ohlcv(
                args.data,
                symbol=symbol_key,
                timeframe=strategy_cfg.timeframes.minor,
                source_tz=args.source_tz,
            )
            placed_count = 0
            for bar in bars:
                res = runner.on_closed_bar(bar)
                if res.placed_order is not None:
                    placed_count += 1
            print(
                f"Run complete (mode={strategy_cfg.guardrails.execution_mode.value}): "
                f"{len(bars)} bars processed, {placed_count} order(s) placed."
            )
        finally:
            broker.disconnect()
            store.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
