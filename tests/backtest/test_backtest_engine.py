"""Comprehensive unit tests for Level 2 Event-Driven Backtesting Engine."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from stratum.backtest import (
    BacktestConfig,
    CancelReason,
    EventDrivenBacktester,
    ExitReason,
    export_trades_csv,
    format_metrics_summary,
)
from stratum.cli import main as cli_main
from stratum.feeds import load_ohlcv_csv
from stratum.models import (
    Candle,
    EntryPOIMode,
    NewsEvent,
    NewsImpact,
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


def _usdjpy_setup_bars() -> tuple[list[Candle], list[Candle], list[Candle], datetime]:
    """Return `(h4_bars, h1_bars, m15_signal_bars, next_m15_open)` that emit the USD/JPY Buy Limit.

    Emitted signal at the close of the last bar in `m15_signal_bars`:
    - BUY_LIMIT at 160.504, SL 160.188, TP 161.483, BE zone 161.290-161.330, Lot 0.50.
    """
    base_day = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
    h4_bars = [
        _bar(Timeframe.H4, base_day + timedelta(hours=0), 159.2, 159.4, 158.8, 158.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=4), 158.9, 159.1, 158.2, 158.7),
        _bar(Timeframe.H4, base_day + timedelta(hours=8), 158.7, 160.1, 158.6, 159.9),
        _bar(Timeframe.H4, base_day + timedelta(hours=12), 159.9, 160.0, 159.3, 159.5),
        _bar(Timeframe.H4, base_day + timedelta(hours=16), 159.5, 161.483, 159.4, 161.350),
    ]
    h1_base = base_day + timedelta(hours=16)
    h1_bars = [
        _bar(Timeframe.H1, h1_base + timedelta(hours=0), 160.340, 160.380, 160.220, 160.260),
        _bar(Timeframe.H1, h1_base + timedelta(hours=1), 160.260, 160.900, 160.250, 160.880),
        _bar(Timeframe.H1, h1_base + timedelta(hours=2), 160.880, 161.483, 160.504, 161.420),
        _bar(Timeframe.H1, h1_base + timedelta(hours=3), 161.420, 161.440, 161.330, 161.380),
        _bar(Timeframe.H1, h1_base + timedelta(hours=4), 161.380, 161.390, 160.900, 160.950),
        _bar(Timeframe.H1, h1_base + timedelta(hours=5), 160.950, 161.290, 160.620, 160.650),
    ]
    m15_start = base_day + timedelta(hours=22)
    m15_signal_bars = [
        _bar(Timeframe.M15, m15_start + timedelta(minutes=0), 160.640, 160.650, 160.480, 160.520),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=15), 160.520, 160.530, 160.310, 160.400),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=30), 160.400, 160.470, 160.380, 160.450),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=45), 160.450, 160.460, 160.330, 160.340),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=60), 160.340, 160.360, 160.188, 160.330),
        _bar(Timeframe.M15, m15_start + timedelta(minutes=75), 160.330, 160.500, 160.320, 160.480),
    ]
    next_open = m15_start + timedelta(minutes=90)
    return h4_bars, h1_bars, m15_signal_bars, next_open


def _usdjpy_config() -> tuple[StrategyConfig, object]:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.CONTEXT_HTF},
        }
    )
    return cfg, instruments["USDJPY"]


def test_worst_case_intrabar_sl_beats_tp_and_applies_slippage() -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()

    # Bar +0: clean fill at 160.504 (low=160.490, high=160.700, does not hit SL or TP)
    # Bar +1: wild volatile bar touching BOTH SL (160.150 < 160.188) AND TP (161.600 > 161.483)
    # Worst-case rule MUST exit at SL - slippage (160.188 - 0.005 = 160.183)!
    extra = [
        _bar(Timeframe.M15, t_next, 160.560, 160.700, 160.490, 160.650),
        _bar(Timeframe.M15, t_next + timedelta(minutes=15), 160.650, 161.600, 160.150, 161.500),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        backtest_config=BacktestConfig(initial_equity=10_000.0, sl_slippage_points=5.0),
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == ExitReason.SL
    assert trade.exit_price == 160.183
    assert not trade.is_win
    assert trade.pnl_usd < 0.0
    assert trade.r_multiple < -1.0  # Slightly worse than -1R due to 5 points adverse slippage


def test_realistic_spread_prevents_unrealistic_limit_fill() -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()

    # Spread = 5 points (0.005 JPY; SL buffer = 0.008 -> RR = 97.9 / 32.4 = 3.02 >= 3.0).
    # Limit = 160.504 -> needs low <= 160.499 to fill!
    # Bar +0: low = 160.501 -> 160.501 + 0.005 = 160.506 > 160.504 (MUST NOT FILL)
    # Bar +1: low = 160.495 -> 160.495 + 0.005 = 160.500 <= 160.504 (FILLS!)
    # Bar +2: hits TP 161.483!
    extra = [
        _bar(Timeframe.M15, t_next, 160.580, 160.600, 160.501, 160.560),
        _bar(Timeframe.M15, t_next + timedelta(minutes=15), 160.560, 160.700, 160.495, 160.680),
        _bar(Timeframe.M15, t_next + timedelta(minutes=30), 160.680, 161.500, 160.650, 161.490),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        backtest_config=BacktestConfig(
            initial_equity=10_000.0,
            default_spread_points=5.0,
            allow_partial_close=False,
        ),
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.filled_at == extra[1].close_time_utc  # Filled on bar +1, NOT bar +0!
    assert trade.exit_reason == ExitReason.TP
    assert trade.is_win
    assert trade.r_multiple == pytest.approx(3.0, rel=0.03)


def test_missed_trade_auto_cancels_when_tp_hit_before_entry() -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()

    # Price rallies straight to TP 161.483 without dipping back to 160.504 -> MISSED_TRADE_TP_HIT
    extra = [
        _bar(Timeframe.M15, t_next, 160.600, 161.500, 160.580, 161.490),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        backtest_config=BacktestConfig(cancel_on_tp_before_fill=True),
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)

    assert len(result.trades) == 0
    assert len(result.cancelled_orders) == 1
    assert result.cancelled_orders[0].reason == CancelReason.MISSED_TRADE_TP_HIT


def test_be_trigger_and_partial_profit_at_opposing_htf_fvg() -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()

    # Bar +0: fills at 160.504
    # Bar +1: rallies into opposing 1H Bearish FVG (161.290-161.330) -> partial 50% + SL -> BE
    # Bar +2: reverses back down to 160.450 -> exits remaining 50% at BE (160.504)!
    extra = [
        _bar(Timeframe.M15, t_next, 160.560, 160.700, 160.490, 160.680),
        _bar(Timeframe.M15, t_next + timedelta(minutes=15), 160.680, 161.310, 160.650, 161.250),
        _bar(Timeframe.M15, t_next + timedelta(minutes=30), 161.250, 161.260, 160.450, 160.480),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        backtest_config=BacktestConfig(initial_equity=10_000.0, allow_partial_close=True),
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.be_triggered is True
    assert trade.partial_taken is True
    assert trade.partial_pnl_usd > 0.0
    assert trade.final_sl == 160.504
    assert trade.exit_reason == ExitReason.BE
    assert trade.exit_price == 160.504
    assert trade.pnl_usd == pytest.approx(trade.partial_pnl_usd, abs=0.05)
    assert trade.is_win is True


def test_news_blackout_cancels_pending_order_in_backtest() -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()

    # Pending order placed at t_next (close of signal bar).
    # Bar +0 closes at t_next + 15m; schedule NFP at t_next + 40m (25m away -> inside 30m cancel!)
    nfp_event = NewsEvent(
        event_id="nfp_bt",
        title="US Non-Farm Payrolls",
        currency="USD",
        impact=NewsImpact.HIGH,
        scheduled_at=t_next + timedelta(minutes=40),
    )
    extra = [
        _bar(Timeframe.M15, t_next, 160.600, 160.650, 160.550, 160.620),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        news_events=[nfp_event],
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)

    assert len(result.trades) == 0
    assert len(result.cancelled_orders) == 1
    assert result.cancelled_orders[0].reason == CancelReason.NEWS_BLACKOUT


def test_ml_ready_csv_export_data_loader_and_cli(tmp_path: Path) -> None:
    cfg, usdjpy = _usdjpy_config()
    h4, h1, m15, t_next = _usdjpy_setup_bars()
    extra = [
        _bar(Timeframe.M15, t_next, 160.560, 160.700, 160.490, 160.680),
        _bar(Timeframe.M15, t_next + timedelta(minutes=15), 160.680, 161.500, 160.650, 161.490),
    ]

    bt = EventDrivenBacktester(
        instrument=usdjpy,  # type: ignore[arg-type]
        strategy_config=cfg,
        use_internal_resampler=False,
    )
    result = bt.run([*m15, *extra], major_bars=h4, context_bars=h1)
    assert len(result.trades) == 1

    # Export ML-ready CSV and verify flattened feature & target columns
    out_csv = tmp_path / "trades.csv"
    export_trades_csv(result.trades, out_csv)
    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    row = rows[0]
    assert {"r_multiple", "pnl_usd", "exit_reason", "is_win"} <= set(row.keys())
    assert {"feat_fvg_size_atr", "feat_rr_ratio", "feat_session_id"} <= set(row.keys())
    assert row["exit_reason"] == "TP"
    assert row["is_win"] == "1"

    summary = format_metrics_summary(result.metrics)
    assert "Stratum SMC Backtest Summary" in summary

    # Verify zero-lookahead CSV loader + out-of-order rejection
    ohlcv_csv = tmp_path / "usdjpy_15m.csv"
    with ohlcv_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for b in m15:
            w.writerow([b.open_time_utc.isoformat(), b.open, b.high, b.low, b.close, b.volume])

    loaded = load_ohlcv_csv(ohlcv_csv, symbol="USDJPY", timeframe=Timeframe.M15)
    assert len(loaded) == len(m15)
    assert loaded[0].open_time_utc == m15[0].open_time_utc

    # Out-of-order CSV must fail closed
    bad_csv = tmp_path / "bad.csv"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close"])
        w.writerow(["2026-07-01T00:15:00+00:00", 160.5, 160.6, 160.4, 160.55])
        w.writerow(["2026-07-01T00:00:00+00:00", 160.5, 160.6, 160.4, 160.55])
    with pytest.raises(ValueError, match="strictly increasing"):
        load_ohlcv_csv(bad_csv, symbol="USDJPY", timeframe=Timeframe.M15)

    # CLI smoke test
    rc = cli_main(
        [
            "backtest",
            "--data",
            str(ohlcv_csv),
            "--symbol",
            "USDJPY",
            "--config",
            str(ROOT / "configs" / "strategy_default.toml"),
            "--instruments",
            str(ROOT / "configs" / "instruments.toml"),
            "--out-csv",
            str(tmp_path / "cli_trades.csv"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_trades.csv").exists()
