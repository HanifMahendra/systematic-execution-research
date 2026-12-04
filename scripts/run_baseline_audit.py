"""Run real-data baseline backtests (3 symbols x 3 entry_poi_mode) + Funnel & ML CSV Audit.

Strictly zero parameter tuning / zero curve-fitting: uses `configs/strategy_default.toml`
and `configs/instruments.toml` as-is with realistic spread & slippage assumptions.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from stratum.backtest import (
    BacktestConfig,
    CancelReason,
    EventDrivenBacktester,
    export_trades_csv,
)
from stratum.core.state_machine import MTFStateMachine
from stratum.feeds import load_ohlcv
from stratum.models import (
    EntryPOIMode,
    MTFPhase,
    StrategyConfig,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

SYMBOL_SPECS: list[tuple[str, str, float, float]] = [
    # (symbol, csv_name, spread_points, slippage_points)
    ("BTCUSD", "btcusd_15m.csv", 50.0, 20.0),
    ("USDJPY", "usdjpy_15m.csv", 15.0, 5.0),
    ("XAUUSD", "xauusd_15m.csv", 25.0, 10.0),
]

MODES = [EntryPOIMode.MINOR, EntryPOIMode.CONTEXT_HTF, EntryPOIMode.AUTO]


def _run_funnel_diagnostics(
    bars: list[Any],
    instrument: Any,
    strategy_cfg: StrategyConfig,
    spread_points: float,
) -> dict[str, Any]:
    """Read-only funnel instrumentation over the exact Level 1 MTFStateMachine."""
    sm = MTFStateMachine(
        instrument=instrument,
        config=strategy_cfg,
        equity=10_000.0,
        use_internal_resampler=True,
    )
    spread_price = spread_points * instrument.tick_size

    prev_phase = sm.phase
    prev_bos_at = None
    bos_events = 0
    bars_with_bias = 0
    zoom_in_entries = 0
    sweeps_in_zoom = 0
    signals_emitted = 0
    rejections: Counter[str] = Counter()
    phase_bar_counts: Counter[str] = Counter()

    for bar in bars:
        step = sm.on_minor_bar(bar, spread_price=spread_price)
        phase_bar_counts[step.phase.value] += 1

        if step.structure.active_wave is not None:
            bars_with_bias += 1
            if step.structure.active_wave.bos_confirmed_at != prev_bos_at:
                bos_events += 1
                prev_bos_at = step.structure.active_wave.bos_confirmed_at

        if prev_phase == MTFPhase.WAIT_MAJOR_POI_TOUCH and step.phase in (
            MTFPhase.ZOOM_IN_WAIT_SWEEP,
            MTFPhase.ZOOM_IN_WAIT_CONFIRMATION,
            MTFPhase.SIGNAL_READY,
        ):
            zoom_in_entries += 1

        if prev_phase == MTFPhase.ZOOM_IN_WAIT_SWEEP and step.phase in (
            MTFPhase.ZOOM_IN_WAIT_CONFIRMATION,
            MTFPhase.SIGNAL_READY,
        ):
            sweeps_in_zoom += 1

        if step.rejected_reason is not None:
            rejections[step.rejected_reason] += 1
        if step.signal is not None:
            signals_emitted += 1

        prev_phase = step.phase

    total_ctx_pois = len(sm.context_poi_tracker.zones)
    total_minor_pois = len(sm.minor_poi_tracker.zones)

    return {
        "total_bars": len(bars),
        "bars_with_4h_bias": bars_with_bias,
        "h4_bos_events": bos_events,
        "h1_context_pois_created": total_ctx_pois,
        "m15_minor_pois_created": total_minor_pois,
        "zoom_in_triggers": zoom_in_entries,
        "sweeps_during_zoom": sweeps_in_zoom,
        "rejections": dict(rejections),
        "signals_emitted": signals_emitted,
        "phase_bars": dict(phase_bar_counts),
    }


def _audit_ml_csv(csv_path: Path) -> dict[str, Any]:
    """Inspect ML-ready trade log CSV for NaN/inf/missing values and feature distributions."""
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    feat_cols = [c for c in fieldnames if c.startswith("feat_")]
    if not rows:
        return {"rows": 0, "feat_cols": feat_cols, "nan_or_inf": 0, "stats": {}}

    nan_or_inf = 0
    stats: dict[str, dict[str, float]] = {}
    for col in feat_cols:
        vals: list[float] = []
        for r in rows:
            raw = r.get(col, "")
            if raw == "" or raw is None:
                nan_or_inf += 1
                continue
            v = float(raw)
            if math.isnan(v) or math.isinf(v):
                nan_or_inf += 1
            else:
                vals.append(v)
        if vals:
            stats[col] = {
                "min": round(min(vals), 4),
                "median": round(statistics.median(vals), 4),
                "max": round(max(vals), 4),
            }

    win_count = sum(1 for r in rows if r.get("is_win") == "1")
    return {
        "rows": len(rows),
        "win_count": win_count,
        "feat_cols": feat_cols,
        "nan_or_inf": nan_or_inf,
        "stats": stats,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")

    all_results: list[dict[str, Any]] = []

    for symbol, csv_name, spread_pts, slip_pts in SYMBOL_SPECS:
        data_path = DATA_DIR / csv_name
        instrument = instruments[symbol]
        bars = load_ohlcv(data_path, symbol=symbol, timeframe=base_cfg.timeframes.minor)
        start_str = bars[0].open_time_utc.strftime("%Y-%m-%d")
        end_str = bars[-1].close_time_utc.strftime("%Y-%m-%d")

        print(f"\n==================== {symbol} ({len(bars)} bars: {start_str} -> {end_str}) ====================")

        for mode in MODES:
            cfg = StrategyConfig.model_validate(
                {
                    **base_cfg.model_dump(),
                    "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": mode.value},
                }
            )
            bt_cfg = BacktestConfig(
                initial_equity=10_000.0,
                default_spread_points=spread_pts,
                sl_slippage_points=slip_pts,
            )
            engine = EventDrivenBacktester(
                instrument=instrument,
                strategy_config=cfg,
                backtest_config=bt_cfg,
                use_internal_resampler=True,
            )
            res = engine.run(bars)
            m = res.metrics

            cancel_counts = Counter(c.reason.value for c in res.cancelled_orders)
            missed = cancel_counts.get(CancelReason.MISSED_TRADE_TP_HIT.value, 0)

            out_csv = ARTIFACTS_DIR / f"trades_{symbol.lower()}_{mode.value}.csv"
            export_trades_csv(res.trades, out_csv)

            funnel = _run_funnel_diagnostics(bars, instrument, cfg, spread_pts)
            ml_audit = _audit_ml_csv(out_csv)

            record = {
                "symbol": symbol,
                "mode": mode.value,
                "bars": len(bars),
                "date_range": f"{start_str} to {end_str}",
                "spread_points": spread_pts,
                "slippage_points": slip_pts,
                "total_signals": m.total_signals,
                "filled_trades": m.filled_trades,
                "wins": m.wins,
                "losses": m.losses,
                "breakevens": m.breakevens,
                "win_rate_pct": m.win_rate_pct,
                "expectancy_r": m.expectancy_r,
                "profit_factor": m.profit_factor,
                "max_drawdown_pct": m.max_drawdown_pct,
                "return_pct": m.return_pct,
                "missed_trades": missed,
                "cancelled_total": m.cancelled_orders,
                "cancel_breakdown": dict(cancel_counts),
                "funnel": funnel,
                "ml_audit": ml_audit,
                "csv_path": str(out_csv),
            }
            all_results.append(record)

            print(
                f"  [{mode.value:11s}] Signals={m.total_signals:3d} | Trades={m.filled_trades:3d} "
                f"(W:{m.wins} L:{m.losses} BE:{m.breakevens}) | WR={m.win_rate_pct:5.1f}% | "
                f"Exp={m.expectancy_r:+.3f}R | PF={m.profit_factor:5.2f} | "
                f"MaxDD={m.max_drawdown_pct:5.2f}% | Missed={missed} | Canc={m.cancelled_orders}"
            )
            print(
                f"               Funnel: 4H_BOS={funnel['h4_bos_events']} | "
                f"1H_POIs={funnel['h1_context_pois_created']} | "
                f"ZoomIn={funnel['zoom_in_triggers']} | "
                f"Sweeps={funnel['sweeps_during_zoom']} | "
                f"Rej={funnel['rejections']}"
            )

    summary_path = ARTIFACTS_DIR / "baseline_audit_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nFull JSON audit saved to {summary_path}")


if __name__ == "__main__":
    main()
