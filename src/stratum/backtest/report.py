"""ML-ready trade log exporter (CSV & Parquet) and performance summary formatter."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stratum.backtest.models import BacktestMetrics, SimulatedTrade

_BASE_COLUMNS = [
    "signal_id",
    "symbol",
    "side",
    "confirmation",
    "placed_at",
    "filled_at",
    "exited_at",
    "entry_price",
    "initial_sl",
    "final_sl",
    "take_profit",
    "exit_price",
    "lot_size",
    "be_triggered",
    "partial_taken",
    "partial_pnl_usd",
    "gross_pnl_usd",
    "commission_usd",
    "pnl_usd",
    "r_multiple",
    "exit_reason",
    "is_win",
]


def build_ml_ready_rows(trades: Sequence[SimulatedTrade]) -> tuple[list[str], list[dict[str, Any]]]:
    """Flatten `trade.features` into `feat_<key>` columns alongside ML target columns."""
    feature_keys = sorted({k for t in trades for k in t.features})
    feat_columns = [f"feat_{k}" for k in feature_keys]
    columns = [*_BASE_COLUMNS, *feat_columns]

    rows: list[dict[str, Any]] = []
    for t in trades:
        row: dict[str, Any] = {
            "signal_id": t.signal_id,
            "symbol": t.symbol,
            "side": t.side.value,
            "confirmation": t.confirmation.value,
            "placed_at": t.placed_at.isoformat(),
            "filled_at": t.filled_at.isoformat(),
            "exited_at": t.exited_at.isoformat(),
            "entry_price": t.entry_price,
            "initial_sl": t.initial_sl,
            "final_sl": t.final_sl,
            "take_profit": t.take_profit,
            "exit_price": t.exit_price,
            "lot_size": t.lot_size,
            "be_triggered": t.be_triggered,
            "partial_taken": t.partial_taken,
            "partial_pnl_usd": t.partial_pnl_usd,
            "gross_pnl_usd": t.gross_pnl_usd,
            "commission_usd": t.commission_usd,
            "pnl_usd": t.pnl_usd,
            "r_multiple": t.r_multiple,
            "exit_reason": t.exit_reason.value,
            "is_win": int(t.is_win),
        }
        for k in feature_keys:
            row[f"feat_{k}"] = t.features.get(k, "")
        rows.append(row)

    return columns, rows


def export_trades_csv(trades: Sequence[SimulatedTrade], output_path: Path) -> Path:
    """Export flattened ML-ready trade log to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns, rows = build_ml_ready_rows(trades)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def export_trades_parquet(trades: Sequence[SimulatedTrade], output_path: Path) -> Path:
    """Export flattened ML-ready trade log to Parquet (requires optional `pyarrow`)."""
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Writing Parquet requires `pyarrow`. Install optional extra: `pip install -e .[data]`."
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns, rows = build_ml_ready_rows(trades)
    table_data: dict[str, list[Any]] = {col: [r.get(col) for r in rows] for col in columns}
    table = pa.table(table_data)
    pq.write_table(table, output_path)
    return output_path


def format_metrics_summary(metrics: BacktestMetrics) -> str:
    """Return compact human-readable backtest summary."""
    lines = [
        "=== Stratum SMC Backtest Summary ===",
        f"Signals      : {metrics.total_signals} "
        f"(Filled: {metrics.filled_trades}, Cancelled: {metrics.cancelled_orders})",
        f"Outcomes     : {metrics.wins}W / {metrics.losses}L / {metrics.breakevens}BE "
        f"(Win Rate: {metrics.win_rate_pct:.2f}%)",
        f"Expectancy   : {metrics.expectancy_r:+.4f} R  |  "
        f"Profit Factor: {metrics.profit_factor:.2f}",
        f"Net PnL      : ${metrics.total_pnl_usd:+.2f} ({metrics.return_pct:+.2f}%)  |  "
        f"Final Equity: ${metrics.final_equity:.2f}",
        f"Max Drawdown : ${metrics.max_drawdown_usd:.2f} "
        f"({metrics.max_drawdown_pct:.2f}% / {metrics.max_drawdown_r:.2f} R)",
    ]
    return "\n".join(lines)
