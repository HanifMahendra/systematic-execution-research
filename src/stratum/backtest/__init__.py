"""Level 2 — Event-driven bar-by-bar backtesting engine and ML-ready reporting."""

from stratum.backtest.metrics import compute_backtest_metrics
from stratum.backtest.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    CancelledOrder,
    CancelReason,
    ExitReason,
    SimulatedTrade,
)
from stratum.backtest.report import (
    build_ml_ready_rows,
    export_trades_csv,
    export_trades_parquet,
    format_metrics_summary,
)
from stratum.backtest.simulator import EventDrivenBacktester

__all__ = [
    "BacktestConfig",
    "BacktestMetrics",
    "BacktestResult",
    "CancelReason",
    "CancelledOrder",
    "EventDrivenBacktester",
    "ExitReason",
    "SimulatedTrade",
    "build_ml_ready_rows",
    "compute_backtest_metrics",
    "export_trades_csv",
    "export_trades_parquet",
    "format_metrics_summary",
]
