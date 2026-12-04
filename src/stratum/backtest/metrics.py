"""Performance metrics calculation for Level 2 backtesting."""

from __future__ import annotations

from collections.abc import Sequence

from stratum.backtest.models import BacktestMetrics, CancelledOrder, ExitReason, SimulatedTrade


def compute_backtest_metrics(
    *,
    initial_equity: float,
    trades: Sequence[SimulatedTrade],
    cancelled_orders: Sequence[CancelledOrder],
) -> BacktestMetrics:
    """Compute Win Rate, Expectancy (R), Profit Factor, and Max Drawdown (USD, %, R)."""
    filled = len(trades)
    cancelled = len(cancelled_orders)
    total_signals = filled + cancelled

    if filled == 0:
        return BacktestMetrics(
            total_signals=total_signals,
            filled_trades=0,
            cancelled_orders=cancelled,
            wins=0,
            losses=0,
            breakevens=0,
            win_rate_pct=0.0,
            avg_r=0.0,
            expectancy_r=0.0,
            profit_factor=0.0,
            total_pnl_usd=0.0,
            return_pct=0.0,
            max_drawdown_usd=0.0,
            max_drawdown_pct=0.0,
            max_drawdown_r=0.0,
            final_equity=round(initial_equity, 2),
        )

    wins = sum(1 for t in trades if t.is_win)
    breakevens = sum(1 for t in trades if t.exit_reason == ExitReason.BE and not t.is_win)
    losses = filled - wins - breakevens

    win_rate_pct = (wins / filled) * 100.0
    total_r = sum(t.r_multiple for t in trades)
    avg_r = total_r / filled

    gross_profit = sum(t.pnl_usd for t in trades if t.pnl_usd > 0.0)
    gross_loss = abs(sum(t.pnl_usd for t in trades if t.pnl_usd < 0.0))
    if gross_loss == 0.0:
        profit_factor = float("inf") if gross_profit > 0.0 else 0.0
    else:
        profit_factor = gross_profit / gross_loss

    equity = initial_equity
    peak_equity = initial_equity
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    cum_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0

    for t in trades:
        equity += t.pnl_usd
        if equity > peak_equity:
            peak_equity = equity
        dd_usd = peak_equity - equity
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        dd_pct = (dd_usd / peak_equity) * 100.0 if peak_equity > 0.0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        cum_r += t.r_multiple
        if cum_r > peak_r:
            peak_r = cum_r
        dd_r = peak_r - cum_r
        if dd_r > max_dd_r:
            max_dd_r = dd_r

    total_pnl_usd = equity - initial_equity
    return_pct = (total_pnl_usd / initial_equity) * 100.0

    return BacktestMetrics(
        total_signals=total_signals,
        filled_trades=filled,
        cancelled_orders=cancelled,
        wins=wins,
        losses=losses,
        breakevens=breakevens,
        win_rate_pct=round(win_rate_pct, 2),
        avg_r=round(avg_r, 4),
        expectancy_r=round(avg_r, 4),
        profit_factor=round(profit_factor, 4) if profit_factor != float("inf") else 999.0,
        total_pnl_usd=round(total_pnl_usd, 2),
        return_pct=round(return_pct, 2),
        max_drawdown_usd=round(max_dd_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        max_drawdown_r=round(max_dd_r, 4),
        final_equity=round(equity, 2),
    )
