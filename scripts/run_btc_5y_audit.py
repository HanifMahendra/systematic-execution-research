"""5-Year BTCUSD Multi-Regime Audit, Exit Breakdown & Matched Random-Entry Monte Carlo Baseline."""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from stratum.backtest import (
    BacktestConfig,
    EventDrivenBacktester,
    ExitReason,
    SimulatedTrade,
    export_trades_csv,
)
from stratum.core.filters import FilterDecision, SignalFilter
from stratum.feeds import load_ohlcv
from stratum.models import (
    Candle,
    EntryPOIMode,
    OrderSide,
    StrategyConfig,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "btcusd_15m_5y.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


class _SignalRecorderFilter(SignalFilter):
    """Pass-through filter that records every emitted TradeSignal for exact BE geometry."""

    def __init__(self) -> None:
        self.signals_by_id: dict[str, TradeSignal] = {}

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        self.signals_by_id[signal.signal_id] = signal
        return FilterDecision(allowed=True, reason="record_pass_through", score=1.0)


def _yearly_breakdown(trades: list[SimulatedTrade]) -> dict[str, dict[str, Any]]:
    by_year: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        by_year[str(t.filled_at.year)].append(t)

    out: dict[str, dict[str, Any]] = {}
    for yr in sorted(by_year.keys()):
        ts = by_year[yr]
        n = len(ts)
        wins = sum(1 for t in ts if t.is_win)
        losses = n - wins
        total_r = sum(t.r_multiple for t in ts)
        exp_r = total_r / n if n else 0.0
        pos_r = sum(t.r_multiple for t in ts if t.r_multiple > 0.0)
        neg_r = abs(sum(t.r_multiple for t in ts if t.r_multiple < 0.0))
        pf = (pos_r / neg_r) if neg_r > 0.0 else (999.0 if pos_r > 0.0 else 0.0)

        cum_r = 0.0
        peak_r = 0.0
        max_dd_r = 0.0
        for t in ts:
            cum_r += t.r_multiple
            if cum_r > peak_r:
                peak_r = cum_r
            dd = peak_r - cum_r
            if dd > max_dd_r:
                max_dd_r = dd

        out[yr] = {
            "trades": n,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
            "total_r": round(total_r, 2),
            "expectancy_r": round(exp_r, 3),
            "pf_r": round(pf, 2),
            "max_dd_r": round(max_dd_r, 2),
        }
    return out


def _exit_reason_breakdown(trades: list[SimulatedTrade]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        if t.exit_reason == ExitReason.TP:
            key = "Full_TP"
        elif t.exit_reason == ExitReason.BE and t.partial_taken:
            key = "Partial_Plus_BE"
        elif t.exit_reason == ExitReason.BE:
            key = "Flat_BE"
        else:
            key = "Full_SL"
        buckets[key].append(t)

    total = len(trades)
    out: dict[str, dict[str, Any]] = {}
    for key in ("Full_TP", "Partial_Plus_BE", "Flat_BE", "Full_SL"):
        ts = buckets.get(key, [])
        n = len(ts)
        if n == 0:
            out[key] = {"count": 0, "pct": 0.0, "avg_r": 0.0, "median_r": 0.0, "avg_planned_rr": 0.0}
            continue
        r_vals = [t.r_multiple for t in ts]
        rr_vals = [t.features.get("rr_ratio", 0.0) for t in ts]
        out[key] = {
            "count": n,
            "pct": round((n / total) * 100.0, 1) if total else 0.0,
            "avg_r": round(sum(r_vals) / n, 3),
            "median_r": round(statistics.median(r_vals), 3),
            "avg_planned_rr": round(sum(rr_vals) / n, 2),
        }
    return out


def _simulate_random_entry_mc(
    *,
    bars: list[Candle],
    trades: list[SimulatedTrade],
    signals_by_id: dict[str, TradeSignal],
    slippage_price: float,
    partial_pct: float = 0.5,
    seeds: int = 100,
) -> dict[str, Any]:
    """Matched Random-Entry Monte Carlo baseline with identical geometry and exit rules.

    For each real filled trade, extracts its exact `(side, sl_pct, tp_pct, be_pct)` and
    simulates entering at a random bar's open across the same 5-year series, applying the
    exact same worst-case intrabar SL-first, slippage, and 50% partial + BE logic.
    """
    if not trades:
        return {"seeds": seeds, "real_expectancy_r": 0.0, "percentile_rank": 0.0}

    n_bars = len(bars)
    opens = [b.open for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]

    # Precompute exact relative geometry for each real trade
    geometries: list[tuple[bool, float, float, float | None]] = []
    for t in trades:
        is_buy = t.side == OrderSide.BUY
        sl_pct = abs(t.entry_price - t.initial_sl) / t.entry_price
        tp_pct = abs(t.take_profit - t.entry_price) / t.entry_price
        sig = signals_by_id.get(t.signal_id)
        be_pct: float | None = None
        if sig is not None and sig.be_trigger_zone is not None:
            be_px = sig.be_trigger_zone.low if is_buy else sig.be_trigger_zone.high
            dist = (be_px - t.entry_price) if is_buy else (t.entry_price - be_px)
            if dist > 0.0:
                be_pct = dist / t.entry_price
        geometries.append((is_buy, sl_pct, tp_pct, be_pct))

    real_exp_r = sum(t.r_multiple for t in trades) / len(trades)
    rng = random.Random(20261204)
    seed_exps: list[float] = []
    max_start = n_bars - 250

    for _ in range(seeds):
        total_r = 0.0
        for is_buy, sl_pct, tp_pct, be_pct in geometries:
            idx = rng.randint(20, max_start)
            entry = opens[idx]
            sl_dist = entry * sl_pct
            if sl_dist <= 0.0:
                continue
            tp_dist = entry * tp_pct
            sl = (entry - sl_dist) if is_buy else (entry + sl_dist)
            tp = (entry + tp_dist) if is_buy else (entry - tp_dist)
            be_lvl = (
                ((entry + entry * be_pct) if is_buy else (entry - entry * be_pct))
                if be_pct is not None
                else None
            )

            cur_sl = sl
            be_active = False
            partial_r = 0.0
            rem_weight = 1.0
            trade_r = 0.0

            # Walk forward conservatively until exit (cap horizon at 2000 bars ~ 21 days)
            end_j = min(n_bars, idx + 2000)
            for j in range(idx, end_j):
                o_j = opens[j]
                h_j = highs[j]
                l_j = lows[j]

                if is_buy:
                    if j > idx and o_j <= cur_sl:
                        exit_px = o_j - slippage_price
                        trade_r = partial_r + rem_weight * ((exit_px - entry) / sl_dist)
                        break
                    if l_j <= cur_sl:
                        exit_px = cur_sl - slippage_price
                        trade_r = partial_r + rem_weight * ((exit_px - entry) / sl_dist)
                        break
                    if h_j >= tp:
                        trade_r = partial_r + rem_weight * ((tp - entry) / sl_dist)
                        break
                    if not be_active and be_lvl is not None and h_j >= be_lvl:
                        be_active = True
                        partial_r = partial_pct * ((be_lvl - entry) / sl_dist)
                        rem_weight = 1.0 - partial_pct
                        cur_sl = entry
                else:
                    if j > idx and o_j >= cur_sl:
                        exit_px = o_j + slippage_price
                        trade_r = partial_r + rem_weight * ((entry - exit_px) / sl_dist)
                        break
                    if h_j >= cur_sl:
                        exit_px = cur_sl + slippage_price
                        trade_r = partial_r + rem_weight * ((entry - exit_px) / sl_dist)
                        break
                    if l_j <= tp:
                        trade_r = partial_r + rem_weight * ((entry - tp) / sl_dist)
                        break
                    if not be_active and be_lvl is not None and l_j <= be_lvl:
                        be_active = True
                        partial_r = partial_pct * ((entry - be_lvl) / sl_dist)
                        rem_weight = 1.0 - partial_pct
                        cur_sl = entry

            total_r += trade_r
        seed_exps.append(total_r / len(geometries))

    seed_exps.sort()
    p5 = seed_exps[int(0.05 * seeds)]
    med = statistics.median(seed_exps)
    p95 = seed_exps[min(seeds - 1, int(0.95 * seeds))]
    pct_rank = (sum(1 for x in seed_exps if x < real_exp_r) / seeds) * 100.0

    return {
        "seeds": seeds,
        "real_expectancy_r": round(real_exp_r, 4),
        "random_p5_r": round(p5, 4),
        "random_median_r": round(med, 4),
        "random_p95_r": round(p95, 4),
        "smc_percentile_rank": round(pct_rank, 1),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    bars = load_ohlcv(DATA_PATH, symbol="BTCUSD", timeframe=base_cfg.timeframes.minor)

    print(
        f"Loaded {len(bars)} BTCUSD 15M bars "
        f"({bars[0].open_time_utc.strftime('%Y-%m-%d')} -> "
        f"{bars[-1].close_time_utc.strftime('%Y-%m-%d')})"
    )

    report: dict[str, Any] = {}

    for mode in (EntryPOIMode.MINOR, EntryPOIMode.AUTO):
        cfg = StrategyConfig.model_validate(
            {
                **base_cfg.model_dump(),
                "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": mode.value},
            }
        )
        recorder = _SignalRecorderFilter()
        bt_cfg = BacktestConfig(
            initial_equity=10_000.0,
            default_spread_points=50.0,
            sl_slippage_points=20.0,
        )
        engine = EventDrivenBacktester(
            instrument=btcusd,
            strategy_config=cfg,
            backtest_config=bt_cfg,
            signal_filter=recorder,
            use_internal_resampler=True,
        )
        res = engine.run(bars)
        m = res.metrics

        out_csv = ARTIFACTS_DIR / f"trades_btcusd_5y_{mode.value}.csv"
        export_trades_csv(res.trades, out_csv)

        yearly = _yearly_breakdown(res.trades)
        exits = _exit_reason_breakdown(res.trades)
        mc = _simulate_random_entry_mc(
            bars=bars,
            trades=res.trades,
            signals_by_id=recorder.signals_by_id,
            slippage_price=20.0 * btcusd.tick_size,
            partial_pct=cfg.risk.partial_close_pct,
            seeds=100,
        )

        report[mode.value] = {
            "overall": m.model_dump(),
            "yearly": yearly,
            "exit_breakdown": exits,
            "random_entry_mc": mc,
            "csv_path": str(out_csv),
        }

        print(f"\n================ BTCUSD 5Y [{mode.value}] ================")
        print(
            f"Overall: Trades={m.filled_trades} (W:{m.wins} L:{m.losses}) | WR={m.win_rate_pct:.1f}% "
            f"| Exp={m.expectancy_r:+.3f}R | PF={m.profit_factor:.2f} | MaxDD={m.max_drawdown_pct:.2f}% "
            f"| Return={m.return_pct:+.1f}%"
        )
        print("Yearly:")
        for yr, ys in yearly.items():
            print(
                f"  {yr}: Trades={ys['trades']:3d} | WR={ys['win_rate_pct']:5.1f}% | "
                f"Exp={ys['expectancy_r']:+.3f}R | TotalR={ys['total_r']:+6.2f}R | "
                f"PF={ys['pf_r']:5.2f} | MaxDD={ys['max_dd_r']:5.2f}R"
            )
        print("Exit Breakdown:")
        for k, ex in exits.items():
            print(
                f"  {k:16s}: {ex['count']:3d} ({ex['pct']:5.1f}%) | "
                f"AvgR={ex['avg_r']:+.3f}R | MedR={ex['median_r']:+.3f}R | "
                f"AvgPlannedRR={ex['avg_planned_rr']:.1f}x"
            )
        print(
            f"Random-Entry MC ({mc['seeds']} seeds): "
            f"SMC={mc['real_expectancy_r']:+.4f}R vs "
            f"Random[p5={mc['random_p5_r']:+.4f}R, med={mc['random_median_r']:+.4f}R, "
            f"p95={mc['random_p95_r']:+.4f}R] -> SMC Percentile = {mc['smc_percentile_rank']:.1f}%"
        )

    out_json = ARTIFACTS_DIR / "btc_5y_audit_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full 5Y audit JSON to {out_json}")


if __name__ == "__main__":
    main()
