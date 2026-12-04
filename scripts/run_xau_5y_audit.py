"""Cross-Asset 5-Year XAUUSD Audit (V0_baseline, mode='minor', zero tuning) + 500-Seed MC Edge Gate."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import UTC, datetime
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
    Timeframe,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_5M_CSV = (
    ROOT.parent / "SelfImprovingAiTradingAgent" / "data" / "xauusd_5m.csv"
)
OUT_15M_CSV = ROOT / "data" / "xauusd_5y_15m.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


class _SignalRecorderFilter(SignalFilter):
    def __init__(self) -> None:
        self.signals_by_id: dict[str, TradeSignal] = {}

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        self.signals_by_id[signal.signal_id] = signal
        return FilterDecision(allowed=True, reason="record_pass_through", score=1.0)


def resample_5m_to_15m_csv(src: Path, dst: Path) -> int:
    """Resample validated UTC 5M HistData CSV into strict 15M UTC CSV."""
    buckets: dict[datetime, list[float]] = {}
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ts = datetime.fromisoformat(row["timestamp"]).astimezone(UTC)
            b_open = ts.replace(minute=(ts.minute // 15) * 15, second=0, microsecond=0)
            o = float(row["open"])
            h = float(row["high"])
            low = float(row["low"])
            c = float(row["close"])
            v = float(row.get("volume") or 0.0)
            if min(o, h, low, c) <= 0.0:
                continue
            if b_open not in buckets:
                buckets[b_open] = [o, max(h, o, c), min(low, o, c), c, max(v, 0.0)]
            else:
                acc = buckets[b_open]
                acc[1] = max(acc[1], h, o, c)
                acc[2] = min(acc[2], low, o, c)
                acc[3] = c
                acc[4] += max(v, 0.0)

    dst.parent.mkdir(parents=True, exist_ok=True)
    sorted_keys = sorted(buckets.keys())
    with dst.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for ts in sorted_keys:
            o, h, low, c, v = buckets[ts]
            w.writerow([ts.isoformat(), f"{o:.3f}", f"{h:.3f}", f"{low:.3f}", f"{c:.3f}", f"{v:.2f}"])
    return len(sorted_keys)


def _summarize(trades: list[SimulatedTrade]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "pf_r": 0.0,
            "max_dd_r": 0.0,
        }
    wins = sum(1 for t in trades if t.is_win)
    losses = n - wins
    total_r = sum(t.r_multiple for t in trades)
    pos_r = sum(t.r_multiple for t in trades if t.r_multiple > 0.0)
    neg_r = abs(sum(t.r_multiple for t in trades if t.r_multiple < 0.0))
    pf = (pos_r / neg_r) if neg_r > 0.0 else (999.0 if pos_r > 0.0 else 0.0)

    cum_r = 0.0
    peak_r = 0.0
    max_dd = 0.0
    for t in trades:
        cum_r += t.r_multiple
        if cum_r > peak_r:
            peak_r = cum_r
        dd = peak_r - cum_r
        if dd > max_dd:
            max_dd = dd

    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / n) * 100.0, 1),
        "expectancy_r": round(total_r / n, 4),
        "total_r": round(total_r, 2),
        "pf_r": round(pf, 2),
        "max_dd_r": round(max_dd, 2),
    }


def _exit_breakdown(trades: list[SimulatedTrade]) -> dict[str, dict[str, Any]]:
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
            out[key] = {"count": 0, "pct": 0.0, "avg_r": 0.0, "median_r": 0.0}
            continue
        r_vals = [t.r_multiple for t in ts]
        out[key] = {
            "count": n,
            "pct": round((n / total) * 100.0, 1) if total else 0.0,
            "avg_r": round(sum(r_vals) / n, 3),
            "median_r": round(statistics.median(r_vals), 3),
        }
    return out


def _random_entry_mc_500(
    *,
    bars: list[Candle],
    trades: list[SimulatedTrade],
    signals_by_id: dict[str, TradeSignal],
    slippage_price: float,
    partial_pct: float = 0.5,
    seeds: int = 500,
    seed_offset: int = 0,
) -> dict[str, Any]:
    if not trades or len(bars) < 300:
        return {"seeds": seeds, "real_expectancy_r": 0.0, "smc_percentile_rank": 0.0}

    n_bars = len(bars)
    opens = [b.open for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]

    geoms: list[tuple[bool, float, float, float | None]] = []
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
        geoms.append((is_buy, sl_pct, tp_pct, be_pct))

    real_exp = sum(t.r_multiple for t in trades) / len(trades)
    rng = random.Random(20261204 + seed_offset)
    max_start = n_bars - 250
    seed_exps: list[float] = []

    for _ in range(seeds):
        tot_r = 0.0
        for is_buy, sl_pct, tp_pct, be_pct in geoms:
            idx = rng.randint(20, max_start)
            entry = opens[idx]
            sl_dist = entry * sl_pct
            if sl_dist <= 0.0:
                continue
            sl = (entry - sl_dist) if is_buy else (entry + sl_dist)
            tp = (entry + entry * tp_pct) if is_buy else (entry - entry * tp_pct)
            be_lvl = (
                ((entry + entry * be_pct) if is_buy else (entry - entry * be_pct))
                if be_pct is not None
                else None
            )

            cur_sl = sl
            be_active = False
            partial_r = 0.0
            rem_w = 1.0
            tr_r = 0.0
            end_j = min(n_bars, idx + 2000)

            for j in range(idx, end_j):
                o_j = opens[j]
                h_j = highs[j]
                l_j = lows[j]
                if is_buy:
                    if j > idx and o_j <= cur_sl:
                        tr_r = partial_r + rem_w * (((o_j - slippage_price) - entry) / sl_dist)
                        break
                    if l_j <= cur_sl:
                        tr_r = partial_r + rem_w * (((cur_sl - slippage_price) - entry) / sl_dist)
                        break
                    if h_j >= tp:
                        tr_r = partial_r + rem_w * ((tp - entry) / sl_dist)
                        break
                    if not be_active and be_lvl is not None and h_j >= be_lvl:
                        be_active = True
                        cur_sl = entry
                        partial_r = partial_pct * ((be_lvl - entry) / sl_dist)
                        rem_w = 1.0 - partial_pct
                else:
                    if j > idx and o_j >= cur_sl:
                        tr_r = partial_r + rem_w * ((entry - (o_j + slippage_price)) / sl_dist)
                        break
                    if h_j >= cur_sl:
                        tr_r = partial_r + rem_w * ((entry - (cur_sl + slippage_price)) / sl_dist)
                        break
                    if l_j <= tp:
                        tr_r = partial_r + rem_w * ((entry - tp) / sl_dist)
                        break
                    if not be_active and be_lvl is not None and l_j <= be_lvl:
                        be_active = True
                        cur_sl = entry
                        partial_r = partial_pct * ((entry - be_lvl) / sl_dist)
                        rem_w = 1.0 - partial_pct
            tot_r += tr_r
        seed_exps.append(tot_r / len(geoms))

    seed_exps.sort()
    p5 = seed_exps[int(0.05 * seeds)]
    med = statistics.median(seed_exps)
    p95 = seed_exps[min(seeds - 1, int(0.95 * seeds))]
    pct_rank = (sum(1 for x in seed_exps if x < real_exp) / seeds) * 100.0
    return {
        "seeds": seeds,
        "real_expectancy_r": round(real_exp, 4),
        "random_p5_r": round(p5, 4),
        "random_median_r": round(med, 4),
        "random_p95_r": round(p95, 4),
        "smc_percentile_rank": round(pct_rank, 1),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Resampling {SRC_5M_CSV.name} -> {OUT_15M_CSV.name}...")
    n_15m = resample_5m_to_15m_csv(SRC_5M_CSV, OUT_15M_CSV)
    bars = load_ohlcv(OUT_15M_CSV, symbol="XAUUSD", timeframe=Timeframe.M15)
    assert len(bars) == n_15m
    print(
        f"  OK: {len(bars)} XAUUSD 15M bars "
        f"({bars[0].open_time_utc.strftime('%Y-%m-%d')} -> "
        f"{bars[-1].close_time_utc.strftime('%Y-%m-%d')})"
    )

    print("[2/3] Running V0_baseline (mode='minor', spread=25pts, slip=10pts, zero tuning)...")
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    xauusd = load_instruments(ROOT / "configs" / "instruments.toml")["XAUUSD"]
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.MINOR.value},
        }
    )
    recorder = _SignalRecorderFilter()
    engine = EventDrivenBacktester(
        instrument=xauusd,
        strategy_config=cfg,
        backtest_config=BacktestConfig(
            initial_equity=10_000.0,
            default_spread_points=25.0,
            sl_slippage_points=10.0,
        ),
        signal_filter=recorder,
        use_internal_resampler=True,
    )
    res = engine.run(bars)
    m = res.metrics

    out_csv = ARTIFACTS_DIR / "trades_xauusd_5y_minor.csv"
    export_trades_csv(res.trades, out_csv)

    # Check ML CSV cleanliness
    nan_count = 0
    for t in res.trades:
        for v in t.features.values():
            if math.isnan(v) or math.isinf(v):
                nan_count += 1

    is_trades = [t for t in res.trades if t.filled_at.year <= 2024]
    is_22_24 = [t for t in res.trades if 2022 <= t.filled_at.year <= 2024]
    oos_trades = [t for t in res.trades if t.filled_at.year >= 2025]

    by_yr: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in res.trades:
        by_yr[str(t.filled_at.year)].append(t)

    is_sum = _summarize(is_trades)
    is_22_24_sum = _summarize(is_22_24)
    oos_sum = _summarize(oos_trades)
    yr_sum = {yr: _summarize(by_yr[yr]) for yr in sorted(by_yr.keys())}
    exits = _exit_breakdown(res.trades)

    print(
        f"\nOverall XAUUSD (2021-2026): Trades={m.filled_trades} (W:{m.wins} L:{m.losses}) | "
        f"WR={m.win_rate_pct:.1f}% | Exp={m.expectancy_r:+.4f}R | PF={m.profit_factor:.2f} | "
        f"MaxDD={m.max_drawdown_pct:.2f}% | Return={m.return_pct:+.1f}% | ML_NaN={nan_count}"
    )
    print(
        f"IS  (2021-2024): {is_sum['trades']}tr | WR={is_sum['win_rate_pct']}% | "
        f"Exp={is_sum['expectancy_r']:+.4f}R | TotalR={is_sum['total_r']:+.2f}R | "
        f"PF={is_sum['pf_r']} | DD={is_sum['max_dd_r']}R"
    )
    print(
        f"IS  (2022-2024): {is_22_24_sum['trades']}tr | WR={is_22_24_sum['win_rate_pct']}% | "
        f"Exp={is_22_24_sum['expectancy_r']:+.4f}R | TotalR={is_22_24_sum['total_r']:+.2f}R | "
        f"PF={is_22_24_sum['pf_r']} | DD={is_22_24_sum['max_dd_r']}R"
    )
    print(
        f"OOS (2025-2026): {oos_sum['trades']}tr | WR={oos_sum['win_rate_pct']}% | "
        f"Exp={oos_sum['expectancy_r']:+.4f}R | TotalR={oos_sum['total_r']:+.2f}R | "
        f"PF={oos_sum['pf_r']} | DD={oos_sum['max_dd_r']}R"
    )
    print("\nYearly Breakdown:")
    for yr, ys in yr_sum.items():
        print(
            f"  {yr}: Trades={ys['trades']:3d} | WR={ys['win_rate_pct']:5.1f}% | "
            f"Exp={ys['expectancy_r']:+.4f}R | TotalR={ys['total_r']:+6.2f}R | "
            f"PF={ys['pf_r']:5.2f} | MaxDD={ys['max_dd_r']:5.2f}R"
        )
    print("\nExit Breakdown:")
    for k, ex in exits.items():
        print(
            f"  {k:16s}: {ex['count']:3d} ({ex['pct']:5.1f}%) | "
            f"AvgR={ex['avg_r']:+.3f}R | MedR={ex['median_r']:+.3f}R"
        )

    print("\n[3/3] Running 500-Seed Random-Entry MC Edge Gate (IS 2021-2024 & OOS 2025-2026)...")
    is_bars = [b for b in bars if b.close_time_utc.year <= 2024]
    oos_bars = [b for b in bars if b.close_time_utc.year >= 2025]
    slip_px = 10.0 * xauusd.tick_size

    mc_is = _random_entry_mc_500(
        bars=is_bars,
        trades=is_trades,
        signals_by_id=recorder.signals_by_id,
        slippage_price=slip_px,
        partial_pct=cfg.risk.partial_close_pct,
        seeds=500,
        seed_offset=100,
    )
    mc_oos = _random_entry_mc_500(
        bars=oos_bars,
        trades=oos_trades,
        signals_by_id=recorder.signals_by_id,
        slippage_price=slip_px,
        partial_pct=cfg.risk.partial_close_pct,
        seeds=500,
        seed_offset=200,
    )
    print(
        f"  XAUUSD IS  (2021-2024): SMC={mc_is['real_expectancy_r']:+.4f}R vs "
        f"Rand[{mc_is['random_p5_r']:+.4f}, {mc_is['random_median_r']:+.4f}, {mc_is['random_p95_r']:+.4f}] "
        f"-> Percentile = {mc_is['smc_percentile_rank']:.1f}%"
    )
    print(
        f"  XAUUSD OOS (2025-2026): SMC={mc_oos['real_expectancy_r']:+.4f}R vs "
        f"Rand[{mc_oos['random_p5_r']:+.4f}, {mc_oos['random_median_r']:+.4f}, {mc_oos['random_p95_r']:+.4f}] "
        f"-> Percentile = {mc_oos['smc_percentile_rank']:.1f}%"
    )

    out_json = ARTIFACTS_DIR / "xau_5y_audit_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "bars": len(bars),
                "date_range": f"{bars[0].open_time_utc.strftime('%Y-%m-%d')} to {bars[-1].close_time_utc.strftime('%Y-%m-%d')}",
                "overall": m.model_dump(),
                "is_2021_2024": is_sum,
                "is_2022_2024": is_22_24_sum,
                "oos_2025_2026": oos_sum,
                "yearly": yr_sum,
                "exit_breakdown": exits,
                "mc500_is": mc_is,
                "mc500_oos": mc_oos,
                "ml_nan_count": nan_count,
                "csv_path": str(out_csv),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full XAUUSD 5Y audit JSON to {out_json}")


if __name__ == "__main__":
    main()
