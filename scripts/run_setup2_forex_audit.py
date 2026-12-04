"""Setup 2A (Asian Range Liquidity Sweep) 5.8-Year Audit on USDJPY, EURUSD, and XAUUSD.

Strict IS (2021-2024) vs OOS (2025-2026) split, conservative next-bar-open + spread entry,
worst-case intrabar SL-first, 21:00 UTC rollover time-stop, and 500-seed MC Edge Gate.
"""

from __future__ import annotations

import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from stratum.core.strategies import AsianSweepConfig, AsianSweepStrategy, AsianTPMode
from stratum.feeds import load_ohlcv
from stratum.models import Candle, OrderSide, Timeframe, load_instruments

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

ASSETS: list[tuple[str, str, float, float]] = [
    ("USDJPY", "usdjpy_5y_15m.csv", 15.0, 5.0),
    ("EURUSD", "eurusd_5y_15m.csv", 10.0, 5.0),
    ("XAUUSD", "xauusd_5y_15m.csv", 25.0, 10.0),
]

TP_MODES = (AsianTPMode.OPPOSING_EDGE, AsianTPMode.FIXED_2R)


@dataclass(frozen=True, slots=True)
class TradeRec:
    filled_at: datetime
    year: int
    is_buy: bool
    entry: float
    sl_dist: float
    tp_dist: float
    r_multiple: float
    exit_reason: str


def _simulate_asian_sweep(
    *,
    bars: list[Candle],
    symbol: str,
    tp_mode: AsianTPMode,
    spread_price: float,
    slippage_price: float,
) -> list[TradeRec]:
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    cfg = AsianSweepConfig(tp_mode=tp_mode)
    strat = AsianSweepStrategy(instrument=inst, config=cfg)

    trades: list[TradeRec] = []
    # Open pos: (is_buy, entry, sl, tp, sl_dist, tp_dist, filled_at, entry_day)
    pos: tuple[bool, float, float, float, float, float, datetime, object] | None = None
    # Pending market entry triggered on bar i-1, executes at bar i open + spread (zero lookahead!)
    pending_entry: tuple[bool, float, float] | None = None  # (is_buy, sl, tp)
    eps = cfg.price_epsilon

    for bar in bars:
        bar_day = bar.open_time_utc.date()
        hour = bar.open_time_utc.hour

        # 1. Execute pending next-bar-open market entry
        if pending_entry is not None and pos is None:
            is_buy, sl, tp = pending_entry
            pending_entry = None
            fill_px = (bar.open + spread_price) if is_buy else (bar.open - spread_price)
            sl_dist = (fill_px - sl) if is_buy else (sl - fill_px)
            tp_dist = (tp - fill_px) if is_buy else (fill_px - tp)
            if sl_dist > eps and tp_dist > eps:
                pos = (is_buy, fill_px, sl, tp, sl_dist, tp_dist, bar.open_time_utc, bar_day)

        # 2. Manage open position conservatively (worst-case SL-first + 21:00 UTC rollover exit)
        if pos is not None:
            is_buy, entry, sl, tp, sl_dist, tp_dist, filled_at, entry_day = pos
            exited = False
            exit_px = 0.0
            reason = ""

            # Rollover time-stop (21:00 UTC or next UTC day)
            if bar_day != entry_day or hour >= cfg.rollover_exit_hour_utc:
                exit_px = (bar.open - slippage_price) if is_buy else (bar.open + slippage_price)
                reason = "ROLLOVER"
                exited = True
            elif is_buy:
                if bar.open <= sl + eps:
                    exit_px = bar.open - slippage_price
                    reason = "GAP_SL"
                    exited = True
                elif bar.low <= sl + eps:
                    exit_px = sl - slippage_price
                    reason = "SL"
                    exited = True
                elif bar.high >= tp - eps:
                    exit_px = tp
                    reason = "TP"
                    exited = True
            else:
                if bar.open >= sl - eps:
                    exit_px = bar.open + slippage_price
                    reason = "GAP_SL"
                    exited = True
                elif bar.high >= sl - eps:
                    exit_px = sl + slippage_price
                    reason = "SL"
                    exited = True
                elif bar.low <= tp + eps:
                    exit_px = tp
                    reason = "TP"
                    exited = True

            if exited:
                pnl_dist = (exit_px - entry) if is_buy else (entry - exit_px)
                trades.append(
                    TradeRec(
                        filled_at=filled_at,
                        year=filled_at.year,
                        is_buy=is_buy,
                        entry=entry,
                        sl_dist=sl_dist,
                        tp_dist=tp_dist,
                        r_multiple=pnl_dist / sl_dist,
                        exit_reason=reason,
                    )
                )
                pos = None

        # 3. Feed closed bar to AsianSweepStrategy
        sig = strat.on_bar(bar, spread_price=spread_price)
        if sig is not None and pos is None and pending_entry is None:
            pending_entry = (sig.side == OrderSide.BUY, sig.stop_loss, sig.take_profit)

    return trades


def _summarize(trades: list[TradeRec]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "pf_r": 0.0,
            "max_dd_r": 0.0,
        }
    wins = sum(1 for t in trades if t.r_multiple > 0.0)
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
        "win_rate_pct": round((wins / n) * 100.0, 1),
        "expectancy_r": round(total_r / n, 4),
        "total_r": round(total_r, 2),
        "pf_r": round(pf, 2),
        "max_dd_r": round(max_dd, 2),
    }


def _run_mc_500_intraday(
    *,
    bars: list[Candle],
    trades: list[TradeRec],
    spread_price: float,
    slippage_price: float,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    n = len(trades)
    if n == 0 or len(bars) < 200:
        return (
            {
                "real_expectancy_r": 0.0,
                "random_p5_r": 0.0,
                "random_median_r": 0.0,
                "random_p95_r": 0.0,
                "smc_percentile_rank": 0.0,
            },
            [0.0] * 500,
        )

    opens = [b.open for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    hours = [b.open_time_utc.hour for b in bars]
    days = [b.open_time_utc.date() for b in bars]
    n_bars = len(bars)

    # Eligible random entry indices inside London/NY Killzone [07:00, 16:00) UTC
    kz_indices = [i for i in range(10, n_bars - 60) if 7 <= hours[i] < 16]
    geoms = [(t.is_buy, t.sl_dist / t.entry, t.tp_dist / t.entry) for t in trades]

    rng = random.Random(seed)
    seed_tot_r: list[float] = []

    for _ in range(500):
        tot_r = 0.0
        for is_buy, sl_pct, tp_pct in geoms:
            idx = kz_indices[rng.randint(0, len(kz_indices) - 1)]
            entry = (opens[idx] + spread_price) if is_buy else (opens[idx] - spread_price)
            sl_dist = entry * sl_pct
            if sl_dist <= 0.0:
                continue
            tp_dist = entry * tp_pct
            sl = (entry - sl_dist) if is_buy else (entry + sl_dist)
            tp = (entry + tp_dist) if is_buy else (entry - tp_dist)
            entry_day = days[idx]

            tr_r = 0.0
            end_j = min(n_bars, idx + 80)
            for j in range(idx, end_j):
                if days[j] != entry_day or hours[j] >= 21:
                    ex = (opens[j] - slippage_price) if is_buy else (opens[j] + slippage_price)
                    tr_r = ((ex - entry) / sl_dist) if is_buy else ((entry - ex) / sl_dist)
                    break
                if is_buy:
                    if j > idx and opens[j] <= sl:
                        tr_r = ((opens[j] - slippage_price) - entry) / sl_dist
                        break
                    if lows[j] <= sl:
                        tr_r = ((sl - slippage_price) - entry) / sl_dist
                        break
                    if highs[j] >= tp:
                        tr_r = (tp - entry) / sl_dist
                        break
                else:
                    if j > idx and opens[j] >= sl:
                        tr_r = (entry - (opens[j] + slippage_price)) / sl_dist
                        break
                    if highs[j] >= sl:
                        tr_r = (entry - (sl + slippage_price)) / sl_dist
                        break
                    if lows[j] <= tp:
                        tr_r = (entry - tp) / sl_dist
                        break
            tot_r += tr_r
        seed_tot_r.append(tot_r)

    real_exp = sum(t.r_multiple for t in trades) / n
    seed_exps = sorted(r / n for r in seed_tot_r)
    pct_rank = (sum(1 for x in seed_exps if x < real_exp) / 500.0) * 100.0
    return (
        {
            "real_expectancy_r": round(real_exp, 4),
            "random_p5_r": round(seed_exps[25], 4),
            "random_median_r": round(statistics.median(seed_exps), 4),
            "random_p95_r": round(seed_exps[475], 4),
            "smc_percentile_rank": round(pct_rank, 1),
        },
        seed_tot_r,
    )


def _run_asset_worker(args: tuple[str, str, float, float]) -> dict[str, Any]:
    symbol, csv_name, spread_pts, slip_pts = args
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    bars = load_ohlcv(DATA_DIR / csv_name, symbol=symbol, timeframe=Timeframe.M15)
    is_bars = [b for b in bars if b.close_time_utc.year <= 2024]
    oos_bars = [b for b in bars if b.close_time_utc.year >= 2025]
    spread_px = spread_pts * inst.tick_size
    slip_px = slip_pts * inst.tick_size

    modes_out: dict[str, Any] = {}
    for idx, mode in enumerate(TP_MODES):
        trades = _simulate_asian_sweep(
            bars=bars,
            symbol=symbol,
            tp_mode=mode,
            spread_price=spread_px,
            slippage_price=slip_px,
        )
        is_tr = [t for t in trades if t.year <= 2024]
        oos_tr = [t for t in trades if t.year >= 2025]

        mc_is, _ = _run_mc_500_intraday(
            bars=is_bars,
            trades=is_tr,
            spread_price=spread_px,
            slippage_price=slip_px,
            seed=20261204 + hash(symbol) % 10000 + idx * 100 + 1,
        )
        mc_oos, oos_seed_tot_r = _run_mc_500_intraday(
            bars=oos_bars,
            trades=oos_tr,
            spread_price=spread_px,
            slippage_price=slip_px,
            seed=20261204 + hash(symbol) % 10000 + idx * 100 + 2,
        )

        modes_out[mode.value] = {
            "is_2021_2024": _summarize(is_tr),
            "oos_2025_2026": _summarize(oos_tr),
            "mc500_is": mc_is,
            "mc500_oos": mc_oos,
            "oos_real_r_list": [t.r_multiple for t in oos_tr],
            "oos_mc500_seed_tot_r": oos_seed_tot_r,
        }

    return {
        "symbol": symbol,
        "bars": len(bars),
        "date_range": f"{bars[0].open_time_utc.strftime('%Y-%m-%d')} to {bars[-1].close_time_utc.strftime('%Y-%m-%d')}",
        "modes": modes_out,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run_asset_worker, ASSETS))

    by_sym = {r["symbol"]: r for r in results}

    print("=== Setup 2A: Asian Range Liquidity Sweep (2021-2026, USDJPY / EURUSD / XAUUSD) ===")
    for r in results:
        print(f"\n--- {r['symbol']} ({r['bars']} bars: {r['date_range']}) ---")
        for mode in TP_MODES:
            m = r["modes"][mode.value]
            is_s = m["is_2021_2024"]
            oos_s = m["oos_2025_2026"]
            print(
                f"  {mode.value:14s} | IS: {is_s['trades']:3d}tr WR={is_s['win_rate_pct']:4.1f}% "
                f"Exp={is_s['expectancy_r']:+.3f}R Tot={is_s['total_r']:+6.1f}R PF={is_s['pf_r']:4.2f} DD={is_s['max_dd_r']:5.1f}R (MC={m['mc500_is']['smc_percentile_rank']:4.1f}%) | "
                f"OOS: {oos_s['trades']:3d}tr WR={oos_s['win_rate_pct']:4.1f}% "
                f"Exp={oos_s['expectancy_r']:+.3f}R Tot={oos_s['total_r']:+6.1f}R PF={oos_s['pf_r']:4.2f} DD={oos_s['max_dd_r']:5.1f}R (MC={m['mc500_oos']['smc_percentile_rank']:4.1f}%)"
            )

    print("\n=== Combined Forex + Gold OOS (USDJPY + EURUSD + XAUUSD, 2025-2026) — 500-Seed Edge Gate ===")
    combined: dict[str, Any] = {}
    for mode in TP_MODES:
        pooled_r: list[float] = []
        pooled_seeds = [0.0] * 500
        for sym in ("USDJPY", "EURUSD", "XAUUSD"):
            m = by_sym[sym]["modes"][mode.value]
            pooled_r.extend(m["oos_real_r_list"])
            for i, val in enumerate(m["oos_mc500_seed_tot_r"]):
                pooled_seeds[i] += val

        n = len(pooled_r)
        wins = sum(1 for x in pooled_r if x > 0.0)
        tot_r = sum(pooled_r)
        pos_r = sum(x for x in pooled_r if x > 0.0)
        neg_r = abs(sum(x for x in pooled_r if x < 0.0))
        pf = (pos_r / neg_r) if neg_r > 0.0 else 0.0
        real_exp = (tot_r / n) if n else 0.0
        seed_exps = sorted([(s / n) if n else 0.0 for s in pooled_seeds])
        pct_rank = (sum(1 for x in seed_exps if x < real_exp) / 500.0) * 100.0

        combined[mode.value] = {
            "trades": n,
            "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
            "total_r": round(tot_r, 2),
            "expectancy_r": round(real_exp, 4),
            "pf_r": round(pf, 2),
            "mc500_p5_r": round(seed_exps[25], 4),
            "mc500_median_r": round(statistics.median(seed_exps), 4),
            "mc500_p95_r": round(seed_exps[475], 4),
            "smc_percentile_rank": round(pct_rank, 1),
            "edge_gate_passed": pct_rank >= 95.0,
        }
        c = combined[mode.value]
        print(
            f"  {mode.value:14s} | {c['trades']:4d}tr WR={c['win_rate_pct']:4.1f}% "
            f"Exp={c['expectancy_r']:+.4f}R Tot={c['total_r']:+6.1f}R PF={c['pf_r']:4.2f} | "
            f"Rand[{c['mc500_p5_r']:+.4f}, {c['mc500_median_r']:+.4f}, {c['mc500_p95_r']:+.4f}] "
            f"-> Percentile = {c['smc_percentile_rank']:5.1f}% | EdgeGate(>=95%)={c['edge_gate_passed']}"
        )

    clean_assets: dict[str, Any] = {}
    for sym, r in by_sym.items():
        clean_assets[sym] = {
            "bars": r["bars"],
            "date_range": r["date_range"],
            "modes": {
                k: {
                    "is_2021_2024": v["is_2021_2024"],
                    "oos_2025_2026": v["oos_2025_2026"],
                    "mc500_is": v["mc500_is"],
                    "mc500_oos": v["mc500_oos"],
                }
                for k, v in r["modes"].items()
            },
        }

    out_path = ARTIFACTS_DIR / "setup2_asian_sweep_audit.json"
    out_path.write_text(
        json.dumps({"assets": clean_assets, "combined_oos_2025_2026": combined}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Setup 2A audit JSON to {out_path}")


if __name__ == "__main__":
    main()
