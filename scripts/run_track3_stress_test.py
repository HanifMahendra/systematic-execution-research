"""Track 3 Cost & Overnight Swap Stress Test (OOS 2025-2026) across all 6 Assets.

Evaluates:
- Holding duration (mean & median hours/days) and overnight 21:00 UTC rollover count
- Base     : 1.0x spread/slippage, no overnight swap
- Stress 1 : 1.0x spread/slippage + overnight swap/funding (0.02R/night FX+Gold, 0.03R/day Crypto)
- Stress 2 : 1.5x spread/slippage + overnight swap/funding
Includes 500-seed Matched Random-Entry Monte Carlo Edge Gate for every stress level.
"""

from __future__ import annotations

import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from stratum.core.indicators import CausalATR
from stratum.core.resampler import ClosedBarResampler
from stratum.core.strategies import BreakoutExitMode, VolBreakoutConfig, VolBreakoutStrategy
from stratum.feeds import load_ohlcv
from stratum.models import Candle, OrderSide, Timeframe, load_instruments

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# (symbol, csv_name, base_spread_pts, base_slip_pts, exit_mode, group, swap_r_per_night)
TARGETS: list[tuple[str, str, float, float, BreakoutExitMode, str, float]] = [
    ("USDJPY", "usdjpy_5y_15m.csv", 15.0, 5.0, BreakoutExitMode.FIXED_2_5R, "fx_gold", 0.02),
    ("EURUSD", "eurusd_5y_15m.csv", 10.0, 5.0, BreakoutExitMode.FIXED_2_5R, "fx_gold", 0.02),
    ("XAUUSD", "xauusd_5y_15m.csv", 25.0, 10.0, BreakoutExitMode.FIXED_2_5R, "fx_gold", 0.02),
    ("BTCUSD", "btcusd_15m_5y.csv", 50.0, 20.0, BreakoutExitMode.ATR_TRAILING, "crypto", 0.03),
    ("ETHUSD", "ethusd_5y_15m.csv", 10.0, 5.0, BreakoutExitMode.ATR_TRAILING, "crypto", 0.03),
    ("SOLUSD", "solusd_5y_15m.csv", 2.0, 2.0, BreakoutExitMode.ATR_TRAILING, "crypto", 0.03),
]


@dataclass(frozen=True, slots=True)
class StressTrade:
    filled_at: datetime
    exited_at: datetime
    year: int
    is_buy: bool
    entry: float
    sl_dist: float
    hold_hours: float
    nights: int
    r_multiple: float


def _count_rollovers_21utc(start: datetime, end: datetime) -> int:
    """Count how many 21:00 UTC rollover timestamps fall strictly in `(start, end]`."""
    if end <= start:
        return 0
    first_roll = start.replace(hour=21, minute=0, second=0, microsecond=0)
    if first_roll <= start:
        first_roll += timedelta(days=1)
    if first_roll > end:
        return 0
    return 1 + int((end - first_roll).total_seconds() // 86400)


def _resample_15m_to_1h(m15_bars: list[Candle]) -> list[Candle]:
    resampler = ClosedBarResampler(
        target_tf=Timeframe.H1,
        anchor_tz="America/New_York",
        anchor_hour=17,
    )
    out: list[Candle] = []
    for b in m15_bars:
        c = resampler.update(b)
        if c is not None:
            out.append(c)
    return out


def _simulate_with_swap(
    *,
    h1_bars: list[Candle],
    symbol: str,
    exit_mode: BreakoutExitMode,
    spread_price: float,
    slippage_price: float,
    swap_r_per_night: float,
) -> list[StressTrade]:
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    cfg = VolBreakoutConfig(exit_mode=exit_mode)
    strat = VolBreakoutStrategy(instrument=inst, config=cfg)

    trades: list[StressTrade] = []
    pos: list[Any] | None = None
    pending: tuple[bool, float] | None = None
    eps = cfg.price_epsilon

    for bar in h1_bars:
        if pending is not None and pos is None:
            is_buy, sig_atr = pending
            pending = None
            fill_px = (bar.open + spread_price) if is_buy else (bar.open - spread_price)
            sl_dist = cfg.sl_atr_mult * sig_atr
            if sl_dist > eps:
                sl = (fill_px - sl_dist) if is_buy else (fill_px + sl_dist)
                tp = (
                    ((fill_px + cfg.fixed_tp_r * sl_dist) if is_buy else (fill_px - cfg.fixed_tp_r * sl_dist))
                    if exit_mode == BreakoutExitMode.FIXED_2_5R
                    else None
                )
                pos = [is_buy, fill_px, sl, tp, sl_dist, False, fill_px, bar.open_time_utc]

        sig = strat.on_1h_bar(bar)
        cur_atr = strat.current_atr_1h or 0.0

        if pos is not None:
            is_buy, entry, cur_sl, tp, init_sl_dist, trail_active, best_ext, filled_at = pos
            exited = False
            exit_px = 0.0

            if is_buy:
                if bar.open <= cur_sl + eps:
                    exit_px = bar.open - slippage_price
                    exited = True
                elif bar.low <= cur_sl + eps:
                    exit_px = cur_sl - slippage_price
                    exited = True
                elif tp is not None and bar.high >= tp - eps:
                    exit_px = tp
                    exited = True
                elif exit_mode == BreakoutExitMode.ATR_TRAILING:
                    if bar.high > best_ext:
                        best_ext = bar.high
                        pos[6] = best_ext
                    if not trail_active and (best_ext - entry) >= cfg.trail_activation_r * init_sl_dist:
                        trail_active = True
                        pos[5] = True
                    if trail_active and cur_atr > eps:
                        new_sl = best_ext - cfg.trail_atr_mult * cur_atr
                        if new_sl > cur_sl:
                            pos[2] = new_sl
            else:
                if bar.open >= cur_sl - eps:
                    exit_px = bar.open + slippage_price
                    exited = True
                elif bar.high >= cur_sl - eps:
                    exit_px = cur_sl + slippage_price
                    exited = True
                elif tp is not None and bar.low <= tp + eps:
                    exit_px = tp
                    exited = True
                elif exit_mode == BreakoutExitMode.ATR_TRAILING:
                    if bar.low < best_ext:
                        best_ext = bar.low
                        pos[6] = best_ext
                    if not trail_active and (entry - best_ext) >= cfg.trail_activation_r * init_sl_dist:
                        trail_active = True
                        pos[5] = True
                    if trail_active and cur_atr > eps:
                        new_sl = best_ext + cfg.trail_atr_mult * cur_atr
                        if new_sl < cur_sl:
                            pos[2] = new_sl

            if exited:
                exited_at = bar.close_time_utc
                nights = _count_rollovers_21utc(filled_at, exited_at)
                pnl_dist = (exit_px - entry) if is_buy else (entry - exit_px)
                net_r = (pnl_dist / init_sl_dist) - (nights * swap_r_per_night)
                hold_h = (exited_at - filled_at).total_seconds() / 3600.0
                trades.append(
                    StressTrade(
                        filled_at=filled_at,
                        exited_at=exited_at,
                        year=filled_at.year,
                        is_buy=is_buy,
                        entry=entry,
                        sl_dist=init_sl_dist,
                        hold_hours=hold_h,
                        nights=nights,
                        r_multiple=net_r,
                    )
                )
                pos = None

        if sig is not None and pos is None and pending is None:
            pending = (sig.side == OrderSide.BUY, sig.atr_1h)

    return trades


def _mc_500_with_swap(
    *,
    h1_bars: list[Candle],
    trades: list[StressTrade],
    exit_mode: BreakoutExitMode,
    spread_price: float,
    slippage_price: float,
    swap_r_per_night: float,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    n = len(trades)
    if n == 0 or len(h1_bars) < 200:
        return {"percentile_rank": 0.0}, [0.0] * 500

    opens = [b.open for b in h1_bars]
    highs = [b.high for b in h1_bars]
    lows = [b.low for b in h1_bars]
    times_open = [b.open_time_utc for b in h1_bars]
    times_close = [b.close_time_utc for b in h1_bars]
    atr_calc = CausalATR(period=14)
    atrs = [atr_calc.update(b) or 0.0 for b in h1_bars]
    n_bars = len(h1_bars)
    max_start = n_bars - 150

    geoms = [(t.is_buy, t.sl_dist / t.entry) for t in trades]
    rng = random.Random(seed)
    seed_tot_r: list[float] = []

    for _ in range(500):
        tot_r = 0.0
        for is_buy, sl_pct in geoms:
            idx = rng.randint(20, max_start)
            entry = (opens[idx] + spread_price) if is_buy else (opens[idx] - spread_price)
            sl_dist = entry * sl_pct
            if sl_dist <= 0.0:
                continue
            cur_sl = (entry - sl_dist) if is_buy else (entry + sl_dist)
            tp = (
                ((entry + 2.5 * sl_dist) if is_buy else (entry - 2.5 * sl_dist))
                if exit_mode == BreakoutExitMode.FIXED_2_5R
                else None
            )
            trail_active = False
            best_ext = entry
            tr_r = 0.0
            end_j = min(n_bars, idx + 720)
            exit_j = end_j - 1

            for j in range(idx, end_j):
                exit_j = j
                if is_buy:
                    if j > idx and opens[j] <= cur_sl:
                        tr_r = ((opens[j] - slippage_price) - entry) / sl_dist
                        break
                    if lows[j] <= cur_sl:
                        tr_r = ((cur_sl - slippage_price) - entry) / sl_dist
                        break
                    if tp is not None and highs[j] >= tp:
                        tr_r = (tp - entry) / sl_dist
                        break
                    if exit_mode == BreakoutExitMode.ATR_TRAILING:
                        if highs[j] > best_ext:
                            best_ext = highs[j]
                        if not trail_active and (best_ext - entry) >= 1.5 * sl_dist:
                            trail_active = True
                        if trail_active and atrs[j] > 0.0:
                            nsl = best_ext - 2.5 * atrs[j]
                            if nsl > cur_sl:
                                cur_sl = nsl
                else:
                    if j > idx and opens[j] >= cur_sl:
                        tr_r = (entry - (opens[j] + slippage_price)) / sl_dist
                        break
                    if highs[j] >= cur_sl:
                        tr_r = (entry - (cur_sl + slippage_price)) / sl_dist
                        break
                    if tp is not None and lows[j] <= tp:
                        tr_r = (entry - tp) / sl_dist
                        break
                    if exit_mode == BreakoutExitMode.ATR_TRAILING:
                        if lows[j] < best_ext:
                            best_ext = lows[j]
                        if not trail_active and (entry - best_ext) >= 1.5 * sl_dist:
                            trail_active = True
                        if trail_active and atrs[j] > 0.0:
                            nsl = best_ext + 2.5 * atrs[j]
                            if nsl < cur_sl:
                                cur_sl = nsl

            if swap_r_per_night > 0.0:
                nights = _count_rollovers_21utc(times_open[idx], times_close[exit_j])
                tr_r -= nights * swap_r_per_night
            tot_r += tr_r
        seed_tot_r.append(tot_r)

    real_exp = sum(t.r_multiple for t in trades) / n
    seed_exps = sorted(r / n for r in seed_tot_r)
    pct_rank = (sum(1 for x in seed_exps if x < real_exp) / 500.0) * 100.0
    return (
        {
            "real_expectancy_r": round(real_exp, 4),
            "random_median_r": round(statistics.median(seed_exps), 4),
            "random_p95_r": round(seed_exps[475], 4),
            "percentile_rank": round(pct_rank, 1),
        },
        seed_tot_r,
    )


def _summarize_oos(trades: list[StressTrade]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "expectancy_r": 0.0, "total_r": 0.0, "pf_r": 0.0}
    wins = sum(1 for t in trades if t.r_multiple > 0.0)
    tot_r = sum(t.r_multiple for t in trades)
    pos_r = sum(t.r_multiple for t in trades if t.r_multiple > 0.0)
    neg_r = abs(sum(t.r_multiple for t in trades if t.r_multiple < 0.0))
    pf = (pos_r / neg_r) if neg_r > 0.0 else 999.0
    hold_h = [t.hold_hours for t in trades]
    nights = [t.nights for t in trades]
    return {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1),
        "expectancy_r": round(tot_r / n, 4),
        "total_r": round(tot_r, 2),
        "pf_r": round(pf, 2),
        "avg_hold_hours": round(sum(hold_h) / n, 1),
        "med_hold_hours": round(statistics.median(hold_h), 1),
        "avg_nights": round(sum(nights) / n, 2),
    }


def _worker(args: tuple[str, str, float, float, BreakoutExitMode, str, float]) -> dict[str, Any]:
    symbol, csv_name, sp_pts, sl_pts, mode, group, swap_r = args
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    m15 = load_ohlcv(DATA_DIR / csv_name, symbol=symbol, timeframe=Timeframe.M15)
    h1 = _resample_15m_to_1h(m15)
    oos_h1 = [b for b in h1 if b.close_time_utc.year >= 2025]

    scenarios = [
        ("base", 1.0, 0.0),
        ("stress1_swap", 1.0, swap_r),
        ("stress2_1_5x_plus_swap", 1.5, swap_r),
    ]

    scen_out: dict[str, Any] = {}
    for idx, (sname, mult, sw) in enumerate(scenarios):
        sp_px = sp_pts * mult * inst.tick_size
        sl_px = sl_pts * mult * inst.tick_size
        all_tr = _simulate_with_swap(
            h1_bars=h1,
            symbol=symbol,
            exit_mode=mode,
            spread_price=sp_px,
            slippage_price=sl_px,
            swap_r_per_night=sw,
        )
        oos_tr = [t for t in all_tr if t.year >= 2025]
        mc, seed_tot = _mc_500_with_swap(
            h1_bars=oos_h1,
            trades=oos_tr,
            exit_mode=mode,
            spread_price=sp_px,
            slippage_price=sl_px,
            swap_r_per_night=sw,
            seed=20261205 + hash(symbol) % 10000 + idx * 100,
        )
        scen_out[sname] = {
            "oos": _summarize_oos(oos_tr),
            "mc500_oos": mc,
            "oos_r_list": [t.r_multiple for t in oos_tr],
            "seed_tot_r": seed_tot,
        }

    return {"symbol": symbol, "group": group, "exit_mode": mode.value, "scenarios": scen_out}


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, TARGETS))

    by_sym = {r["symbol"]: r for r in results}

    print("=== Track 3 Holding Duration & Overnight Swap / 1.5x Friction Stress Test (OOS 2025-2026) ===")
    for r in results:
        base_oos = r["scenarios"]["base"]["oos"]
        print(
            f"\n--- {r['symbol']} ({r['exit_mode']}) | "
            f"Hold: avg={base_oos['avg_hold_hours']}h ({base_oos['avg_hold_hours']/24:.1f}d), "
            f"med={base_oos['med_hold_hours']}h, avg_nights={base_oos['avg_nights']} ---"
        )
        for sname in ("base", "stress1_swap", "stress2_1_5x_plus_swap"):
            s = r["scenarios"][sname]["oos"]
            mc = r["scenarios"][sname]["mc500_oos"]
            print(
                f"  {sname:22s} | {s['trades']:3d}tr WR={s['win_rate_pct']:4.1f}% "
                f"Exp={s['expectancy_r']:+.4f}R Tot={s['total_r']:+6.1f}R PF={s['pf_r']:4.2f} | "
                f"MC500={mc['percentile_rank']:5.1f}%"
            )

    groups = {
        "fx_gold_fixed_2_5r": ("USDJPY", "EURUSD", "XAUUSD"),
        "crypto_atr_trailing": ("BTCUSD", "ETHUSD", "SOLUSD"),
    }
    combined_out: dict[str, Any] = {}
    for gname, syms in groups.items():
        combined_out[gname] = {}
        print(f"\n=== Combined {gname.upper()} OOS (2025-2026) Stress Test ===")
        for sname in ("base", "stress1_swap", "stress2_1_5x_plus_swap"):
            pooled_r: list[float] = []
            pooled_seeds = [0.0] * 500
            for sym in syms:
                sc = by_sym[sym]["scenarios"][sname]
                pooled_r.extend(sc["oos_r_list"])
                for i, v in enumerate(sc["seed_tot_r"]):
                    pooled_seeds[i] += v
            n = len(pooled_r)
            wins = sum(1 for x in pooled_r if x > 0.0)
            tot_r = sum(pooled_r)
            pos_r = sum(x for x in pooled_r if x > 0.0)
            neg_r = abs(sum(x for x in pooled_r if x < 0.0))
            pf = (pos_r / neg_r) if neg_r > 0.0 else 0.0
            real_exp = tot_r / n if n else 0.0
            seed_exps = sorted(s / n for s in pooled_seeds)
            pct = (sum(1 for x in seed_exps if x < real_exp) / 500.0) * 100.0
            combined_out[gname][sname] = {
                "trades": n,
                "win_rate_pct": round((wins / n) * 100.0, 1),
                "expectancy_r": round(real_exp, 4),
                "total_r": round(tot_r, 2),
                "pf_r": round(pf, 2),
                "mc500_median_r": round(statistics.median(seed_exps), 4),
                "mc500_p95_r": round(seed_exps[475], 4),
                "percentile_rank": round(pct, 1),
                "edge_gate_95": pct >= 95.0,
            }
            c = combined_out[gname][sname]
            print(
                f"  {sname:22s} | {c['trades']:3d}tr WR={c['win_rate_pct']:4.1f}% "
                f"Exp={c['expectancy_r']:+.4f}R Tot={c['total_r']:+6.1f}R PF={c['pf_r']:4.2f} | "
                f"RandMed={c['mc500_median_r']:+.4f}R p95={c['mc500_p95_r']:+.4f}R -> "
                f"Percentile={c['percentile_rank']:5.1f}% (Gate95={c['edge_gate_95']})"
            )

    clean = {
        "assets": {
            sym: {
                "group": r["group"],
                "exit_mode": r["exit_mode"],
                "scenarios": {
                    sn: {"oos": sc["oos"], "mc500_oos": sc["mc500_oos"]}
                    for sn, sc in r["scenarios"].items()
                },
            }
            for sym, r in by_sym.items()
        },
        "combined_oos": combined_out,
    }
    out_json = ARTIFACTS_DIR / "track3_stress_test.json"
    out_json.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    print(f"\nSaved Track 3 stress test JSON to {out_json}")


if __name__ == "__main__":
    main()
