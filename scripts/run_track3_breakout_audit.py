"""Track 3: HTF Volatility Compression Breakout (1H/4H) 5+ Year Audit across 6 Assets.

Evaluates Crypto (BTCUSD, ETHUSD, SOLUSD) and Forex+Gold (USDJPY, EURUSD, XAUUSD)
with strict IS (2021/2022-2024) vs OOS (2025-2026) split, next-bar-open + spread entry,
worst-case intrabar SL-first, and 500-seed Random-Entry Monte Carlo Edge Gate.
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

from stratum.core.indicators import CausalATR
from stratum.core.resampler import ClosedBarResampler
from stratum.core.strategies import BreakoutExitMode, VolBreakoutConfig, VolBreakoutStrategy
from stratum.feeds import load_ohlcv
from stratum.models import Candle, OrderSide, Timeframe, load_instruments

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

ASSETS: list[tuple[str, str, float, float, str]] = [
    # (symbol, csv_name, spread_points, slippage_points, group)
    ("BTCUSD", "btcusd_15m_5y.csv", 50.0, 20.0, "crypto"),
    ("ETHUSD", "ethusd_5y_15m.csv", 10.0, 5.0, "crypto"),
    ("SOLUSD", "solusd_5y_15m.csv", 2.0, 2.0, "crypto"),
    ("USDJPY", "usdjpy_5y_15m.csv", 15.0, 5.0, "fx_gold"),
    ("EURUSD", "eurusd_5y_15m.csv", 10.0, 5.0, "fx_gold"),
    ("XAUUSD", "xauusd_5y_15m.csv", 25.0, 10.0, "fx_gold"),
]

EXIT_MODES = (BreakoutExitMode.FIXED_2_5R, BreakoutExitMode.ATR_TRAILING)


@dataclass(frozen=True, slots=True)
class TradeRec:
    filled_at: datetime
    year: int
    is_buy: bool
    entry: float
    sl_dist: float
    r_multiple: float
    exit_reason: str


def _resample_15m_to_1h(m15_bars: list[Candle]) -> list[Candle]:
    resampler = ClosedBarResampler(
        target_tf=Timeframe.H1,
        anchor_tz="America/New_York",
        anchor_hour=17,
    )
    h1_bars: list[Candle] = []
    for b in m15_bars:
        c = resampler.update(b)
        if c is not None:
            h1_bars.append(c)
    return h1_bars


def _simulate_vol_breakout(
    *,
    h1_bars: list[Candle],
    symbol: str,
    exit_mode: BreakoutExitMode,
    spread_price: float,
    slippage_price: float,
) -> list[TradeRec]:
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    cfg = VolBreakoutConfig(exit_mode=exit_mode)
    strat = VolBreakoutStrategy(instrument=inst, config=cfg)

    trades: list[TradeRec] = []
    # Open pos: [is_buy, entry, cur_sl, tp_or_None, init_sl_dist, trail_active, best_extreme, filled_at]
    pos: list[Any] | None = None
    # Pending market entry from previous closed 1H bar: (is_buy, atr_1h)
    pending: tuple[bool, float] | None = None
    eps = cfg.price_epsilon

    for bar in h1_bars:
        # 1. Execute pending next-bar-open market entry (strict zero lookahead + spread)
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

        # 2. Update strategy causally so current bar's ATR is available for trailing AFTER bar close
        sig = strat.on_1h_bar(bar)
        cur_atr = strat.current_atr_1h or 0.0

        # 3. Manage open position (worst-case intrabar SL-first)
        if pos is not None:
            is_buy, entry, cur_sl, tp, init_sl_dist, trail_active, best_ext, filled_at = pos
            exited = False
            exit_px = 0.0
            reason = ""

            if is_buy:
                if bar.open <= cur_sl + eps:
                    exit_px = bar.open - slippage_price
                    reason = "TRAIL_SL" if trail_active else "GAP_SL"
                    exited = True
                elif bar.low <= cur_sl + eps:
                    exit_px = cur_sl - slippage_price
                    reason = "TRAIL_SL" if trail_active else "SL"
                    exited = True
                elif tp is not None and bar.high >= tp - eps:
                    exit_px = tp
                    reason = "TP"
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
                    reason = "TRAIL_SL" if trail_active else "GAP_SL"
                    exited = True
                elif bar.high >= cur_sl - eps:
                    exit_px = cur_sl + slippage_price
                    reason = "TRAIL_SL" if trail_active else "SL"
                    exited = True
                elif tp is not None and bar.low <= tp + eps:
                    exit_px = tp
                    reason = "TP"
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
                pnl_dist = (exit_px - entry) if is_buy else (entry - exit_px)
                trades.append(
                    TradeRec(
                        filled_at=filled_at,
                        year=filled_at.year,
                        is_buy=is_buy,
                        entry=entry,
                        sl_dist=init_sl_dist,
                        r_multiple=pnl_dist / init_sl_dist,
                        exit_reason=reason,
                    )
                )
                pos = None

        # 4. Queue new entry for next bar open if flat
        if sig is not None and pos is None and pending is None:
            pending = (sig.side == OrderSide.BUY, sig.atr_1h)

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


def _run_mc_500_breakout(
    *,
    h1_bars: list[Candle],
    trades: list[TradeRec],
    exit_mode: BreakoutExitMode,
    spread_price: float,
    slippage_price: float,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    n = len(trades)
    if n == 0 or len(h1_bars) < 200:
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

    opens = [b.open for b in h1_bars]
    highs = [b.high for b in h1_bars]
    lows = [b.low for b in h1_bars]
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
            end_j = min(n_bars, idx + 720)  # cap at 30 days

            for j in range(idx, end_j):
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


def _run_asset_worker(args: tuple[str, str, float, float, str]) -> dict[str, Any]:
    symbol, csv_name, spread_pts, slip_pts, group = args
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    m15_bars = load_ohlcv(DATA_DIR / csv_name, symbol=symbol, timeframe=Timeframe.M15)
    h1_bars = _resample_15m_to_1h(m15_bars)
    oos_h1 = [b for b in h1_bars if b.close_time_utc.year >= 2025]
    spread_px = spread_pts * inst.tick_size
    slip_px = slip_pts * inst.tick_size

    modes_out: dict[str, Any] = {}
    for idx, mode in enumerate(EXIT_MODES):
        trades = _simulate_vol_breakout(
            h1_bars=h1_bars,
            symbol=symbol,
            exit_mode=mode,
            spread_price=spread_px,
            slippage_price=slip_px,
        )
        is_tr = [t for t in trades if t.year <= 2024]
        oos_tr = [t for t in trades if t.year >= 2025]

        mc_oos, oos_seed_tot_r = _run_mc_500_breakout(
            h1_bars=oos_h1,
            trades=oos_tr,
            exit_mode=mode,
            spread_price=spread_px,
            slippage_price=slip_px,
            seed=20261204 + hash(symbol) % 10000 + idx * 100,
        )

        modes_out[mode.value] = {
            "is": _summarize(is_tr),
            "oos": _summarize(oos_tr),
            "mc500_oos": mc_oos,
            "oos_real_r_list": [t.r_multiple for t in oos_tr],
            "oos_mc500_seed_tot_r": oos_seed_tot_r,
        }

    return {
        "symbol": symbol,
        "group": group,
        "h1_bars": len(h1_bars),
        "date_range": f"{h1_bars[0].open_time_utc.strftime('%Y-%m-%d')} to {h1_bars[-1].close_time_utc.strftime('%Y-%m-%d')}",
        "modes": modes_out,
    }


def _pool_group(
    by_sym: dict[str, dict[str, Any]],
    symbols: tuple[str, ...],
    mode: BreakoutExitMode,
) -> dict[str, Any]:
    pooled_r: list[float] = []
    pooled_seeds = [0.0] * 500
    for sym in symbols:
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
    return {
        "trades": n,
        "win_rate_pct": round((wins / n) * 100.0, 1) if n else 0.0,
        "total_r": round(tot_r, 2),
        "expectancy_r": round(real_exp, 4),
        "pf_r": round(pf, 2),
        "mc500_p5_r": round(seed_exps[25], 4),
        "mc500_median_r": round(statistics.median(seed_exps), 4),
        "mc500_p95_r": round(seed_exps[475], 4),
        "percentile_rank": round(pct_rank, 1),
        "edge_gate_passed": pct_rank >= 95.0,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_asset_worker, ASSETS))

    by_sym = {r["symbol"]: r for r in results}

    print("=== Track 3: HTF Volatility Compression Breakout (1H/4H, 6 Assets) ===")
    for r in results:
        print(f"\n--- {r['symbol']} ({r['h1_bars']} 1H bars: {r['date_range']}) ---")
        for mode in EXIT_MODES:
            m = r["modes"][mode.value]
            is_s = m["is"]
            oos_s = m["oos"]
            mc = m["mc500_oos"]
            print(
                f"  {mode.value:13s} | IS: {is_s['trades']:3d}tr WR={is_s['win_rate_pct']:4.1f}% "
                f"Exp={is_s['expectancy_r']:+.3f}R Tot={is_s['total_r']:+6.1f}R PF={is_s['pf_r']:4.2f} DD={is_s['max_dd_r']:5.1f}R | "
                f"OOS: {oos_s['trades']:3d}tr WR={oos_s['win_rate_pct']:4.1f}% "
                f"Exp={oos_s['expectancy_r']:+.3f}R Tot={oos_s['total_r']:+6.1f}R PF={oos_s['pf_r']:4.2f} DD={oos_s['max_dd_r']:5.1f}R | "
                f"MC500={mc['smc_percentile_rank']:5.1f}%"
            )

    groups = {
        "crypto_oos": ("BTCUSD", "ETHUSD", "SOLUSD"),
        "fx_gold_oos": ("USDJPY", "EURUSD", "XAUUSD"),
    }
    combined_out: dict[str, dict[str, Any]] = {}
    for gname, syms in groups.items():
        combined_out[gname] = {}
        print(f"\n=== Combined {gname.upper()} {syms} (2025-2026) — 500-Seed Edge Gate ===")
        for mode in EXIT_MODES:
            c = _pool_group(by_sym, syms, mode)
            combined_out[gname][mode.value] = c
            print(
                f"  {mode.value:13s} | {c['trades']:3d}tr WR={c['win_rate_pct']:4.1f}% "
                f"Exp={c['expectancy_r']:+.4f}R Tot={c['total_r']:+6.1f}R PF={c['pf_r']:4.2f} | "
                f"Rand[{c['mc500_p5_r']:+.4f}, {c['mc500_median_r']:+.4f}, {c['mc500_p95_r']:+.4f}] "
                f"-> Percentile = {c['percentile_rank']:5.1f}% | EdgeGate(>=95%)={c['edge_gate_passed']}"
            )

    clean_assets = {
        sym: {
            "group": r["group"],
            "h1_bars": r["h1_bars"],
            "date_range": r["date_range"],
            "modes": {
                k: {"is": v["is"], "oos": v["oos"], "mc500_oos": v["mc500_oos"]}
                for k, v in r["modes"].items()
            },
        }
        for sym, r in by_sym.items()
    }
    out_json = ARTIFACTS_DIR / "track3_vol_breakout_audit.json"
    out_json.write_text(
        json.dumps({"assets": clean_assets, "combined_oos": combined_out}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Track 3 audit JSON to {out_json}")


if __name__ == "__main__":
    main()
