"""5-Year Forex Audit (USDJPY & EURUSD, 2021-2026) — IS/OOS, Session Breakdown & 500-Seed MC Edge Gate."""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from stratum.backtest import (
    BacktestConfig,
    EventDrivenBacktester,
    SimulatedTrade,
    export_trades_csv,
)
from stratum.core.filters import (
    FilterDecision,
    PassThroughFilter,
    RegimeSignalFilter,
    SignalFilter,
)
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
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

PAIRS: list[tuple[str, str, float, float]] = [
    ("USDJPY", "usdjpy_5y_15m.csv", 15.0, 5.0),
    ("EURUSD", "eurusd_5y_15m.csv", 10.0, 5.0),
]

FILTER_NAMES = ("Baseline_V0", "Model_A_Regime")

_SESSION_MAP = {
    0.0: "Asia",
    1.0: "London",
    2.0: "NY",
    3.0: "Rollover",
}


class _RecorderWrapper(SignalFilter):
    def __init__(self, inner: SignalFilter) -> None:
        self._inner = inner
        self.signals_by_id: dict[str, TradeSignal] = {}

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        dec = self._inner.evaluate(signal)
        if dec.allowed:
            self.signals_by_id[signal.signal_id] = signal
        return dec


def _summarize(trades: list[SimulatedTrade]) -> dict[str, Any]:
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
    wins = sum(1 for t in trades if t.is_win)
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


def _session_breakdown(trades: list[SimulatedTrade]) -> dict[str, dict[str, Any]]:
    by_sess: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades:
        sid = t.features.get("session_id", 0.0)
        by_sess[_SESSION_MAP.get(sid, "Other")].append(t)
    return {s: _summarize(by_sess[s]) for s in ("Asia", "London", "NY", "Rollover")}


def _extract_geoms(
    trades: list[SimulatedTrade],
    signals_by_id: dict[str, TradeSignal],
) -> list[tuple[bool, float, float, float | None]]:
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
    return geoms


def _mc_seed_total_r(
    *,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    geoms: list[tuple[bool, float, float, float | None]],
    slippage_price: float,
    partial_pct: float,
    rng: random.Random,
) -> float:
    n_bars = len(opens)
    max_start = n_bars - 250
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
    return tot_r


def _run_mc_500(
    *,
    bars: list[Candle],
    trades: list[SimulatedTrade],
    signals_by_id: dict[str, TradeSignal],
    slippage_price: float,
    partial_pct: float,
    seed: int,
) -> tuple[dict[str, Any], list[float]]:
    n = len(trades)
    if n == 0 or len(bars) < 300:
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
    geoms = _extract_geoms(trades, signals_by_id)
    rng = random.Random(seed)
    seed_tot_r = [
        _mc_seed_total_r(
            opens=opens,
            highs=highs,
            lows=lows,
            geoms=geoms,
            slippage_price=slippage_price,
            partial_pct=partial_pct,
            rng=rng,
        )
        for _ in range(500)
    ]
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


def _run_pair_worker(args: tuple[str, str, float, float]) -> dict[str, Any]:
    symbol, csv_name, spread_pts, slip_pts = args
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    inst = load_instruments(ROOT / "configs" / "instruments.toml")[symbol]
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.MINOR.value},
        }
    )
    bt_cfg = BacktestConfig(
        initial_equity=10_000.0,
        default_spread_points=spread_pts,
        sl_slippage_points=slip_pts,
    )
    bars = load_ohlcv(DATA_DIR / csv_name, symbol=symbol, timeframe=cfg.timeframes.minor)
    is_bars = [b for b in bars if b.close_time_utc.year <= 2024]
    oos_bars = [b for b in bars if b.close_time_utc.year >= 2025]
    slip_px = slip_pts * inst.tick_size

    filters: list[tuple[str, SignalFilter]] = [
        ("Baseline_V0", PassThroughFilter()),
        ("Model_A_Regime", RegimeSignalFilter(min_efficiency_ratio=0.30, min_atr_ratio=0.85)),
    ]

    per_filter: dict[str, Any] = {}
    for idx, (fname, flt) in enumerate(filters):
        rec = _RecorderWrapper(flt)
        res = EventDrivenBacktester(
            instrument=inst,
            strategy_config=cfg,
            backtest_config=bt_cfg,
            signal_filter=rec,
            use_internal_resampler=True,
        ).run(bars)

        out_csv = ARTIFACTS_DIR / f"trades_{symbol.lower()}_5y_{fname.lower()}.csv"
        export_trades_csv(res.trades, out_csv)

        is_tr = [t for t in res.trades if t.filled_at.year <= 2024]
        oos_tr = [t for t in res.trades if t.filled_at.year >= 2025]

        mc_is, _ = _run_mc_500(
            bars=is_bars,
            trades=is_tr,
            signals_by_id=rec.signals_by_id,
            slippage_price=slip_px,
            partial_pct=cfg.risk.partial_close_pct,
            seed=20261204 + hash(symbol) % 10000 + idx * 100 + 1,
        )
        mc_oos, oos_seed_tot_r = _run_mc_500(
            bars=oos_bars,
            trades=oos_tr,
            signals_by_id=rec.signals_by_id,
            slippage_price=slip_px,
            partial_pct=cfg.risk.partial_close_pct,
            seed=20261204 + hash(symbol) % 10000 + idx * 100 + 2,
        )

        per_filter[fname] = {
            "is_2021_2024": _summarize(is_tr),
            "oos_2025_2026": _summarize(oos_tr),
            "sessions_all": _session_breakdown(res.trades),
            "mc500_is": mc_is,
            "mc500_oos": mc_oos,
            "oos_real_r_list": [t.r_multiple for t in oos_tr],
            "oos_mc500_seed_tot_r": oos_seed_tot_r,
            "csv_path": str(out_csv),
        }

    return {
        "symbol": symbol,
        "bars": len(bars),
        "date_range": f"{bars[0].open_time_utc.strftime('%Y-%m-%d')} to {bars[-1].close_time_utc.strftime('%Y-%m-%d')}",
        "spread_points": spread_pts,
        "slippage_points": slip_pts,
        "filters": per_filter,
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        pair_results = list(pool.map(_run_pair_worker, PAIRS))

    by_symbol = {r["symbol"]: r for r in pair_results}

    print("=== 5-Year Forex Audit (USDJPY & EURUSD, 2021-2026) ===")
    for r in pair_results:
        sym = r["symbol"]
        print(f"\n--- {sym} ({r['bars']} bars: {r['date_range']}, spread={r['spread_points']}, slip={r['slippage_points']}) ---")
        for fname in FILTER_NAMES:
            f = r["filters"][fname]
            is_s = f["is_2021_2024"]
            oos_s = f["oos_2025_2026"]
            mc_is = f["mc500_is"]
            mc_oos = f["mc500_oos"]
            print(
                f"  {fname:15s} | IS: {is_s['trades']:3d}tr WR={is_s['win_rate_pct']:4.1f}% "
                f"Exp={is_s['expectancy_r']:+.3f}R Tot={is_s['total_r']:+6.1f}R PF={is_s['pf_r']:4.2f} DD={is_s['max_dd_r']:5.1f}R (MC={mc_is['smc_percentile_rank']:4.1f}%) | "
                f"OOS: {oos_s['trades']:3d}tr WR={oos_s['win_rate_pct']:4.1f}% "
                f"Exp={oos_s['expectancy_r']:+.3f}R Tot={oos_s['total_r']:+6.1f}R PF={oos_s['pf_r']:4.2f} DD={oos_s['max_dd_r']:5.1f}R (MC={mc_oos['smc_percentile_rank']:4.1f}%)"
            )
            sess_str = " | ".join(
                f"{s}:{f['sessions_all'][s]['trades']}tr({f['sessions_all'][s]['expectancy_r']:+.2f}R)"
                for s in ("Asia", "London", "NY", "Rollover")
            )
            print(f"                  Sessions(All): {sess_str}")

    print("\n=== Combined Forex OOS (USDJPY + EURUSD, 2025-2026) — 500-Seed Edge Gate ===")
    combined_oos: dict[str, Any] = {}
    for fname in FILTER_NAMES:
        pooled_r: list[float] = []
        pooled_seeds = [0.0] * 500
        for sym in ("USDJPY", "EURUSD"):
            f = by_symbol[sym]["filters"][fname]
            pooled_r.extend(f["oos_real_r_list"])
            for s_i, val in enumerate(f["oos_mc500_seed_tot_r"]):
                pooled_seeds[s_i] += val

        n = len(pooled_r)
        wins = sum(1 for x in pooled_r if x > 0.0)
        tot_r = sum(pooled_r)
        pos_r = sum(x for x in pooled_r if x > 0.0)
        neg_r = abs(sum(x for x in pooled_r if x < 0.0))
        pf = (pos_r / neg_r) if neg_r > 0.0 else 0.0
        real_exp = (tot_r / n) if n else 0.0
        seed_exps = sorted([(s / n) if n else 0.0 for s in pooled_seeds])
        pct_rank = (sum(1 for x in seed_exps if x < real_exp) / 500.0) * 100.0

        combined_oos[fname] = {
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
        c = combined_oos[fname]
        print(
            f"  {fname:15s} | {c['trades']:3d}tr WR={c['win_rate_pct']:4.1f}% "
            f"Exp={c['expectancy_r']:+.4f}R Tot={c['total_r']:+6.1f}R PF={c['pf_r']:4.2f} | "
            f"Rand[{c['mc500_p5_r']:+.4f}, {c['mc500_median_r']:+.4f}, {c['mc500_p95_r']:+.4f}] "
            f"-> Percentile = {c['smc_percentile_rank']:5.1f}% | EdgeGate(>=95%)={c['edge_gate_passed']}"
        )

    clean_pairs: dict[str, Any] = {}
    for sym, r in by_symbol.items():
        clean_f = {}
        for fname, f in r["filters"].items():
            clean_f[fname] = {
                "is_2021_2024": f["is_2021_2024"],
                "oos_2025_2026": f["oos_2025_2026"],
                "sessions_all": f["sessions_all"],
                "mc500_is": f["mc500_is"],
                "mc500_oos": f["mc500_oos"],
                "csv_path": f["csv_path"],
            }
        clean_pairs[sym] = {
            "bars": r["bars"],
            "date_range": r["date_range"],
            "spread_points": r["spread_points"],
            "slippage_points": r["slippage_points"],
            "filters": clean_f,
        }

    out_json = ARTIFACTS_DIR / "forex_5y_audit.json"
    out_json.write_text(
        json.dumps({"pairs": clean_pairs, "combined_oos_2025_2026": combined_oos}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full Forex 5Y audit JSON to {out_json}")


if __name__ == "__main__":
    main()
