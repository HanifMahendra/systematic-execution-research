"""Strict IS/OOS Trade Management A/B Test on 5-Year BTCUSD (mode='minor') + 500-seed MC Edge Gate.

Zero changes to any SMC detector. Compares predeclared Trade Management variants:
- V0_baseline    : BE + 50% partial at opposing 1H FVG, TP at 4H HH/LL
- V1_no_early_be : No BE/partial, full run to 4H HH/LL TP or SL
- V2_be_at_2r    : Move SL to BE (no partial) only after +2R reached, TP at 4H HH/LL
- V3_fixed_3r    : Full TP at 3R, no early BE
- V4a_fixed_4r   : Full TP at 4R, no early BE
- V4b_fixed_5r   : Full TP at 5R, no early BE

Strict Split:
- In-Sample (IS)     : 2022-01-01 -> 2024-12-31 (2022, 2023, 2024)
- Out-of-Sample (OOS): 2025-01-01 -> 2026-12-04 (2025, 2026)

Top 2 variants selected strictly by IS Expectancy (R), then evaluated with 500-seed
Matched Random-Entry Monte Carlo separately on IS and OOS.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from stratum.core.state_machine import MTFStateMachine
from stratum.feeds import load_ohlcv
from stratum.models import (
    Candle,
    Direction,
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


@dataclass(frozen=True, slots=True)
class VariantSpec:
    name: str
    use_opposing_fvg_be: bool
    be_at_r: float | None
    partial_pct: float
    fixed_tp_r: float | None


VARIANTS: list[VariantSpec] = [
    VariantSpec("V0_baseline", use_opposing_fvg_be=True, be_at_r=None, partial_pct=0.5, fixed_tp_r=None),
    VariantSpec("V1_no_early_be", use_opposing_fvg_be=False, be_at_r=None, partial_pct=0.0, fixed_tp_r=None),
    VariantSpec("V2_be_at_2r", use_opposing_fvg_be=False, be_at_r=2.0, partial_pct=0.0, fixed_tp_r=None),
    VariantSpec("V3_fixed_3r", use_opposing_fvg_be=False, be_at_r=None, partial_pct=0.0, fixed_tp_r=3.0),
    VariantSpec("V4a_fixed_4r", use_opposing_fvg_be=False, be_at_r=None, partial_pct=0.0, fixed_tp_r=4.0),
    VariantSpec("V4b_fixed_5r", use_opposing_fvg_be=False, be_at_r=None, partial_pct=0.0, fixed_tp_r=5.0),
]


@dataclass(frozen=True, slots=True)
class TradeRec:
    filled_at: datetime
    year: int
    is_buy: bool
    entry: float
    sl_dist: float
    tp_dist: float
    be_dist: float | None
    r_multiple: float
    exit_reason: str


def _simulate_variant(
    *,
    bars: list[Candle],
    signals: dict[int, TradeSignal],
    biases: list[Direction],
    variant: VariantSpec,
    spread_price: float,
    slippage_price: float,
    max_pending_bars: int = 48,
    eps: float = 1e-6,
) -> tuple[list[TradeRec], int]:
    """Bar-by-bar conservative replay over pre-extracted deterministic Level 1 signals."""
    trades: list[TradeRec] = []
    cancelled = 0

    # Pending state: (sig, tp_price, be_price, bars_waited)
    pending: tuple[TradeSignal, float, float | None, int] | None = None
    # Open pos: (sig, filled_at, tp_px, be_px, cur_sl, be_active, partial_r, rem_weight)
    pos: list[Any] | None = None

    for i, bar in enumerate(bars):
        # 1. Manage open position
        if pos is not None:
            sig, filled_at, tp_px, be_px, cur_sl, be_active, partial_r, rem_w = pos
            is_buy = sig.side == OrderSide.BUY
            entry = sig.entry_price
            sl_dist = abs(entry - sig.stop_loss)
            exited = False
            exit_r = 0.0
            reason = ""

            if is_buy:
                if bar.open <= cur_sl + eps:
                    exit_px = bar.open - slippage_price
                    exit_r = partial_r + rem_w * ((exit_px - entry) / sl_dist)
                    reason = "BE" if be_active else "GAP_SL"
                    exited = True
                elif bar.low <= cur_sl + eps:
                    exit_px = cur_sl - slippage_price
                    exit_r = partial_r + rem_w * ((exit_px - entry) / sl_dist)
                    reason = "BE" if be_active else "SL"
                    exited = True
                elif bar.high >= tp_px - eps:
                    exit_r = partial_r + rem_w * ((tp_px - entry) / sl_dist)
                    reason = "TP"
                    exited = True
                elif not be_active and be_px is not None and bar.high >= be_px - eps:
                    pos[5] = True
                    pos[4] = entry
                    if variant.partial_pct > 0.0:
                        pos[6] = variant.partial_pct * ((be_px - entry) / sl_dist)
                        pos[7] = 1.0 - variant.partial_pct
            else:
                if bar.open >= cur_sl - eps:
                    exit_px = bar.open + slippage_price
                    exit_r = partial_r + rem_w * ((entry - exit_px) / sl_dist)
                    reason = "BE" if be_active else "GAP_SL"
                    exited = True
                elif bar.high >= cur_sl - eps:
                    exit_px = cur_sl + slippage_price
                    exit_r = partial_r + rem_w * ((entry - exit_px) / sl_dist)
                    reason = "BE" if be_active else "SL"
                    exited = True
                elif bar.low <= tp_px + eps:
                    exit_r = partial_r + rem_w * ((entry - tp_px) / sl_dist)
                    reason = "TP"
                    exited = True
                elif not be_active and be_px is not None and bar.low <= be_px + eps:
                    pos[5] = True
                    pos[4] = entry
                    if variant.partial_pct > 0.0:
                        pos[6] = variant.partial_pct * ((entry - be_px) / sl_dist)
                        pos[7] = 1.0 - variant.partial_pct

            if exited:
                trades.append(
                    TradeRec(
                        filled_at=filled_at,
                        year=filled_at.year,
                        is_buy=is_buy,
                        entry=entry,
                        sl_dist=sl_dist,
                        tp_dist=abs(tp_px - entry),
                        be_dist=abs(be_px - entry) if be_px is not None else None,
                        r_multiple=exit_r,
                        exit_reason=reason,
                    )
                )
                pos = None

        # 2. Manage pending limit order
        elif pending is not None:
            sig, tp_px, be_px, waited = pending
            is_buy = sig.side == OrderSide.BUY
            entry = sig.entry_price
            sl_dist = abs(entry - sig.stop_loss)

            tp_hit = (bar.high >= tp_px - eps) if is_buy else (bar.low <= tp_px + eps)
            if tp_hit:
                cancelled += 1
                pending = None
            else:
                filled = (
                    (bar.low + spread_price <= entry + eps)
                    if is_buy
                    else (bar.high - spread_price >= entry - eps)
                )
                if filled:
                    sl_same_bar = (
                        (bar.low <= sig.stop_loss + eps)
                        if is_buy
                        else (bar.high >= sig.stop_loss - eps)
                    )
                    if sl_same_bar:
                        exit_px = (
                            sig.stop_loss - slippage_price
                            if is_buy
                            else sig.stop_loss + slippage_price
                        )
                        exit_r = (
                            (exit_px - entry) / sl_dist if is_buy else (entry - exit_px) / sl_dist
                        )
                        trades.append(
                            TradeRec(
                                filled_at=bar.close_time_utc,
                                year=bar.close_time_utc.year,
                                is_buy=is_buy,
                                entry=entry,
                                sl_dist=sl_dist,
                                tp_dist=abs(tp_px - entry),
                                be_dist=abs(be_px - entry) if be_px is not None else None,
                                r_multiple=exit_r,
                                exit_reason="SL",
                            )
                        )
                    else:
                        pos = [
                            sig,
                            bar.close_time_utc,
                            tp_px,
                            be_px,
                            sig.stop_loss,
                            False,
                            0.0,
                            1.0,
                        ]
                    pending = None
                else:
                    waited += 1
                    if waited >= max_pending_bars:
                        cancelled += 1
                        pending = None
                    else:
                        pending = (sig, tp_px, be_px, waited)

        # 3. Cancel pending on 4H bias flip
        if pending is not None:
            sig = pending[0]
            bias = biases[i]
            if (sig.side == OrderSide.BUY and bias == Direction.BEARISH) or (
                sig.side == OrderSide.SELL and bias == Direction.BULLISH
            ):
                cancelled += 1
                pending = None

        # 4. Place new pending order if flat
        if pos is None and pending is None and i in signals:
            sig = signals[i]
            is_buy = sig.side == OrderSide.BUY
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            if variant.fixed_tp_r is not None:
                tp_px = (
                    sig.entry_price + variant.fixed_tp_r * sl_dist
                    if is_buy
                    else sig.entry_price - variant.fixed_tp_r * sl_dist
                )
            else:
                tp_px = sig.take_profit

            be_px: float | None = None
            if variant.use_opposing_fvg_be and sig.be_trigger_zone is not None:
                be_px = sig.be_trigger_zone.low if is_buy else sig.be_trigger_zone.high
            elif variant.be_at_r is not None:
                be_px = (
                    sig.entry_price + variant.be_at_r * sl_dist
                    if is_buy
                    else sig.entry_price - variant.be_at_r * sl_dist
                )

            pending = (sig, tp_px, be_px, 0)

    return trades, cancelled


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


def _random_entry_mc_500(
    *,
    bars: list[Candle],
    trades: list[TradeRec],
    variant: VariantSpec,
    slippage_price: float,
    seeds: int = 500,
    seed_offset: int = 0,
) -> dict[str, Any]:
    if not trades or len(bars) < 300:
        return {"seeds": seeds, "real_expectancy_r": 0.0, "percentile_rank": 0.0}

    n_bars = len(bars)
    opens = [b.open for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]

    geoms = [
        (
            t.is_buy,
            t.sl_dist / t.entry,
            t.tp_dist / t.entry,
            (t.be_dist / t.entry) if t.be_dist is not None else None,
        )
        for t in trades
    ]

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
                        if variant.partial_pct > 0.0:
                            partial_r = variant.partial_pct * ((be_lvl - entry) / sl_dist)
                            rem_w = 1.0 - variant.partial_pct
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
                        if variant.partial_pct > 0.0:
                            partial_r = variant.partial_pct * ((entry - be_lvl) / sl_dist)
                            rem_w = 1.0 - variant.partial_pct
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
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.MINOR.value},
        }
    )

    bars = load_ohlcv(DATA_PATH, symbol="BTCUSD", timeframe=cfg.timeframes.minor)
    spread_price = 50.0 * btcusd.tick_size
    slippage_price = 20.0 * btcusd.tick_size

    # Pass 1: Extract exact deterministic Level 1 signal & 4H bias stream ONCE
    sm = MTFStateMachine(instrument=btcusd, config=cfg, equity=10_000.0, use_internal_resampler=True)
    signals: dict[int, TradeSignal] = {}
    biases: list[Direction] = []
    for i, b in enumerate(bars):
        step = sm.on_minor_bar(b, spread_price=spread_price)
        biases.append(step.structure.bias)
        if step.signal is not None:
            signals[i] = step.signal

    print(f"Extracted {len(signals)} raw Level 1 'minor' signals across {len(bars)} bars.\n")

    is_bars = [b for b in bars if b.close_time_utc.year <= 2024]
    oos_bars = [b for b in bars if b.close_time_utc.year >= 2025]

    results: dict[str, Any] = {}
    trades_by_variant: dict[str, list[TradeRec]] = {}

    for v in VARIANTS:
        trades, canc = _simulate_variant(
            bars=bars,
            signals=signals,
            biases=biases,
            variant=v,
            spread_price=spread_price,
            slippage_price=slippage_price,
        )
        trades_by_variant[v.name] = trades
        is_trades = [t for t in trades if t.year <= 2024]
        oos_trades = [t for t in trades if t.year >= 2025]

        by_yr: dict[str, list[TradeRec]] = defaultdict(list)
        for t in trades:
            by_yr[str(t.year)].append(t)

        is_sum = _summarize(is_trades)
        oos_sum = _summarize(oos_trades)
        all_sum = _summarize(trades)
        yr_sum = {yr: _summarize(by_yr[yr]) for yr in sorted(by_yr.keys())}

        results[v.name] = {
            "cancelled": canc,
            "is_2022_2024": is_sum,
            "oos_2025_2026": oos_sum,
            "overall": all_sum,
            "yearly": yr_sum,
        }

        print(
            f"{v.name:15s} | IS(22-24): {is_sum['trades']:3d}tr WR={is_sum['win_rate_pct']:4.1f}% "
            f"Exp={is_sum['expectancy_r']:+.3f}R PF={is_sum['pf_r']:4.2f} DD={is_sum['max_dd_r']:5.1f}R | "
            f"OOS(25-26): {oos_sum['trades']:3d}tr WR={oos_sum['win_rate_pct']:4.1f}% "
            f"Exp={oos_sum['expectancy_r']:+.3f}R PF={oos_sum['pf_r']:4.2f} DD={oos_sum['max_dd_r']:5.1f}R"
        )
        yr_line = "  Years(TotalR): " + " | ".join(
            f"{yr}:{yr_sum[yr]['total_r']:+.1f}R" for yr in ("2022", "2023", "2024", "2025", "2026")
            if yr in yr_sum
        )
        print(yr_line)

    # Select Top 2 variants strictly by In-Sample (2022-2024) Expectancy (R)
    ranked_is = sorted(
        VARIANTS,
        key=lambda v: results[v.name]["is_2022_2024"]["expectancy_r"],
        reverse=True,
    )
    top2 = ranked_is[:2]
    print(f"\n=== 500-Seed Random-Entry MC Edge Gate (Top 2 by IS Expectancy: {[v.name for v in top2]}) ===")

    mc_results: dict[str, Any] = {}
    for idx, v in enumerate(top2):
        trades = trades_by_variant[v.name]
        is_tr = [t for t in trades if t.year <= 2024]
        oos_tr = [t for t in trades if t.year >= 2025]

        mc_is = _random_entry_mc_500(
            bars=is_bars, trades=is_tr, variant=v, slippage_price=slippage_price, seeds=500, seed_offset=idx * 10
        )
        mc_oos = _random_entry_mc_500(
            bars=oos_bars, trades=oos_tr, variant=v, slippage_price=slippage_price, seeds=500, seed_offset=idx * 10 + 1
        )
        mc_results[v.name] = {"is": mc_is, "oos": mc_oos}

        print(
            f"  {v.name:15s} IS  : SMC={mc_is['real_expectancy_r']:+.4f}R vs "
            f"Rand[{mc_is['random_p5_r']:+.4f}, {mc_is['random_median_r']:+.4f}, {mc_is['random_p95_r']:+.4f}] "
            f"-> Percentile = {mc_is['smc_percentile_rank']:.1f}%"
        )
        print(
            f"  {v.name:15s} OOS : SMC={mc_oos['real_expectancy_r']:+.4f}R vs "
            f"Rand[{mc_oos['random_p5_r']:+.4f}, {mc_oos['random_median_r']:+.4f}, {mc_oos['random_p95_r']:+.4f}] "
            f"-> Percentile = {mc_oos['smc_percentile_rank']:.1f}%"
        )

    out_path = ARTIFACTS_DIR / "btc_5y_tm_ab_test.json"
    out_path.write_text(
        json.dumps({"variants": results, "top2_is_mc500": mc_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full A/B test JSON to {out_path}")


if __name__ == "__main__":
    main()
