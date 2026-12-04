"""Strict Anti-Leakage Regime Filter & Walk-Forward Meta-Labeling Audit on 5Y BTCUSD (V0_baseline).

Protocol:
1. Extract 5Y BTCUSD V0_baseline ('minor') trades with 8 strictly causal features
   (including 4H Kaufman Efficiency Ratio, 4H ATR Ratio, 4H Range Position).
2. Strict IS (2022-2024) vs OOS (2025-2026) split. OOS is NEVER touched during selection.
3. Expanding Walk-Forward CV inside IS (Fold 1: 2022->2023, Fold 2: 2022-2023->2024):
   - Model A  : Zero-ML RegimeRuleFilter
   - Model B1 : Regularized LogisticRegression (L2 + StandardScaler, sample_weight=|R|)
   - Model B2 : Shallow DecisionTree / RandomForest (max_depth=2, min_samples_leaf=15, sample_weight=|R|)
4. Refit locked models on full IS (2022-2024), plug each `SignalFilter` directly into
   `EventDrivenBacktester`, and evaluate ONCE on OOS (2025-2026).
5. Run 500-seed Matched Random-Entry Monte Carlo Edge Gate on OOS (2025-2026).
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from stratum.backtest import BacktestConfig, EventDrivenBacktester, SimulatedTrade
from stratum.core.filters import (
    FilterDecision,
    MetaLabelingFilter,
    PassThroughFilter,
    RegimeRuleFilter,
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
DATA_PATH = ROOT / "data" / "btcusd_15m_5y.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

FEATURE_NAMES = [
    "fvg_size_atr",
    "sweep_wick_ratio",
    "dist_to_target_atr",
    "rr_ratio",
    "session_id",
    "htf_4h_efficiency_ratio",
    "htf_4h_atr_ratio",
    "htf_4h_range_pos",
]


class _RecorderWrapper(SignalFilter):
    """Wraps any SignalFilter and records accepted TradeSignals for exact MC geometry."""

    def __init__(self, inner: SignalFilter) -> None:
        self._inner = inner
        self.signals_by_id: dict[str, TradeSignal] = {}

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        dec = self._inner.evaluate(signal)
        if dec.allowed:
            self.signals_by_id[signal.signal_id] = signal
        return dec


def _extract_xyw(trades: list[SimulatedTrade]) -> tuple[list[list[float]], list[int], list[float]]:
    x = [[float(t.features.get(f, 0.0)) for f in FEATURE_NAMES] for t in trades]
    y = [1 if t.is_win else 0 for t in trades]
    w = [max(abs(t.r_multiple), 0.05) for t in trades]
    return x, y, w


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


def _select_model_a_zero_ml(is_trades: list[SimulatedTrade]) -> tuple[RegimeRuleFilter, dict[str, Any]]:
    """Select best simple 4H regime rule strictly on IS (2022-2024) with >= 35% trade retention."""
    min_keep = int(len(is_trades) * 0.35)
    best_exp = -999.0
    best_params = {"min_er": 0.0, "min_atr_ratio": 0.0, "max_range_pos": 1.0}

    for min_er in (0.0, 0.20, 0.30, 0.40):
        for min_atr in (0.0, 0.85, 1.0):
            for max_rpos in (1.0, 0.65, 0.50):
                kept = [
                    t
                    for t in is_trades
                    if t.features.get("htf_4h_efficiency_ratio", 0.0) >= min_er
                    and t.features.get("htf_4h_atr_ratio", 1.0) >= min_atr
                    and t.features.get("htf_4h_range_pos", 0.5) <= max_rpos
                ]
                if len(kept) < min_keep:
                    continue
                exp = sum(t.r_multiple for t in kept) / len(kept)
                if exp > best_exp:
                    best_exp = exp
                    best_params = {
                        "min_er": min_er,
                        "min_atr_ratio": min_atr,
                        "max_range_pos": max_rpos,
                    }

    flt = RegimeRuleFilter(
        min_efficiency_ratio=best_params["min_er"],
        min_atr_ratio=best_params["min_atr_ratio"],
        max_range_pos=best_params["max_range_pos"],
    )
    return flt, {**best_params, "is_cv_exp_r": round(best_exp, 4)}


def _walk_forward_select_ml(
    is_trades: list[SimulatedTrade],
    candidates: list[tuple[str, Any]],
) -> tuple[MetaLabelingFilter, dict[str, Any]]:
    """Expanding Walk-Forward CV inside IS (Fold 1: 2022->2023, Fold 2: 2022-2023->2024)."""
    t_2022 = [t for t in is_trades if t.filled_at.year == 2022]
    t_2023 = [t for t in is_trades if t.filled_at.year == 2023]
    t_2024 = [t for t in is_trades if t.filled_at.year == 2024]
    folds = [(t_2022, t_2023), (t_2022 + t_2023, t_2024)]
    val_total = len(t_2023) + len(t_2024)
    min_keep = int(val_total * 0.35)

    best_exp = -999.0
    best_name = candidates[0][0]
    best_factory = candidates[0][1]
    best_thr = 0.50

    for name, factory in candidates:
        oof_probs: list[tuple[float, SimulatedTrade]] = []
        for tr_fold, va_fold in folds:
            x_tr, y_tr, w_tr = _extract_xyw(tr_fold)
            x_va, _, _ = _extract_xyw(va_fold)
            clf = factory()
            if isinstance(clf, Pipeline):
                clf.fit(x_tr, y_tr, clf__sample_weight=w_tr)
            else:
                clf.fit(x_tr, y_tr, sample_weight=w_tr)
            probs = clf.predict_proba(x_va)[:, 1]
            for p, tr in zip(probs, va_fold, strict=True):
                oof_probs.append((float(p), tr))

        for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
            kept = [tr for p, tr in oof_probs if p >= thr]
            if len(kept) < min_keep:
                continue
            exp = sum(t.r_multiple for t in kept) / len(kept)
            if exp > best_exp:
                best_exp = exp
                best_name = name
                best_factory = factory
                best_thr = thr

    # Refit winning model ONCE on full IS (2022-2024) and lock threshold
    x_is, y_is, w_is = _extract_xyw(is_trades)
    final_clf = best_factory()
    if isinstance(final_clf, Pipeline):
        final_clf.fit(x_is, y_is, clf__sample_weight=w_is)
    else:
        final_clf.fit(x_is, y_is, sample_weight=w_is)

    meta_filter = MetaLabelingFilter(
        model=final_clf,
        feature_names=FEATURE_NAMES,
        threshold=best_thr,
    )
    return meta_filter, {
        "model": best_name,
        "threshold": best_thr,
        "is_wf_cv_exp_r": round(best_exp, 4),
    }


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
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.MINOR.value},
        }
    )
    bt_cfg = BacktestConfig(
        initial_equity=10_000.0,
        default_spread_points=50.0,
        sl_slippage_points=20.0,
    )

    bars = load_ohlcv(DATA_PATH, symbol="BTCUSD", timeframe=cfg.timeframes.minor)
    oos_bars = [b for b in bars if b.close_time_utc.year >= 2025]

    # 1. Baseline run (PassThroughFilter) to build IS training dataset
    base_rec = _RecorderWrapper(PassThroughFilter())
    base_res = EventDrivenBacktester(
        instrument=btcusd,
        strategy_config=cfg,
        backtest_config=bt_cfg,
        signal_filter=base_rec,
        use_internal_resampler=True,
    ).run(bars)

    # Audit 0 NaN/inf across all 8 features
    nan_count = sum(
        1
        for t in base_res.trades
        for f in FEATURE_NAMES
        if f not in t.features or math.isnan(t.features[f]) or math.isinf(t.features[f])
    )
    assert nan_count == 0, f"Found {nan_count} NaN/inf/missing feature values!"
    print(f"Baseline extracted: {len(base_res.trades)} trades, 8 causal features verified (0 NaN/inf).")

    is_base_trades = [t for t in base_res.trades if t.filled_at.year <= 2024]
    base_2023 = sum(1 for t in base_res.trades if t.filled_at.year == 2023)
    base_2025 = sum(1 for t in base_res.trades if t.filled_at.year == 2025)

    # 2. Strict IS-Only Selection (OOS 2025-2026 NEVER read!)
    model_a, info_a = _select_model_a_zero_ml(is_base_trades)

    logreg_candidates = [
        (
            f"LogReg_C={c}",
            lambda c=c: Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(C=c, max_iter=1000))]
            ),
        )
        for c in (0.05, 0.2, 1.0)
    ]
    model_b1, info_b1 = _walk_forward_select_ml(is_base_trades, logreg_candidates)

    tree_candidates = [
        (
            "DecisionTree_d2_leaf15",
            lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=15, random_state=42),
        ),
        (
            "RandomForest_d2_leaf15",
            lambda: RandomForestClassifier(
                n_estimators=100, max_depth=2, min_samples_leaf=15, random_state=42
            ),
        ),
    ]
    model_b2, info_b2 = _walk_forward_select_ml(is_base_trades, tree_candidates)

    print("\nSelected strictly on IS (2022-2024):")
    print("  Model A  (Zero-ML) :", info_a)
    print("  Model B1 (LogReg)  :", info_b1)
    print("  Model B2 (Tree/RF) :", info_b2)

    # 3. Single-Shot End-to-End Evaluation (each locked SignalFilter plugged into Backtester)
    models: list[tuple[str, SignalFilter, dict[str, Any]]] = [
        ("Baseline_V0", PassThroughFilter(), {}),
        ("Model_A_Regime", model_a, info_a),
        ("Model_B1_LogReg", model_b1, info_b1),
        ("Model_B2_TreeRF", model_b2, info_b2),
    ]

    summary: dict[str, Any] = {}
    oos_trades_map: dict[str, tuple[list[SimulatedTrade], dict[str, TradeSignal]]] = {}

    print("\n=== Single-Shot End-to-End Comparison (IS 2022-2024 vs OOS 2025-2026) ===")
    for name, flt, info in models:
        rec = _RecorderWrapper(flt)
        res = EventDrivenBacktester(
            instrument=btcusd,
            strategy_config=cfg,
            backtest_config=bt_cfg,
            signal_filter=rec,
            use_internal_resampler=True,
        ).run(bars)

        is_tr = [t for t in res.trades if t.filled_at.year <= 2024]
        oos_tr = [t for t in res.trades if t.filled_at.year >= 2025]
        oos_trades_map[name] = (oos_tr, rec.signals_by_id)

        n_2023 = sum(1 for t in res.trades if t.filled_at.year == 2023)
        n_2025 = sum(1 for t in res.trades if t.filled_at.year == 2025)
        filt_2023_pct = round(((base_2023 - n_2023) / base_2023) * 100.0, 1) if base_2023 else 0.0
        filt_2025_pct = round(((base_2025 - n_2025) / base_2025) * 100.0, 1) if base_2025 else 0.0

        is_s = _summarize(is_tr)
        oos_s = _summarize(oos_tr)

        summary[name] = {
            "selection_info": info,
            "is_2022_2024": is_s,
            "oos_2025_2026": oos_s,
            "choppy_2023_filtered_pct": filt_2023_pct,
            "choppy_2025_filtered_pct": filt_2025_pct,
        }

        print(
            f"{name:16s} | IS: {is_s['trades']:3d}tr WR={is_s['win_rate_pct']:4.1f}% "
            f"Exp={is_s['expectancy_r']:+.3f}R Tot={is_s['total_r']:+6.1f}R PF={is_s['pf_r']:4.2f} DD={is_s['max_dd_r']:5.1f}R | "
            f"OOS: {oos_s['trades']:3d}tr WR={oos_s['win_rate_pct']:4.1f}% "
            f"Exp={oos_s['expectancy_r']:+.3f}R Tot={oos_s['total_r']:+6.1f}R PF={oos_s['pf_r']:4.2f} DD={oos_s['max_dd_r']:5.1f}R | "
            f"Filt(23/25)={filt_2023_pct:.0f}%/{filt_2025_pct:.0f}%"
        )

    # 4. 500-Seed Monte Carlo Edge Gate on OOS (2025-2026) for all filtered models + baseline
    print("\n=== 500-Seed Random-Entry MC Edge Gate on OOS (2025-2026) ===")
    mc_oos_all: dict[str, Any] = {}
    slip_px = 20.0 * btcusd.tick_size
    for idx, (name, _, _) in enumerate(models):
        oos_tr, sig_map = oos_trades_map[name]
        mc = _random_entry_mc_500(
            bars=oos_bars,
            trades=oos_tr,
            signals_by_id=sig_map,
            slippage_price=slip_px,
            partial_pct=cfg.risk.partial_close_pct,
            seeds=500,
            seed_offset=300 + idx * 10,
        )
        mc_oos_all[name] = mc
        print(
            f"  {name:16s} OOS: SMC={mc['real_expectancy_r']:+.4f}R vs "
            f"Rand[{mc['random_p5_r']:+.4f}, {mc['random_median_r']:+.4f}, {mc['random_p95_r']:+.4f}] "
            f"-> Percentile = {mc['smc_percentile_rank']:.1f}%"
        )

    out_path = ARTIFACTS_DIR / "btc_5y_meta_labeling_audit.json"
    out_path.write_text(
        json.dumps({"models": summary, "mc500_oos": mc_oos_all}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full Meta-Labeling audit JSON to {out_path}")


if __name__ == "__main__":
    main()
