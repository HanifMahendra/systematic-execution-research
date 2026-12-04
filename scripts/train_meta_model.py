"""Reproducibly train and save Model_B2_TreeRF strictly on In-Sample BTCUSD (2022-2024).

Zero OOS leakage: filters bars/trades to `year <= 2024` before fitting, then saves
`models/btc_rf_is_2022_2024.joblib` with locked threshold (0.40) and feature schema.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from stratum.backtest import BacktestConfig, EventDrivenBacktester
from stratum.core.filters import MetaLabelingFilter
from stratum.feeds import load_ohlcv
from stratum.models import EntryPOIMode, StrategyConfig, load_instruments, load_strategy_config

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "btcusd_15m_5y.csv"
OUT_MODEL = ROOT / "models" / "btc_rf_is_2022_2024.joblib"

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


def main() -> None:
    base_cfg = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    btcusd = load_instruments(ROOT / "configs" / "instruments.toml")["BTCUSD"]
    cfg = StrategyConfig.model_validate(
        {
            **base_cfg.model_dump(),
            "smc": {**base_cfg.smc.model_dump(), "entry_poi_mode": EntryPOIMode.MINOR.value},
        }
    )

    all_bars = load_ohlcv(DATA_PATH, symbol="BTCUSD", timeframe=cfg.timeframes.minor)
    # Strict anti-leakage: only In-Sample bars (2022-2024) enter training!
    is_bars = [b for b in all_bars if b.close_time_utc.year <= 2024]

    bt = EventDrivenBacktester(
        instrument=btcusd,
        strategy_config=cfg,
        backtest_config=BacktestConfig(
            initial_equity=10_000.0,
            default_spread_points=50.0,
            sl_slippage_points=20.0,
        ),
        use_internal_resampler=True,
    )
    res = bt.run(is_bars)
    trades = res.trades
    assert len(trades) > 0, "No IS trades generated for training."

    x_train = [[float(t.features.get(f, 0.0)) for f in FEATURE_NAMES] for t in trades]
    y_train = [1 if t.is_win else 0 for t in trades]
    w_train = [max(abs(t.r_multiple), 0.05) for t in trades]

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=2,
        min_samples_leaf=15,
        random_state=42,
    )
    clf.fit(x_train, y_train, sample_weight=w_train)

    flt = MetaLabelingFilter(
        model=clf,
        feature_names=FEATURE_NAMES,
        threshold=0.40,
        metadata={
            "symbol": "BTCUSD",
            "train_split": "2022-01-01 to 2024-12-31 (strict IS only)",
            "train_trades": len(trades),
            "model_spec": "RandomForestClassifier(n_estimators=100, max_depth=2, min_samples_leaf=15, random_state=42)",
            "trained_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    flt.save(OUT_MODEL)
    print(f"Saved IS-only Model_B2_TreeRF ({len(trades)} trades) -> {OUT_MODEL}")


if __name__ == "__main__":
    main()
