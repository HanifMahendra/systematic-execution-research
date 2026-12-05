# systematic-execution-research

**Event-Driven Multi-Timeframe Quantitative Research & Execution Engine** (`stratum` package) built in Python.  
One deterministic bar-by-bar core powers real-time scanning (**Level 1**), zero-lookahead historical backtesting (**Level 2**), and fail-closed broker execution (**Level 3**) across Crypto (`BTCUSD`, `ETHUSD`, `SOLUSD`), Metals (`XAUUSD`), and Forex (`USDJPY`, `EURUSD`).

> **Empirical Research Policy:** No strategy is promoted beyond research unless it clears a **500-seed Matched Random-Entry Monte Carlo Edge Gate (`>= 95th percentile`)** out-of-sample after realistic spread, slippage, and overnight carry costs.  
> **Current Status:** Track 1 & Track 2 remain `NO-LIVE`. **Track 3 (`FX+Gold fixed_2_5r`) is the first strategy to clear the Edge Gate (`98.2%` base, `98.6%` under 1.5x friction + overnight swap) and is cleared for Forward Demo / Paper Testing** (`DRY_RUN` / `DEMO_ONLY` lock remains active until forward demo confirms).

---

## Architecture (Level 1 → Level 3)

```mermaid
flowchart LR
    Feed["OHLCV Feed\n(CSV / Parquet / Binance Live)"] --> Resampler["Closed-Bar MTF Resampler\n(15M -> 1H -> 4H, NY 17:00)"]
    Resampler --> Core["Level 1 Core Engine\n(Structure, POI, Sweep, CISD/MSS, Risk, News)"]
    Core --> Filter["Plug-in SignalFilter\n(PassThrough / Regime / Meta-ML)"]
    Filter --> L1["Level 1: CLI Scan\n& Fail-Safe Webhooks"]
    Filter --> L2["Level 2: Event-Driven Backtester\n(Worst-Case Intrabar + ML CSV)"]
    Filter --> Guard["Level 3: SafetyGuardrails\n(SQLite StateStore, Kill-Switch)"]
    Guard --> Broker["BrokerAdapter\n(PaperAdapter / Lazy MT5Adapter)"]
```

### Core Engineering Guarantees

- **Zero Lookahead Bias:** Higher-timeframe (1H/4H) candles and causal 4H regime features (`htf_4h_efficiency_ratio`, `htf_4h_atr_ratio`, `htf_4h_range_pos`) are visible only after `close_time <= current_bar.close_time`, verified by future-mutation invariance tests.
- **Conservative Event-Driven Simulation:** Worst-case intrabar resolution (SL always beats TP on same-bar touch), spread-adjusted limit fills, adverse slippage on stop/rollover exits, micro-SL sanity floors (`min_sl_atr_mult = 0.5`, `min_sl_spread_mult = 3.0`), and automatic pending cancellation on news blackout or missed trades.
- **Multi-Asset `InstrumentSpec`:** Dynamic tick-value and SL buffer calculation per asset class (`forex`, `metal`, `crypto`) without hardcoded Forex pip formulas.
- **Fail-Closed Level 3 Guardrails:** Persistent `SQLiteStateStore` (idempotency lock + daily loss kill-switch `2%` + BE targets survive restarts), `magic_number` isolation from manual positions, startup reconciliation, fail-safe Telegram/Discord webhooks, and dual opt-in live unlock (`execution_mode = "LIVE"` + `STRATUM_ALLOW_LIVE=true`).

---

## Research Branches & Empirical Findings

### Track 1 — `research/mtf-structure-meta` (MTF Structure + Regime / Meta-Labeling)

Evaluated **5+ years (~937k 15M bars)** across 6 assets (`V0_baseline`, `entry_poi_mode = "minor"`, opposing 1H FVG partial+BE, 4H HH/LL TP) with strict **IS (`2021/2022–2024`) vs OOS (`2025–2026`)** separation and zero retrain for cross-asset transfer (`models/btc_rf_is_2022_2024.joblib` trained strictly on BTC IS `2022–2024`):

| Asset (Bars / Costs) | Filter | IS (Tr / WR / Exp / PF / DD) | OOS `25–26` (Tr / WR / Exp / TotR / PF / DD) | OOS MC500 | Edge Gate (`>= 95%`) |
|---|---|---|---|---:|---|
| **BTCUSD** *(172k, 50/20)* | `Baseline_V0` | 135tr \| 50.4% \| -0.013R \| 0.97 \| 17.3R | 114tr \| 44.7% \| +0.183R \| +20.9R \| 1.33 \| 25.4R | 80.8% | Not cleared |
| **BTCUSD** | `RegimeSignalFilter` | 59tr \| 57.6% \| +0.152R \| 1.39 \| 6.0R | 57tr \| 47.4% \| +0.191R \| +10.9R \| 1.37 \| 13.6R | 72.2% | Not cleared |
| **BTCUSD** | **`Model_B2_TreeRF`** | 90tr \| 54.4% \| +0.192R \| 1.45 \| 8.0R | 73tr \| 45.2% \| **+0.411R** \| **+30.0R** \| **1.77** \| **12.7R** | **90.6%** | **Not cleared** |
| **ETHUSD** *(172k, 10/5)* | `Model_B2_Transfer` | 122tr \| 42.6% \| -0.327R \| 0.43 \| 40.7R | 73tr \| 52.1% \| +0.340R \| +24.8R \| 1.73 \| 10.4R | 83.2% | Not cleared |
| **SOLUSD** *(172k, 2/2)* | `Model_B2_Transfer` | 83tr \| 42.2% \| +0.378R \| 1.66 \| 19.5R | 73tr \| 42.5% \| -0.146R \| -10.7R \| 0.75 \| 15.6R | 40.2% | Not cleared |
| **Multi-Crypto OOS** *(BTC+ETH+SOL)* | `Model_B2_Transfer` | — | **219tr \| 46.6% \| +0.202R \| +44.1R \| 1.38** | **85.4%** | **Not cleared** |
| **XAUUSD** *(133k, 25/10)* | `Baseline_V0` | 142tr \| 36.6% \| -0.367R \| 0.42 \| 63.9R | 67tr \| 37.3% \| -0.008R \| -0.6R \| 0.99 \| 18.1R | 75.2% | Dropped |
| **USDJPY** *(142k, 15/5)* | `Baseline_V0` | 142tr \| 37.3% \| -0.375R \| 0.39 \| 53.2R | 80tr \| 48.8% \| -0.046R \| -3.7R \| 0.91 \| 8.9R | 89.0% | Dropped |
| **EURUSD** *(142k, 10/5)* | `Baseline_V0` | 104tr \| 36.5% \| -0.134R \| 0.79 \| 20.1R | 91tr \| 34.1% \| -0.503R \| -45.8R \| 0.24 \| 45.8R | 3.6% | Dropped |

- **Track 1 Verdict:** `Model_B2_TreeRF` (`RandomForest`, `max_depth=2`, `min_samples_leaf=15`) generalized cleanly to BTC/ETH OOS (cutting drawdown in half and reaching PF `1.77` / `+30.0R` on BTC OOS), while Forex and Gold showed no statistical edge. Because neither single-asset nor pooled Multi-Crypto OOS cleared `>= 95%`, Track 1 remains `NO-LIVE` (eligible only for zero-risk Forward OOS scanning).

---

### Track 2 — `research/session-sweep-reversion` (Asian Range Liquidity Sweep)

Evaluated **5.8 years (419,682 15M bars)** of London/NY Killzone (`07:00–16:00 UTC`) mean-reversion sweeps of the Asian session range (`00:00–07:00 UTC`) with next-bar-open + spread entry and `21:00 UTC` rollover time-stop:

| Asset (Costs) | TP Mode | IS `21–24` (Tr / WR / Exp / PF \| MC) | OOS `25–26` (Tr / WR / Exp / TotR / PF \| MC) | Edge Gate (`>= 95%`) |
|---|---|---|---|---|
| **USDJPY** *(15/5)* | `fixed_2r` | 712tr \| 35.8% \| -0.128R \| 0.81 *(MC 74.6%)* | 350tr \| 34.0% \| -0.162R \| -56.6R \| 0.76 *(MC 48.4%)* | Not cleared |
| **EURUSD** *(10/5)* | `fixed_2r` | 581tr \| 35.1% \| -0.127R \| 0.81 *(MC 85.0%)* | 314tr \| 37.6% \| **-0.084R** \| -26.4R \| 0.87 *(MC **93.2%**)* | Not cleared |
| **XAUUSD** *(25/10)* | `fixed_2r` | 755tr \| 31.9% \| -0.196R \| 0.72 *(MC 15.6%)* | 327tr \| 32.1% \| -0.134R \| -43.8R \| 0.81 *(MC 19.0%)* | Not cleared |
| **Combined OOS** *(FX+Gold)* | `fixed_2r` | — | **991tr \| 34.5% \| -0.128R \| -126.8R \| 0.81** | **58.6% (Not cleared)** |

- **Track 2 Verdict:** `EURUSD fixed_2r` ranked above random entry (`MC 85.0%` IS / `93.2%` OOS), confirming a mild raw mean-reversion signal, **yet remained net negative (`-0.084R` / `-26.4R` OOS) after retail spread (`10` pts) + slippage (`5` pts)**. Intraday 15M mean-reversion on retail FX/Gold is too thin to overcome execution friction.

---

### Track 3 — `research/htf-volatility-breakout` (1H Compression Breakout + 4H EMA50)

Evaluated **5+ years (~937k 15M bars resampled causally to 1H/4H)** across all 6 assets using a pure, zero-tuning volatility squeeze (`prev ATR_14 / SMA_50 < 0.90`) + Donchian(20) 1H breakout aligned with closed 4H `EMA(50)`, next-bar-open + spread entry:

| Asset / Group | Exit Mode | IS (`21/22–24`: Tr / Exp / PF) | OOS (`25–26`: Tr / WR / Exp / TotR / PF / DD) | OOS MC500 | Edge Gate (`>= 95%`) |
|---|---|---|---|---:|---|
| **XAUUSD** *(25/10)* | **`fixed_2_5r`** | 283tr \| +0.004R \| 1.01 | 106tr \| 39.6% \| **+0.384R** \| **+40.7R** \| **1.63** \| **9.1R** | **98.0%** | **PASSED** |
| **USDJPY** *(15/5)* | **`fixed_2_5r`** | 280tr \| +0.220R \| 1.33 | 135tr \| 32.6% \| +0.122R \| +16.5R \| 1.18 \| 16.2R | 88.0% | Consistent |
| **EURUSD** *(10/5)* | `fixed_2_5r` | 296tr \| -0.002R \| 1.00 | 127tr \| 29.1% \| -0.002R \| -0.3R \| 1.00 \| 14.5R | 65.0% | Flat |
| **FX+Gold OOS** *(Combined)* | **`fixed_2_5r`** | — | **368tr \| 33.4% \| +0.155R \| +56.9R \| 1.23** | **98.2%** | **PASSED (`TRUE`)** |
| **BTCUSD** *(50/20)* | `atr_trailing` | 232tr \| +0.075R \| 1.13 | 159tr \| 44.0% \| +0.157R \| +24.9R \| 1.28 \| 9.9R | 79.2% | Not cleared |
| **ETHUSD** *(10/5)* | `atr_trailing` | 252tr \| -0.021R \| 0.97 | 160tr \| 38.1% \| +0.154R \| +24.7R \| 1.25 \| 19.2R | 67.8% | Not cleared |
| **SOLUSD** *(2/2)* | `atr_trailing` | 243tr \| +0.019R \| 1.03 | 162tr \| 43.2% \| +0.180R \| +29.2R \| 1.32 \| 13.9R | 88.8% | Not cleared |
| **Crypto OOS** *(Combined)* | `atr_trailing` | — | **481tr \| 41.8% \| +0.164R \| +78.9R \| 1.28** | **90.0%** | Not cleared |

#### Cost & Overnight Swap Stress Test (OOS `2025–2026`, Avg Hold ~1.1–1.2d FX+Gold / ~0.7d Crypto)

| Portfolio Group (OOS) | Scenario | Trades | Expectancy | Total R | PF (R) | MC500 Percentile | Gate (`>= 95%`) |
|---|---|---:|---:|---:|---:|---:|---|
| **FX+Gold (`fixed_2_5r`)** | Base *(1.0x friction, 0 swap)* | 368 | +0.1545R | +56.9R | 1.23 | **98.4%** | **PASSED** |
| **FX+Gold (`fixed_2_5r`)** | Stress 1 *(+0.02R/night swap)* | 368 | +0.1338R | +49.2R | 1.19 | **98.8%** | **PASSED** |
| **FX+Gold (`fixed_2_5r`)** | **Stress 2 *(1.5x spread+slip + swap)*** | **368** | **+0.1092R** | **+40.2R** | **1.16** | **98.6%** | **PASSED** |
| **Crypto (`atr_trailing`)** | Stress 2 *(1.5x spread+slip + 0.03R/d)* | 481 | +0.1376R | +66.2R | 1.23 | 90.6% | Not cleared |

- **Track 3 Verdict:** **First strategy to pass the Edge Gate (`>= 95%`)** — and it survives both overnight swap and 1.5x execution friction (`98.6%`, `+40.2R`, PF `1.16` on combined FX+Gold OOS; `XAUUSD` alone holds `99.0%` / `+38.1R` / PF `1.58`). **Status: Cleared for Forward Demo / Paper Test (`DEMO_ONLY`).**

---

## Quick Start & CLI

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,ml]"
.venv\Scripts\ruff check src tests
.venv\Scripts\mypy src tests
.venv\Scripts\pytest -v
```

```powershell
# Level 1 — Live closed-bar Forward OOS scanner (Binance BTCUSDT 15M, no API key)
.venv\Scripts\stratum scan --symbol BTCUSD --live --filter regime --poll-seconds 60 --notify

# Level 2 — Event-driven backtest with ML-ready CSV export
.venv\Scripts\stratum backtest --data data\btcusd_15m_5y.csv --symbol BTCUSD --filter meta_ml --spread-points 50 --slippage-points 20 --out-csv artifacts\trades.csv

# Level 3 — Paper / Dry-Run execution runner (SQLiteStateStore + SafetyGuardrails)
.venv\Scripts\stratum run --symbol BTCUSD --live --broker paper --mode DRY_RUN --filter regime
```
