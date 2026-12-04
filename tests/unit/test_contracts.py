"""Unit tests for data contracts, TOML configs, multi-asset sizing, and OS-safe MT5 adapter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from stratum.execution.adapters.mt5 import MT5Adapter
from stratum.models import (
    AccountState,
    AssetClass,
    Candle,
    ConfirmationKind,
    Direction,
    EntryPOIMode,
    ExecutionMode,
    OrderSide,
    OrderType,
    POIKind,
    POIZone,
    PriceZone,
    RiskSizing,
    SLBufferMode,
    Timeframe,
    TradeSignal,
    load_instruments,
    load_strategy_config,
)

ROOT = Path(__file__).resolve().parents[2]


def test_load_default_configs() -> None:
    strategy = load_strategy_config(ROOT / "configs" / "strategy_default.toml")
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")

    assert strategy.timeframes.major == Timeframe.H4
    assert strategy.timeframes.context == Timeframe.H1
    assert strategy.timeframes.minor == Timeframe.M15
    assert strategy.smc.entry_poi_mode == EntryPOIMode.AUTO
    assert strategy.risk.min_rr == 3.0
    assert strategy.guardrails.execution_mode == ExecutionMode.DRY_RUN
    assert strategy.guardrails.max_daily_loss_pct == 2.0

    assert {"USDJPY", "EURUSD", "XAUUSD", "BTCUSD"} <= set(instruments.keys())
    assert instruments["USDJPY"].asset_class == AssetClass.FOREX
    assert instruments["XAUUSD"].asset_class == AssetClass.METAL
    assert instruments["BTCUSD"].asset_class == AssetClass.CRYPTO


def test_candle_enforces_utc_and_ohlc_invariants() -> None:
    t0 = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=15)

    valid = Candle(
        symbol="USDJPY",
        timeframe=Timeframe.M15,
        open_time=t0,
        close_time=t1,
        open=160.500,
        high=160.620,
        low=160.450,
        close=160.590,
        volume=120.0,
    )
    assert valid.is_bullish
    assert not valid.is_bearish
    assert valid.body_high == 160.590
    assert valid.body_low == 160.500

    # Naive datetime rejected
    with pytest.raises(ValueError, match="timezone-aware"):
        Candle(
            symbol="USDJPY",
            timeframe=Timeframe.M15,
            open_time=datetime(2026, 1, 5, 0, 0),
            close_time=datetime(2026, 1, 5, 0, 15),
            open=160.5,
            high=160.6,
            low=160.4,
            close=160.55,
        )

    # Low above open/close rejected
    with pytest.raises(ValueError, match="Invalid OHLC"):
        Candle(
            symbol="USDJPY",
            timeframe=Timeframe.M15,
            open_time=t0,
            close_time=t1,
            open=160.5,
            high=160.6,
            low=160.52,
            close=160.55,
        )


def test_multi_asset_position_sizing_accuracy() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")

    # 1) USDJPY (Reference Validation Case: entry 160.504, SL 160.188 -> 31.6 pips)
    # 1.0 lot = 100,000 USD; 0.316 JPY * 100,000 = 31,600 JPY (~$196.88 / lot)
    # Risk 1% of $10,000 = $100 -> raw lot ≈ 0.5079 -> floored to 0.50 lots
    usdjpy = instruments["USDJPY"]
    assert usdjpy.price_to_pips(160.504 - 160.188) == pytest.approx(31.6, rel=1e-6)
    assert usdjpy.price_to_pips(161.483 - 160.504) == pytest.approx(97.9, rel=1e-6)
    usdjpy_lot = usdjpy.calculate_lot_size(
        equity=10_000.0,
        risk_pct=1.0,
        entry_price=160.504,
        stop_loss=160.188,
    )
    assert usdjpy_lot == 0.50

    # 2) EURUSD (quote USD): 20 pips SL = $200/lot; $100 risk -> 0.50 lots
    eurusd = instruments["EURUSD"]
    eurusd_lot = eurusd.calculate_lot_size(
        equity=10_000.0,
        risk_pct=1.0,
        entry_price=1.08500,
        stop_loss=1.08300,
    )
    assert eurusd_lot == 0.50

    # 3) XAUUSD (Metal, 100 oz contract): $5.00 SL = $500/lot; $100 risk -> 0.20 lots
    xauusd = instruments["XAUUSD"]
    xauusd_lot = xauusd.calculate_lot_size(
        equity=10_000.0,
        risk_pct=1.0,
        entry_price=2650.00,
        stop_loss=2645.00,
    )
    assert xauusd_lot == 0.20

    # 4) BTCUSD (Crypto, 1 BTC contract): $1,000 SL = $1,000/lot; $100 risk -> 0.10 lots
    btcusd = instruments["BTCUSD"]
    btcusd_lot = btcusd.calculate_lot_size(
        equity=10_000.0,
        risk_pct=1.0,
        entry_price=95_000.00,
        stop_loss=94_000.00,
    )
    assert btcusd_lot == 0.10


def test_sl_buffer_modes_across_assets() -> None:
    instruments = load_instruments(ROOT / "configs" / "instruments.toml")

    # USDJPY uses spread * 1.5
    usdjpy = instruments["USDJPY"]
    assert usdjpy.sl_buffer_mode == SLBufferMode.SPREAD
    assert usdjpy.compute_sl_buffer(spread_price=0.012) == 0.018

    # XAUUSD uses atr * 0.2
    xauusd = instruments["XAUUSD"]
    assert xauusd.sl_buffer_mode == SLBufferMode.ATR
    assert xauusd.compute_sl_buffer(atr_price=3.50) == 0.70

    # BTCUSD uses atr * 0.25
    btcusd = instruments["BTCUSD"]
    assert btcusd.sl_buffer_mode == SLBufferMode.ATR
    assert btcusd.compute_sl_buffer(atr_price=400.0) == 100.0


def test_trade_signal_contract_and_idempotency() -> None:
    ts = datetime(2026, 7, 1, 12, 15, tzinfo=UTC)
    sig_id = TradeSignal.build_signal_id("USDJPY", OrderSide.BUY, ts, 160.504)
    assert sig_id == TradeSignal.build_signal_id("usdjpy", OrderSide.BUY, ts, 160.504)
    assert len(sig_id) == 16

    signal = TradeSignal(
        signal_id=sig_id,
        symbol="USDJPY",
        side=OrderSide.BUY,
        order_type=OrderType.BUY_LIMIT,
        confirmation=ConfirmationKind.CISD,
        entry_price=160.504,
        stop_loss=160.188,
        take_profit=161.483,
        be_trigger_zone=PriceZone(low=161.290, high=161.330),
        sizing=RiskSizing(
            equity=10_000.0,
            risk_pct=1.0,
            risk_amount=100.0,
            risk_pips=31.6,
            reward_pips=97.9,
            rr_ratio=round(97.9 / 31.6, 2),
            lot_size=0.50,
            sl_buffer_price=0.015,
        ),
        created_at=ts,
    )
    assert signal.sizing.rr_ratio >= 3.0

    # Invalid geometry (SL above entry for BUY) must fail closed
    with pytest.raises(ValidationError):
        TradeSignal(
            signal_id=sig_id,
            symbol="USDJPY",
            side=OrderSide.BUY,
            order_type=OrderType.BUY_LIMIT,
            confirmation=ConfirmationKind.CISD,
            entry_price=160.504,
            stop_loss=160.900,
            take_profit=161.483,
            sizing=signal.sizing,
            created_at=ts,
        )


def test_poi_zone_edges_and_account_drawdown() -> None:
    ts = datetime(2026, 7, 1, 8, 0, tzinfo=UTC)
    bull_fvg = POIZone(
        zone_id="h1_fvg_1",
        timeframe=Timeframe.H1,
        kind=POIKind.FVG,
        direction=Direction.BULLISH,
        top=160.504,
        bottom=160.380,
        created_at=ts,
    )
    assert bull_fvg.entry_edge == 160.504
    assert bull_fvg.invalidation_edge == 160.380

    acct = AccountState(
        balance=10_000.0,
        equity=9_750.0,
        daily_start_equity=10_000.0,
        realized_pnl_today=-250.0,
        is_demo=True,
    )
    assert acct.daily_drawdown_pct == pytest.approx(2.5)


def test_mt5_adapter_is_lazy_and_os_safe() -> None:
    # Instantiating MT5Adapter must not require MetaTrader5 to be installed
    adapter = MT5Adapter(require_demo=True)
    assert adapter is not None
