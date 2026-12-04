"""Typed configuration models and TOML loaders for strategy and instruments."""

from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stratum.models.execution import ExecutionMode
from stratum.models.market import InstrumentSpec, Timeframe


class EntryPOIMode(StrEnum):
    """Determines whether Limit Entry targets Minor POI, Context HTF POI, or Auto."""

    MINOR = "minor"
    CONTEXT_HTF = "context_htf"
    AUTO = "auto"


class ConfirmationMode(StrEnum):
    """Allowed minor-timeframe confirmation triggers."""

    CISD = "cisd"
    MSS = "mss"
    BOTH = "both"


class SignalFilterMode(StrEnum):
    """Plug-in signal filter mode."""

    NONE = "none"
    REGIME = "regime"
    META_ML = "meta_ml"


class FilterConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: SignalFilterMode = SignalFilterMode.NONE
    min_efficiency_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    min_atr_ratio: float = Field(default=0.85, ge=0.0)
    max_range_pos: float = Field(default=1.0, ge=0.0, le=1.0)
    model_path: str = "models/btc_rf_is_2022_2024.joblib"


class TimeframeConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    major: Timeframe = Timeframe.H4
    context: Timeframe = Timeframe.H1
    minor: Timeframe = Timeframe.M15
    session_anchor_tz: str = "America/New_York"
    session_anchor_hour: int = Field(default=17, ge=0, le=23)

    @model_validator(mode="after")
    def _validate_hierarchy(self) -> TimeframeConfig:
        if not (self.minor.minutes < self.context.minutes <= self.major.minutes):
            raise ValueError(
                "Timeframes must satisfy minor < context <= major "
                f"(got {self.minor}, {self.context}, {self.major})."
            )
        return self


class SMCConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    swing_lookback: int = Field(default=1, ge=1, le=5)
    entry_poi_mode: EntryPOIMode = EntryPOIMode.AUTO
    confirmation_mode: ConfirmationMode = ConfirmationMode.BOTH
    require_fresh_poi: bool = True
    min_fvg_size_ticks: int = Field(default=2, ge=1)
    min_fvg_size_atr: float = Field(default=0.15, ge=0.0)
    minor_poi_wait_bars: int = Field(default=2, ge=0, le=10)
    price_epsilon: float = Field(default=1e-6, gt=0.0)


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk_per_trade_pct: float = Field(default=1.0, gt=0.0, le=5.0)
    min_rr: float = Field(default=3.0, ge=1.0)
    min_sl_atr_mult: float = Field(default=0.5, ge=0.0)
    min_sl_spread_mult: float = Field(default=3.0, ge=0.0)
    account_currency: str = "USD"
    partial_close_pct: float = Field(default=0.5, ge=0.0, lt=1.0)
    move_sl_to_be_on_opposing_fvg: bool = True


class NewsFilterConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    cancel_pending_before_minutes: int = Field(default=30, ge=0, le=180)
    block_entry_before_minutes: int = Field(default=30, ge=0, le=180)
    block_entry_after_minutes: int = Field(default=30, ge=0, le=180)
    high_impact_only: bool = True


class GuardrailConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    execution_mode: ExecutionMode = ExecutionMode.DRY_RUN
    max_daily_loss_pct: float = Field(default=2.0, gt=0.0, le=20.0)
    max_concurrent_positions: int = Field(default=2, ge=1)
    max_positions_per_symbol: int = Field(default=1, ge=1)
    enforce_spread_filter: bool = True
    magic_number: int = Field(default=20260701, ge=1)


class StrategyConfig(BaseModel):
    """Top-level unified configuration for Level 1, Level 2, and Level 3."""

    model_config = ConfigDict(frozen=True)

    timeframes: TimeframeConfig = Field(default_factory=TimeframeConfig)
    smc: SMCConfig = Field(default_factory=SMCConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    news_filter: NewsFilterConfig = Field(default_factory=NewsFilterConfig)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)


def load_strategy_config(path: Path) -> StrategyConfig:
    """Load and validate StrategyConfig from a TOML file."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return StrategyConfig.model_validate(data)


def load_instruments(path: Path) -> dict[str, InstrumentSpec]:
    """Load and validate per-symbol InstrumentSpec registry from a TOML file."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    raw_instruments = data.get("instruments", {})
    return {
        symbol.upper(): InstrumentSpec.model_validate(spec)
        for symbol, spec in raw_instruments.items()
    }
