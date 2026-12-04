"""Deterministic Smart Money Concepts (SMC) structural and POI contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from stratum.models.market import Timeframe


class Direction(StrEnum):
    """Market bias or zone polarity."""

    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class SwingType(StrEnum):
    """Fractal swing classification."""

    HIGH = "HIGH"
    LOW = "LOW"


class POIKind(StrEnum):
    """Point of Interest zone taxonomy."""

    FVG = "FVG"
    OB = "OB"
    SND = "SND"


class POIStatus(StrEnum):
    """Lifecycle status of a POI zone."""

    FRESH = "FRESH"
    MITIGATED = "MITIGATED"
    INVALIDATED = "INVALIDATED"


class ConfirmationKind(StrEnum):
    """Minor-timeframe reversal confirmation model."""

    CISD = "CISD"
    MSS = "MSS"


class MTFPhase(StrEnum):
    """Top-down 3-layer MTF state machine phases."""

    WAIT_BIAS = "WAIT_BIAS"
    WAIT_MAJOR_POI_TOUCH = "WAIT_MAJOR_POI_TOUCH"
    ZOOM_IN_WAIT_SWEEP = "ZOOM_IN_WAIT_SWEEP"
    ZOOM_IN_WAIT_CONFIRMATION = "ZOOM_IN_WAIT_CONFIRMATION"
    SIGNAL_READY = "SIGNAL_READY"


@dataclass(frozen=True, slots=True)
class SwingPoint:
    """Confirmed swing high/low with explicit causal `confirmed_at` timestamp."""

    timeframe: Timeframe
    swing_type: SwingType
    price: float
    anchor_time: datetime
    confirmed_at: datetime


@dataclass(frozen=True, slots=True)
class StructureWave:
    """Single active impulsive wave on the Major timeframe (Lookback Filter = 1 wave).

    For BULLISH bias: wave_origin = confirmed HL, wave_extreme = HH (final TP target).
    For BEARISH bias: wave_origin = confirmed LH, wave_extreme = LL (final TP target).
    """

    timeframe: Timeframe
    bias: Direction
    wave_origin: float
    wave_extreme: float
    bos_confirmed_at: datetime
    origin_time: datetime
    extreme_time: datetime

    @property
    def range_high(self) -> float:
        return max(self.wave_origin, self.wave_extreme)

    @property
    def range_low(self) -> float:
        return min(self.wave_origin, self.wave_extreme)


@dataclass(frozen=True, slots=True)
class StructureState:
    """Current Major timeframe structural snapshot."""

    timeframe: Timeframe
    bias: Direction
    active_wave: StructureWave | None
    last_swing_high: SwingPoint | None = None
    last_swing_low: SwingPoint | None = None
    pending_pullback_extreme: float | None = None


@dataclass(frozen=True, slots=True)
class POIZone:
    """Deterministic FVG, Order Block, or Supply/Demand zone."""

    zone_id: str
    timeframe: Timeframe
    kind: POIKind
    direction: Direction
    top: float
    bottom: float
    created_at: datetime
    status: POIStatus = POIStatus.FRESH
    touched_at: datetime | None = None
    invalidated_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.top <= self.bottom:
            raise ValueError("POIZone top must be strictly greater than bottom.")
        if self.direction == Direction.NEUTRAL:
            raise ValueError("POIZone direction must be BULLISH or BEARISH.")

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2.0

    @property
    def height(self) -> float:
        return self.top - self.bottom

    @property
    def entry_edge(self) -> float:
        """Proximal edge facing approaching price (top for Bullish, bottom for Bearish)."""
        return self.top if self.direction == Direction.BULLISH else self.bottom

    @property
    def invalidation_edge(self) -> float:
        """Distal edge that invalidates the zone if broken by a candle body close."""
        return self.bottom if self.direction == Direction.BULLISH else self.top


@dataclass(frozen=True, slots=True)
class SweepEvent:
    """Minor-timeframe liquidity sweep event."""

    timeframe: Timeframe
    direction: Direction
    swept_level: float
    sweep_extreme: float
    candle_close_time: datetime


@dataclass(frozen=True, slots=True)
class ConfirmationEvent:
    """Minor-timeframe reversal confirmation (CISD or MSS)."""

    timeframe: Timeframe
    kind: ConfirmationKind
    direction: Direction
    broken_level: float
    confirmed_at: datetime
    trigger_close: float
