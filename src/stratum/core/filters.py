"""Plug-in signal filtering interfaces (Zero-ML Regime Filter & ML Meta-Labeling Filter)."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from stratum.models.config import FilterConfig, SignalFilterMode
from stratum.models.signal import TradeSignal


class _ProbModel(Protocol):
    def predict_proba(self, x: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class FilterDecision:
    """Result returned by a SignalFilter."""

    allowed: bool
    reason: str = ""
    score: float | None = None


class SignalFilter(ABC):
    """Abstract signal filter interface (e.g., Regime Rule or ML Meta-Labeling classifier).

    Evaluates a fully constructed `TradeSignal` (including `signal.features`)
    without altering deterministic SMC detection logic.
    """

    @abstractmethod
    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        """Return whether the signal is permitted to proceed."""


class PassThroughFilter(SignalFilter):
    """Default no-op filter that accepts all deterministic SMC signals."""

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        return FilterDecision(allowed=True, reason="pass_through", score=1.0)


class RegimeSignalFilter(SignalFilter):
    """Zero-ML deterministic HTF regime filter using strictly causal 4H features.

    Default thresholds locked strictly on IS (2022-2024): ER >= 0.30, ATR ratio >= 0.85.
    """

    def __init__(
        self,
        *,
        min_efficiency_ratio: float = 0.30,
        min_atr_ratio: float = 0.85,
        max_atr_ratio: float | None = None,
        max_range_pos: float = 1.0,
    ) -> None:
        self._min_er = min_efficiency_ratio
        self._min_atr = min_atr_ratio
        self._max_atr = max_atr_ratio
        self._max_range_pos = max_range_pos

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        er = signal.features.get("htf_4h_efficiency_ratio", 0.0)
        atr_r = signal.features.get("htf_4h_atr_ratio", 1.0)
        rpos = signal.features.get("htf_4h_range_pos", 0.5)

        if er < self._min_er:
            return FilterDecision(allowed=False, reason="regime_low_efficiency_ratio", score=er)
        if atr_r < self._min_atr:
            return FilterDecision(allowed=False, reason="regime_low_atr_ratio", score=atr_r)
        if self._max_atr is not None and atr_r > self._max_atr:
            return FilterDecision(allowed=False, reason="regime_high_atr_ratio", score=atr_r)
        if rpos > self._max_range_pos:
            return FilterDecision(allowed=False, reason="regime_chasing_range_pos", score=rpos)

        return FilterDecision(allowed=True, reason="regime_pass", score=er)


# Backwards-compatible alias
RegimeRuleFilter = RegimeSignalFilter


class MetaLabelingFilter(SignalFilter):
    """ML Meta-Labeling filter wrapping any fitted `predict_proba` model with save/load support."""

    def __init__(
        self,
        *,
        model: _ProbModel,
        feature_names: Sequence[str],
        threshold: float = 0.40,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._feature_names = tuple(feature_names)
        self._threshold = threshold
        self._metadata = dict(metadata or {})

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def evaluate(self, signal: TradeSignal) -> FilterDecision:
        row = [[float(signal.features.get(name, 0.0)) for name in self._feature_names]]
        probs = self._model.predict_proba(row)
        p_win = float(probs[0][1])
        if p_win >= self._threshold:
            return FilterDecision(allowed=True, reason="meta_label_pass", score=round(p_win, 4))
        return FilterDecision(
            allowed=False,
            reason=f"meta_label_below_threshold:{p_win:.3f}<{self._threshold:.3f}",
            score=round(p_win, 4),
        )

    def save(self, path: Path) -> Path:
        """Persist model, feature schema, threshold, and provenance metadata via joblib/pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "feature_names": list(self._feature_names),
            "threshold": self._threshold,
            "metadata": self._metadata,
        }
        try:
            import joblib  # type: ignore[import-untyped]

            joblib.dump(payload, path)
        except ImportError:
            with path.open("wb") as fh:
                pickle.dump(payload, fh)
        return path

    @classmethod
    def load(cls, path: Path) -> MetaLabelingFilter:
        """Load a previously saved `MetaLabelingFilter` artifact."""
        if not path.exists():
            raise FileNotFoundError(f"Meta-labeling model artifact not found: {path}")
        try:
            import joblib

            payload: dict[str, Any] = joblib.load(path)
        except ImportError:
            with path.open("rb") as fh:
                payload = pickle.load(fh)
        return cls(
            model=payload["model"],
            feature_names=payload["feature_names"],
            threshold=float(payload["threshold"]),
            metadata=payload.get("metadata", {}),
        )


def build_signal_filter(config: FilterConfig) -> SignalFilter:
    """Instantiate the configured `SignalFilter` from `FilterConfig`."""
    if config.mode == SignalFilterMode.NONE:
        return PassThroughFilter()
    if config.mode == SignalFilterMode.REGIME:
        return RegimeSignalFilter(
            min_efficiency_ratio=config.min_efficiency_ratio,
            min_atr_ratio=config.min_atr_ratio,
            max_range_pos=config.max_range_pos,
        )
    if config.mode == SignalFilterMode.META_ML:
        return MetaLabelingFilter.load(Path(config.model_path))
    raise ValueError(f"Unsupported signal filter mode: {config.mode}")
