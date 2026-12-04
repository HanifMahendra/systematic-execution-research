"""News blackout filter for high-impact macroeconomic releases (NFP, CPI, FOMC)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from stratum.models.config import NewsFilterConfig
from stratum.models.execution import NewsEvent, NewsImpact
from stratum.models.market import InstrumentSpec


class NewsBlackoutFilter:
    """Evaluates whether pending orders must be cancelled or new entries blocked around news."""

    def __init__(
        self,
        config: NewsFilterConfig,
        events: Sequence[NewsEvent] = (),
    ) -> None:
        self._config = config
        self._events: list[NewsEvent] = list(events)

    def set_events(self, events: Sequence[NewsEvent]) -> None:
        self._events = list(events)

    def add_event(self, event: NewsEvent) -> None:
        self._events.append(event)

    def _relevant_events(self, instrument: InstrumentSpec) -> list[NewsEvent]:
        if not self._config.enabled:
            return []
        currencies = {
            instrument.base_currency.upper(),
            instrument.quote_currency.upper(),
            "ALL",
        }
        result: list[NewsEvent] = []
        for ev in self._events:
            if self._config.high_impact_only and ev.impact != NewsImpact.HIGH:
                continue
            if ev.currency.upper() in currencies:
                result.append(ev)
        return result

    def should_cancel_pending(
        self,
        instrument: InstrumentSpec,
        now_utc: datetime,
    ) -> NewsEvent | None:
        """Return blocking NewsEvent if pending orders must be cancelled before release.

        Triggers when `now_utc` is within `cancel_pending_before_minutes` prior to
        a relevant high-impact release (up through the release timestamp).
        """
        pre_window = timedelta(minutes=self._config.cancel_pending_before_minutes)
        for ev in self._relevant_events(instrument):
            if ev.scheduled_at - pre_window <= now_utc <= ev.scheduled_at:
                return ev
        return None

    def is_entry_blocked(
        self,
        instrument: InstrumentSpec,
        now_utc: datetime,
    ) -> NewsEvent | None:
        """Return blocking NewsEvent if new entries are disallowed around the release."""
        pre_window = timedelta(minutes=self._config.block_entry_before_minutes)
        post_window = timedelta(minutes=self._config.block_entry_after_minutes)
        for ev in self._relevant_events(instrument):
            if ev.scheduled_at - pre_window <= now_utc <= ev.scheduled_at + post_window:
                return ev
        return None
