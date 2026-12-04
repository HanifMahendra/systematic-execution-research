"""Abstract fail-safe notifier interface for Level 1 alerts and Level 3 execution events."""

from __future__ import annotations

from abc import ABC, abstractmethod

from stratum.models.signal import TradeSignal


class Notifier(ABC):
    """Notification sink interface. Implementations must never crash the execution loop."""

    @abstractmethod
    def send_signal(self, signal: TradeSignal) -> bool:
        """Send a structured SMC trade signal alert. Returns True if delivered."""

    @abstractmethod
    def send_alert(self, title: str, message: str) -> bool:
        """Send an operational alert (e.g. BE moved, news cancel, kill-switch)."""


class NullNotifier(Notifier):
    """Default no-op notifier."""

    def send_signal(self, signal: TradeSignal) -> bool:
        return True

    def send_alert(self, title: str, message: str) -> bool:
        return True
