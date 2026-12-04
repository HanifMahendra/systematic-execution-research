"""Fail-safe Telegram and Discord webhook notifiers with strict timeout and error isolation."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import Any
from urllib.request import Request, urlopen

from stratum.models.signal import TradeSignal
from stratum.notify.base import Notifier

logger = logging.getLogger(__name__)

HttpPostFn = Callable[[str, dict[str, Any], float], int]


def _default_http_post(url: str, payload: dict[str, Any], timeout: float) -> int:
    """POST JSON using optional `httpx` when installed, else stdlib `urllib.request`."""
    try:
        import httpx  # type: ignore[import-not-found]

        resp = httpx.post(url, json=payload, timeout=timeout)
        return int(resp.status_code)
    except ImportError:
        body = json.dumps(payload).encode("utf-8")
        req = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "stratum-smc/0.1"},
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status)


def format_signal_text(signal: TradeSignal) -> str:
    """Format a structured TradeSignal for Telegram / Discord."""
    be_str = (
        f"{signal.be_trigger_zone.low} - {signal.be_trigger_zone.high}"
        if signal.be_trigger_zone is not None
        else "None"
    )
    return (
        f"[Stratum SMC] {signal.symbol} {signal.order_type.value} ({signal.confirmation.value})\n"
        f"Entry : {signal.entry_price}\n"
        f"SL    : {signal.stop_loss} ({signal.sizing.risk_pips:.1f} pips)\n"
        f"TP    : {signal.take_profit} ({signal.sizing.reward_pips:.1f} pips)\n"
        f"RR    : 1:{signal.sizing.rr_ratio:.2f} | Lot: {signal.sizing.lot_size:.2f}\n"
        f"BE    : {be_str}\n"
        f"ID    : {signal.signal_id}"
    )


class TelegramNotifier(Notifier):
    """Fail-safe Telegram Bot API notifier."""

    def __init__(
        self,
        *,
        bot_token: str,
        chat_id: str,
        timeout_seconds: float = 5.0,
        http_post: HttpPostFn | None = None,
    ) -> None:
        self._url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        self._chat_id = chat_id
        self._timeout = timeout_seconds
        self._post: HttpPostFn = http_post or _default_http_post

    def _send_text(self, text: str) -> bool:
        try:
            status = self._post(
                self._url,
                {"chat_id": self._chat_id, "text": text},
                self._timeout,
            )
            if 200 <= status < 300:
                return True
            logger.warning("TelegramNotifier HTTP %s for chat_id=%s", status, self._chat_id)
            return False
        except Exception as exc:
            logger.warning("TelegramNotifier delivery failed (isolated): %s", exc)
            return False

    def send_signal(self, signal: TradeSignal) -> bool:
        return self._send_text(format_signal_text(signal))

    def send_alert(self, title: str, message: str) -> bool:
        return self._send_text(f"[{title}]\n{message}")


class DiscordNotifier(Notifier):
    """Fail-safe Discord Webhook notifier."""

    def __init__(
        self,
        *,
        webhook_url: str,
        timeout_seconds: float = 5.0,
        http_post: HttpPostFn | None = None,
    ) -> None:
        self._url = webhook_url
        self._timeout = timeout_seconds
        self._post: HttpPostFn = http_post or _default_http_post

    def _send_text(self, text: str) -> bool:
        try:
            status = self._post(self._url, {"content": text}, self._timeout)
            if 200 <= status < 300:
                return True
            logger.warning("DiscordNotifier HTTP %s", status)
            return False
        except Exception as exc:
            logger.warning("DiscordNotifier delivery failed (isolated): %s", exc)
            return False

    def send_signal(self, signal: TradeSignal) -> bool:
        return self._send_text(f"```\n{format_signal_text(signal)}\n```")

    def send_alert(self, title: str, message: str) -> bool:
        return self._send_text(f"**[{title}]**\n{message}")


class CompositeNotifier(Notifier):
    """Fans out notifications to multiple sinks with full per-sink exception isolation."""

    def __init__(self, notifiers: Sequence[Notifier]) -> None:
        self._notifiers = list(notifiers)

    def send_signal(self, signal: TradeSignal) -> bool:
        delivered = True
        for n in self._notifiers:
            try:
                if not n.send_signal(signal):
                    delivered = False
            except Exception as exc:
                logger.warning("Notifier %s raised on send_signal (isolated): %s", n, exc)
                delivered = False
        return delivered

    def send_alert(self, title: str, message: str) -> bool:
        delivered = True
        for n in self._notifiers:
            try:
                if not n.send_alert(title, message):
                    delivered = False
            except Exception as exc:
                logger.warning("Notifier %s raised on send_alert (isolated): %s", n, exc)
                delivered = False
        return delivered
