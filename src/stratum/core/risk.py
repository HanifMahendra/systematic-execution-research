"""Multi-asset risk calculation, micro-SL sanity floor, and hard RR >= 1:3 enforcement."""

from __future__ import annotations

from stratum.models.config import RiskConfig
from stratum.models.market import InstrumentSpec
from stratum.models.signal import OrderSide, RiskSizing


class RiskCalculator:
    """Computes SL with asset-specific buffer, validates micro-SL floor & RR >= min_rr."""

    def __init__(self, instrument: InstrumentSpec, config: RiskConfig) -> None:
        self._instrument = instrument
        self._config = config

    def evaluate_setup_with_reason(
        self,
        *,
        side: OrderSide,
        entry_price: float,
        sweep_extreme: float,
        take_profit: float,
        equity: float,
        spread_price: float = 0.0,
        atr_price: float = 0.0,
        quote_to_account_rate: float | None = None,
    ) -> tuple[tuple[float, RiskSizing] | None, str | None]:
        """Return `((stop_loss, RiskSizing), None)` or `(None, rejection_reason)`."""
        sl_buffer = self._instrument.compute_sl_buffer(
            spread_price=spread_price,
            atr_price=atr_price,
        )
        rounded_entry = self._instrument.round_price(entry_price)
        rounded_tp = self._instrument.round_price(take_profit)

        if side == OrderSide.BUY:
            stop_loss = self._instrument.round_price(sweep_extreme - sl_buffer)
            if not (stop_loss < rounded_entry < rounded_tp):
                return None, "invalid_geometry"
            risk_distance = rounded_entry - stop_loss
            reward_distance = rounded_tp - rounded_entry
        else:
            stop_loss = self._instrument.round_price(sweep_extreme + sl_buffer)
            if not (rounded_tp < rounded_entry < stop_loss):
                return None, "invalid_geometry"
            risk_distance = stop_loss - rounded_entry
            reward_distance = rounded_entry - rounded_tp

        if risk_distance <= 0.0 or reward_distance <= 0.0:
            return None, "invalid_geometry"

        # Sanity Guardrail: reject degenerate micro-SL setups
        min_sl_floor = max(
            self._config.min_sl_atr_mult * atr_price,
            self._config.min_sl_spread_mult * spread_price,
        )
        if min_sl_floor > 0.0 and risk_distance + 1e-9 < min_sl_floor:
            return None, "micro_sl_rejected"

        rr_ratio = reward_distance / risk_distance
        if rr_ratio + 1e-9 < self._config.min_rr:
            return None, "rr_below_min"

        lot_size = self._instrument.calculate_lot_size(
            equity=equity,
            risk_pct=self._config.risk_per_trade_pct,
            entry_price=rounded_entry,
            stop_loss=stop_loss,
            account_currency=self._config.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        if lot_size <= 0.0:
            return None, "lot_below_min"

        sizing = RiskSizing(
            equity=equity,
            risk_pct=self._config.risk_per_trade_pct,
            risk_amount=round(equity * (self._config.risk_per_trade_pct / 100.0), 4),
            risk_pips=round(self._instrument.price_to_pips(risk_distance), 4),
            reward_pips=round(self._instrument.price_to_pips(reward_distance), 4),
            rr_ratio=round(rr_ratio, 4),
            lot_size=lot_size,
            sl_buffer_price=sl_buffer,
        )
        return (stop_loss, sizing), None

    def evaluate_setup(
        self,
        *,
        side: OrderSide,
        entry_price: float,
        sweep_extreme: float,
        take_profit: float,
        equity: float,
        spread_price: float = 0.0,
        atr_price: float = 0.0,
        quote_to_account_rate: float | None = None,
    ) -> tuple[float, RiskSizing] | None:
        """Return `(stop_loss, RiskSizing)` if setup passes all risk filters, else None."""
        result, _ = self.evaluate_setup_with_reason(
            side=side,
            entry_price=entry_price,
            sweep_extreme=sweep_extreme,
            take_profit=take_profit,
            equity=equity,
            spread_price=spread_price,
            atr_price=atr_price,
            quote_to_account_rate=quote_to_account_rate,
        )
        return result
