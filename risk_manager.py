from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Tuple

from config import CONFIG, RiskConfig, active_news_blackout, asset_profile
from models import Direction, Signal, Trade, TradeStatus


class RiskManager:
    def __init__(self, config: RiskConfig = CONFIG.risk):
        self.config = config

    def allowed(self, signal: Signal, open_trades: Iterable[Trade], spread: float, realized_today: float) -> Tuple[bool, str]:
        profile = asset_profile(signal.symbol)
        blackout = active_news_blackout()
        if blackout:
            return False, f"News blackout active: {blackout}"
        if self.config.high_winrate_mode and signal.confidence < self.config.high_winrate_min_confidence:
            return False, "Confidence below high win-rate floor"
        if signal.rr < self._minimum_rr(signal.symbol):
            return False, "RR below minimum"
        if spread > profile.max_spread_points:
            return False, "Spread too high"
        active_trades = [t for t in open_trades if t.status in {TradeStatus.OPEN, TradeStatus.PARTIAL}]
        if len(active_trades) >= self.config.max_concurrent_trades:
            return False, "Max concurrent trades reached"
        duplicate = self._duplicate_setup(signal, active_trades, profile.max_same_setup_open, profile.duplicate_entry_atr)
        if duplicate:
            return False, duplicate
        max_daily_loss = -self.config.account_equity * self.config.max_daily_drawdown_pct / 100
        if realized_today <= max_daily_loss:
            return False, "Daily drawdown protection active"
        if signal.direction == Direction.BUY and not (signal.stop_loss < signal.entry < signal.take_profit):
            return False, "Invalid BUY geometry"
        if signal.direction == Direction.SELL and not (signal.take_profit < signal.entry < signal.stop_loss):
            return False, "Invalid SELL geometry"
        return True, "Allowed"

    def lot_size(self, entry: float, stop_loss: float, symbol: str = "") -> float:
        if self.config.fixed_lot_size > 0:
            fixed = round(self.config.fixed_lot_size / self.config.lot_step) * self.config.lot_step
            bounded = max(self.config.min_lot, min(self.config.max_lot, fixed))
            return round(bounded, 2)
        profile = asset_profile(symbol)
        risk_amount = self.config.account_equity * self.config.risk_per_trade_pct / 100
        risk_points = abs(entry - stop_loss)
        raw_lots = risk_amount / max(risk_points * profile.contract_size, 1e-9)
        stepped = round(raw_lots / self.config.lot_step) * self.config.lot_step
        bounded = max(self.config.min_lot, min(self.config.max_lot, stepped))
        return round(bounded, 2)

    def today_key(self) -> datetime.date:
        return datetime.now(timezone.utc).date()

    def _minimum_rr(self, symbol: str) -> float:
        if self.config.use_micro_scalp_exits:
            floor = max(1.0, float(self.config.micro_min_rr))
        else:
            floor = max(self.config.min_rr, asset_profile(symbol).min_rr)
        if self.config.high_winrate_mode:
            floor = max(floor, float(self.config.high_winrate_min_rr))
        return floor

    def _duplicate_setup(self, signal: Signal, active_trades: list[Trade], max_same_setup: int, entry_atr: float) -> str | None:
        setup = str(signal.metadata.get("setup_model", ""))
        atr_value = float(signal.metadata.get("atr", 0.0) or 0.0)
        same_setup = [
            trade
            for trade in active_trades
            if trade.signal.symbol == signal.symbol
            and trade.signal.direction == signal.direction
            and str(trade.signal.metadata.get("setup_model", "")) == setup
        ]
        if len(same_setup) >= max_same_setup:
            return f"Same setup already open: {setup}"
        if atr_value <= 0:
            return None
        for trade in active_trades:
            if trade.signal.symbol != signal.symbol or trade.signal.direction != signal.direction:
                continue
            if str(trade.signal.metadata.get("setup_model", "")) != setup:
                continue
            if abs(trade.signal.entry - signal.entry) <= atr_value * entry_atr:
                return "Duplicate entry too close to existing open trade"
        return None
