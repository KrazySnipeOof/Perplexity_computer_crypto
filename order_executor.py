"""
order_executor.py — CCXT-based order placement + SL/TP bracket management.

Implements both:
    PaperExecutor — instant fills at order.price, no network I/O
    LiveExecutor  — CCXT bracket orders on Binance Futures
                    (market entry → linked stop-market + take-profit-market)
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import config as C

log = logging.getLogger("order_executor")

Side = Literal["buy", "sell"]


@dataclass
class Order:
    symbol: str
    side: Side
    qty: float
    price: float
    stop_loss: float
    take_profit: float
    exit_tag: Optional[str] = None        # TP / SL / SESSION_END / MTIT
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    filled_price: Optional[float] = None
    fees_usd: float = 0.0
    pnl_usd: float = 0.0
    exchange_order_id: Optional[str] = None
    sl_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None


class Executor:
    """Abstract base — sub-classed by PaperExecutor / LiveExecutor."""

    def submit_entry(self, order: Order) -> Order:
        raise NotImplementedError
    def update_stop(self, order: Order, new_stop: float) -> None:
        raise NotImplementedError
    def close_position(self, order: Order, reason: str) -> Order:
        raise NotImplementedError
    def close_position_by_symbol(self, symbol: str, exit_price: float,
                                  reason: str, pnl: float, cost: float) -> Optional[Order]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# PAPER
# ---------------------------------------------------------------------------
class PaperExecutor(Executor):
    def __init__(self, equity: float = C.PROP_ACCOUNT_SIZE):
        self.equity = equity
        self.open: list[Order] = []

    def submit_entry(self, order: Order) -> Order:
        order.entry_time = order.entry_time or datetime.utcnow()
        order.filled_price = order.price  # spread/slippage applied upstream
        order.exchange_order_id = f"paper-{int(time.time()*1000)}"
        self.open.append(order)
        log.info("[paper] ENTRY %s %s %.6f @ %.2f SL=%.2f TP=%.2f",
                 order.symbol, order.side, order.qty, order.price,
                 order.stop_loss, order.take_profit)
        return order

    def update_stop(self, order: Order, new_stop: float) -> None:
        order.stop_loss = new_stop

    def close_position(self, order: Order, reason: str) -> Order:
        order.exit_time = datetime.utcnow()
        order.exit_tag = reason
        if order in self.open:
            self.open.remove(order)
        self.equity += order.pnl_usd
        return order

    def close_position_by_symbol(self, symbol: str, exit_price: float,
                                  reason: str, pnl: float, cost: float) -> Optional[Order]:
        matched = next((o for o in self.open if o.symbol == symbol), None)
        if matched is None: return None
        matched.exit_time = datetime.utcnow()
        matched.exit_tag = reason
        matched.pnl_usd = pnl
        matched.fees_usd = cost
        self.open.remove(matched)
        self.equity += pnl
        log.info("[paper] EXIT  %s @ %.2f tag=%s pnl=$%.2f",
                 symbol, exit_price, reason, pnl)
        return matched


# ---------------------------------------------------------------------------
# LIVE (CCXT / Binance Futures)
# ---------------------------------------------------------------------------
class LiveExecutor(Executor):
    """Live executor: submits market entry + linked SL/TP bracket on Binance.

    Binance futures accepts STOP_MARKET and TAKE_PROFIT_MARKET reduceOnly
    orders — we submit all three immediately after entry fill confirmation.
    """
    def __init__(self, exchange):
        self.ex = exchange
        self.open: list[Order] = []

    def _market_entry(self, order: Order) -> dict:
        """Market buy/sell for the full qty."""
        return self.ex.create_order(
            symbol=order.symbol, type="MARKET",
            side=order.side.upper(), amount=order.qty,
        )

    def _stop_market(self, order: Order) -> dict:
        """Stop-market, reduce-only, opposite side to close if price hits SL."""
        params = {"stopPrice": order.stop_loss, "reduceOnly": True,
                  "workingType": "MARK_PRICE"}
        close_side = "sell" if order.side == "buy" else "buy"
        return self.ex.create_order(
            symbol=order.symbol, type="STOP_MARKET",
            side=close_side.upper(), amount=order.qty, params=params,
        )

    def _take_profit(self, order: Order) -> dict:
        params = {"stopPrice": order.take_profit, "reduceOnly": True,
                  "workingType": "MARK_PRICE"}
        close_side = "sell" if order.side == "buy" else "buy"
        return self.ex.create_order(
            symbol=order.symbol, type="TAKE_PROFIT_MARKET",
            side=close_side.upper(), amount=order.qty, params=params,
        )

    def submit_entry(self, order: Order) -> Order:
        try:
            entry = self._market_entry(order)
            order.exchange_order_id = entry.get("id")
            order.filled_price = float(entry.get("average") or entry.get("price") or order.price)
            order.entry_time = datetime.utcnow()
            sl = self._stop_market(order); order.sl_order_id = sl.get("id")
            tp = self._take_profit(order); order.tp_order_id = tp.get("id")
            self.open.append(order)
            log.info("[live] ENTRY %s %s %.6f entry_id=%s SL_id=%s TP_id=%s",
                     order.symbol, order.side, order.qty,
                     order.exchange_order_id, order.sl_order_id, order.tp_order_id)
        except Exception as exc:
            log.error("[live] submit_entry FAILED: %s", exc)
            raise
        return order

    def update_stop(self, order: Order, new_stop: float) -> None:
        if order.sl_order_id:
            try: self.ex.cancel_order(order.sl_order_id, order.symbol)
            except Exception as e: log.warning("cancel SL failed: %s", e)
        order.stop_loss = new_stop
        sl = self._stop_market(order); order.sl_order_id = sl.get("id")

    def _cancel_brackets(self, order: Order) -> None:
        for oid in (order.sl_order_id, order.tp_order_id):
            if not oid: continue
            try: self.ex.cancel_order(oid, order.symbol)
            except Exception as e: log.warning("cancel %s failed: %s", oid, e)

    def close_position(self, order: Order, reason: str) -> Order:
        self._cancel_brackets(order)
        close_side = "sell" if order.side == "buy" else "buy"
        try:
            self.ex.create_order(symbol=order.symbol, type="MARKET",
                                  side=close_side.upper(), amount=order.qty,
                                  params={"reduceOnly": True})
        except Exception as e:
            log.error("[live] close market FAILED: %s", e)
        order.exit_time = datetime.utcnow()
        order.exit_tag = reason
        if order in self.open: self.open.remove(order)
        return order

    def close_position_by_symbol(self, symbol: str, exit_price: float,
                                  reason: str, pnl: float, cost: float) -> Optional[Order]:
        matched = next((o for o in self.open if o.symbol == symbol), None)
        if matched is None: return None
        # If it was closed by the exchange (SL/TP hit), brackets already
        # auto-cancelled — just mirror state. If we're forcing MTIT/session end,
        # cancel and market close.
        if reason in ("MTIT", "SESSION_END"):
            self.close_position(matched, reason)
        else:
            # SL or TP already filled by exchange — cancel the remaining leg.
            self._cancel_brackets(matched)
            matched.exit_time = datetime.utcnow()
            matched.exit_tag = reason
            self.open.remove(matched)
        matched.pnl_usd = pnl
        matched.fees_usd = cost
        return matched


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def make_executor(exchange=None) -> Executor:
    if exchange is not None and C.TRADING_MODE in ("live_real", "live_prop"):
        return LiveExecutor(exchange)
    return PaperExecutor()
