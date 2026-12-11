"""Broker-Anbindung. AlpacaBroker spricht mit Alpaca (Paper oder Live), SimBroker ist für Tests."""
from __future__ import annotations

import os
from typing import Protocol

from hedgefund.models import OrderIntent, PortfolioState, Position


class Broker(Protocol):
    def get_portfolio(self) -> PortfolioState: ...
    def is_market_open(self) -> bool: ...
    def submit(self, order: OrderIntent) -> str: ...


class AlpacaBroker:
    def __init__(self, live: bool = False):
        from alpaca.trading.client import TradingClient

        self.live = live
        self.client = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=not live)

    def get_portfolio(self) -> PortfolioState:
        acc = self.client.get_account()
        positions = {}
        for p in self.client.get_all_positions():
            positions[p.symbol] = Position(
                symbol=p.symbol,
                qty=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                current_price=float(p.current_price),
            )
        return PortfolioState(equity=float(acc.equity), cash=float(acc.cash), positions=positions)

    def is_market_open(self) -> bool:
        return bool(self.client.get_clock().is_open)

    def fractionable(self, symbol: str) -> bool:
        if not hasattr(self, "_frac"):
            self._frac: dict[str, bool] = {}
        if symbol not in self._frac:
            try:
                self._frac[symbol] = bool(self.client.get_asset(symbol).fractionable)
            except Exception:
                self._frac[symbol] = False
        return self._frac[symbol]

    def submit(self, order: OrderIntent) -> str:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL
        if order.notional is not None and self.fractionable(order.symbol):
            req = MarketOrderRequest(symbol=order.symbol, notional=round(order.notional, 2), side=side,
                                     time_in_force=TimeInForce.DAY)
        else:
            qty = order.qty
            if not self.fractionable(order.symbol):
                qty = int(qty)  # ganze Stücke, wenn Bruchstücke nicht erlaubt
                if qty <= 0:
                    raise ValueError("Betrag reicht nicht für eine ganze Aktie")
            else:
                qty = round(qty, 6)
            req = MarketOrderRequest(symbol=order.symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
        return str(self.client.submit_order(req).id)

    def wait_for_fills(self, order_ids: list[str], timeout_s: float = 180) -> dict[str, str]:
        """Wartet, bis die Orders ausgeführt (oder endgültig abgelehnt) sind. Gibt Status je Order zurück."""
        import time

        final = {"filled", "canceled", "expired", "rejected", "done_for_day"}
        status: dict[str, str] = {}
        deadline = time.monotonic() + timeout_s
        pending = list(order_ids)
        while pending and time.monotonic() < deadline:
            for oid in list(pending):
                s = str(self.client.get_order_by_id(oid).status).split(".")[-1].lower()
                status[oid] = s
                if s in final:
                    pending.remove(oid)
            if pending:
                time.sleep(3)
        return status


class SimBroker:
    """Einfacher Simulations-Broker: füllt sofort zum Referenzkurs abzüglich Kosten."""

    def __init__(self, cash: float = 100_000.0, cost_bps: float = 15, market_open: bool = True):
        self.cash = cash
        self.cost_bps = cost_bps
        self.positions: dict[str, Position] = {}
        self.market_open = market_open
        self.n = 0

    def get_portfolio(self) -> PortfolioState:
        equity = self.cash + sum(p.market_value for p in self.positions.values())
        return PortfolioState(equity=equity, cash=self.cash, positions=dict(self.positions))

    def is_market_open(self) -> bool:
        return self.market_open

    def set_price(self, symbol: str, price: float) -> None:
        if symbol in self.positions:
            self.positions[symbol].current_price = price

    def wait_for_fills(self, order_ids: list[str], timeout_s: float = 180) -> dict[str, str]:
        return {o: "filled" for o in order_ids}

    def submit(self, order: OrderIntent) -> str:
        if order.notional is not None:
            order.qty = order.notional / order.ref_price
        value = order.qty * order.ref_price
        cost = value * self.cost_bps / 10_000
        if order.side == "buy":
            self.cash -= value + cost
            p = self.positions.get(order.symbol)
            if p:
                total = p.qty + order.qty
                p.avg_entry_price = (p.avg_entry_price * p.qty + value) / total
                p.qty = total
                p.current_price = order.ref_price
            else:
                self.positions[order.symbol] = Position(order.symbol, order.qty, order.ref_price, order.ref_price)
        else:
            p = self.positions[order.symbol]
            qty = min(order.qty, p.qty)
            self.cash += qty * order.ref_price - cost
            p.qty -= qty
            if p.qty <= 0:
                del self.positions[order.symbol]
        self.n += 1
        return f"sim-{self.n}"
