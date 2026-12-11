"""Ein kompletter Durchlauf: Daten -> Ereignis-Filter -> Analysten -> Portfolio-Manager -> Risiko -> Orders."""
from __future__ import annotations

from typing import Callable, Protocol

import anthropic

from hedgefund.agents.analysts import ANALYSTS
from hedgefund.agents.llm import LLM, BudgetExceeded, LLMRefusal
from hedgefund.agents.portfolio_manager import portfolio_manager
from hedgefund.broker import Broker
from hedgefund.config import Config
from hedgefund.data.event_filter import select_candidates
from hedgefund.data.indicators import compute_features
from hedgefund.journal import Journal
from hedgefund.models import Decision, NewsItem, OrderIntent
from hedgefund.risk import RiskEngine


class MarketData(Protocol):
    def daily_bars(self, symbols: list[str], days: int = 400) -> dict: ...
    def news(self, symbols: list[str], lookback_hours: int = 24) -> dict[str, list[NewsItem]]: ...


def run_once(cfg: Config, market: MarketData, llm: LLM, broker: Broker, journal: Journal,
             run_id: int, dry_run: bool = False, log: Callable[[str], None] = print) -> dict:
    risk = RiskEngine(cfg.risk)
    summary: dict = {"analyzed": [], "decisions": [], "orders": [], "rejected": [], "errors": []}

    # 1) Depotstand
    portfolio = broker.get_portfolio()
    journal.log_equity(portfolio.equity, portfolio.cash, portfolio.gross_exposure)
    peak, day_start = journal.peak_equity(), journal.day_start_equity()
    log(f"Depot: {portfolio.equity:,.2f} USD, Cash {portfolio.cash:,.2f}, {len(portfolio.positions)} Positionen")

    # 2) Automatische Exits (Stop-Loss / Take-Profit) – ohne KI
    exits = risk.check_exits(portfolio)
    for e in exits:
        log(f"Auto-Exit {e.symbol}: {e.reason}")

    # 3) Daten holen und Kandidaten filtern
    held = set(portfolio.positions)
    symbols = sorted(set(cfg.universe) | held)
    bars = market.daily_bars(symbols)
    features = {s: compute_features(df) for s, df in bars.items()}
    news = market.news(symbols, cfg.event_filter.news_lookback_hours)
    candidates = select_candidates(features, news, held - {e.symbol for e in exits}, cfg.event_filter)
    log(f"{len(candidates)} von {len(symbols)} Aktien mit Ereignis: {', '.join(c.symbol for c in candidates) or '-'}")

    # 4) Agenten
    decisions: list[Decision] = []
    for snap in candidates:
        summary["analyzed"].append(snap.symbol)
        try:
            signals = [a(llm, cfg.llm.analyst_model, cfg.llm.analyst_effort, snap) for a in ANALYSTS]
            for s in signals:
                journal.log_signal(run_id, s)
            d = portfolio_manager(llm, cfg.llm.manager_model, cfg.llm.manager_effort, snap, signals, portfolio)
            d.decision_id = journal.log_decision(run_id, d, snap.price)
            decisions.append(d)
            o = d.output
            summary["decisions"].append({"symbol": snap.symbol, "action": o.action, "confidence": o.confidence})
            sig_txt = ", ".join(f"{s.agent}={s.output.signal}({s.output.confidence:.2f})" for s in signals)
            log(f"  {snap.symbol}: {sig_txt} -> {o.action} ({o.confidence:.2f}) | {o.thesis}")
        except BudgetExceeded as ex:
            log(f"STOPP: {ex}")
            summary["errors"].append(str(ex))
            break
        except (LLMRefusal, anthropic.APIError) as ex:
            log(f"  {snap.symbol}: übersprungen – {ex}")
            summary["errors"].append(f"{snap.symbol}: {ex}")

    # 5) Risiko-Engine
    prices = {s: f["price"] for s, f in features.items() if f}
    for p in portfolio.positions.values():
        prices.setdefault(p.symbol, p.current_price)
    result = risk.evaluate(decisions, portfolio, prices, peak, day_start, journal.trades_today(),
                           already_exiting={e.symbol for e in exits})
    if result.halted_buys:
        log(f"Risiko: {result.halt_reason}")
    for sym, reason in result.rejected:
        journal.log_rejection(run_id, sym, reason)
        summary["rejected"].append({"symbol": sym, "reason": reason})
        log(f"  abgelehnt {sym}: {reason}")

    # 6) Ausführung
    for order in exits + result.approved:
        _execute(order, broker, journal, run_id, dry_run, cfg.paper_cost_bps, log)
        summary["orders"].append({"symbol": order.symbol, "side": order.side, "qty": order.qty})

    return summary


def _execute(order: OrderIntent, broker: Broker, journal: Journal, run_id: int, dry_run: bool,
             cost_bps: float, log: Callable[[str], None]) -> None:
    sim_cost = order.qty * order.ref_price * cost_bps / 10_000
    if dry_run:
        journal.log_order(run_id, order, "dry_run", sim_cost=sim_cost)
        log(f"[DRY-RUN] {order.side.upper()} {order.qty} {order.symbol} @~{order.ref_price:.2f}")
        return
    try:
        oid = broker.submit(order)
        journal.log_order(run_id, order, "submitted", oid, sim_cost)
        log(f"ORDER {order.side.upper()} {order.qty} {order.symbol} @~{order.ref_price:.2f} ({order.reason[:80]})")
    except Exception as ex:  # Broker-Fehler dürfen den Lauf nicht abbrechen
        journal.log_order(run_id, order, f"failed: {ex}"[:200], sim_cost=0)
        log(f"FEHLER bei Order {order.symbol}: {ex}")
