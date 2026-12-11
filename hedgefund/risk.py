"""Risiko-Engine – fester Code mit Vetorecht. Die KI kann diese Regeln nicht umgehen.

Sie verwandelt KI-Entscheidungen in konkrete Stückzahlen und lehnt alles ab, was gegen Regeln verstößt.
"""
from __future__ import annotations

import math

from hedgefund.config import RiskConfig
from hedgefund.models import Decision, OrderIntent, PortfolioState, RiskResult


class RiskEngine:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg

    # ---------- Not-Aus-Zustände ----------
    def buy_halt_reason(self, portfolio: PortfolioState, peak_equity: float | None,
                        day_start_equity: float | None, trades_today: int) -> str:
        eq = portfolio.equity
        if peak_equity and eq < peak_equity * (1 - self.cfg.max_drawdown_pct):
            return (f"NOT-AUS: Drawdown {(1 - eq / peak_equity) * 100:.1f} % über Limit "
                    f"{self.cfg.max_drawdown_pct * 100:.0f} % – nur noch Verkäufe")
        if day_start_equity and eq < day_start_equity * (1 - self.cfg.max_daily_loss_pct):
            return f"Tagesverlust über {self.cfg.max_daily_loss_pct * 100:.1f} % – keine Käufe mehr heute"
        if trades_today >= self.cfg.max_trades_per_day:
            return f"Maximal {self.cfg.max_trades_per_day} Trades pro Tag erreicht"
        return ""

    # ---------- Automatische Exits (Stop-Loss / Take-Profit) ----------
    def check_exits(self, portfolio: PortfolioState) -> list[OrderIntent]:
        exits = []
        for p in portfolio.positions.values():
            if p.qty <= 0:
                continue
            if p.pnl_pct <= -self.cfg.stop_loss_pct:
                reason = f"Stop-Loss ({p.pnl_pct * 100:.1f} %)"
            elif p.pnl_pct >= self.cfg.take_profit_pct:
                reason = f"Take-Profit ({p.pnl_pct * 100:.1f} %)"
            else:
                continue
            exits.append(OrderIntent(p.symbol, "sell", int(p.qty), reason, p.current_price))
        return exits

    # ---------- KI-Entscheidungen prüfen ----------
    def evaluate(self, decisions: list[Decision], portfolio: PortfolioState, prices: dict[str, float],
                 peak_equity: float | None = None, day_start_equity: float | None = None,
                 trades_today: int = 0, already_exiting: set[str] | None = None) -> RiskResult:
        c = self.cfg
        res = RiskResult()
        halt = self.buy_halt_reason(portfolio, peak_equity, day_start_equity, trades_today)
        if halt:
            res.halted_buys, res.halt_reason = True, halt
        already_exiting = already_exiting or set()

        equity = portfolio.equity
        exposure = portfolio.gross_exposure
        cash = portfolio.cash
        open_positions = len(portfolio.positions)
        trades = trades_today

        # Verkäufe zuerst (setzen Kapital frei), dann Käufe nach Konfidenz sortiert
        ordered = sorted(decisions, key=lambda d: (d.output.action != "SELL", -d.output.confidence))
        for d in ordered:
            o, sym = d.output, d.symbol
            if o.action == "HOLD" or sym in already_exiting:
                continue
            if o.confidence < c.min_confidence:
                res.rejected.append((sym, f"Konfidenz {o.confidence:.2f} < {c.min_confidence}"))
                continue
            price = prices.get(sym)
            if not price or price <= 0:
                res.rejected.append((sym, "kein gültiger Kurs"))
                continue

            if o.action == "SELL":
                pos = portfolio.positions.get(sym)
                if not pos or pos.qty <= 0:
                    res.rejected.append((sym, "SELL ohne Position (Leerverkauf nicht erlaubt)"))
                    continue
                res.approved.append(OrderIntent(sym, "sell", int(pos.qty), "KI: " + o.thesis[:200], price,
                                                d.decision_id))
                exposure -= pos.market_value
                cash += pos.market_value
                open_positions -= 1
                trades += 1
                continue

            # ---- BUY ----
            if res.halted_buys:
                res.rejected.append((sym, res.halt_reason))
                continue
            if trades >= c.max_trades_per_day:
                res.rejected.append((sym, "Trade-Limit pro Tag erreicht"))
                continue
            if price < c.min_price:
                res.rejected.append((sym, f"Kurs {price:.2f} unter Mindestpreis {c.min_price}"))
                continue
            pos = portfolio.positions.get(sym)
            if not pos and open_positions >= c.max_open_positions:
                res.rejected.append((sym, f"bereits {open_positions} Positionen (Limit {c.max_open_positions})"))
                continue
            weight = min(o.target_weight_pct / 100, c.max_position_pct)
            current = pos.market_value if pos else 0.0
            add_value = equity * weight - current
            room = equity * c.max_gross_exposure_pct - exposure
            add_value = min(add_value, room, cash)
            qty = math.floor(add_value / price) if add_value > 0 else 0
            if qty < 1:
                res.rejected.append((sym, "kein Platz: Positions-, Exposure- oder Cash-Limit erreicht"))
                continue
            res.approved.append(OrderIntent(sym, "buy", qty, "KI: " + o.thesis[:200], price, d.decision_id))
            exposure += qty * price
            cash -= qty * price
            if not pos:
                open_positions += 1
            trades += 1
        return res
