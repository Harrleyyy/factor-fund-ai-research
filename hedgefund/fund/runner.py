"""Täglicher Lauf des regelbasierten Fonds – vollautomatisch, ohne manuelle Freigabe.

Was an welchem Tag passiert:
* erster Lauf (noch kein Kern) und halbjährlich ab dem 1. April und 1. Oktober: kompletter Umbau
  (Kern H2 neu bestimmen, Themen-Satellit neu, Research-Memos für neue Käufe, alles auf Zielgewicht)
* erster Lauf jedes Monats: Trend-Regel prüfen; dreht sie, wird die Trend-Schicht getauscht (URTH <-> SGOV)
* jeder Lauf: Depotstand ins Journal; freies Cash über 3 % (z. B. nach einer Übernahme) -> Trend-Schicht
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from hedgefund.agents.llm import BudgetExceeded
from hedgefund.fund.h2 import H2Params, build_portfolio
from hedgefund.fund.portfolio import plan_orders, scale_buys, select_themes, target_weights, trend_regime
from hedgefund.fund.research import research_memo
from hedgefund.models import OrderIntent


def rebalance_due(last_full: str | None, today: pd.Timestamp, months: list[int]) -> bool:
    """Fällig, wenn der letzte Umbau vor dem jüngsten Umbau-Termin (1. des Monats) liegt."""
    if not last_full:
        return True
    starts = [pd.Timestamp(year=y, month=m, day=1) for y in (today.year - 1, today.year) for m in months]
    latest = max(s for s in starts if s <= today)
    return pd.Timestamp(last_full) < latest


class FundRun:
    def __init__(self, cfg, data, broker, journal, run_id: int, llm=None, dry_run: bool = False, log=print,
                 today: date | None = None, research: bool = True):
        self.cfg, self.fc = cfg, cfg.fund
        self.data, self.broker, self.journal = data, broker, journal
        self.run_id, self.llm, self.dry_run, self.log = run_id, llm, dry_run, log
        self.today = pd.Timestamp(today or date.today())
        self.research_on = research and self.fc.research.enabled and llm is not None
        self.memo_count = 0
        self.llm_stopped = False
        self.summary: dict = {"orders": 0, "vetoes": [], "memos": 0}

    # ------------------------------------------------------------ Hauptablauf
    def run(self) -> dict:
        fc, j = self.fc, self.journal
        p = self.broker.get_portfolio()
        j.log_equity(p.equity, p.cash, p.gross_exposure)
        self.log(f"Depot: {p.equity:,.0f} USD, Cash {p.cash:,.0f}, {len(p.positions)} Positionen")
        peak = j.peak_equity()
        if peak and p.equity < peak * (1 - fc.risk.drawdown_alert_pct):
            self.log(f"[Warnung] Depot {1 - p.equity / peak:.0%} unter Höchststand – keine Zwangsverkäufe, "
                     "Regeln laufen weiter.")
        if not self.broker.is_market_open():
            if not self.dry_run:
                self.log("Markt geschlossen – heute keine Orders.")
                self.summary["status"] = "market_closed"
                return self.summary
            self.log("Markt geschlossen – Probelauf rechnet trotzdem durch.")

        core = j.get_state("core", [])
        themes = [tuple(x) for x in j.get_state("themes", [])]
        regime = j.get_state("regime")
        month_key = f"{self.today.year}-{self.today.month:02d}"
        need_full = not core or rebalance_due(j.get_state("last_full"), self.today, fc.core.rebalance_months)

        new_regime = regime
        if need_full or j.get_state("trend_month") != month_key:
            r = trend_regime(self.data.monthly_closes(fc.trend.risk_on), fc.trend.sma_months, self.today)
            if r is None:
                self.log("[Warnung] zu wenig Monatsdaten für die Trend-Regel – bleibe beim bisherigen Stand.")
                r = regime or "on"
            new_regime = r
            self.log(f"Trend-Regel {fc.trend.risk_on}: {'Aufwärtstrend' if r == 'on' else 'Abwärtstrend'} "
                     f"-> Trend-Schicht in {fc.trend.risk_on if r == 'on' else fc.trend.risk_off}")
        trend_asset = fc.trend.risk_on if new_regime == "on" else fc.trend.risk_off

        if need_full:
            self.log("Kompletter Umbau " + ("(Erstaufbau)" if not core else "(halbjährlich)"))
            self.full_rebalance(p, core, trend_asset)
            self.summary["action"] = "full_rebalance"
        elif regime and new_regime != regime:
            self.swap_trend(p, trend_asset)
            self.summary["action"] = "trend_switch"
        else:
            self.cash_sweep(p, trend_asset)
            self.summary.setdefault("action", "none")

        if not self.dry_run:
            j.set_state("regime", new_regime)
            j.set_state("trend_month", month_key)
        self.summary["regime"] = new_regime
        return self.summary

    # ------------------------------------------------------------ Umbau
    def full_rebalance(self, p, core_prev: list[str], trend_asset: str) -> None:
        fc = self.fc
        theme_tickers = sorted({t for ts in fc.theme.lists.values() for t in ts})
        sig, _ = self.data.signals(theme_tickers)
        uni = sig[sig["in_universe"]]
        sectors = sig["sector"].to_dict()
        params = H2Params(top_n=fc.core.top_n, buffer_n=fc.core.buffer_n, sector_cap_share=fc.core.sector_cap_share)
        held = [t for t in core_prev if t in p.positions]

        blocked: set[str] = set()
        reviewed: set[str] = set()
        core: list[str] = []
        for _ in range(10):
            core = build_portfolio(uni["score"], sectors, held, params, blocked)
            new = [t for t in core if t not in held and t not in reviewed]
            vetoed = self.review(new, "core", sig)
            reviewed |= set(new)
            if not vetoed:
                break
            blocked |= vetoed
        themes: list[tuple[str, str]] = []
        for _ in range(10):
            themes = select_themes(fc.theme.lists, sig, set(core), blocked, fc.theme.max_per_theme,
                                   fc.theme.max_stocks, fc.theme.min_score_pct)
            new = [t for t, _ in themes if t not in p.positions and t not in reviewed]
            vetoed = self.review(new, "theme", sig)
            reviewed |= set(new)
            if not vetoed:
                break
            blocked |= vetoed

        tg = target_weights(core, themes, trend_asset, fc.weights.core, fc.weights.trend, fc.weights.theme,
                            fc.theme.max_stocks, fc.risk.max_position_pct)
        self.log(f"Ziel: {len(core)} Kern-Aktien, {len(themes)} Themen-Aktien "
                 f"({', '.join(f'{t} [{th}]' for t, th in themes) or 'keine bestehen das H2-Tor'}), "
                 f"{trend_asset} {tg.weights[trend_asset]:.0%}")
        if blocked:
            self.log(f"Vom Research-Agenten blockiert: {', '.join(sorted(blocked))}")
        self.journal.log_targets(self.run_id, [
            (s, tg.sleeve[s], w, float(sig.at[s, "score"]) if s in sig.index and pd.notna(sig.at[s, "score"]) else None,
             tg.notes.get(s, "")) for s, w in sorted(tg.weights.items(), key=lambda x: -x[1])])

        prices = {s: float(sig.at[s, "price"]) for s in tg.weights if s in sig.index}
        missing = [s for s in tg.weights if s not in prices]
        if missing:
            prices.update(self.data.last_prices(missing))
        sells, buys = plan_orders(tg.weights, p, prices, fc.risk.min_order_usd, fc.risk.cash_reserve_pct, "Umbau")
        self.execute(p, sells, buys)
        if not self.dry_run:
            self.journal.set_state("core", core)
            self.journal.set_state("themes", [list(x) for x in themes])
            self.journal.set_state("last_full", self.today.date().isoformat())
        self.summary.update(core=core, themes=themes, trend_asset=trend_asset)

    def review(self, symbols: list[str], sleeve: str, sig: pd.DataFrame) -> set[str]:
        """Research-Memos für neue Käufe. Gibt die blockierten Symbole zurück."""
        vetoed: set[str] = set()
        if not self.research_on or not symbols:
            return vetoed
        rc = self.fc.research
        names = self.data.names(sig.loc[[s for s in symbols if s in sig.index], "cik"].to_dict())
        for s in symbols:
            if self.llm_stopped or self.memo_count >= rc.max_memos_per_run:
                self.journal.log_research(self.run_id, s, sleeve, "unchecked", False, "kein Memo (Limit)", "")
                continue
            row = sig.loc[s].to_dict() if s in sig.index else {}
            try:
                memo = research_memo(self.llm, rc.model, rc.effort, s, names.get(s, ""), row.get("sector", ""),
                                     row, self.data.news(s), rc.veto_on_red_flag)
            except BudgetExceeded as ex:
                self.log(f"[Hinweis] KI-Limit erreicht ({ex}) – restliche Käufe ohne Memo.")
                self.llm_stopped = True
                self.journal.log_research(self.run_id, s, sleeve, "unchecked", False, "kein Memo (KI-Limit)", "")
                continue
            except Exception as ex:  # Research darf den Fonds nie anhalten
                self.log(f"[Hinweis] Research {s} fehlgeschlagen: {ex}")
                self.journal.log_research(self.run_id, s, sleeve, "error", False, str(ex)[:300], "")
                continue
            self.memo_count += 1
            self.summary["memos"] += 1
            o = memo.output
            self.journal.log_research(self.run_id, s, sleeve, o.red_flag if o else "none", memo.veto,
                                      (o.summary if o else memo.note), o.model_dump_json() if o else "")
            if memo.veto:
                vetoed.add(s)
                self.summary["vetoes"].append(s)
                self.log(f"  Veto {s}: {o.red_flag} – „{o.red_flag_evidence[:120]}“")
        return vetoed

    # ------------------------------------------------------------ Trend-Tausch und Cash
    def swap_trend(self, p, trend_asset: str) -> None:
        fc = self.fc
        other = fc.trend.risk_off if trend_asset == fc.trend.risk_on else fc.trend.risk_on
        pos = p.positions.get(other)
        sells = [OrderIntent(other, "sell", pos.qty, "Trend-Regel gedreht", pos.current_price)] if pos else []
        amount = (pos.market_value if pos else 0.0) + max(0.0, p.cash - fc.risk.cash_reserve_pct * p.equity)
        price = self.data.last_prices([trend_asset]).get(trend_asset)
        buys = [OrderIntent(trend_asset, "buy", amount / price, "Trend-Regel gedreht", price, notional=amount)] \
            if price and amount >= fc.risk.min_order_usd else []
        self.log(f"Trend-Regel gedreht: {other} -> {trend_asset}")
        self.execute(p, sells, buys)

    def cash_sweep(self, p, trend_asset: str) -> None:
        fc = self.fc
        free = p.cash - fc.risk.cash_reserve_pct * p.equity
        if p.cash <= fc.risk.cash_sweep_pct * p.equity or free < fc.risk.min_order_usd:
            self.log("Keine Umschichtung nötig (Regeln: Umbau April/Oktober, Trend monatlich).")
            return
        price = self.data.last_prices([trend_asset]).get(trend_asset)
        if not price:
            return
        self.log(f"Freies Cash {p.cash:,.0f} USD -> {trend_asset}")
        self.execute(p, [], [OrderIntent(trend_asset, "buy", free / price, "Cash in Trend-Schicht", price,
                                         notional=free)])

    # ------------------------------------------------------------ Ausführung
    def _send(self, o: OrderIntent) -> str | None:
        cost = (o.notional or o.qty * o.ref_price) * self.cfg.paper_cost_bps / 10_000
        if self.dry_run:
            self.journal.log_order(self.run_id, o, "dry_run")
            return None
        try:
            oid = self.broker.submit(o)
            self.journal.log_order(self.run_id, o, "submitted", oid, cost)
            self.summary["orders"] += 1
            return oid
        except Exception as ex:
            self.journal.log_order(self.run_id, o, f"failed: {ex}"[:200])
            self.log(f"  [Fehler] Order {o.side} {o.symbol}: {ex}")
            return None

    def execute(self, p, sells: list[OrderIntent], buys: list[OrderIntent]) -> None:
        fc = self.fc
        tag = "[DRY-RUN] " if self.dry_run else ""
        ids = []
        for o in sells:
            self.log(f"  {tag}VERKAUF {o.symbol:6} {o.qty:g} Stk (~{o.qty * o.ref_price:,.0f} USD) – {o.reason}")
            oid = self._send(o)
            if oid:
                ids.append(oid)
        if ids:
            st = self.broker.wait_for_fills(ids)
            open_ = [k for k, v in st.items() if v != "filled"]
            if open_:
                self.log(f"  [Hinweis] {len(open_)} Verkäufe noch nicht ausgeführt – Käufe werden entsprechend gekürzt.")
        if self.dry_run:
            cash = p.cash + sum(o.qty * o.ref_price for o in sells)
        else:
            cash = self.broker.get_portfolio().cash
        budget = cash - 0.002 * p.equity  # kleiner Puffer gegen Kursbewegung bis zur Ausführung
        final = scale_buys(buys, budget, fc.risk.min_order_usd)
        if buys and len(final) < len(buys) or (final and sum(b.notional for b in final) <
                                                sum(b.notional for b in buys) - 1):
            self.log(f"  Käufe an verfügbares Cash angepasst ({budget:,.0f} USD).")
        for o in final:
            self.log(f"  {tag}KAUF    {o.symbol:6} {o.notional:,.0f} USD – {o.reason}")
            self._send(o)
