"""Portfolio-Manager-Agent: führt die Analysten-Signale zusammen und entscheidet BUY / SELL / HOLD.

Er entscheidet nur WAS. Wie viel tatsächlich gehandelt wird, legt die Risiko-Engine fest.
"""
from __future__ import annotations

from hedgefund.agents.llm import LLM
from hedgefund.models import AnalystSignal, Decision, DecisionOutput, PortfolioState, Snapshot

PM_SYSTEM = """Du bist Portfolio-Manager eines kleinen, disziplinierten Hedgefonds (nur Long-Positionen in US-Aktien).
Du bekommst die Einschätzungen deiner Analysten und den aktuellen Depotstand und triffst eine Entscheidung.

Vorgehen:
1. Formuliere die beste Kauf- bzw. Halte-These.
2. Formuliere das stärkste Gegenargument (bear_case) – ehrlich, nicht als Strohmann.
3. Entscheide: BUY (neu kaufen oder aufstocken), SELL (Position verkaufen) oder HOLD (nichts tun).

Grundsätze:
- HOLD ist die Standardantwort. Handle nur, wenn die Lage klar ist und mehrere Signale übereinstimmen.
- Jeder Trade kostet Gebühren und Slippage. Kleine Vorteile lohnen sich nicht.
- Ohne Position ist SELL gleichbedeutend mit HOLD (keine Leerverkäufe).
- Bei gehaltenen Positionen: Ist die ursprüngliche These noch intakt? Wenn nicht, SELL.
- target_weight_pct ist der gewünschte Anteil am Depot in Prozent (z. B. 3.0). Die Risiko-Engine begrenzt ihn.
- confidence zwischen 0 und 1; unter 0,65 wird nicht gehandelt.
- Schreibe thesis, bear_case und exit_condition auf Deutsch, jeweils 1–3 Sätze.
- exit_condition: konkret und überprüfbar (z. B. 'Verkauf, wenn Kurs unter 50-Tage-Linie schließt oder nach 20 Handelstagen')."""


def _fmt_signal(s: AnalystSignal) -> str:
    o = s.output
    pts = "; ".join(o.key_points)
    neu = " (neue Information)" if o.is_new_information else ""
    return f"- {s.agent}: {o.signal}, Konfidenz {o.confidence:.2f}, Horizont {o.horizon_days} Tage{neu}. {pts}"


def portfolio_manager(llm: LLM, model: str, effort: str, snap: Snapshot,
                      signals: list[AnalystSignal], portfolio: PortfolioState) -> Decision:
    pos = portfolio.positions.get(snap.symbol)
    if pos:
        weight = pos.market_value / portfolio.equity * 100 if portfolio.equity else 0
        pos_txt = (f"Gehalten: {pos.qty:g} Stück, Einstieg {pos.avg_entry_price:.2f}, "
                   f"aktuell {pos.current_price:.2f} ({pos.pnl_pct * 100:+.1f} %), Depotanteil {weight:.1f} %")
    else:
        pos_txt = "Keine Position."
    invested = portfolio.gross_exposure / portfolio.equity * 100 if portfolio.equity else 0
    user = (
        f"Aktie: {snap.symbol}, Kurs {snap.price:.2f}\n"
        f"Anlass der Analyse: {', '.join(snap.trigger_reasons)}\n"
        f"Position: {pos_txt}\n"
        f"Depot: {len(portfolio.positions)} Positionen, {invested:.0f} % investiert.\n\n"
        f"Analysten:\n<daten>\n" + "\n".join(_fmt_signal(s) for s in signals) + "\n</daten>"
    )
    out = llm.structured("portfolio_manager", model, effort, PM_SYSTEM, user, DecisionOutput)
    out.confidence = max(0.0, min(1.0, float(out.confidence)))
    out.target_weight_pct = max(0.0, min(100.0, float(out.target_weight_pct)))
    if out.action == "SELL" and not pos:
        out.action = "HOLD"
    return Decision(snap.symbol, out, signals)
