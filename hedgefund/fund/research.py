"""Research-Agent: schreibt zu jedem neuen Kauf ein kurzes Memo und prüft auf harte Warnsignale.

Die KI entscheidet NICHT, was gekauft wird. Sie kann einen Kauf nur blockieren, wenn
1. sie ein hartes Warnsignal meldet (laufende Übernahme, Insolvenzgefahr, Betrugs-/Bilanzvorwurf, Delisting) UND
2. ihr Beleg wörtlich in den mitgelieferten Nachrichten steht (Schutz gegen erfundene Gründe).
Dann rückt regelbasiert die nächstbeste Aktie nach.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

from hedgefund.agents.llm import UNTRUSTED_NOTE, BudgetExceeded, LLMRefusal

HARD_FLAGS = {"pending_acquisition", "bankruptcy_risk", "fraud_or_accounting", "delisting"}


class ResearchOutput(BaseModel):
    summary: str                     # 2-3 Sätze: Geschäft und warum die Regeln die Aktie wählen
    risks: list[str]                 # wichtigste Risiken
    red_flag: Literal["none", "pending_acquisition", "bankruptcy_risk", "fraud_or_accounting", "delisting",
                      "other_severe"]
    red_flag_evidence: str           # wörtliches Zitat aus den Nachrichten, sonst leer


SYSTEM = (
    "Du bist Research-Analyst in einem regelbasierten Aktienfonds. Die Regeln (Value, Qualität, Momentum) "
    "haben die Aktie bereits ausgewählt; du triffst keine Kaufentscheidung. Deine Aufgaben:\n"
    "1. summary: in 2-3 Sätzen auf Deutsch, was das Unternehmen macht und was die Kennzahlen zeigen.\n"
    "2. risks: die 2-4 wichtigsten Risiken, knapp.\n"
    "3. red_flag: nur setzen, wenn die mitgelieferten Nachrichten ein hartes Warnsignal belegen: "
    "pending_acquisition (das Unternehmen wird gerade übernommen, Kaufangebot angenommen), bankruptcy_risk "
    "(Insolvenz, going-concern-Warnung), fraud_or_accounting (Betrugs- oder Bilanzermittlung, Restatement), "
    "delisting. Andere schwere Probleme: other_severe. Sonst none. Nutze dafür NUR die Nachrichten, nicht dein "
    "Vorwissen.\n"
    "4. red_flag_evidence: bei einem Warnsignal ein wörtliches Zitat (mindestens 5 Wörter) aus den "
    "Nachrichten, sonst leerer Text.\n" + UNTRUSTED_NOTE
)


@dataclass
class Memo:
    symbol: str
    output: ResearchOutput | None
    veto: bool
    note: str = ""


def _fmt(x, pct=True) -> str:
    try:
        if x != x:  # NaN
            return "n/a"
        return f"{x * 100:.1f} %" if pct else f"{x:.2f}"
    except TypeError:
        return "n/a"


def evidence_ok(evidence: str, news_text: str) -> bool:
    ev = " ".join(evidence.lower().split()).strip(" \"'„“”.")
    return len(ev) >= 15 and ev in " ".join(news_text.lower().split())


def research_memo(llm, model: str, effort: str, symbol: str, name: str, sector: str, row: dict,
                  news: list, veto_enabled: bool) -> Memo:
    now = datetime.now(timezone.utc)
    lines = []
    for n in sorted(news, key=lambda x: x.created_at, reverse=True)[:12]:
        age_d = (now - n.created_at).total_seconds() / 86400
        lines.append(f"- vor {age_d:.0f} Tagen [{n.source}] {n.headline}\n  {n.summary}")
    news_text = "\n".join(lines)
    user = (
        f"Aktie: {symbol} ({name}), Sektorgruppe: {sector}\n"
        f"Kennzahlen: FCF-Rendite {_fmt(row.get('fcf_yield'))}, EBIT/EV {_fmt(row.get('ebit_ev'))}, "
        f"Bruttogewinn/Bilanzsumme {_fmt(row.get('gross_profitability'))}, "
        f"Netto-Aktienrückkauf {_fmt(row.get('net_issuance'))}, Momentum 12-1 {_fmt(row.get('mom_12_1'))}, "
        f"Gesamtscore-Perzentil {_fmt(row.get('score_pct'))}\n\n"
        f"Nachrichten der letzten 30 Tage:\n<daten>\n{news_text or '(keine)'}\n</daten>"
    )
    try:
        out = llm.structured("research", model, effort, SYSTEM, user, ResearchOutput)
    except BudgetExceeded:
        raise
    except LLMRefusal as ex:
        return Memo(symbol, None, False, f"kein Memo ({ex})")
    veto = (veto_enabled and out.red_flag in HARD_FLAGS and evidence_ok(out.red_flag_evidence, news_text))
    note = ""
    if out.red_flag in HARD_FLAGS and not veto:
        note = "Warnsignal ohne wörtlichen Beleg in den Nachrichten -> kein Veto"
    return Memo(symbol, out, veto, note)
