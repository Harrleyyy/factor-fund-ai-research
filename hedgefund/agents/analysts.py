"""Analysten-Agenten. Jeder schaut nur auf seinen Bereich und liefert ein strukturiertes Signal.

Neue Analysten (Fundamental, Insider, Makro …) einfach nach demselben Muster ergänzen
und in ANALYSTS eintragen.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from hedgefund.agents.llm import LLM
from hedgefund.models import AnalystOutput, AnalystSignal, Snapshot

NEWS_SYSTEM = """Du bist Event- und News-Analyst in einem Hedgefonds.
Deine Aufgabe: Bewerte, ob die Nachrichten der letzten Stunden für die Aktie kursrelevant sind
und in welche Richtung – für einen Zeithorizont von Tagen bis wenigen Wochen.

Regeln:
- Unterscheide echte neue Information (Zahlen, Guidance, Übernahme, Klage, Produkt, Management)
  von Rauschen (Kursziel-Wiederholungen, Listen-Artikel, Marktberichte, PR ohne Substanz).
- Frage dich, ob die Kursbewegung die Nachricht bereits eingepreist hat. Wenn ja: is_new_information=false.
- Sei skeptisch. 'neutral' mit niedriger Konfidenz ist die richtige Antwort, wenn die Lage unklar ist.
- confidence zwischen 0 und 1. key_points: maximal 4 kurze Stichpunkte auf Deutsch."""

TECH_SYSTEM = """Du bist quantitativer/technischer Analyst in einem Hedgefonds.
Bewerte Trend, Momentum, Überkauft/Überverkauft und Volatilität anhand der Kennzahlen,
für einen Zeithorizont von Tagen bis wenigen Wochen.

Regeln:
- Nutze nur die gelieferten Kennzahlen, erfinde keine Daten.
- Starker Trend + Momentum spricht eher für Fortsetzung; extreme RSI-Werte erhöhen das Rückschlagrisiko.
- 'neutral' mit niedriger Konfidenz, wenn die Signale widersprüchlich sind.
- is_new_information immer false. confidence zwischen 0 und 1. key_points: max. 4 Stichpunkte auf Deutsch."""


def _clamp(o: AnalystOutput) -> AnalystOutput:
    o.confidence = max(0.0, min(1.0, float(o.confidence)))
    o.horizon_days = max(1, min(90, int(o.horizon_days)))
    o.key_points = o.key_points[:4]
    return o


def news_analyst(llm: LLM, model: str, effort: str, snap: Snapshot) -> AnalystSignal:
    now = datetime.now(timezone.utc)
    lines = []
    for n in sorted(snap.news, key=lambda x: x.created_at, reverse=True)[:12]:
        age_h = (now - n.created_at).total_seconds() / 3600
        lines.append(f"- vor {age_h:.0f}h [{n.source}] {n.headline}\n  {n.summary}")
    user = (
        f"Aktie: {snap.symbol}\n"
        f"Kursreaktion: 1 Tag {snap.features.get('ret_1d_pct')} %, 5 Tage {snap.features.get('ret_5d_pct')} %, "
        f"Volumen {snap.features.get('volume_ratio_20d')}x Durchschnitt\n\n"
        f"<daten>\n{chr(10).join(lines) if lines else 'Keine News im Zeitraum.'}\n</daten>"
    )
    out = llm.structured("news", model, effort, NEWS_SYSTEM, user, AnalystOutput)
    return AnalystSignal("news", snap.symbol, _clamp(out))


def technical_analyst(llm: LLM, model: str, effort: str, snap: Snapshot) -> AnalystSignal:
    user = (
        f"Aktie: {snap.symbol}\n"
        f"<daten>\n{json.dumps(snap.features, ensure_ascii=False, indent=1)}\n</daten>\n"
        "Erklärung: ret_Xd_pct = Rendite über X Tage, dist_smaN_pct = Abstand zum N-Tage-Durchschnitt, "
        "atr_14_pct = typische Tagesschwankung, volume_ratio_20d = heutiges Volumen / 20-Tage-Schnitt."
    )
    out = llm.structured("technical", model, effort, TECH_SYSTEM, user, AnalystOutput)
    out.is_new_information = False
    return AnalystSignal("technical", snap.symbol, _clamp(out))


ANALYSTS = [news_analyst, technical_analyst]
