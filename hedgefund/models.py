"""Gemeinsame Datentypen.

Die Modelle mit dem Suffix *Output* sind die strukturierten Antworten der KI-Agenten.
Sie haben bewusst keine Min/Max-Constraints im Schema – Werte werden danach im Code begrenzt.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel


# ---------- Rohdaten ----------

@dataclass
class NewsItem:
    headline: str
    summary: str
    created_at: datetime
    source: str = ""
    url: str = ""


@dataclass
class Snapshot:
    """Alles, was die Agenten über eine Aktie zu einem Zeitpunkt wissen."""
    symbol: str
    price: float
    features: dict[str, float]
    news: list[NewsItem] = field(default_factory=list)
    trigger_reasons: list[str] = field(default_factory=list)


# ---------- KI-Ausgaben ----------

class AnalystOutput(BaseModel):
    signal: Literal["bullish", "bearish", "neutral"]
    confidence: float          # 0..1
    horizon_days: int
    key_points: list[str]
    is_new_information: bool   # News-Analyst: ist das wirklich neu oder schon eingepreist?


class DecisionOutput(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: float          # 0..1
    target_weight_pct: float   # gewünschter Depotanteil in Prozent, z. B. 3.0
    thesis: str
    bear_case: str             # stärkstes Gegenargument
    exit_condition: str
    horizon_days: int


@dataclass
class AnalystSignal:
    agent: str
    symbol: str
    output: AnalystOutput


@dataclass
class Decision:
    symbol: str
    output: DecisionOutput
    signals: list[AnalystSignal]
    decision_id: int | None = None


# ---------- Depot und Orders ----------

@dataclass
class Position:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float

    @property
    def market_value(self) -> float:
        return self.qty * self.current_price

    @property
    def pnl_pct(self) -> float:
        if self.avg_entry_price <= 0:
            return 0.0
        return self.current_price / self.avg_entry_price - 1


@dataclass
class PortfolioState:
    equity: float
    cash: float
    positions: dict[str, Position]

    @property
    def gross_exposure(self) -> float:
        return sum(abs(p.market_value) for p in self.positions.values())


@dataclass
class OrderIntent:
    symbol: str
    side: Literal["buy", "sell"]
    qty: float
    reason: str
    ref_price: float
    decision_id: int | None = None
    notional: float | None = None   # Kauf über Betrag in USD (Bruchstücke), statt Stückzahl


@dataclass
class RiskResult:
    approved: list[OrderIntent] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (symbol, Grund)
    halted_buys: bool = False
    halt_reason: str = ""
