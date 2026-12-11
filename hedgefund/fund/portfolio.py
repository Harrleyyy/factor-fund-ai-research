"""Zielgewichte und Orders: Trend-Regel, Themen-Auswahl, Gewichtung, Umschichtungs-Plan."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from hedgefund.models import OrderIntent, PortfolioState


# ------------------------------------------------------------------ Trend-Schicht
def trend_regime(monthly_closes: pd.Series, sma_months: int, today: pd.Timestamp) -> str | None:
    """'on' wenn der letzte abgeschlossene Monatsschluss über dem Schnitt der letzten `sma_months`
    abgeschlossenen Monatsschlüsse liegt, sonst 'off'. Laufender Monat zählt nicht mit.
    monthly_closes: Index (Jahr, Monat)."""
    done = monthly_closes[[(y, m) < (today.year, today.month) for y, m in monthly_closes.index]]
    if len(done) < sma_months:
        return None
    last = done.iloc[-sma_months:]
    return "on" if float(done.iloc[-1]) > float(last.mean()) else "off"


# ------------------------------------------------------------------ Themen-Satellit
def select_themes(lists: dict[str, list[str]], signals: pd.DataFrame, exclude: set[str], blocked: set[str],
                  max_per_theme: int, max_stocks: int, min_score_pct: float) -> list[tuple[str, str]]:
    """Je Thema die besten Aktien, die durch das H2-Tor kommen (score_pct >= min_score_pct).
    Bereits im Kern gehaltene oder gesperrte Aktien zählen nicht. Ergebnis: [(ticker, thema)]."""
    picks: list[tuple[str, str, float]] = []
    taken: set[str] = set()
    for theme, tickers in lists.items():
        cands = [(t, float(signals.at[t, "score"])) for t in tickers
                 if t in signals.index and t not in exclude and t not in blocked
                 and pd.notna(signals.at[t, "score_pct"]) and signals.at[t, "score_pct"] >= min_score_pct]
        cands.sort(key=lambda x: (-x[1], x[0]))
        n = 0
        for t, sc in cands:
            if n >= max_per_theme or t in taken:
                continue
            picks.append((t, theme, sc))
            taken.add(t)
            n += 1
    picks.sort(key=lambda x: (-x[2], x[0]))
    return [(t, th) for t, th, _ in picks[:max_stocks]]


# ------------------------------------------------------------------ Gewichte
@dataclass
class Targets:
    weights: dict[str, float]
    sleeve: dict[str, str]
    notes: dict[str, str] = field(default_factory=dict)


def target_weights(core: list[str], themes: list[tuple[str, str]], trend_asset: str, w_core: float,
                   w_trend: float, w_theme: float, max_theme_stocks: int, max_position_pct: float) -> Targets:
    weights: dict[str, float] = {}
    sleeve: dict[str, str] = {}
    notes: dict[str, str] = {}
    spare = 0.0
    if core:
        for t in core:
            weights[t] = w_core / len(core)
            sleeve[t] = "core"
    else:
        spare += w_core
    per_theme = w_theme / max_theme_stocks if max_theme_stocks else 0.0
    for t, th in themes:
        weights[t] = per_theme
        sleeve[t] = "theme"
        notes[t] = th
    spare += w_theme - per_theme * len(themes)
    for t in list(weights):  # Einzelaktien-Deckel, Überschuss in die Trend-Schicht
        if weights[t] > max_position_pct:
            spare += weights[t] - max_position_pct
            weights[t] = max_position_pct
    weights[trend_asset] = weights.get(trend_asset, 0.0) + w_trend + spare
    sleeve[trend_asset] = "trend"
    return Targets(weights, sleeve, notes)


# ------------------------------------------------------------------ Orders
def plan_orders(weights: dict[str, float], portfolio: PortfolioState, prices: dict[str, float],
                min_order_usd: float, reserve_pct: float, reason: str) -> tuple[list[OrderIntent], list[OrderIntent]]:
    """Verkäufe (Stückzahl) und Käufe (Betrag) für die Zielgewichte. Kleine Abweichungen bleiben liegen."""
    investable = portfolio.equity * (1 - reserve_pct)
    sells: list[OrderIntent] = []
    buys: list[OrderIntent] = []
    for sym, pos in portfolio.positions.items():
        if sym not in weights and pos.qty > 0:
            sells.append(OrderIntent(sym, "sell", pos.qty, f"{reason}: nicht mehr im Ziel", pos.current_price))
    for sym, w in sorted(weights.items()):
        pos = portfolio.positions.get(sym)
        cur = pos.market_value if pos else 0.0
        price = pos.current_price if pos else prices.get(sym)
        if not price or price <= 0:
            continue
        diff = w * investable - cur
        if diff <= -min_order_usd and pos:
            qty = min(pos.qty, -diff / price)
            sells.append(OrderIntent(sym, "sell", qty, f"{reason}: auf Zielgewicht {w:.1%} reduzieren", price))
        elif diff >= min_order_usd:
            buys.append(OrderIntent(sym, "buy", diff / price, f"{reason}: auf Zielgewicht {w:.1%}", price,
                                    notional=diff))
    return sells, buys


def scale_buys(buys: list[OrderIntent], budget: float, min_order_usd: float) -> list[OrderIntent]:
    """Käufe anteilig kürzen, wenn das Cash nicht reicht (kein Kredit)."""
    total = sum(b.notional or b.qty * b.ref_price for b in buys)
    if total <= 0:
        return []
    f = min(1.0, max(budget, 0.0) / total)
    out = []
    for b in buys:
        n = (b.notional or b.qty * b.ref_price) * f
        if n >= min_order_usd:
            out.append(OrderIntent(b.symbol, "buy", n / b.ref_price, b.reason, b.ref_price, notional=n))
    return out
