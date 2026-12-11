"""Auswertung: Lohnt sich das System? Ehrlicher Vergleich mit dem Benchmark nach Kosten."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from hedgefund.config import Config
from hedgefund.journal import Journal


def max_drawdown(values: list[float]) -> float:
    peak, mdd = float("-inf"), 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            mdd = max(mdd, 1 - v / peak)
    return mdd


def forward_return(df: pd.DataFrame, start: date, days: int) -> float | None:
    """Rendite vom ersten Schlusskurs am/nach `start` über `days` Handelstage."""
    if df is None or df.empty:
        return None
    idx = [d.date() if hasattr(d, "date") else d for d in df.index]
    pos = next((i for i, d in enumerate(idx) if d >= start), None)
    if pos is None or pos + days >= len(df):
        return None
    return float(df["close"].iloc[pos + days] / df["close"].iloc[pos] - 1)


def decision_quality(decisions: list[dict], bars: dict[str, pd.DataFrame], bench: pd.DataFrame,
                     days: int) -> tuple[int, int, float]:
    """(ausgewertet, richtig, Ø Überrendite) für BUY/SELL-Entscheidungen.

    BUY ist richtig, wenn die Aktie danach besser lief als der Benchmark; SELL, wenn schlechter.
    """
    n = hits = 0
    excess_sum = 0.0
    for d in decisions:
        start = datetime.fromisoformat(d["ts"]).date()
        r = forward_return(bars.get(d["symbol"]), start, days)
        b = forward_return(bench, start, days)
        if r is None or b is None:
            continue
        excess = r - b if d["action"] == "BUY" else b - r
        n += 1
        hits += excess > 0
        excess_sum += excess
    return n, hits, (excess_sum / n if n else 0.0)


def _since(df: pd.DataFrame | None, first_day: date) -> float | None:
    if df is None or df.empty:
        return None
    sub = df[[(d.date() if hasattr(d, "date") else d) >= first_day for d in df.index]]
    return float(sub["close"].iloc[-1] / sub["close"].iloc[0] - 1) if len(sub) > 1 else None


def build_fund_report(cfg: Config, journal: Journal, market) -> str:
    fc = cfg.fund
    lines = ["=== Fonds-Report (regelbasiert, Paper) ==="]
    core = journal.get_state("core", [])
    themes = journal.get_state("themes", [])
    regime = journal.get_state("regime")
    lines += [
        f"Letzter Umbau: {journal.get_state('last_full', 'noch keiner')} | Kern {len(core)} Aktien | "
        f"Themen: {', '.join(f'{t} ({th})' for t, th in themes) or '-'}",
        f"Trend-Schicht: {fc.trend.risk_on if regime == 'on' else fc.trend.risk_off if regime else '-'} "
        f"(Regel: {fc.trend.risk_on} über 10-Monats-Schnitt)",
    ]
    eq = journal.equity_series()
    if len(eq) < 2:
        return "\n".join(lines + ["Noch zu wenig Daten – mindestens zwei Handelstage nötig."])
    first_day = date.fromisoformat(eq[0]["day"])
    values = [r["equity"] for r in eq]
    days_running = (date.fromisoformat(eq[-1]["day"]) - first_day).days
    orders = journal.query("SELECT COUNT(*) n, COALESCE(SUM(sim_cost),0) c FROM orders WHERE status='submitted'")[0]
    res = journal.query("SELECT COUNT(*) n, COALESCE(SUM(veto),0) v FROM research WHERE red_flag NOT IN ('unchecked','error')")[0]
    errors = journal.query("SELECT COUNT(*) n FROM runs WHERE status LIKE 'error%'")[0]["n"]
    ret = values[-1] / values[0] - 1
    lines += [
        f"Zeitraum: {first_day} bis {eq[-1]['day']} ({days_running} Tage)",
        f"Depot: {values[0]:,.0f} -> {values[-1]:,.0f} USD ({ret * 100:+.2f} %), "
        f"max. Drawdown {max_drawdown(values) * 100:.1f} %",
        f"Orders: {orders['n']} | geschätzte Handelskosten {orders['c']:,.0f} USD | "
        f"Research-Memos {res['n']}, davon Veto {res['v']}",
        "",
        "Vergleich (zur Einordnung, kein Optimierungsziel):",
    ]
    bars = market.daily_bars(list(fc.benchmarks), days=days_running + 30)
    for b in fc.benchmarks:
        r = _since(bars.get(b), first_day)
        lines.append(f"  {b:5} {r * 100:+.2f} %" if r is not None else f"  {b:5} n/a")
    lines += [
        "",
        "Bevor überhaupt über Echtgeld nachgedacht wird:",
        f"  [{'x' if days_running >= 365 else ' '}] mindestens 1 Jahr Paper-Betrieb ({days_running} Tage)",
        f"  [{'x' if journal.get_state('last_full', '') >= f'{first_day.year + 1}-04-01' else ' '}] "
        "mindestens ein regulärer Umbau (April/Oktober) gelaufen",
        f"  [{'x' if errors == 0 else ' '}] keine fehlgeschlagenen Läufe ({errors})",
        "  [ ] du verstehst jede Position und hältst einen Drawdown von 30-40 % aus",
    ]
    return "\n".join(lines)


def build_report(cfg: Config, journal: Journal, market) -> str:
    if cfg.strategy == "fund":
        return build_fund_report(cfg, journal, market)
    lines = ["=== News-Experiment Report ==="]
    eq = journal.equity_series()
    if len(eq) < 2:
        return "\n".join(lines + ["Noch zu wenig Daten – mindestens zwei Handelstage nötig."])
    first_day = date.fromisoformat(eq[0]["day"])
    values = [r["equity"] for r in eq]
    ret = values[-1] / values[0] - 1
    days_running = (date.fromisoformat(eq[-1]["day"]) - first_day).days

    decisions = [dict(r) for r in journal.query(
        "SELECT ts, symbol, action FROM decisions WHERE action IN ('BUY','SELL')")]
    symbols = sorted({d["symbol"] for d in decisions} | {cfg.benchmark})
    bars = market.daily_bars(symbols, days=days_running + 60)
    bench = bars.get(cfg.benchmark)
    bench_ret = None
    if bench is not None and not bench.empty:
        sub = bench[[(d.date() if hasattr(d, "date") else d) >= first_day for d in bench.index]]
        bench_ret = float(sub["close"].iloc[-1] / sub["close"].iloc[0] - 1) if len(sub) > 1 else None

    orders = journal.query("SELECT COUNT(*) n, COALESCE(SUM(sim_cost),0) c FROM orders WHERE status='submitted'")[0]
    llm_cost = journal.query("SELECT COALESCE(SUM(cost_usd),0) c FROM llm_usage")[0]["c"]
    paper_cost = orders["c"]
    net_ret = (values[-1] - paper_cost - llm_cost) / values[0] - 1

    lines += [
        f"Zeitraum: {first_day} bis {eq[-1]['day']} ({days_running} Tage)",
        f"Depot: {values[0]:,.0f} -> {values[-1]:,.0f} USD  ({ret * 100:+.2f} %)",
        f"Nach simulierten Handelskosten ({paper_cost:,.2f}) und KI-Kosten ({llm_cost:,.2f} USD): {net_ret * 100:+.2f} %",
        f"Benchmark {cfg.benchmark}: " + (f"{bench_ret * 100:+.2f} %" if bench_ret is not None else "n/a"),
        f"Max. Drawdown: {max_drawdown(values) * 100:.1f} %",
        f"Orders gesendet: {orders['n']}",
        "",
        "Trefferquote der KI-Entscheidungen (vs. Benchmark):",
    ]
    for h in (5, 20):
        n, hits, avg = decision_quality(decisions, bars, bench, h)
        txt = f"{hits}/{n} richtig ({hits / n * 100:.0f} %), Ø Überrendite {avg * 100:+.2f} %" if n else "noch keine Daten"
        lines.append(f"  nach {h:>2} Handelstagen: {txt}")

    beat = bench_ret is not None and net_ret > bench_ret
    lines += [
        "",
        "Go/No-Go für Echtgeld (alle müssen erfüllt sein):",
        f"  [{'x' if days_running >= 90 else ' '}] mindestens 90 Tage Paper-Trading ({days_running})",
        f"  [{'x' if orders['n'] >= 50 else ' '}] mindestens 50 Orders ({orders['n']})",
        f"  [{'x' if beat else ' '}] nach allen Kosten besser als {cfg.benchmark}",
        f"  [{'x' if max_drawdown(values) < cfg.risk.max_drawdown_pct else ' '}] Drawdown unter Limit",
    ]
    return "\n".join(lines)
