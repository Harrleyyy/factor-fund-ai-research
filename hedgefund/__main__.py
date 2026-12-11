"""Kommandozeile.

  python -m hedgefund check            Verbindungen zu Alpaca und Claude testen
  python -m hedgefund run --dry-run    kompletter Lauf, aber ohne Orders zu senden
  python -m hedgefund run              kompletter Lauf mit Orders (Paper-Konto)
  python -m hedgefund status           Depot und letzte Entscheidungen
  python -m hedgefund report           Auswertung: Rendite vs. Benchmark, Trefferquote, Kosten
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime

from hedgefund.config import load_config
from hedgefund.journal import Journal


def _setup(dry_run: bool):
    from hedgefund.broker import AlpacaBroker
    from hedgefund.data.market import AlpacaMarketData

    cfg = load_config()
    journal = Journal(cfg.journal_file)
    broker = AlpacaBroker(live=cfg.is_live)
    market = AlpacaMarketData()
    return cfg, journal, broker, market


def make_llm(cfg, journal, run_id: int | None):
    from hedgefund.agents.llm import ClaudeCodeLLM, ClaudeLLM

    def on_usage(model, agent, inp, out, cost):
        journal.log_usage(run_id or 0, model, agent, inp, out, cost)

    if cfg.llm.backend == "abo":
        return ClaudeCodeLLM(cfg.llm.max_daily_calls, journal.llm_calls_today, on_usage)
    return ClaudeLLM(cfg.llm.max_daily_llm_cost_usd, journal.llm_cost_today, on_usage)


def cmd_run(args) -> int:
    from hedgefund.pipeline import run_once

    cfg, journal, broker, market = _setup(args.dry_run)
    mode = "LIVE (ECHTGELD)" if cfg.is_live else "PAPER"
    print(f"=== Faktorfonds Lauf {datetime.now():%Y-%m-%d %H:%M} | {mode} | Strategie {cfg.strategy}"
          f"{' | DRY-RUN' if args.dry_run else ''} ===")
    if cfg.mode == "live" and not cfg.is_live:
        print("Hinweis: config.yaml steht auf live, aber LIVE_TRADING_CONFIRMED ist nicht 'yes' -> Paper-Konto.")
    run_id = journal.start_run("live" if cfg.is_live else "paper", args.dry_run)

    llm = make_llm(cfg, journal, run_id)
    print(f"KI-Backend: {'Claude Code / Abo' if cfg.llm.backend == 'abo' else 'Claude API'}")
    try:
        if cfg.strategy == "fund":
            from hedgefund.fund.data import LiveFundData
            from hedgefund.fund.runner import FundRun

            summary = FundRun(cfg, LiveFundData(cfg), broker, journal, run_id, llm=llm, dry_run=args.dry_run,
                              research=not args.no_research).run()
        else:
            summary = run_once(cfg, market, llm, broker, journal, run_id, dry_run=args.dry_run)
        journal.finish_run(run_id, "ok", summary)
    except Exception as ex:
        journal.finish_run(run_id, f"error: {ex}", {})
        raise
    if cfg.llm.backend == "abo":
        print(f"KI-Aufrufe heute: {journal.llm_calls_today()} / {cfg.llm.max_daily_calls} (über dein Abo)")
    else:
        print(f"KI-Kosten heute: {journal.llm_cost_today():.3f} USD")
    return 0


def cmd_check(args) -> int:
    import anthropic

    cfg, journal, broker, market = _setup(True)
    ok = True
    try:
        p = broker.get_portfolio()
        print(f"[OK] Alpaca {'LIVE' if cfg.is_live else 'Paper'}: Equity {p.equity:,.2f} USD, "
              f"Markt {'offen' if broker.is_market_open() else 'geschlossen'}")
        bars = market.daily_bars([cfg.benchmark], days=30)
        print(f"[OK] Kursdaten: {len(bars.get(cfg.benchmark, []))} Tageskerzen {cfg.benchmark}")
    except Exception as ex:
        ok = False
        print(f"[FEHLER] Alpaca: {ex}")
    from pydantic import BaseModel

    class Ping(BaseModel):
        ok: bool
        model_name: str

    try:
        if cfg.llm.backend == "abo":
            llm = make_llm(cfg, Journal(":memory:"), None)
            for label, model in (("Analysten", cfg.llm.analyst_model), ("Portfolio-Manager", cfg.llm.manager_model)):
                r = llm.structured("check", model, "low", "Antworte im verlangten Format.",
                                   "Setze ok=true und nenne in model_name dein Modell.", Ping)
                print(f"[OK] Claude Code / Abo, {label}-Modell {model}: antwortet ({r.model_name})")
        else:
            r = anthropic.Anthropic().messages.create(
                model=cfg.llm.analyst_model, max_tokens=50, output_config={"effort": "low"},
                messages=[{"role": "user", "content": "Antworte nur mit OK."}])
            print(f"[OK] Claude API ({r.model}) antwortet")
    except Exception as ex:
        ok = False
        print(f"[FEHLER] Claude ({cfg.llm.backend}): {ex}")
    return 0 if ok else 1


def cmd_status(args) -> int:
    cfg = load_config()
    journal = Journal(cfg.journal_file)
    from hedgefund.broker import AlpacaBroker

    p = AlpacaBroker(live=cfg.is_live).get_portfolio()
    print(f"Equity {p.equity:,.2f} USD | Cash {p.cash:,.2f} | investiert {p.gross_exposure / p.equity * 100:.0f} %")
    for pos in sorted(p.positions.values(), key=lambda x: -x.market_value):
        print(f"  {pos.symbol:6} {pos.qty:>6g} Stk  Einstieg {pos.avg_entry_price:>9.2f}  "
              f"aktuell {pos.current_price:>9.2f}  {pos.pnl_pct * 100:+6.1f} %")
    if cfg.strategy == "fund":
        core = set(journal.get_state("core", []))
        themes = dict(journal.get_state("themes", []))
        print(f"Fonds: letzter Umbau {journal.get_state('last_full', '-')}, Trend {journal.get_state('regime', '-')}"
              f" | Kern {len(core & set(p.positions))}/{len(core)} gehalten, Themen {', '.join(themes) or '-'}")
        print("\nLetzte Research-Memos:")
        for r in journal.query("SELECT ts, symbol, red_flag, veto, summary FROM research ORDER BY id DESC LIMIT 8"):
            print(f"  {r['ts'][:10]} {r['symbol']:6} {'VETO ' if r['veto'] else ''}{r['red_flag']:12} {r['summary'][:80]}")
        return 0
    print("\nLetzte Entscheidungen:")
    for r in journal.query("SELECT ts, symbol, action, confidence, thesis FROM decisions ORDER BY id DESC LIMIT 10"):
        print(f"  {r['ts'][:16]} {r['symbol']:6} {r['action']:4} {r['confidence']:.2f}  {r['thesis'][:90]}")
    return 0


def cmd_report(args) -> int:
    from hedgefund.report import build_report

    cfg = load_config()
    journal = Journal(cfg.journal_file)
    from hedgefund.data.market import AlpacaMarketData

    print(build_report(cfg, journal, AlpacaMarketData()))
    return 0


def cmd_seed(args) -> int:
    from pathlib import Path

    from hedgefund.fund.data import DATA
    from hedgefund.fund.sec_data import SecStore

    n = SecStore(DATA / "sec").seed_from_backtest(Path(args.path))
    print(f"{n} Unternehmen aus dem Backtest-Cache übernommen.")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="hedgefund", description="Faktorfonds mit KI-Research (Paper-Trading)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="einen Handelslauf ausführen")
    r.add_argument("--dry-run", action="store_true", help="alles ausführen, aber keine Orders senden")
    r.add_argument("--no-research", action="store_true", help="Fonds ohne KI-Research-Memos")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("seed-sec", help="SEC-Cache aus dem Backtest-Projekt übernehmen")
    s.add_argument("path", help="Ordner von point-in-time-fcf-backtest")
    s.set_defaults(func=cmd_seed)
    sub.add_parser("check", help="Verbindungen testen").set_defaults(func=cmd_check)
    sub.add_parser("status", help="Depot und letzte Entscheidungen").set_defaults(func=cmd_status)
    sub.add_parser("report", help="Auswertung vs. Benchmark").set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
