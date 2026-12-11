"""Fonds-Ablauf mit Test-Daten und Simulations-Broker: Erstaufbau, Ruhetage, Trend-Wechsel, Veto."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from hedgefund.broker import SimBroker
from hedgefund.config import Config
from hedgefund.fund.research import ResearchOutput, evidence_ok
from hedgefund.fund.runner import FundRun
from hedgefund.journal import Journal
from hedgefund.models import NewsItem

N = 60
TICKERS = [f"S{i:02d}" for i in range(N)]


def make_cfg():
    return Config(**{
        "strategy": "fund",
        "fund": {"core": {"top_n": 8, "buffer_n": 16, "sector_cap_share": 0.5},
                 "theme": {"max_per_theme": 1, "max_stocks": 2, "min_score_pct": 0.5,
                           "lists": {"KI": ["S01", "S20", "TX"], "Strom": ["S30", "S59"]}},
                 "research": {"enabled": True}, "risk": {"max_position_pct": 0.10}},
    })


class FakeData:
    def __init__(self, trend_up=True):
        scores = np.linspace(1, 0.01, N)
        self.sig = pd.DataFrame({
            "in_universe": True, "sector": [f"G{i % 4}" for i in range(N)], "price": 50.0,
            "score": scores, "score_pct": 1 - np.arange(N) / N, "cik": range(N),
            "fcf_yield": 0.05, "mom_12_1": 0.1}, index=TICKERS)
        self.sig.loc["TX"] = {"in_universe": False, "sector": "G0", "price": 20.0, "score": 0.9,
                              "score_pct": 0.9, "cik": 999, "fcf_yield": 0.05, "mom_12_1": 0.1}
        self.trend_up = trend_up
        self.news_by = {}

    def signals(self, extra):
        return self.sig, None

    def monthly_closes(self, symbol):
        vals = [100 + i for i in range(14)] if self.trend_up else [120 - i for i in range(14)]
        idx = pd.period_range("2025-11", periods=14, freq="M")
        return pd.Series(vals, index=pd.MultiIndex.from_tuples([(p.year, p.month) for p in idx]))

    def last_prices(self, symbols):
        return {s: 100.0 for s in symbols}

    def news(self, symbol):
        return self.news_by.get(symbol, [])

    def names(self, m):
        return {t: f"Firma {t}" for t in m}


class FakeResearchLLM:
    def __init__(self, flag_symbol=None, evidence=""):
        self.flag_symbol, self.evidence, self.calls = flag_symbol, evidence, 0

    def structured(self, agent, model, effort, system, user, output_type):
        self.calls += 1
        sym = user.split("Aktie: ")[1].split()[0]
        if sym == self.flag_symbol:
            return ResearchOutput(summary="s", risks=["r"], red_flag="pending_acquisition",
                                  red_flag_evidence=self.evidence)
        return ResearchOutput(summary=f"Memo {sym}", risks=["r"], red_flag="none", red_flag_evidence="")


def run(cfg, data, broker, journal, day, llm=None):
    rid = journal.start_run("paper", False)
    return FundRun(cfg, data, broker, journal, rid, llm=llm, today=day, log=lambda *_: None).run()


def test_first_run_builds_full_portfolio_then_rests():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    broker = SimBroker(cash=100_000, cost_bps=0)
    s = run(cfg, data, broker, j, date(2026, 12, 11), FakeResearchLLM())
    assert s["action"] == "full_rebalance" and s["trend_asset"] == "URTH"
    assert len(s["core"]) == 8 and s["core"][0] == "S00"
    assert [t for t, _ in s["themes"]] == ["TX", "S30"]     # S01 schon im Kern -> TX; Strom: S30
    p = broker.get_portfolio()
    assert set(p.positions) == set(s["core"]) | {"TX", "S30", "URTH"}
    assert p.cash < 0.02 * p.equity and p.cash >= 0                      # investiert, kein Kredit
    assert abs(p.positions["URTH"].market_value / p.equity - 0.2) < 0.01
    assert s["memos"] == 10                                             # 8 Kern + 2 Themen, ETF ohne Memo
    n_orders = len(j.query("SELECT * FROM orders"))
    s2 = run(cfg, data, broker, j, date(2026, 12, 14), FakeResearchLLM())
    assert s2["action"] == "none" and len(j.query("SELECT * FROM orders")) == n_orders


def test_trend_switch_moves_only_the_trend_sleeve():
    cfg, data, j = make_cfg(), FakeData(trend_up=True), Journal(":memory:")
    broker = SimBroker(cash=100_000, cost_bps=0)
    run(cfg, data, broker, j, date(2026, 12, 11))
    before = {k: v.qty for k, v in broker.get_portfolio().positions.items() if k != "URTH"}
    data.trend_up = False
    s = run(cfg, data, broker, j, date(2027, 1, 4))
    p = broker.get_portfolio()
    assert s["action"] == "trend_switch" and "URTH" not in p.positions and "SGOV" in p.positions
    assert {k: v.qty for k, v in p.positions.items() if k != "SGOV"} == before
    s = run(cfg, data, broker, j, date(2027, 1, 5))                     # gleicher Monat: keine neue Prüfung
    assert s["action"] == "none"


def test_rebalance_in_april_and_october():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    broker = SimBroker(cash=100_000, cost_bps=0)
    run(cfg, data, broker, j, date(2026, 12, 11))
    assert run(cfg, data, broker, j, date(2027, 3, 31))["action"] == "none"
    assert run(cfg, data, broker, j, date(2027, 4, 1))["action"] == "full_rebalance"
    assert run(cfg, data, broker, j, date(2027, 4, 2))["action"] == "none"
    assert run(cfg, data, broker, j, date(2027, 9, 30))["action"] == "none"
    assert run(cfg, data, broker, j, date(2027, 10, 1))["action"] == "full_rebalance"


def test_veto_needs_evidence_and_next_stock_moves_up():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    data.news_by["S02"] = [NewsItem("Acme agrees to be acquired by MegaCorp for $50 per share", "Deal closes Q1",
                                    datetime.now(timezone.utc) - timedelta(days=2), "test")]
    broker = SimBroker(cash=100_000, cost_bps=0)
    s = run(cfg, data, broker, j, date(2026, 12, 11),
            FakeResearchLLM("S02", "agrees to be acquired by MegaCorp for $50 per share"))
    assert "S02" not in s["core"] and "S08" in s["core"] and s["vetoes"] == ["S02"]
    assert j.query("SELECT veto FROM research WHERE symbol='S02'")[0]["veto"] == 1


def test_invented_red_flag_without_evidence_does_not_block():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    broker = SimBroker(cash=100_000, cost_bps=0)
    s = run(cfg, data, broker, j, date(2026, 12, 11), FakeResearchLLM("S02", "this quote is not in any news item"))
    assert "S02" in s["core"] and s["vetoes"] == []
    assert not evidence_ok("short", "short text")


def test_existing_non_fund_positions_are_sold_at_first_build():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    broker = SimBroker(cash=90_000, cost_bps=0)
    from hedgefund.models import Position
    broker.positions["NVDA"] = Position("NVDA", 50, 200, 200)
    run(cfg, data, broker, j, date(2026, 12, 11))
    assert "NVDA" not in broker.get_portfolio().positions


def test_market_closed_no_orders():
    cfg, data, j = make_cfg(), FakeData(), Journal(":memory:")
    broker = SimBroker(cash=100_000, market_open=False)
    s = run(cfg, data, broker, j, date(2026, 12, 11))
    assert s["status"] == "market_closed" and not j.query("SELECT * FROM orders")
