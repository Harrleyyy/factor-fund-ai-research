from conftest import FakeLLM, FakeMarket, make_bars, news_item

from hedgefund.broker import SimBroker
from hedgefund.config import Config, EventFilterConfig
from hedgefund.data.event_filter import select_candidates
from hedgefund.data.indicators import compute_features
from hedgefund.journal import Journal
from hedgefund.pipeline import run_once
from hedgefund.report import decision_quality, max_drawdown


def cfg(**kw):
    return Config(universe=["AAA", "BBB", "CCC"], **kw)


def test_features_complete():
    f = compute_features(make_bars())
    for k in ("price", "ret_1d_pct", "ret_20d_pct", "rsi_14", "dist_sma50_pct", "dist_sma200_pct",
              "atr_14_pct", "volume_ratio_20d", "dist_52w_high_pct"):
        assert k in f
    assert 0 <= f["rsi_14"] <= 100


def test_event_filter_only_picks_symbols_with_events():
    feats = {"QUIET": compute_features(make_bars(seed=1)),
             "MOVE": compute_features(make_bars(last_move=0.06, seed=2)),
             "VOL": compute_features(make_bars(last_vol_mult=3, seed=3)),
             "NEWS": compute_features(make_bars(seed=4))}
    snaps = select_candidates(feats, {"NEWS": [news_item()]}, set(), EventFilterConfig())
    assert {s.symbol for s in snaps} == {"MOVE", "VOL", "NEWS"}


def test_held_positions_always_reviewed():
    feats = {f"S{i}": compute_features(make_bars(last_move=0.05, seed=i)) for i in range(12)}
    feats["HELD"] = compute_features(make_bars(seed=99))
    snaps = select_candidates(feats, {}, {"HELD"}, EventFilterConfig(max_symbols_per_run=3))
    assert snaps[0].symbol == "HELD" and len(snaps) == 3


def test_full_run_buys_and_journals():
    market = FakeMarket({"AAA": make_bars(seed=1), "BBB": make_bars(seed=2), "CCC": make_bars(seed=3)},
                        {"AAA": [news_item()], "BBB": [news_item("Analyst wiederholt Kursziel")]})
    llm, broker, journal = FakeLLM(bullish={"AAA"}), SimBroker(cash=100_000), Journal(":memory:")
    run_id = journal.start_run("paper", False)
    summary = run_once(cfg(), market, llm, broker, journal, run_id, log=lambda s: None)

    assert summary["analyzed"] == ["AAA", "BBB"] or set(summary["analyzed"]) == {"AAA", "BBB"}
    assert "CCC" not in summary["analyzed"]                      # kein Ereignis -> keine KI-Kosten
    assert [o["symbol"] for o in summary["orders"]] == ["AAA"]
    assert "AAA" in broker.positions
    assert journal.query("SELECT COUNT(*) n FROM signals")[0]["n"] == 4
    assert journal.query("SELECT COUNT(*) n FROM decisions")[0]["n"] == 2
    assert journal.trades_today() == 1


def test_dry_run_sends_nothing():
    market = FakeMarket({"AAA": make_bars(seed=1)}, {"AAA": [news_item()]})
    broker, journal = SimBroker(), Journal(":memory:")
    run_once(cfg(), market, FakeLLM(bullish={"AAA"}), broker, journal, journal.start_run("paper", True),
             dry_run=True, log=lambda s: None)
    assert broker.positions == {}
    assert journal.query("SELECT status FROM orders")[0]["status"] == "dry_run"


def test_sell_decision_closes_position():
    bars = make_bars(seed=1)
    price = float(bars["close"].iloc[-1])
    broker = SimBroker(cash=90_000)
    from hedgefund.models import Position
    broker.positions["AAA"] = Position("AAA", 10, price, price)
    journal = Journal(":memory:")
    run_once(cfg(), FakeMarket({"AAA": bars}), FakeLLM(sell={"AAA"}), broker, journal,
             journal.start_run("paper", False), log=lambda s: None)
    assert "AAA" not in broker.positions


def test_budget_stop():
    from hedgefund.agents.llm import BudgetExceeded

    class BrokeLLM(FakeLLM):
        def structured(self, *a, **k):
            raise BudgetExceeded("leer")

    market = FakeMarket({"AAA": make_bars(seed=1)}, {"AAA": [news_item()]})
    journal = Journal(":memory:")
    s = run_once(cfg(), market, BrokeLLM(), SimBroker(), journal, journal.start_run("paper", False),
                 log=lambda s: None)
    assert s["orders"] == [] and s["errors"]


def test_report_helpers():
    assert abs(max_drawdown([100, 120, 90, 130]) - 0.25) < 1e-9
    bars = make_bars(n=60, drift=0.01, seed=5)
    bench = make_bars(n=60, drift=0.0, seed=6)
    day = bars.index[10].date().isoformat()
    n, hits, avg = decision_quality([{"ts": day + "T15:00:00", "symbol": "AAA", "action": "BUY"}],
                                    {"AAA": bars}, bench, 20)
    assert n == 1 and hits == 1 and avg > 0
