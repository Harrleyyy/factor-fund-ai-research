"""Regeln des Fonds: H2-Kern (wie Backtest), Trend, Themen, Gewichte, Orders."""
import numpy as np
import pandas as pd

from hedgefund.fund.h2 import (H2Params, build_portfolio, latest_known, score, score_against, sector_group,
                               shares_now_and_prev, ttm)
from hedgefund.fund.portfolio import plan_orders, scale_buys, select_themes, target_weights, trend_regime
from hedgefund.fund.prices import PriceHistory
from hedgefund.fund.runner import rebalance_due
from hedgefund.models import PortfolioState, Position

T = pd.Timestamp


def rec(rows):
    df = pd.DataFrame(rows, columns=["start", "end", "val", "filed"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


# ---------------------------------------------------------------- H2 (Tests aus dem Backtest-Projekt)
def test_ttm_from_10q_year_to_date():
    r = rec([("2020-01-01", "2020-12-31", 100, "2021-02-15"), ("2020-01-01", "2020-06-30", 40, "2021-08-01"),
             ("2021-01-01", "2021-06-30", 60, "2021-08-01"), ("2021-04-01", "2021-06-30", 35, "2021-08-01")])
    val, end, _ = ttm(r)
    assert val == 100 + 60 - 40 and end == T("2021-06-30")


def test_ttm_falls_back_to_annual_without_prior_ytd():
    r = rec([("2020-01-01", "2020-12-31", 100, "2021-02-15"), ("2021-01-01", "2021-03-31", 30, "2021-05-01")])
    assert ttm(r)[0] == 100


def test_latest_known_ignores_future_filings():
    facts = pd.DataFrame({"cik": [1, 1, 1], "concept": ["ocf"] * 3,
                          "tag": ["NetCashProvidedByUsedInOperatingActivities"] * 3,
                          "start": pd.to_datetime(["2020-01-01"] * 3), "end": pd.to_datetime(["2020-12-31"] * 3),
                          "val": [100.0, 90.0, 80.0],
                          "filed": pd.to_datetime(["2021-02-15", "2022-02-15", "2023-02-15"]), "form": ["10-K"] * 3})
    assert latest_known(facts, T("2022-06-30"))["val"].tolist() == [90.0]


def test_shares_same_period_prior_year():
    r = rec([("2021-04-01", "2021-06-30", 110, "2021-08-01"), ("2021-01-01", "2021-06-30", 108, "2021-08-01"),
             ("2020-04-01", "2020-06-30", 100, "2021-08-01")])
    now, prev, _, _ = shares_now_and_prev(r)
    assert (now, prev) == (110, 100)


def test_sector_groups():
    assert sector_group(3674) == "Technology hardware"
    assert sector_group(7372) == "Software & services"
    assert sector_group(None) == "Other"


def _sig_frame():
    return pd.DataFrame({"fcf_yield": [0.1, 0.05, 0.02], "ebit_ev": [np.nan, 0.1, 0.05],
                         "gross_profitability": [0.5, np.nan, 0.1], "net_issuance": [0.01, np.nan, 0.0],
                         "mom_12_1": [0.2, 0.1, -0.1]}, index=["A", "B", "C"])


def test_score_excludes_stock_missing_a_whole_theme():
    sc = score(_sig_frame(), ["value", "quality", "momentum"])
    assert pd.isna(sc["B"]) and sc["A"] > sc["C"]


def test_score_against_matches_rank_for_universe_member():
    s = _sig_frame().drop(index="B")
    themes = ["value", "quality", "momentum"]
    inside = score(s, themes)
    outside = score_against(s, s, themes)
    assert np.allclose(inside.values, outside.values)


def test_buffer_keeps_held_stock_and_blocked_is_skipped():
    tickers = [f"T{i:03d}" for i in range(200)]
    scores = pd.Series(np.linspace(1, 0, 200), index=tickers)
    sectors = {t: f"S{i % 10}" for i, t in enumerate(tickers)}
    p = H2Params(top_n=4, buffer_n=8, sector_cap_share=1.0)
    port = build_portfolio(scores, sectors, held=["T006", "T150"], p=p, blocked={"T000"})
    assert "T006" in port and "T150" not in port and "T000" not in port and len(port) == 4


def test_sector_cap_limits_new_additions():
    tickers = [f"T{i}" for i in range(20)]
    scores = pd.Series(np.linspace(1, 0, 20), index=tickers)
    sectors = {t: ("Tech" if i < 10 else f"S{i % 5}") for i, t in enumerate(tickers)}
    port = build_portfolio(scores, sectors, held=[], p=H2Params(top_n=8, buffer_n=16, sector_cap_share=0.25))
    assert sum(sectors[t] == "Tech" for t in port) == 2 and len(port) == 8


def test_split_factor_from_raw_and_split_adjusted_prices():
    idx = pd.date_range("2025-01-01", periods=6, freq="D")
    raw = pd.DataFrame({"X": [200, 200, 200, 100, 100, 100.0]}, index=idx)      # 2:1-Split am 4. Tag
    split = pd.DataFrame({"X": [100, 100, 100, 100, 100, 100.0]}, index=idx)
    h = PriceHistory(raw=raw, split=split, adj=split)
    assert h.split_factor("X", idx[1], idx[5]) == 2.0
    assert h.split_factor("X", idx[4], idx[5]) == 1.0
    assert h.split_factor("Y", idx[1], idx[5]) == 1.0


# ---------------------------------------------------------------- Trend, Themen, Gewichte, Orders
def _monthly(values, start=(2026, 1)):
    y, m = start
    idx = []
    for _ in values:
        idx.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return pd.Series(values, index=pd.MultiIndex.from_tuples(idx))


def test_trend_regime_uses_completed_months_only():
    up = _monthly([100 + i for i in range(11)] + [50])           # laufender Monat bricht ein
    assert trend_regime(up, 10, T("2026-12-05")) == "on"
    down = _monthly([110 - i for i in range(11)] + [200])
    assert trend_regime(down, 10, T("2026-12-05")) == "off"
    assert trend_regime(_monthly([1, 2, 3]), 10, T("2026-12-05")) is None


def test_select_themes_gate_caps_and_exclusions():
    sig = pd.DataFrame({"score": [0.9, 0.8, 0.7, 0.6, 0.3, 0.95],
                        "score_pct": [0.95, 0.9, 0.8, 0.7, 0.2, 0.99]},
                       index=["A", "B", "C", "D", "E", "K"])
    lists = {"T1": ["A", "B", "C", "K"], "T2": ["D", "E"]}
    picks = select_themes(lists, sig, exclude={"K"}, blocked={"A"}, max_per_theme=2, max_stocks=4, min_score_pct=0.5)
    assert picks == [("B", "T1"), ("C", "T1"), ("D", "T2")]   # K im Kern, A blockiert, E unter dem Tor


def test_target_weights_sum_to_one_and_unused_theme_goes_to_trend():
    tg = target_weights(["A", "B"], [("C", "T1")], "SGOV", 0.7, 0.2, 0.1, 4, 0.06)
    assert abs(sum(tg.weights.values()) - 1) < 1e-9
    assert tg.weights["A"] == 0.06                    # 35 % gedeckelt auf 6 %
    assert tg.weights["C"] == 0.025
    assert abs(tg.weights["SGOV"] - (1 - 0.12 - 0.025)) < 1e-9


def test_plan_orders_and_scale_buys():
    p = PortfolioState(equity=10_000, cash=2_000, positions={
        "OLD": Position("OLD", 10, 50, 100),          # nicht mehr im Ziel -> komplett verkaufen
        "A": Position("A", 40, 100, 100),             # 4.000 USD, Ziel 30 % = 2.970 -> kürzen
        "B": Position("B", 19.5, 100, 100)})          # 1.950 USD, Ziel 20 % = 1.980 -> Abweichung zu klein
    sells, buys = plan_orders({"A": 0.3, "B": 0.2, "C": 0.5}, p, {"C": 50.0}, 100, 0.01, "Test")
    assert {o.symbol for o in sells} == {"OLD", "A"}
    a = next(o for o in sells if o.symbol == "A")
    assert abs(a.qty - 10.3) < 1e-9
    assert [b.symbol for b in buys] == ["C"] and abs(buys[0].notional - 4_950) < 1e-9
    scaled = scale_buys(buys, 2_000, 100)
    assert abs(scaled[0].notional - 2_000) < 1e-9


def test_rebalance_due_april_and_october():
    m = [4, 10]
    assert rebalance_due(None, T("2026-12-11"), m)
    assert not rebalance_due("2026-12-11", T("2027-03-31"), m)
    assert rebalance_due("2026-12-11", T("2027-04-02"), m)          # 1. April Feiertag -> nächster Lauf
    assert not rebalance_due("2027-04-02", T("2027-09-30"), m)
    assert rebalance_due("2027-04-02", T("2027-10-01"), m)
    assert not rebalance_due("2027-10-01", T("2028-02-15"), m)
    assert rebalance_due("2026-09-15", T("2027-01-10"), m)          # Oktober-Termin verpasst -> nachholen
