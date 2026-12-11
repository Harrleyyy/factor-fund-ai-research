from hedgefund.models import Decision, DecisionOutput, PortfolioState, Position
from hedgefund.risk import RiskEngine


def dec(sym, action="BUY", conf=0.8, weight=5.0):
    return Decision(sym, DecisionOutput(action=action, confidence=conf, target_weight_pct=weight, thesis="t",
                                        bear_case="b", exit_condition="e", horizon_days=10), [])


def pf(equity=100_000, cash=100_000, positions=None):
    return PortfolioState(equity, cash, positions or {})


def test_buy_is_capped_at_max_position(risk_cfg):
    res = RiskEngine(risk_cfg).evaluate([dec("AAA", weight=50)], pf(), {"AAA": 100.0})
    assert len(res.approved) == 1
    assert res.approved[0].qty == 50  # 5 % von 100k / 100 USD


def test_low_confidence_rejected(risk_cfg):
    res = RiskEngine(risk_cfg).evaluate([dec("AAA", conf=0.5)], pf(), {"AAA": 100.0})
    assert not res.approved and "Konfidenz" in res.rejected[0][1]


def test_gross_exposure_limit(risk_cfg):
    held = {f"H{i}": Position(f"H{i}", 100, 100, 100) for i in range(6)}  # 60k investiert = Limit
    res = RiskEngine(risk_cfg).evaluate([dec("AAA")], pf(cash=40_000, positions=held), {"AAA": 100.0})
    assert not res.approved


def test_drawdown_kill_switch_blocks_buys_but_allows_sells(risk_cfg):
    held = {"BBB": Position("BBB", 10, 100, 100)}
    p = pf(equity=80_000, cash=79_000, positions=held)
    res = RiskEngine(risk_cfg).evaluate([dec("AAA"), dec("BBB", action="SELL")], p,
                                        {"AAA": 100.0, "BBB": 100.0}, peak_equity=100_000)
    assert res.halted_buys and "NOT-AUS" in res.halt_reason
    assert [o.symbol for o in res.approved] == ["BBB"]


def test_daily_loss_blocks_buys(risk_cfg):
    res = RiskEngine(risk_cfg).evaluate([dec("AAA")], pf(equity=97_000, cash=97_000), {"AAA": 100.0},
                                        day_start_equity=100_000)
    assert not res.approved and res.halted_buys


def test_no_short_selling(risk_cfg):
    res = RiskEngine(risk_cfg).evaluate([dec("AAA", action="SELL")], pf(), {"AAA": 100.0})
    assert not res.approved


def test_penny_stock_rejected(risk_cfg):
    res = RiskEngine(risk_cfg).evaluate([dec("AAA")], pf(), {"AAA": 2.0})
    assert not res.approved


def test_max_trades_per_day(risk_cfg):
    decisions = [dec(f"S{i}", weight=1) for i in range(10)]
    res = RiskEngine(risk_cfg).evaluate(decisions, pf(), {f"S{i}": 50.0 for i in range(10)})
    assert len(res.approved) == risk_cfg.max_trades_per_day


def test_stop_loss_and_take_profit(risk_cfg):
    p = pf(positions={"L": Position("L", 10, 100, 90), "W": Position("W", 10, 100, 125),
                      "N": Position("N", 10, 100, 101)})
    exits = {o.symbol: o.reason for o in RiskEngine(risk_cfg).check_exits(p)}
    assert set(exits) == {"L", "W"}
    assert "Stop-Loss" in exits["L"] and "Take-Profit" in exits["W"]


def test_topping_up_existing_position(risk_cfg):
    held = {"AAA": Position("AAA", 30, 100, 100)}  # 3 % gehalten
    res = RiskEngine(risk_cfg).evaluate([dec("AAA", weight=5)], pf(cash=97_000, positions=held), {"AAA": 100.0})
    assert res.approved[0].qty == 20
