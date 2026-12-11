import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hedgefund.models import AnalystOutput, DecisionOutput, NewsItem  # noqa: E402


def make_bars(n=260, start=100.0, drift=0.001, last_move=0.0, last_vol_mult=1.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = drift + rng.normal(0, 0.01, n)
    rets[-1] = last_move
    close = start * np.cumprod(1 + rets)
    idx = pd.date_range(end=datetime(2026, 12, 9), periods=n, freq="B")
    vol = np.full(n, 1_000_000.0)
    vol[-1] *= last_vol_mult
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": vol},
                        index=idx)


class FakeMarket:
    def __init__(self, bars: dict, news: dict | None = None):
        self._bars, self._news = bars, news or {}

    def daily_bars(self, symbols, days=400):
        return {s: self._bars[s] for s in symbols if s in self._bars}

    def news(self, symbols, lookback_hours=24):
        return {s: self._news.get(s, []) for s in symbols}


class FakeLLM:
    """Antwortet deterministisch: bullish für Symbole in `bullish`, sonst neutral."""

    def __init__(self, bullish=(), sell=()):
        self.bullish, self.sell, self.calls = set(bullish), set(sell), []

    def structured(self, agent, model, effort, system, user, output_type):
        self.calls.append(agent)
        sym = user.split("Aktie: ")[1].split()[0].rstrip(",")
        if output_type is AnalystOutput:
            sig = "bullish" if sym in self.bullish else "neutral"
            return AnalystOutput(signal=sig, confidence=0.8, horizon_days=10, key_points=["test"],
                                 is_new_information=True)
        if sym in self.sell:
            return DecisionOutput(action="SELL", confidence=0.8, target_weight_pct=0, thesis="These gebrochen",
                                  bear_case="-", exit_condition="-", horizon_days=10)
        action = "BUY" if sym in self.bullish else "HOLD"
        return DecisionOutput(action=action, confidence=0.8, target_weight_pct=4.0, thesis=f"Test {sym}",
                              bear_case="Risiko", exit_condition="unter SMA50", horizon_days=10)


def news_item(headline="Firma hebt Prognose an") -> NewsItem:
    return NewsItem(headline, "Zusammenfassung", datetime.now(timezone.utc) - timedelta(hours=2), "test")


@pytest.fixture
def risk_cfg():
    from hedgefund.config import RiskConfig
    return RiskConfig()
