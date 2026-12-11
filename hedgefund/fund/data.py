"""Echte Datenquellen für den Fonds: SEC (Fundamentaldaten), Alpaca (Kurse, News), S&P-500-Liste."""
from __future__ import annotations

from hedgefund.config import ROOT
from hedgefund.fund.prices import AlpacaPrices
from hedgefund.fund.sec_data import SecStore
from hedgefund.fund.signals import build_signals
from hedgefund.fund.universe import current_members

DATA = ROOT / "data"


class LiveFundData:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        self.store = SecStore(DATA / "sec", log=log)
        self.prices = AlpacaPrices()
        self._market = None

    @property
    def market(self):
        if self._market is None:
            from hedgefund.data.market import AlpacaMarketData

            self._market = AlpacaMarketData()
        return self._market

    def members(self) -> list[str]:
        return current_members(DATA / "sp500_ticker_start_end.csv", log=self.log)

    def signals(self, extra: list[str]):
        fc = self.cfg.fund
        members = self.members()
        self.log(f"Universum: {len(members)} aktuelle S&P-500-Mitglieder + {len(extra)} Themen-Aktien")
        return build_signals(members, extra, self.store, self.prices, fc.data_max_age_days,
                             fc.risk.min_price, fc.core.exclude_financials, self.log)

    def monthly_closes(self, symbol: str):
        s = self.prices.closes([symbol], 500)[symbol].dropna()
        return s.groupby([s.index.year, s.index.month]).last()

    def last_prices(self, symbols: list[str]) -> dict[str, float]:
        c = self.prices.closes(symbols, 10)
        return {k: float(v) for k, v in c.ffill().iloc[-1].items()} if not c.empty else {}

    def news(self, symbol: str) -> list:
        return self.market.news([symbol], lookback_hours=24 * 30, limit=50).get(symbol, [])

    def names(self, ticker_to_cik: dict[str, int]) -> dict[str, str]:
        n = self.store.names(list(ticker_to_cik.values()))
        return {t: n.get(c, "") for t, c in ticker_to_cik.items()}
