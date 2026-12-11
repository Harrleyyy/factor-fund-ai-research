"""Kurshistorie für viele Aktien über Alpaca (IEX-Feed, kostenlos).

Drei Sichten, wie im Backtest:
* raw   – gehandelte Kurse (für den Börsenwert)
* split – nur splitbereinigt (zusammen mit raw ergibt das die Split-Faktoren)
* adj   – split- und dividendenbereinigt (für das 12-1-Momentum, Total Return)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


@dataclass
class PriceHistory:
    raw: pd.DataFrame    # Index Datum, Spalten Symbole
    split: pd.DataFrame
    adj: pd.DataFrame

    @property
    def last_date(self) -> pd.Timestamp:
        return self.raw.index.max()

    def last_price(self) -> pd.Series:
        """Letzter gehandelter Kurs (höchstens 7 Tage alt)."""
        window = self.raw.loc[self.last_date - pd.Timedelta(days=7):]
        return window.ffill().iloc[-1]

    def mom_12_1(self) -> pd.Series:
        """Rendite von 252 bis 21 Handelstage vor dem letzten Tag (wie Backtest)."""
        adj = self.adj.ffill(limit=5)  # einzelne fehlende IEX-Tage überbrücken
        pos = len(adj) - 1
        if pos < 252:
            return pd.Series(np.nan, index=adj.columns)
        return adj.iloc[pos - 21] / adj.iloc[pos - 252] - 1

    def split_factor(self, ticker: str, after, until) -> float:
        """Produkt der Splits mit after < Datum <= until (bringt alte Aktienzahlen auf heute)."""
        if ticker not in self.raw.columns or pd.isna(after):
            return 1.0
        ratio = (self.raw[ticker] / self.split[ticker]).dropna()
        if ratio.empty:
            return 1.0
        a = ratio.loc[:pd.Timestamp(after)]
        u = ratio.loc[:pd.Timestamp(until)]
        ra = a.iloc[-1] if len(a) else ratio.iloc[0]
        ru = u.iloc[-1] if len(u) else ratio.iloc[0]
        f = ra / ru
        return float(f) if np.isfinite(f) and f > 0 else 1.0

    def monthly_closes(self, symbol: str) -> pd.Series:
        s = self.adj[symbol].dropna()
        return s.groupby([s.index.year, s.index.month]).last()


def _wide(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    w = df["close"].unstack(level=0)
    w.index = pd.to_datetime(w.index).tz_localize(None).normalize()
    return w.sort_index()


class AlpacaPrices:
    def __init__(self):
        from alpaca.data.historical import StockHistoricalDataClient

        self.client = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])

    def _closes(self, symbols: list[str], days: int, adjustment: str) -> pd.DataFrame:
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        parts = []
        start = datetime.now(timezone.utc) - timedelta(days=days)
        for i in range(0, len(symbols), 100):
            req = StockBarsRequest(symbol_or_symbols=symbols[i:i + 100], timeframe=TimeFrame.Day, start=start,
                                   feed=DataFeed.IEX, adjustment=adjustment)
            parts.append(_wide(self.client.get_stock_bars(req).df))
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts, axis=1).sort_index() if parts else pd.DataFrame()

    def history(self, symbols: list[str], days: int = 1100) -> PriceHistory:
        raw = self._closes(symbols, days, "raw")
        split = self._closes(symbols, days, "split")
        adj = self._closes(symbols, 420, "all")
        return PriceHistory(raw=raw, split=split.reindex(raw.index), adj=adj)

    def closes(self, symbols: list[str], days: int) -> pd.DataFrame:
        return self._closes(symbols, days, "all")
