"""Baut die Signal-Tabelle: S&P-500-Universum plus Themen-Aktien, mit H2-Kennzahlen und Score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hedgefund.fund import h2
from hedgefund.fund.sec_data import norm


def build_signals(members: list[str], extra: list[str], store, prices, max_age_days: int,
                  min_price: float = 5.0, exclude_financials: bool = True, log=print):
    """Gibt (Tabelle je Ticker, PriceHistory) zurück. Spalten u. a.: sector, price, score, score_pct,
    in_universe. score_pct = Anteil der Universums-Scores <= eigener Score."""
    tmap = store.ticker_map()
    tickers = sorted(set(members) | set(extra))
    df = pd.DataFrame({"ticker": tickers})
    df["cik"] = df["ticker"].map(lambda t: tmap.get(norm(t)))
    no_cik = df.loc[df["cik"].isna(), "ticker"].tolist()
    if no_cik:
        log(f"  ohne SEC-Kennung (übersprungen): {', '.join(no_cik[:15])}{' ...' if len(no_cik) > 15 else ''}")
    df = df.dropna(subset=["cik"]).copy()
    df["cik"] = df["cik"].astype(int)
    df["in_universe"] = df["ticker"].isin(set(members))

    sic = store.sic(df["cik"].tolist())
    df["sic"] = df["cik"].map(sic)
    if exclude_financials:
        df = df[~df["sic"].isin(h2.FINANCIAL_SIC)]
    df = df.sort_values(["in_universe", "ticker"], ascending=[False, True]).drop_duplicates("cik")
    df["sector"] = df["sic"].map(h2.sector_group)

    log(f"  Kurse für {len(df)} Aktien laden ...")
    hist = prices.history(df["ticker"].tolist())
    d = hist.last_date
    df["price"] = df["ticker"].map(hist.last_price())
    df["mom_12_1"] = df["ticker"].map(hist.mom_12_1())
    df = df[df["price"] >= min_price]

    log(f"  Fundamentaldaten (SEC) für {len(df)} Unternehmen ...")
    ciks = sorted(df["cik"].unique().tolist())
    parts = []
    for i in range(0, len(ciks), 50):  # in Paketen, damit 1 GB RAM (Raspberry Pi) reicht
        facts = store.facts(ciks[i:i + 50], max_age_days)
        if len(facts):
            parts.append(h2.fundamentals_at(facts, d))
        del facts
    f = pd.concat(parts, ignore_index=True) if parts else h2.fundamentals_at(store.facts([], max_age_days), d)
    df = df.merge(f, on="cik", how="left")
    df = h2.add_signals(df, hist.split_factor, d).set_index("ticker")

    themes = ["value", "quality", "momentum"]
    uni = df[df["in_universe"]]
    df["score"] = np.nan
    df.loc[uni.index, "score"] = h2.score(uni, themes)
    others = df[~df["in_universe"]]
    if len(others):
        df.loc[others.index, "score"] = h2.score_against(uni, others, themes)
    ref = np.sort(df.loc[df["in_universe"], "score"].dropna().to_numpy())
    df["score_pct"] = [np.searchsorted(ref, s, side="right") / len(ref) if pd.notna(s) and len(ref) else np.nan
                       for s in df["score"]]
    df["signal_date"] = d
    log(f"  Signaltag {d.date()}: {int(df['in_universe'].sum())} Universums-Aktien, "
        f"{int(df.loc[df['in_universe'], 'score'].notna().sum())} mit vollständigem Score")
    return df, hist
