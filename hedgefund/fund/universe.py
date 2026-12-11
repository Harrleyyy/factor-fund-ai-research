"""Aktuelle S&P-500-Mitglieder (Quelle wie im Backtest: github.com/fja05680/sp500, MIT-Lizenz)."""
from __future__ import annotations

import time
from io import StringIO
from pathlib import Path

import pandas as pd

SOURCE_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"


def current_members(cache_file: Path, max_age_days: float = 7, log=print) -> list[str]:
    cache_file = Path(cache_file)
    age = (time.time() - cache_file.stat().st_mtime) / 86400 if cache_file.exists() else float("inf")
    if age > max_age_days:
        try:
            import requests

            resp = requests.get(SOURCE_URL, timeout=60)
            resp.raise_for_status()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(resp.text, encoding="utf-8")
        except Exception as ex:
            if not cache_file.exists():
                raise
            log(f"  [Warnung] S&P-500-Liste nicht aktualisiert ({ex}), nutze Cache")
    df = pd.read_csv(StringIO(cache_file.read_text(encoding="utf-8")), parse_dates=["start_date", "end_date"])
    df["ticker"] = df["ticker"].str.strip()
    return sorted(df.loc[df["end_date"].isna(), "ticker"].unique())
