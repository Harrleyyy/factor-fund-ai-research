"""SEC-EDGAR-Fundamentaldaten mit Einreichungsdatum (point-in-time).

Übernommen aus point-in-time-fcf-backtest/src/pitbt/sec.py (H2-Teil), damit der Live-Fonds dieselben
Zahlen und dieselben Datenkorrekturen nutzt wie der Backtest.

Cache: data/sec/facts/<cik>.parquet und data/sec/info/<cik>.json. Eine Datei wird neu geladen, wenn
sie älter als `max_age_days` ist. Die SEC verlangt einen User-Agent mit Kontakt (SEC_USER_AGENT in .env).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# Erstes verfügbares Tag gewinnt (wie im Backtest)
CONCEPTS: dict[str, list[str]] = {
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtLongtermAndShorttermCombinedAmount"],
    "short_debt": ["ShortTermBorrowings", "CommercialPaper"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "ebit": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "assets": ["Assets"],
}
FLOW_CONCEPTS = {"ocf", "capex", "sbc", "shares", "revenue", "ebit", "gross_profit", "cogs"}
TAG_TO_CONCEPT = {tag: c for c, tags in CONCEPTS.items() for tag in tags}
TAG_PRIORITY = {tag: i for tags in CONCEPTS.values() for i, tag in enumerate(tags)}
FACT_COLUMNS = ["cik", "concept", "tag", "start", "end", "val", "filed", "form"]


def norm(ticker: str) -> str:
    """BRK.B / BRK-B -> BRK-B (Schreibweise der SEC)."""
    return ticker.upper().strip().replace(".", "-")


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError("SEC_USER_AGENT fehlt in .env (Format: 'Name kontakt@beispiel.de'). "
                           "Die SEC verlangt einen Kontakt im User-Agent.")
    return ua


class SecClient:
    """Hält das SEC-Limit von 10 Anfragen pro Sekunde ein."""

    def __init__(self, min_interval: float = 0.125):
        import requests

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self._last = 0.0

    def get_json(self, url: str, retries: int = 4) -> dict | None:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self.session.get(url, timeout=60)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"SEC-Anfrage mehrfach fehlgeschlagen: {url}")


def extract_facts(companyfacts: dict) -> pd.DataFrame:
    """Relevante us-gaap-Fakten aus 10-K und 10-Q, alle Laufzeiten (Quartal, year-to-date, Jahr)."""
    cik = int(companyfacts["cik"])
    usgaap = companyfacts.get("facts", {}).get("us-gaap", {})
    rows = []
    for tag, concept in TAG_TO_CONCEPT.items():
        node = usgaap.get(tag)
        if not node:
            continue
        unit = "shares" if concept == "shares" else "USD"
        for f in node.get("units", {}).get(unit, []):
            form = f.get("form", "")
            if not (form.startswith("10-K") or form.startswith("10-Q")):
                continue
            rows.append((cik, concept, tag, f.get("start"), f["end"], float(f["val"]), f["filed"], form))
    df = pd.DataFrame(rows, columns=FACT_COLUMNS)
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    is_flow = df["concept"].isin(FLOW_CONCEPTS)
    keep = (is_flow & df["start"].notna()) | (~is_flow & df["start"].isna())
    return df[keep].drop_duplicates(["concept", "tag", "start", "end", "filed", "val"]).reset_index(drop=True)


def normalize_share_scale(facts: pd.DataFrame) -> pd.DataFrame:
    """Aktienzahlen, die in Tausend/Millionen statt Stück gemeldet wurden, reparieren (wie Backtest).
    Nur Abweichungen ab ~300x vom Median des Unternehmens, damit echte Splits (NVDA 40:1) nicht greifen."""
    f = facts.copy()
    m = (f["concept"] == "shares") & (f["val"] > 0)
    logv = np.log10(f.loc[m, "val"])
    med = logv.groupby(f.loc[m, "cik"]).transform("median")
    diff = med - logv
    k = np.where(diff.abs() > 2.5, np.round(diff / 3), 0.0)
    f.loc[m, "val"] = f.loc[m, "val"] * (1000.0 ** k)
    return f


def fix_share_scale_with_price(shares: pd.Series, price: pd.Series, floor: float = 2e8) -> pd.Series:
    """Börsenwert unter ~200 Mio. USD ist für ein S&P-500-Mitglied unplausibel -> Aktienzahl x1000."""
    s = shares.astype(float).copy()
    for _ in range(2):
        low = (s * price < floor) & (s > 0)
        s[low] = s[low] * 1000
    return s


class SecStore:
    def __init__(self, folder: Path, client: SecClient | None = None, log=print):
        self.folder = Path(folder)
        (self.folder / "facts").mkdir(parents=True, exist_ok=True)
        (self.folder / "info").mkdir(parents=True, exist_ok=True)
        self._client = client
        self.log = log

    @property
    def client(self) -> SecClient:
        if self._client is None:
            self._client = SecClient()
        return self._client

    @staticmethod
    def _age_days(p: Path) -> float:
        return (time.time() - p.stat().st_mtime) / 86400 if p.exists() else float("inf")

    def ticker_map(self, max_age_days: float = 7) -> dict[str, int]:
        """Aktueller Ticker -> CIK."""
        p = self.folder / "ticker_map.json"
        if self._age_days(p) > max_age_days:
            try:
                data = self.client.get_json(TICKER_MAP_URL) or {}
                m = {norm(v["ticker"]): int(v["cik_str"]) for v in data.values()}
                p.write_text(json.dumps(m), encoding="utf-8")
            except Exception as ex:  # alter Cache ist besser als Abbruch
                if not p.exists():
                    raise
                self.log(f"  [Warnung] SEC-Tickerliste nicht aktualisiert ({ex}), nutze Cache")
        return json.loads(p.read_text(encoding="utf-8"))

    def facts(self, ciks: list[int], max_age_days: float) -> pd.DataFrame:
        frames, fetched = [], 0
        for cik in sorted(set(ciks)):
            p = self.folder / "facts" / f"{cik}.parquet"
            if self._age_days(p) > max_age_days:
                try:
                    raw = self.client.get_json(FACTS_URL.format(cik=cik))
                    df = extract_facts(raw) if raw else extract_facts({"cik": cik, "facts": {}})
                    df.to_parquet(p, index=False)
                    fetched += 1
                    if fetched % 50 == 0:
                        self.log(f"  SEC: {fetched} Unternehmen neu geladen ...")
                except Exception as ex:
                    if not p.exists():
                        self.log(f"  [Warnung] SEC-Daten für CIK {cik} fehlen ({ex})")
                        continue
            if p.exists():
                frames.append(pd.read_parquet(p))
        if fetched:
            self.log(f"  SEC: {fetched} Unternehmen neu geladen")
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame(columns=FACT_COLUMNS)
        return normalize_share_scale(pd.concat(frames, ignore_index=True))

    def sic(self, ciks: list[int]) -> dict[int, float]:
        """Branchencode (SIC) je CIK; ändert sich selten, daher 365 Tage Cache."""
        out = {}
        for cik in sorted(set(ciks)):
            p = self.folder / "info" / f"{cik}.json"
            if self._age_days(p) > 365:
                try:
                    sub = self.client.get_json(SUBMISSIONS_URL.format(cik=cik)) or {}
                    p.write_text(json.dumps({"cik": cik, "name": sub.get("name"), "sic": sub.get("sic")}),
                                 encoding="utf-8")
                except Exception as ex:
                    if not p.exists():
                        self.log(f"  [Warnung] SIC für CIK {cik} fehlt ({ex})")
                        continue
            info = json.loads(p.read_text(encoding="utf-8"))
            out[cik] = pd.to_numeric(info.get("sic"), errors="coerce")
        return out

    def names(self, ciks: list[int]) -> dict[int, str]:
        out = {}
        for cik in ciks:
            p = self.folder / "info" / f"{cik}.json"
            if p.exists():
                out[cik] = json.loads(p.read_text(encoding="utf-8")).get("name") or ""
        return out

    def seed_from_backtest(self, backtest_root: Path) -> int:
        """Einmalig den Cache des Backtest-Projekts übernehmen (Änderungsdatum bleibt erhalten)."""
        n = 0
        src = Path(backtest_root) / "data" / "raw"
        for f in (src / "sec_h2").glob("*.parquet"):
            dst = self.folder / "facts" / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
                n += 1
        for f in (src / "sec").glob("*_info.json"):
            dst = self.folder / "info" / f.name.replace("_info", "")
            if not dst.exists():
                shutil.copy2(f, dst)
        return n
