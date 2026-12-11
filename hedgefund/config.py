"""Lädt config.yaml und .env in typisierte Objekte."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent


class EventFilterConfig(BaseModel):
    news_lookback_hours: int = 24
    min_news_count: int = 1
    min_abs_move_pct: float = 3.0
    min_volume_ratio: float = 1.8
    max_symbols_per_run: int = 8


class LLMConfig(BaseModel):
    backend: str = "abo"              # abo = Claude Code mit Pro-Abo | api = Claude API mit Guthaben
    max_daily_calls: int = 40         # Schutz fürs Abo-Nutzungslimit
    analyst_model: str = "claude-opus-5-5"
    analyst_effort: str = "low"
    manager_model: str = "claude-opus-5-5"
    manager_effort: str = "high"
    max_daily_llm_cost_usd: float = 5.0


class RiskConfig(BaseModel):
    max_position_pct: float = 0.05
    max_gross_exposure_pct: float = 0.60
    max_open_positions: int = 10
    min_confidence: float = 0.65
    stop_loss_pct: float = 0.08
    take_profit_pct: float = 0.20
    max_daily_loss_pct: float = 0.02
    max_drawdown_pct: float = 0.15
    allow_short: bool = False
    min_price: float = 5.0
    max_trades_per_day: int = 6


class FundWeights(BaseModel):
    core: float = 0.70
    trend: float = 0.20
    theme: float = 0.10


class FundCore(BaseModel):
    top_n: int = 40
    buffer_n: int = 80
    sector_cap_share: float = 0.25
    rebalance_months: list[int] = [4, 10]   # Umbau ab dem 1. dieser Monate (Backtest-Variante V3)
    exclude_financials: bool = True


class FundTrend(BaseModel):
    risk_on: str = "URTH"
    risk_off: str = "SGOV"
    sma_months: int = 10
    check: str = "monthly"


class FundTheme(BaseModel):
    max_per_theme: int = 2
    max_stocks: int = 4
    min_score_pct: float = 0.5
    lists: dict[str, list[str]] = {}


class FundResearch(BaseModel):
    enabled: bool = True
    model: str = "claude-opus-5-5"
    effort: str = "low"
    max_memos_per_run: int = 60
    veto_on_red_flag: bool = True


class FundRisk(BaseModel):
    max_position_pct: float = 0.06
    min_price: float = 5.0
    min_order_usd: float = 100
    drawdown_alert_pct: float = 0.25
    cash_reserve_pct: float = 0.01      # so viel bleibt bei einem Umbau als Cash liegen
    cash_sweep_pct: float = 0.03        # mehr freies Cash als das -> in die Trend-Schicht


class FundConfig(BaseModel):
    weights: FundWeights = FundWeights()
    core: FundCore = FundCore()
    trend: FundTrend = FundTrend()
    theme: FundTheme = FundTheme()
    research: FundResearch = FundResearch()
    risk: FundRisk = FundRisk()
    benchmarks: list[str] = ["URTH", "SPY", "QUAL"]
    data_max_age_days: int = 60


class Config(BaseModel):
    mode: str = "paper"
    strategy: str = "fund"              # fund = regelbasierter Fonds | news = altes News-Experiment
    fund: FundConfig = FundConfig()
    universe: list[str] = []
    benchmark: str = "SPY"
    event_filter: EventFilterConfig = EventFilterConfig()
    llm: LLMConfig = LLMConfig()
    risk: RiskConfig = RiskConfig()
    paper_cost_bps: float = 15
    journal_path: str = "data/journal.sqlite"

    @property
    def is_live(self) -> bool:
        """Live nur, wenn config UND .env es beide ausdrücklich erlauben."""
        return self.mode == "live" and os.getenv("LIVE_TRADING_CONFIRMED", "").strip().lower() == "yes"

    @property
    def journal_file(self) -> Path:
        p = Path(self.journal_path)
        return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path | None = None) -> Config:
    load_dotenv(ROOT / ".env")
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["universe"] = [s.upper().strip() for s in raw.get("universe", [])]
    lists = (raw.get("fund") or {}).get("theme", {}).get("lists") or {}
    for k, v in lists.items():
        lists[k] = [s.upper().strip() for s in v]
    return Config(**raw)
