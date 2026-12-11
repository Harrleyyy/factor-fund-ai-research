"""Trade-Journal in SQLite: jede Entscheidung mit Begründung, jede Order, Depotstand und KI-Kosten.

Ohne Journal kann man später nicht auswerten, ob das System wirklich etwas kann.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

from hedgefund.models import AnalystSignal, Decision, OrderIntent

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, started_at TEXT, finished_at TEXT, mode TEXT,
    dry_run INTEGER, status TEXT, summary TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, symbol TEXT, agent TEXT,
    signal TEXT, confidence REAL, payload TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, symbol TEXT, action TEXT,
    confidence REAL, target_weight_pct REAL, price REAL, thesis TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, day TEXT, symbol TEXT, side TEXT,
    qty INTEGER, ref_price REAL, reason TEXT, decision_id INTEGER, status TEXT,
    broker_order_id TEXT, sim_cost REAL
);
CREATE TABLE IF NOT EXISTS rejections (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, symbol TEXT, reason TEXT
);
CREATE TABLE IF NOT EXISTS equity (
    id INTEGER PRIMARY KEY, ts TEXT, day TEXT, equity REAL, cash REAL, exposure REAL
);
CREATE TABLE IF NOT EXISTS fund_state (
    key TEXT PRIMARY KEY, value TEXT, ts TEXT
);
CREATE TABLE IF NOT EXISTS fund_targets (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, day TEXT, symbol TEXT, sleeve TEXT,
    weight REAL, score REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS research (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, symbol TEXT, sleeve TEXT, red_flag TEXT,
    veto INTEGER, summary TEXT, payload TEXT
);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY, run_id INTEGER, ts TEXT, day TEXT, model TEXT, agent TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _today() -> str:
    return date.today().isoformat()


class Journal:
    def __init__(self, path: str | Path):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------- Läufe ----------
    def start_run(self, mode: str, dry_run: bool) -> int:
        cur = self.db.execute(
            "INSERT INTO runs (started_at, mode, dry_run, status) VALUES (?,?,?,?)",
            (_now(), mode, int(dry_run), "running"),
        )
        self.db.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str, summary: dict) -> None:
        self.db.execute(
            "UPDATE runs SET finished_at=?, status=?, summary=? WHERE id=?",
            (_now(), status, json.dumps(summary, ensure_ascii=False, default=str), run_id),
        )
        self.db.commit()

    # ---------- Agenten ----------
    def log_signal(self, run_id: int, s: AnalystSignal) -> None:
        self.db.execute(
            "INSERT INTO signals (run_id, ts, symbol, agent, signal, confidence, payload) VALUES (?,?,?,?,?,?,?)",
            (run_id, _now(), s.symbol, s.agent, s.output.signal, s.output.confidence,
             s.output.model_dump_json()),
        )
        self.db.commit()

    def log_decision(self, run_id: int, d: Decision, price: float) -> int:
        o = d.output
        cur = self.db.execute(
            "INSERT INTO decisions (run_id, ts, symbol, action, confidence, target_weight_pct, price, thesis, payload)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, _now(), d.symbol, o.action, o.confidence, o.target_weight_pct, price, o.thesis,
             o.model_dump_json()),
        )
        self.db.commit()
        return cur.lastrowid

    def log_usage(self, run_id: int, model: str, agent: str, inp: int, out: int, cost: float) -> None:
        self.db.execute(
            "INSERT INTO llm_usage (run_id, ts, day, model, agent, input_tokens, output_tokens, cost_usd)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (run_id, _now(), _today(), model, agent, inp, out, cost),
        )
        self.db.commit()

    def llm_calls_today(self) -> int:
        row = self.db.execute("SELECT COUNT(*) n FROM llm_usage WHERE day=?", (_today(),)).fetchone()
        return int(row["n"])

    def llm_cost_today(self) -> float:
        row = self.db.execute("SELECT COALESCE(SUM(cost_usd),0) c FROM llm_usage WHERE day=?", (_today(),)).fetchone()
        return float(row["c"])

    # ---------- Orders ----------
    def log_order(self, run_id: int, o: OrderIntent, status: str, broker_id: str = "", sim_cost: float = 0.0) -> None:
        self.db.execute(
            "INSERT INTO orders (run_id, ts, day, symbol, side, qty, ref_price, reason, decision_id, status,"
            " broker_order_id, sim_cost) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, _now(), _today(), o.symbol, o.side, o.qty, o.ref_price, o.reason, o.decision_id,
             status, broker_id, sim_cost),
        )
        self.db.commit()

    def log_rejection(self, run_id: int, symbol: str, reason: str) -> None:
        self.db.execute("INSERT INTO rejections (run_id, ts, symbol, reason) VALUES (?,?,?,?)",
                        (run_id, _now(), symbol, reason))
        self.db.commit()

    def trades_today(self) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) n FROM orders WHERE day=? AND status IN ('submitted','simulated')", (_today(),)
        ).fetchone()
        return int(row["n"])

    # ---------- Depotstand ----------
    def log_equity(self, equity: float, cash: float, exposure: float) -> None:
        self.db.execute("INSERT INTO equity (ts, day, equity, cash, exposure) VALUES (?,?,?,?,?)",
                        (_now(), _today(), equity, cash, exposure))
        self.db.commit()

    def peak_equity(self) -> float | None:
        row = self.db.execute("SELECT MAX(equity) m FROM equity").fetchone()
        return row["m"]

    def day_start_equity(self) -> float | None:
        row = self.db.execute("SELECT equity FROM equity WHERE day=? ORDER BY id LIMIT 1", (_today(),)).fetchone()
        return row["equity"] if row else None

    def equity_series(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT day, MAX(id) id, equity FROM equity GROUP BY day ORDER BY day").fetchall()

    # ---------- Fonds ----------
    def get_state(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM fund_state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set_state(self, key: str, value) -> None:
        self.db.execute("INSERT INTO fund_state (key, value, ts) VALUES (?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, ts=excluded.ts",
                        (key, json.dumps(value, default=str), _now()))
        self.db.commit()

    def log_targets(self, run_id: int, rows: list[tuple[str, str, float, float | None, str]]) -> None:
        self.db.executemany(
            "INSERT INTO fund_targets (run_id, ts, day, symbol, sleeve, weight, score, note) VALUES (?,?,?,?,?,?,?,?)",
            [(run_id, _now(), _today(), s, sl, w, sc, n) for s, sl, w, sc, n in rows])
        self.db.commit()

    def log_research(self, run_id: int, symbol: str, sleeve: str, red_flag: str, veto: bool,
                     summary: str, payload: str) -> None:
        self.db.execute(
            "INSERT INTO research (run_id, ts, symbol, sleeve, red_flag, veto, summary, payload) VALUES (?,?,?,?,?,?,?,?)",
            (run_id, _now(), symbol, sleeve, red_flag, int(veto), summary, payload))
        self.db.commit()

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, params).fetchall()
