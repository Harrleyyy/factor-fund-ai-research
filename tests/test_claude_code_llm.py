import json
import subprocess

import pytest

from hedgefund.agents import llm as llm_mod
from hedgefund.agents.llm import BudgetExceeded, ClaudeCodeLLM, LLMRefusal
from hedgefund.models import AnalystOutput

GOOD = {"signal": "bullish", "confidence": 0.7, "horizon_days": 10, "key_points": ["a"], "is_new_information": True}


def make(monkeypatch, stdout: str, calls_today=0):
    monkeypatch.setattr("shutil.which", lambda _: "claude")
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"], seen["input"] = cmd, kw["env"], kw["input"]
        return subprocess.CompletedProcess(cmd, 0, stdout, "")

    monkeypatch.setattr(llm_mod.subprocess, "run", fake_run)
    usage = []
    llm = ClaudeCodeLLM(10, lambda: calls_today, lambda *a: usage.append(a))
    return llm, seen, usage


def test_parses_structured_output(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    out = json.dumps({"is_error": False, "structured_output": GOOD, "usage": {"input_tokens": 100, "output_tokens": 20}})
    llm, seen, usage = make(monkeypatch, out)
    r = llm.structured("news", "claude-opus-5-5", "low", "sys", "Aktie: X", AnalystOutput)
    assert r.signal == "bullish"
    assert "ANTHROPIC_API_KEY" not in seen["env"]          # Abo statt API-Guthaben
    assert seen["cmd"][seen["cmd"].index("--model") + 1] == "claude-opus-5-5"
    assert usage[0][2] == 100 and usage[0][4] == 0.0


def test_parses_json_in_result_text(monkeypatch):
    llm, _, _ = make(monkeypatch, json.dumps({"is_error": False, "result": json.dumps(GOOD), "usage": {}}))
    assert llm.structured("news", "sonnet", "low", "s", "u", AnalystOutput).confidence == 0.7


def test_auth_error_stops_run(monkeypatch):
    llm, _, _ = make(monkeypatch, json.dumps({"is_error": True, "result": "Failed to authenticate", "usage": {}}))
    with pytest.raises(BudgetExceeded):
        llm.structured("news", "opus", "low", "s", "u", AnalystOutput)


def test_schema_mismatch_is_refusal(monkeypatch):
    llm, _, _ = make(monkeypatch, json.dumps({"is_error": False, "structured_output": {"x": 1}, "usage": {}}))
    with pytest.raises(LLMRefusal):
        llm.structured("news", "opus", "low", "s", "u", AnalystOutput)


def test_daily_call_limit(monkeypatch):
    llm, _, _ = make(monkeypatch, "{}", calls_today=10)
    with pytest.raises(BudgetExceeded):
        llm.structured("news", "opus", "low", "s", "u", AnalystOutput)
