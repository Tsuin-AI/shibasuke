"""Tests for routers/twin_ask.py — the public 'ask the twin' demo endpoint."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.security import require_secret
from routers import twin_ask as twin_ask_router


def _client(monkeypatch, handle):
    monkeypatch.setattr(twin_ask_router, "handle_question", handle)
    app = FastAPI()
    app.include_router(twin_ask_router.router)
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def test_ask_returns_answer_confidence_and_sources(monkeypatch):
    async def fake_hq(dev_id, question):
        assert dev_id == "demo-dev" and question == "why refactor auth?"
        return ("The grounded answer.", "🟢", "Confident",
                [{"source_id": "profile.md"}, {"source_id": "skill:deploy"}])

    resp = _client(monkeypatch, fake_hq).post("/twin/ask", json={"question": "why refactor auth?"})
    assert resp.status_code == 200
    d = resp.json()
    assert d["answer"] == "The grounded answer."
    assert d["confidence"] == {"emoji": "🟢", "label": "Confident"}
    assert d["sources"] == ["profile.md", "skill:deploy"]


def test_ask_empty_question_does_not_call_the_model(monkeypatch):
    called = []

    async def fake_hq(dev_id, question):
        called.append(question)
        return ("x", "🟢", "c", [])

    resp = _client(monkeypatch, fake_hq).post("/twin/ask", json={"question": "   "})
    assert resp.status_code == 200
    assert called == []  # empty question short-circuits before the model
    assert resp.json()["sources"] == []
