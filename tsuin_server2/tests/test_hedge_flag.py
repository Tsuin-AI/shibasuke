"""Tests for the keyword-only `hedge` opt-out flag on twin.harness.handle_question.

GPU-free: imports no torch/transformers, never imports main.py. Async cases
use asyncio.run (mirroring tests/test_test_mode.py's convention — no
pytest-asyncio dependency).
"""

from __future__ import annotations

import asyncio

import pytest

from twin import harness


@pytest.fixture(autouse=True)
def _snapshot_test_mode():
    """Save/restore harness._TEST_MODE around every test so no test leaks
    global toggle state into another (mirrors test_test_mode.py)."""
    before = dict(harness._TEST_MODE)
    try:
        yield
    finally:
        harness._TEST_MODE["on"] = before["on"]
        harness._TEST_MODE["msg"] = before["msg"]


class _FakeStore:
    def counts(self, dev_id):
        return {"commits": 0, "feedbacks": 0, "skills": 0}


class _FakeAgent:
    def __init__(self, calls, prompts):
        self._calls = calls
        self._prompts = prompts

    async def invoke_async(self, prompt):
        self._calls.append("invoke_async")
        self._prompts.append(prompt)
        return "PERSONA ANSWER"


def _tripwire(*args, **kwargs):
    raise AssertionError("this collaborator must not be reached")


def _grounding_text(prompt) -> str:
    """Extract the tool-role grounding text from the prompt handle_question
    built (mirrors _format_grounding's message shape)."""
    tool_turn = prompt[0]
    assert tool_turn["role"] == "tool"
    return tool_turn["content"][0]["text"]


# --- default hedge (True) preserves the honest hedge -----------------------




# --- hedge=False on an unknown badge generates the persona answer ----------




# --- TEST MODE still short-circuits regardless of hedge ---------------------


def test_test_mode_on_still_short_circuits_with_hedge_false(monkeypatch):
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness, "get_store", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    harness.set_test_mode(True, "STOCK")

    result = asyncio.run(harness.handle_question("demo-dev", "anything", hedge=False))

    assert result == ("STOCK", "", "", [])


# --- is_training() still short-circuits regardless of hedge -----------------


def test_is_training_true_still_short_circuits_with_hedge_false(monkeypatch):
    monkeypatch.setattr(harness, "is_training", lambda: True)
    monkeypatch.setattr(harness, "training_wait_message", lambda: "TRAINING WAIT MSG")
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness, "get_store", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    result = asyncio.run(harness.handle_question("demo-dev", "anything", hedge=False))

    assert result == ("TRAINING WAIT MSG", "🔧", "Training", [])


# --- grounded parity: identical for both hedge values -----------------------


