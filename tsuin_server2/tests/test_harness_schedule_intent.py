"""Tests for the schedule-intent pre-check wired into twin.harness.handle_question
(CRON-01 wiring, Task 2 of 04-04).

Monkeypatches schedule_intent.is_schedule_request/create_schedule_from_message
so no real model call / prompted extraction happens here -- that behavior is
covered by tests/test_schedule_intent.py. This file only asserts the wiring:
placement (after TEST_MODE/is_training, before retrieval), the bypassed
hedge/confidence-badge path, and that non-scheduling messages/other
short-circuits are unaffected.
"""

from __future__ import annotations

import asyncio

import pytest

from twin import harness, schedule_intent


class _FakeStore:
    def __init__(self, counts=None, config=None):
        self._counts = counts or {"commits": 0, "feedbacks": 0, "skills": 0}
        self._config = config or {}

    def counts(self, dev_id):
        return self._counts

    def get_config(self, dev_id):
        return dict(self._config)


@pytest.fixture(autouse=True)
def _reset_test_mode():
    # Ensure TEST_MODE doesn't leak between tests (harness.set_test_mode is
    # the only mutator; default is off).
    harness.set_test_mode(False)
    yield
    harness.set_test_mode(False)


def test_scheduling_message_creates_job_and_bypasses_hedge(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(schedule_intent, "is_schedule_request", lambda msg: True)

    calls = {}

    async def _fake_create(dev_id, question, server, store_arg):
        calls["args"] = (dev_id, question, server, store_arg)
        return "Got it — I'll check every day at 07:00 and ping you if rain chance is over 70%."

    monkeypatch.setattr(schedule_intent, "create_schedule_from_message", _fake_create)

    # Tripwire: retrieval/build_agent must NOT be reached for a scheduling message.
    def _tripwire_retrieve(dev_id, question, store_arg):
        raise AssertionError("retrieval.retrieve must not be called for a scheduling message")

    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire_retrieve)

    def _tripwire_build_agent(dev_id, server):
        raise AssertionError("build_agent must not be called for a scheduling message")

    monkeypatch.setattr(harness, "build_agent", _tripwire_build_agent)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "at 7am daily check rain and ping me")
    )

    assert answer == "Got it — I'll check every day at 07:00 and ping you if rain chance is over 70%."
    assert emoji == ""
    assert label == ""
    assert sources == []
    assert calls["args"][0] == "alice"
    assert calls["args"][1] == "at 7am daily check rain and ping me"


def test_scheduling_confirmation_bypasses_hedge_even_on_a_thin_corpus(monkeypatch):
    # counts={} would normally hedge (unknown badge) -- schedule confirmations
    # must bypass that path entirely, per 04-RESEARCH.md Open Q2 (RESOLVED).
    store = _FakeStore(counts={"commits": 0, "feedbacks": 0, "skills": 0})
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(schedule_intent, "is_schedule_request", lambda msg: True)

    async def _fake_create(dev_id, question, server, store_arg):
        return "confirmation text"

    monkeypatch.setattr(schedule_intent, "create_schedule_from_message", _fake_create)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "remind me every day at 7am")
    )

    assert answer == "confirmation text"
    assert (emoji, label) != ("—", "Don't know yet")
    assert emoji == "" and label == ""


def test_non_scheduling_message_reaches_the_normal_answer_path(monkeypatch):
    # answerMode "coding": the default conversational mode skips retrieval
    # (hits == []), but this test asserts the retrieval-grounded normal path.
    store = _FakeStore(counts={"commits": 5, "feedbacks": 5, "skills": 5},
                       config={"answerMode": "coding"})
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(schedule_intent, "is_schedule_request", lambda msg: False)

    def _tripwire_create(*args, **kwargs):
        raise AssertionError("create_schedule_from_message must not be called for a non-scheduling message")

    monkeypatch.setattr(schedule_intent, "create_schedule_from_message", _tripwire_create)

    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, question, store_arg: [
        {"source_id": "profile.md", "snippet": "some grounding"}
    ])
    monkeypatch.setattr(
        harness.confidence, "confidence_badge", lambda counts, hits: ("🟢", "High confidence")
    )

    class _FakeAgent:
        async def invoke_async(self, prompt):
            return "the normal answer"

    monkeypatch.setattr(harness, "build_agent", lambda dev_id, server, **kw: _FakeAgent())

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "why did we refactor auth?")
    )

    assert answer == "the normal answer"
    assert (emoji, label) == ("🟢", "High confidence")
    assert sources


def test_test_mode_suppresses_the_schedule_check(monkeypatch):
    harness.set_test_mode(True, "test mode stock reply")
    monkeypatch.setattr(schedule_intent, "is_schedule_request", lambda msg: True)

    def _tripwire_create(*args, **kwargs):
        raise AssertionError("create_schedule_from_message must not run while TEST_MODE is on")

    monkeypatch.setattr(schedule_intent, "create_schedule_from_message", _tripwire_create)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "remind me every day at 7am")
    )

    assert answer == "test mode stock reply"
    assert sources == []


def test_is_training_short_circuit_still_takes_precedence_over_the_schedule_check(monkeypatch):
    import twin

    monkeypatch.setattr(schedule_intent, "is_schedule_request", lambda msg: True)

    def _tripwire_create(*args, **kwargs):
        raise AssertionError("create_schedule_from_message must not run while is_training() is True")

    monkeypatch.setattr(schedule_intent, "create_schedule_from_message", _tripwire_create)

    twin.set_training(True)
    try:
        answer, emoji, label, sources = asyncio.run(
            harness.handle_question("alice", "remind me every day at 7am")
        )
        assert "training" in answer.lower()
        assert sources == []
    finally:
        twin.set_training(False)
