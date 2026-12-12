"""Tests wiring twin.grounding_gate into twin.harness.handle_question
(TWN-06 continued). GPU-free: imports no torch/transformers, never imports
main.py. Local fakes only -- does NOT touch tests/test_hedge_flag.py or
tests/test_harness.py, whose fakes carry the pre-existing deferred
_FakeStore.get_config gap (see those files' 10-failed baseline).
"""

from __future__ import annotations

import asyncio

import pytest

from twin import confidence, grounding_gate, harness

_TENTATIVE = ("🔴", "Tentative")
_QUESTION_UNGROUNDED = "What does AgentZeta actually do in this codebase?"
_QUESTION_SYMBOL_FREE = "How does agent energy work overall?"
_ABSENT_SYMBOL = "AgentZeta"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Reset the corpus-symbol-index cache and pin the env knobs this gate
    (and its neighbours) read, so no test leaks state into another and no
    test accidentally takes the footprint/topic-suppression path -- both
    orthogonal to what's under test here."""
    grounding_gate.reset_index_cache()
    monkeypatch.setenv("TWIN_FOOTPRINT", "0")
    monkeypatch.setenv("TWIN_TOPIC_TRACKER", "0")
    monkeypatch.delenv("TWIN_FASTWEIGHTS_ENABLED", raising=False)
    monkeypatch.delenv("TWIN_CODEWEIGHTS_SNAPSHOT", raising=False)
    monkeypatch.delenv("TWIN_FASTWEIGHTS_EMBEDDER", raising=False)
    monkeypatch.delenv("TWIN_CODE_GROUNDING_GATE", raising=False)
    before = dict(harness._TEST_MODE)
    try:
        yield
    finally:
        harness._TEST_MODE["on"] = before["on"]
        harness._TEST_MODE["msg"] = before["msg"]
        grounding_gate.reset_index_cache()


class _FakeStore:
    """Implements exactly the surface handle_question needs on this path:
    counts, get_config, skills_dir, list_codeweights_chunks."""

    def __init__(self, chunks=None, cfg=None):
        self._chunks = list(chunks or [])
        self._cfg = dict(cfg or {"answerMode": "coding", "twinOverview": ""})

    def counts(self, dev_id):
        return {"commits": 5, "feedbacks": 5, "skills": 5}

    def get_config(self, dev_id):
        return dict(self._cfg)

    def skills_dir(self, dev_id):
        return "fake-skills-dir"

    def list_codeweights_chunks(self, dev_id, embedder, snapshot_key):
        return list(self._chunks)


class _FakeAgent:
    def __init__(self, calls, prompts, answer="AGENT ANSWER"):
        self._calls = calls
        self._prompts = prompts
        self._answer = answer

    async def invoke_async(self, prompt):
        self._calls.append("invoke_async")
        self._prompts.append(prompt)
        return self._answer


def _tripwire(*args, **kwargs):
    raise AssertionError("this collaborator must not be reached on the hedge path")


def _irrelevant_hits():
    return [{"source_id": "unrelated/File.java", "snippet": "totally irrelevant content"}]


# --- ungrounded specific question: hedges, build_agent never reached --------


def test_ungrounded_specific_question_hedges_without_calling_build_agent(monkeypatch):
    # Corpus index is authoritative but does NOT carry "AgentZeta".
    store = _FakeStore(chunks=[{"source": "src/Foo.java", "value": "class Foo extends Bar {"}])
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: _irrelevant_hits())
    # Badge is NOT unknown despite irrelevant hits -- proves the gate, not
    # the pre-existing badge-unknown early-return, is what fires here.
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, hits: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_UNGROUNDED)
    )

    assert "don't have enough" in answer.lower()
    assert (emoji, label) == confidence.BADGES["unknown"]
    assert sources == []


# --- well-grounded specific question: over-hedging guard --------------------


def test_well_grounded_specific_question_still_reaches_agent_unchanged(monkeypatch):
    # Corpus index DOES carry "AgentZeta" -- the gate must be a no-op.
    store = _FakeStore(chunks=[{"source": "src/AgentZeta.java", "value": "class AgentZeta {"}])
    monkeypatch.setattr(harness, "get_store", lambda: store)
    hits = _irrelevant_hits()
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: hits)
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    calls, prompts = [], []
    monkeypatch.setattr(
        harness, "build_agent",
        lambda dev_id, server, **kwargs: _FakeAgent(calls, prompts, answer="AGENT ANSWER"),
    )

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_UNGROUNDED)
    )

    assert answer == "AGENT ANSWER"
    assert calls == ["invoke_async"]
    assert (emoji, label) == _TENTATIVE  # ORIGINAL badge, unchanged
    assert sources == hits  # ORIGINAL sources, unchanged


# --- symbol-free question: unaffected, identical to today -------------------


def test_symbol_free_question_reaches_agent_as_before(monkeypatch):
    store = _FakeStore(chunks=[])  # no authoritative index at all
    monkeypatch.setattr(harness, "get_store", lambda: store)
    hits = _irrelevant_hits()
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: hits)
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    calls, prompts = [], []
    monkeypatch.setattr(
        harness, "build_agent",
        lambda dev_id, server, **kwargs: _FakeAgent(calls, prompts, answer="AGENT ANSWER"),
    )

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_SYMBOL_FREE)
    )

    assert answer == "AGENT ANSWER"
    assert calls == ["invoke_async"]
    assert (emoji, label) == _TENTATIVE
    assert sources == hits


# --- kill switch --------------------------------------------------------------


def test_kill_switch_restores_todays_behaviour(monkeypatch):
    store = _FakeStore(chunks=[{"source": "src/Foo.java", "value": "class Foo extends Bar {"}])
    monkeypatch.setattr(harness, "get_store", lambda: store)
    hits = _irrelevant_hits()
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: hits)
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setenv("TWIN_CODE_GROUNDING_GATE", "0")

    calls, prompts = [], []
    monkeypatch.setattr(
        harness, "build_agent",
        lambda dev_id, server, **kwargs: _FakeAgent(calls, prompts, answer="AGENT ANSWER"),
    )

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_UNGROUNDED)
    )

    assert answer == "AGENT ANSWER"
    assert calls == ["invoke_async"]


# --- hedge=False bypass (the /complete persona surface) ---------------------


def test_hedge_false_bypasses_the_code_gate(monkeypatch):
    store = _FakeStore(chunks=[{"source": "src/Foo.java", "value": "class Foo extends Bar {"}])
    monkeypatch.setattr(harness, "get_store", lambda: store)
    hits = _irrelevant_hits()
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: hits)
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    calls, prompts = [], []
    monkeypatch.setattr(
        harness, "build_agent",
        lambda dev_id, server, **kwargs: _FakeAgent(calls, prompts, answer="AGENT ANSWER"),
    )

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_UNGROUNDED, hedge=False)
    )

    assert answer == "AGENT ANSWER"
    assert calls == ["invoke_async"]


# --- the returned hedge string scores True under the REAL hedge_verdict -----


def test_hedge_string_scores_hedged_true_under_real_hedge_verdict(monkeypatch):
    from training.codeweights_qa_benchmark import hedge_verdict

    store = _FakeStore(chunks=[{"source": "src/Foo.java", "value": "class Foo extends Bar {"}])
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: _irrelevant_hits())
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: _TENTATIVE)
    monkeypatch.setattr(harness, "get_server", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", _QUESTION_UNGROUNDED)
    )

    verdict = hedge_verdict(answer, [_ABSENT_SYMBOL])
    assert verdict["hedged"] is True
