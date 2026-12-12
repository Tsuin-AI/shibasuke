"""Tests for the oracle arm added to training.codeweights_qa_benchmark
(Task 1 of the strengthen-codeweights-qa-benchmark plan): grounding built
directly from git blobs over each question's own paths -- never through the
retriever, the chunk store, or an embedder -- delivered to the model
through twin.harness.handle_question's `injected_hits` seam.

Every test is pure/offline (no git, no model, no network). `build_oracle`
and `build_oracle_grounding` are always exercised with an injected
`read_fn`. The handle_question tests drive the async function via
asyncio.run with fake doubles, mirroring tests/test_hedge_flag.py's
convention -- no pytest-asyncio.
"""

from __future__ import annotations

import asyncio
from collections import Counter

import pytest

from training.codeweights_qa_benchmark import (
    MechanismNotRunError,
    ORACLE_SOURCE_MARKER,
    assert_oracle_arm_is_oracle,
    build_oracle,
    build_oracle_grounding,
    score_oracle_arm,
)
from twin import harness

# --- fixtures: canned real-snapshot text (copied in, per the plan's own
# test-convention discipline -- no cross-test-module import) -------------------

AGENT_JAVA = '''package org.demo-sim.demo-repo.core;


/**
 * Basic properties of an Agent
 */
public abstract class Agent implements Updatable {

\tprivate boolean alive = true;

\tprotected LocationDirection position;

\t/**
\t * Energy the Agent can use to do things and can gain doing other things
\t */
\tprivate int energy;

\tprivate int type;

\tpublic Agent(int type) {
\t\tthis.type = type;
\t}

\tpublic void die() {
\t\tassert (isAlive());
\t\tif (!isAlive())
\t\t\treturn;

\t\talive = false;
\t}

\tpublic int getEnergy() {
\t\treturn energy;
\t}

\tpublic boolean enoughEnergy(int required) {
\t\treturn getEnergy() >= required;
\t}

\t/**
\t * Changes the agent's energy level.
\t * @param delta Energy change delta, positive means agent gains energy, negative means it loses
\t * @param cause Why the energy changed.
\t */
\tpublic void changeEnergy(int delta, Cause cause) {
\t\tenergy += delta;
\t}

\tpublic int id;

\t/**
\t * @return the location this Agent occupies.
\t */
\tpublic LocationDirection getPosition() {
\t\treturn position;
\t}

\tpublic boolean isAlive() {
\t\treturn alive;
\t}

\tpublic int getType() {
\t\treturn type;
\t}

\tprotected abstract Agent createChildAsexual(LocationDirection location);

\t@Override
\tpublic void update() {

\t}
}
'''

ENERGY_MUTATOR_JAVA = '''package org.demo-sim.demo-repo.plugins;

import org.demo-sim.demo-repo.core.Agent;
import org.demo-sim.demo-repo.core.Cause;


public interface EnergyMutator extends AgentMutator {

\tpublic void onEnergyChange(Agent agent, int delta, Cause cause);
}
'''

# A fixture whose first lines are a package statement, imports and a licence
# comment -- pins that build_oracle_grounding's snippet begins at the first
# type declaration, not at the header. A window that is all header is not a
# ceiling.
LICENSED_JAVA = '''package org.demo-sim.demo-repo.core;

import java.io.Serializable;

/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

public class LicensedThing implements Serializable {
\tprivate int value;

\tpublic int getValue() {
\t\treturn value;
\t}
}
'''

AGENT_PATH = "src/main/java/org/demo-sim/demo-repo/core/Agent.java"
ENERGY_MUTATOR_PATH = "src/main/java/org/demo-sim/demo-repo/plugins/EnergyMutator.java"


def _fake_read_fn(files: dict[str, str]):
    def read(path: str) -> str:
        return files[path]
    return read


def _build_test_oracle():
    files = {
        AGENT_PATH: AGENT_JAVA,
        ENERGY_MUTATOR_PATH: ENERGY_MUTATOR_JAVA,
    }

    def fake_git(repo, *args):
        if args[0] == "rev-parse":
            return "4b835376b4073c1e1a43a9965af490c62735f4f6\n"
        if args[0] == "ls-tree":
            return "\n".join(sorted(files)) + "\n"
        raise AssertionError(f"unexpected git args in test: {args}")

    import training.codeweights_qa_benchmark as mod

    orig = mod._run_git
    mod._run_git = fake_git
    try:
        oracle = build_oracle("FAKE_REPO", "4b835376", read_fn=_fake_read_fn(files))
    finally:
        mod._run_git = orig
    return oracle


QSET = {
    "questions": [
        {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        {"id": "q002", "expected_claims": [{"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}]},
    ]
}


# --- build_oracle_grounding ----------------------------------------------------


def test_build_oracle_grounding_ascending_path_order_and_shape():
    files = {"b/Z.java": AGENT_JAVA, "a/A.java": ENERGY_MUTATOR_JAVA}
    # max_chars large enough that each file yields exactly one slice, so
    # this test's own assertions stay about ORDERING, not slicing (which is
    # covered separately below).
    hits = build_oracle_grounding(list(files), _fake_read_fn(files), max_chars=5000)
    assert len(hits) == 2
    seen_paths = [h["source_id"][len(ORACLE_SOURCE_MARKER):].rsplit("#", 1)[0] for h in hits]
    assert seen_paths == sorted(files)
    for h in hits:
        assert h["source_id"].startswith(ORACLE_SOURCE_MARKER)
        assert h["snippet"]
        assert h["score"] == 1.0


def test_build_oracle_grounding_deterministic_across_two_calls():
    files = {"a/A.java": AGENT_JAVA, "b/B.java": ENERGY_MUTATOR_JAVA}
    h1 = build_oracle_grounding(sorted(files), _fake_read_fn(files))
    h2 = build_oracle_grounding(sorted(files), _fake_read_fn(files))
    assert h1 == h2


def test_build_oracle_grounding_snippet_begins_at_type_declaration_not_header():
    files = {"x/LicensedThing.java": LICENSED_JAVA}
    hits = build_oracle_grounding(list(files), _fake_read_fn(files))
    assert hits
    snippet = hits[0]["snippet"]
    assert snippet.startswith("public class LicensedThing")
    assert "package" not in snippet
    assert "Licensed under" not in snippet


def test_build_oracle_grounding_empty_paths_yields_zero_hits_without_raising():
    assert build_oracle_grounding([], _fake_read_fn({})) == []


def test_build_oracle_grounding_skips_path_whose_read_fn_raises_and_keeps_others():
    files = {"a/A.java": AGENT_JAVA}

    def flaky_read(path: str) -> str:
        if path == "bad/NoSuchFile.java":
            raise OSError("boom")
        return files[path]

    hits = build_oracle_grounding(["bad/NoSuchFile.java", "a/A.java"], flaky_read)
    assert hits
    assert all("bad/NoSuchFile.java" not in h["source_id"] for h in hits)
    assert any("a/A.java" in h["source_id"] for h in hits)


def test_build_oracle_grounding_respects_per_file_cap_and_top_k():
    long_text = "package p;\n\npublic class Big {\n" + ("x" * 3000) + "\n}\n"
    files = {"a/A.java": long_text, "b/B.java": long_text}
    hits = build_oracle_grounding(sorted(files), _fake_read_fn(files), top_k=3, per_file_cap=2, max_chars=500)
    assert len(hits) <= 3
    per_path = Counter(h["source_id"][len(ORACLE_SOURCE_MARKER):].rsplit("#", 1)[0] for h in hits)
    for count in per_path.values():
        assert count <= 2


# --- assert_oracle_arm_is_oracle -----------------------------------------------


def test_assert_oracle_arm_is_oracle_raises_when_every_row_has_zero_source_ids():
    rows = [{"id": "q001", "source_ids": []}, {"id": "q002", "source_ids": []}]
    with pytest.raises(MechanismNotRunError):
        assert_oracle_arm_is_oracle(rows)


def test_assert_oracle_arm_is_oracle_raises_naming_offending_row_without_marker():
    rows = [
        {"id": "q001", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
        {"id": "q002", "source_ids": ["retriever-sourced-id"]},
    ]
    with pytest.raises(MechanismNotRunError, match="q002"):
        assert_oracle_arm_is_oracle(rows)


def test_assert_oracle_arm_is_oracle_passes_when_every_source_id_carries_the_marker():
    rows = [
        {"id": "q001", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
        {"id": "q002", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#1"]},
    ]
    assert_oracle_arm_is_oracle(rows)  # must not raise


# --- score_oracle_arm -----------------------------------------------------------


def test_score_oracle_arm_returns_summary_keyed_oracle_vs_off_with_coverage_meta():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_oracle = [
        {"id": "q001", "answer": "the energy field holds it", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
        {"id": "q002", "answer": "the die method handles it", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
    ]
    result = score_oracle_arm(rows_off, rows_oracle, QSET, oracle)
    assert result["arm_a"] == "oracle"
    assert result["arm_b"] == "off"
    assert "coverage_meta" in result
    meta = result["coverage_meta"]
    assert meta["n_questions"] == 2
    assert meta["n_with_oracle_context"] == 2
    assert meta["coverage"] == pytest.approx(1.0)
    assert meta["mean_oracle_hits"] == pytest.approx(1.0)


def test_score_oracle_arm_refuses_when_oracle_arm_has_zero_source_ids():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_oracle = [
        {"id": "q001", "answer": "the energy field", "source_ids": []},
        {"id": "q002", "answer": "die() method", "source_ids": []},
    ]
    with pytest.raises(MechanismNotRunError):
        score_oracle_arm(rows_off, rows_oracle, QSET, oracle)


def test_score_oracle_arm_refuses_when_a_row_omits_a_question_id():
    oracle = _build_test_oracle()
    rows_off = [{"id": "q001", "answer": "no idea", "source_ids": []}]  # q002 missing
    rows_oracle = [
        {"id": "q001", "answer": "x", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
        {"id": "q002", "answer": "y", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
    ]
    with pytest.raises(MechanismNotRunError):
        score_oracle_arm(rows_off, rows_oracle, QSET, oracle)


def test_score_oracle_arm_coverage_reflects_partial_hits():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_oracle = [
        {"id": "q001", "answer": "the energy field", "source_ids": [f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0"]},
        {"id": "q002", "answer": "no oracle context here", "source_ids": []},
    ]
    result = score_oracle_arm(rows_off, rows_oracle, QSET, oracle)
    meta = result["coverage_meta"]
    assert meta["n_with_oracle_context"] == 1
    assert meta["coverage"] == pytest.approx(0.5)


# --- handle_question's injected_hits seam --------------------------------------


class _FakeStore:
    def __init__(self, counts=None, config=None):
        self._counts = counts or {"commits": 0, "feedbacks": 0, "skills": 0}
        self._config = config or {}

    def counts(self, dev_id):
        return self._counts

    def get_config(self, dev_id):
        return dict(self._config)


class _FakeAgent:
    def __init__(self, calls, prompts, reply="ORACLE ANSWER"):
        self._calls = calls
        self._prompts = prompts
        self._reply = reply

    async def invoke_async(self, prompt):
        self._calls.append("invoke_async")
        self._prompts.append(prompt)
        return self._reply


def _tripwire(*args, **kwargs):
    raise AssertionError("this collaborator must not be reached")


def _grounding_text(prompt) -> str:
    tool_turns = [m for m in prompt if m["role"] == "tool"]
    assert tool_turns, "expected a tool-role grounding turn"
    return tool_turns[0]["content"][0]["text"]


@pytest.fixture(autouse=True)
def _snapshot_test_mode():
    """Save/restore harness._TEST_MODE around every test (mirrors
    tests/test_hedge_flag.py) so no test leaks global toggle state."""
    before = dict(harness._TEST_MODE)
    try:
        yield
    finally:
        harness._TEST_MODE["on"] = before["on"]
        harness._TEST_MODE["msg"] = before["msg"]


def test_handle_question_with_two_injected_hits_never_calls_retrieval_and_renders_both(monkeypatch):
    # answerMode=coding forces the non-injected path to call retrieval.retrieve --
    # the tripwire below is only a meaningful proof of the guard because of this.
    store = _FakeStore(counts={"commits": 5, "feedbacks": 5, "skills": 5}, config={"answerMode": "coding"})
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, hits: ("🟢", "Confident"))
    monkeypatch.setattr(harness, "get_server", lambda: object())

    calls, prompts = [], []
    monkeypatch.setattr(harness, "build_agent", lambda dev_id, server, **kwargs: _FakeAgent(calls, prompts))

    injected = [
        {"source_id": f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#0", "snippet": "SNIPPET_A_ENERGY_FIELD", "score": 1.0},
        {"source_id": f"{ORACLE_SOURCE_MARKER}{AGENT_PATH}#1", "snippet": "SNIPPET_B_DIE_METHOD", "score": 1.0},
    ]

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", "what handles the energy changes here?", injected_hits=injected)
    )

    assert answer == "ORACLE ANSWER"
    assert calls == ["invoke_async"]
    grounding_text = _grounding_text(prompts[0])
    assert "SNIPPET_A_ENERGY_FIELD" in grounding_text
    assert "SNIPPET_B_DIE_METHOD" in grounding_text
    assert sources == injected


def test_handle_question_with_empty_injected_hits_bypasses_retrieval_and_hedges_like_zero_hit_turn(monkeypatch):
    store = _FakeStore(counts={"commits": 5, "feedbacks": 5, "skills": 5}, config={"answerMode": "coding"})
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(
        harness.confidence, "confidence_badge", lambda counts, hits: harness.confidence.BADGES["unknown"]
    )
    monkeypatch.setattr(harness, "get_server", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("demo-dev", "anything", injected_hits=[])
    )

    assert (emoji, label) == harness.confidence.BADGES["unknown"]
    assert sources == []
    assert "don't have enough" in answer.lower()


def test_handle_question_without_injected_hits_reaches_retrieval_as_before(monkeypatch):
    store = _FakeStore(counts={"commits": 5, "feedbacks": 5, "skills": 5}, config={"answerMode": "coding"})
    monkeypatch.setattr(harness, "get_store", lambda: store)

    calls = []

    def _retrieve(dev_id, q, s):
        calls.append((dev_id, q))
        return []

    monkeypatch.setattr(harness.retrieval, "retrieve", _retrieve)
    monkeypatch.setattr(
        harness.confidence, "confidence_badge", lambda counts, hits: harness.confidence.BADGES["unknown"]
    )

    asyncio.run(harness.handle_question("demo-dev", "what handles the energy changes here?"))

    assert calls  # the default (no injected_hits) kwarg still reaches retrieval
