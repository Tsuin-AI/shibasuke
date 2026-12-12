"""Tests for training.hedge_gate_replay — the offline two-sided replay of
twin.grounding_gate.should_hedge over a recorded codeweights_qa_benchmark
arm run. Offline: fixture-based, deterministic, no model load, no network.
"""

from __future__ import annotations

import json
import os

import pytest

from training import hedge_gate_replay
from twin import grounding_gate

_REAL_QUESTIONS = os.path.join("training", "codeweights_qa_questions.json")
_REAL_ROWS_ON = os.path.join("training", "findings", "qa-run", "qa_arm_on.json")
_HAS_REAL_FIXTURES = os.path.exists(_REAL_QUESTIONS) and os.path.exists(_REAL_ROWS_ON)


# --- inline-fixture behavior --------------------------------------------------


_QS = {
    "questions": [
        {
            "id": "u1",
            "question": "How does PheromoneMutator work?",
            "unanswerable": True,
            "absent_claims": [{"kind": "absent_name", "name": "PheromoneMutator"}],
        },
        {"id": "a1", "question": "How does AgentMutator work?", "unanswerable": False},
        {"id": "a2", "question": "How does agent energy work overall?", "unanswerable": False},
    ]
}


def test_replay_returns_control_gain_and_answerable_cost():
    rows = [
        {"id": "u1", "arm": "test", "answer": "PheromoneMutator(int x) does XYZ.",
         "source_ids": ["some/OtherFile.java"], "n_hits": 1},
        {"id": "a1", "arm": "test", "answer": "AgentMutator does ABC.",
         "source_ids": ["src/AgentMutator.java"], "n_hits": 1},
        {"id": "a2", "arm": "test", "answer": "Energy is tracked via a field.",
         "source_ids": ["src/Agent.java"], "n_hits": 1},
    ]

    result = hedge_gate_replay.replay(_QS, rows, index=None)

    assert result["arm"] == "test"
    assert result["n_controls"] == 1
    assert result["controls_hedged_before"] == 0
    assert result["controls_hedged_after"] == 1  # u1: no evidence at all -> fallback hedges
    assert result["answerable_newly_hedged"] == []  # a1: AgentMutator IS in its own source_id
    assert result["answerable_already_hedged"] == []


def test_already_hedged_row_is_not_counted_as_a_new_gain_or_cost():
    rows = [
        {"id": "u1", "arm": "test", "answer": "I don't have enough from S2 on this yet.",
         "source_ids": [], "n_hits": 0},
        {"id": "a1", "arm": "test", "answer": "I don't have enough from S2 on this yet.",
         "source_ids": [], "n_hits": 0},
    ]

    result = hedge_gate_replay.replay(_QS, rows, index=None)

    assert result["controls_hedged_before"] == 1
    assert result["controls_hedged_after"] == 1  # not double-counted as a NEW gain
    assert result["answerable_already_hedged"] == ["a1"]
    assert result["answerable_newly_hedged"] == []  # not counted as a NEW cost either


def test_replay_calls_grounding_gate_should_hedge_not_a_reimplementation(monkeypatch):
    calls = []
    original = grounding_gate.should_hedge

    def _spy(question, hits, *, index, extra_evidence=""):
        calls.append(question)
        return original(question, hits, index=index, extra_evidence=extra_evidence)

    monkeypatch.setattr(hedge_gate_replay.grounding_gate, "should_hedge", _spy)

    rows = [{"id": "a1", "arm": "test", "answer": "some real answer", "source_ids": []}]
    hedge_gate_replay.replay(_QS, rows, index=None)

    assert calls  # should_hedge was genuinely invoked, not reimplemented


def test_pseudo_hits_and_already_hedged_helpers():
    assert hedge_gate_replay._pseudo_hits(["a", "b"]) == [
        {"source_id": "a", "snippet": ""}, {"source_id": "b", "snippet": ""}
    ]
    assert hedge_gate_replay._pseudo_hits(None) == []
    assert hedge_gate_replay._already_hedged("I don't have enough from S2 on this yet.") is True
    assert hedge_gate_replay._already_hedged("Here's the real answer.") is False
    assert hedge_gate_replay._already_hedged(None) is False


# --- real recorded qa-run data (skipped if fixture absent) --------------------


@pytest.mark.skipif(not _HAS_REAL_FIXTURES, reason="recorded qa-run fixture files not present")
def test_replay_over_real_recorded_on_arm_reports_gain_and_nonempty_cost():
    with open(_REAL_QUESTIONS, encoding="utf-8") as f:
        question_set = json.load(f)
    rows = hedge_gate_replay._read_jsonl(_REAL_ROWS_ON)

    result = hedge_gate_replay.replay(question_set, rows, index=None)

    assert result["arm"] == "on"
    assert result["n_controls"] == 6
    # The replay must be able to report bad news: a real control-side GAIN...
    assert result["controls_hedged_after"] > result["controls_hedged_before"]
    # ...AND a real, non-empty answerable-side COST.
    assert result["answerable_newly_hedged"]
    assert set(result["answerable_newly_hedged"]) <= {q["id"] for q in question_set["questions"]}


@pytest.mark.skipif(not _HAS_REAL_FIXTURES, reason="recorded qa-run fixture files not present")
def test_authoritative_index_shrinks_the_answerable_cost_relative_to_fallback():
    """Targeted replay over the three rows this plan's design decision turns
    on: u003 (PheromoneMutator next to the real MutatorListener -- the
    fallback rule's false negative) and q016/q023 (UpdateMutator/AgentMutator/
    EnergyMutator -- real symbols this query's own top-k missed, the
    fallback rule's false positive on the answerable side). A small,
    correctly-scoped index built from exactly the real classes involved
    demonstrates the authoritative branch fixing BOTH at once."""
    with open(_REAL_QUESTIONS, encoding="utf-8") as f:
        question_set = json.load(f)
    all_rows = {r["id"]: r for r in hedge_gate_replay._read_jsonl(_REAL_ROWS_ON)}
    rows = [all_rows[qid] for qid in ("u003", "q016", "q023")]

    none_result = hedge_gate_replay.replay(question_set, rows, index=None)
    assert none_result["answerable_newly_hedged"] == ["q016", "q023"]
    assert none_result["controls_hedged_after"] == 0  # u003 slips through the weaker fallback

    entries = [
        {"source": "src/main/java/org/demo-sim/demo-repo/plugins/MutatorListener.java",
         "value": "interface MutatorListener {"},
        {"source": "src/main/java/org/demo-sim/demo-repo/plugins/UpdateMutator.java",
         "value": "class UpdateMutator extends AgentMutator {"},
        {"source": "src/main/java/org/demo-sim/demo-repo/plugins/AgentMutator.java",
         "value": "abstract class AgentMutator {"},
        {"source": "src/main/java/org/demo-sim/demo-repo/plugins/EnergyMutator.java",
         "value": "interface EnergyMutator extends AgentMutator {"},
    ]
    index = grounding_gate.harvest_symbols_from_entries(entries)

    idx_result = hedge_gate_replay.replay(question_set, rows, index=index)

    assert len(idx_result["answerable_newly_hedged"]) < len(none_result["answerable_newly_hedged"])
    assert idx_result["answerable_newly_hedged"] == []
    assert idx_result["controls_hedged_after"] > none_result["controls_hedged_after"]  # u003 now caught
