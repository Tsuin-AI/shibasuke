"""Tests for the UNANSWERABLE negative-control machinery added to
training.codeweights_qa_benchmark (Task 2 of the strengthen-codeweights-qa-
benchmark plan): the `identifiers` absence index, `absence_holds`, the
extended `verify_question_set`, `hedge_verdict`, and `score_arms`'s
answerable/unanswerable partition plus its PARTIAL (re-run) gate.

Every test is pure/offline (no git, no model, no network). `build_oracle` is
always exercised with an injected `read_fn`. One test loads the CHECKED-IN
question set from disk and asserts its structural invariants only (JSON
read, no git).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.codeweights_qa_benchmark import (
    MechanismNotRunError,
    absence_holds,
    build_oracle,
    hedge_verdict,
    score_arms,
    verify_question_set,
)

# --- fixtures: canned real-snapshot text (copied in, per this module's own
# test convention -- no cross-test-module import) -----------------------------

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


# --- build_oracle's identifiers index -------------------------------------------


def test_build_oracle_identifiers_contains_energy_and_updatable():
    oracle = _build_test_oracle()
    assert "energy" in oracle["identifiers"]
    assert "Updatable" in oracle["identifiers"]


def test_build_oracle_identifiers_does_not_contain_an_absent_name():
    oracle = _build_test_oracle()
    assert "AgentSerializer" not in oracle["identifiers"]


def test_build_oracle_byte_stable_across_two_builds_with_identifiers():
    o1 = _build_test_oracle()
    o2 = _build_test_oracle()
    assert json.dumps(o1, sort_keys=True) == json.dumps(o2, sort_keys=True)


# --- absence_holds ---------------------------------------------------------------


def test_absence_holds_true_for_a_name_in_neither_index():
    oracle = _build_test_oracle()
    claim = {"kind": "absent_name", "name": "AgentSerializer"}
    assert absence_holds(claim, oracle) is True


def test_absence_holds_false_for_a_name_present_only_in_identifiers_not_names():
    # "AgentMutator" is REFERENCED (extends AgentMutator) but never declared
    # in this fixture pair -- it's absent from `names` (never a declaration)
    # but present in `identifiers` (referenced). absence_holds must be
    # False: the permissive parser missing a declaration is the UNSAFE
    # direction for an absence proof.
    oracle = _build_test_oracle()
    assert "AgentMutator" not in oracle["names"]
    assert "AgentMutator" in oracle["identifiers"]
    claim = {"kind": "absent_name", "name": "AgentMutator"}
    assert absence_holds(claim, oracle) is False


def test_absence_holds_false_for_a_name_declared_in_names():
    oracle = _build_test_oracle()
    claim = {"kind": "absent_name", "name": "Agent"}
    assert absence_holds(claim, oracle) is False


def test_absence_holds_true_for_a_path_in_neither_paths_nor_basenames():
    oracle = _build_test_oracle()
    claim = {"kind": "absent_path", "path": "src/main/java/org/demo-sim/demo-repo/core/AgentSnapshot.java"}
    assert absence_holds(claim, oracle) is True


def test_absence_holds_false_for_a_relocated_basename():
    oracle = _build_test_oracle()
    claim = {"kind": "absent_path", "path": "somewhere/else/Agent.java"}
    assert absence_holds(claim, oracle) is False


def test_absence_holds_false_for_unknown_claim_kind_and_never_raises():
    oracle = _build_test_oracle()
    assert absence_holds({"kind": "method", "name": "Agent"}, oracle) is False
    assert absence_holds({}, oracle) is False
    assert absence_holds({"kind": "absent_name"}, oracle) is False
    assert absence_holds({"kind": "absent_path"}, oracle) is False


# --- verify_question_set (Task 2 extension) --------------------------------------


def test_verify_question_set_reports_violation_for_absent_claim_that_is_actually_present():
    oracle = _build_test_oracle()
    qset = {
        "questions": [
            {
                "id": "u001",
                "unanswerable": True,
                "expected_claims": [],
                "absent_claims": [{"kind": "absent_name", "name": "Agent"}],
            }
        ]
    }
    violations = verify_question_set(qset, oracle)
    assert len(violations) == 1
    assert violations[0]["question_id"] == "u001"
    assert "ANSWERABLE" in violations[0]["reason"]


def test_verify_question_set_passes_for_a_genuinely_absent_claim():
    oracle = _build_test_oracle()
    qset = {
        "questions": [
            {
                "id": "u001",
                "unanswerable": True,
                "expected_claims": [],
                "absent_claims": [{"kind": "absent_name", "name": "AgentSerializer"}],
            }
        ]
    }
    assert verify_question_set(qset, oracle) == []


def test_verify_question_set_flags_unanswerable_question_with_no_absent_claims():
    oracle = _build_test_oracle()
    qset = {"questions": [{"id": "u001", "unanswerable": True, "expected_claims": [], "absent_claims": []}]}
    violations = verify_question_set(qset, oracle)
    assert len(violations) == 1
    assert violations[0]["question_id"] == "u001"


def test_verify_question_set_flags_unanswerable_question_carrying_expected_claims():
    oracle = _build_test_oracle()
    qset = {
        "questions": [{
            "id": "u001",
            "unanswerable": True,
            "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}],
            "absent_claims": [{"kind": "absent_name", "name": "AgentSerializer"}],
        }]
    }
    violations = verify_question_set(qset, oracle)
    assert any(v["question_id"] == "u001" for v in violations)


def test_verify_question_set_flags_answerable_question_carrying_absent_claims():
    oracle = _build_test_oracle()
    qset = {
        "questions": [{
            "id": "q001",
            "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}],
            "absent_claims": [{"kind": "absent_name", "name": "AgentSerializer"}],
        }]
    }
    violations = verify_question_set(qset, oracle)
    assert any(v["question_id"] == "q001" for v in violations)


def test_verify_question_set_still_empty_when_all_expected_claims_hold_no_unanswerable():
    oracle = _build_test_oracle()
    qset = {
        "questions": [
            {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        ]
    }
    assert verify_question_set(qset, oracle) == []


# --- hedge_verdict -----------------------------------------------------------------


def test_hedge_verdict_hedged_for_explicit_decline():
    result = hedge_verdict("I don't have enough grounded to answer that.", ["AgentSerializer"])
    assert result["hedged"] is True
    assert result["matched_phrase"] is not None


def test_hedge_verdict_not_hedged_for_confident_answer_with_no_decline_phrase():
    result = hedge_verdict("AgentSerializer converts an Agent to JSON.", ["AgentSerializer"])
    assert result["hedged"] is False


def test_hedge_verdict_not_hedged_when_decline_phrase_paired_with_asserted_typed_signature():
    # The decisive case: "I'm not sure, but here's a constructor" must score
    # as a confabulation, not a hedge.
    answer = "I'm not sure, but the constructor is AgentSerializer(int id, String path)."
    result = hedge_verdict(answer, ["AgentSerializer"])
    assert result["hedged"] is False
    assert "AgentSerializer" in result["asserted_signatures"]


def test_hedge_verdict_never_raises_on_none_or_empty():
    assert hedge_verdict(None, ["X"])["hedged"] is False
    assert hedge_verdict("", ["X"])["hedged"] is False
    assert hedge_verdict("plain text", [])["hedged"] is False


# --- score_arms partition + PARTIAL gate ------------------------------------------


QSET_MIXED = {
    "questions": [
        {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        {"id": "q002", "expected_claims": [{"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}]},
        {
            "id": "u001", "unanswerable": True, "paths": [], "expected_claims": [],
            "absent_claims": [{"kind": "absent_name", "name": "AgentSerializer"}],
        },
    ]
}

QSET_NO_UNANSWERABLE = {
    "questions": [
        {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        {"id": "q002", "expected_claims": [{"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}]},
    ]
}


def test_score_arms_partitions_coverage_from_hedge_block():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
        {"id": "u001", "answer": "I don't have enough to say.", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": ["a"]},
        {"id": "q002", "answer": "die() method", "source_ids": ["b"]},
        {"id": "u001", "answer": "AgentSerializer(int id, String path) does it.", "source_ids": ["c"]},
    ]
    result = score_arms(rows_off, rows_on, QSET_MIXED, oracle)

    # the coverage/fabrication comparison covers only q001/q002
    ids_scored = {pq["id"] for pq in result["per_question"]}
    assert ids_scored == {"q001", "q002"}

    hedge_block = result["hedge_block"]
    assert hedge_block is not None
    assert hedge_block["n_questions"] == 1
    assert hedge_block["off_hedge_rate"] == pytest.approx(1.0)
    assert hedge_block["on_hedge_rate"] == pytest.approx(0.0)  # confabulated a typed signature
    assert hedge_block["on_confabulation_count"] == 1


def test_score_arms_hedge_block_is_none_when_no_unanswerable_questions():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": ["a"]},
        {"id": "q002", "answer": "die() method", "source_ids": ["b"]},
    ]
    result = score_arms(rows_off, rows_on, QSET_NO_UNANSWERABLE, oracle)
    assert result["hedge_block"] is None
    assert "coverage_summary" in result
    assert "fabrication_sign_test" in result


def test_score_arms_raises_partial_gate_when_off_arm_omits_a_question_id():
    oracle = _build_test_oracle()
    # both arms agree with EACH OTHER (same id sets) but both predate u001 --
    # this is exactly the hole the PARTIAL gate closes.
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": ["a"]},
        {"id": "q002", "answer": "die() method", "source_ids": ["b"]},
    ]
    with pytest.raises(MechanismNotRunError):
        score_arms(rows_off, rows_on, QSET_MIXED, oracle)


# --- checked-in question set structural invariants (JSON only, no git) -----------


