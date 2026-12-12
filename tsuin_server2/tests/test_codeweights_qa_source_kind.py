"""Tests for the shared source-kind classifier added to
training.codeweights_qa_benchmark (quick task 260808-o64).

THE DEFECT THIS MODULE PINS: the disabled-arm mechanism gate in
`score_arms` refused when the OFF arm carried ANY `source_ids`. But
CodeWeights grounding is ADDITIVE -- `twin/harness.py` merges fast-weights
hits alongside pre-existing FOOTPRINT grounding, and the footprint block is
gated on its own switch, never on the fast-weights kill-switch. So the OFF
arm legitimately carries footprint sources and always will. The live
32-question run proves the arms DID differ correctly:

    OFF : 28 footprint ids, 0 chunk-store ids
    ON  : the SAME 28 footprint ids, PLUS 48 chunk-store ids

...and that legitimate configuration is exactly what the old gate refused.

This module adds one shared classifier, `classify_source_id`, plus one
shared predicate, `is_possible_codeweights_source_id`, and pins that ALL
THREE mechanism gates -- the disabled-arm gate inside `score_arms`,
`assert_enabled_arm_has_hits`, and `assert_oracle_arm_is_oracle` -- read
from them, so the three can never drift apart.

Every test here is OFFLINE: fixture-based, deterministic, no model load,
no network, no git shell-out (the one helper that needs an oracle
monkeypatches the module's single git seam, mirroring
tests/test_codeweights_qa_oracle_arm.py's own convention).
"""

from __future__ import annotations

import pytest

from training.codeweights_qa_benchmark import (
    MechanismNotRunError,
    ORACLE_SOURCE_MARKER,
    SOURCE_KIND_CODEWEIGHTS,
    SOURCE_KIND_FOOTPRINT,
    SOURCE_KIND_ORACLE,
    SOURCE_KIND_UNKNOWN,
    assert_enabled_arm_has_hits,
    assert_oracle_arm_is_oracle,
    build_oracle,
    classify_source_id,
    is_possible_codeweights_source_id,
    score_arms,
)

# --- fixtures: canned real-snapshot text (copied in, per the repository's
# own test-convention discipline -- no cross-test-module import; mirrors
# tests/test_codeweights_qa_oracle_arm.py's identical fixture pair) -----------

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


QSET = {
    "questions": [
        {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        {"id": "q002", "expected_claims": [{"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}]},
    ]
}

# --- module-level fixture ids, from the REAL shapes -----------------------

_SIM_REPO = "demo-org/demo-repo"  # the simulation project this benchmark targets
_RL_REPO = "example-org/twin-rlpf"  # a reinforcement-learning side project

# The chunk-store form returns its stored source string byte-for-byte: a
# bare repo-relative path, or "{path}:{method_name}" for a per-method
# chunk.
CHUNK_STORE_PLAIN_PATH_ID = AGENT_PATH
CHUNK_STORE_SYMBOL_ID = f"{ENERGY_MUTATOR_PATH}:onEnergyChange"

# The site ingest layer's pull-request namespace form and matching full PR
# URL, and the bare repository namespace form for a different, unrelated
# repository -- all footprint-shaped, none of them chunk-store ids.
FOOTPRINT_PR_NAMESPACE_ID = f"pr:{_SIM_REPO}#42"
FOOTPRINT_PR_URL_ID = f"https://github.com/{_SIM_REPO}/pull/42"
FOOTPRINT_REPO_NAMESPACE_ID = f"repo:{_RL_REPO}"

# The local corpus retriever's three documented shapes.
RETRIEVAL_PROFILE_ID = "profile.md"
RETRIEVAL_SKILL_ID = "skill:java-refactor"
RETRIEVAL_COMMIT_ID = "commit:4b83537"

# Unclassifiable inputs: ambiguity must refuse, never silently pass as
# either footprint or CodeWeights.
UNCLASSIFIABLE_IDS = ("opaque-word", "", None, "   ", "/" + CHUNK_STORE_PLAIN_PATH_ID)


# --- A. CLASSIFIER, on real shapes -----------------------------------------


def test_classify_chunk_store_plain_path_is_codeweights():
    assert classify_source_id(CHUNK_STORE_PLAIN_PATH_ID) == SOURCE_KIND_CODEWEIGHTS


def test_classify_chunk_store_symbol_suffixed_path_is_codeweights():
    # the suffixed form is the one a naive colon-split would misread as a
    # namespace -- assert it explicitly, not just the plain path above.
    assert classify_source_id(CHUNK_STORE_SYMBOL_ID) == SOURCE_KIND_CODEWEIGHTS


def test_classify_footprint_shapes_are_footprint():
    for sid in (FOOTPRINT_PR_NAMESPACE_ID, FOOTPRINT_PR_URL_ID, FOOTPRINT_REPO_NAMESPACE_ID):
        assert classify_source_id(sid) == SOURCE_KIND_FOOTPRINT


def test_classify_local_corpus_retriever_shapes_are_footprint_too():
    for sid in (RETRIEVAL_PROFILE_ID, RETRIEVAL_SKILL_ID, RETRIEVAL_COMMIT_ID):
        assert classify_source_id(sid) == SOURCE_KIND_FOOTPRINT


def test_classify_oracle_marked_id_is_oracle_not_codeweights_even_though_path_shaped():
    oracle_id = f"{ORACLE_SOURCE_MARKER}{CHUNK_STORE_PLAIN_PATH_ID}#0"
    assert classify_source_id(oracle_id) == SOURCE_KIND_ORACLE


def test_classify_unclassifiable_inputs_are_unknown():
    for sid in UNCLASSIFIABLE_IDS:
        assert classify_source_id(sid) == SOURCE_KIND_UNKNOWN


def test_is_possible_codeweights_source_id_walks_every_fixture_list():
    # One test that walks the fixture lists, so adding a shape to a list
    # cannot leave the predicate untested. False for every footprint-kind
    # input; True for CodeWeights, oracle, AND unknown inputs -- ambiguity
    # never silently passes as footprint.
    footprint_ids = (
        FOOTPRINT_PR_NAMESPACE_ID, FOOTPRINT_PR_URL_ID, FOOTPRINT_REPO_NAMESPACE_ID,
        RETRIEVAL_PROFILE_ID, RETRIEVAL_SKILL_ID, RETRIEVAL_COMMIT_ID,
    )
    non_footprint_ids = (
        CHUNK_STORE_PLAIN_PATH_ID, CHUNK_STORE_SYMBOL_ID,
        f"{ORACLE_SOURCE_MARKER}{CHUNK_STORE_PLAIN_PATH_ID}#0",
    ) + UNCLASSIFIABLE_IDS
    for sid in footprint_ids:
        assert is_possible_codeweights_source_id(sid) is False
    for sid in non_footprint_ids:
        assert is_possible_codeweights_source_id(sid) is True


# --- B. DISABLED-ARM GATE, through score_arms (not a private helper) -------


def test_disabled_arm_footprint_only_scores_without_refusing():
    # THE DEFECT THIS PLAN FIXES: a positive assertion, not an absence of
    # error.
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "not sure", "source_ids": [FOOTPRINT_PR_NAMESPACE_ID]},
        {"id": "q002", "answer": "not sure", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID]},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field",
         "source_ids": [FOOTPRINT_PR_NAMESPACE_ID, CHUNK_STORE_PLAIN_PATH_ID]},
        {"id": "q002", "answer": "the die method",
         "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID, CHUNK_STORE_SYMBOL_ID]},
    ]
    result = score_arms(rows_off, rows_on, QSET, oracle)
    assert isinstance(result, dict)
    assert "coverage_summary" in result


def test_disabled_arm_with_one_chunkstore_id_refuses_naming_row_and_source():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "not sure", "source_ids": [CHUNK_STORE_PLAIN_PATH_ID]},
        {"id": "q002", "answer": "not sure", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID]},
    ]
    rows_on = [
        {"id": "q001", "answer": "x", "source_ids": [CHUNK_STORE_PLAIN_PATH_ID]},
        {"id": "q002", "answer": "y", "source_ids": [CHUNK_STORE_SYMBOL_ID]},
    ]
    with pytest.raises(MechanismNotRunError) as exc_info:
        score_arms(rows_off, rows_on, QSET, oracle)
    message = str(exc_info.value)
    assert "q001" in message
    assert CHUNK_STORE_PLAIN_PATH_ID in message


def test_disabled_arm_with_unclassifiable_id_refuses_naming_the_id():
    # Ambiguity fails loud.
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "not sure", "source_ids": ["opaque-word"]},
        {"id": "q002", "answer": "not sure", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID]},
    ]
    rows_on = [
        {"id": "q001", "answer": "x", "source_ids": [CHUNK_STORE_PLAIN_PATH_ID]},
        {"id": "q002", "answer": "y", "source_ids": [CHUNK_STORE_SYMBOL_ID]},
    ]
    with pytest.raises(MechanismNotRunError) as exc_info:
        score_arms(rows_off, rows_on, QSET, oracle)
    assert "opaque-word" in str(exc_info.value)


def test_disabled_arm_with_oracle_marked_id_refuses():
    # An arm-file mixup, not a footprint merge.
    oracle = _build_test_oracle()
    oracle_id = f"{ORACLE_SOURCE_MARKER}{CHUNK_STORE_PLAIN_PATH_ID}#0"
    rows_off = [
        {"id": "q001", "answer": "not sure", "source_ids": [oracle_id]},
        {"id": "q002", "answer": "not sure", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID]},
    ]
    rows_on = [
        {"id": "q001", "answer": "x", "source_ids": [CHUNK_STORE_PLAIN_PATH_ID]},
        {"id": "q002", "answer": "y", "source_ids": [CHUNK_STORE_SYMBOL_ID]},
    ]
    with pytest.raises(MechanismNotRunError):
        score_arms(rows_off, rows_on, QSET, oracle)


# --- C. ENABLED-ARM GATE (assert_enabled_arm_has_hits, plus through score_arms) --


def test_assert_enabled_arm_has_hits_raises_on_footprint_only_rows():
    # THE NEW SILENT-ZERO CATCH: before this plan, these exact rows PASSED,
    # because the additive footprint merge made the raw source-id count
    # nonzero -- a completely dead retriever behind a live footprint would
    # have scored. After this plan it refuses.
    rows_on = [
        {"id": "q001", "source_ids": [FOOTPRINT_PR_NAMESPACE_ID]},
        {"id": "q002", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID]},
    ]
    with pytest.raises(MechanismNotRunError):
        assert_enabled_arm_has_hits(rows_on)


def test_assert_enabled_arm_has_hits_passes_with_footprint_plus_one_chunkstore_id():
    rows_on = [
        {"id": "q001", "source_ids": [FOOTPRINT_PR_NAMESPACE_ID]},
        {"id": "q002", "source_ids": [FOOTPRINT_REPO_NAMESPACE_ID, CHUNK_STORE_PLAIN_PATH_ID]},
    ]
    assert_enabled_arm_has_hits(rows_on)  # must not raise


def test_assert_enabled_arm_has_hits_passes_with_only_unclassifiable_ids():
    # Pins the deliberate direction of the shared predicate, and pins the
    # existing test modules whose fixtures rely on opaque single-letter
    # ON-arm ids ("a", "b", "c") still counting as possible hits.
    rows_on = [{"id": "q001", "source_ids": ["a"]}, {"id": "q002", "source_ids": ["b", "c"]}]
    assert_enabled_arm_has_hits(rows_on)  # must not raise


# --- D. ORACLE GATE (must not have been loosened) --------------------------


def test_assert_oracle_arm_is_oracle_passes_with_oracle_marked_ids():
    rows = [{"id": "q001", "source_ids": [f"{ORACLE_SOURCE_MARKER}{CHUNK_STORE_PLAIN_PATH_ID}#0"]}]
    assert_oracle_arm_is_oracle(rows)  # must not raise


def test_assert_oracle_arm_is_oracle_refuses_footprint_shaped_id():
    # Proves footprint tolerance did NOT leak into this gate through the
    # shared classifier.
    rows = [{"id": "q001", "source_ids": [FOOTPRINT_PR_NAMESPACE_ID]}]
    with pytest.raises(MechanismNotRunError):
        assert_oracle_arm_is_oracle(rows)


def test_assert_oracle_arm_is_oracle_refuses_chunkstore_shaped_id():
    rows = [{"id": "q001", "source_ids": [CHUNK_STORE_PLAIN_PATH_ID]}]
    with pytest.raises(MechanismNotRunError):
        assert_oracle_arm_is_oracle(rows)


# --- E. THE LIVE-CONFIGURATION REGRESSION (the point of the whole plan) ----


def _round_robin_assign(ids: list[str], n_rows: int) -> list[list[str]]:
    buckets: list[list[str]] = [[] for _ in range(n_rows)]
    for i, sid in enumerate(ids):
        buckets[i % n_rows].append(sid)
    return buckets


def test_real_measured_run_refuses_again_if_this_fails():
    """The live 32-question run this plan exists to unblock: OFF carries 28
    footprint ids and 0 chunk-store ids; ON carries the SAME 28 footprint
    ids PLUS 48 chunk-store ids, distributed round-robin. If this test ever
    fails, the real measured run refuses again."""
    oracle = _build_test_oracle()
    n_questions = 32
    qids = [f"q{idx:03d}" for idx in range(1, n_questions + 1)]

    questions = []
    for idx, qid in enumerate(qids):
        if idx % 2 == 0:
            claim = {"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}
        else:
            claim = {"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}
        questions.append({"id": qid, "expected_claims": [claim]})
    question_set = {"questions": questions}

    footprint_ids = [f"pr:{_SIM_REPO}#{i}" for i in range(28)]
    chunkstore_ids = [f"src/main/java/org/demo-sim/demo-repo/core/Synthetic{i}.java" for i in range(48)]

    footprint_buckets = _round_robin_assign(footprint_ids, n_questions)
    chunkstore_buckets = _round_robin_assign(chunkstore_ids, n_questions)

    rows_off = []
    rows_on = []
    for i, qid in enumerate(qids):
        off_sources = list(footprint_buckets[i])
        on_sources = list(footprint_buckets[i]) + list(chunkstore_buckets[i])
        rows_off.append({"id": qid, "answer": "off answer", "source_ids": off_sources})
        rows_on.append({"id": qid, "answer": "on answer", "source_ids": on_sources})

    # The fixture itself must match the live measurement, derived through
    # the classifier -- never from hardcoded fixture bookkeeping. This is
    # what makes this test a regression test of the CLASSIFIER, not of the
    # fixture arithmetic above.
    off_kinds = [classify_source_id(sid) for row in rows_off for sid in row["source_ids"]]
    on_kinds = [classify_source_id(sid) for row in rows_on for sid in row["source_ids"]]
    assert off_kinds.count(SOURCE_KIND_FOOTPRINT) == 28
    assert off_kinds.count(SOURCE_KIND_CODEWEIGHTS) == 0
    assert on_kinds.count(SOURCE_KIND_FOOTPRINT) == 28
    assert on_kinds.count(SOURCE_KIND_CODEWEIGHTS) == 48

    result = score_arms(rows_off, rows_on, question_set, oracle)
    assert "coverage_summary" in result
    assert "per_question" in result
    assert "fabrication_sign_test" in result
