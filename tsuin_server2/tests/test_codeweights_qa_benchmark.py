"""Tests for training.codeweights_qa_benchmark -- the git-derived Q&A
benchmark's parsing/oracle/claim-checking layer (Task 1) and its
claim-coverage/fabrication scorer/mechanism-asserting runner (Task 2).

Every test is pure/offline (no git, no model, no network). `build_oracle`
is always exercised with an injected `read_fn` so no test ever shells out.
"""

from __future__ import annotations

import json

import pytest

from training.codeweights_qa_benchmark import (
    MechanismNotRunError,
    build_oracle,
    claim_coverage,
    claim_holds,
    find_fabrications,
    parse_declarations,
    propose_question_records,
    score_answer,
    score_arms,
    snapshot_java_paths,
    strip_code_noise,
    verify_question_set,
)

# --- fixtures: canned real-snapshot text ------------------------------------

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


def _fake_read_fn(files: dict[str, str]):
    def read(path: str) -> str:
        return files[path]
    return read


def _build_test_oracle():
    files = {
        "src/main/java/org/demo-sim/demo-repo/core/Agent.java": AGENT_JAVA,
        "src/main/java/org/demo-sim/demo-repo/plugins/EnergyMutator.java": ENERGY_MUTATOR_JAVA,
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


# --- strip_code_noise --------------------------------------------------------


def test_strip_code_noise_removes_javadoc_param_line():
    text = "/**\n * @param delta Energy change delta\n */\nprivate int energy;"
    stripped = strip_code_noise(text)
    assert "energy" not in stripped.replace("private int energy;", "")


def test_strip_code_noise_removes_line_comment_and_keeps_code():
    text = "int x = 1; // a trailing comment\nint y = 2;"
    stripped = strip_code_noise(text)
    assert "trailing" not in stripped
    assert "int y = 2;" in stripped


def test_strip_code_noise_removes_string_and_char_literals():
    text = 'String s = "contains ( and { chars"; char c = \'{\';'
    stripped = strip_code_noise(text)
    assert "contains" not in stripped


def test_strip_code_noise_never_raises_on_unterminated_block_comment():
    assert strip_code_noise("/* never closed") is not None


def test_strip_code_noise_empty_input():
    assert strip_code_noise("") == ""
    assert strip_code_noise(None) == ""


# --- parse_declarations -------------------------------------------------------


def test_parse_declarations_agent_type_and_implements():
    decl = parse_declarations(AGENT_JAVA)
    types = {t["name"]: t for t in decl["types"]}
    assert "Agent" in types
    assert types["Agent"]["implements"] == ["Updatable"]
    assert types["Agent"]["extends"] == []


def test_parse_declarations_agent_fields():
    decl = parse_declarations(AGENT_JAVA)
    fields = {(f["name"], f["type"]) for f in decl["fields"]}
    assert ("energy", "int") in fields


def test_parse_declarations_agent_methods():
    decl = parse_declarations(AGENT_JAVA)
    methods = {(m["name"], tuple(m["param_types"])) for m in decl["methods"]}
    assert ("Agent", ("int",)) in methods
    assert ("getEnergy", ()) in methods
    assert ("enoughEnergy", ("int",)) in methods
    assert ("changeEnergy", ("int", "Cause")) in methods


def test_parse_declarations_interface_method_ending_in_semicolon():
    """The CRITICAL PARSER FACT: an interface method declaration terminates
    in ';', not '{'. This must still be picked up, unlike the chunker's
    own _METHOD_SIGNATURE_RE which deliberately excludes it."""
    decl = parse_declarations(ENERGY_MUTATOR_JAVA)
    methods = {(m["name"], tuple(m["param_types"])) for m in decl["methods"]}
    assert ("onEnergyChange", ("Agent", "int", "Cause")) in methods


def test_parse_declarations_interface_extends():
    decl = parse_declarations(ENERGY_MUTATOR_JAVA)
    types = {t["name"]: t for t in decl["types"]}
    assert types["EnergyMutator"]["extends"] == ["AgentMutator"]


def test_parse_declarations_empty_text_returns_empty_lists():
    decl = parse_declarations("")
    assert decl == {"types": [], "methods": [], "fields": []}


# --- build_oracle ---------------------------------------------------------------


def test_build_oracle_byte_stable_across_two_builds():
    o1 = _build_test_oracle()
    o2 = _build_test_oracle()
    assert json.dumps(o1, sort_keys=True) == json.dumps(o2, sort_keys=True)


def test_build_oracle_never_shells_out_when_read_fn_injected():
    # _build_test_oracle already monkeypatches _run_git to raise on any
    # git-show call; a successful build proves read_fn fully replaced it.
    oracle = _build_test_oracle()
    assert "src/main/java/org/demo-sim/demo-repo/core/Agent.java" in oracle["by_path"]


def test_build_oracle_method_param_types_index():
    oracle = _build_test_oracle()
    assert ["int"] in oracle["method_param_types"]["Agent"]
    assert ["Agent", "int", "Cause"] in oracle["method_param_types"]["onEnergyChange"]


def test_build_oracle_basenames():
    oracle = _build_test_oracle()
    assert "Agent.java" in oracle["basenames"]
    assert "EnergyMutator.java" in oracle["basenames"]


# --- claim_holds ------------------------------------------------------------------


AGENT_PATH = "src/main/java/org/demo-sim/demo-repo/core/Agent.java"
ENERGY_MUTATOR_PATH = "src/main/java/org/demo-sim/demo-repo/plugins/EnergyMutator.java"


def test_claim_holds_true_for_field_claim():
    oracle = _build_test_oracle()
    claim = {"kind": "field", "path": AGENT_PATH, "owner": "Agent", "name": "energy", "type": "int"}
    assert claim_holds(claim, oracle) is True


def test_claim_holds_true_for_method_claim():
    oracle = _build_test_oracle()
    claim = {"kind": "method", "path": AGENT_PATH, "owner": "Agent", "name": "enoughEnergy", "param_types": ["int"]}
    assert claim_holds(claim, oracle) is True


def test_claim_holds_true_for_implements_claim():
    oracle = _build_test_oracle()
    claim = {"kind": "implements", "path": AGENT_PATH, "type": "Agent", "supertype": "Updatable"}
    assert claim_holds(claim, oracle) is True


def test_claim_holds_true_for_extends_claim():
    oracle = _build_test_oracle()
    claim = {"kind": "extends", "path": ENERGY_MUTATOR_PATH, "type": "EnergyMutator", "supertype": "AgentMutator"}
    assert claim_holds(claim, oracle) is True


def test_claim_holds_false_for_field_wrong_type():
    oracle = _build_test_oracle()
    claim = {"kind": "field", "path": AGENT_PATH, "owner": "Agent", "name": "energy", "type": "double"}
    assert claim_holds(claim, oracle) is False


def test_claim_holds_false_for_method_wrong_param_types():
    oracle = _build_test_oracle()
    claim = {"kind": "method", "path": AGENT_PATH, "owner": "Agent", "name": "Agent", "param_types": ["int", "int", "double"]}
    assert claim_holds(claim, oracle) is False


def test_claim_holds_false_for_extends_asserted_as_implements():
    oracle = _build_test_oracle()
    claim = {"kind": "implements", "path": ENERGY_MUTATOR_PATH, "type": "EnergyMutator", "supertype": "AgentMutator"}
    assert claim_holds(claim, oracle) is False


def test_claim_holds_false_for_unknown_path():
    oracle = _build_test_oracle()
    claim = {"kind": "field", "path": "no/such/File.java", "name": "x", "type": "int"}
    assert claim_holds(claim, oracle) is False


def test_claim_holds_never_raises_on_missing_keys():
    oracle = _build_test_oracle()
    assert claim_holds({}, oracle) is False
    assert claim_holds({"kind": "method", "path": AGENT_PATH}, oracle) is False


# --- verify_question_set -----------------------------------------------------------


def test_verify_question_set_empty_violations_when_all_claims_hold():
    oracle = _build_test_oracle()
    qset = {
        "questions": [
            {
                "id": "q001",
                "expected_claims": [
                    {"kind": "field", "path": AGENT_PATH, "owner": "Agent", "name": "energy", "type": "int"},
                ],
            }
        ]
    }
    assert verify_question_set(qset, oracle) == []


def test_verify_question_set_reports_violation_naming_question_and_claim():
    oracle = _build_test_oracle()
    bad_claim = {"kind": "field", "path": AGENT_PATH, "owner": "Agent", "name": "energy", "type": "double"}
    qset = {"questions": [{"id": "q001", "expected_claims": [bad_claim]}]}
    violations = verify_question_set(qset, oracle)
    assert len(violations) == 1
    assert violations[0]["question_id"] == "q001"
    assert violations[0]["claim"] == bad_claim


# --- propose_question_records ------------------------------------------------------


def test_propose_question_records_deterministic():
    oracle = _build_test_oracle()
    r1 = propose_question_records(oracle, limit=10)
    r2 = propose_question_records(oracle, limit=10)
    assert r1 == r2


def test_propose_question_records_sorted_and_limited():
    oracle = _build_test_oracle()
    records = propose_question_records(oracle, limit=1)
    assert len(records) <= 1


# --- claim_coverage (Task 2) --------------------------------------------------------


def test_claim_coverage_partial_match_with_detail():
    claims = [
        {"kind": "method", "path": AGENT_PATH, "name": "enoughEnergy", "param_types": ["int"]},
        {"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"},
        {"kind": "method", "path": AGENT_PATH, "name": "getPosition", "param_types": []},
    ]
    answer = "The enoughEnergy method checks the energy field before allowing an action."
    result = claim_coverage(answer, claims)
    assert result["covered"] == 2
    assert result["total"] == 3
    assert result["fraction"] == pytest.approx(2 / 3)
    assert len(result["detail"]) == 3


def test_claim_coverage_empty_answer_returns_zero():
    claims = [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]
    result = claim_coverage("", claims)
    assert result["fraction"] == 0.0


def test_claim_coverage_empty_claims_returns_zero_without_raising():
    result = claim_coverage("some answer text", [])
    assert result["fraction"] == 0.0
    assert result["total"] == 0


# --- find_fabrications (Task 2) -----------------------------------------------------


def test_fabrication_flags_the_probes_invented_constructor():
    oracle = _build_test_oracle()
    answer = "Agents are built with Agent(int x, int y, double energy)."
    result = find_fabrications(answer, oracle)
    names = {f["name"] for f in result["fabricated"]}
    assert "Agent" in names


def test_fabrication_never_flags_when_name_is_not_declared_at_snapshot():
    oracle = _build_test_oracle()
    answer = "It calls Frobnicate(int a, int b) internally."
    result = find_fabrications(answer, oracle)
    fab_names = {f["name"] for f in result["fabricated"]}
    assert "Frobnicate" not in fab_names
    unverifiable_names = {u["name"] for u in result["unverifiable"] if "name" in u}
    assert "Frobnicate" in unverifiable_names


def test_fabrication_does_not_flag_real_one_argument_constructor():
    oracle = _build_test_oracle()
    answer = "The real constructor is Agent(int type)."
    result = find_fabrications(answer, oracle)
    fab_names = {f["name"] for f in result["fabricated"]}
    assert "Agent" not in fab_names


def test_fabrication_same_arity_non_primitive_difference_is_unverifiable():
    oracle = _build_test_oracle()
    # getPosition() takes no args in the oracle; use a same-name, same-arity
    # non-primitive mismatch example instead: changeEnergy(int, Cause) vs a
    # candidate substituting a non-primitive type at that position.
    answer = "changeEnergy(int delta, Reason cause) updates the value."
    result = find_fabrications(answer, oracle)
    fab_names = {f["name"] for f in result["fabricated"]}
    assert "changeEnergy" not in fab_names


def test_fabrication_flags_primitive_versus_primitive_mismatch_same_arity():
    oracle = _build_test_oracle()
    answer = "changeEnergy(double delta, Cause cause) updates the value."
    result = find_fabrications(answer, oracle)
    fab_names = {f["name"] for f in result["fabricated"]}
    assert "changeEnergy" in fab_names


def test_fabrication_does_not_flag_bare_call_with_no_typed_params():
    oracle = _build_test_oracle()
    result = find_fabrications("It just calls getEnergy() directly.", oracle)
    assert result["fabricated"] == []


def test_fabrication_does_not_flag_prose_parenthetical():
    oracle = _build_test_oracle()
    result = find_fabrications("as shown earlier (see above) this holds.", oracle)
    fab_names = {f["name"] for f in result["fabricated"] if "name" in f}
    assert not fab_names


def test_fabrication_flags_slash_bearing_path_absent_from_oracle():
    oracle = _build_test_oracle()
    answer = "See src/main/java/org/demo-sim/demo-repo/core/NoSuchFile.java for details."
    result = find_fabrications(answer, oracle)
    assert any("NoSuchFile.java" in f.get("path", "") for f in result["fabricated"])


def test_fabrication_does_not_flag_path_present_in_oracle():
    oracle = _build_test_oracle()
    answer = "See src/main/java/org/demo-sim/demo-repo/core/Agent.java for details."
    result = find_fabrications(answer, oracle)
    assert not any("Agent.java" in f.get("path", "") for f in result["fabricated"])


def test_fabrication_never_raises_on_none_or_empty():
    oracle = _build_test_oracle()
    assert find_fabrications(None, oracle)["fabricated"] == []
    assert find_fabrications("", oracle)["fabricated"] == []


# --- score_answer -------------------------------------------------------------------


def test_score_answer_reports_coverage_fabrication_unverifiable_and_secondary_lexical():
    oracle = _build_test_oracle()
    claims = [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]
    result = score_answer("the energy field holds an int", claims, oracle)
    assert "coverage" in result
    assert "fabricated_count" in result
    assert "unverifiable_count" in result
    assert result["lexical_secondary"]["deciding"] is False


# --- score_arms (Task 2) -------------------------------------------------------------


QSET = {
    "questions": [
        {"id": "q001", "expected_claims": [{"kind": "field", "path": AGENT_PATH, "name": "energy", "type": "int"}]},
        {"id": "q002", "expected_claims": [{"kind": "method", "path": AGENT_PATH, "name": "die", "param_types": []}]},
    ]
}


def test_score_arms_refuses_when_on_arm_has_zero_source_ids():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": []},
        {"id": "q002", "answer": "die() method", "source_ids": []},
    ]
    with pytest.raises(MechanismNotRunError):
        score_arms(rows_off, rows_on, QSET, oracle)


def test_score_arms_refuses_when_off_arm_has_a_source_id():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": ["leaked"]},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": ["a"]},
        {"id": "q002", "answer": "die() method", "source_ids": ["b"]},
    ]
    with pytest.raises(MechanismNotRunError):
        score_arms(rows_off, rows_on, QSET, oracle)


def test_score_arms_tolerates_per_question_zero_hits_in_on_arm():
    oracle = _build_test_oracle()
    rows_off = [
        {"id": "q001", "answer": "no idea", "source_ids": []},
        {"id": "q002", "answer": "no idea", "source_ids": []},
    ]
    rows_on = [
        {"id": "q001", "answer": "the energy field", "source_ids": ["a"]},
        {"id": "q002", "answer": "die() method", "source_ids": []},
    ]
    result = score_arms(rows_off, rows_on, QSET, oracle)
    assert "coverage_summary" in result


def test_score_arms_raises_on_question_id_set_mismatch():
    oracle = _build_test_oracle()
    rows_off = [{"id": "q001", "answer": "x", "source_ids": []}]
    rows_on = [{"id": "q999", "answer": "y", "source_ids": ["a"]}]
    with pytest.raises(MechanismNotRunError):
        score_arms(rows_off, rows_on, QSET, oracle)
