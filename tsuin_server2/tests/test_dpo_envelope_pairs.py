"""DPO envelope-fix pair builder (quick task 260831-j7f).

Every fixture below is a REAL string a model produced, mined from a
committed `rlvr_toolcall_baseline.py --out` result JSON, cited by file and
`task_id` -- the same house rule `test_reward_tool_call.py` and
`test_reward_impossible_arm.py` follow ("Every fixture is a REAL string a
model produced ... An invented fixture would only prove the ladder matches
itself").

GPU-free, model-free, network-free.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training import dpo_envelope_pairs as depairs
from training.dataset_builder import is_wellformed_row
from training.reward import ToolCallReward
from training.rlvr_toolcall_corpus import build_prompt
from twin import toolcall


@pytest.fixture
def reward():
    return ToolCallReward()


# --- (1) STORED_COMPLETION_CAP still matches the harness -------------------


def test_stored_completion_cap_matches_harness():
    baseline_src = (Path(__file__).resolve().parent.parent
                    / "training" / "rlvr_toolcall_baseline.py").read_text(encoding="utf-8")
    assert "completion[:600]" in baseline_src, (
        "rlvr_toolcall_baseline.run no longer slices completion[:600] -- "
        "STORED_COMPLETION_CAP has drifted apart from the harness it mirrors"
    )
    assert depairs.STORED_COMPLETION_CAP == 600


# --- (2) wrap_call turns a real lenient string into one scoring strict -----


def test_wrap_call_json_payload_scores_strict(reward):
    # provenance: quick/260824-tlv-.../eval-64-botharms-from-v6.json :: nat-02
    # (arm=natural, rung=lenient, offered=['read_file'])
    rejected = '{"name": "read_file", "arguments": {"file_path": "project/license.txt"}}'
    known = {"read_file"}
    label = json.dumps(sorted(known))

    assert reward.rung(rejected, label) == "lenient"

    chosen = depairs.wrap_call(rejected, known)
    assert chosen is not None
    assert chosen == (
        '<tool_call>\n{"name": "read_file", "arguments": '
        '{"file_path": "project/license.txt"}}\n</tool_call>'
    )
    assert reward.rung(chosen, label) == "strict"


# --- (3) wrap_call normalises a Python-repr payload to JSON ----------------


def test_wrap_call_normalises_python_repr_to_json(reward):
    # provenance: quick/260830-dvo-localize-tool-calling-by-depth-v6-lesion/
    # lesion-keep-12-15-r1.json :: nat-02 (arm=natural, rung=lenient,
    # offered=['read_file'])
    rejected = "{'name':'read_file', 'arguments': {'file_path': 'project/license.txt'}}"
    known = {"read_file"}
    label = json.dumps(sorted(known))

    assert reward.rung(rejected, label) == "lenient"

    chosen = depairs.wrap_call(rejected, known)
    assert chosen is not None
    # A leftover Python-repr payload (single quotes) inside the envelope
    # would score strict_malformed, not strict -- the wrap would look done
    # and be wrong. json.dumps normalisation is what makes it real JSON.
    assert "'" not in chosen
    assert '"name": "read_file"' in chosen
    assert reward.rung(chosen, label) == "strict"


# --- (4) minimality: chosen and rejected differ ONLY by the wrapper --------


def test_minimal_diff_recovers_identical_residual():
    # Same fixture as test 2 -- clean, no surrounding prose or reasoning, so
    # the residual on both sides is the empty string.
    rejected = '{"name": "read_file", "arguments": {"file_path": "project/license.txt"}}'
    known = {"read_file"}
    chosen = depairs.wrap_call(rejected, known)
    assert chosen is not None
    assert depairs._minimal_diff(rejected, chosen, known)

    _, chosen_residual, _, _, _ = toolcall.parse_tool_calls(chosen, known_names=known)
    _, rejected_residual, _, _ = toolcall.recover_tool_calls(rejected, known_names=known)
    assert chosen_residual == rejected_residual == ""


def test_minimal_diff_rejects_a_mismatched_pair():
    # A synthetic mismatch (prose differs) must NOT pass minimality, proving
    # the check is not a tautology.
    rejected = '{"name": "read_file", "arguments": {"file_path": "a.txt"}}'
    chosen = '<tool_call>\n{"name": "read_file", "arguments": {"file_path": "a.txt"}}\n</tool_call> extra prose'
    known = {"read_file"}
    assert not depairs._minimal_diff(rejected, chosen, known)


# --- (5) no emitted row carries a held-out task_id or the impossible_none arm




# --- (6) prompt-shape identity ----------------------------------------------




# --- (7) counter-pair polarity ----------------------------------------------


def test_counter_pair_polarity_rejected_calls_chosen_does_not():
    # provenance (rejected, calls): quick/260824-tlv-.../baseline-v6-l4.json
    # :: neg-03 (arm=no_tool_needed, rung=lenient, offered includes list_dir)
    rejected = '<code>\n{"name": "list_dir", "arguments": {"path": "/usr/share/dict"}}</code>'
    # provenance (chosen, does not call): quick/260824-tlv-.../eval-64-v6-full.json
    # :: neg-16 (arm=no_tool_needed, rung=nothing)
    chosen = '<think>Generated with MLOps Toolkit version 1.0.0-rc1-777b2f5'

    assert depairs._has_call(rejected) is True
    assert depairs._has_call(chosen) is False




# --- (8) the ratio lands within tolerance -----------------------------------




# --- extra: the build is deterministic (no RNG anywhere in the pipeline) ---


def test_build_pairs_is_deterministic():
    pairs_a, manifest_a = depairs.build_pairs()
    pairs_b, manifest_b = depairs.build_pairs()
    assert pairs_a == pairs_b
    assert manifest_a == manifest_b
