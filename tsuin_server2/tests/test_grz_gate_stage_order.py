"""GPU-free regression tests for quick task 260901-grz's `grz_gates.py`:
stage ORDER (mirrors `test_9jq_gate_stage_order.py`'s own mock-based
pattern -- this bug class has appeared THREE times in this family: ora,
9jq's literal stage-order bug, d45's stage input-path-resolution variant),
the ARM B band classifier at its pre-registered boundaries, and the
`expected_lesion_touched` formula.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest \\
        tests/test_grz_gate_stage_order.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_GRZ_GATES_PATH = (
    _REPO_ROOT / ".planning" / "quick" / "260901-grz-grpo-re-run-at-matched-gen-cap-decision-"
    / "grz_gates.py"
)

pytestmark = pytest.mark.skipif(
    not _GRZ_GATES_PATH.is_file(),
    reason=f"grz_gates.py not found at {_GRZ_GATES_PATH} (quick task directory moved/archived?)",
)


@pytest.fixture()
def grz_gates(tmp_path, monkeypatch):
    """Import grz_gates.py fresh for each test (never reuse a cached module
    -- each test patches module-level functions and must not leak into
    others), with GRZ_RESULT_DIR redirected to a tmp dir so no test writes
    into the real quick-task result directory."""
    monkeypatch.setenv("GRZ_RESULT_DIR", str(tmp_path))
    monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")

    spec = importlib.util.spec_from_file_location(f"grz_gates_test_{id(tmp_path)}", _GRZ_GATES_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


# =============================================================================
# STAGE ORDER -- matches each box script's REAL phase order, not narrative numbering
# =============================================================================


def test_arm_a_stage_order_matches_box_script_phases(grz_gates):
    order = grz_gates._STAGE_ORDER_A
    assert order == ["preflight", "cap_assertion", "truncation", "mechanism", "verdict"]


def test_arm_b_stage_order_matches_box_script_phases(grz_gates):
    order = grz_gates._STAGE_ORDER_B
    assert order == ["preflight", "anchors", "halves", "verdict_halves", "quarters"]


def test_arm_a_stop_after_cap_assertion_never_calls_truncation_or_mechanism(grz_gates, tmp_path):
    """THE regression pin for ARM A: a `--stop-after cap_assertion`
    invocation runs at the box script's PHASE 1, BEFORE any GPU time --
    `gate_truncation` and `gate_mechanism` read artifacts
    (grz-trunc-*.json, grz-mech-a.json) that cannot exist yet."""
    fake_preflight = {
        "source_sha256": {"x": "a" * 64}, "free_disk_gb": 17, "base_dir": "/home/x/out/d45/base-d45-sft",
        "train_gen_min": 256, "train_gen_max": 257,
        "sampler_values": [256], "sampler_values_min": 256, "sampler_values_max": 256,
        "eval_max_new_tokens": 256,
    }

    def _truncation_must_not_be_called(*_a, **_k):
        raise AssertionError("gate_truncation() called during --stop-after cap_assertion")

    def _mechanism_must_not_be_called(*_a, **_k):
        raise AssertionError("gate_mechanism() called during --stop-after cap_assertion")

    with mock.patch.object(grz_gates, "gate_preflight", return_value=fake_preflight), \
         mock.patch.object(grz_gates, "gate_truncation", side_effect=_truncation_must_not_be_called) as trunc_mock, \
         mock.patch.object(grz_gates, "gate_mechanism", side_effect=_mechanism_must_not_be_called) as mech_mock:
        rc = grz_gates.main(["--arm", "a", "--stop-after", "cap_assertion"])

    assert rc == 0
    trunc_mock.assert_not_called()
    mech_mock.assert_not_called()

    result = json.loads((tmp_path / "grz-a-verdict.json").read_text(encoding="utf-8"))
    assert result["halted_at"] is None
    assert "cap_assertion" in result


def test_arm_b_stop_after_anchors_never_calls_halves_or_verdict(grz_gates, tmp_path):
    """THE regression pin for ARM B: a `--stop-after anchors` invocation
    runs after only the first 8 of 12 interleaved evals -- the 8 half-window
    eval JSONs and the committed-anchor 4v4 permutation test are not
    reachable yet."""
    fake_preflight = {
        "source_sha256": {"x": "a" * 64}, "free_disk_gb": 40,
        "v6_path": "/tmp/adapters/v6", "v6_adapter_sha256": "b" * 64,
    }
    fake_anchors = {
        "zeroed_called": [22, 21], "mean_zeroed": 21.5, "v6_called": [12, 11], "mean_v6": 11.5,
        "zeroed_drift_ok": True, "v6_drift_ok": True, "anchors_reusable": True,
    }

    def _halves_must_not_be_called(*_a, **_k):
        raise AssertionError("gate_halves() called during --stop-after anchors")

    def _verdict_halves_must_not_be_called(*_a, **_k):
        raise AssertionError("gate_verdict_halves() called during --stop-after anchors")

    with mock.patch.object(grz_gates, "gate_preflight", return_value=fake_preflight), \
         mock.patch.object(grz_gates, "gate_anchors", return_value=fake_anchors), \
         mock.patch.object(grz_gates, "gate_halves", side_effect=_halves_must_not_be_called) as halves_mock, \
         mock.patch.object(grz_gates, "gate_verdict_halves",
                            side_effect=_verdict_halves_must_not_be_called) as verdict_mock:
        rc = grz_gates.main(["--arm", "b", "--stop-after", "anchors"])

    assert rc == 0
    halves_mock.assert_not_called()
    verdict_mock.assert_not_called()


def test_arm_b_quarters_only_reached_on_localised_reading(grz_gates, tmp_path):
    """`gate_quarters` must be reachable in a full ARM B run (no
    --stop-after) but must SKIP its own body (not raise, not run evals) when
    the pre-registered reading is not LOCALISED -- the stop rule IS the
    result."""
    fake_preflight = {
        "source_sha256": {"x": "a" * 64}, "free_disk_gb": 40,
        "v6_path": "/tmp/adapters/v6", "v6_adapter_sha256": "b" * 64,
    }
    fake_anchors = {"anchors_reusable": True}
    fake_halves = {"low_called": [20, 21, 20, 21], "high_called": [20, 21, 20, 21]}
    fake_verdict_halves = {
        "reading": "NEITHER", "run_quarters": False,
        "band_low": "NEAR-ANCHOR", "band_high": "NEAR-ANCHOR",
    }

    with mock.patch.object(grz_gates, "gate_preflight", return_value=fake_preflight), \
         mock.patch.object(grz_gates, "gate_anchors", return_value=fake_anchors), \
         mock.patch.object(grz_gates, "gate_halves", return_value=fake_halves), \
         mock.patch.object(grz_gates, "gate_verdict_halves", return_value=fake_verdict_halves):
        rc = grz_gates.main(["--arm", "b"])

    assert rc == 0
    result = json.loads((tmp_path / "grz-b-verdict.json").read_text(encoding="utf-8"))
    assert result["quarters"]["skipped"] is True
    assert result["quarters"]["quarters_skipped_by_prereg"] == "NEITHER"


# =============================================================================
# ARM B BAND CLASSIFIER -- boundaries fixed in <pre_registration>
# =============================================================================


def test_band_classifier_boundaries(grz_gates):
    assert grz_gates.MATERIAL_MAX == pytest.approx(16.65)
    assert grz_gates.NEAR_ANCHOR_MIN == pytest.approx(19.08)

    # exactly AT the boundary
    assert grz_gates.classify_band(16.65) == "MATERIAL"
    assert grz_gates.classify_band(19.08) == "NEAR-ANCHOR"

    # one case on each side of EACH boundary
    assert grz_gates.classify_band(16.64) == "MATERIAL"       # just below MATERIAL_MAX
    assert grz_gates.classify_band(16.66) == "PARTIAL"        # just above MATERIAL_MAX
    assert grz_gates.classify_band(19.07) == "PARTIAL"        # just below NEAR_ANCHOR_MIN
    assert grz_gates.classify_band(19.09) == "NEAR-ANCHOR"    # just above NEAR_ANCHOR_MIN

    # far interior values
    assert grz_gates.classify_band(11.8) == "MATERIAL"        # mu_V itself
    assert grz_gates.classify_band(21.5) == "NEAR-ANCHOR"     # mu_Z itself
    assert grz_gates.classify_band(18.0) == "PARTIAL"


def test_classify_reading_all_named_combinations(grz_gates):
    assert grz_gates.classify_reading("MATERIAL", "NEAR-ANCHOR") == "LOCALISED"
    assert grz_gates.classify_reading("NEAR-ANCHOR", "MATERIAL") == "LOCALISED"
    assert grz_gates.classify_reading("MATERIAL", "MATERIAL") == "BOTH-HALVES"
    assert grz_gates.classify_reading("MATERIAL", "PARTIAL") == "BOTH-HALVES"
    assert grz_gates.classify_reading("PARTIAL", "PARTIAL") == "BOTH-HALVES"
    assert grz_gates.classify_reading("NEAR-ANCHOR", "NEAR-ANCHOR") == "NEITHER"
    # the one combination <pre_registration>'s table does not name -- must
    # be reported explicitly, never silently folded into a named reading.
    assert grz_gates.classify_reading("PARTIAL", "NEAR-ANCHOR") == "GAP"
    assert grz_gates.classify_reading("NEAR-ANCHOR", "PARTIAL") == "GAP"


# =============================================================================
# expected_lesion_touched -- (36 - width) * 7, verified against committed evidence
# =============================================================================


def test_expected_lesion_touched_against_committed_evidence(grz_gates):
    assert grz_gates.expected_lesion_touched(2) == 238    # committed 2-layer tile evidence
    assert grz_gates.expected_lesion_touched(4) == 224    # committed 4-layer window evidence
    assert grz_gates.expected_lesion_touched(18) == 126   # this task's halves
    assert grz_gates.expected_lesion_touched(9) == 189    # this task's quarters


def test_natural_called_raises_on_missing_key_never_defaults_to_zero(grz_gates):
    """A reader that quietly returns 0 on a missing key would manufacture a
    p-value from machinery that did nothing."""
    with pytest.raises(KeyError):
        grz_gates.natural_called({"summary": {}})
