"""GPU-free unit tests for quick task 260901-k9w's `k9w_gates.py`: per-window
param arithmetic, pre-registered threshold re-derivation, the exact
permutation test, and the five-way reading classifier -- the "validated by
unit test BEFORE it is trusted on-box" step this family requires before any
of these formulas gate a real training run.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest \\
        tests/test_k9w_gates_formula.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_K9W_DIR = (_REPO_ROOT / ".planning" / "quick"
            / "260901-k9w-sft-gain-sweep-where-is-the-tool-call-en")
_K9W_GATES_PATH = _K9W_DIR / "k9w_gates.py"
_D45_GATES_PATH = (_REPO_ROOT / ".planning" / "quick"
                   / "260901-d45-sft-wrapper-warm-start-before-grpo" / "d45_gates.py")

pytestmark = pytest.mark.skipif(
    not _K9W_GATES_PATH.is_file(),
    reason=f"k9w_gates.py not found at {_K9W_GATES_PATH} (quick task directory moved/archived?)",
)


def _import_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def k9w_gates(monkeypatch, tmp_path):
    monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")
    monkeypatch.setenv("K9W_RESULT_DIR", str(tmp_path))
    module = _import_by_path(f"k9w_gates_test_{id(tmp_path)}", _K9W_GATES_PATH)
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def d45_gates():
    module = _import_by_path("d45_gates_for_k9w_test", _D45_GATES_PATH)
    yield module
    sys.modules.pop(module.__name__, None)


# =============================================================================
# expected_lora_params
# =============================================================================


def test_expected_lora_params_20_21_matches_dpo_envelope_run(k9w_gates):
    from training import local_pipeline as _lp
    from training.dpo_envelope_run import expected_trainable_lora_params

    got = k9w_gates.expected_lora_params(4, [20, 21], _lp.LORA_TARGET_MODULES)
    assert got == 419_840
    assert got == expected_trainable_lora_params(4, [20, 21], _lp.LORA_TARGET_MODULES)


def test_expected_lora_params_full_depth_matches_grz_form(k9w_gates):
    from training import local_pipeline as _lp

    got = k9w_gates.expected_lora_params(4, list(range(36)), _lp.LORA_TARGET_MODULES)
    assert got == 7_557_120
    assert got == 4 * 52_480 * 36


def test_expected_lora_params_r16_matches_j7f(k9w_gates):
    from training import local_pipeline as _lp

    assert k9w_gates.expected_lora_params(16, [20, 21], _lp.LORA_TARGET_MODULES) == 1_679_360


def test_expected_lora_params_window_independent_4_layer(k9w_gates):
    from training import local_pipeline as _lp

    baseline = k9w_gates.expected_lora_params(4, [0, 1, 2, 3], _lp.LORA_TARGET_MODULES)
    assert baseline == 839_680
    for window in (["4", "5", "6", "7"], ["20", "21", "22", "23"], ["32", "33", "34", "35"]):
        layers = [int(x) for x in window]
        assert k9w_gates.expected_lora_params(4, layers, _lp.LORA_TARGET_MODULES) == baseline


def test_expected_lora_params_linear_in_rank_and_layer_count(k9w_gates):
    from training import local_pipeline as _lp

    r4 = k9w_gates.expected_lora_params(4, [0, 1, 2, 3], _lp.LORA_TARGET_MODULES)
    r8 = k9w_gates.expected_lora_params(8, [0, 1, 2, 3], _lp.LORA_TARGET_MODULES)
    assert r8 == 2 * r4

    four_layers = k9w_gates.expected_lora_params(4, [0, 1, 2, 3], _lp.LORA_TARGET_MODULES)
    eight_layers = k9w_gates.expected_lora_params(4, list(range(8)), _lp.LORA_TARGET_MODULES)
    assert eight_layers == 2 * four_layers


def test_expected_lora_params_narrowed_target_modules_returns_none(k9w_gates):
    assert k9w_gates.expected_lora_params(4, [20, 21], ["q_proj", "v_proj"]) is None


def test_expected_lora_params_empty_layers_raises(k9w_gates):
    with pytest.raises(ValueError):
        k9w_gates.expected_lora_params(4, [], ["q_proj"])


# =============================================================================
# derive_thresholds -- re-derived from the two committed probe JSONs
# =============================================================================


def test_derive_thresholds_matches_pinned_constants(k9w_gates):
    d45_probe = (_REPO_ROOT / ".planning" / "quick"
                 / "260901-d45-sft-wrapper-warm-start-before-grpo" / "d45-explore-post.json")
    floor_probe = (_REPO_ROOT / ".planning" / "quick"
                   / "260901-9jq-rlvr-envelope-fix-with-the-chat-template" / "9jq-widen-explore.json")

    result = k9w_gates.derive_thresholds(d45_probe, floor_probe)

    assert result["d45_sd"] == pytest.approx(5.719119978924496, abs=1e-6)
    assert result["band_half_width"] == 12
    assert result["band_lo"] == 29
    assert result["band_hi"] == 53
    assert result["above_band"] == 54
    assert result["below_band"] == 28
    assert result["floor_indistinguishable"] == 8

    assert k9w_gates.BAND_HALF_WIDTH == 12
    assert k9w_gates.BAND_LO == 29
    assert k9w_gates.BAND_HI == 53
    assert k9w_gates.ABOVE_BAND == 54
    assert k9w_gates.BELOW_BAND == 28
    assert k9w_gates.FLOOR_INDISTINGUISHABLE == 8


def test_derive_thresholds_raises_halted_on_mismatch(k9w_gates, tmp_path, monkeypatch):
    bad_d45 = tmp_path / "bad-d45.json"
    bad_d45.write_text(json.dumps({
        "strict_completions": 41,
        "per_prompt": [{"strict": 0} for _ in range(16)],  # wrong spread -> wrong sd
    }))
    floor_probe = (_REPO_ROOT / ".planning" / "quick"
                   / "260901-9jq-rlvr-envelope-fix-with-the-chat-template" / "9jq-widen-explore.json")
    with pytest.raises(k9w_gates.Halted):
        k9w_gates.derive_thresholds(bad_d45, floor_probe)


# =============================================================================
# permutation_test -- exact 4v4 enumeration
# =============================================================================


def test_permutation_test_enumerates_70_splits(k9w_gates):
    result = k9w_gates.permutation_test([1, 2, 3, 4], [5, 6, 7, 8])
    assert result["n_splits"] == 70


def test_permutation_test_minimum_p_is_2_over_70_at_complete_separation(k9w_gates):
    result = k9w_gates.permutation_test([1, 2, 3, 4], [100, 101, 102, 103])
    assert result["p_two_sided"] == pytest.approx(2 / 70)


def test_permutation_test_identical_inputs_give_p_one(k9w_gates):
    result = k9w_gates.permutation_test([5, 5, 5, 5], [5, 5, 5, 5])
    assert result["p_two_sided"] == pytest.approx(1.0)


def test_permutation_test_symmetric_under_arm_swap(k9w_gates):
    a = [3, 7, 2, 9]
    b = [4, 4, 6, 1]
    result_ab = k9w_gates.permutation_test(a, b)
    result_ba = k9w_gates.permutation_test(b, a)
    assert result_ab["p_two_sided"] == pytest.approx(result_ba["p_two_sided"])
    assert result_ab["observed_difference"] == pytest.approx(result_ba["observed_difference"])


# =============================================================================
# classify_reading -- five-way, pre-registered precedence
# =============================================================================


def _grid(strict_by_window: dict[str, int], groups_by_window: dict[str, int] | None = None) -> dict:
    groups_by_window = groups_by_window or {}
    return {
        w: {"strict": strict_by_window.get(w, 20), "groups": groups_by_window.get(w, 8)}
        for w in [
            "0-3", "4-7", "8-11", "12-15", "16-19", "20-23", "24-27", "28-31", "32-35",
        ]
    }


def test_classify_reading_capacity(k9w_gates):
    # 6+ of 9 grid windows ABOVE_BAND (strict>=54 AND groups>=12).
    strict = {w: 60 for w in ["0-3", "4-7", "8-11", "12-15", "16-19", "20-23"]}
    groups = {w: 14 for w in strict}
    grid = _grid(strict, groups)
    result = k9w_gates.classify_reading(grid)
    assert result["reading"] == "CAPACITY"


def test_classify_reading_localised(k9w_gates):
    strict = {"12-15": 60}
    groups = {"12-15": 14}
    grid = _grid(strict, groups)
    result = k9w_gates.classify_reading(grid)
    assert result["reading"] == "LOCALISED"
    assert result["above_windows"] == ["12-15"]


def test_classify_reading_narrow(k9w_gates):
    # only 20-23 (and/or 16-19/24-27) not BELOW_BAND; >=5 of the rest BELOW.
    strict = {w: 10 for w in ["0-3", "4-7", "8-11", "12-15", "28-31", "32-35"]}
    strict["20-23"] = 40  # IN_BAND, not ABOVE (below the 54 threshold)
    groups = {"20-23": 8}
    grid = _grid(strict, groups)
    for w in ["0-3", "4-7", "8-11", "12-15", "28-31", "32-35"]:
        grid[w]["groups"] = 2
    result = k9w_gates.classify_reading(grid)
    assert result["reading"] == "NARROW"


def test_classify_reading_flat(k9w_gates):
    strict = {w: 40 for w in _grid({}).keys()}
    groups = {w: 8 for w in strict}
    grid = _grid(strict, groups)
    result = k9w_gates.classify_reading(grid)
    assert result["reading"] == "FLAT"


def test_classify_reading_unreadable(k9w_gates):
    # A scattered pattern matching none of the four named predicates: exactly
    # 4 ABOVE (too many for LOCALISED's 1-3, too few for CAPACITY's >=6),
    # no NARROW-eligible subset, and fewer than 6 IN_BAND.
    strict = {w: 60 for w in ["0-3", "4-7", "8-11", "12-15"]}
    groups = {w: 14 for w in strict}
    for w in ["16-19", "20-23", "24-27", "28-31", "32-35"]:
        strict[w] = 10
        groups[w] = 2
    grid = _grid(strict, groups)
    result = k9w_gates.classify_reading(grid)
    assert result["reading"] == "UNREADABLE"


def test_classify_arm_boundaries(k9w_gates):
    assert k9w_gates.classify_arm(54, 12) == "ABOVE_BAND"
    assert k9w_gates.classify_arm(53, 12) == "IN_BAND"
    assert k9w_gates.classify_arm(54, 11) == "IN_BAND"  # groups clause required
    assert k9w_gates.classify_arm(28, 5) == "BELOW_BAND"
    assert k9w_gates.classify_arm(29, 5) == "IN_BAND"


# =============================================================================
# Stage-order regression: `--stop-after probe` when the mechanism JSON is
# ABSENT must run only the stages whose inputs exist and exit without a
# traceback (the bug class that hit ora, 9jq, and d45).
# =============================================================================


def test_stop_after_probe_with_missing_mechanism_input_does_not_traceback(k9w_gates, tmp_path):
    probe_json = tmp_path / "probe.json"
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    probe_json.write_text(json.dumps({
        "base_dir": str(merged_dir), "n_completions": 384, "group_size": 24,
        "temperature": 1.3, "strict_completions": 10, "groups_containing_strict": 4,
    }))

    rc = k9w_gates.main([
        "--stop-after", "probe",
        "--probe-json", str(probe_json),
        "--merged-dir", str(merged_dir),
        # deliberately NO --run-json / --window -- mechanism stage's inputs
        # do not exist and must be silently skipped, not attempted.
    ])
    assert rc == 0

    result = json.loads((tmp_path / "k9w-gate-result.json").read_text(encoding="utf-8"))
    assert result["halted_at"] is None
    assert result["mechanism"] == {}
    assert result["probe"]["strict_completions"] == 10


def test_missing_probe_json_halts_gracefully_not_a_traceback(k9w_gates, tmp_path):
    rc = k9w_gates.main([
        "--stop-after", "probe",
        "--probe-json", str(tmp_path / "does-not-exist.json"),
        "--merged-dir", str(tmp_path),
    ])
    assert rc == 1
    result = json.loads((tmp_path / "k9w-gate-result.json").read_text(encoding="utf-8"))
    assert result["halted_at"] == "file-missing"


# =============================================================================
# guard-battery constants must not have drifted from d45_gates.py's own
# =============================================================================


def test_guard_battery_constants_match_d45(k9w_gates, d45_gates):
    assert k9w_gates.POSITIVE_CONTROL_THRESHOLD == d45_gates.POSITIVE_CONTROL_THRESHOLD
    assert k9w_gates.WRAPPER_SPAM_CEILING == d45_gates.WRAPPER_SPAM_CEILING
    assert k9w_gates.VOICE_RELATIVE_FLOOR == d45_gates.VOICE_RELATIVE_FLOOR
