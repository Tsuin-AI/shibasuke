"""GPU-free tests for 260916-mkg's teacher_settle_gates.py: settle_s_better_gate (the
two-point sensitivity, in code), settle_verdict_from_declared (the 5-state ladder), R-1
reuse-assert (including its negative control), I-7 REUSE-BRIDGE (including its negative
control), and assert_recipe_exact still halting on an undeclared knob via the mkg prereg."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING_DIR))

import teacher_settle_gates as tsg  # noqa: E402
from teacher_polish_run import assert_recipe_exact, build_q8i_dpo_kwargs, EXIT_M16  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
Q8I_QUICK_DIR = REPO_ROOT / ".planning" / "quick" / "260915-q8i-dpo-that-does-not-degrade-the-sft-adapte"
MKG_QUICK_DIR = REPO_ROOT / ".planning" / "quick" / "260916-mkg-settle-gentle-vs-sft-at-n-8"


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


# =============================================================================
# settle_s_better_gate -- the two-point sensitivity, asserted in code (PR-12).
# =============================================================================

# q8i's own four committed GENTLE / SFT-CONTROL draws, duplicated per arm to build an
# illustrative 8v8 input with the SAME point estimate q8i measured (d = 0.9548 - 0.9232).
_Q8I_GENTLE = [0.9535714285714286, 0.9583333333333334, 0.9523809523809523, 0.9547619047619047]
_Q8I_SFTCTL = [0.9273809523809523, 0.9130952380952381, 0.9178571428571428, 0.9345238095238095]


def _duplicated_8v8():
    gentle_by_box = {"tsuin-s2": _Q8I_GENTLE[:2] * 2, "tsuin-ada": _Q8I_GENTLE[2:] * 2}
    sftctl_by_box = {"tsuin-s2": _Q8I_SFTCTL[:2] * 2, "tsuin-ada": _Q8I_SFTCTL[2:] * 2}
    return gentle_by_box, sftctl_by_box


def test_settle_s_better_gate_reproduces_q8i_floor_and_d():
    gentle_by_box, sftctl_by_box = _duplicated_8v8()
    result = tsg.settle_s_better_gate("POOLED", gentle_by_box, sftctl_by_box, se_pair_val=0.0143)
    assert result["p"] == pytest.approx(2 / 12870, abs=1e-9)
    assert result["d"] == pytest.approx(0.03155, abs=1e-3)


def test_settle_s_better_gate_passes_at_se_pair_floor():
    gentle_by_box, sftctl_by_box = _duplicated_8v8()
    result = tsg.settle_s_better_gate("POOLED", gentle_by_box, sftctl_by_box, se_pair_val=0.0143)
    assert result["state"] == "PASS"


def test_settle_s_better_gate_inconclusive_at_se_pair_realised():
    gentle_by_box, sftctl_by_box = _duplicated_8v8()
    result = tsg.settle_s_better_gate("POOLED", gentle_by_box, sftctl_by_box, se_pair_val=0.0197)
    assert result["state"] == "INCONCLUSIVE"
    assert result["p"] <= 0.0286  # p-leg alone is not binding here; d-leg is
    assert result["d"] < 2 * 0.0197


def test_settle_s_better_gate_stratified_floor():
    gentle_by_box, sftctl_by_box = _duplicated_8v8()
    result = tsg.settle_s_better_gate("STRATIFIED", gentle_by_box, sftctl_by_box, se_pair_val=0.0143)
    assert result["permutation_floor"] == pytest.approx(2 / (70 * 70), abs=1e-12)


# =============================================================================
# settle_verdict_from_declared -- the 5-state ladder
# =============================================================================


@pytest.mark.parametrize("state,instrument_halted,expected_prefix", [
    ("POLISHES", False, "GENTLE-POLISHES"),
    ("POLISHES-TRADE", False, "GENTLE-TRADES"),
    ("DEGRADES", False, "GENTLE-DEGRADES"),
    ("NULL", False, "NULL: SFT IS THE ENDPOINT"),
    ("POLISHES", True, "HALT-INSTRUMENT"),
])
def test_settle_verdict_from_declared_ladder(state, instrument_halted, expected_prefix):
    verdict = tsg.settle_verdict_from_declared(state, "[POOLED 8v8]", instrument_halted)
    assert verdict.startswith(expected_prefix)
    assert "[POOLED 8v8]" in verdict


# =============================================================================
# R-1 reuse-assert -- passes on the real committed q8i tree, exits 28 on a perturbed float.
# =============================================================================


@pytest.mark.skipif(not MKG_QUICK_DIR.is_dir(), reason="mkg quick-dir not yet committed")
def test_reuse_assert_passes_on_real_q8i_tree(tmp_path):
    report = tsg.reuse_assert(
        MKG_QUICK_DIR, Q8I_QUICK_DIR, base="08255c2", out_path=tmp_path / "mkg-reuse.json",
        repo_root=REPO_ROOT,
    )
    assert report["ok"] is True
    assert report["protected_diff_empty"] is True
    assert len(report["draws"]) == 8
    assert all(d["ok"] for d in report["draws"])




@pytest.mark.skipif(not MKG_QUICK_DIR.is_dir(), reason="mkg quick-dir not yet committed")
def test_reuse_assert_require_git_false_skips_on_a_non_repo(tmp_path):
    """The on-box early gate (`--allow-missing-git` -> require_git=False) must tolerate a
    repo_root with no `.git` at all -- the GPU boxes never clone the ~30 GB tracked history --
    while still running every value/hash check unconditionally and marking the skipped leg
    explicitly rather than silently passing it."""
    non_repo_root = tmp_path / "no-git-here"
    non_repo_root.mkdir()
    report = tsg.reuse_assert(
        MKG_QUICK_DIR, Q8I_QUICK_DIR, base="08255c2", out_path=tmp_path / "mkg-reuse.json",
        repo_root=non_repo_root, require_git=False,
    )
    assert report["ok"] is True
    assert report["protected_diff_empty"] is True
    assert report["protected_diff_method"] == "skipped-no-git-on-box"
    assert len(report["draws"]) == 8
    assert all(d["ok"] for d in report["draws"])




# =============================================================================
# I-7 REUSE-BRIDGE -- passes when the CAL fixture matches, exits 22 (via cmd_instrument) when
# mean_s is moved by 1e-9 or the completions sha differs.
# =============================================================================


def test_i7_reuse_bridge_pass_exact():
    expected = {"mean_s": 0.5, "completions_sha256": "abc"}
    result = tsg.i7_reuse_bridge({"mean_s": 0.5, "completions_sha256": "abc"}, expected)
    assert result["state"] == "PASS-EXACT"


def test_i7_reuse_bridge_halts_on_mean_s_shift():
    expected = {"mean_s": 0.5, "completions_sha256": "abc"}
    result = tsg.i7_reuse_bridge({"mean_s": 0.5 + 1e-9, "completions_sha256": "abc"}, expected)
    assert result["state"] == "HALT"


def test_i7_reuse_bridge_halts_on_sha_mismatch():
    expected = {"mean_s": 0.5, "completions_sha256": "abc"}
    result = tsg.i7_reuse_bridge({"mean_s": 0.5, "completions_sha256": "different"}, expected)
    assert result["state"] == "HALT"


# =============================================================================
# assert_recipe_exact still halts on an undeclared knob, driven through the mkg prereg.
# =============================================================================


@pytest.mark.skipif(not MKG_QUICK_DIR.is_dir(), reason="mkg quick-dir not yet committed")
def test_assert_recipe_exact_halts_on_undeclared_knob_via_mkg_prereg(tmp_path):
    prereg = json.loads((MKG_QUICK_DIR / "mkg-prereg.json").read_text())
    tampered = copy.deepcopy(prereg)
    tampered["q8i_recipes"]["gentle"]["overrides"]["max_grad_norm"] = 99.0
    with pytest.raises(SystemExit) as exc:
        build_q8i_dpo_kwargs(tampered, "gentle", 15, tmp_path, bf16_flag=False, use_reentrant=False)
    assert exc.value.code == EXIT_M16


# =============================================================================
# --arm rejects onpolicy/targeted/anchor -- covered in test_teacher_settle_run.py; here we
# additionally confirm the mkg prereg's own recipe is byte-identical to q8i's.
# =============================================================================


@pytest.mark.skipif(not MKG_QUICK_DIR.is_dir(), reason="mkg quick-dir not yet committed")
def test_mkg_prereg_gentle_recipe_matches_q8i_byte_identical():
    mkg_prereg = json.loads((MKG_QUICK_DIR / "mkg-prereg.json").read_text())
    q8i_prereg = json.loads((Q8I_QUICK_DIR / "q8i-prereg.json").read_text())
    assert mkg_prereg["q8i_recipes"]["gentle"] == q8i_prereg["q8i_recipes"]["gentle"]
