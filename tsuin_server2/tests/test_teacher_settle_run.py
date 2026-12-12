"""GPU-free tests for 260916-mkg's teacher_settle_run.py: mkg_approval_gate, mint_sft_pin /
resolve_sft_pin (M14-MINT, including its negative control), and the --arm choices guard."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING_DIR))

import teacher_settle_run as tsr  # noqa: E402


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_prereg(tmp_path: Path) -> Path:
    prereg = {
        "sft_adapter_pins": {
            "11": {"adapter_sha256": "aaa", "init_lora_a_sha256": "init-aaa", "box": "tsuin-s2"},
        },
    }
    p = tmp_path / "mkg-prereg.json"
    _write_json(p, prereg)
    return p


# =============================================================================
# mkg_approval_gate
# =============================================================================


def test_mkg_approval_gate_exits_5_without_approval_file(tmp_path):
    _make_prereg(tmp_path)
    with pytest.raises(SystemExit) as exc:
        tsr.mkg_approval_gate(tmp_path)
    assert exc.value.code == 5


def test_mkg_approval_gate_exits_5_on_prereg_sha_mismatch(tmp_path):
    prereg_path = _make_prereg(tmp_path)
    _write_json(tmp_path / "260916-mkg-APPROVAL.json", {"prereg_json_sha256": "not-the-real-sha"})
    with pytest.raises(SystemExit) as exc:
        tsr.mkg_approval_gate(tmp_path)
    assert exc.value.code == 5
    assert prereg_path.is_file()


def test_mkg_approval_gate_passes_with_matching_sha(tmp_path):
    prereg_path = _make_prereg(tmp_path)
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    _write_json(tmp_path / "260916-mkg-APPROVAL.json", {"prereg_json_sha256": actual_sha})
    approval = tsr.mkg_approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == actual_sha


def test_mkg_approval_gate_passes_under_matching_correction(tmp_path):
    prereg_path = _make_prereg(tmp_path)
    # mutate the prereg after the "original" approval was granted
    data = json.loads(prereg_path.read_text())
    data["corrections_marker"] = True
    prereg_path.write_text(json.dumps(data), encoding="utf-8")
    new_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    _write_json(tmp_path / "260916-mkg-APPROVAL.json", {
        "prereg_json_sha256": "original-sha-now-stale",
        "corrections": [{
            "id": 1, "title": "test correction",
            "corrected_prereg_json_sha256": new_sha,
            "user_choice_verbatim": "approved",
        }],
    })
    approval = tsr.mkg_approval_gate(tmp_path)
    assert approval["corrections"][0]["corrected_prereg_json_sha256"] == new_sha


# =============================================================================
# mint_sft_pin / M14-MINT negative control
# =============================================================================


def _make_adapter_dir(tmp_path: Path, name: str, content: bytes, init_lora_a_sha256: str = "init-fake") -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(content)
    # sibling sft-s{seed}-train-run.json, matching the naming convention `mint_sft_pin` reads
    # (`adapter_dir.parent / f"sft-s{seed}-train-run.json"`) -- a real SFT train-run always
    # writes one, so tests supply the same shape rather than exercising the safetensors
    # fallback on non-safetensors fixture bytes.
    seed = "".join(ch for ch in d.parent.name if ch.isdigit())
    if seed:
        run_json = d.parent / f"sft-s{seed}-train-run.json"
        run_json.write_text(json.dumps({"init_lora_a_sha256": init_lora_a_sha256}), encoding="utf-8")
    return d


def test_mint_sft_pin_mints_once(tmp_path):
    adapter_dir = _make_adapter_dir(tmp_path, "sft-s15/adapter", b"fake-adapter-bytes")
    pins_path = tmp_path / "mkg-sft-pins-tsuin-s2.json"
    entry = tsr.mint_sft_pin(adapter_dir, 15, "tsuin-s2", pins_path)
    assert entry["box"] == "tsuin-s2"
    assert pins_path.is_file()
    pins = json.loads(pins_path.read_text())
    assert "15" in pins
    assert pins["15"]["adapter_sha256"] == entry["adapter_sha256"]


def test_mint_sft_pin_idempotent_on_unchanged_adapter(tmp_path):
    adapter_dir = _make_adapter_dir(tmp_path, "sft-s15/adapter", b"fake-adapter-bytes")
    pins_path = tmp_path / "mkg-sft-pins-tsuin-s2.json"
    first = tsr.mint_sft_pin(adapter_dir, 15, "tsuin-s2", pins_path)
    second = tsr.mint_sft_pin(adapter_dir, 15, "tsuin-s2", pins_path)
    assert first == second


def test_mint_sft_pin_exits_3_on_byte_flipped_adapter(tmp_path):
    """The M14-MINT negative control: mint once, flip a byte in a COPY, mint again over the
    same seed key -- must exit 3."""
    adapter_dir = _make_adapter_dir(tmp_path, "sft-s15/adapter", b"fake-adapter-bytes")
    pins_path = tmp_path / "mkg-sft-pins-tsuin-s2.json"
    tsr.mint_sft_pin(adapter_dir, 15, "tsuin-s2", pins_path)

    flipped_dir = _make_adapter_dir(tmp_path, "sft-s15-flipped/adapter", b"fake-adapter-BYTES")
    with pytest.raises(SystemExit) as exc:
        tsr.mint_sft_pin(flipped_dir, 15, "tsuin-s2", pins_path)
    assert exc.value.code == 3


# =============================================================================
# resolve_sft_pin
# =============================================================================


def test_resolve_sft_pin_returns_pre_registered_pin_for_reused_seed(tmp_path):
    prereg = {"sft_adapter_pins": {"11": {"adapter_sha256": "aaa", "box": "tsuin-s2"}}}
    pin = tsr.resolve_sft_pin(11, prereg, tmp_path / "mkg-sft-pins-tsuin-s2.json")
    assert pin["adapter_sha256"] == "aaa"


def test_resolve_sft_pin_exits_3_for_new_seed_with_no_minted_pin(tmp_path):
    prereg = {"sft_adapter_pins": {"11": {"adapter_sha256": "aaa", "box": "tsuin-s2"}}}
    with pytest.raises(SystemExit) as exc:
        tsr.resolve_sft_pin(15, prereg, tmp_path / "mkg-sft-pins-tsuin-s2.json")
    assert exc.value.code == 3


def test_resolve_sft_pin_returns_minted_pin_for_new_seed(tmp_path):
    prereg = {"sft_adapter_pins": {}}
    pins_path = tmp_path / "mkg-sft-pins-tsuin-s2.json"
    _write_json(pins_path, {"15": {"adapter_sha256": "bbb", "box": "tsuin-s2"}})
    pin = tsr.resolve_sft_pin(15, prereg, pins_path)
    assert pin["adapter_sha256"] == "bbb"


# =============================================================================
# --arm rejects non-gentle arms (this task cannot silently grow a third arm)
# =============================================================================


@pytest.mark.parametrize("bad_arm", ["onpolicy", "targeted", "anchor"])
def test_arm_rejects_non_gentle(bad_arm):
    ap = tsr._build_arg_parser()
    with pytest.raises(SystemExit):
        ap.parse_args(["--arm", bad_arm, "--seed", "15", "--init-adapter", "/dev/null"])


def test_arm_accepts_gentle():
    ap = tsr._build_arg_parser()
    args = ap.parse_args(["--arm", "gentle", "--seed", "15", "--init-adapter", "/dev/null"])
    assert args.arm == "gentle"


# =============================================================================
# main(): exits 5 with no approval file present, regardless of the rest of the args
# (mirrors the plan's T1 verify probe run as a live subprocess against the real quick-dir).
# =============================================================================


def test_main_exits_5_without_approval_file(tmp_path):
    quick_dir = tmp_path / "mkg-quick"
    _make_prereg(quick_dir)
    argv = [
        "--arm", "gentle", "--layers", "12-15", "--seed", "15", "--pairs", "/dev/null",
        "--quick-dir", str(quick_dir), "--out-dir", "/dev/null", "--run-name", "probe",
        "--init-adapter", "/dev/null", "--sft-train-run", "/dev/null",
    ]
    with pytest.raises(SystemExit) as exc:
        tsr.main(argv)
    assert exc.value.code == 5
