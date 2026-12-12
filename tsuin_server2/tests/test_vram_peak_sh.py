"""GPU-free tests for tsuin_server2/deploy/vram-peak.sh (260915-q42's PR-19 1 Hz
nvidia-smi peak sampler). Builds a fake `nvidia-smi` in `tmp_path`, prepends it to PATH,
and drives the real helpers through `bash -c` -- no real GPU, no real nvidia-smi. Kept
well under ~10s (no test sleeps more than ~3s, and most sleep 0-1s)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

VRAM_PEAK_SH = Path(__file__).resolve().parents[1] / "deploy" / "vram-peak.sh"

_FAKE_NVIDIA_SMI = """#!/usr/bin/env bash
# Emits the next line of $NVIDIA_SMI_SEQ_FILE on each call (repeating the last line once
# exhausted), tracked via a per-test counter file -- lets a test script a rising-then-
# falling sequence deterministically across repeated 1 Hz polls.
COUNTER_FILE="${NVIDIA_SMI_COUNTER_FILE:?unset}"
SEQ_FILE="${NVIDIA_SMI_SEQ_FILE:?unset}"
[ -f "$COUNTER_FILE" ] || echo 0 > "$COUNTER_FILE"
i=$(cat "$COUNTER_FILE")
line=$(sed -n "$((i+1))p" "$SEQ_FILE")
[ -z "$line" ] && line=$(tail -1 "$SEQ_FILE")
echo $((i+1)) > "$COUNTER_FILE"
echo "$line"
"""

_FAILING_NVIDIA_SMI = """#!/usr/bin/env bash
echo "some garbage, not a number" >&2
exit 1
"""


def _make_fake_nvidia_smi(bin_dir: Path, script: str = _FAKE_NVIDIA_SMI) -> None:
    path = bin_dir / "nvidia-smi"
    path.write_text(script)
    path.chmod(0o755)


def _run_bash(script: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30,
    )


def _base_env(tmp_path: Path, path_prefix: str) -> dict:
    import os

    env = dict(os.environ)
    env["PATH"] = f"{path_prefix}:{env.get('PATH', '')}"
    env["NVIDIA_SMI_COUNTER_FILE"] = str(tmp_path / "counter")
    return env


def test_records_maximum_of_rising_then_falling_sequence(tmp_path):
    _make_fake_nvidia_smi(tmp_path)
    (tmp_path / "seq.txt").write_text("100\n500\n900\n300\n100\n")
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "seq.txt")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'sleep 3; exit 0'
echo "PEAK=${{VRAM_PEAK_MIB}}"
"""
    result = _run_bash(script, env)
    assert result.returncode == 0, result.stderr
    assert "PEAK=900" in result.stdout, result.stdout


def test_child_exit_code_preserved_nonzero(tmp_path):
    _make_fake_nvidia_smi(tmp_path)
    (tmp_path / "seq.txt").write_text("100\n")
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "seq.txt")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 7'
echo "RC=$?"
"""
    result = _run_bash(script, env)
    assert "RC=7" in result.stdout, result.stdout


def test_child_exit_code_preserved_zero(tmp_path):
    _make_fake_nvidia_smi(tmp_path)
    (tmp_path / "seq.txt").write_text("100\n")
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "seq.txt")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 0'
echo "RC=$?"
"""
    result = _run_bash(script, env)
    assert "RC=0" in result.stdout, result.stdout


def test_fast_exiting_child_still_produces_one_sample(tmp_path):
    _make_fake_nvidia_smi(tmp_path)
    (tmp_path / "seq.txt").write_text("1234\n")
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "seq.txt")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 0'
echo "PEAK=${{VRAM_PEAK_MIB}}"
"""
    result = _run_bash(script, env)
    assert "PEAK=1234" in result.stdout, result.stdout


def test_missing_nvidia_smi_records_null_peak_and_preserves_rc(tmp_path):
    # Deliberately an empty bin dir on PATH -- no nvidia-smi anywhere reachable.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    import os

    env = dict(os.environ)
    env["PATH"] = f"{empty_bin}:/usr/bin:/bin"
    env["NVIDIA_SMI_COUNTER_FILE"] = str(tmp_path / "counter")
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "unused.txt")
    (tmp_path / "unused.txt").write_text("100\n")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 5'
echo "RC=$?"
echo "PEAK=[${{VRAM_PEAK_MIB:-}}]"
"""
    result = _run_bash(script, env)
    assert "RC=5" in result.stdout, result.stdout
    assert "PEAK=[]" in result.stdout, result.stdout  # empty -- never a comparison error


def test_failing_nvidia_smi_records_null_peak_and_preserves_rc(tmp_path):
    _make_fake_nvidia_smi(tmp_path, script=_FAILING_NVIDIA_SMI)
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "unused.txt")
    (tmp_path / "unused.txt").write_text("100\n")
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 3'
echo "RC=$?"
echo "PEAK=[${{VRAM_PEAK_MIB:-}}]"
"""
    result = _run_bash(script, env)
    assert "RC=3" in result.stdout, result.stdout
    assert "PEAK=[]" in result.stdout, result.stdout


def test_vram_peak_write_json_writes_peak_budget_and_label(tmp_path):
    _make_fake_nvidia_smi(tmp_path)
    (tmp_path / "seq.txt").write_text("777\n")
    env = _base_env(tmp_path, str(tmp_path))
    env["NVIDIA_SMI_SEQ_FILE"] = str(tmp_path / "seq.txt")
    out_path = tmp_path / "out.json"
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_run_and_sample_peak bash -c 'exit 0'
vram_peak_write_json '{out_path}' my-label 21500
"""
    result = _run_bash(script, env)
    assert result.returncode == 0, result.stderr
    written = json.loads(out_path.read_text())
    assert written == {"label": "my-label", "peak_mib": 777, "budget_mib": 21500}


def test_vram_peak_write_json_defaults_budget_and_handles_null_peak(tmp_path):
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    import os

    env = dict(os.environ)
    env["PATH"] = f"{empty_bin}:/usr/bin:/bin"
    out_path = tmp_path / "out.json"
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_peak_reset
vram_peak_write_json '{out_path}' no-peak-label
"""
    result = _run_bash(script, env)
    assert result.returncode == 0, result.stderr
    written = json.loads(out_path.read_text())
    assert written == {"label": "no-peak-label", "peak_mib": None, "budget_mib": 21500}


def test_helpers_are_safe_under_set_u(tmp_path):
    """The functions must not error when sourced into a caller that already has `set -u`
    active AND has never touched VRAM_PEAK_MIB -- the exact condition run-d1r.sh and
    run-q42-validate.sh are in on first source."""
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    import os

    env = dict(os.environ)
    env["PATH"] = f"{empty_bin}:/usr/bin:/bin"
    script = f"""
set -uo pipefail
source '{VRAM_PEAK_SH}'
vram_run_and_sample_peak bash -c 'exit 0'
echo "RC=$? PEAK=[${{VRAM_PEAK_MIB:-}}]"
"""
    result = _run_bash(script, env)
    assert result.returncode == 0, result.stderr
    assert "RC=0 PEAK=[]" in result.stdout, result.stdout


