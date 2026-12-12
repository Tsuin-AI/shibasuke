"""Every committed record generator must offer a `--check` that CANNOT write.

The defect this suite exists to close, recorded in 260922-wi2 and fixed in 260923-0sv:

    `.planning/quick/260921-n86-.../write-n86-finding.py` implemented no `--check` at all. The
    orchestrator ran it with `--check` during an audit. The script ignored the unknown flag,
    **regenerated and rewrote the committed FINDING**, and exited 0 -- and that exit code was
    read as "verified byte-identical". Nothing had been verified. The record had been
    overwritten, and it only happened to be a no-op.

So the contract is not "the generator accepts `--check`". It is:

  * `--check` re-renders in memory and diffs BYTES;
  * `--check` writes NOTHING -- neither bytes nor mtime move;
  * `--check` exits non-zero on drift.

The sweep below is what stops the NEXT generator shipping without one: it discovers every
`write-*-finding.py` / `write-*-prereg.py` under `.planning/quick/` rather than naming them.

GPU-free, torch-free, network-free.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK = REPO_ROOT / ".planning" / "quick"
PINNED = REPO_ROOT / "tsuin_server2" / ".venv310" / "bin" / "python"

N86_DIR = QUICK / "260921-n86-measure-the-dpo-stage-fixed-seed-repeat-"
N86_GEN = N86_DIR / "write-n86-finding.py"
N86_FINDING = N86_DIR / "260921-n86-FINDING.md"


def interpreter() -> str:
    return str(PINNED) if PINNED.is_file() else sys.executable


def generators() -> list[Path]:
    """EVERY committed generator, not just findings and preregs.

    This used to discover only ``write-*-finding.py`` and ``write-*-prereg.py``, which left
    five real generators unenrolled -- ``write-rcl-reconciliation.py``, ``write-jkv-bank.py``,
    ``write-jkv-reprice.py``, ``write-pwr-artifact-manifest.py`` and ``write-sy4-manifest.py``
    -- so a generator with no ``--check``, or one whose ``--check`` WROTE, could ship unnoticed
    in exactly the category most likely to be written in a hurry.

    Widening was deliberately DEFERRED once, and the reason was sound: at that moment
    ``write-rcl-reconciliation.py`` exited 66, so widening the glob would have converted another
    campaign's known, reported drift into a new red test in a suite every campaign runs. That
    generator is now pinned to an immutable rev and re-derives byte-for-byte, so the sequenced
    fix -- land rcl's pin AND widen the glob together -- is completed here rather than left as a
    standing gap. ``teacher_records_audit.GENERATOR_GLOBS`` already covered reconciliation; it
    was this sweep that was narrow.
    """
    return sorted(QUICK.glob("*/write-*.py"))


def snapshot(d: Path) -> dict[Path, tuple[bytes, int]]:
    """Bytes AND mtime for every file in a campaign directory."""
    return {p: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(d.rglob("*")) if p.is_file()}


# ============================================================================================
# The sweep: no generator ships without a non-writing --check
# ============================================================================================


@pytest.mark.parametrize("gen", generators(), ids=lambda p: f"{p.parent.name[:10]}/{p.name}")
def test_every_generator_implements_a_check_mode(gen: Path):
    src = gen.read_text(encoding="utf-8")
    assert "--check" in src, (
        f"{gen.relative_to(REPO_ROOT)} implements no --check. Run with that flag it will "
        f"IGNORE it, rewrite the committed record, and exit 0 -- which an audit reads as "
        f"'verified'. See 260921-n86."
    )


@pytest.mark.parametrize("gen", generators(), ids=lambda p: f"{p.parent.name[:10]}/{p.name}")
def test_check_mode_writes_nothing(gen: Path):
    """The specific defect: the 'verification' step mutating its own subject."""
    before = snapshot(gen.parent)
    proc = subprocess.run([interpreter(), str(gen), "--check"], cwd=str(gen.parent),
                          capture_output=True, text=True, timeout=300)
    after = snapshot(gen.parent)

    assert set(after) == set(before), "a --check run created or removed a file"
    changed = [str(p.relative_to(REPO_ROOT)) for p in before if after[p] != before[p]]
    assert changed == [], (
        f"{gen.relative_to(REPO_ROOT)} --check MUTATED {changed}. "
        f"stdout={proc.stdout!r} stderr={proc.stderr[-400:]!r}"
    )
    assert proc.returncode == 0, (
        f"{gen.relative_to(REPO_ROOT)} --check did not pass on the committed record: "
        f"exit {proc.returncode}, stdout={proc.stdout!r} stderr={proc.stderr[-800:]!r}"
    )


# ============================================================================================
# 260921-n86 specifically -- the campaign whose record was overwritten by its own "check"
# ============================================================================================


