"""Tests for twin/complete_alias.py — the GPU-free /complete-to-twin
delegation helper, plus static handler-structure checks on main.py.

GPU-free: never imports main.py directly. Importing main.py runs
build_twin_server() at module scope plus AutoTokenizer/AutoModelForCausalLM
loads, so a real TestClient on the app is not GPU-free — exactly why the
delegation logic lives in this standalone helper. The handler-structure
tests below read main.py as plain TEXT (no import) to assert ordering.

Async cases use asyncio.run, mirroring tests/test_test_mode.py's convention
(no pytest-asyncio dependency).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from twin import complete_alias


# --- delegation ---------------------------------------------------------







def _stub_returning(answer):
    async def stub(dev_id, question, *, hedge=True):
        return (answer, "", "", [])
    return stub




# --- import hygiene -------------------------------------------------------

def test_importing_complete_alias_pulls_no_torch_or_transformers():
    import subprocess
    import sys

    tsuin_server2_dir = Path(__file__).resolve().parent.parent
    script = (
        "import twin.complete_alias, sys\n"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tsuin_server2_dir),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


# --- handler-structure (source-text, no import) ---------------------------

def _main_py_source() -> str:
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    return main_py.read_text()


def test_magic_commands_short_circuit_before_delegation():
    s = _main_py_source()
    # quick task 260725-hv7 wraps the delegation call in a recall/ingest
    # sandwich (`answer = await complete_via_twin(...)` then `return answer`)
    # instead of a bare `return await complete_via_twin(...)`; the call
    # itself is still the same delegation point.
    delegation_idx = s.index("complete_via_twin(")

    for marker in ('msg == "/flush"', 'msg == "/build_ds"', 'msg == "/finetune"'):
        assert marker in s, f"missing magic-command branch: {marker}"
        assert s.index(marker) < delegation_idx, (
            f"{marker} must appear before the delegation call so magic "
            "commands short-circuit before reaching the twin"
        )


def test_delegation_precedes_path_a_model_generate():
    s = _main_py_source()
    assert "complete_via_twin(" in s
    assert s.index("complete_via_twin(") < s.index("outputs = model.generate")


def test_user_turn_append_preserved():
    s = _main_py_source()
    assert 'conversation_buff.append({"role": "user", "content": msg})' in s
