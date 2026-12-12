"""Regression test for quick task 260901-9jq's gate-script stage-order bug.

THE BUG (found live on tsuin-s2, both prior runs halted identically at
14:38:18 and 14:39:09): `jq_gates.py --stop-after exploration` is invoked at
`run-9jq-d2.sh`'s PHASE 3, before any training has happened. The gate
script's first draft encoded the plan's NARRATIVE gate numbering (1 render,
2 mechanism, 3 exploration) as its literal call order, so a stop-after-
exploration invocation advanced past exploration into
`GATE 2/5 MECHANISM (train-run.json read-back)` and halted with
`missing result file: .../9jq-train-run.json` -- an artifact that cannot
exist yet at a checkpoint whose whole purpose is to run BEFORE training.
Exploration sampling therefore never executed and no rung distribution was
ever produced.

This is the SAME BUG CLASS `260831-ora`'s `ora_gates.py` already hit and
fixed (HANDOFF.md, "Traps": "each checkpoint's gate code must be
independently testable against ONLY the evidence that checkpoint is
guaranteed to have"). Fixed here at commit 819a9f3 by running `gate_exploration`
BEFORE `gate_mechanism` in `main()`'s actual call order, matching
`run-9jq-d2.sh`'s real phase order (preflight -> build+render -> environment
-> EXPLORATION -> train -> mechanism -> ...) rather than the plan's
narrative numbering.

This test pins that fix as an executable fact: a `--stop-after exploration`
invocation must complete successfully WITHOUT ever calling `gate_mechanism`
(and therefore without ever requiring `9jq-train-run.json` to exist) -- so
this exact failure mode cannot regress a third time.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest tests/test_9jq_gate_stage_order.py -q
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
_JQ_GATES_PATH = (
    _REPO_ROOT
    / ".planning"
    / "quick"
    / "260901-9jq-rlvr-envelope-fix-with-the-chat-template"
    / "jq_gates.py"
)

pytestmark = pytest.mark.skipif(
    not _JQ_GATES_PATH.is_file(),
    reason=f"jq_gates.py not found at {_JQ_GATES_PATH} (quick task directory moved/archived?)",
)


@pytest.fixture()
def jq_gates(tmp_path, monkeypatch):
    """Import jq_gates.py fresh for each test (never reuse a cached module --
    each test patches module-level functions and must not leak into others),
    with JQ_RESULT_DIR redirected to a tmp dir so no test writes into the
    real quick-task result directory."""
    monkeypatch.setenv("JQ_RESULT_DIR", str(tmp_path))
    monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")  # mirrors the documented local invocation cwd

    spec = importlib.util.spec_from_file_location(
        f"jq_gates_test_{id(tmp_path)}", _JQ_GATES_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def test_stage_order_exploration_runs_before_mechanism(jq_gates):
    """Pins the fix's own documentation: exploration must precede mechanism
    in the stage list, matching run-9jq-d2.sh's actual phase order."""
    order = jq_gates._STAGE_ORDER
    assert "exploration" in order and "mechanism" in order
    assert order.index("exploration") < order.index("mechanism"), (
        f"exploration must run BEFORE mechanism (run-9jq-d2.sh's actual phase order), "
        f"got _STAGE_ORDER={order!r}"
    )


def test_stop_after_exploration_never_requires_train_run_json(jq_gates, tmp_path):
    """THE regression pin. `--stop-after exploration` must succeed (rc=0)
    and must NEVER invoke gate_mechanism -- which is the only gate that reads
    9jq-train-run.json, an artifact that does not exist yet at this
    checkpoint. Before the fix, this invocation halted with
    `missing result file: .../9jq-train-run.json`."""
    fake_render = {"row_count": 36, "dry_run": False}
    fake_exploration = {
        "verdict": "EXPLORATION-OK",
        "groups_containing_strict": 4,
        "groups_with_nonzero_reward_std": 10,
        "strict_completions": 5,
        "n_completions": 96,
        "rung_distribution": {"lenient": 40, "nothing": 30, "strict": 5, "refusal": 21},
    }

    def _mechanism_must_not_be_called(*args, **kwargs):
        raise AssertionError(
            "gate_mechanism() was called during a --stop-after exploration run -- "
            "this is exactly the regression this test exists to catch: mechanism "
            "reads 9jq-train-run.json, which cannot exist before training has run."
        )

    with mock.patch.object(jq_gates, "gate_render", return_value=fake_render), \
         mock.patch.object(jq_gates, "gate_exploration", return_value=fake_exploration), \
         mock.patch.object(jq_gates, "gate_mechanism", side_effect=_mechanism_must_not_be_called) as mech_mock:
        rc = jq_gates.main(["--stop-after", "exploration"])

    assert rc == 0, "a --stop-after exploration run must exit 0 when exploration itself succeeds"
    mech_mock.assert_not_called()

    result_path = tmp_path / "9jq-gate-result.json"
    assert result_path.is_file(), "main() must write 9jq-gate-result.json on every exit path, including --stop-after"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result.get("halted_at") is None, (
        f"a clean --stop-after exploration stop must not be recorded as a halt, got halted_at={result.get('halted_at')!r}"
    )
    assert "exploration" in result.get("rung_distributions", {}), (
        "the exploration rung distribution must be recorded even on a --stop-after stop"
    )


def test_exploration_dead_halts_before_mechanism_not_after(jq_gates, tmp_path):
    """The EXPLORATION-DEAD path is also gated BEFORE mechanism -- a dead
    exploration must halt on its own named cause, never fall through to a
    'missing train-run.json' error that would misattribute the halt reason."""
    fake_render = {"row_count": 36, "dry_run": False}
    fake_exploration_dead = jq_gates.Halted(
        "exploration",
        "groups_containing_strict == 0 -- GRPO's (r-mean)/(std+eps) can never point at a "
        "rung the policy never samples.",
    )

    def _mechanism_must_not_be_called(*args, **kwargs):
        raise AssertionError("gate_mechanism() must never run after an EXPLORATION-DEAD halt")

    with mock.patch.object(jq_gates, "gate_render", return_value=fake_render), \
         mock.patch.object(jq_gates, "gate_exploration", side_effect=fake_exploration_dead), \
         mock.patch.object(jq_gates, "gate_mechanism", side_effect=_mechanism_must_not_be_called) as mech_mock:
        rc = jq_gates.main([])  # full run, no --stop-after -- must still halt at exploration, not mechanism

    assert rc == 1
    mech_mock.assert_not_called()

    result = json.loads((tmp_path / "9jq-gate-result.json").read_text(encoding="utf-8"))
    assert result["halted_at"] == "exploration"
    assert result["verdict"] == "EXPLORATION-DEAD"
    assert result["classification"] == "EXPLORATION-DEAD"
    assert "train-run" not in (result.get("reason") or ""), (
        "the halt reason must be the exploration cause, never a stray train-run.json message"
    )
