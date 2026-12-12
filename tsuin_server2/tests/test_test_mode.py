"""Tests for the runtime TEST/MAINTENANCE MODE toggle in twin/harness.py —
set_test_mode/get_test_mode and the handle_question short-circuit.

GPU-free: imports no torch/transformers. Async cases use asyncio.run
(mirroring tests/test_harness.py's convention — no pytest-asyncio dependency).
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from twin import harness


@pytest.fixture(autouse=True)
def _snapshot_test_mode():
    """Save/restore harness._TEST_MODE around every test so no test leaks
    global toggle state into another."""
    before = dict(harness._TEST_MODE)
    try:
        yield
    finally:
        harness._TEST_MODE["on"] = before["on"]
        harness._TEST_MODE["msg"] = before["msg"]


# --- state helpers -----------------------------------------------------------

def test_default_state_is_off():
    assert harness.get_test_mode()["on"] is False


def test_set_test_mode_flips_on_and_off():
    state = harness.set_test_mode(True)
    assert state["on"] is True
    assert harness.get_test_mode()["on"] is True

    state = harness.set_test_mode(False)
    assert state["on"] is False
    assert harness.get_test_mode()["on"] is False


def test_msg_semantics_none_and_empty_preserve_prior_non_empty_replaces():
    default_msg = harness.get_test_mode()["msg"]

    # None/"" leave the default message unchanged.
    assert harness.set_test_mode(True, None)["msg"] == default_msg
    assert harness.set_test_mode(True, "")["msg"] == default_msg

    # A non-empty msg replaces it.
    state = harness.set_test_mode(True, "custom stock reply")
    assert state["msg"] == "custom stock reply"

    # Subsequent None/"" preserve the now-current ("custom") message.
    assert harness.set_test_mode(False, None)["msg"] == "custom stock reply"
    assert harness.set_test_mode(True, "")["msg"] == "custom stock reply"


def test_get_and_set_return_copies_not_internal_state():
    got = harness.get_test_mode()
    got["on"] = True
    got["msg"] = "mutated externally"
    fresh = harness.get_test_mode()
    assert fresh["on"] is False
    assert fresh["msg"] != "mutated externally"

    set_result = harness.set_test_mode(True, "real msg")
    set_result["msg"] = "mutated after set"
    fresh2 = harness.get_test_mode()
    assert fresh2["msg"] == "real msg"


# --- short-circuit behavior ---------------------------------------------------

def _tripwire(*args, **kwargs):
    raise AssertionError("model/retrieval path must not be hit while test mode is ON")


def test_short_circuit_on_returns_stock_tuple_without_touching_model(monkeypatch):
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness, "get_store", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)

    harness.set_test_mode(True, "STOCK")

    result = asyncio.run(harness.handle_question("demo-dev", "anything"))

    assert result == ("STOCK", "", "", [])




# --- import hygiene -----------------------------------------------------------

def test_importing_harness_pulls_no_torch_or_transformers():
    tsuin_server2_dir = Path(__file__).resolve().parent.parent
    script = (
        "import twin.harness, sys\n"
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
