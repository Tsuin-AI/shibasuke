"""Tests for the vllm-only background watchdog wired into main.py (quick
task 260723-er0, Task 3).

main.py loads the real base model at import time (a pre-existing, Phase-1
-inherited pattern this plan doesn't change) and depends on a machine
-specific local checkpoint path -- not something to fake in a fast/portable
unit suite. Following the precedent in test_discord_bots.py's
`test_main_source_wires_startup_hook_to_create_task_run_all_bots`, this
module proves the watchdog's wiring via a plain source-text read (no
`import main`), so it stays GPU-free, import-safe, and deterministic on any
machine regardless of whether the local checkpoint is present.
"""

from __future__ import annotations

import os
from pathlib import Path

_MAIN_PATH = Path(__file__).resolve().parent.parent / "main.py"
_SOURCE = _MAIN_PATH.read_text(encoding="utf-8")


def test_main_py_exists_and_is_readable():
    assert _MAIN_PATH.is_file()
    assert _SOURCE  # non-empty


# --- thread construction -----------------------------------------------------


def test_watchdog_thread_constructed_as_daemon_with_expected_name():
    assert 'name="vllm-watchdog"' in _SOURCE
    assert "daemon=True" in _SOURCE
    # both attributes belong to the same Thread(...) construction
    thread_idx = _SOURCE.index("threading.Thread(")
    construction_end = _SOURCE.index(")", thread_idx)
    construction_src = _SOURCE[thread_idx:construction_end]
    assert 'name="vllm-watchdog"' in construction_src
    assert "daemon=True" in construction_src
    assert "target=_vllm_watchdog_loop" in construction_src


# --- _start_vllm_watchdog early-return guard ----------------------------------


def test_start_watchdog_early_returns_unless_vllm_engine():
    start_idx = _SOURCE.index("def _start_vllm_watchdog(")
    stop_idx = _SOURCE.index("def _stop_vllm_watchdog(")
    body = _SOURCE[start_idx:stop_idx]
    assert 'if _serve_engine() != "vllm":' in body
    assert "return" in body


# --- watchdog loop: is_training() guard before ensure_healthy() --------------


def test_watchdog_loop_checks_is_training_before_ensure_healthy():
    loop_idx = _SOURCE.index("def _vllm_watchdog_loop(")
    start_idx = _SOURCE.index("def _start_vllm_watchdog(")
    body = _SOURCE[loop_idx:start_idx]
    assert "_twin.is_training()" in body
    assert "_vllm.ensure_healthy()" in body
    # the is_training() check must precede the ensure_healthy() call so a
    # training run is never interrupted by a respawn attempt.
    assert body.index("_twin.is_training()") < body.index("_vllm.ensure_healthy()")


# --- _vllm_health_interval reads TWIN_VLLM_HEALTH_INTERVAL, default 20 -------


def test_health_interval_reads_env_var_with_default_20():
    interval_idx = _SOURCE.index("def _vllm_health_interval(")
    loop_idx = _SOURCE.index("def _vllm_watchdog_loop(")
    body = _SOURCE[interval_idx:loop_idx]
    assert "TWIN_VLLM_HEALTH_INTERVAL" in body
    assert '"20"' in body


# --- build_twin_server wires _start_vllm_watchdog() in its vllm branch -------


def test_build_twin_server_calls_start_watchdog_in_vllm_branch():
    build_idx = _SOURCE.index("def build_twin_server(")
    unload_idx = _SOURCE.index("def unload_twin_model(")
    body = _SOURCE[build_idx:unload_idx]
    assert '_serve_engine() == "vllm"' in body
    assert "_start_vllm_watchdog()" in body
    # the call must be inside the vllm branch, after spawn()/load_lora
    vllm_branch_idx = body.index('if _serve_engine() == "vllm":')
    start_call_idx = body.index("_start_vllm_watchdog()")
    spawn_idx = body.index("_vllm.spawn(")
    assert vllm_branch_idx < spawn_idx < start_call_idx


# --- _shutdown_vllm_sidecar stops the watchdog BEFORE killing the sidecar ----


def test_shutdown_hook_stops_watchdog_before_kill():
    shutdown_idx = _SOURCE.index('def _shutdown_vllm_sidecar(')
    # the function body ends at the next top-level def/decorator; grab a
    # generous fixed-size window since it's the last def before other code.
    body = _SOURCE[shutdown_idx:shutdown_idx + 1000]
    stop_idx = body.index("_stop_vllm_watchdog()")
    kill_idx = body.index("_vllm.kill()")
    assert stop_idx < kill_idx


def test_stop_watchdog_is_defined_and_joins_the_thread():
    stop_idx = _SOURCE.index("def _stop_vllm_watchdog(")
    # bounded window covering the function body
    body = _SOURCE[stop_idx:stop_idx + 600]
    assert "_vllm_watchdog_stop.set()" in body
    assert ".join(" in body


def test_threading_module_is_imported():
    assert "import threading" in _SOURCE


def test_routers_training_module_is_untouched_by_this_plan():
    """Static guard mirroring this plan's own scope boundary: the watchdog
    wiring lives entirely in main.py; routers/training.py must never
    reference the watchdog/vllm engine internals."""
    training_router_path = (
        Path(os.path.dirname(os.path.abspath(__file__))).parent / "routers" / "training.py"
    )
    source = training_router_path.read_text(encoding="utf-8")
    assert "_vllm_watchdog" not in source
    assert "vllm_engine" not in source
