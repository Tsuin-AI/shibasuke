"""Tests for main.py's Phase-4 cron-scheduler startup wiring (CRON-03/CRON-08):
`_launch_cron_scheduler` is a no-op in co-hosted mode and launches
`cron_loop.run_cron_loop` exactly once (double-launch guard) in isolated
mode, registered via `on_startup.append` (not a second startup-event
decorator), plus the schedules/notifications router mounts.

Follows tests/test_discord_bots.py's exact convention for testing main.py:
main.py loads the real base model at import time (a pre-existing,
environment-dependent pattern this plan doesn't change), so the behavioral
tests below are skipped (not failed) when that import isn't possible on
this machine; the static source-wiring check always runs, independent of
whether main.py can be imported.
"""

from __future__ import annotations

import asyncio
import os

import pytest

try:
    import main as _main_module

    _MAIN_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - environment-dependent
    _main_module = None
    _MAIN_IMPORT_ERROR = _e


_needs_main = pytest.mark.skipif(
    _main_module is None,
    reason=f"main.py could not be imported in this environment: {_MAIN_IMPORT_ERROR!r}",
)


@_needs_main
def test_launch_cron_scheduler_creates_task_in_isolated_mode(monkeypatch):
    monkeypatch.setattr(_main_module, "get_hosting_mode", lambda: "isolated")
    monkeypatch.setattr(_main_module, "_cron_scheduler_launched", False)

    calls = []

    async def _fake_run_cron_loop(store, server):
        calls.append((store, server))

    monkeypatch.setattr(_main_module.cron_loop, "run_cron_loop", _fake_run_cron_loop)

    async def _drive():
        await _main_module._launch_cron_scheduler()
        await asyncio.sleep(0)  # let the scheduled create_task actually run

    asyncio.run(_drive())

    assert len(calls) == 1
    assert _main_module._cron_scheduler_launched is True


@_needs_main
def test_launch_cron_scheduler_noop_in_co_hosted_mode(monkeypatch):
    monkeypatch.setattr(_main_module, "get_hosting_mode", lambda: "co-hosted")
    monkeypatch.setattr(_main_module, "_cron_scheduler_launched", False)

    calls = []

    async def _fake_run_cron_loop(store, server):
        calls.append((store, server))

    monkeypatch.setattr(_main_module.cron_loop, "run_cron_loop", _fake_run_cron_loop)

    async def _drive():
        await _main_module._launch_cron_scheduler()
        await asyncio.sleep(0)

    asyncio.run(_drive())

    assert calls == []
    # Co-hosted mode must never flip the double-launch guard either, so a
    # later restart into isolated mode can still launch normally.
    assert _main_module._cron_scheduler_launched is False


@_needs_main
def test_launch_cron_scheduler_guards_against_double_launch(monkeypatch):
    monkeypatch.setattr(_main_module, "get_hosting_mode", lambda: "isolated")
    monkeypatch.setattr(_main_module, "_cron_scheduler_launched", False)

    calls = []

    async def _fake_run_cron_loop(store, server):
        calls.append((store, server))

    monkeypatch.setattr(_main_module.cron_loop, "run_cron_loop", _fake_run_cron_loop)

    async def _drive_twice():
        await _main_module._launch_cron_scheduler()
        await _main_module._launch_cron_scheduler()
        await asyncio.sleep(0)

    asyncio.run(_drive_twice())

    assert len(calls) == 1  # second call is a no-op (already launched)


@_needs_main
def test_main_has_exactly_one_cron_scheduler_startup_handler():
    assert _main_module.app.router.on_startup.count(_main_module._launch_cron_scheduler) == 1


def _all_route_paths(app) -> set[str]:
    """Flatten top-level routes AND any nested `_IncludedRouter` wrapper's
    own sub-routes (the shape `app.include_router(...)` produces on the
    FastAPI/Starlette version pinned in this repo's .venv310)."""
    paths: set[str] = set()
    for route in app.routes:
        path = getattr(route, "path", None)
        if path is not None:
            paths.add(path)
        nested = getattr(getattr(route, "original_router", None), "routes", None)
        if nested:
            paths.update(getattr(r, "path", "") for r in nested)
    return paths


@_needs_main
def test_main_mounts_schedules_and_notifications_routers():
    paths = _all_route_paths(_main_module.app)
    assert any(p.startswith("/schedules") for p in paths)
    assert any(p.startswith("/notifications") for p in paths)


def test_main_source_wires_cron_scheduler_gate_and_routers():
    """Static grep-equivalent check, importable-independent of whether the
    live model/checkpoint is available on this machine (unlike the tests
    above, this one always runs)."""
    main_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")
    with open(main_path, "r", encoding="utf-8") as f:
        source = f.read()

    assert "on_startup.append(_launch_cron_scheduler)" in source
    assert "create_task(cron_loop.run_cron_loop" in source
    assert "app.include_router(schedules_router.router)" in source
    assert "app.include_router(notifications_router.router)" in source

    # The hosting-mode gate must be checked BEFORE create_task is reached,
    # inside _launch_cron_scheduler's own body (T-04-05-02).
    func_start = source.index("async def _launch_cron_scheduler")
    registration_idx = source.index("on_startup.append(_launch_cron_scheduler)")
    func_body = source[func_start:registration_idx]
    assert "get_hosting_mode()" in func_body
    assert func_body.index("get_hosting_mode()") < func_body.index("create_task(")

    # Not a second @app.on_event("startup") decorator -- the existing static
    # source check elsewhere counts exactly one such decorator occurrence.
    assert source.count('@app.on_event("startup")') == 1
