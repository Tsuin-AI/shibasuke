"""Tests for routers/schedules.py (CRON-07 CRUD + CRON-08 trigger seam).

Uses FastAPI's TestClient against a minimal app mounting only the
schedules router, backed by a real FsCorpusStore over tmp_path (round-trip
CRUD against actual files, same convention as test_fs_corpus_store_schedules.py)
with `scheduler.executor.run_job` monkeypatched for the trigger test (per
the plan's <action>). A separate test wires the REAL require_secret
dependency (mirrors test_training_router.py's `test_serving_mode_requires_secret`)
to prove the whole router -- including the trigger endpoint -- is
require_secret-gated.
"""

from __future__ import annotations

import capture.security as security_module
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.security import require_secret
from routers import schedules as schedules_router
from storage.fs_corpus_store import FsCorpusStore
from storage.provider import get_store

SAMPLE_JOB = {
    "id": "job-1",
    "created_at": "2026-07-29T00:00:00+00:00",
    "schedule": {"kind": "daily", "at": "07:00", "tz": "UTC"},
    "action": {"intent": "weather", "location": "Tokyo"},
    "condition": "rain chance is more than 70%",
    "notify": {"in_app": True, "discord": True},
    "enabled": True,
    "last_run": None,
    "last_result": None,
}


def _make_client(store):
    app = FastAPI()
    app.include_router(schedules_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def test_list_schedules_returns_saved_jobs(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.save_schedule("demo-dev", SAMPLE_JOB)
    client = _make_client(store)

    resp = client.get("/schedules/demo-dev")

    assert resp.status_code == 200
    assert resp.json() == [SAMPLE_JOB]


def test_list_schedules_empty_for_unknown_dev(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.get("/schedules/no-such-dev")

    assert resp.status_code == 200
    assert resp.json() == []


def test_patch_toggles_enabled_and_returns_updated_job(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.save_schedule("demo-dev", SAMPLE_JOB)
    client = _make_client(store)

    resp = client.patch("/schedules/demo-dev/job-1", json={"enabled": False})

    assert resp.status_code == 200
    assert resp.json()["enabled"] is False
    # Round-trips through the store, not just the response.
    assert store.get_schedule("demo-dev", "job-1")["enabled"] is False


def test_patch_missing_job_returns_404(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.patch("/schedules/demo-dev/does-not-exist", json={"enabled": False})

    assert resp.status_code == 404


def test_delete_removes_job_and_returns_status(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.save_schedule("demo-dev", SAMPLE_JOB)
    client = _make_client(store)

    resp = client.delete("/schedules/demo-dev/job-1")

    assert resp.status_code == 200
    assert resp.json() == {"status": "deleted"}
    assert store.get_schedule("demo-dev", "job-1") is None


def test_delete_missing_job_returns_404(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.delete("/schedules/demo-dev/does-not-exist")

    assert resp.status_code == 404


def test_run_calls_executor_run_job_not_inlined(tmp_path, monkeypatch):
    store = FsCorpusStore(str(tmp_path))
    store.save_schedule("demo-dev", SAMPLE_JOB)
    client = _make_client(store)

    calls = []

    async def fake_run_job(dev_id, job, store_arg, server, *, now=None):
        calls.append((dev_id, job["id"], server))
        return {"holds": True, "notified": True}

    fake_server = object()
    monkeypatch.setattr(schedules_router, "run_job", fake_run_job)
    monkeypatch.setattr(schedules_router, "get_server", lambda: fake_server)

    resp = client.post("/schedules/demo-dev/job-1/run")

    assert resp.status_code == 200
    assert resp.json() == {"holds": True, "notified": True}
    assert len(calls) == 1
    assert calls[0][0] == "demo-dev"
    assert calls[0][1] == "job-1"
    assert calls[0][2] is fake_server


def test_run_missing_job_returns_404_without_calling_run_job(tmp_path, monkeypatch):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    calls = []

    async def fake_run_job(dev_id, job, store_arg, server, *, now=None):
        calls.append((dev_id, job))
        return {"holds": False, "notified": False}

    monkeypatch.setattr(schedules_router, "run_job", fake_run_job)

    resp = client.post("/schedules/demo-dev/does-not-exist/run")

    assert resp.status_code == 404
    assert calls == []


def test_router_rejects_missing_secret_with_401(monkeypatch, tmp_path):
    """Unlike `_make_client` (which overrides require_secret away), this
    test wires the REAL dependency with a configured secret so a missing
    X-Twin-Secret header is rejected -- proving the whole router, including
    the trigger endpoint, is require_secret-gated (T-04-05-01/T-04-05-04)."""
    monkeypatch.setattr(security_module, "get_shared_secret", lambda: "s3cr3t")

    store = FsCorpusStore(str(tmp_path))
    app = FastAPI()
    app.include_router(schedules_router.router)
    app.dependency_overrides[get_store] = lambda: store
    unsecret_client = TestClient(app)

    assert unsecret_client.get("/schedules/demo-dev").status_code == 401
    assert unsecret_client.patch("/schedules/demo-dev/job-1", json={"enabled": False}).status_code == 401
    assert unsecret_client.delete("/schedules/demo-dev/job-1").status_code == 401
    assert unsecret_client.post("/schedules/demo-dev/job-1/run").status_code == 401
