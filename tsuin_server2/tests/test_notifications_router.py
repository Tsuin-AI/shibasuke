"""Tests for routers/notifications.py (CRON-05: pending poll + dismiss).

Same conventions as test_schedules_router.py: a real FsCorpusStore over
tmp_path, plus a require_secret-real-dependency test proving the 401 gate.
"""

from __future__ import annotations

import capture.security as security_module
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.security import require_secret
from routers import notifications as notifications_router
from storage.fs_corpus_store import FsCorpusStore
from storage.provider import get_store

SAMPLE_NOTIFICATION = {
    "id": "n1",
    "job_id": "job-1",
    "title": "Scheduled check fired",
    "condition_text": "rain chance > 70%",
    "observed_value": "82% chance of rain",
    "fired_at": "2026-07-29T07:00:05+00:00",
    "source": "cron",
    "read": False,
}


def _make_client(store):
    app = FastAPI()
    app.include_router(notifications_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def test_pending_returns_unread_notifications(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    client = _make_client(store)

    resp = client.get("/notifications/pending/demo-dev")

    assert resp.status_code == 200
    assert resp.json() == [SAMPLE_NOTIFICATION]


def test_pending_empty_for_unknown_dev(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.get("/notifications/pending/no-such-dev")

    assert resp.status_code == 200
    assert resp.json() == []


def test_dismiss_marks_read_and_drops_from_next_pending_list(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    client = _make_client(store)

    resp = client.post("/notifications/demo-dev/n1/dismiss")

    assert resp.status_code == 200
    assert resp.json() == {"status": "dismissed"}
    assert client.get("/notifications/pending/demo-dev").json() == []


def test_dismiss_missing_notification_returns_404(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.post("/notifications/demo-dev/does-not-exist/dismiss")

    assert resp.status_code == 404


def test_router_rejects_missing_secret_with_401(monkeypatch, tmp_path):
    monkeypatch.setattr(security_module, "get_shared_secret", lambda: "s3cr3t")

    store = FsCorpusStore(str(tmp_path))
    app = FastAPI()
    app.include_router(notifications_router.router)
    app.dependency_overrides[get_store] = lambda: store
    unsecret_client = TestClient(app)

    assert unsecret_client.get("/notifications/pending/demo-dev").status_code == 401
    assert unsecret_client.post("/notifications/demo-dev/n1/dismiss").status_code == 401
