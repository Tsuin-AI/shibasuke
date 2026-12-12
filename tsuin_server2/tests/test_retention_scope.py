"""Tests for the retention-scope endpoints on routers/consent.py (BETA-01).

Same conventions as test_schedules_router.py/test_notifications_router.py: a
real FsCorpusStore over tmp_path, plus a require_secret-real-dependency test
proving the 401 gate.
"""

from __future__ import annotations

import capture.security as security_module
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.security import require_secret
from routers import consent as consent_router
from storage.fs_corpus_store import FsCorpusStore
from storage.provider import get_store

SAMPLE_SCOPE = {
    "dev_id": "demo-dev",
    "accepted_on": "2026-08-04",
    "accepted_scope_text": (
        "I agree my commits, DM replies, and elicited answers may be used to train my AI twin."
    ),
    "reuse_for_future_training": True,
}


def _make_client(store):
    app = FastAPI()
    app.include_router(consent_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def test_post_retention_scope_persists_and_returns_record(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.post("/consent/retention-scope", json=SAMPLE_SCOPE)

    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted_on"] == "2026-08-04"
    assert body["accepted_scope_text"] == SAMPLE_SCOPE["accepted_scope_text"]
    assert body["reuse_for_future_training"] is True
    assert "recorded_at" in body and body["recorded_at"]


def test_get_retention_scope_returns_persisted_record_not_404(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)
    client.post("/consent/retention-scope", json=SAMPLE_SCOPE)

    resp = client.get("/consent/retention-scope/demo-dev")

    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted_on"] == "2026-08-04"
    assert body["accepted_scope_text"] == SAMPLE_SCOPE["accepted_scope_text"]
    assert body["reuse_for_future_training"] is True


def test_get_dev_id_route_still_resolves_to_pre_existing_consent_handler(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.set_consent("demo-dev", "demo-repo")
    client = _make_client(store)

    resp = client.get("/consent/demo-dev")

    assert resp.status_code == 200
    body = resp.json()
    # The pre-existing handler returns the per-repo consent map keyed by
    # repo name -- not a retention-scope record shape -- proving the
    # literal /retention-scope/{dev_id} path is not shadowed by this route
    # and vice versa.
    assert "demo-repo" in body
    assert "consented_at" in body["demo-repo"]


def test_post_retention_scope_missing_accepted_on_returns_422(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    payload = {k: v for k, v in SAMPLE_SCOPE.items() if k != "accepted_on"}
    resp = client.post("/consent/retention-scope", json=payload)

    assert resp.status_code == 422


def test_post_retention_scope_missing_accepted_scope_text_returns_422(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    payload = {k: v for k, v in SAMPLE_SCOPE.items() if k != "accepted_scope_text"}
    resp = client.post("/consent/retention-scope", json=payload)

    assert resp.status_code == 422


def test_retention_scope_routes_require_secret(monkeypatch, tmp_path):
    """Unlike `_make_client` (which overrides require_secret away), this
    test wires the REAL dependency with a configured secret so a missing
    X-Twin-Secret header is rejected -- proving both new routes are
    require_secret-gated, exactly like the rest of the router."""
    monkeypatch.setattr(security_module, "get_shared_secret", lambda: "s3cr3t")

    store = FsCorpusStore(str(tmp_path))
    app = FastAPI()
    app.include_router(consent_router.router)
    app.dependency_overrides[get_store] = lambda: store
    unsecret_client = TestClient(app)

    assert unsecret_client.post("/consent/retention-scope", json=SAMPLE_SCOPE).status_code == 401
    assert unsecret_client.get("/consent/retention-scope/demo-dev").status_code == 401
