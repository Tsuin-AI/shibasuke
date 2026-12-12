"""Tests for routers/readiness.py (per-developer corpus-readiness endpoint).

Mirrors test_notifications_router.py conventions: a real FsCorpusStore over
tmp_path, a `_make_client(store)` helper overriding get_store/require_secret,
and a require_secret-real-dependency test proving the 401 gate. No import
from `twin/` -- no model load, no network, no sleep.
"""

from __future__ import annotations

import capture.security as security_module
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.security import require_secret
from routers import readiness as readiness_router
from storage.fs_corpus_store import FsCorpusStore
from storage.provider import get_store


def _make_client(store):
    app = FastAPI()
    app.include_router(readiness_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def test_readiness_reports_a_fully_populated_corpus(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    store.write_skill("demo-dev", "deploy-runbook", "Deploy carefully.")
    store.write_skill("demo-dev", "rollback-plan", "Roll back safely.")
    for i in range(3):
        store.append_training_row("demo-dev", {"row": i})
    store.write_profile("demo-dev", "Demo dev prefers small commits.")
    store.set_kv("demo-dev", {"k1": "v1", "k2": "v2"})
    client = _make_client(store)

    resp = client.get("/readiness/demo-dev")

    assert resp.status_code == 200
    body = resp.json()
    assert body["skills"] == {"count": 2, "ready": True}
    assert body["training_rows"] == {"count": 3, "ready": True}
    assert body["profile"] == {"present": True, "ready": True}
    assert body["memory"] == {"count": 2, "ready": True}
    assert body["empty_components"] == []
    assert body["ready"] is True


def test_readiness_reports_an_entirely_empty_corpus_as_200_not_404(tmp_path):
    # Absence of data is a reported state, not a failure -- explicitly NOT a
    # 404. This is the S2 case: a dev_id that has never had anything
    # captured yet.
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.get("/readiness/never-seen-dev")

    assert resp.status_code == 200
    assert resp.status_code != 404
    body = resp.json()
    assert body["skills"] == {"count": 0, "ready": False}
    assert body["training_rows"] == {"count": 0, "ready": False}
    assert body["profile"] == {"present": False, "ready": False}
    assert body["memory"] == {"count": 0, "ready": False}
    # Exact list, exact order -- pins the deterministic ordering.
    assert body["empty_components"] == ["skills", "training_rows", "profile", "memory"]
    assert body["ready"] is False


def test_readiness_reports_a_partially_populated_corpus_the_real_d2_shape(tmp_path):
    # Profile + training rows present, but zero skills and zero memory --
    # this is the exact case the endpoint exists for: a caller sees at a
    # glance which component is the empty one.
    store = FsCorpusStore(str(tmp_path))
    store.write_profile("d2", "S2's profile.")
    for i in range(3):
        store.append_training_row("d2", {"row": i})
    client = _make_client(store)

    resp = client.get("/readiness/d2")

    assert resp.status_code == 200
    body = resp.json()
    assert body["empty_components"] == ["skills", "memory"]
    assert body["skills"]["ready"] is False
    assert body["training_rows"]["ready"] is True
    assert body["profile"]["ready"] is True
    assert body["ready"] is False


def test_readiness_response_never_leaks_corpus_content(tmp_path):
    # This is the developer's private captured knowledge and this endpoint
    # must not become an exfiltration path. Write a distinctive sentinel
    # into every component, then assert none of them appear anywhere in the
    # raw serialized response body -- a raw substring check cannot be fooled
    # by nesting.
    store = FsCorpusStore(str(tmp_path))

    profile_sentinel = "PROFILESENTINELxq7"
    skill_name_sentinel = "SKILLNAMESENTINELz9"
    skill_body_sentinel = "SKILLBODYSENTINELp3"
    row_sentinel = "ROWFREETEXTSENTINELw4"
    kv_key_sentinel = "KVKEYSENTINELm2"
    kv_value_sentinel = "KVVALUESENTINELn8"

    store.write_profile("secretive-dev", f"Profile body: {profile_sentinel}")
    store.write_skill("secretive-dev", skill_name_sentinel, f"Skill body: {skill_body_sentinel}")
    store.append_training_row(
        "secretive-dev",
        {"commit_sha": "abc123", "feedback": {"free_text": row_sentinel}},
    )
    store.set_kv("secretive-dev", {kv_key_sentinel: kv_value_sentinel})

    client = _make_client(store)
    resp = client.get("/readiness/secretive-dev")

    assert resp.status_code == 200
    for sentinel in (
        profile_sentinel,
        skill_name_sentinel,
        skill_body_sentinel,
        row_sentinel,
        kv_key_sentinel,
        kv_value_sentinel,
    ):
        assert sentinel not in resp.text

    # Leaf-type walk: every scalar leaf value in the parsed JSON must be an
    # int, a bool, or a string drawn from the known component-name set plus
    # the dev_id itself -- so a future field carrying a free string fails
    # here rather than shipping.
    known_names = {"secretive-dev", "skills", "training_rows", "profile", "memory"}

    def _walk(node):
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)
        elif isinstance(node, bool):
            pass
        elif isinstance(node, int):
            pass
        elif isinstance(node, str):
            assert node in known_names, f"unexpected free string leaked in response: {node!r}"
        else:
            raise AssertionError(f"unexpected leaf type: {type(node)}")

    _walk(resp.json())


def test_router_rejects_missing_secret_with_401(monkeypatch, tmp_path):
    monkeypatch.setattr(security_module, "get_shared_secret", lambda: "s3cr3t")

    store = FsCorpusStore(str(tmp_path))
    app = FastAPI()
    app.include_router(readiness_router.router)
    app.dependency_overrides[get_store] = lambda: store
    unsecret_client = TestClient(app)

    assert unsecret_client.get("/readiness/demo-dev").status_code == 401
    assert unsecret_client.get("/readiness/health").status_code == 401


def test_readiness_health_is_liveness_only(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.get("/readiness/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body == {"status": "ok", "router": "readiness"}
    readiness_field_names = {"skills", "training_rows", "profile", "memory", "empty_components", "ready"}
    assert not (set(body.keys()) & readiness_field_names)


def test_readiness_invalid_dev_id_returns_400(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    client = _make_client(store)

    resp = client.get("/readiness/$$$")

    assert resp.status_code == 400
