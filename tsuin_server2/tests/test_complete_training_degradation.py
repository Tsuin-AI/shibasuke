"""Tests for the training-degradation response contract (260722-04w):

- `/complete` (main.py, programmatic) returns HTTP 503 with
  `{"status": "training", "message": ..., "retry_after": 30}` while
  `twin.is_training()` is True -- it used to return a 200 wait-string; that
  behavior changed in this same commit.
- `/twin/ask` (routers/twin_ask.py, chat UI) is UNCHANGED: it stays HTTP 200
  with `{"answer": training_wait_message(), ...}` via
  `twin.harness.handle_question`'s own is_training() guard.

main.py loads the real base model + demo-dev adapter at import time (a
pre-existing, Phase-1-inherited pattern this task doesn't change) and
depends on a machine-specific local checkpoint path. Try the import once;
if the local model/checkpoint isn't available on this machine, skip these
tests instead of failing the whole suite -- mirrors tests/test_discord_bots.py's
existing try/except-around-`import main` convention.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

try:
    import main as _main_module

    _MAIN_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - environment-dependent
    _main_module = None
    _MAIN_IMPORT_ERROR = _e

pytestmark = pytest.mark.skipif(
    _main_module is None,
    reason=f"main.py could not be imported in this environment: {_MAIN_IMPORT_ERROR}",
)


@pytest.fixture
def complete_client():
    return TestClient(_main_module.app)


@pytest.fixture
def _reset_training_flag():
    import twin

    twin.set_training(False)
    yield
    twin.set_training(False)


def test_complete_returns_503_while_training(complete_client, _reset_training_flag):
    import twin

    twin.set_training(True)
    resp = complete_client.post("/complete", json={"msg": "hello"})
    assert resp.status_code == 503
    body = resp.json()["detail"]
    assert body["status"] == "training"
    assert body["retry_after"] == 30
    assert "message" in body


def test_complete_flush_short_circuits_before_training_guard(complete_client, _reset_training_flag):
    """/flush is handled before the is_training() guard even when training is
    in progress -- it never touches the model, so it should keep working."""
    import twin

    twin.set_training(True)
    resp = complete_client.post("/complete", json={"msg": "/flush"})
    assert resp.status_code == 200


def test_twin_ask_stays_200_with_wait_message_while_training(monkeypatch, _reset_training_flag):
    """Unlike /complete, /twin/ask keeps its existing 200 contract -- the
    chat UI degrades to a wait-message reply, not an HTTP error."""
    import twin
    from fastapi import FastAPI
    from routers import twin_ask as twin_ask_router
    from capture.security import require_secret

    twin.set_training(True)

    async def fake_hq(dev_id, question):
        from twin.harness import handle_question

        return await handle_question(dev_id, question)

    monkeypatch.setattr(twin_ask_router, "handle_question", fake_hq)
    app = FastAPI()
    app.include_router(twin_ask_router.router)
    app.dependency_overrides[require_secret] = lambda: None
    client = TestClient(app)

    resp = client.post("/twin/ask", json={"question": "why refactor auth?"})
    assert resp.status_code == 200
    d = resp.json()
    assert d["answer"] == twin.training_wait_message()
    assert d["confidence"]["label"] == "Training"
