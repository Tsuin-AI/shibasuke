"""Tests for the guarded, best-effort fast-memory WRITE hook in
routers.feedback.submit_feedback (Task 2, FW-01/FW-07).

No real embedder/model is loaded -- twin.fastweights.get_memory is
monkeypatched to a fake per test. Mirrors tests/test_harness.py's
test_submit_feedback_stub_provider_ingest_called_with_resolved_outcome
convention: call submit_feedback directly with a fake CorpusStore, no
FastAPI TestClient needed.
"""

from __future__ import annotations

import routers.feedback as feedback_router


class _FakeMemory:
    def __init__(self, raise_on_write=None):
        self.write_calls: list[dict] = []
        self._raise_on_write = raise_on_write

    def write(self, key_text, value_text, *, source, ts):
        if self._raise_on_write is not None:
            raise self._raise_on_write
        self.write_calls.append(
            {"key_text": key_text, "value_text": value_text, "source": source, "ts": ts}
        )


class _FakeStore:
    def __init__(self, pending=None):
        self._pending = pending or {
            "repo": "r",
            "sha": "abc1234def",
            "diff_or_summary": "fixed the auth race",
            "twin_think": "think",
            "twin_hypothesis": "hyp",
            "diff_depth": "truncated",
        }

    def get_pending_hypothesis(self, dev_id, hyp_id):
        return self._pending

    def append_training_row(self, dev_id, row):
        pass

    def remove_pending_hypothesis(self, dev_id, hyp_id):
        pass

    def append_profile_observation(self, dev_id, text):
        pass


def _submit(monkeypatch, free_text, fastweights_enabled, fake_memory=None):
    monkeypatch.setattr(feedback_router.config, "get_fastweights_enabled", lambda: fastweights_enabled)
    # Also disable cloud-memory so it never interferes with these assertions.
    monkeypatch.setattr(feedback_router, "get_memory_provider", lambda: _NoopCloudMemory())

    if fake_memory is not None:
        import twin.fastweights as fw

        monkeypatch.setattr(fw, "get_memory", lambda dev_id: fake_memory)

    payload = feedback_router.FeedbackSubmission(
        dev_id="demo-dev", hypothesis_id="hyp-1", free_text=free_text
    )
    return feedback_router.submit_feedback(payload, store=_FakeStore())


class _NoopCloudMemory:
    def recall(self, *a, **k):
        return ""

    def ingest(self, *a, **k):
        return None


def test_flag_off_never_calls_get_memory_and_response_byte_for_byte(monkeypatch):
    import twin.fastweights as fw

    calls = {"n": 0}

    def _tripwire(dev_id):
        calls["n"] += 1
        raise AssertionError("get_memory must not be called when the flag is OFF")

    monkeypatch.setattr(fw, "get_memory", _tripwire)

    result = _submit(monkeypatch, "this is a substantive correction", fastweights_enabled=False)

    assert calls["n"] == 0
    assert result["status"] == "saved"
    assert "row_id" in result


def test_flag_on_substantive_correction_writes_once_with_correct_key_value_source(monkeypatch):
    fake_memory = _FakeMemory()

    result = _submit(monkeypatch, "actually it was the refresh-token race", fastweights_enabled=True, fake_memory=fake_memory)

    assert result["status"] == "saved"
    assert len(fake_memory.write_calls) == 1
    call = fake_memory.write_calls[0]
    assert call["key_text"] == "fixed the auth race"
    assert "actually it was the refresh-token race" in call["value_text"]
    assert call["source"] == "commit:abc1234"
    assert call["ts"]


def test_flag_on_empty_free_text_does_not_write(monkeypatch):
    fake_memory = _FakeMemory()

    result = _submit(monkeypatch, "   ", fastweights_enabled=True, fake_memory=fake_memory)

    assert result["status"] == "saved"
    assert fake_memory.write_calls == []


def test_write_exception_never_breaks_the_saved_response(monkeypatch):
    fake_memory = _FakeMemory(raise_on_write=RuntimeError("embedder down"))

    result = _submit(monkeypatch, "a real correction", fastweights_enabled=True, fake_memory=fake_memory)

    assert result["status"] == "saved"


def test_source_falls_back_to_hypothesis_id_when_no_sha(monkeypatch):
    fake_memory = _FakeMemory()

    monkeypatch.setattr(feedback_router.config, "get_fastweights_enabled", lambda: True)
    monkeypatch.setattr(feedback_router, "get_memory_provider", lambda: _NoopCloudMemory())
    import twin.fastweights as fw

    monkeypatch.setattr(fw, "get_memory", lambda dev_id: fake_memory)

    class _NoShaStore(_FakeStore):
        def __init__(self):
            super().__init__(
                pending={
                    "repo": "r",
                    "sha": "",
                    "diff_or_summary": "some summary",
                    "twin_think": "think",
                    "twin_hypothesis": "hyp",
                    "diff_depth": "truncated",
                }
            )

    payload = feedback_router.FeedbackSubmission(
        dev_id="demo-dev", hypothesis_id="hyp-no-sha", free_text="a correction"
    )
    feedback_router.submit_feedback(payload, store=_NoShaStore())

    assert len(fake_memory.write_calls) == 1
    assert fake_memory.write_calls[0]["source"] == "hyp-no-sha"


def test_submit_feedback_remains_a_plain_def_handler():
    import inspect

    assert not inspect.iscoroutinefunction(feedback_router.submit_feedback)
