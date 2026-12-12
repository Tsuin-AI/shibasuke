"""Tests for training.dispatcher (TrainingDispatcher ABC) and
training.dispatcher_modal (ModalTrainingDispatcher) -- TRN-01, D-01.

`modal` is never installed in this project's local .venv310 (dispatch-only
role; the actual training run happens on Modal's cloud, not locally --
RESEARCH.md Environment Availability / Pitfall 10). dispatcher_modal.py
imports `modal` lazily inside each method precisely so it can be exercised
here via a fake module injected into sys.modules, with no real Modal
account/network call required.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

from training.dispatcher import TrainingDispatcher
from training.dispatcher_modal import ModalTrainingDispatcher


class _FakeOutputExpiredError(Exception):
    pass


class _FakeFunctionCall:
    def __init__(self, job_id, behavior, timeouts_seen=None):
        self.job_id = job_id
        self._behavior = behavior
        self._timeouts_seen = timeouts_seen

    def get(self, timeout=None):
        if self._timeouts_seen is not None:
            self._timeouts_seen.append(timeout)
        kind = self._behavior.get(self.job_id, "unknown")
        if kind == "done":
            return {"adapter_path": "/adapters/demo-dev/v1", "metrics": {"train_loss": 0.1}}
        if kind == "running":
            raise TimeoutError("still running")
        if kind == "expired":
            raise _FakeOutputExpiredError("result expired")
        raise KeyError(f"no such job {self.job_id!r}")


class _FakeSpawnedCall:
    """Deliberately has NO .get() method -- if dispatch() ever called .get()
    on the spawned handle (blocking behavior), this would raise
    AttributeError and fail the non-blocking test immediately."""

    def __init__(self, object_id):
        self.object_id = object_id


class _FakeFunction:
    def __init__(self, recorder):
        self._recorder = recorder

    def spawn(self, **kwargs):
        self._recorder["spawn_called"] = True
        self._recorder["spawn_kwargs"] = kwargs
        return _FakeSpawnedCall("job-123")


class _FakeFileEntry:
    def __init__(self, path, is_dir=False):
        self.path = path
        self.type = "DIRECTORY" if is_dir else "FILE"


class _FakeVolume:
    """Deterministic stand-in for modal.Volume -- a tiny in-memory
    "filesystem" of {path: bytes} plus one nested subdirectory, enough to
    exercise sync_adapter_files' recursive-download logic without a real
    Modal Volume/account."""

    _FILES = {
        "adapters/demo-dev/v3/adapter_config.json": b'{"r": 4}',
        "adapters/demo-dev/v3/adapter_model.safetensors": b"\x00\x01\x02fake-weights",
        "adapters/demo-dev/v3/nested/extra.json": b"{}",
    }

    @classmethod
    def from_name(cls, name):
        assert name == "ai-twin-adapters"
        return cls()

    def listdir(self, path, recursive=False):
        assert recursive is True
        entries = []
        seen_dirs = set()
        for p in self._FILES:
            if not p.startswith(path.rstrip("/") + "/"):
                continue
            entries.append(_FakeFileEntry(p, is_dir=False))
            parent = os.path.dirname(p)
            while parent and parent != path and parent not in seen_dirs:
                seen_dirs.add(parent)
                entries.append(_FakeFileEntry(parent, is_dir=True))
                parent = os.path.dirname(parent)
        return entries

    def read_file(self, path):
        return iter([self._FILES[path]])


@pytest.fixture
def fake_modal(monkeypatch):
    recorder: dict = {"timeouts_seen": []}
    behavior = {"job-done": "done", "job-running": "running", "job-expired": "expired"}

    fake = types.ModuleType("modal")
    fake.Function = types.SimpleNamespace(from_name=lambda app, fn: _FakeFunction(recorder))
    fake.FunctionCall = types.SimpleNamespace(
        from_id=lambda job_id: _FakeFunctionCall(job_id, behavior, recorder["timeouts_seen"])
    )
    fake.exception = types.SimpleNamespace(OutputExpiredError=_FakeOutputExpiredError)
    fake.Volume = _FakeVolume

    monkeypatch.setitem(sys.modules, "modal", fake)
    return recorder


def test_training_dispatcher_is_abstract():
    with pytest.raises(TypeError):
        TrainingDispatcher()


def test_modal_dispatcher_is_a_training_dispatcher():
    assert issubclass(ModalTrainingDispatcher, TrainingDispatcher)


def test_dispatch_returns_job_id_without_blocking(fake_modal):
    d = ModalTrainingDispatcher()
    job_id = d.dispatch("demo-dev", {"rows": []})
    assert job_id == "job-123"
    assert fake_modal["spawn_called"] is True
    assert fake_modal["spawn_kwargs"]["dev_id"] == "demo-dev"
    assert fake_modal["spawn_kwargs"]["config"] == {"rows": []}


def test_poll_reports_running_without_blocking(fake_modal):
    d = ModalTrainingDispatcher()
    assert d.poll("job-running") == "running"
    assert fake_modal["timeouts_seen"] == [0], "poll() must call get(timeout=0), never blocking"


def test_poll_reports_done(fake_modal):
    d = ModalTrainingDispatcher()
    assert d.poll("job-done") == "done"


def test_poll_reports_expired(fake_modal):
    d = ModalTrainingDispatcher()
    assert d.poll("job-expired") == "expired"


def test_fetch_result_returns_completed_payload(fake_modal):
    d = ModalTrainingDispatcher()
    result = d.fetch_result("job-done")
    assert result["adapter_path"] == "/adapters/demo-dev/v1"
    assert result["metrics"] == {"train_loss": 0.1}


def test_poll_unknown_job_id_raises_informative_error_not_bare_keyerror(fake_modal):
    d = ModalTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.poll("no-such-job")
    assert "no-such-job" in str(excinfo.value)


def test_fetch_result_unknown_job_id_raises_informative_error_not_bare_keyerror(fake_modal):
    d = ModalTrainingDispatcher()
    with pytest.raises(RuntimeError) as excinfo:
        d.fetch_result("no-such-job")
    assert "no-such-job" in str(excinfo.value)


def test_sync_adapter_files_downloads_all_files_preserving_structure(fake_modal, tmp_path):
    d = ModalTrainingDispatcher()
    local_dir = str(tmp_path / "synced")

    result = d.sync_adapter_files("/adapters/demo-dev/v3", local_dir)

    assert result == local_dir
    assert (tmp_path / "synced" / "adapter_config.json").read_bytes() == b'{"r": 4}'
    assert (tmp_path / "synced" / "adapter_model.safetensors").read_bytes() == (
        b"\x00\x01\x02fake-weights"
    )
    assert (tmp_path / "synced" / "nested" / "extra.json").read_bytes() == b"{}"
