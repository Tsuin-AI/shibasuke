"""Tests for training.dispatcher_local (LocalTrainingDispatcher, D-01b, TRN-01).

Unlike test_dispatcher.py (which fakes the `modal` SDK), LocalTrainingDispatcher
uses only stdlib subprocess -- so these tests drive a REAL child process: a
hand-rolled tiny script standing in for the not-yet-built
`training.local_pipeline` entrypoint (03-06). A monkeypatched `subprocess.Popen`
substitutes this tiny script for the "-m training.local_pipeline" module
invocation dispatch() builds, while leaving the rest of the launch contract
(argv shape, env) exercised for real -- no fake SDK, no mocked poll/fetch
logic.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from training import dispatcher_local
from training.dispatcher import TrainingDispatcher
from training.dispatcher_local import LocalTrainingDispatcher

_CHILD_SCRIPT_SOURCE = '''
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--dev-id")
parser.add_argument("--config-file")
parser.add_argument("--result-file")
args = parser.parse_args()

with open(args.config_file, encoding="utf-8") as f:
    config = json.load(f)

behavior = config.get("_test_behavior", "success")

if behavior == "success":
    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(
            {"adapter_path": "/tmp/fake-adapter", "metrics": {"train_loss": 0.1}, "version": 1},
            f,
        )
    sys.exit(0)
elif behavior == "crash_no_result":
    sys.exit(1)
elif behavior == "exit_zero_no_result":
    # Exits 0 but never writes the result file -- must still be "failed",
    # not "done" (done requires BOTH returncode==0 AND the result file).
    sys.exit(0)
else:
    raise ValueError(f"unknown behavior {behavior!r}")
'''


class _FakeStore:
    """Stand-in for CorpusStore.adapters_dir -- LocalTrainingDispatcher must
    reach its job bookkeeping through this, never a hand-constructed path."""

    def __init__(self, base):
        self._base = base

    def adapters_dir(self, dev_id):
        d = self._base / "adapters" / dev_id
        d.mkdir(parents=True, exist_ok=True)
        return str(d)


@pytest.fixture
def child_script(tmp_path):
    path = tmp_path / "fake_local_pipeline.py"
    path.write_text(_CHILD_SCRIPT_SOURCE, encoding="utf-8")
    return path


@pytest.fixture
def dispatcher(tmp_path, child_script, monkeypatch):
    monkeypatch.setattr(dispatcher_local, "get_store", lambda: _FakeStore(tmp_path))

    real_popen = subprocess.Popen

    def fake_popen(argv, **kwargs):
        # dispatch() builds [sys.executable, "-m", "training.local_pipeline", ...] --
        # substitute the hand-rolled child script for the module invocation,
        # keeping every other argv element (the --dev-id/--config-file/
        # --result-file flags) and kwargs (env) exactly as dispatch() built them.
        assert argv[0] == sys.executable
        assert argv[1:3] == ["-m", "training.local_pipeline"]
        new_argv = [sys.executable, str(child_script), *argv[3:]]
        return real_popen(new_argv, **kwargs)

    monkeypatch.setattr(dispatcher_local.subprocess, "Popen", fake_popen)
    return LocalTrainingDispatcher()


def _wait_for_terminal(dispatcher, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    status = dispatcher.poll(job_id)
    while status == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        status = dispatcher.poll(job_id)
    return status


def test_local_dispatcher_is_a_training_dispatcher():
    assert issubclass(LocalTrainingDispatcher, TrainingDispatcher)


def test_dispatch_returns_job_id_without_blocking(dispatcher):
    start = time.monotonic()
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "success"})
    elapsed = time.monotonic() - start

    assert isinstance(job_id, str) and job_id
    # dispatch() must return immediately (async submit only) -- the child
    # script itself is trivial/fast, so a generous bound still catches a
    # dispatch() that accidentally blocked on the subprocess.
    assert elapsed < 2.0


def test_poll_reports_running_then_done_for_successful_child(dispatcher):
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "success"})
    # Immediately after dispatch, the child is very likely still starting up
    # or already finished -- either "running" or "done" is a valid first
    # observation; what matters is it reaches "done" within the timeout.
    first = dispatcher.poll(job_id)
    assert first in ("running", "done")

    final = _wait_for_terminal(dispatcher, job_id)
    assert final == "done"


def test_poll_reports_failed_for_crashed_child(dispatcher):
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "crash_no_result"})
    final = _wait_for_terminal(dispatcher, job_id)
    assert final == "failed"


def test_poll_reports_failed_when_exit_zero_but_no_result_file(dispatcher):
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "exit_zero_no_result"})
    final = _wait_for_terminal(dispatcher, job_id)
    assert final == "failed"


def test_fetch_result_returns_parsed_dict_on_success(dispatcher):
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "success"})
    assert _wait_for_terminal(dispatcher, job_id) == "done"

    result = dispatcher.fetch_result(job_id)
    assert result == {"adapter_path": "/tmp/fake-adapter", "metrics": {"train_loss": 0.1}, "version": 1}


def test_fetch_result_raises_informative_runtime_error_on_failed_run(dispatcher):
    job_id = dispatcher.dispatch("demo-dev", {"_test_behavior": "crash_no_result"})
    assert _wait_for_terminal(dispatcher, job_id) == "failed"

    with pytest.raises(RuntimeError) as excinfo:
        dispatcher.fetch_result(job_id)
    assert job_id in str(excinfo.value)


def test_poll_unknown_job_id_raises_informative_runtime_error(dispatcher):
    with pytest.raises(RuntimeError) as excinfo:
        dispatcher.poll("no-such-job")
    assert "no-such-job" in str(excinfo.value)


def test_fetch_result_unknown_job_id_raises_informative_runtime_error(dispatcher):
    with pytest.raises(RuntimeError) as excinfo:
        dispatcher.fetch_result("no-such-job")
    assert "no-such-job" in str(excinfo.value)


def test_sync_adapter_files_is_identity_noop_when_paths_match(dispatcher, tmp_path):
    same_dir = tmp_path / "same"
    same_dir.mkdir()
    (same_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    result = dispatcher.sync_adapter_files(str(same_dir), str(same_dir))
    assert result == str(same_dir)
    assert (same_dir / "adapter_config.json").read_text(encoding="utf-8") == "{}"


def test_sync_adapter_files_copies_when_paths_differ(dispatcher, tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")
    dst_dir = tmp_path / "dst"

    result = dispatcher.sync_adapter_files(str(src_dir), str(dst_dir))
    assert result == str(dst_dir)
    assert (dst_dir / "adapter_config.json").read_text(encoding="utf-8") == '{"r": 4}'
