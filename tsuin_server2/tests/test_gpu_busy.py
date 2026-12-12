"""Tests for the GPU-busy layer (quick task 260903-gbz): busy_reason() /
busy_wait_message() / busy_badge() in twin/__init__.py, plus the four
user-facing guard sites that consume it.

GPU-free: imports no torch/transformers, never imports main.py. Async cases
use asyncio.run (mirrors tests/test_hedge_flag.py's convention -- no
pytest-asyncio dependency).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import pytest

import twin


@pytest.fixture(autouse=True)
def _reset_training_flag():
    """Mirrors test_training_router.py's _reset_training_flag -- no test may
    leak the process-wide training flag into another."""
    twin.set_training(False)
    yield
    twin.set_training(False)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))
    return tmp_path


def _write_sentinel(data_dir, payload, *, mtime_offset_s=None):
    path = data_dir / twin.GPU_BUSY_SENTINEL
    path.write_text(json.dumps(payload), encoding="utf-8")
    if mtime_offset_s is not None:
        now = os.stat(path).st_mtime
        os.utime(path, (now + mtime_offset_s, now + mtime_offset_s))
    return path


def _dead_pid() -> int:
    """A pid guaranteed not to be alive: spawn a trivial child, wait for it
    to exit and be reaped, then hand back its now-recycled-safe pid."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = proc.pid
    proc.wait()
    return pid


# --- Task 1: the busy layer itself ------------------------------------------


def test_no_sentinel_not_training_is_not_busy(data_dir):
    assert twin.busy_reason() is None
    assert twin.busy_wait_message() is None
    assert twin.busy_badge() == ("", "")


def test_training_wins_regardless_of_sentinel(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    twin.set_training(True)

    assert twin.busy_reason() == "training"
    assert twin.busy_wait_message() == twin.training_wait_message()
    assert twin.busy_badge() == ("🔧", "Training")


def test_fresh_sentinel_own_pid_reports_experiment(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid(), "note": "internal task id"})

    assert twin.busy_reason() == "experiment"
    message = twin.busy_wait_message()
    assert message is not None
    assert "experiment" in message.lower()
    assert any(w in message.lower() for w in ("shortly", "wait", "moment"))
    badge = twin.busy_badge()
    assert badge[1] != "Training"
    assert badge != ("", "")


def test_experiment_message_never_uses_training_or_learning_words(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    message = twin.busy_wait_message().lower()
    for banned in ("train", "training", "trained", "learn", "learning"):
        assert banned not in message


def test_experiment_note_never_appears_in_user_facing_message(data_dir, capsys):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid(), "note": "260902-n6x depth sweep"})

    message = twin.busy_wait_message()

    assert "260902-n6x" not in message
    captured = capsys.readouterr()
    assert "260902-n6x depth sweep" in captured.out


def test_stale_sentinel_is_not_busy(data_dir, monkeypatch):
    monkeypatch.setenv("TWIN_GPU_BUSY_MAX_AGE_S", "10")
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()}, mtime_offset_s=-3600)

    assert twin.busy_reason() is None
    assert twin.busy_wait_message() is None


def test_dead_pid_sentinel_is_not_busy(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": _dead_pid()})

    assert twin.busy_reason() is None
    assert twin.busy_wait_message() is None


def test_no_pid_sentinel_within_age_bound_is_busy(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment"})

    assert twin.busy_reason() == "experiment"


def test_malformed_json_sentinel_is_not_busy_and_does_not_raise(data_dir):
    path = data_dir / twin.GPU_BUSY_SENTINEL
    path.write_text("not json{{{", encoding="utf-8")

    assert twin.busy_reason() is None
    assert twin.busy_wait_message() is None


def test_directory_sentinel_is_not_busy_and_does_not_raise(data_dir):
    (data_dir / twin.GPU_BUSY_SENTINEL).mkdir()

    assert twin.busy_reason() is None


def test_unrecognised_reason_is_not_busy(data_dir):
    _write_sentinel(data_dir, {"reason": "vacation", "pid": os.getpid()})

    assert twin.busy_reason() is None


def test_missing_sentinel_file_is_not_busy_and_does_not_raise(data_dir):
    # data_dir exists but no GPU_BUSY file was ever written.
    assert twin.busy_reason() is None
    assert twin.busy_wait_message() is None
    assert twin.busy_badge() == ("", "")


# --- Task 2: the four user-facing guard sites --------------------------------

from capture import ama as _ama  # noqa: E402
from routers import questionnaire as _questionnaire  # noqa: E402
from routers import skills as _skills  # noqa: E402
from twin import harness  # noqa: E402


def _tripwire(*args, **kwargs):
    raise AssertionError("this collaborator must not be reached while busy")


def test_handle_question_during_train_returns_todays_exact_tuple(data_dir, monkeypatch):
    """No sentinel needed -- real is_training() alone must reproduce the
    pre-260903-gbz 4-tuple byte-for-byte (D-04)."""
    monkeypatch.setattr(harness, "get_store", _tripwire)
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)
    twin.set_training(True)

    result = asyncio.run(harness.handle_question("demo-dev", "anything"))

    assert result == (twin.training_wait_message(), "🔧", "Training", [])


def test_handle_question_with_experiment_sentinel_short_circuits(data_dir, monkeypatch):
    monkeypatch.setattr(harness, "get_store", _tripwire)
    monkeypatch.setattr(harness.retrieval, "retrieve", _tripwire)
    monkeypatch.setattr(harness, "build_agent", _tripwire)
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})

    answer, emoji, label, sources = asyncio.run(harness.handle_question("demo-dev", "anything"))

    assert answer == twin.busy_wait_message()
    assert (emoji, label) == twin.busy_badge()
    assert label != "Training"
    assert sources == []


def test_handle_question_with_no_sentinel_reaches_normal_path(data_dir, monkeypatch):
    reached = {"get_store": False}

    def _mark_reached():
        reached["get_store"] = True
        raise RuntimeError("stop here -- proves the busy short-circuits were skipped")

    monkeypatch.setattr(harness, "get_store", _mark_reached)

    with pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(harness.handle_question("demo-dev", "anything"))

    assert reached["get_store"] is True


def test_questionnaire_training_detail_during_train():
    twin.set_training(True)
    detail = _questionnaire._training_detail()
    assert detail["status"] == "training"
    assert detail["message"] == twin.training_wait_message()
    assert detail["retry_after"] == 30


def test_questionnaire_training_detail_during_experiment(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    detail = _questionnaire._training_detail()
    assert detail["status"] == "experiment"
    assert detail["status"] != "training"
    assert detail["message"] == twin.busy_wait_message()


def test_skills_training_detail_during_train():
    twin.set_training(True)
    detail = _skills._training_detail()
    assert detail["status"] == "training"
    assert detail["message"] == twin.training_wait_message()


def test_skills_training_detail_during_experiment(data_dir):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    detail = _skills._training_detail()
    assert detail["status"] == "experiment"
    assert detail["status"] != "training"
    assert detail["message"] == twin.busy_wait_message()


def test_skills_draft_guard_uses_busy_reason(data_dir, monkeypatch):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    monkeypatch.setattr(_skills, "draft_skill_markdown", _tripwire)

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        _skills.draft_skill(_skills.SkillDraftRequest(dev_id="demo-dev", sop_text="do the thing"))

    assert excinfo.value.status_code == 503
    assert excinfo.value.detail["status"] == "experiment"


def _raise_training_detail_503(payload, store):
    from fastapi import HTTPException

    raise HTTPException(status_code=503, detail=_questionnaire._training_detail())


def test_ama_busy_branch_uses_experiment_message_during_experiment(data_dir, monkeypatch):
    _write_sentinel(data_dir, {"reason": "experiment", "pid": os.getpid()})
    monkeypatch.setattr(_questionnaire, "submit_answer", _raise_training_detail_503)

    result = asyncio.run(
        _ama.handle_ama_answer("demo-dev", "decision_making", "decision_making_base", "answer text", store=object())
    )

    assert result["busy"] is True
    # AMA_BUSY_SUFFIX_EXPERIMENT, not AMA_BUSY_SUFFIX: the training suffix ends
    # "...once training finishes", so asserting it here would contradict the
    # no-"training" assertion below -- and satisfying THAT pairing would mean
    # making the experiment branch say "training finishes", i.e. reintroducing
    # the exact defect this task exists to remove.
    assert result["text"] == f"{twin.busy_wait_message()} {_ama.AMA_BUSY_SUFFIX_EXPERIMENT}"
    assert "training" not in result["text"].lower()


def test_ama_busy_branch_uses_training_message_during_train(monkeypatch):
    twin.set_training(True)
    monkeypatch.setattr(_questionnaire, "submit_answer", _raise_training_detail_503)

    result = asyncio.run(
        _ama.handle_ama_answer("demo-dev", "decision_making", "decision_making_base", "answer text", store=object())
    )

    assert result["busy"] is True
    assert result["text"] == f"{twin.training_wait_message()} {_ama.AMA_BUSY_SUFFIX}"


def test_no_main_py_edits_in_this_task():
    """Guards against a regression of D-05: this task's diff must never
    touch tsuin_server2/main.py. Enforced at the shell level too (verify
    block), duplicated here so a plain pytest run also catches it."""
    import subprocess as _sp

    out = _sp.run(
        ["git", "diff", "HEAD", "--name-only", "--", "main.py"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    assert out == ""


# --- 260903-1nn: a pid owned by ANOTHER user is alive, not dead ---------------


def test_sentinel_pid_owned_by_another_user_counts_as_alive(data_dir, monkeypatch):
    """os.kill(pid, 0) raises PermissionError when the process exists but belongs
    to someone else. Treating that as a dead pid silently disabled experimenting
    mode for any sweep launched under a different user (observed live on k2 with
    a root-owned pid: the sentinel was valid and fresh, and busy_reason() still
    returned None)."""
    import os as _os

    _write_sentinel(data_dir, {"reason": "experiment", "pid": 4242})

    real_kill = _os.kill

    def _eperm(pid, sig):
        if pid == 4242 and sig == 0:
            raise PermissionError(1, "Operation not permitted")
        return real_kill(pid, sig)

    monkeypatch.setattr(twin.os, "kill", _eperm)
    assert twin.busy_reason() == "experiment"


def test_sentinel_pid_that_is_really_gone_still_reads_as_idle(data_dir, monkeypatch):
    """The EPERM allowance must not weaken the dead-pid check itself."""
    import os as _os

    _write_sentinel(data_dir, {"reason": "experiment", "pid": 4243})

    def _gone(pid, sig):
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(twin.os, "kill", _gone)
    assert twin.busy_reason() is None
