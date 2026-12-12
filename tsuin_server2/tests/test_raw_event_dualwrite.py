"""Tests for the raw-event dual-write across all four live capture paths
(Phase 7 plan 07-05, BETA-03/BETA-06): the TWIN_RAW_EVENTS rollback flag, the
commit path (routers/events.py), the feedback + conversation paths
(routers/feedback.py, capture/conversation_feedback.py), and the Discord
elicitation path (capture/inquiry.py). Fully offline / GPU-free: real temp
git repos + FsCorpusStore for the commit path (mirrors
tests/test_inquiry_ask.py's harness), a fake in-memory store for the
elicitation section (mirrors tests/test_inquiry_answer.py's _FakeStore), and
TestClient + dependency_overrides for the feedback router (mirrors
tests/test_retention_scope.py).

Sections mirror the plan's three tasks:
    1. TWIN_RAW_EVENTS rollback flag + the commit path
    2. feedback + conversation path dual-writes
    3. the Discord elicitation path
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import git
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import capture.conversation_feedback as cf
import routers.events as events_module
from capture import inquiry
from capture.config import get_raw_events_enabled
from capture.security import require_secret
from routers import feedback as feedback_router
from storage.fs_corpus_store import FsCorpusStore
from storage.provider import get_store

_NOW = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)


# === Task 1: the rollback flag + the commit path dual-write =====================


# --- get_raw_events_enabled: fail-safe-ON convention ----------------------------


def test_get_raw_events_enabled_true_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    assert get_raw_events_enabled() is True


def test_get_raw_events_enabled_true_on_typo(monkeypatch):
    monkeypatch.setenv("TWIN_RAW_EVENTS", "banana")
    assert get_raw_events_enabled() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "FALSE", "Off"])
def test_get_raw_events_enabled_false_for_shared_falsy_set(monkeypatch, falsy):
    monkeypatch.setenv("TWIN_RAW_EVENTS", falsy)
    assert get_raw_events_enabled() is False


# --- _process_commit integration (real temp git repo + FsCorpusStore) ----------


@pytest.fixture()
def temp_watch_dir(monkeypatch, tmp_path):
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    monkeypatch.setenv("TWIN_WATCH_DIR", str(watch_dir))
    return watch_dir


def _init_repo_with_commit(watch_dir: Path, repo_name: str) -> str:
    repo_path = watch_dir / repo_name
    repo_path.mkdir()
    repo = git.Repo.init(repo_path)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test Dev")
        cw.set_value("user", "email", "dev@example.com")
    file_path = repo_path / "hello.txt"
    file_path.write_text("hello world\nline2\nline3\n")
    repo.index.add([str(file_path)])
    commit = repo.index.commit("initial commit")
    return commit.hexsha


def _setup(temp_watch_dir, monkeypatch, tmp_path, *, gate_env: str | None = "unset"):
    dev_id = "dev@example.com"
    repo_name = "sample-repo"
    sha = _init_repo_with_commit(temp_watch_dir, repo_name)

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TWIN_DATA_DIR", str(data_dir))
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    if gate_env == "unset":
        monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    elif gate_env is not None:
        monkeypatch.setenv("TWIN_RAW_EVENTS", gate_env)
    store = FsCorpusStore(str(data_dir))
    store.set_consent(dev_id, repo_name)

    monkeypatch.setattr(
        events_module, "generate_training_hypothesis", lambda dev_name, diff: ("my think", "my hypothesis")
    )
    return dev_id, repo_name, sha, store


def test_process_commit_appends_commit_observed_and_hypothesis_generated(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id, repo_name, sha, store = _setup(temp_watch_dir, monkeypatch, tmp_path)

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"
    hid = result["hypothesis_id"]

    events = store.list_raw_events(dev_id)
    kinds = [e["event_kind"] for e in events]
    assert kinds.count("commit_observed") == 1
    assert kinds.count("hypothesis_generated") == 1

    commit_event = next(e for e in events if e["event_kind"] == "commit_observed")
    assert commit_event["payload"]["sha"] == sha
    assert commit_event["source"] == "git_commit"

    hyp_event = next(e for e in events if e["event_kind"] == "hypothesis_generated")
    assert hyp_event["payload"]["hypothesis_id"] == hid
    assert hyp_event["payload"]["sha"] == sha
    assert hyp_event["payload"]["twin_think"] == "my think"
    assert hyp_event["payload"]["twin_hypothesis"] == "my hypothesis"

    # ChatML-side writes are unaffected: still saved + still queued.
    assert store.get_commit_event(dev_id, sha) is not None
    assert store.get_pending_hypothesis(dev_id, hid) is not None


def test_commit_observed_diff_is_full_diff_text_not_depth_truncated_summary(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id, repo_name, sha, store = _setup(temp_watch_dir, monkeypatch, tmp_path)

    events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    commit_event = next(e for e in store.list_raw_events(dev_id) if e["event_kind"] == "commit_observed")
    saved_commit_event = store.get_commit_event(dev_id, sha)

    # The raw event's diff must be the FULL diff -- byte-equal to nothing
    # depth-truncated, and specifically unequal to diff_or_summary (which
    # the default "truncated" depth always reshapes with a trailing
    # "Changed files:" footer, per capture/diff_depth.py).
    assert commit_event["payload"]["diff"] != saved_commit_event["diff_or_summary"]
    assert "Changed files:" not in commit_event["payload"]["diff"]
    assert commit_event["payload"]["diff"].strip() != ""


def test_reprocess_same_sha_does_not_double_append_commit_observed(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id, repo_name, sha, store = _setup(temp_watch_dir, monkeypatch, tmp_path)

    events_module.reprocess_after_consent(store, dev_id, repo_name, sha)
    events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    events = store.list_raw_events(dev_id)
    commit_observed_events = [e for e in events if e["event_kind"] == "commit_observed"]
    assert len(commit_observed_events) == 1
    # hypothesis_generated is NOT idempotency-guarded (a fresh hid is minted
    # every _process_commit call) -- so a second run legitimately produces a
    # second hypothesis_generated event, one per hid.
    assert len([e for e in events if e["event_kind"] == "hypothesis_generated"]) == 2


def test_raw_events_disabled_yields_zero_raw_appends_and_unchanged_behavior(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id, repo_name, sha, store = _setup(temp_watch_dir, monkeypatch, tmp_path, gate_env="0")

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"
    assert store.list_raw_events(dev_id) == []
    # Every other observable behavior is unchanged.
    assert store.get_commit_event(dev_id, sha) is not None
    hid = result["hypothesis_id"]
    assert store.get_pending_hypothesis(dev_id, hid) is not None


def test_raising_append_raw_event_does_not_break_commit_path(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id, repo_name, sha, store = _setup(temp_watch_dir, monkeypatch, tmp_path)

    def _raise(dev_id, event):
        raise RuntimeError("boom")

    monkeypatch.setattr(store, "append_raw_event", _raise)

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"
    assert store.get_commit_event(dev_id, sha) is not None
    hid = result["hypothesis_id"]
    assert store.get_pending_hypothesis(dev_id, hid) is not None


# === Task 2: feedback + conversation path dual-writes ===========================


# --- routers/feedback.py::submit_feedback ---------------------------------------


def _feedback_client(store):
    app = FastAPI()
    app.include_router(feedback_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


def _seed_pending_hypothesis(store, dev_id="dev-a", hid="hid-1", **overrides):
    record = {
        "hid": hid,
        "sha": "abc1234def",
        "repo": "sample-repo",
        "message": "a commit",
        "diff_or_summary": "diff summary",
        "twin_think": "think",
        "twin_hypothesis": "guess",
        "diff_depth": "truncated",
        "skip_count": 0,
        "created_at": "2026-08-11T00:00:00+00:00",
    }
    record.update(overrides)
    store.put_pending_hypothesis(dev_id, record)
    return record


def test_submit_feedback_appends_feedback_given_with_matching_row_id(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = FsCorpusStore(str(tmp_path))
    _seed_pending_hypothesis(store)
    client = _feedback_client(store)

    resp = client.post(
        "/feedback",
        json={
            "dev_id": "dev-a",
            "hypothesis_id": "hid-1",
            "free_text": "It was for the refresh-token race.",
            "intent": "fix race",
            "why": "auth was flaky",
        },
    )

    assert resp.status_code == 200
    row_id = resp.json()["row_id"]

    events = store.list_raw_events("dev-a")
    feedback_events = [e for e in events if e["event_kind"] == "feedback_given"]
    assert len(feedback_events) == 1
    event = feedback_events[0]
    assert event["payload"]["row_id"] == row_id
    assert event["payload"]["free_text"] == "It was for the refresh-token race."
    assert event["payload"]["structured_fields"] == {"intent": "fix race", "why": "auth was flaky"}
    assert list(event["payload"]["structured_fields"].keys()) == ["intent", "why"]

    rows = store.list_training_rows("dev-a")
    assert len(rows) == 1
    assert rows[0]["row_id"] == row_id


def test_submit_feedback_unaffected_response_and_row_write(tmp_path, monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = FsCorpusStore(str(tmp_path))
    _seed_pending_hypothesis(store)
    client = _feedback_client(store)

    resp = client.post(
        "/feedback",
        json={"dev_id": "dev-a", "hypothesis_id": "hid-1", "free_text": "reasoning"},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "saved"
    assert "row_id" in body
    assert len(store.list_training_rows("dev-a")) == 1
    # pending hypothesis removed exactly as before
    assert store.get_pending_hypothesis("dev-a", "hid-1") is None


def test_submit_feedback_raw_events_disabled_still_writes_row_but_no_raw_event(tmp_path, monkeypatch):
    monkeypatch.setenv("TWIN_RAW_EVENTS", "0")
    store = FsCorpusStore(str(tmp_path))
    _seed_pending_hypothesis(store)
    client = _feedback_client(store)

    resp = client.post(
        "/feedback",
        json={"dev_id": "dev-a", "hypothesis_id": "hid-1", "free_text": "reasoning"},
    )

    assert resp.status_code == 200
    assert len(store.list_training_rows("dev-a")) == 1
    assert store.list_raw_events("dev-a") == []


def test_submit_feedback_raising_append_raw_event_does_not_break_path(tmp_path, monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = FsCorpusStore(str(tmp_path))
    _seed_pending_hypothesis(store)

    def _raise(dev_id, event):
        raise RuntimeError("boom")

    monkeypatch.setattr(store, "append_raw_event", _raise)
    client = _feedback_client(store)

    resp = client.post(
        "/feedback",
        json={"dev_id": "dev-a", "hypothesis_id": "hid-1", "free_text": "reasoning"},
    )

    assert resp.status_code == 200
    assert resp.json()["status"] == "saved"
    assert len(store.list_training_rows("dev-a")) == 1


# --- capture/conversation_feedback.py::capture_conversation_feedback -----------


class _FakeConvStore:
    def __init__(self):
        self.rows = []
        self.raw_events = []

    def append_training_row(self, dev_id, row):
        self.rows.append((dev_id, row))

    def append_raw_event(self, dev_id, event):
        self.raw_events.append((dev_id, event))


def test_capture_conversation_feedback_appends_three_linked_raw_events(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = _FakeConvStore()
    monkeypatch.setattr(cf, "get_store", lambda: store)

    row = cf.capture_conversation_feedback(
        dev_id="demo-dev",
        question="why the auth refactor?",
        twin_answer="for cleanliness",
        twin_think="reasoning about it",
        correction="no, it was the refresh-token race",
        source_ref="555",
    )

    assert len(store.rows) == 1
    kinds = {e["event_kind"] for _, e in store.raw_events}
    assert kinds == {"question_asked", "twin_answered", "correction_given"}

    refs = {e["payload"]["question_ref"] for _, e in store.raw_events if "question_ref" in e["payload"]}
    assert refs == {"555"}
    question_event = next(e for _, e in store.raw_events if e["event_kind"] == "question_asked")
    assert question_event["payload"]["source_ref"] == "555"

    correction_event = next(e for _, e in store.raw_events if e["event_kind"] == "correction_given")
    assert correction_event["payload"]["row_id"] == row["row_id"]
    assert correction_event["payload"]["correction"] == "no, it was the refresh-token race"

    answered_event = next(e for _, e in store.raw_events if e["event_kind"] == "twin_answered")
    assert answered_event["payload"]["twin_answer"] == "for cleanliness"
    assert answered_event["payload"]["twin_think"] == "reasoning about it"


def test_capture_conversation_feedback_still_writes_exactly_one_row(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = _FakeConvStore()
    monkeypatch.setattr(cf, "get_store", lambda: store)

    row = cf.capture_conversation_feedback(
        dev_id="demo-dev", question="q?", twin_answer="a", correction="c", source_ref="1",
    )

    assert len(store.rows) == 1
    assert store.rows[0][1] is row


def test_capture_conversation_feedback_raw_events_disabled_writes_row_only(monkeypatch):
    monkeypatch.setenv("TWIN_RAW_EVENTS", "0")
    store = _FakeConvStore()
    monkeypatch.setattr(cf, "get_store", lambda: store)

    cf.capture_conversation_feedback(
        dev_id="demo-dev", question="q?", twin_answer="a", correction="c", source_ref="1",
    )

    assert len(store.rows) == 1
    assert store.raw_events == []


def test_capture_conversation_feedback_raising_append_raw_event_does_not_break_path(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = _FakeConvStore()

    def _raise(dev_id, event):
        raise RuntimeError("boom")

    monkeypatch.setattr(store, "append_raw_event", _raise)
    monkeypatch.setattr(cf, "get_store", lambda: store)

    row = cf.capture_conversation_feedback(
        dev_id="demo-dev", question="q?", twin_answer="a", correction="c", source_ref="1",
    )

    assert len(store.rows) == 1
    assert store.rows[0][1] is row


# === Task 3: the Discord elicitation path (capture/inquiry.py) ==================


_NOW3 = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)


class _FakeInquiryStore:
    """Mirrors tests/test_inquiry_answer.py's _FakeStore, extended with the
    raw-event surface this task adds."""

    def __init__(self):
        self._questions: dict[str, dict[str, dict]] = {}
        self._skills: dict[str, dict[str, str]] = {}
        self.raw_events: list[tuple[str, dict]] = []

    # questions
    def put_question(self, dev_id, record):
        self._questions.setdefault(dev_id, {})[record["qid"]] = dict(record)
        return record

    def list_questions(self, dev_id):
        return [dict(r) for r in self._questions.get(dev_id, {}).values()]

    def get_question(self, dev_id, qid):
        rec = self._questions.get(dev_id, {}).get(qid)
        return dict(rec) if rec is not None else None

    def update_question(self, dev_id, qid, patch):
        bucket = self._questions.get(dev_id, {})
        current = bucket.get(qid)
        if current is None:
            return None
        current.update(patch)
        return dict(current)

    def list_dev_ids_with_questions(self):
        return list(self._questions.keys())

    # skills
    def write_skill(self, dev_id, name, markdown):
        self._skills.setdefault(dev_id, {})[name] = markdown

    def list_skills(self, dev_id):
        return sorted(self._skills.get(dev_id, {}).keys())

    def read_skill(self, dev_id, name):
        return self._skills.get(dev_id, {}).get(name)

    # raw events
    def append_raw_event(self, dev_id, event):
        self.raw_events.append((dev_id, event))

    def list_raw_events(self, dev_id):
        return [dict(e) for d, e in self.raw_events if d == dev_id]


def _asked_record3(store, dev_id="dev-a", **overrides):
    record = inquiry.build_question_record(
        dev_id, "repo", "abc1234def", "Why did you make Location immutable?",
        now=_NOW3, changed_files=["a.py"], selection_score=0.75, selection_rank=1,
    )
    record["state"] = "asked"
    record["asked_count"] = 1
    record["last_asked_at"] = _NOW3.isoformat()
    record.update(overrides)
    store.put_question(dev_id, record)
    return record


async def _ok_send_dm3(dev_id, text):
    return True


def test_answering_appends_twin_question_asked_and_developer_answered(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    record = _asked_record3(store)

    def stub_draft(sop_text):
        return "---\nname: why-abc1234\ndescription: d\n---\n\nbody"

    answer = "Because immutability prevents accidental cross-thread mutation."
    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", answer, store, draft=stub_draft, send_dm=_ok_send_dm3, now=_NOW3)
    )

    assert consumed is True
    events = store.list_raw_events("dev-a")
    kinds = [e["event_kind"] for e in events]
    assert kinds.count("twin_question_asked") == 1
    assert kinds.count("developer_answered") == 1

    question_event = next(e for e in events if e["event_kind"] == "twin_question_asked")
    assert question_event["payload"]["question"] == record["question"]
    assert question_event["payload"]["qid"] == record["qid"]
    assert question_event["payload"]["selection_score"] == 0.75
    assert question_event["payload"]["selection_rank"] == 1

    answered_event = next(e for e in events if e["event_kind"] == "developer_answered")
    assert answered_event["payload"]["qid"] == record["qid"]
    assert answered_event["payload"]["answer_text"] == answer

    # The record's stored answer_text and the raw event's are identical strings.
    stored = store.get_question("dev-a", record["qid"])
    assert stored["answer_text"] == answered_event["payload"]["answer_text"] == answer


def test_answering_appends_both_events_even_when_draft_raises(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    record = _asked_record3(store)

    def raising_draft(sop_text):
        raise RuntimeError("no model loaded")

    consumed = asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", "because reasons", store, draft=raising_draft, send_dm=_ok_send_dm3, now=_NOW3
        )
    )

    assert consumed is True
    events = store.list_raw_events("dev-a")
    assert {e["event_kind"] for e in events} == {"twin_question_asked", "developer_answered"}
    stored = store.get_question("dev-a", record["qid"])
    assert stored["answer_text"] == "because reasons"


def test_decline_appends_no_developer_answered_event(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    _asked_record3(store)

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "skip", store, send_dm=_ok_send_dm3, now=_NOW3))

    assert consumed is True
    assert store.list_raw_events("dev-a") == []


def test_confirmation_reply_appends_no_second_developer_answered_event(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    _asked_record3(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "yes", store, send_dm=_ok_send_dm3, now=_NOW3))

    assert consumed is True
    assert store.list_skills("dev-a") == ["why-abc1234"]
    # the answer/question events were only ever appended at the ANSWER step,
    # never at the confirmation step -- this record never went through it in
    # this test, so no raw events exist at all.
    assert store.list_raw_events("dev-a") == []


def test_raw_events_disabled_leaves_handle_owner_reply_unchanged(monkeypatch):
    monkeypatch.setenv("TWIN_RAW_EVENTS", "0")
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    record = _asked_record3(store)

    def stub_draft(sop_text):
        return "---\nname: why-abc1234\ndescription: d\n---\n\nbody"

    answer = "because reasons"
    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", answer, store, draft=stub_draft, send_dm=_ok_send_dm3, now=_NOW3)
    )

    assert consumed is True
    assert store.list_raw_events("dev-a") == []
    stored = store.get_question("dev-a", record["qid"])
    assert stored["answer_text"] == answer
    assert stored["draft_markdown"].startswith("---")


def test_raising_append_raw_event_does_not_break_elicitation_path(monkeypatch):
    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeInquiryStore()
    record = _asked_record3(store)

    def _raise(dev_id, event):
        raise RuntimeError("boom")

    monkeypatch.setattr(store, "append_raw_event", _raise)

    def stub_draft(sop_text):
        return "---\nname: why-abc1234\ndescription: d\n---\n\nbody"

    answer = "because reasons"
    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", answer, store, draft=stub_draft, send_dm=_ok_send_dm3, now=_NOW3)
    )

    assert consumed is True
    stored = store.get_question("dev-a", record["qid"])
    assert stored["answer_text"] == answer
    assert stored["draft_markdown"].startswith("---")
