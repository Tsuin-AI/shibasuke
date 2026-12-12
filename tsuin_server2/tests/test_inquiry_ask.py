"""Tests for capture/inquiry.py's grounded question generation, the
commit-hook enqueue, and delivery on the existing cron tick (inquisitive
twin, quick task 260809-ajk, Task 2). Fully offline: fake store + stub
async send_dm (style of tests/test_notify.py), a real temp git repo +
FsCorpusStore for the _process_commit cases (style of
tests/test_reprocess.py), explicit `now` everywhere, no model, no network,
no Discord, no sleep.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import git
import pytest

import routers.events as events_module
from capture import inquiry
from storage.fs_corpus_store import FsCorpusStore

_NOW = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)


# --- generate_question ----------------------------------------------------------


def test_generate_question_keeps_a_good_stub_output():
    def stub(messages):
        return "In d39acc7, why did you make Location immutable instead of defensive-copying?"

    q = inquiry.generate_question(
        "d39acc7abc123def", "make Location immutable", "diff text", ["src/Location.java"],
        generate=stub,
    )
    assert "d39acc7" in q
    assert q.endswith("?")
    assert len(q) <= 300


def test_generate_question_falls_back_when_no_question_mark():
    def stub(messages):
        return "This commit changes some validation logic."

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_falls_back_on_diff_restating_question():
    def stub(messages):
        return "What files did you change in this commit?"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_falls_back_on_multiple_questions():
    def stub(messages):
        return "Which files were touched?\n\nWhy did you do this instead?"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_falls_back_when_generator_raises():
    def stub(messages):
        raise RuntimeError("generation backend unavailable")

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_falls_back_with_no_generator_and_no_model_loaded(monkeypatch):
    import capture.inference as inference_module

    monkeypatch.setattr(inference_module, "MODEL", None)
    monkeypatch.setattr(inference_module, "TOKENIZER", None)

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"])
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_falls_back_on_ungrounded_accepted_text():
    # A cleanly-shaped single question that never names the short sha must
    # still be treated as ungrounded and replaced by the fallback.
    def stub(messages):
        return "Why did you take this approach?"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q


# --- enqueue_question_for_commit -------------------------------------------------


class _FakeQuestionStore:
    def __init__(self):
        self._by_dev: dict[str, dict[str, dict]] = {}

    def put_question(self, dev_id, record):
        self._by_dev.setdefault(dev_id, {})[record["qid"]] = dict(record)
        return record

    def list_questions(self, dev_id):
        return [dict(r) for r in self._by_dev.get(dev_id, {}).values()]

    def get_question(self, dev_id, qid):
        rec = self._by_dev.get(dev_id, {}).get(qid)
        return dict(rec) if rec is not None else None

    def update_question(self, dev_id, qid, patch):
        bucket = self._by_dev.get(dev_id, {})
        current = bucket.get(qid)
        if current is None:
            return None
        current.update(patch)
        return dict(current)

    def list_dev_ids_with_questions(self):
        return list(self._by_dev.keys())


def _stub_generate(messages):
    return "In abc1234, why this approach?"


def test_enqueue_writes_one_pending_record_for_fresh_commit(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()

    record = inquiry.enqueue_question_for_commit(
        store, "dev-a", "repo", "abc1234def", "subject", "diff", ["a.py"],
        generate=_stub_generate, now=_NOW,
    )

    assert record is not None
    assert record["state"] == "pending"
    assert len(store.list_questions("dev-a")) == 1


def test_enqueue_writes_nothing_when_gate_off(monkeypatch):
    monkeypatch.setenv("TWIN_INQUISITIVE_GATE", "0")
    store = _FakeQuestionStore()

    result = inquiry.enqueue_question_for_commit(
        store, "dev-a", "repo", "abc1234def", "subject", "diff", ["a.py"],
        generate=_stub_generate, now=_NOW,
    )

    assert result is None
    assert store.list_questions("dev-a") == []


def test_enqueue_writes_nothing_when_topic_declined(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    declined = inquiry.build_question_record(
        "dev-a", "repo", "sha0000000", "old q?", now=_NOW, changed_files=["a.py"]
    )
    declined["state"] = "declined"
    store.put_question("dev-a", declined)
    assert declined["topic_key"] == "repo:a.py"

    result = inquiry.enqueue_question_for_commit(
        store, "dev-a", "repo", "abc1234def", "subject", "diff", ["a.py"],
        generate=_stub_generate, now=_NOW,
    )

    assert result is None
    assert len(store.list_questions("dev-a")) == 1  # unchanged


def test_enqueue_writes_nothing_when_open_question_exists(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    open_record = inquiry.build_question_record(
        "dev-a", "repo", "sha0000000", "old q?", now=_NOW, changed_files=["z.py"]
    )
    store.put_question("dev-a", open_record)

    result = inquiry.enqueue_question_for_commit(
        store, "dev-a", "repo", "abc1234def", "subject", "diff", ["a.py"],
        generate=_stub_generate, now=_NOW,
    )

    assert result is None
    assert len(store.list_questions("dev-a")) == 1


# --- _process_commit integration (real temp git repo + FsCorpusStore) ------------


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
    file_path.write_text("hello world\n")
    repo.index.add([str(file_path)])
    commit = repo.index.commit("initial commit")
    return commit.hexsha


def test_process_commit_creates_pending_question_alongside_hypothesis(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id = "dev@example.com"
    repo_name = "sample-repo"
    sha = _init_repo_with_commit(temp_watch_dir, repo_name)

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TWIN_DATA_DIR", str(data_dir))
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = FsCorpusStore(str(data_dir))
    store.set_consent(dev_id, repo_name)

    monkeypatch.setattr(
        events_module, "generate_training_hypothesis", lambda dev_name, diff: ("think", "guess")
    )

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"

    questions = store.list_questions(dev_id)
    assert len(questions) == 1
    assert questions[0]["state"] == "pending"
    assert questions[0]["short_sha"] == sha[:7]
    assert sha[:7] in questions[0]["question"]


def test_process_commit_still_returns_hypothesis_ready_when_enqueue_raises(
    temp_watch_dir, monkeypatch, tmp_path
):
    dev_id = "dev@example.com"
    repo_name = "sample-repo"
    sha = _init_repo_with_commit(temp_watch_dir, repo_name)

    data_dir = tmp_path / "data"
    monkeypatch.setenv("TWIN_DATA_DIR", str(data_dir))
    store = FsCorpusStore(str(data_dir))
    store.set_consent(dev_id, repo_name)

    monkeypatch.setattr(
        events_module, "generate_training_hypothesis", lambda dev_name, diff: ("think", "guess")
    )

    def _raise(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(events_module, "enqueue_question_for_commit", _raise)

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"
    assert store.list_questions(dev_id) == []


# --- deliver_due_questions -----------------------------------------------------


def _seed_record(store, dev_id="dev-a", **overrides):
    record = inquiry.build_question_record(dev_id, "repo", "abc1234def", "why?", now=_NOW)
    record.update(overrides)
    store.put_question(dev_id, record)
    return record


def test_deliver_due_questions_sends_and_moves_pending_to_asked(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    store = _FakeQuestionStore()
    record = _seed_record(store, state="pending", asked_count=0, last_asked_at=None)

    sent_calls = []

    async def stub_send_dm(dev_id, text):
        sent_calls.append((dev_id, text))
        return True

    now = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)  # inside working hours (not quiet)
    result = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=now, send_dm=stub_send_dm))

    assert result["state"] == "asked"
    assert result["asked_count"] == 1
    assert result["last_asked_at"] == now.isoformat()
    assert len(sent_calls) == 1
    assert sent_calls[0][0] == "dev-a"
    assert record["question"] in sent_calls[0][1]
    assert "skip" in sent_calls[0][1].lower()


def test_deliver_due_questions_during_quiet_hours_sends_nothing(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    store = _FakeQuestionStore()
    record = _seed_record(store, state="pending", asked_count=0, last_asked_at=None)
    before = store.get_question("dev-a", record["qid"])

    async def stub_send_dm(dev_id, text):
        raise AssertionError("must not be called during quiet hours")

    now = datetime(2026, 8, 9, 20, 0, tzinfo=timezone.utc)  # inside 18:00-08:00 (quiet)
    result = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=now, send_dm=stub_send_dm))

    assert result is None
    assert store.get_question("dev-a", record["qid"]) == before


def test_deliver_due_questions_failed_send_leaves_record_unchanged(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    store = _FakeQuestionStore()
    record = _seed_record(store, state="pending", asked_count=0, last_asked_at=None)
    before = store.get_question("dev-a", record["qid"])

    async def stub_send_dm(dev_id, text):
        return False

    now = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)  # not quiet
    result = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=now, send_dm=stub_send_dm))

    assert result is None
    assert store.get_question("dev-a", record["qid"]) == before


def test_deliver_due_questions_reask_interval_and_cap(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "2")
    # A window that only matches an exact midnight instant -- none of this
    # test's hourly-offset timestamps fall on it, so quiet hours never
    # interferes with the interval/cap arithmetic under test.
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")

    store = _FakeQuestionStore()
    t0 = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
    record = _seed_record(store, state="asked", asked_count=1, last_asked_at=t0.isoformat())

    calls = []

    async def stub_send_dm(dev_id, text):
        calls.append(text)
        return True

    # within the 12h interval -> nothing sent, count unchanged
    t1 = t0 + timedelta(hours=1)
    result1 = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=t1, send_dm=stub_send_dm))
    assert result1 is None
    assert calls == []
    assert store.get_question("dev-a", record["qid"])["asked_count"] == 1

    # after the interval -> resend, asked_count becomes 2
    t2 = t0 + timedelta(hours=13)
    result2 = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=t2, send_dm=stub_send_dm))
    assert result2["asked_count"] == 2
    assert len(calls) == 1

    # after the interval again, still under the cap (2 == max_reasks) -> 3rd send
    t3 = t2 + timedelta(hours=13)
    result3 = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=t3, send_dm=stub_send_dm))
    assert result3["asked_count"] == 3
    assert len(calls) == 2

    # asked_count(3) now exceeds max_reasks(2) -> expires, never sent again
    t4 = t3 + timedelta(hours=13)
    result4 = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=t4, send_dm=stub_send_dm))
    assert result4 is None
    assert len(calls) == 2  # no new send
    assert store.get_question("dev-a", record["qid"])["state"] == "expired"

    # a later tick never sends again
    t5 = t4 + timedelta(hours=13)
    result5 = asyncio.run(inquiry.deliver_due_questions("dev-a", store, now=t5, send_dm=stub_send_dm))
    assert result5 is None
    assert len(calls) == 2


# --- sweep_due_questions ---------------------------------------------------------


def test_sweep_due_questions_visits_every_dev_and_survives_one_raising(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")

    store = _FakeQuestionStore()
    _seed_record(store, dev_id="dev-a", state="pending", asked_count=0, last_asked_at=None)
    _seed_record(store, dev_id="dev-b", state="pending", asked_count=0, last_asked_at=None)

    delivered = []

    async def stub_send_dm(dev_id, text):
        if dev_id == "dev-a":
            raise RuntimeError("discord API down")
        delivered.append(dev_id)
        return True

    asyncio.run(inquiry.sweep_due_questions(store, now=_NOW, send_dm=stub_send_dm))

    assert delivered == ["dev-b"]


def test_sweep_due_questions_survives_list_dev_ids_failure(monkeypatch):
    class _BrokenStore:
        def list_dev_ids_with_questions(self):
            raise RuntimeError("disk error")

    async def stub_send_dm(dev_id, text):
        return True

    # must not raise
    asyncio.run(inquiry.sweep_due_questions(_BrokenStore(), now=_NOW, send_dm=stub_send_dm))
