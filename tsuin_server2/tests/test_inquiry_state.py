"""Tests for capture/inquiry.py's record shape, state machine, and the
CorpusStore persistence for questions (inquisitive twin, quick task
260809-ajk, Task 1). Fully offline: real FsCorpusStore over tmp_path,
explicit `now` everywhere, no model, no network, no Discord, no sleep.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from capture import config as capture_config
from capture import inquiry
from storage.fs_corpus_store import FsCorpusStore

_NOW = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)


# --- build_question_record ----------------------------------------------------


def test_build_question_record_shape():
    record = inquiry.build_question_record(
        "demo-dev",
        "demo-repo",
        "d39acc7abc123def",
        "Why did you make Location immutable in d39acc7 rather than defensive-copying?",
        now=_NOW,
        changed_files=["src/Location.java", "src/Other.java"],
    )
    assert record["state"] == "pending"
    assert record["asked_count"] == 0
    assert record["qid"].startswith("q-")
    assert record["short_sha"] == "d39acc7"
    assert record["topic_key"] == "demo-repo:src/Location.java"
    assert record["answer_text"] is None
    assert record["answered_at"] is None
    assert record["draft_markdown"] is None
    assert record["draft_name"] is None
    assert record["skill_name"] is None
    assert record["resolved_at"] is None
    assert record["last_asked_at"] is None


# --- apply_transition: legal edges --------------------------------------------


@pytest.mark.parametrize(
    "frm,to",
    [
        ("pending", "asked"),
        ("asked", "asked"),
        ("asked", "answered"),
        ("asked", "declined"),
        ("asked", "expired"),
        ("pending", "expired"),
    ],
)
def test_apply_transition_allows_legal_edges(frm, to):
    record = {"state": frm, "asked_count": 0}
    result = inquiry.apply_transition(record, to, now=_NOW)
    assert result["state"] == to


@pytest.mark.parametrize(
    "frm,to",
    [
        ("declined", "asked"),
        ("answered", "asked"),
        ("expired", "asked"),
    ],
)
def test_apply_transition_rejects_illegal_edges_from_terminal_states(frm, to):
    record = {"state": frm, "asked_count": 0}
    with pytest.raises(ValueError):
        inquiry.apply_transition(record, to, now=_NOW)


def test_apply_transition_rejects_unknown_state_name():
    record = {"state": "pending", "asked_count": 0}
    with pytest.raises(ValueError):
        inquiry.apply_transition(record, "bogus-state", now=_NOW)


def test_apply_transition_original_record_is_not_mutated():
    record = {"state": "pending", "asked_count": 0}
    inquiry.apply_transition(record, "asked", now=_NOW)
    assert record["state"] == "pending"
    assert record["asked_count"] == 0


def test_apply_transition_to_asked_increments_count_and_sets_last_asked_at():
    record = {"state": "pending", "asked_count": 0, "last_asked_at": None}
    result = inquiry.apply_transition(record, "asked", now=_NOW)
    assert result["asked_count"] == 1
    assert result["last_asked_at"] == _NOW.isoformat()

    later = _NOW + timedelta(hours=13)
    result2 = inquiry.apply_transition(result, "asked", now=later)
    assert result2["asked_count"] == 2
    assert result2["last_asked_at"] == later.isoformat()


@pytest.mark.parametrize("terminal", ["answered", "declined", "expired"])
def test_apply_transition_to_terminal_sets_resolved_at(terminal):
    record = {"state": "asked", "asked_count": 1}
    result = inquiry.apply_transition(record, terminal, now=_NOW)
    assert result["resolved_at"] == _NOW.isoformat()


# --- is_awaiting_confirmation (derived sub-condition, not a 6th state) --------


def test_is_awaiting_confirmation_requires_asked_plus_answer_plus_draft():
    base = {"state": "asked"}
    assert inquiry.is_awaiting_confirmation(base) is False
    assert inquiry.is_awaiting_confirmation({**base, "answer_text": "x"}) is False
    assert inquiry.is_awaiting_confirmation({**base, "draft_markdown": "y"}) is False
    assert (
        inquiry.is_awaiting_confirmation({**base, "answer_text": "x", "draft_markdown": "y"})
        is True
    )
    # pending with both fields set is still not "awaiting confirmation" --
    # the record must be in the `asked` state.
    assert (
        inquiry.is_awaiting_confirmation(
            {"state": "pending", "answer_text": "x", "draft_markdown": "y"}
        )
        is False
    )


# --- topic_key_for_commit ------------------------------------------------------


def test_topic_key_for_commit_is_order_independent():
    a = inquiry.topic_key_for_commit("demo-repo", ["b.py", "a.py"])
    b = inquiry.topic_key_for_commit("demo-repo", ["a.py", "b.py"])
    assert a == b == "demo-repo:a.py"


def test_topic_key_for_commit_empty_changed_files_is_repo_only():
    assert inquiry.topic_key_for_commit("demo-repo", []) == "demo-repo:*"


# --- find_open_question / is_topic_declined -----------------------------------


def test_find_open_question_returns_pending_or_asked_only():
    records = [{"state": "declined"}, {"state": "answered"}]
    assert inquiry.find_open_question(records) is None

    records.append({"state": "pending", "qid": "q-1"})
    found = inquiry.find_open_question(records)
    assert found is not None and found["qid"] == "q-1"

    records2 = [{"state": "expired"}, {"state": "asked", "qid": "q-2"}]
    found2 = inquiry.find_open_question(records2)
    assert found2 is not None and found2["qid"] == "q-2"


def test_find_open_question_none_when_every_record_terminal():
    records = [{"state": "answered"}, {"state": "declined"}, {"state": "expired"}]
    assert inquiry.find_open_question(records) is None


def test_is_topic_declined_true_only_for_declined_topic():
    records = [{"topic_key": "repo:a.py", "state": "declined"}]
    assert inquiry.is_topic_declined(records, "repo:a.py") is True
    assert inquiry.is_topic_declined(records, "repo:b.py") is False


def test_is_topic_declined_stays_true_for_a_later_record_same_key():
    records = [
        {"topic_key": "repo:a.py", "state": "declined"},
        {"topic_key": "repo:a.py", "state": "pending"},
    ]
    assert inquiry.is_topic_declined(records, "repo:a.py") is True


# --- select_next_to_send --------------------------------------------------------


def test_select_next_to_send_expires_past_cap_and_returns_none():
    record = {
        "qid": "q-1",
        "state": "asked",
        "asked_count": 3,
        "last_asked_at": (_NOW - timedelta(days=1)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([record], now=_NOW, max_reasks=2)
    assert candidate is None
    assert to_expire == [record]


def test_select_next_to_send_skips_within_reask_interval():
    record = {
        "qid": "q-1",
        "state": "asked",
        "asked_count": 1,
        "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([record], now=_NOW, max_reasks=2)
    assert candidate is None
    assert to_expire == []


def test_select_next_to_send_returns_pending_record():
    pending = {"qid": "q-1", "state": "pending", "asked_count": 0}
    candidate, to_expire = inquiry.select_next_to_send([pending], now=_NOW, max_reasks=2)
    assert candidate is pending
    assert to_expire == []


def test_select_next_to_send_returns_asked_record_past_interval_under_cap():
    asked = {
        "qid": "q-2",
        "state": "asked",
        "asked_count": 1,
        "last_asked_at": (_NOW - timedelta(hours=13)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([asked], now=_NOW, max_reasks=2)
    assert candidate is asked
    assert to_expire == []


# --- capture/config.py: is_quiet_hours -----------------------------------------


def test_is_quiet_hours_true_inside_window(monkeypatch):
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    now = datetime(2026, 8, 9, 20, 0, tzinfo=timezone.utc)
    assert capture_config.is_quiet_hours(now) is True


def test_is_quiet_hours_false_outside_window(monkeypatch):
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    now = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
    assert capture_config.is_quiet_hours(now) is False


def test_is_quiet_hours_fails_closed_true_on_malformed_schedule(monkeypatch):
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "not-a-schedule")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    now = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
    assert capture_config.is_quiet_hours(now) is True


def test_is_quiet_hours_reachable_from_inquiry_module_too():
    # capture/inquiry.py re-exports is_quiet_hours for its own call sites
    # (Task 2) -- same function object, no second implementation.
    assert inquiry.is_quiet_hours is capture_config.is_quiet_hours


# --- capture/config.py: get_inquisitive_enabled / get_inquiry_max_reasks -------


def test_get_inquisitive_enabled_defaults_true(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    assert capture_config.get_inquisitive_enabled() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "OFF", "False"])
def test_get_inquisitive_enabled_false_for_falsy_values(monkeypatch, falsy):
    monkeypatch.setenv("TWIN_INQUISITIVE_GATE", falsy)
    assert capture_config.get_inquisitive_enabled() is False


def test_get_inquiry_max_reasks_default_and_parse(monkeypatch):
    monkeypatch.delenv("TWIN_INQUIRY_MAX_REASKS", raising=False)
    assert capture_config.get_inquiry_max_reasks() == 2

    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "5")
    assert capture_config.get_inquiry_max_reasks() == 5

    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "garbage")
    assert capture_config.get_inquiry_max_reasks() == 2

    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "-3")
    assert capture_config.get_inquiry_max_reasks() == 0


# --- CorpusStore roundtrip: questions -------------------------------------------


def test_question_store_roundtrip(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    record = inquiry.build_question_record("dev-a", "repo", "abc123def", "why?", now=_NOW)

    stored = store.put_question("dev-a", record)
    assert stored == record

    fetched = store.get_question("dev-a", record["qid"])
    assert fetched == record

    merged = store.update_question("dev-a", record["qid"], {"state": "asked", "asked_count": 1})
    assert merged["state"] == "asked"
    assert merged["asked_count"] == 1
    # the merge persisted
    assert store.get_question("dev-a", record["qid"])["state"] == "asked"

    assert store.get_question("dev-a", "unknown-qid") is None
    assert store.update_question("dev-a", "unknown-qid", {"x": 1}) is None

    all_records = store.list_questions("dev-a")
    assert len(all_records) == 1
    assert all_records[0]["qid"] == record["qid"]


def test_list_dev_ids_with_questions_isolated_per_dev(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    assert store.list_dev_ids_with_questions() == []

    r1 = inquiry.build_question_record("dev-a", "repo", "sha1", "q1", now=_NOW)
    store.put_question("dev-a", r1)
    assert store.list_dev_ids_with_questions() == ["dev-a"]

    r2 = inquiry.build_question_record("dev-b", "repo", "sha2", "q2", now=_NOW)
    store.put_question("dev-b", r2)

    dev_ids = store.list_dev_ids_with_questions()
    assert sorted(dev_ids) == ["dev-a", "dev-b"]

    # per-dev isolation: dev-a never sees dev-b's records and vice versa
    assert [r["qid"] for r in store.list_questions("dev-a")] == [r1["qid"]]
    assert [r["qid"] for r in store.list_questions("dev-b")] == [r2["qid"]]
