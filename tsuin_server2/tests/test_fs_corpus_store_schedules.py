"""Tests for FsCorpusStore's schedules (CRON-02, Task 2) and pending
notifications (Task 3) methods.

Mirrors test_corpus_reads.py's tmp_path fixture convention. `save_schedule`/
`update_schedule`/`list_dev_ids_with_schedules` round-trip against
data/{dev_id}/schedules/{job_id}.json; `put_pending_notification`/
`list_notifications_pending`/`mark_notification_read` round-trip against
data/{dev_id}/notifications/pending/{nid}.json.
"""

from __future__ import annotations

import json

import pytest

from storage.fs_corpus_store import FsCorpusStore

SAMPLE_JOB = {
    "id": "job-1",
    "created_at": "2026-07-29T00:00:00+00:00",
    "schedule": {"kind": "daily", "at": "07:00", "tz": "UTC"},
    "action": {"intent": "weather", "location": "Tokyo"},
    "condition": "rain chance is more than 70%",
    "notify": {"in_app": True, "discord": True},
    "enabled": True,
    "last_run": None,
    "last_result": None,
}


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


# --- save_schedule / get_schedule / list_schedules ------------------------------

def test_save_schedule_writes_and_returns_job(store):
    result = store.save_schedule("demo-dev", SAMPLE_JOB)
    assert result == SAMPLE_JOB
    path = store._schedule_path("demo-dev", "job-1")
    assert path.is_file()
    with open(path, "r", encoding="utf-8") as f:
        assert json.load(f) == SAMPLE_JOB


def test_get_schedule_returns_saved_job(store):
    store.save_schedule("demo-dev", SAMPLE_JOB)
    assert store.get_schedule("demo-dev", "job-1") == SAMPLE_JOB


def test_get_schedule_returns_none_for_missing_job(store):
    assert store.get_schedule("demo-dev", "does-not-exist") is None


def test_list_schedules_returns_empty_when_none(store):
    assert store.list_schedules("demo-dev") == []


def test_list_schedules_returns_all_jobs_for_dev(store):
    job2 = dict(SAMPLE_JOB, id="job-2")
    store.save_schedule("demo-dev", SAMPLE_JOB)
    store.save_schedule("demo-dev", job2)
    got = store.list_schedules("demo-dev")
    assert len(got) == 2
    assert {j["id"] for j in got} == {"job-1", "job-2"}


def test_list_schedules_skips_appledouble_sidecars(store):
    store.save_schedule("demo-dev", SAMPLE_JOB)
    sidecar = store._schedules_dir("demo-dev") / "._job-1.json"
    sidecar.write_bytes(b"\x00\x01binary-resource-fork-junk")
    got = store.list_schedules("demo-dev")
    assert len(got) == 1
    assert got[0]["id"] == "job-1"


# --- update_schedule ------------------------------------------------------------

def test_update_schedule_merges_enabled_toggle(store):
    store.save_schedule("demo-dev", SAMPLE_JOB)
    updated = store.update_schedule("demo-dev", "job-1", {"enabled": False})
    assert updated["enabled"] is False
    assert updated["id"] == "job-1"
    # Persisted, not just returned.
    assert store.get_schedule("demo-dev", "job-1")["enabled"] is False


def test_update_schedule_merges_last_run_block(store):
    store.save_schedule("demo-dev", SAMPLE_JOB)
    patch = {"last_run": {"at": "2026-07-29T07:00:05+00:00", "window_key": "2026-07-29"}}
    updated = store.update_schedule("demo-dev", "job-1", patch)
    assert updated["last_run"] == patch["last_run"]
    # Other fields untouched.
    assert updated["condition"] == SAMPLE_JOB["condition"]


def test_update_schedule_returns_none_for_missing_job(store):
    assert store.update_schedule("demo-dev", "does-not-exist", {"enabled": False}) is None


# --- delete_schedule --------------------------------------------------------------

def test_delete_schedule_removes_file_and_returns_true(store):
    store.save_schedule("demo-dev", SAMPLE_JOB)
    assert store.delete_schedule("demo-dev", "job-1") is True
    assert store.get_schedule("demo-dev", "job-1") is None
    assert not store._schedule_path("demo-dev", "job-1").is_file()


def test_delete_schedule_returns_false_for_missing_job(store):
    assert store.delete_schedule("demo-dev", "does-not-exist") is False


# --- list_dev_ids_with_schedules ---------------------------------------------------

def test_list_dev_ids_with_schedules_returns_empty_when_none(store):
    assert store.list_dev_ids_with_schedules() == []


def test_list_dev_ids_with_schedules_enumerates_only_devs_with_jobs(store):
    store.save_schedule("dev-a", SAMPLE_JOB)
    store.save_schedule("dev-b", dict(SAMPLE_JOB, id="job-2"))
    # dev-c has a corpus dir (via get_config) but no schedules.
    store.get_config("dev-c")
    got = store.list_dev_ids_with_schedules()
    assert set(got) == {"dev-a", "dev-b"}


def test_list_dev_ids_with_schedules_excludes_dev_after_all_jobs_deleted(store):
    store.save_schedule("dev-a", SAMPLE_JOB)
    store.delete_schedule("dev-a", "job-1")
    assert store.list_dev_ids_with_schedules() == []


# --- CorpusStore abstract interface -------------------------------------------------

def test_corpus_store_declares_schedules_methods():
    from storage.corpus_store import CorpusStore

    for name in (
        "save_schedule",
        "list_schedules",
        "get_schedule",
        "update_schedule",
        "delete_schedule",
        "list_dev_ids_with_schedules",
    ):
        assert name in CorpusStore.__abstractmethods__, f"CorpusStore missing abstract method {name!r}"


# --- put_pending_notification / list_notifications_pending / mark_notification_read --

SAMPLE_NOTIFICATION = {
    "id": "nid-1",
    "job_id": "job-1",
    "title": "Rain expected",
    "condition_text": "rain chance is more than 70%",
    "observed_value": "82%",
    "fired_at": "2026-07-29T07:00:05+00:00",
    "source": "weather",
    "read": False,
}


def test_put_pending_notification_writes_and_returns_it(store):
    result = store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    assert result == SAMPLE_NOTIFICATION
    path = store._notification_path("demo-dev", "nid-1")
    assert path.is_file()


def test_list_notifications_pending_returns_unread_items(store):
    store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    got = store.list_notifications_pending("demo-dev")
    assert len(got) == 1
    assert got[0]["id"] == "nid-1"


def test_list_notifications_pending_returns_empty_when_none(store):
    assert store.list_notifications_pending("demo-dev") == []


def test_list_notifications_pending_skips_appledouble_sidecars(store):
    store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    sidecar = store._notifications_pending_dir("demo-dev") / "._nid-1.json"
    sidecar.write_bytes(b"\x00\x01binary-resource-fork-junk")
    got = store.list_notifications_pending("demo-dev")
    assert len(got) == 1


def test_mark_notification_read_removes_it_from_pending_list(store):
    store.put_pending_notification("demo-dev", SAMPLE_NOTIFICATION)
    assert store.mark_notification_read("demo-dev", "nid-1") is True
    assert store.list_notifications_pending("demo-dev") == []


def test_mark_notification_read_returns_false_for_unknown_nid(store):
    assert store.mark_notification_read("demo-dev", "does-not-exist") is False


def test_corpus_store_declares_notification_methods():
    from storage.corpus_store import CorpusStore

    for name in (
        "put_pending_notification",
        "list_notifications_pending",
        "mark_notification_read",
    ):
        assert name in CorpusStore.__abstractmethods__, f"CorpusStore missing abstract method {name!r}"
