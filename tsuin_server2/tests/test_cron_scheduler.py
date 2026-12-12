"""Tests for scheduler/cron_loop.py (CRON-03): the per-window fire guard
(`_is_due`) and the tick loop (`run_cron_loop`) that delegates all real work
to `scheduler.executor.run_job` -- never inlining web-check/notify.

All `_is_due`/`_maybe_fire_job` tests use an injected fixed `now` (no real
sleep). `run_cron_loop` itself is a `while True` loop; the one test that
exercises it breaks out after a single tick by monkeypatching
`asyncio.sleep` to raise a sentinel exception, mirroring the "pure decision
fn + thin sleep wrapper" split this module documents.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

import scheduler.cron_loop as cron_loop


def _daily_job(job_id: str = "job-1", enabled: bool = True, last_run: dict | None = None) -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "daily", "at": "07:00", "tz": "UTC"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "rain chance > 70%",
        "notify": {"in_app": True, "discord": True},
        "enabled": enabled,
        "last_run": last_run,
    }


def _interval_job(job_id: str = "job-2", every_minutes: int = 30, last_run: dict | None = None) -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "interval", "every_minutes": every_minutes, "tz": "UTC"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "always false",
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
        "last_run": last_run,
    }


def _once_job(
    job_id: str = "job-once",
    fire_at: str = "2026-08-02T09:00:00+00:00",
    enabled: bool = True,
    last_run: dict | None = None,
) -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00", "tz": "UTC", "fire_at": fire_at},
        "action": {"intent": "reminder", "message": "buy durian"},
        "condition": None,
        "notify": {"in_app": True, "discord": True},
        "enabled": enabled,
        "last_run": last_run,
    }


# --- _is_due: daily jobs -------------------------------------------------------

def test_is_due_fires_inside_window_with_no_prior_last_run():
    job = _daily_job(last_run=None)
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)  # 5s into the window
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_second_tick_inside_same_window_does_not_refire():
    # First tick already fired and persisted last_run.window_key for today.
    job = _daily_job(last_run={"at": "2026-07-29T07:00:05+00:00", "window_key": "2026-07-29"})
    now = datetime(2026, 7, 29, 7, 0, 50, tzinfo=timezone.utc)  # still inside the same 60s window
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_next_days_window_fires_again_after_prior_last_run():
    job = _daily_job(last_run={"at": "2026-07-28T07:00:05+00:00", "window_key": "2026-07-28"})
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_coarse_tick_spanning_target_minute_still_fires():
    # A coarse ~60s tick landing near the END of the window tolerance must
    # still fire (window, not exact-minute equality) -- Pitfall 3.
    job = _daily_job(last_run=None)
    now = datetime(2026, 7, 29, 7, 0, 59, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_outside_window_does_not_fire():
    job = _daily_job(last_run=None)
    now = datetime(2026, 7, 29, 7, 5, 0, tzinfo=timezone.utc)  # well past the 60s window
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_disabled_job_never_fires_even_inside_window():
    job = _daily_job(enabled=False, last_run=None)
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_converts_dst_relevant_tz_correctly():
    # America/New_York is in EDT (UTC-4) in late July -- a naive fixed-offset
    # comparison would be off by an hour from the correct DST-aware result.
    tz = ZoneInfo("America/New_York")
    local_fire_time = datetime(2026, 7, 29, 9, 0, 5, tzinfo=tz)  # 09:00:05 local
    now_utc = local_fire_time.astimezone(timezone.utc)

    job = _daily_job(last_run=None)
    job["schedule"] = {"kind": "daily", "at": "09:00", "tz": "America/New_York"}

    assert cron_loop._is_due(job, now_utc, tick_seconds=60) is True

    # An hour off (i.e. treating the tz as if it were UTC) must NOT be due.
    off_by_one_hour = now_utc.replace(hour=(now_utc.hour - 1) % 24)
    assert cron_loop._is_due(job, off_by_one_hour, tick_seconds=60) is False


def test_is_due_malformed_at_field_never_fires():
    job = _daily_job(last_run=None)
    job["schedule"]["at"] = "not-a-time"
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


# --- _is_due: interval jobs -----------------------------------------------------

def test_is_due_interval_fires_on_new_bucket():
    job = _interval_job(every_minutes=30, last_run=None)
    now = datetime(2026, 7, 29, 7, 15, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_interval_does_not_refire_within_same_bucket():
    now = datetime(2026, 7, 29, 7, 15, 0, tzinfo=timezone.utc)
    bucket = str(int(now.timestamp()) // (30 * 60))
    job = _interval_job(every_minutes=30, last_run={"at": now.isoformat(), "window_key": bucket})
    later_same_bucket = datetime(2026, 7, 29, 7, 20, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, later_same_bucket, tick_seconds=60) is False


def test_is_due_interval_fires_again_on_next_bucket():
    now = datetime(2026, 7, 29, 7, 15, 0, tzinfo=timezone.utc)
    bucket = str(int(now.timestamp()) // (30 * 60))
    job = _interval_job(every_minutes=30, last_run={"at": now.isoformat(), "window_key": bucket})
    next_bucket_now = datetime(2026, 7, 29, 7, 45, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, next_bucket_now, tick_seconds=60) is True


# --- _is_due: once jobs ---------------------------------------------------------

def test_is_due_once_fires_exactly_at_fire_at_with_no_prior_last_run():
    job = _once_job(fire_at="2026-08-02T09:00:00+00:00", last_run=None)
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_once_fires_late_arbitrarily_far_past_fire_at():
    job = _once_job(fire_at="2026-08-02T09:00:00+00:00", last_run=None)
    now = datetime(2026, 8, 2, 14, 0, 0, tzinfo=timezone.utc)  # +5h late
    assert cron_loop._is_due(job, now, tick_seconds=60) is True


def test_is_due_once_not_due_before_fire_at():
    job = _once_job(fire_at="2026-08-02T09:00:00+00:00", last_run=None)
    now = datetime(2026, 8, 2, 8, 59, 59, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_once_never_refires_after_persisted_last_run():
    fire_at = "2026-08-02T09:00:00+00:00"
    once_key = f"once:{fire_at}"
    job = _once_job(fire_at=fire_at, last_run={"at": fire_at, "window_key": once_key})
    now = datetime(2026, 8, 2, 20, 0, 0, tzinfo=timezone.utc)  # well after, but already fired
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_once_disabled_job_never_fires():
    job = _once_job(fire_at="2026-08-02T09:00:00+00:00", enabled=False, last_run=None)
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_once_missing_fire_at_never_fires():
    job = _once_job(last_run=None)
    del job["schedule"]["fire_at"]
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_is_due_once_malformed_fire_at_never_fires():
    job = _once_job(last_run=None)
    job["schedule"]["fire_at"] = "not-a-datetime"
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


def test_compute_window_key_once_is_stable_across_ticks():
    from scheduler.executor import _compute_window_key

    schedule = {"kind": "once", "fire_at": "2026-08-02T09:00:00+00:00"}
    now1 = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)
    now2 = datetime(2026, 8, 2, 12, 0, 0, tzinfo=timezone.utc)
    assert _compute_window_key(schedule, now1) == "once:2026-08-02T09:00:00+00:00"
    assert _compute_window_key(schedule, now1) == _compute_window_key(schedule, now2)


def test_is_due_unknown_schedule_kind_never_fires():
    job = _daily_job(last_run=None)
    job["schedule"] = {"kind": "weekly"}
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    assert cron_loop._is_due(job, now, tick_seconds=60) is False


# --- _maybe_fire_job: delegates to executor.run_job, doesn't inline ------------

def test_maybe_fire_job_calls_run_job_when_due(monkeypatch):
    calls = []

    async def fake_run_job(dev_id, job, store, server, *, now=None):
        calls.append((dev_id, job["id"], now))
        return {"holds": True, "notified": True}

    monkeypatch.setattr(cron_loop, "run_job", fake_run_job)

    job = _daily_job(last_run=None)
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)

    result = asyncio.run(cron_loop._maybe_fire_job(object(), object(), "demo-dev", job, now=now))

    assert result == {"holds": True, "notified": True}
    assert calls == [("demo-dev", "job-1", now)]


def test_maybe_fire_job_is_noop_when_not_due(monkeypatch):
    calls = []

    async def fake_run_job(dev_id, job, store, server, *, now=None):
        calls.append((dev_id, job["id"]))
        return {"holds": True, "notified": True}

    monkeypatch.setattr(cron_loop, "run_job", fake_run_job)

    job = _daily_job(last_run=None)
    now = datetime(2026, 7, 29, 12, 0, 0, tzinfo=timezone.utc)  # nowhere near the window

    result = asyncio.run(cron_loop._maybe_fire_job(object(), object(), "demo-dev", job, now=now))

    assert result is None
    assert calls == []


# --- run_cron_loop: iterates all dev jobs, delegates to run_job, never crashes --

class _StopLoop(Exception):
    """Sentinel used to break out of run_cron_loop's `while True` after
    exactly one tick, so the test doesn't hang."""


class _FakeStore:
    def __init__(self, jobs_by_dev: dict[str, list[dict]]):
        self._jobs_by_dev = jobs_by_dev

    def list_dev_ids_with_schedules(self):
        return list(self._jobs_by_dev)

    def list_schedules(self, dev_id):
        return self._jobs_by_dev[dev_id]


def test_run_cron_loop_delegates_all_due_jobs_to_run_job(monkeypatch):
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(cron_loop, "datetime", _make_fixed_datetime(now))

    calls = []

    async def fake_run_job(dev_id, job, store, server, *, now=None):
        calls.append((dev_id, job["id"]))
        return {"holds": False, "notified": False}

    monkeypatch.setattr(cron_loop, "run_job", fake_run_job)

    store = _FakeStore({
        "dev-a": [_daily_job("job-1", last_run=None)],
        "dev-b": [_daily_job("job-2", last_run=None), _daily_job("job-3", enabled=False, last_run=None)],
    })

    async def fake_sleep(_):
        raise _StopLoop()

    monkeypatch.setattr(cron_loop.asyncio, "sleep", fake_sleep)

    with pytest.raises(_StopLoop):
        asyncio.run(cron_loop.run_cron_loop(store, server=object(), interval_s=60))

    # job-1 and job-2 are due and fired; job-3 is disabled and never fired.
    assert sorted(calls) == [("dev-a", "job-1"), ("dev-b", "job-2")]


def test_run_cron_loop_swallows_per_job_exception_and_continues(monkeypatch):
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(cron_loop, "datetime", _make_fixed_datetime(now))

    calls = []

    async def raising_run_job(dev_id, job, store, server, *, now=None):
        calls.append((dev_id, job["id"]))
        raise RuntimeError("boom")

    monkeypatch.setattr(cron_loop, "run_job", raising_run_job)

    store = _FakeStore({
        "dev-a": [_daily_job("job-1", last_run=None)],
        "dev-b": [_daily_job("job-2", last_run=None)],
    })

    async def fake_sleep(_):
        raise _StopLoop()

    monkeypatch.setattr(cron_loop.asyncio, "sleep", fake_sleep)

    # Must not raise the RuntimeError -- only the sentinel _StopLoop from sleep.
    with pytest.raises(_StopLoop):
        asyncio.run(cron_loop.run_cron_loop(store, server=object(), interval_s=60))

    # Both jobs were attempted despite job-1 raising.
    assert sorted(calls) == [("dev-a", "job-1"), ("dev-b", "job-2")]


def test_run_cron_loop_swallows_per_dev_list_schedules_exception(monkeypatch):
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(cron_loop, "datetime", _make_fixed_datetime(now))

    calls = []

    async def fake_run_job(dev_id, job, store, server, *, now=None):
        calls.append((dev_id, job["id"]))
        return {"holds": False, "notified": False}

    monkeypatch.setattr(cron_loop, "run_job", fake_run_job)

    class _BrokenDevStore(_FakeStore):
        def list_schedules(self, dev_id):
            if dev_id == "dev-broken":
                raise RuntimeError("store read failed")
            return super().list_schedules(dev_id)

    store = _BrokenDevStore({
        "dev-broken": [_daily_job("job-x", last_run=None)],
        "dev-a": [_daily_job("job-1", last_run=None)],
    })

    async def fake_sleep(_):
        raise _StopLoop()

    monkeypatch.setattr(cron_loop.asyncio, "sleep", fake_sleep)

    with pytest.raises(_StopLoop):
        asyncio.run(cron_loop.run_cron_loop(store, server=object(), interval_s=60))

    assert calls == [("dev-a", "job-1")]


def _make_fixed_datetime(fixed_now: datetime):
    """Build a `datetime` stand-in whose `.now(tz)` always returns
    `fixed_now`, for monkeypatching `cron_loop.datetime`."""

    class _Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now

    return _Fixed
