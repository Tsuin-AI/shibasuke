"""In-process cron tick loop (CRON-03): the isolated-hosting-mode driver over
the standalone executor (04-03's `scheduler.executor.run_job`).

This module is ONE of the two drivers that call `run_job` -- the other is
the secret-gated trigger endpoint in `routers/schedules.py` (04-CONTEXT.md
"Decouple execution from triggering": "Both drivers below call THIS; it
contains all the real work"). Neither driver inlines any web-check/
condition-eval/notify logic of its own.

Missed-fire policy (04-RESEARCH.md Pattern 2): on restart, a job whose
window already passed while the backend was down is SKIPPED, not backfilled
-- the next tick simply waits for the *next* window. This matches the
existing training scheduler's behavior and is the right choice for a
"ping me at 7am" job: firing a stale rain-check hours late is more
confusing than useful.

`_is_due` is a pure, injectable-`now` decision function (unit-testable
without any real sleep); `run_cron_loop` is the thin `while True: ...;
await asyncio.sleep(...)` wrapper that swallows per-tick/per-job exceptions
so one job's (or one dev's) failure can never stop the loop or starve every
other developer's jobs.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from capture.config import get_cron_tick_seconds, get_default_tz
from capture.inquiry import sweep_due_questions
from scheduler.executor import _compute_window_key, run_job


def _is_due(job: dict, now: datetime, tick_seconds: int) -> bool:
    """True when `job` is enabled AND `now` falls inside its scheduled
    window AND that window hasn't already fired (persisted `last_run`).

    Daily jobs: `now` (converted to the job's own tz) must fall in
    `[window_start, window_start + tick_seconds)` -- a *window*, not an
    exact-minute equality check, so a coarse tick that lands anywhere
    inside the target minute still fires (04-RESEARCH.md Pitfall 3).

    Interval jobs: no separate window check is needed -- `_compute_window_key`
    (shared with the executor, so the fire-guard and the persisted key can
    never drift out of sync) already buckets `now` into a fixed-size window;
    a job is due whenever the current bucket differs from the last one it
    fired in.

    A disabled job is never due, regardless of window/tz.
    """
    if not job.get("enabled", True):
        return False

    schedule = job.get("schedule") or {}
    kind = schedule.get("kind")

    if kind == "daily":
        at = schedule.get("at") or ""
        try:
            target_h, target_m = (int(part) for part in at.split(":", 1))
        except (ValueError, AttributeError):
            return False

        tz_name = schedule.get("tz") or get_default_tz()
        try:
            tz = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            tz = timezone.utc

        now_local = now.astimezone(tz)
        window_start = now_local.replace(hour=target_h, minute=target_m, second=0, microsecond=0)
        if not (window_start <= now_local < window_start + timedelta(seconds=tick_seconds)):
            return False
    elif kind == "once":
        raw_fire_at = schedule.get("fire_at")
        if not raw_fire_at:
            return False
        try:
            fire_at = datetime.fromisoformat(raw_fire_at)
        except (ValueError, TypeError):
            return False
        if fire_at.tzinfo is None:
            fire_at = fire_at.replace(tzinfo=timezone.utc)
        # A one-off must fire on the first tick at/after fire_at regardless
        # of how late the backend was down -- no skip-stale-window logic
        # here (unlike daily's bounded window above).
        if now < fire_at:
            return False
    elif kind != "interval":
        return False

    window_key = _compute_window_key(schedule, now)
    last_run = job.get("last_run") or {}
    return last_run.get("window_key") != window_key


async def _maybe_fire_job(store, server, dev_id: str, job: dict, now: datetime | None = None) -> dict | None:
    """Fire `job` via the standalone executor iff `_is_due`; otherwise a
    no-op. Delegates ALL real work to `scheduler.executor.run_job` -- this
    function's only responsibility is the due-window decision."""
    now = now or datetime.now(timezone.utc)
    tick_seconds = get_cron_tick_seconds()
    if not _is_due(job, now, tick_seconds):
        return None
    return await run_job(dev_id, job, store, server, now=now)


async def run_cron_loop(store, server, interval_s: int | None = None) -> None:
    """Background tick loop (isolated hosting mode only -- gated by
    `main.py`'s `_launch_cron_scheduler`, not by this function). Every tick,
    iterates every dev_id with at least one schedule and every job for that
    dev_id, firing each via `_maybe_fire_job`. Per-job AND per-dev exceptions
    are swallowed (never let one job's or one developer's failure stop the
    loop or starve every other developer's jobs) -- mirrors
    `routers/training.py:run_scheduled_trigger_loop`'s own never-crash
    convention. Runs forever as an `asyncio.create_task`; never
    awaited/blocking on its caller."""
    while True:
        tick_seconds = interval_s if interval_s is not None else get_cron_tick_seconds()
        now = datetime.now(timezone.utc)
        try:
            dev_ids = store.list_dev_ids_with_schedules()
        except Exception as exc:  # never let a store hiccup kill the loop
            print(f"[cron] tick failed to list dev_ids: {exc!r}", flush=True)
            dev_ids = []

        for dev_id in dev_ids:
            try:
                jobs = store.list_schedules(dev_id)
            except Exception as exc:
                print(f"[cron] dev_id={dev_id!r} tick failed to list schedules: {exc!r}", flush=True)
                continue

            for job in jobs:
                try:
                    await _maybe_fire_job(store, server, dev_id, job, now=now)
                except Exception as exc:  # never let one job's failure kill the loop
                    print(
                        f"[cron] job {job.get('id')!r} (dev_id={dev_id!r}) tick failed: {exc!r}",
                        flush=True,
                    )

        # Inquisitive twin (quick task 260809-ajk): deliver each dev's next
        # due question on this SAME tick, in its own try/except. Deliberately
        # rides the existing tick rather than adding a second scheduler -- a
        # second one is exactly the double-fire class of bug CRON-03 solved.
        # The sweep enumerates a DIFFERENT dev_id set (list_dev_ids_with_
        # questions, not list_dev_ids_with_schedules above), so a dev with
        # zero schedules still gets a question delivered.
        try:
            await sweep_due_questions(store, now=now)
        except Exception as exc:  # never let the inquiry sweep kill the cron loop
            print(f"[cron] inquiry sweep failed: {exc!r}", flush=True)

        await asyncio.sleep(tick_seconds)
