"""Standalone scheduled-job executor (CRON-08 executor half).

`run_job(dev_id, job, store, server)` is the ONE function that contains all
the real work of firing a scheduled job: web-check -> LLM condition-eval ->
notify. It has NO scheduler/endpoint knowledge -- it takes its collaborators
(store, server) as plain arguments and is equally callable by the
in-process tick loop AND the secret-gated trigger endpoint that a later
plan builds (04-CONTEXT.md "Decouple execution from triggering": "Both
drivers below call THIS; it contains all the real work").

`run_web_check`/`evaluate_condition`/`notify` are imported as plain
module-level functions (not modules) precisely so a test can monkeypatch
`executor.run_web_check` etc. directly, per the plan's <action>.

Isolation boundary (T-04-03-03): the entire body is wrapped in a single
try/except so a single job's failure (a bad adapter_id, a network error, a
malformed LLM response) is recorded as a failed last_result and NEVER
raises out of run_job -- the caller (scheduler tick loop / trigger
endpoint) must never be crashed by one job.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from twin.condition_eval import evaluate_condition
from twin.discord_bots import post_to_channel
from twin.notify import notify
from twin.research import synthesize_post
from twin.web_check import research_search, run_web_check


def _compute_window_key(schedule: dict, now: datetime) -> str:
    """A coarse per-schedule fire-window key (04-RESEARCH.md Pattern 2):
    the job's own local calendar date for a daily schedule, or a fixed-size
    UTC-timestamp bucket for an interval schedule. Never re-reads a live tz
    env var -- always uses the tz already baked onto the job's schedule at
    creation time."""
    schedule = schedule or {}
    kind = schedule.get("kind")

    if kind == "interval":
        every_minutes = schedule.get("every_minutes") or 1
        return str(int(now.timestamp()) // (every_minutes * 60))

    if kind == "once":
        return "once:" + str(schedule.get("fire_at") or "")

    tz_name = schedule.get("tz") or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone.utc
    return now.astimezone(tz).date().isoformat()


async def run_job(dev_id: str, job: dict, store, server, *, now: datetime | None = None) -> dict:
    """Run one scheduled job's full check-and-notify cycle.

    Sequence: observed = await run_web_check(job); verdict =
    await evaluate_condition(dev_id, job["condition"], observed, server);
    when verdict["holds"] is True, await notify(dev_id, job, {**observed,
    "holds": True, "reason": verdict["reason"]}, store).

    Persists last_run ({at, window_key}) and last_result ({holds, summary}
    or {holds: False, error}) via store.update_schedule on EVERY call, held
    or not, succeeded or failed -- this is the only state a caller needs to
    decide whether/when to fire this job again.

    Returns {"holds": bool, "notified": bool} -- a small summary, never
    raises.
    """
    now = now or datetime.now(timezone.utc)
    job_id = job.get("id")
    holds = False
    notified = False
    action = job.get("action") or {}
    intent = (action.get("intent") or "").lower()

    try:
        if intent == "reminder":
            # Reminder path: skip run_web_check + evaluate_condition
            # entirely -- a reminder always holds and notifies with its
            # own message, never a web-observed condition.
            message = action.get("message") or ""
            holds = True
            last_result = {"holds": True, "summary": message}
            notify_payload = {"holds": True, "reason": message, "summary": message}
            await notify(dev_id, job, notify_payload, store)
            notified = True
        elif intent == "research":
            # Research-digest path (quick-260731-lg5): search -> synthesize
            # -> post to a Discord CHANNEL (never a DM). NEVER calls
            # evaluate_condition/run_web_check -- a research job has no
            # condition to evaluate.
            mode = (store.get_config(dev_id) or {}).get("researchSearchMode", "ddgs")
            query = action.get("query") or ""
            results = await asyncio.get_event_loop().run_in_executor(
                None, research_search, query, mode
            )
            synth = await synthesize_post(dev_id, query, results, server)

            if synth:
                text = f"{synth['message']}\n{synth['url']}"
                posted = await post_to_channel(dev_id, text, action.get("post_to") or "general")
                holds = bool(posted)
                notified = holds
                last_result = {"holds": holds, "summary": synth.get("url") or synth.get("message") or "no result"}
            else:
                holds = False
                notified = False
                last_result = {"holds": False, "summary": "no result"}
        else:
            observed = await run_web_check(job)
            verdict = await evaluate_condition(dev_id, job.get("condition", ""), observed, server)
            holds = bool(verdict.get("holds"))
            last_result = {"holds": holds, "summary": (observed or {}).get("summary", "")}

            if holds:
                notify_payload = {**(observed or {}), "holds": True, "reason": verdict.get("reason", "")}
                await notify(dev_id, job, notify_payload, store)
                notified = True
    except Exception as exc:  # the isolation boundary (T-04-03-03) -- never propagate
        holds = False
        notified = False
        last_result = {"holds": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"[cron] job {job_id!r} (dev_id={dev_id!r}) failed: {last_result['error']}", flush=True)

    window_key = _compute_window_key(job.get("schedule") or {}, now)
    try:
        store.update_schedule(dev_id, job_id, {
            "last_run": {"at": now.isoformat(), "window_key": window_key},
            "last_result": last_result,
        })
    except Exception as exc:  # persistence must never crash the caller either
        print(
            f"[cron] job {job_id!r} (dev_id={dev_id!r}) failed to persist last_run/last_result: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

    return {"holds": holds, "notified": notified}
