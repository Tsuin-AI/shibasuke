"""In-app + Discord notification dispatch for Phase-4 scheduled jobs
(CRON-05/CRON-06).

`notify()` ALWAYS writes the in-app pending notification FIRST
(04-CONTEXT.md "Notifications" -- in-app is always on), then -- only when
BOTH the per-developer `discordNotifyEnabled` config toggle AND the job's
own `notify.discord` flag are truthy -- attempts a best-effort Discord DM
inside a try/except that logs and swallows (04-RESEARCH.md Pitfall 6): a
Discord outage or misconfiguration must never suppress the in-app ping that
already fired, and must never propagate out of notify() into the caller
(the executor's own isolation boundary, T-04-03-04).

Notification record shape matches 04-UI-SPEC.md Section 1's JSON payload
contract: {id, job_id, title, condition_text, observed_value, fired_at,
source, read}.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from twin import discord_bots

# A short human-readable DM, not the full structured payload the in-app UI
# renders -- Discord's own 2000-char cap is enforced downstream by send_dm
# regardless, this is just a sane upper bound for the ping text we build.
_DISCORD_DM_MAX_CHARS = 500

_DEFAULT_TITLE = "Scheduled check fired"  # 04-UI-SPEC.md Section 1 fallback
_DEFAULT_REMINDER_TITLE = "Reminder"


def _build_record(job: dict, result: dict) -> dict:
    """Build the UI-SPEC-shaped in-app notification record from `job` and
    the executor's `result` (the web-check observed data merged with the
    condition-eval verdict, or the reminder message for a reminder job)."""
    result = result or {}
    action = job.get("action") or {}
    is_reminder = (action.get("intent") or "").lower() == "reminder"

    if is_reminder:
        title = job.get("title") or _DEFAULT_REMINDER_TITLE
        condition_text = ""
        observed_value = action.get("message") or result.get("summary") or None
    else:
        title = job.get("title") or _DEFAULT_TITLE
        condition_text = job.get("condition") or ""

        observed_value = result.get("summary")
        if observed_value is None:
            data = result.get("data")
            observed_value = str(data) if data else None

    return {
        "id": f"sched-ping-{uuid.uuid4()}",
        "job_id": job.get("id"),
        "title": title,
        "condition_text": condition_text,
        "observed_value": observed_value,
        "fired_at": datetime.now(timezone.utc).isoformat(),
        "source": result.get("source"),
        "read": False,
    }


def _short_dm_text(record: dict) -> str:
    lines = [record["title"]]
    # Show the observed value directly; fall back to the condition text only
    # when the check produced no observed value (e.g. a reminder or a fetch
    # miss). The condition echo ("... is over 70%") is intentionally dropped.
    if record.get("observed_value"):
        lines.append(record["observed_value"])
    elif record["condition_text"]:
        lines.append(record["condition_text"])
    return "\n".join(line for line in lines if line)[:_DISCORD_DM_MAX_CHARS]


async def notify(dev_id: str, job: dict, result: dict, store, *, send_dm=discord_bots.send_dm) -> dict:
    """Write the in-app pending notification (always), then -- only when the
    per-dev `discordNotifyEnabled` config toggle AND `job["notify"]["discord"]`
    are both truthy -- attempt a best-effort Discord DM.

    Returns the in-app notification record that was written. Never raises:
    a failing/misconfigured Discord send is caught and logged, never
    removing or blocking the in-app write that already happened (Pitfall 6).
    """
    record = _build_record(job, result)
    store.put_pending_notification(dev_id, record)

    config = store.get_config(dev_id) or {}
    job_notify = job.get("notify") or {}
    discord_wanted = bool(job_notify.get("discord", True))

    if config.get("discordNotifyEnabled") and discord_wanted:
        try:
            await send_dm(dev_id, _short_dm_text(record))
        except Exception as exc:  # never let a Discord failure surface here
            print(f"[{dev_id}] notify: discord DM failed: {type(exc).__name__}: {exc}", flush=True)

    return record
