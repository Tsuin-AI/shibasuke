"""Pydantic schema for Phase-4 scheduled jobs (CRON-02).

`ScheduleJobSpec` is the validation gate the LLM-extracted job dict (produced
by a later plan's prompted-JSON extraction, see 04-RESEARCH.md "Prompted JSON
extraction") must pass before `build_job_record` ever writes anything to
disk. `extra="forbid"` on every nested model rejects malformed/injected
fields outright (T-04-01-02) rather than silently dropping or coercing them.

Locked job record shape (04-CONTEXT.md "Persistence"):
    {id, created_at, schedule, action, condition, notify, enabled,
     last_run, last_result}
"""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta, timezone
from typing import Annotated, Literal, Optional, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator, model_validator

from capture.config import get_default_tz

# HH:MM, hour 00-23, minute 00-59.
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

# weekday name (lowercase) -> datetime.date.weekday() index (monday=0..sunday=6).
_WEEKDAY_INDEX = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# Relative-day cues OnceSchedule.on also accepts, alongside a weekday name.
_RELATIVE_DAYS = {"today", "tomorrow"}


class DailySchedule(BaseModel):
    """A job that fires once per day at a fixed local time."""

    model_config = {"extra": "forbid"}

    kind: Literal["daily"] = "daily"
    at: str
    tz: Optional[str] = None

    @field_validator("at")
    @classmethod
    def _validate_at(cls, v: str) -> str:
        if not _HHMM_RE.match(v):
            raise ValueError(f"schedule.at must be HH:MM (00-23:00-59), got {v!r}")
        return v


class IntervalSchedule(BaseModel):
    """A job that fires every `every_minutes` minutes."""

    model_config = {"extra": "forbid"}

    kind: Literal["interval"] = "interval"
    every_minutes: int
    tz: Optional[str] = None

    @field_validator("every_minutes")
    @classmethod
    def _validate_every_minutes(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"schedule.every_minutes must be > 0, got {v}")
        return v


class OnceSchedule(BaseModel):
    """A fire-once job: `on` is a RELATIVE spec (a weekday name / "today" /
    "tomorrow") the twin extracts, NEVER an absolute date -- deterministic
    Python (`_resolve_fire_at`) resolves it to a concrete tz-aware instant at
    creation time (04-CONTEXT.md LOCKED decision "DATE MODEL = CODE
    RESOLVER")."""

    model_config = {"extra": "forbid"}

    kind: Literal["once"] = "once"
    on: str
    at: str
    tz: Optional[str] = None

    @field_validator("on")
    @classmethod
    def _validate_on(cls, v: str) -> str:
        normalized = (v or "").strip().lower()
        if normalized not in _WEEKDAY_INDEX and normalized not in _RELATIVE_DAYS:
            raise ValueError(
                "schedule.on must be a weekday name (monday..sunday), "
                f"'today', or 'tomorrow' -- never an absolute date, got {v!r}"
            )
        return normalized

    @field_validator("at")
    @classmethod
    def _validate_at(cls, v: str) -> str:
        if not _HHMM_RE.match(v):
            raise ValueError(f"schedule.at must be HH:MM (00-23:00-59), got {v!r}")
        return v


# Discriminated union: pydantic dispatches on the "kind" literal to decide
# which of DailySchedule/IntervalSchedule/OnceSchedule applies, and rejects
# any other kind value outright (still subject to each member's own
# extra="forbid").
ScheduleSpec = Annotated[
    Union[DailySchedule, IntervalSchedule, OnceSchedule], Field(discriminator="kind")
]


class ActionSpec(BaseModel):
    """What the job checks: an intent key for the adapter registry (e.g.
    "weather", "reminder", or "research") plus optional free-form
    target/query/location/message fields the adapter, browser-fallback, or
    reminder path consumes. `post_to` (research-only) names the Discord
    channel a research-digest post targets -- the "general" default is
    applied at USE time by the executor/confirmation, NOT baked into the
    model here."""

    model_config = {"extra": "forbid"}

    intent: Optional[str] = None
    target: Optional[str] = None
    query: Optional[str] = None
    location: Optional[str] = None
    message: Optional[str] = None
    post_to: Optional[str] = None


class NotifySpec(BaseModel):
    """Which channels fire when the job's condition holds."""

    model_config = {"extra": "forbid"}

    in_app: bool = True
    discord: bool = True


class ScheduleJobSpec(BaseModel):
    """The full validated shape of a job creation request, before it is
    persisted via `build_job_record`."""

    model_config = {"extra": "forbid"}

    schedule: ScheduleSpec
    action: ActionSpec
    condition: Optional[str] = None
    notify: NotifySpec = Field(default_factory=NotifySpec)

    @model_validator(mode="after")
    def _validate_reminder_or_condition(self) -> "ScheduleJobSpec":
        intent = (self.action.intent or "").strip().lower()
        if intent == "reminder":
            if not self.action.message or not self.action.message.strip():
                raise ValueError("action.message must be a non-empty string for a reminder")
        elif intent == "research":
            if not self.action.query or not self.action.query.strip():
                raise ValueError("action.query must be a non-empty string for a research job")
        else:
            if not self.condition or not self.condition.strip():
                raise ValueError("condition must be a non-empty string")
        return self


def _resolve_fire_at(on: str, at: str, tz_name: str, created_at: str) -> str:
    """Deterministically resolve a OnceSchedule's relative `on` spec (a
    weekday name / "today" / "tomorrow") + `at` HH:MM into a concrete
    tz-aware fire instant, baked once at creation time and never re-read
    from a live env var at fire time (04-CONTEXT.md LOCKED decision "DATE
    MODEL = CODE RESOLVER").

    `created_at` is the deterministic reference-now (ISO-8601, always
    produced via datetime.now(timezone.utc).isoformat() elsewhere in this
    codebase, so a "+00:00" offset -- never a "Z" suffix -- is safe to
    parse with datetime.fromisoformat on Python 3.10).
    """
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone.utc

    reference_now = datetime.fromisoformat(created_at).astimezone(tz)
    target_h, target_m = (int(part) for part in at.split(":", 1))

    if on == "today":
        target_date = reference_now.date()
    elif on == "tomorrow":
        target_date = reference_now.date() + timedelta(days=1)
    else:
        target_wd = _WEEKDAY_INDEX[on]
        days_ahead = (target_wd - reference_now.weekday()) % 7
        candidate_date = reference_now.date() + timedelta(days=days_ahead)
        if days_ahead == 0:
            candidate_instant = datetime.combine(
                candidate_date, time(target_h, target_m), tzinfo=tz
            )
            if candidate_instant <= reference_now:
                candidate_date = candidate_date + timedelta(days=7)
        target_date = candidate_date

    fire_at = datetime.combine(target_date, time(target_h, target_m), tzinfo=tz)
    return fire_at.isoformat()


def build_job_record(spec: ScheduleJobSpec, job_id: str, created_at: str) -> dict:
    """Build the full on-disk job dict from a validated ScheduleJobSpec.

    Resolves `schedule.tz` to `get_default_tz()` when the spec omitted it,
    baking an explicit tz into the record at creation time -- never re-read
    from a live env var at fire time (04-RESEARCH.md Pattern 3), so a later
    change to TWIN_DEFAULT_TZ can never retroactively shift an
    already-created job's fire time. Sets the fresh-job defaults enabled
    True / last_run None / last_result None.

    For a `once` schedule, also bakes `schedule.fire_at` -- the resolved
    concrete tz-aware fire instant -- via `_resolve_fire_at`, frozen at
    creation and never re-read at fire time.
    """
    schedule_dict = spec.schedule.model_dump()
    if not schedule_dict.get("tz"):
        schedule_dict["tz"] = get_default_tz()

    if schedule_dict.get("kind") == "once":
        schedule_dict["fire_at"] = _resolve_fire_at(
            schedule_dict["on"], schedule_dict["at"], schedule_dict["tz"], created_at
        )

    return {
        "id": job_id,
        "created_at": created_at,
        "schedule": schedule_dict,
        "action": spec.action.model_dump(),
        "condition": spec.condition,
        "notify": spec.notify.model_dump(),
        "enabled": True,
        "last_run": None,
        "last_result": None,
    }
