"""Tests for twin.job_schema.ScheduleJobSpec/build_job_record (CRON-02) and
the Phase-4 config accessors (get_hosting_mode/get_default_tz/
get_cron_tick_seconds) in capture.config.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import capture.config as config
from twin.job_schema import ScheduleJobSpec, build_job_record

CANONICAL_WEATHER_JOB = {
    "schedule": {"kind": "daily", "at": "07:00"},
    "action": {"intent": "weather", "location": "Tokyo"},
    "condition": "rain chance is more than 70%",
    "notify": {"in_app": True, "discord": True},
}


# --- ScheduleJobSpec: canonical + extra fields ---------------------------------

def test_schedule_job_spec_validates_canonical_weather_job():
    spec = ScheduleJobSpec.model_validate(CANONICAL_WEATHER_JOB)
    assert spec.schedule.kind == "daily"
    assert spec.schedule.at == "07:00"
    assert spec.action.intent == "weather"
    assert spec.action.location == "Tokyo"
    assert spec.condition == "rain chance is more than 70%"
    assert spec.notify.in_app is True
    assert spec.notify.discord is True


def test_schedule_job_spec_rejects_extra_top_level_fields():
    bad = dict(CANONICAL_WEATHER_JOB, unexpected_field="hack")
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_schedule_job_spec_rejects_extra_schedule_fields():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = dict(bad["schedule"], injected="value")
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_schedule_job_spec_rejects_extra_action_fields():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["action"] = dict(bad["action"], injected="value")
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


# --- daily schedule: "at" validation --------------------------------------------

def test_daily_schedule_rejects_malformed_at():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "daily", "at": "7am"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_daily_schedule_rejects_out_of_range_hour():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "daily", "at": "25:00"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_daily_schedule_accepts_valid_edge_times():
    for at in ("00:00", "23:59"):
        good = dict(CANONICAL_WEATHER_JOB)
        good["schedule"] = {"kind": "daily", "at": at}
        spec = ScheduleJobSpec.model_validate(good)
        assert spec.schedule.at == at


# --- interval schedule: every_minutes validation --------------------------------

def test_interval_schedule_requires_positive_every_minutes():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "interval", "every_minutes": 0}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_interval_schedule_rejects_missing_every_minutes():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "interval"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_interval_schedule_accepts_positive_every_minutes():
    good = dict(CANONICAL_WEATHER_JOB)
    good["schedule"] = {"kind": "interval", "every_minutes": 30}
    spec = ScheduleJobSpec.model_validate(good)
    assert spec.schedule.kind == "interval"
    assert spec.schedule.every_minutes == 30


# --- condition ------------------------------------------------------------------

def test_condition_rejects_empty_string():
    bad = dict(CANONICAL_WEATHER_JOB, condition="")
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_condition_rejects_whitespace_only():
    bad = dict(CANONICAL_WEATHER_JOB, condition="   ")
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


# --- notify ----------------------------------------------------------------------

def test_notify_defaults_when_omitted():
    minimal = {
        "schedule": {"kind": "daily", "at": "07:00"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "rain chance is more than 70%",
    }
    spec = ScheduleJobSpec.model_validate(minimal)
    assert spec.notify.in_app is True
    assert spec.notify.discord is True


def test_notify_rejects_extra_fields():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["notify"] = {"in_app": True, "discord": True, "email": True}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


# --- build_job_record -------------------------------------------------------------

def test_build_job_record_bakes_default_tz_and_sets_fresh_fields(monkeypatch):
    monkeypatch.delenv("TWIN_DEFAULT_TZ", raising=False)
    spec = ScheduleJobSpec.model_validate(CANONICAL_WEATHER_JOB)
    record = build_job_record(spec, job_id="job-1", created_at="2026-07-29T00:00:00+00:00")

    assert record["id"] == "job-1"
    assert record["created_at"] == "2026-07-29T00:00:00+00:00"
    assert record["schedule"]["tz"] == "UTC"
    assert record["schedule"]["kind"] == "daily"
    assert record["schedule"]["at"] == "07:00"
    assert record["action"] == {
        "intent": "weather",
        "target": None,
        "query": None,
        "location": "Tokyo",
        "message": None,
        "post_to": None,
    }
    assert record["condition"] == "rain chance is more than 70%"
    assert record["notify"] == {"in_app": True, "discord": True}
    assert record["enabled"] is True
    assert record["last_run"] is None
    assert record["last_result"] is None


def test_build_job_record_preserves_explicit_tz(monkeypatch):
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "America/Los_Angeles")
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "daily", "at": "07:00", "tz": "Asia/Tokyo"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-2", created_at="2026-07-29T00:00:00+00:00")
    # Explicit tz on the spec wins over TWIN_DEFAULT_TZ.
    assert record["schedule"]["tz"] == "Asia/Tokyo"


def test_build_job_record_bakes_configured_default_tz(monkeypatch):
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "America/Los_Angeles")
    spec = ScheduleJobSpec.model_validate(CANONICAL_WEATHER_JOB)
    record = build_job_record(spec, job_id="job-3", created_at="2026-07-29T00:00:00+00:00")
    assert record["schedule"]["tz"] == "America/Los_Angeles"


# --- OnceSchedule: "on" validation ------------------------------------------------

def test_once_schedule_accepts_weekday_today_tomorrow_case_insensitive():
    for on in ("sunday", "Sunday", "SUNDAY", "today", "TODAY", "tomorrow", "Tomorrow"):
        good = dict(CANONICAL_WEATHER_JOB)
        good["schedule"] = {"kind": "once", "on": on, "at": "09:00"}
        spec = ScheduleJobSpec.model_validate(good)
        assert spec.schedule.kind == "once"
        assert spec.schedule.on == on.strip().lower()


def test_once_schedule_rejects_absolute_date_on():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "once", "on": "2026-08-03", "at": "09:00"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_once_schedule_rejects_bogus_on():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "once", "on": "someday", "at": "09:00"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_once_schedule_rejects_malformed_at():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "once", "on": "sunday", "at": "7am"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_once_schedule_rejects_extra_field():
    bad = dict(CANONICAL_WEATHER_JOB)
    bad["schedule"] = {"kind": "once", "on": "sunday", "at": "09:00", "injected": "value"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


# --- build_job_record: once schedule fire_at resolution ---------------------------

def test_build_job_record_resolves_fire_at_for_today():
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "today", "at": "09:00", "tz": "UTC"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-1", created_at="2026-07-29T03:00:00+00:00")
    assert record["schedule"]["fire_at"] == "2026-07-29T09:00:00+00:00"


def test_build_job_record_resolves_fire_at_for_tomorrow():
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "tomorrow", "at": "07:00", "tz": "UTC"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-2", created_at="2026-07-29T03:00:00+00:00")
    assert record["schedule"]["fire_at"] == "2026-07-30T07:00:00+00:00"


def test_build_job_record_resolves_fire_at_for_future_weekday():
    # 2026-07-29 is a Wednesday; next Sunday is 2026-08-02.
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "sunday", "at": "09:00", "tz": "UTC"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-3", created_at="2026-07-29T03:00:00+00:00")
    assert record["schedule"]["fire_at"] == "2026-08-02T09:00:00+00:00"


def test_build_job_record_resolves_fire_at_today_is_weekday_still_ahead():
    # Reference is Wednesday 2026-07-29T08:00:00+00:00; target "wednesday" at
    # 09:00 is still ahead of the reference -- fires SAME day.
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "wednesday", "at": "09:00", "tz": "UTC"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-4", created_at="2026-07-29T08:00:00+00:00")
    assert record["schedule"]["fire_at"] == "2026-07-29T09:00:00+00:00"


def test_build_job_record_resolves_fire_at_today_is_weekday_already_passed():
    # Same reference, but target "wednesday" at 07:00 has already passed --
    # rolls +7 days.
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "wednesday", "at": "07:00", "tz": "UTC"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-5", created_at="2026-07-29T08:00:00+00:00")
    assert record["schedule"]["fire_at"] == "2026-08-05T07:00:00+00:00"


def test_build_job_record_fire_at_honors_explicit_non_utc_tz(monkeypatch):
    monkeypatch.delenv("TWIN_DEFAULT_TZ", raising=False)
    job = dict(CANONICAL_WEATHER_JOB)
    job["schedule"] = {"kind": "once", "on": "today", "at": "09:00", "tz": "Asia/Tokyo"}
    spec = ScheduleJobSpec.model_validate(job)
    record = build_job_record(spec, job_id="job-once-6", created_at="2026-07-29T03:00:00+00:00")
    assert record["schedule"]["tz"] == "Asia/Tokyo"
    assert record["schedule"]["fire_at"] == "2026-07-29T09:00:00+09:00"


# --- reminder vs condition validation ----------------------------------------------

def test_reminder_validates_with_message_and_no_condition():
    job = {
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00"},
        "action": {"intent": "reminder", "message": "buy durian"},
    }
    spec = ScheduleJobSpec.model_validate(job)
    assert spec.action.intent == "reminder"
    assert spec.action.message == "buy durian"
    assert spec.condition is None


def test_reminder_rejects_missing_message():
    bad = {
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00"},
        "action": {"intent": "reminder"},
    }
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_reminder_rejects_blank_message():
    bad = {
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00"},
        "action": {"intent": "reminder", "message": "   "},
    }
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_non_reminder_still_rejects_empty_condition():
    bad = dict(CANONICAL_WEATHER_JOB, condition="")
    bad["action"] = {"intent": "weather", "location": "Tokyo"}
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


# --- research: query required, condition optional --------------------------------

def test_research_validates_with_query_and_no_condition():
    job = {
        "schedule": {"kind": "daily", "at": "08:00"},
        "action": {"intent": "research", "query": "latest LLM inference optimizations", "post_to": "general"},
    }
    spec = ScheduleJobSpec.model_validate(job)
    assert spec.action.intent == "research"
    assert spec.action.query == "latest LLM inference optimizations"
    assert spec.action.post_to == "general"
    assert spec.condition is None


def test_research_rejects_missing_query():
    bad = {
        "schedule": {"kind": "daily", "at": "08:00"},
        "action": {"intent": "research", "post_to": "general"},
    }
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_research_rejects_blank_query():
    bad = {
        "schedule": {"kind": "daily", "at": "08:00"},
        "action": {"intent": "research", "query": "   "},
    }
    with pytest.raises(ValidationError):
        ScheduleJobSpec.model_validate(bad)


def test_research_does_not_require_post_to():
    job = {
        "schedule": {"kind": "daily", "at": "08:00"},
        "action": {"intent": "research", "query": "latest LLM inference optimizations"},
    }
    spec = ScheduleJobSpec.model_validate(job)
    assert spec.action.post_to is None


# --- config accessors: get_hosting_mode -------------------------------------------

def test_get_hosting_mode_defaults_to_isolated_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_HOSTING_MODE", raising=False)
    assert config.get_hosting_mode() == "isolated"


def test_get_hosting_mode_returns_co_hosted_when_set(monkeypatch):
    monkeypatch.setenv("TWIN_HOSTING_MODE", "co-hosted")
    assert config.get_hosting_mode() == "co-hosted"


def test_get_hosting_mode_falls_back_to_isolated_on_unknown_value(monkeypatch):
    monkeypatch.setenv("TWIN_HOSTING_MODE", "some-typo-value")
    assert config.get_hosting_mode() == "isolated"


def test_get_hosting_mode_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("TWIN_HOSTING_MODE", "CO-HOSTED")
    assert config.get_hosting_mode() == "co-hosted"


# --- config accessors: get_default_tz ---------------------------------------------

def test_get_default_tz_defaults_to_utc_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_DEFAULT_TZ", raising=False)
    assert config.get_default_tz() == "UTC"


def test_get_default_tz_returns_env_value_when_set(monkeypatch):
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "America/Los_Angeles")
    assert config.get_default_tz() == "America/Los_Angeles"


# --- config accessors: get_cron_tick_seconds ---------------------------------------

def test_get_cron_tick_seconds_defaults_to_60_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CRON_TICK_SECONDS", raising=False)
    assert config.get_cron_tick_seconds() == 60


def test_get_cron_tick_seconds_returns_env_value_when_set(monkeypatch):
    monkeypatch.setenv("TWIN_CRON_TICK_SECONDS", "30")
    assert config.get_cron_tick_seconds() == 30


def test_get_cron_tick_seconds_clamps_zero_to_one(monkeypatch):
    monkeypatch.setenv("TWIN_CRON_TICK_SECONDS", "0")
    assert config.get_cron_tick_seconds() == 1


def test_get_cron_tick_seconds_clamps_negative_to_one(monkeypatch):
    monkeypatch.setenv("TWIN_CRON_TICK_SECONDS", "-5")
    assert config.get_cron_tick_seconds() == 1


def test_get_cron_tick_seconds_falls_back_to_60_on_non_numeric(monkeypatch):
    monkeypatch.setenv("TWIN_CRON_TICK_SECONDS", "not-a-number")
    assert config.get_cron_tick_seconds() == 60


# --- CAPTURE_CONFIG_DEFAULTS: discordNotifyEnabled ---------------------------------

def test_capture_config_defaults_include_discord_notify_enabled_true():
    assert config.CAPTURE_CONFIG_DEFAULTS["discordNotifyEnabled"] is True
