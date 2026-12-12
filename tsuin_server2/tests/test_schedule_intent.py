"""Tests for twin.schedule_intent (CRON-01) -- heuristic intent detection +
prompted-JSON extraction + validation + persistence.

Uses a stub `server.invoke` returning canned JSON strings and a fake
CorpusStore-shaped object -- no real model load, no real corpus on disk, no
Strands Agent(tools=[...]) dispatch anywhere in this module or its target.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from twin import schedule_intent


class _StubServer:
    """Stand-in for TwinAdapterServer -- returns canned replies in order,
    one per call to invoke(dev_id, messages)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []

    async def invoke(self, dev_id, messages):
        self.calls.append((dev_id, messages))
        return self.replies.pop(0)


class _FakeStore:
    """Stand-in for CorpusStore's schedules + config methods."""

    def __init__(self, jobs=None, config=None):
        self._jobs: dict[str, list[dict]] = {
            dev_id: list(dev_jobs) for dev_id, dev_jobs in (jobs or {}).items()
        }
        self.saved: list[tuple[str, dict]] = []
        self._config: dict[str, dict] = dict(config or {})
        self.config_writes: list[tuple[str, dict]] = []

    def list_schedules(self, dev_id):
        return list(self._jobs.get(dev_id, []))

    def save_schedule(self, dev_id, job):
        self._jobs.setdefault(dev_id, []).append(job)
        self.saved.append((dev_id, job))
        return job

    def get_config(self, dev_id):
        return dict(self._config.get(dev_id, {}))

    def set_config(self, dev_id, patch):
        merged = dict(self._config.get(dev_id, {}))
        merged.update(patch)
        self._config[dev_id] = merged
        self.config_writes.append((dev_id, dict(patch)))
        return merged


_VALID_JSON = json.dumps(
    {
        "schedule": {"kind": "daily", "at": "07:00"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "rain chance is more than 70%",
        "notify": {"in_app": True, "discord": True},
    }
)


# --- is_schedule_request heuristic -----------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "every day at 7am, check the weather",
        "remind me to check my email",
        "ping me if it rains",
        "please schedule a task for me",
        "every 30 minutes check the site status",
        "remind me on Sunday to buy durian",
        "tomorrow at 7am tell me if rain is over 70%",
    ],
)
def test_is_schedule_request_true_for_scheduling_phrasings(message):
    assert schedule_intent.is_schedule_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "what's the weather like today?",
        "why did you refactor the auth module?",
        "",
        None,
        "   ",
    ],
)
def test_is_schedule_request_false_for_non_scheduling_messages(message):
    assert schedule_intent.is_schedule_request(message) is False


# --- extract_schedule_job ---------------------------------------------------


def test_extract_schedule_job_returns_validated_dict_for_clean_reply():
    server = _StubServer([_VALID_JSON])

    job = asyncio.run(
        schedule_intent.extract_schedule_job("alice", "at 7am check rain and ping me", server)
    )

    assert job is not None
    assert job["schedule"] == {"kind": "daily", "at": "07:00", "tz": None}
    assert job["action"]["intent"] == "weather"
    assert job["action"]["location"] == "Tokyo"
    assert job["condition"] == "rain chance is more than 70%"
    assert len(server.calls) == 1
    # untrusted content boundary: the raw message is a user-role turn, never
    # merged into the system prompt.
    system_msg, user_msg = server.calls[0][1]
    assert system_msg["role"] == "system"
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "at 7am check rain and ping me"
    assert "at 7am check rain and ping me" not in system_msg["content"]


def test_extract_schedule_job_retries_once_on_malformed_json_then_returns_none():
    server = _StubServer(["not json at all", "still not valid json"])

    job = asyncio.run(schedule_intent.extract_schedule_job("alice", "at 7am check rain", server))

    assert job is None
    assert len(server.calls) == 2


def test_extract_schedule_job_retries_once_on_schema_validation_failure_then_returns_none():
    malformed = json.dumps({"schedule": {"kind": "daily", "at": "not-a-time"}, "extra_junk": True})
    server = _StubServer([malformed, malformed])

    job = asyncio.run(schedule_intent.extract_schedule_job("alice", "at 7am check rain", server))

    assert job is None
    assert len(server.calls) == 2


def test_extract_schedule_job_succeeds_on_the_corrective_retry():
    server = _StubServer(["garbage first reply", _VALID_JSON])

    job = asyncio.run(schedule_intent.extract_schedule_job("alice", "at 7am check rain", server))

    assert job is not None
    assert job["condition"] == "rain chance is more than 70%"
    assert len(server.calls) == 2


def test_extract_schedule_job_returns_none_when_model_says_not_a_schedule_request():
    server = _StubServer([json.dumps({"is_schedule_request": False})])

    job = asyncio.run(schedule_intent.extract_schedule_job("alice", "what's the capital of France?", server))

    assert job is None
    assert len(server.calls) == 1


_VALID_ONCE_REMINDER_JSON = json.dumps(
    {
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00"},
        "action": {"intent": "reminder", "message": "buy durian"},
        "notify": {"in_app": True, "discord": True},
    }
)

_VALID_ONCE_WEB_CHECK_JSON = json.dumps(
    {
        "schedule": {"kind": "once", "on": "tomorrow", "at": "07:00"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "rain is over 70%",
        "notify": {"in_app": True, "discord": True},
    }
)


def test_extract_schedule_job_returns_validated_dict_for_one_off_reminder():
    server = _StubServer([_VALID_ONCE_REMINDER_JSON])

    job = asyncio.run(
        schedule_intent.extract_schedule_job("alice", "remind me on Sunday to buy durian", server)
    )

    assert job is not None
    assert job["schedule"]["kind"] == "once"
    assert job["schedule"]["on"] == "sunday"
    assert job["action"]["intent"] == "reminder"
    assert job["action"]["message"] == "buy durian"
    assert job["condition"] is None


def test_extract_schedule_job_returns_validated_dict_for_one_off_web_check():
    server = _StubServer([_VALID_ONCE_WEB_CHECK_JSON])

    job = asyncio.run(
        schedule_intent.extract_schedule_job(
            "alice", "tomorrow at 7am tell me if rain is over 70%", server
        )
    )

    assert job is not None
    assert job["schedule"]["kind"] == "once"
    assert job["schedule"]["on"] == "tomorrow"
    assert job["condition"] == "rain is over 70%"


def test_extract_schedule_job_strips_a_markdown_fence():
    fenced = "```json\n" + _VALID_JSON + "\n```"
    server = _StubServer([fenced])

    job = asyncio.run(schedule_intent.extract_schedule_job("alice", "at 7am check rain", server))

    assert job is not None
    assert job["condition"] == "rain chance is more than 70%"


# --- create_schedule_from_message -------------------------------------------


def test_create_schedule_from_message_persists_job_and_returns_confirmation():
    server = _StubServer([_VALID_JSON])
    store = _FakeStore()

    result = asyncio.run(
        schedule_intent.create_schedule_from_message(
            "alice", "at 7am check rain and ping me if over 70%", server, store
        )
    )

    assert "07:00" in result
    assert "rain chance is more than 70%" in result
    assert len(store.saved) == 1
    dev_id, job = store.saved[0]
    assert dev_id == "alice"
    assert job["condition"] == "rain chance is more than 70%"
    assert job["enabled"] is True
    assert job["last_run"] is None
    assert "id" in job and job["id"]
    assert "created_at" in job and job["created_at"]


def test_create_schedule_from_message_returns_clarifying_reply_and_saves_nothing_on_failed_extraction():
    server = _StubServer(["bad reply", "still bad"])
    store = _FakeStore()

    result = asyncio.run(
        schedule_intent.create_schedule_from_message("alice", "at 7am check rain", server, store)
    )

    assert result == schedule_intent._CLARIFYING_REPLY
    assert store.saved == []


def test_create_schedule_from_message_refuses_past_the_per_dev_job_cap():
    existing_jobs = [{"id": f"job-{i}"} for i in range(schedule_intent._MAX_SCHEDULES_PER_DEV)]
    store = _FakeStore(jobs={"alice": existing_jobs})
    server = _StubServer([_VALID_JSON])  # must never be consulted

    result = asyncio.run(
        schedule_intent.create_schedule_from_message("alice", "at 7am check rain", server, store)
    )

    assert str(schedule_intent._MAX_SCHEDULES_PER_DEV) in result
    assert store.saved == []
    assert server.calls == []


# --- _confirmation_text: once + reminder wording ----------------------------


def test_confirmation_text_for_reminder():
    from twin.job_schema import ScheduleJobSpec, build_job_record

    spec = ScheduleJobSpec.model_validate(
        {
            "schedule": {"kind": "once", "on": "sunday", "at": "09:00"},
            "action": {"intent": "reminder", "message": "buy durian"},
        }
    )
    record = build_job_record(spec, job_id="job-r1", created_at="2026-07-29T03:00:00+00:00")

    assert (
        schedule_intent._confirmation_text(record)
        == "Got it — I'll remind you on Sunday at 09:00 to buy durian."
    )


def test_confirmation_text_for_once_web_check():
    from twin.job_schema import ScheduleJobSpec, build_job_record

    spec = ScheduleJobSpec.model_validate(
        {
            "schedule": {"kind": "once", "on": "tomorrow", "at": "07:00"},
            "action": {"intent": "weather", "location": "Tokyo"},
            "condition": "rain is over 70%",
        }
    )
    record = build_job_record(spec, job_id="job-o1", created_at="2026-07-29T03:00:00+00:00")

    assert (
        schedule_intent._confirmation_text(record)
        == "Got it — I'll check once on tomorrow at 07:00 and ping you if rain is over 70%."
    )


# --- research phrasings + extraction + confirmation (quick-260731-lg5) -----


@pytest.mark.parametrize(
    "message",
    [
        "every morning find the latest LLM papers and post it in the channel",
        "please post to discord channel every day with the top rust news",
    ],
)
def test_is_schedule_request_true_for_research_phrasings(message):
    assert schedule_intent.is_schedule_request(message) is True


_VALID_RESEARCH_JSON = json.dumps(
    {
        "schedule": {"kind": "daily", "at": "08:00"},
        "action": {"intent": "research", "query": "latest LLM inference optimizations", "post_to": "research"},
        "notify": {"in_app": True, "discord": True},
    }
)


def test_extract_schedule_job_returns_validated_research_daily_dict():
    server = _StubServer([_VALID_RESEARCH_JSON])

    job = asyncio.run(
        schedule_intent.extract_schedule_job(
            "alice", "every morning find the latest LLM papers and post it in the channel", server
        )
    )

    assert job is not None
    assert job["schedule"]["kind"] == "daily"
    assert job["action"]["intent"] == "research"
    assert job["action"]["query"] == "latest LLM inference optimizations"
    assert job["action"]["post_to"] == "research"
    assert job["condition"] is None


def test_confirmation_text_for_research_names_query_and_channel():
    from twin.job_schema import ScheduleJobSpec, build_job_record

    spec = ScheduleJobSpec.model_validate(
        {
            "schedule": {"kind": "daily", "at": "08:00"},
            "action": {
                "intent": "research",
                "query": "latest LLM inference optimizations",
                "post_to": "research",
            },
        }
    )
    record = build_job_record(spec, job_id="job-research-1", created_at="2026-07-29T03:00:00+00:00")

    assert (
        schedule_intent._confirmation_text(record)
        == "Got it — every day at 08:00 I'll find latest LLM inference optimizations and post it in #research."
    )


def test_confirmation_text_for_research_defaults_channel_to_general():
    from twin.job_schema import ScheduleJobSpec, build_job_record

    spec = ScheduleJobSpec.model_validate(
        {
            "schedule": {"kind": "daily", "at": "08:00"},
            "action": {"intent": "research", "query": "latest LLM inference optimizations"},
        }
    )
    record = build_job_record(spec, job_id="job-research-2", created_at="2026-07-29T03:00:00+00:00")

    assert (
        schedule_intent._confirmation_text(record)
        == "Got it — every day at 08:00 I'll find latest LLM inference optimizations and post it in #general."
    )


# --- handle_search_mode_switch (T-lg5-05) -----------------------------------


def test_handle_search_mode_switch_persists_browser():
    store = _FakeStore()

    result = schedule_intent.handle_search_mode_switch("alice", "use the browser to do it", store)

    assert result is not None
    assert "browser" in result.lower()
    assert store.config_writes == [("alice", {"researchSearchMode": "browser"})]
    assert store.saved == []


def test_handle_search_mode_switch_persists_ddgs():
    store = _FakeStore()

    result = schedule_intent.handle_search_mode_switch("alice", "switch back to ddgs", store)

    assert result is not None
    assert "ddgs" in result.lower()
    assert store.config_writes == [("alice", {"researchSearchMode": "ddgs"})]
    assert store.saved == []


def test_handle_search_mode_switch_returns_none_for_normal_message():
    store = _FakeStore()

    result = schedule_intent.handle_search_mode_switch("alice", "why did you refactor the auth module?", store)

    assert result is None
    assert store.config_writes == []
    assert store.saved == []


def test_handle_search_mode_switch_returns_none_for_empty_message():
    store = _FakeStore()

    assert schedule_intent.handle_search_mode_switch("alice", "", store) is None
    assert schedule_intent.handle_search_mode_switch("alice", None, store) is None
    assert store.config_writes == []


def test_no_strands_tool_dispatch_is_used():
    """Guard against regressing to Agent(tools=[...]) -- 04-CONTEXT.md LOCKED
    decision: schedule_task is prompted JSON extraction, not tool dispatch.
    Mirrors the plan's own verify grep (`Agent\\(.*tools=`) rather than a
    bare substring check, so mentioning "Agent(" in a docstring is fine."""
    import inspect
    import re

    source = inspect.getsource(schedule_intent)
    assert re.search(r"Agent\(.*tools=", source) is None
