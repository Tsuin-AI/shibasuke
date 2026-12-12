"""Tests for scheduler/executor.py (CRON-08 executor half): the standalone
run_job(dev_id, job, store, server) -- web-check -> condition-eval -> notify
-- with no scheduler/endpoint knowledge of its own.

Collaborators (run_web_check, evaluate_condition, notify) are imported as
plain module-level names into scheduler.executor's namespace, so tests
monkeypatch them directly on the executor module (per the plan's <action>).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import scheduler.executor as executor


class _FakeStore:
    def __init__(self, raise_on_update: bool = False, config: dict | None = None):
        self.updates: list[tuple[str, str, dict]] = []
        self.raise_on_update = raise_on_update
        self._config = config or {}

    def update_schedule(self, dev_id: str, job_id: str, patch: dict):
        if self.raise_on_update:
            raise RuntimeError("store unavailable")
        self.updates.append((dev_id, job_id, patch))
        return patch

    def get_config(self, dev_id: str) -> dict:
        return dict(self._config)


def _daily_job(job_id: str = "job-1", condition: str = "rain chance > 70%") -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "daily", "at": "07:00", "tz": "UTC"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": condition,
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
    }


def test_run_job_notifies_and_persists_last_result_when_condition_holds(monkeypatch):
    store = _FakeStore()
    notify_calls = []

    async def fake_run_web_check(job):
        return {"summary": "82% chance of rain", "source": "Open-Meteo forecast", "data": {}}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        return {"holds": True, "reason": "over threshold"}

    async def fake_notify(dev_id, job, result, store):
        notify_calls.append((dev_id, job, result))

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)
    monkeypatch.setattr(executor, "notify", fake_notify)

    job = _daily_job()
    now = datetime(2026, 7, 29, 7, 0, 5, tzinfo=timezone.utc)

    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object(), now=now))

    assert result == {"holds": True, "notified": True}
    assert len(notify_calls) == 1
    assert notify_calls[0][0] == "demo-dev"
    assert notify_calls[0][2]["holds"] is True
    assert notify_calls[0][2]["reason"] == "over threshold"

    assert len(store.updates) == 1
    dev_id, job_id, patch = store.updates[0]
    assert dev_id == "demo-dev"
    assert job_id == "job-1"
    assert patch["last_result"] == {"holds": True, "summary": "82% chance of rain"}
    assert patch["last_run"]["at"] == now.isoformat()
    assert patch["last_run"]["window_key"] == "2026-07-29"


def test_run_job_records_but_does_not_notify_when_condition_does_not_hold(monkeypatch):
    store = _FakeStore()
    notify_calls = []

    async def fake_run_web_check(job):
        return {"summary": "10% chance of rain", "source": "Open-Meteo forecast", "data": {}}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        return {"holds": False, "reason": "below threshold"}

    async def fake_notify(dev_id, job, result, store):
        notify_calls.append((dev_id, job, result))

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)
    monkeypatch.setattr(executor, "notify", fake_notify)

    job = _daily_job()
    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": False, "notified": False}
    assert notify_calls == []
    assert len(store.updates) == 1
    assert store.updates[0][2]["last_result"] == {"holds": False, "summary": "10% chance of rain"}


def test_run_job_catches_raising_web_check_and_records_error_without_raising(monkeypatch):
    store = _FakeStore()

    async def fake_run_web_check(job):
        raise RuntimeError("network exploded")

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        raise AssertionError("should never be called -- web-check already failed")

    async def fake_notify(dev_id, job, result, store):
        raise AssertionError("should never be called -- condition never evaluated")

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)
    monkeypatch.setattr(executor, "notify", fake_notify)

    job = _daily_job()

    # Must not raise.
    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": False, "notified": False}
    assert len(store.updates) == 1
    last_result = store.updates[0][2]["last_result"]
    assert last_result["holds"] is False
    assert "RuntimeError" in last_result["error"]
    assert "network exploded" in last_result["error"]


def test_run_job_catches_raising_condition_eval_and_records_error_without_raising(monkeypatch):
    store = _FakeStore()

    async def fake_run_web_check(job):
        return {"summary": "ok", "source": "x"}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        raise RuntimeError("unknown adapter_id")  # T-04-03-05 scenario

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)

    job = _daily_job()
    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": False, "notified": False}
    last_result = store.updates[0][2]["last_result"]
    assert last_result["holds"] is False
    assert "unknown adapter_id" in last_result["error"]


def test_run_job_never_raises_even_if_store_update_schedule_raises(monkeypatch):
    store = _FakeStore(raise_on_update=True)

    async def fake_run_web_check(job):
        return {"summary": "ok"}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        return {"holds": False, "reason": ""}

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)

    job = _daily_job()

    # Must not raise even though store.update_schedule itself raises.
    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": False, "notified": False}
    assert store.updates == []  # the raising call never got appended


def _reminder_job(job_id: str = "job-r1", message: str = "buy durian", fire_at: str = "2026-08-02T09:00:00+00:00") -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "once", "on": "sunday", "at": "09:00", "tz": "UTC", "fire_at": fire_at},
        "action": {"intent": "reminder", "message": message},
        "condition": None,
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
    }


def _once_web_check_job(job_id: str = "job-o1", fire_at: str = "2026-08-02T09:00:00+00:00") -> dict:
    return {
        "id": job_id,
        "schedule": {"kind": "once", "on": "tomorrow", "at": "07:00", "tz": "UTC", "fire_at": fire_at},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "rain is over 70%",
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
    }


def test_run_job_reminder_skips_web_check_and_condition_eval(monkeypatch):
    store = _FakeStore()
    notify_calls = []

    async def raising_run_web_check(job):
        raise AssertionError("run_web_check must never be called for a reminder")

    async def raising_evaluate_condition(dev_id, condition, observed, server):
        raise AssertionError("evaluate_condition must never be called for a reminder")

    async def fake_notify(dev_id, job, result, store):
        notify_calls.append((dev_id, job, result))

    monkeypatch.setattr(executor, "run_web_check", raising_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", raising_evaluate_condition)
    monkeypatch.setattr(executor, "notify", fake_notify)

    job = _reminder_job()
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)

    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object(), now=now))

    assert result == {"holds": True, "notified": True}
    assert len(notify_calls) == 1
    assert notify_calls[0][2]["reason"] == "buy durian"
    assert notify_calls[0][2]["summary"] == "buy durian"

    assert len(store.updates) == 1
    dev_id, job_id, patch = store.updates[0]
    assert dev_id == "demo-dev"
    assert job_id == "job-r1"
    assert patch["last_result"] == {"holds": True, "summary": "buy durian"}
    assert patch["last_run"]["window_key"] == "once:2026-08-02T09:00:00+00:00"


def test_run_job_once_web_check_uses_unchanged_path(monkeypatch):
    store = _FakeStore()
    notify_calls = []

    async def fake_run_web_check(job):
        return {"summary": "82% chance of rain", "source": "Open-Meteo forecast", "data": {}}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        return {"holds": True, "reason": "over threshold"}

    async def fake_notify(dev_id, job, result, store):
        notify_calls.append((dev_id, job, result))

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)
    monkeypatch.setattr(executor, "notify", fake_notify)

    job = _once_web_check_job()
    now = datetime(2026, 8, 2, 9, 0, 0, tzinfo=timezone.utc)

    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object(), now=now))

    assert result == {"holds": True, "notified": True}
    assert len(notify_calls) == 1
    assert len(store.updates) == 1
    assert store.updates[0][2]["last_run"]["window_key"] == "once:2026-08-02T09:00:00+00:00"


def test_run_job_computes_interval_window_key(monkeypatch):
    store = _FakeStore()

    async def fake_run_web_check(job):
        return {"summary": "ok"}

    async def fake_evaluate_condition(dev_id, condition, observed, server):
        return {"holds": False, "reason": ""}

    monkeypatch.setattr(executor, "run_web_check", fake_run_web_check)
    monkeypatch.setattr(executor, "evaluate_condition", fake_evaluate_condition)

    job = {
        "id": "job-2",
        "schedule": {"kind": "interval", "every_minutes": 30, "tz": "UTC"},
        "action": {"intent": "weather", "location": "Tokyo"},
        "condition": "always false",
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
    }
    now = datetime(2026, 7, 29, 7, 15, 0, tzinfo=timezone.utc)

    asyncio.run(executor.run_job("demo-dev", job, store, server=object(), now=now))

    window_key = store.updates[0][2]["last_run"]["window_key"]
    assert window_key == str(int(now.timestamp()) // (30 * 60))


# --- research path (quick-260731-lg5) ---------------------------------------


def _research_job(job_id: str = "job-research-1", query: str = "latest LLM inference optimizations",
                   post_to: str | None = None) -> dict:
    action = {"intent": "research", "query": query}
    if post_to is not None:
        action["post_to"] = post_to
    return {
        "id": job_id,
        "schedule": {"kind": "daily", "at": "08:00", "tz": "UTC"},
        "action": action,
        "condition": None,
        "notify": {"in_app": True, "discord": True},
        "enabled": True,
    }


async def _raising_evaluate_condition(dev_id, condition, observed, server):
    raise AssertionError("evaluate_condition must never be called for a research job")


async def _raising_run_web_check(job):
    raise AssertionError("run_web_check must never be called for a research job")


def test_run_job_research_posts_and_never_calls_condition_eval(monkeypatch):
    store = _FakeStore()
    search_calls = []
    synth_calls = []
    post_calls = []

    def fake_research_search(query, mode):
        search_calls.append((query, mode))
        return [{"title": "t", "url": "https://a.example.com", "snippet": "s"}]

    async def fake_synthesize_post(dev_id, query, results, server):
        synth_calls.append((dev_id, query, results))
        return {"message": "worth a read", "url": "https://a.example.com"}

    async def fake_post_to_channel(dev_id, text, channel_name):
        post_calls.append((dev_id, text, channel_name))
        return True

    monkeypatch.setattr(executor, "research_search", fake_research_search)
    monkeypatch.setattr(executor, "synthesize_post", fake_synthesize_post)
    monkeypatch.setattr(executor, "post_to_channel", fake_post_to_channel)
    monkeypatch.setattr(executor, "evaluate_condition", _raising_evaluate_condition)
    monkeypatch.setattr(executor, "run_web_check", _raising_run_web_check)

    job = _research_job(post_to="team-updates")

    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": True, "notified": True}
    assert search_calls == [("latest LLM inference optimizations", "ddgs")]
    assert len(synth_calls) == 1
    assert post_calls == [("demo-dev", "worth a read\nhttps://a.example.com", "team-updates")]
    assert len(store.updates) == 1
    assert store.updates[0][2]["last_result"] == {"holds": True, "summary": "https://a.example.com"}


def test_run_job_research_defaults_post_to_general_when_action_omits_it(monkeypatch):
    store = _FakeStore()
    post_calls = []

    monkeypatch.setattr(executor, "research_search", lambda query, mode: [{"title": "t", "url": "u", "snippet": "s"}])

    async def fake_synthesize_post(dev_id, query, results, server):
        return {"message": "msg", "url": "https://a.example.com"}

    async def fake_post_to_channel(dev_id, text, channel_name):
        post_calls.append(channel_name)
        return True

    monkeypatch.setattr(executor, "synthesize_post", fake_synthesize_post)
    monkeypatch.setattr(executor, "post_to_channel", fake_post_to_channel)
    monkeypatch.setattr(executor, "evaluate_condition", _raising_evaluate_condition)
    monkeypatch.setattr(executor, "run_web_check", _raising_run_web_check)

    job = _research_job()  # no post_to set

    asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert post_calls == ["general"]


def test_run_job_research_posts_nothing_when_synthesize_returns_none(monkeypatch):
    store = _FakeStore()
    post_calls = []

    monkeypatch.setattr(executor, "research_search", lambda query, mode: [])

    async def fake_synthesize_post(dev_id, query, results, server):
        return None

    async def fake_post_to_channel(dev_id, text, channel_name):
        post_calls.append((dev_id, text, channel_name))
        return True

    monkeypatch.setattr(executor, "synthesize_post", fake_synthesize_post)
    monkeypatch.setattr(executor, "post_to_channel", fake_post_to_channel)
    monkeypatch.setattr(executor, "evaluate_condition", _raising_evaluate_condition)
    monkeypatch.setattr(executor, "run_web_check", _raising_run_web_check)

    job = _research_job()

    result = asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert result == {"holds": False, "notified": False}
    assert post_calls == []
    assert store.updates[0][2]["last_result"] == {"holds": False, "summary": "no result"}


def test_run_job_research_mode_defaults_to_ddgs(monkeypatch):
    store = _FakeStore(config={})
    search_calls = []

    def fake_research_search(query, mode):
        search_calls.append(mode)
        return []

    async def fake_synthesize_post(dev_id, query, results, server):
        return None

    monkeypatch.setattr(executor, "research_search", fake_research_search)
    monkeypatch.setattr(executor, "synthesize_post", fake_synthesize_post)
    monkeypatch.setattr(executor, "evaluate_condition", _raising_evaluate_condition)
    monkeypatch.setattr(executor, "run_web_check", _raising_run_web_check)

    job = _research_job()

    asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert search_calls == ["ddgs"]


def test_run_job_research_mode_reads_browser_from_config(monkeypatch):
    store = _FakeStore(config={"researchSearchMode": "browser"})
    search_calls = []

    def fake_research_search(query, mode):
        search_calls.append(mode)
        return []

    async def fake_synthesize_post(dev_id, query, results, server):
        return None

    monkeypatch.setattr(executor, "research_search", fake_research_search)
    monkeypatch.setattr(executor, "synthesize_post", fake_synthesize_post)
    monkeypatch.setattr(executor, "evaluate_condition", _raising_evaluate_condition)
    monkeypatch.setattr(executor, "run_web_check", _raising_run_web_check)

    job = _research_job()

    asyncio.run(executor.run_job("demo-dev", job, store, server=object()))

    assert search_calls == ["browser"]
