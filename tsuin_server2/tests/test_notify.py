"""Tests for twin/notify.py (CRON-05/CRON-06): notify() always writes the
in-app pending notification first, then attempts a toggle-gated best-effort
Discord DM that never suppresses the in-app write.

Uses a fake store (records puts, returns a canned config dict) and a stub
send_dm -- no real Discord client is ever touched.
"""

from __future__ import annotations

import asyncio

import twin.notify as notify_module


class _FakeStore:
    def __init__(self, config: dict | None = None):
        self._config = config if config is not None else {"discordNotifyEnabled": True}
        self.put_calls: list[dict] = []

    def put_pending_notification(self, dev_id: str, notification: dict) -> dict:
        self.put_calls.append(notification)
        return notification

    def get_config(self, dev_id: str) -> dict:
        return dict(self._config)


def _job(discord_wanted: bool = True) -> dict:
    return {
        "id": "job_7c2e",
        "condition": "rain chance > 70%",
        "notify": {"in_app": True, "discord": discord_wanted},
    }


def _result() -> dict:
    return {
        "summary": "82% chance of rain",
        "data": {"2026-07-29T07:00": 82},
        "source": "Open-Meteo forecast",
        "holds": True,
        "reason": "82% exceeds the 70% threshold",
    }


def test_notify_always_writes_the_in_app_notification():
    store = _FakeStore()
    send_dm_calls = []

    async def stub_send_dm(dev_id, text):
        send_dm_calls.append((dev_id, text))
        return True

    record = asyncio.run(notify_module.notify("demo-dev", _job(), _result(), store, send_dm=stub_send_dm))

    assert len(store.put_calls) == 1
    written = store.put_calls[0]
    assert written == record
    assert written["job_id"] == "job_7c2e"
    assert written["condition_text"] == "rain chance > 70%"
    assert written["observed_value"] == "82% chance of rain"
    assert written["source"] == "Open-Meteo forecast"
    assert written["read"] is False
    assert written["id"].startswith("sched-ping-")
    assert "fired_at" in written


def test_notify_calls_discord_when_both_toggles_on():
    store = _FakeStore({"discordNotifyEnabled": True})
    send_dm_calls = []

    async def stub_send_dm(dev_id, text):
        send_dm_calls.append((dev_id, text))
        return True

    asyncio.run(notify_module.notify("demo-dev", _job(discord_wanted=True), _result(), store, send_dm=stub_send_dm))

    assert len(send_dm_calls) == 1
    assert send_dm_calls[0][0] == "demo-dev"
    assert len(store.put_calls) == 1  # in-app write still happened


def test_notify_skips_discord_when_config_toggle_off():
    store = _FakeStore({"discordNotifyEnabled": False})
    send_dm_calls = []

    async def stub_send_dm(dev_id, text):
        send_dm_calls.append((dev_id, text))
        return True

    asyncio.run(notify_module.notify("demo-dev", _job(discord_wanted=True), _result(), store, send_dm=stub_send_dm))

    assert send_dm_calls == []
    assert len(store.put_calls) == 1  # in-app write is unconditional


def test_notify_skips_discord_when_job_notify_discord_false():
    store = _FakeStore({"discordNotifyEnabled": True})
    send_dm_calls = []

    async def stub_send_dm(dev_id, text):
        send_dm_calls.append((dev_id, text))
        return True

    asyncio.run(notify_module.notify("demo-dev", _job(discord_wanted=False), _result(), store, send_dm=stub_send_dm))

    assert send_dm_calls == []
    assert len(store.put_calls) == 1


def test_notify_discord_failure_never_removes_or_blocks_the_in_app_write():
    store = _FakeStore({"discordNotifyEnabled": True})

    async def raising_send_dm(dev_id, text):
        raise RuntimeError("discord API down")

    # Must not raise out of notify() and the in-app write must still exist.
    record = asyncio.run(
        notify_module.notify("demo-dev", _job(discord_wanted=True), _result(), store, send_dm=raising_send_dm)
    )

    assert len(store.put_calls) == 1
    assert store.put_calls[0] == record


def test_notify_observed_value_falls_back_to_data_when_no_summary():
    store = _FakeStore()

    async def stub_send_dm(dev_id, text):
        return True

    result = {"data": {"prob": 82}, "source": "Open-Meteo forecast", "holds": True}
    record = asyncio.run(notify_module.notify("demo-dev", _job(), result, store, send_dm=stub_send_dm))

    assert record["observed_value"] == str({"prob": 82})


def test_notify_uses_default_title_when_job_has_no_title():
    store = _FakeStore()

    async def stub_send_dm(dev_id, text):
        return True

    record = asyncio.run(notify_module.notify("demo-dev", _job(), _result(), store, send_dm=stub_send_dm))

    assert record["title"] == "Scheduled check fired"


# --- reminder rendering (CRON-fku) ------------------------------------------------


def _reminder_job(message: str = "buy durian") -> dict:
    return {
        "id": "job_reminder1",
        "action": {"intent": "reminder", "message": message},
        "condition": None,
        "notify": {"in_app": True, "discord": True},
    }


def test_notify_reminder_record_has_empty_condition_text_and_message_as_observed_value():
    store = _FakeStore()

    async def stub_send_dm(dev_id, text):
        return True

    record = asyncio.run(
        notify_module.notify("demo-dev", _reminder_job(), {"holds": True}, store, send_dm=stub_send_dm)
    )

    assert record["condition_text"] == ""
    assert record["observed_value"] == "buy durian"
    assert record["title"] == "Reminder"


def test_notify_reminder_dm_text_has_no_observed_prefix():
    record = {
        "title": "Reminder",
        "condition_text": "",
        "observed_value": "buy durian",
    }
    assert notify_module._short_dm_text(record) == "Reminder\nbuy durian"


def test_notify_non_reminder_job_with_no_action_key_still_works():
    # _job() carries no "action" key at all -- the reminder branch must
    # no-op rather than KeyError.
    store = _FakeStore()

    async def stub_send_dm(dev_id, text):
        return True

    record = asyncio.run(notify_module.notify("demo-dev", _job(), _result(), store, send_dm=stub_send_dm))

    assert record["condition_text"] == "rain chance > 70%"
    assert record["observed_value"] == "82% chance of rain"
