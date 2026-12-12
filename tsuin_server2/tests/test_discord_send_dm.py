"""Tests for twin/discord_bots.py outbound send_dm (CRON-06) + the
module-level `_clients` dict that run_all_bots must populate BEFORE its
asyncio.gather(...) call so a later send_dm can reach a live client.

Uses stub client/user objects -- no real discord.py gateway connection is
ever made (mirrors tests/test_discord_bots.py's existing offline-test
convention).
"""

from __future__ import annotations

import asyncio

import twin.discord_bots as discord_bots


class _StubUser:
    def __init__(self, raise_on_send: bool = False):
        self.raise_on_send = raise_on_send
        self.sent: list[str] = []

    async def send(self, text: str) -> None:
        if self.raise_on_send:
            raise RuntimeError("boom")
        self.sent.append(text)


class _StubClient:
    """get_user always misses (cache-empty), forcing the fetch_user path --
    exercises both branches of send_dm's user-resolution."""

    def __init__(self, user: "_StubUser | None"):
        self._user = user

    def get_user(self, user_id: int):
        return None

    async def fetch_user(self, user_id: int):
        if self._user is None:
            raise RuntimeError("no such discord user")
        return self._user

    async def start(self, token: str) -> None:
        return None


def _reset_clients():
    discord_bots._clients.clear()


def test_send_dm_returns_false_when_no_client_for_dev(monkeypatch):
    _reset_clients()
    monkeypatch.setattr(discord_bots, "resolve_owner_id", lambda dev_id: 123)

    result = asyncio.run(discord_bots.send_dm("dev-with-no-client", "hello"))

    assert result is False
    _reset_clients()


def test_send_dm_returns_false_when_no_owner_configured(monkeypatch):
    _reset_clients()
    discord_bots._clients["demo-dev"] = _StubClient(_StubUser())
    monkeypatch.setattr(discord_bots, "resolve_owner_id", lambda dev_id: None)

    result = asyncio.run(discord_bots.send_dm("demo-dev", "hello"))

    assert result is False
    _reset_clients()


def test_send_dm_truncates_and_returns_true_on_success(monkeypatch):
    _reset_clients()
    user = _StubUser()
    discord_bots._clients["demo-dev"] = _StubClient(user)
    monkeypatch.setattr(discord_bots, "resolve_owner_id", lambda dev_id: 999)

    long_text = "x" * 2500
    result = asyncio.run(discord_bots.send_dm("demo-dev", long_text))

    assert result is True
    assert len(user.sent) == 1
    assert len(user.sent[0]) == discord_bots._DISCORD_MAX_MESSAGE_CHARS
    _reset_clients()


def test_send_dm_returns_false_when_send_raises(monkeypatch):
    _reset_clients()
    user = _StubUser(raise_on_send=True)
    discord_bots._clients["demo-dev"] = _StubClient(user)
    monkeypatch.setattr(discord_bots, "resolve_owner_id", lambda dev_id: 999)

    result = asyncio.run(discord_bots.send_dm("demo-dev", "hello"))

    assert result is False
    _reset_clients()


def test_send_dm_returns_false_when_fetch_user_raises(monkeypatch):
    _reset_clients()
    discord_bots._clients["demo-dev"] = _StubClient(None)  # fetch_user raises
    monkeypatch.setattr(discord_bots, "resolve_owner_id", lambda dev_id: 999)

    result = asyncio.run(discord_bots.send_dm("demo-dev", "hello"))

    assert result is False
    _reset_clients()


def test_run_all_bots_exposes_clients_before_gather(monkeypatch):
    _reset_clients()

    def _fake_build_bot(dev_id, on_question, on_feedback=None, owner_id=None,
                         on_train=None, on_style=None):
        return _StubClient(_StubUser())

    monkeypatch.setattr(discord_bots, "build_bot", _fake_build_bot)

    async def _noop_on_question(*_args):
        return "", "", "", []

    asyncio.run(discord_bots.run_all_bots({"demo-dev": "tok-a", "alice": "tok-b"}, _noop_on_question))

    assert set(discord_bots._clients.keys()) == {"demo-dev", "alice"}
    _reset_clients()
