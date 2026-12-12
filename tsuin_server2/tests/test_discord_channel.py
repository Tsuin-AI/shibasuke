"""Tests for twin/discord_bots.py post_to_channel (quick-260731-lg5,
T-lg5-03): resolves a Discord text channel BY NAME (default "general", env
override) from the live per-dev client and posts truncated text.

Uses stub client/channel objects -- no real discord.py gateway connection is
ever made (mirrors tests/test_discord_send_dm.py's existing offline-test
convention).
"""

from __future__ import annotations

import asyncio

import twin.discord_bots as discord_bots


class _StubChannel:
    def __init__(self, name: str, raise_on_send: bool = False):
        self.name = name
        self.raise_on_send = raise_on_send
        self.sent: list[str] = []

    async def send(self, text: str) -> None:
        if self.raise_on_send:
            raise RuntimeError("boom")
        self.sent.append(text)


class _StubClient:
    def __init__(self, channels):
        self._channels = list(channels)

    def get_all_channels(self):
        return list(self._channels)


def _reset_clients():
    discord_bots._clients.clear()


def test_post_to_channel_returns_false_when_no_client_for_dev(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)

    result = asyncio.run(discord_bots.post_to_channel("dev-with-no-client", "hello"))

    assert result is False
    _reset_clients()


def test_post_to_channel_posts_to_exact_name_general_channel(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)
    general = _StubChannel("general")
    other = _StubChannel("random")
    discord_bots._clients["demo-dev"] = _StubClient([other, general])

    result = asyncio.run(discord_bots.post_to_channel("demo-dev", "hello team"))

    assert result is True
    assert general.sent == ["hello team"]
    assert other.sent == []
    _reset_clients()


def test_post_to_channel_matches_channel_name_case_insensitively(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)
    general = _StubChannel("General")
    discord_bots._clients["demo-dev"] = _StubClient([general])

    result = asyncio.run(discord_bots.post_to_channel("demo-dev", "hello", channel_name="GENERAL"))

    assert result is True
    assert general.sent == ["hello"]
    _reset_clients()


def test_post_to_channel_truncates_to_2000_chars(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)
    general = _StubChannel("general")
    discord_bots._clients["demo-dev"] = _StubClient([general])

    long_text = "x" * 2500
    result = asyncio.run(discord_bots.post_to_channel("demo-dev", long_text))

    assert result is True
    assert len(general.sent[0]) == discord_bots._DISCORD_MAX_MESSAGE_CHARS
    _reset_clients()


def test_post_to_channel_returns_false_when_no_channel_matches(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)
    other = _StubChannel("random")
    discord_bots._clients["demo-dev"] = _StubClient([other])

    result = asyncio.run(discord_bots.post_to_channel("demo-dev", "hello"))

    assert result is False
    assert other.sent == []
    _reset_clients()


def test_post_to_channel_returns_false_when_send_raises(monkeypatch):
    _reset_clients()
    monkeypatch.delenv(discord_bots.channel_env_var("demo-dev"), raising=False)
    general = _StubChannel("general", raise_on_send=True)
    discord_bots._clients["demo-dev"] = _StubClient([general])

    result = asyncio.run(discord_bots.post_to_channel("demo-dev", "hello"))

    assert result is False
    _reset_clients()


def test_post_to_channel_env_override_selects_differently_named_channel(monkeypatch):
    _reset_clients()
    env_var = discord_bots.channel_env_var("demo-dev")
    monkeypatch.setenv(env_var, "announcements")
    general = _StubChannel("general")
    announcements = _StubChannel("announcements")
    discord_bots._clients["demo-dev"] = _StubClient([general, announcements])

    result = asyncio.run(discord_bots.post_to_channel("demo-dev", "hello"))

    assert result is True
    assert announcements.sent == ["hello"]
    assert general.sent == []
    monkeypatch.delenv(env_var, raising=False)
    _reset_clients()
