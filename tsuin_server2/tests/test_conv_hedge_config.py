"""Tests for the conversational-hedge-relax config getters (quick 261021-din).

TWIN_CONV_UNGROUNDED_ANSWER is fail-safe ENABLED (only an explicit off-token
disables it); TWIN_CONV_HEDGE_FLOOR falls back to 100 on unparseable or
negative input (0 is allowed).
"""

from __future__ import annotations

import pytest

from capture import config


def test_enabled_defaults_true_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CONV_UNGROUNDED_ANSWER", raising=False)
    assert config.get_conv_ungrounded_answer_enabled() is True


@pytest.mark.parametrize("value", [
    "off", "0", "false", "no", "disable", "disabled",
    "OFF", " Off ", "FALSE", "No", " disabled\n", "Disable",
])
def test_enabled_explicit_off_tokens_disable(monkeypatch, value):
    monkeypatch.setenv("TWIN_CONV_UNGROUNDED_ANSWER", value)
    assert config.get_conv_ungrounded_answer_enabled() is False


@pytest.mark.parametrize("value", [
    "garbage", "onn", "on-ish", " ", "", "on", "1", "true", "yes", "enabled", "of", "offf",
])
def test_enabled_typo_or_unrecognized_stays_true(monkeypatch, value):
    monkeypatch.setenv("TWIN_CONV_UNGROUNDED_ANSWER", value)
    assert config.get_conv_ungrounded_answer_enabled() is True


def test_floor_defaults_100_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CONV_HEDGE_FLOOR", raising=False)
    assert config.get_conv_hedge_floor() == 100


@pytest.mark.parametrize("value,expected", [
    ("250", 250), ("1", 1), ("0", 0), (" 42 ", 42),
    ("garbage", 100), ("", 100), (" ", 100), ("-5", 100), ("1.5", 100),
])
def test_floor_parse_table(monkeypatch, value, expected):
    monkeypatch.setenv("TWIN_CONV_HEDGE_FLOOR", value)
    assert config.get_conv_hedge_floor() == expected
