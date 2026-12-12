"""Tests for capture.config.get_triad_gate_enabled (quick 261020-inb).

TWIN_TRIAD_GATE is fail-safe ENABLED: only a recognized explicit off-token
disables the triad gate; unset, empty, typo or unrecognized values keep it ON,
so a typo can never silently drop the gate (mirrors get_training_provider()'s
T-03-16 fail-safe convention).
"""

from __future__ import annotations

import pytest

from capture import config


def test_gate_defaults_enabled_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_TRIAD_GATE", raising=False)
    assert config.get_triad_gate_enabled() is True


@pytest.mark.parametrize("value", [
    "off", "0", "false", "no", "disable", "disabled",
    "OFF", " Off ", "FALSE", "No", " disabled\n", "Disable",
])
def test_gate_explicit_off_tokens_disable(monkeypatch, value):
    monkeypatch.setenv("TWIN_TRIAD_GATE", value)
    assert config.get_triad_gate_enabled() is False


@pytest.mark.parametrize("value", [
    "garbage", "onn", "on-ish", " ", "", "on", "1", "true", "yes", "enabled", "of", "offf",
])
def test_gate_typo_or_unrecognized_stays_enabled(monkeypatch, value):
    monkeypatch.setenv("TWIN_TRIAD_GATE", value)
    assert config.get_triad_gate_enabled() is True
