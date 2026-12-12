"""Tests for twin/condition_eval.py (CRON-04): LLM condition evaluation
returning a strict {holds, reason} result, failing closed on any
unparseable model output.

Uses a stub server object (an async invoke returning canned strings) --
no real model/adapter is loaded.
"""

from __future__ import annotations

import asyncio

import twin.condition_eval as condition_eval


class _StubServer:
    """Mirrors TwinAdapterServer.invoke(dev_id, messages, *, enable_thinking,
    max_new_tokens) -> str, recording every call's messages and the
    reasoning-seam kwargs for the untrusted-content-boundary assertion."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list[dict]] = []
        self.last_enable_thinking: bool | None = None
        self.last_max_new_tokens: int | None = None

    async def invoke(
        self,
        dev_id: str,
        messages: list[dict],
        *,
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> str:
        self.calls.append(messages)
        self.last_enable_thinking = enable_thinking
        self.last_max_new_tokens = max_new_tokens
        return self.reply


def test_evaluate_condition_parses_clean_json():
    server = _StubServer('{"holds": true, "reason": "rain chance is 80%, above the 70% threshold"}')

    result = asyncio.run(
        condition_eval.evaluate_condition("demo-dev", "rain chance > 70%", {"prob": 80}, server)
    )

    assert result == {"holds": True, "reason": "rain chance is 80%, above the 70% threshold"}


def test_evaluate_condition_parses_fenced_json():
    server = _StubServer('```json\n{"holds": false, "reason": "rain chance is only 20%"}\n```')

    result = asyncio.run(
        condition_eval.evaluate_condition("demo-dev", "rain chance > 70%", {"prob": 20}, server)
    )

    assert result == {"holds": False, "reason": "rain chance is only 20%"}


def test_evaluate_condition_parses_bare_fence_with_no_json_tag():
    server = _StubServer('```\n{"holds": true, "reason": "over threshold"}\n```')

    result = asyncio.run(condition_eval.evaluate_condition("demo-dev", "cond", {}, server))

    assert result == {"holds": True, "reason": "over threshold"}


def test_evaluate_condition_fails_closed_on_garbage():
    server = _StubServer("I think it probably will rain, hard to say for sure!")

    result = asyncio.run(
        condition_eval.evaluate_condition("demo-dev", "rain chance > 70%", {"prob": 80}, server)
    )

    assert result == {"holds": False, "reason": "condition evaluation failed to parse"}


def test_evaluate_condition_fails_closed_on_json_that_is_not_an_object():
    server = _StubServer("[1, 2, 3]")

    result = asyncio.run(condition_eval.evaluate_condition("demo-dev", "cond", {}, server))

    assert result == {"holds": False, "reason": "condition evaluation failed to parse"}


def test_evaluate_condition_defaults_holds_false_when_field_missing():
    server = _StubServer('{"reason": "no holds field at all"}')

    result = asyncio.run(condition_eval.evaluate_condition("demo-dev", "cond", {}, server))

    assert result == {"holds": False, "reason": "no holds field at all"}


def test_evaluate_condition_keeps_observed_and_condition_out_of_system_prompt():
    server = _StubServer('{"holds": true, "reason": "ok"}')

    asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev", "SECRET_CONDITION_TEXT", {"marker": "SECRET_OBSERVED_DATA"}, server
        )
    )

    assert len(server.calls) == 1
    messages = server.calls[0]
    system_msg, user_msg = messages[0], messages[1]
    assert system_msg["role"] == "system"
    assert "SECRET_CONDITION_TEXT" not in system_msg["content"]
    assert "SECRET_OBSERVED_DATA" not in system_msg["content"]
    assert user_msg["role"] == "user"
    assert "SECRET_CONDITION_TEXT" in user_msg["content"]
    assert "SECRET_OBSERVED_DATA" in user_msg["content"]


def test_evaluate_condition_clamps_long_reason():
    long_reason = "x" * 500
    server = _StubServer(f'{{"holds": true, "reason": "{long_reason}"}}')

    result = asyncio.run(condition_eval.evaluate_condition("demo-dev", "cond", {}, server))

    assert len(result["reason"]) == 200
    assert result["holds"] is True
