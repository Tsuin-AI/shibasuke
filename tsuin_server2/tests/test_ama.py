"""Tests for capture.ama (the questionnaire wrapper) and the `/ama` Discord
command + reply-answer path in twin.discord_bots (quick task 260902-d5i).

All offline: no gateway, no token, no model, no filesystem. `capture.ama`
tests inject a small in-memory fake CorpusStore implementing
get_kv/set_kv/write_profile. Discord-side tests follow test_discord_bots.py's
idiom exactly (SimpleNamespace fakes, AsyncMock, asyncio.run(client.on_message(msg))).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import twin as _twin
from capture import ama
from twin import discord_bots


class _FakeStore:
    """Minimal in-memory CorpusStore stand-in — only the three methods the
    questionnaire router touches."""

    def __init__(self):
        self._kv: dict[str, dict] = {}
        self.profiles: dict[str, str] = {}

    def get_kv(self, dev_id: str) -> dict:
        return dict(self._kv.get(dev_id, {}))

    def set_kv(self, dev_id: str, patch: dict) -> dict:
        current = self._kv.setdefault(dev_id, {})
        current.update(patch)
        return dict(current)

    def write_profile(self, dev_id: str, markdown: str) -> None:
        self.profiles[dev_id] = markdown


# --- capture.ama: handle_ama_command / handle_ama_answer ---------------------------


class TestAmaModule:
    def test_handle_ama_command_returns_first_base_question(self):
        store = _FakeStore()
        result = asyncio.run(ama.handle_ama_command("dev-x", store=store))

        assert result["done"] is False
        assert result["busy"] is False
        assert result["dimension"] == "decision_making"
        assert result["question_id"] == "decision_making_base"
        assert "reply to" in result["text"].lower() or "skip" in result["text"].lower()

    def test_handle_ama_command_on_fully_answered_dev_is_done(self):
        store = _FakeStore()
        store.set_kv("dev-x", {"questionnaire": {
            "dimension_index": 4, "stage": "base", "answers": {}, "current_followup_question": None,
        }})

        result = asyncio.run(ama.handle_ama_command("dev-x", store=store))

        assert result["done"] is True
        assert result["busy"] is False
        assert result["dimension"] is None
        assert result["question_id"] is None
        assert "one-shot" in result["text"].lower() or "once" in result["text"].lower()
        assert "commit" in result["text"].lower()  # names the recurring path

    def test_handle_ama_answer_skipped_advances_to_next_dimension(self):
        store = _FakeStore()
        result = asyncio.run(ama.handle_ama_answer(
            "dev-x", "decision_making", "decision_making_base", None, skipped=True, store=store,
        ))

        assert result["done"] is False
        assert result["dimension"] == "tech_tooling"
        assert result["question_id"] == "tech_tooling_base"

    def test_handle_ama_answer_busy_during_training_returns_pre_registered_suffix(self):
        store = _FakeStore()
        _twin.set_training(True)
        try:
            result = asyncio.run(ama.handle_ama_answer(
                "dev-x", "decision_making", "decision_making_base", "I usually reason from first principles",
                skipped=False, store=store,
            ))
        finally:
            _twin.set_training(False)

        assert result["busy"] is True
        assert result["done"] is False
        assert result["text"].endswith(ama.AMA_BUSY_SUFFIX)
        assert result["dimension"] == "decision_making"
        assert result["question_id"] == "decision_making_base"
        # the guard raises before _save_state -- state must be UNCHANGED
        assert store.get_kv("dev-x") == {}


# --- discord_bots: /ama command dispatch --------------------------------------------


def _ama_message(content, author_id):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=9001))),
    )


def _ama_reply_message(content, author_id, ref_message_id):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=SimpleNamespace(message_id=ref_message_id),
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=9002))),
    )


def _build_ama_bot(on_ama, on_ama_answer, owner_id, on_question=None):
    client = discord_bots.build_bot(
        "demo-dev", on_question or AsyncMock(), owner_id=owner_id,
        on_ama=on_ama, on_ama_answer=on_ama_answer,
    )
    return client


def test_owner_bare_ama_dispatches_and_does_not_call_on_question():
    OWNER = 999
    on_question = AsyncMock()
    on_ama = AsyncMock(return_value={
        "text": "Q1", "done": False, "busy": False,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    client = _build_ama_bot(on_ama, AsyncMock(), owner_id=OWNER, on_question=on_question)

    msg = _ama_message("/ama", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    on_ama.assert_awaited_once_with("demo-dev")
    on_question.assert_not_called()
    msg.channel.send.assert_awaited_once_with("Q1")


def test_owner_ama_with_prefix_form_dispatches_and_does_not_call_on_question():
    OWNER = 999
    on_question = AsyncMock()
    on_ama = AsyncMock(return_value={
        "text": "Q1", "done": False, "busy": False,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    client = _build_ama_bot(on_ama, AsyncMock(), owner_id=OWNER, on_question=on_question)

    msg = _ama_message("/ama tell me something", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    on_ama.assert_awaited_once_with("demo-dev")
    on_question.assert_not_called()


def test_non_owner_ama_is_ignored():
    OWNER = 999
    on_ama = AsyncMock()
    client = _build_ama_bot(on_ama, AsyncMock(), owner_id=OWNER)

    msg = _ama_message("/ama", author_id=222)  # not the owner
    asyncio.run(client.on_message(msg))

    on_ama.assert_not_called()


def test_owner_reply_to_ama_question_routes_to_answer_handler_not_feedback():
    OWNER = 999
    on_ama = AsyncMock(return_value={
        "text": "Q1", "done": False, "busy": False,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    on_ama_answer = AsyncMock(return_value={
        "text": "Q2", "done": False, "busy": False,
        "dimension": "tech_tooling", "question_id": "tech_tooling_base",
    })
    on_feedback = AsyncMock()
    client = discord_bots.build_bot(
        "demo-dev", AsyncMock(), on_feedback=on_feedback, owner_id=OWNER,
        on_ama=on_ama, on_ama_answer=on_ama_answer,
    )

    q = _ama_message("/ama", author_id=OWNER)
    asyncio.run(client.on_message(q))  # posts the question; its sent message id is 9001 (fixture)

    r = _ama_reply_message("I ship the smallest safe change first", author_id=OWNER, ref_message_id=9001)
    asyncio.run(client.on_message(r))

    on_ama_answer.assert_awaited_once_with(
        "demo-dev", "decision_making", "decision_making_base",
        "I ship the smallest safe change first", skipped=False,
    )
    on_feedback.assert_not_called()  # not a correction — must never be captured as Personal Feedback
    r.channel.send.assert_awaited_once_with("Q2")


def test_owner_reply_of_skip_is_treated_as_skipped():
    OWNER = 999
    on_ama = AsyncMock(return_value={
        "text": "Q1", "done": False, "busy": False,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    on_ama_answer = AsyncMock(return_value={
        "text": "Q2", "done": False, "busy": False,
        "dimension": "tech_tooling", "question_id": "tech_tooling_base",
    })
    client = _build_ama_bot(on_ama, on_ama_answer, owner_id=OWNER)

    asyncio.run(client.on_message(_ama_message("/ama", author_id=OWNER)))
    r = _ama_reply_message("Skip", author_id=OWNER, ref_message_id=9001)  # case-insensitive
    asyncio.run(client.on_message(r))

    on_ama_answer.assert_awaited_once_with(
        "demo-dev", "decision_making", "decision_making_base", None, skipped=True,
    )


def test_ama_busy_response_survives_pending_context_for_re_reply():
    OWNER = 999
    on_ama = AsyncMock(return_value={
        "text": "Q1", "done": False, "busy": False,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    busy_text = f"training message {ama.AMA_BUSY_SUFFIX}"
    on_ama_answer = AsyncMock(return_value={
        "text": busy_text, "done": False, "busy": True,
        "dimension": "decision_making", "question_id": "decision_making_base",
    })
    client = _build_ama_bot(on_ama, on_ama_answer, owner_id=OWNER)

    asyncio.run(client.on_message(_ama_message("/ama", author_id=OWNER)))
    r1 = _ama_reply_message("my answer", author_id=OWNER, ref_message_id=9001)
    asyncio.run(client.on_message(r1))

    r1.channel.send.assert_awaited_once_with(busy_text)
    assert r1.channel.send.await_args.args[0].endswith(ama.AMA_BUSY_SUFFIX)

    # the pending entry SURVIVES — a second reply to the SAME message must still route
    on_ama_answer.reset_mock()
    on_ama_answer.return_value = {
        "text": "Q2", "done": False, "busy": False,
        "dimension": "tech_tooling", "question_id": "tech_tooling_base",
    }
    r2 = _ama_reply_message("my answer again", author_id=OWNER, ref_message_id=9001)
    asyncio.run(client.on_message(r2))

    on_ama_answer.assert_awaited_once_with(
        "demo-dev", "decision_making", "decision_making_base", "my answer again", skipped=False,
    )
