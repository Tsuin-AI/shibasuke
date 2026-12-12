"""Tests for the owner-DM reply -> SKILL.md draft -> explicit yes -> corpus
flow (inquisitive twin, quick task 260809-ajk, Task 3): capture/skill_draft.py
(the shared draft implementation), routers/skills.py's use of it,
capture/inquiry.py's answer half, and twin/discord_bots.py's owner-DM
routing. Fully offline: a fake store, stub async send_dm/draft, fake Discord
message/client objects (style of tests/test_discord_bots.py), explicit `now`
everywhere, no model, no network, no real Discord.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routers.skills as skills_router
from capture import inquiry, skill_draft
from twin import discord_bots

_NOW = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)


# --- capture/skill_draft.py: the ONE shared draft implementation -----------------


def test_draft_skill_markdown_passes_prompt_and_sop_to_generator():
    calls = []

    def stub(messages, max_new_tokens=768):
        calls.append((messages, max_new_tokens))
        return "---\nname: deploy-runbook\ndescription: how to deploy\n---\n\n## Procedure\n"

    result = skill_draft.draft_skill_markdown("Some SOP text", generate=stub)

    assert result.startswith("---")
    messages, max_new_tokens = calls[0]
    assert messages[0] == {"role": "system", "content": skill_draft.DRAFT_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "Some SOP text"}
    assert max_new_tokens == 768


def test_draft_skill_markdown_lets_runtimeerror_propagate():
    def raising(messages, max_new_tokens=768):
        raise RuntimeError("no model loaded")

    with pytest.raises(RuntimeError):
        skill_draft.draft_skill_markdown("SOP", generate=raising)


def test_parse_skill_frontmatter_extracts_name_and_description():
    md = "---\nname: deploy-runbook\ndescription: How to deploy\nwhen_to_use: on release\n---\n\n## Procedure\n"
    name, description = skill_draft.parse_skill_frontmatter(md)
    assert name == "deploy-runbook"
    assert description == "How to deploy"


def test_parse_skill_frontmatter_none_when_no_frontmatter():
    assert skill_draft.parse_skill_frontmatter("just some text, no frontmatter") == (None, None)


def test_parse_skill_frontmatter_handles_fenced_code_block():
    md = "```markdown\n---\nname: my-skill\ndescription: d\n---\nbody\n```"
    name, description = skill_draft.parse_skill_frontmatter(md)
    assert name == "my-skill"
    assert description == "d"


def test_parse_skill_frontmatter_never_raises_on_garbage():
    assert skill_draft.parse_skill_frontmatter("") == (None, None)
    assert skill_draft.parse_skill_frontmatter(None) == (None, None)  # type: ignore[arg-type]


# --- routers/skills.py: POST /skills/draft still works, imports the shared helper -


def _draft_client():
    app = FastAPI()
    app.include_router(skills_router.router)
    return TestClient(app)


def test_post_skills_draft_returns_markdown_with_stub_generator(monkeypatch):
    monkeypatch.setattr(
        skills_router, "draft_skill_markdown", lambda sop_text: "---\nname: x\ndescription: y\n---\nbody"
    )
    client = _draft_client()

    resp = client.post("/skills/draft", json={"dev_id": "dev-a", "sop_text": "how I deploy"})

    assert resp.status_code == 200
    assert resp.json()["draft"].startswith("---")


def test_post_skills_draft_maps_runtimeerror_to_503(monkeypatch):
    def raising(sop_text):
        raise RuntimeError("capture.inference.MODEL/TOKENIZER are not set.")

    monkeypatch.setattr(skills_router, "draft_skill_markdown", raising)
    client = _draft_client()

    resp = client.post("/skills/draft", json={"dev_id": "dev-a", "sop_text": "how I deploy"})

    assert resp.status_code == 503


def test_routers_skills_no_longer_owns_a_private_draft_prompt():
    assert not hasattr(skills_router, "_DRAFT_SYSTEM_PROMPT")


# --- capture/inquiry.py: the answer half -----------------------------------------


class _FakeStore:
    """Fake CorpusStore covering only the question + skill surface this
    module needs -- mirrors the in-memory dict idiom of tests/test_notify.py's
    _FakeStore."""

    def __init__(self):
        self._questions: dict[str, dict[str, dict]] = {}
        self._skills: dict[str, dict[str, str]] = {}

    # questions
    def put_question(self, dev_id, record):
        self._questions.setdefault(dev_id, {})[record["qid"]] = dict(record)
        return record

    def list_questions(self, dev_id):
        return [dict(r) for r in self._questions.get(dev_id, {}).values()]

    def get_question(self, dev_id, qid):
        rec = self._questions.get(dev_id, {}).get(qid)
        return dict(rec) if rec is not None else None

    def update_question(self, dev_id, qid, patch):
        bucket = self._questions.get(dev_id, {})
        current = bucket.get(qid)
        if current is None:
            return None
        current.update(patch)
        return dict(current)

    def list_dev_ids_with_questions(self):
        return list(self._questions.keys())

    # skills
    def write_skill(self, dev_id, name, markdown):
        self._skills.setdefault(dev_id, {})[name] = markdown

    def list_skills(self, dev_id):
        return sorted(self._skills.get(dev_id, {}).keys())

    def read_skill(self, dev_id, name):
        return self._skills.get(dev_id, {}).get(name)


def _asked_record(store, dev_id="dev-a", **overrides):
    record = inquiry.build_question_record(
        dev_id, "repo", "abc1234def", "Why did you make Location immutable?",
        now=_NOW, changed_files=["a.py"],
    )
    record["state"] = "asked"
    record["asked_count"] = 1
    record["last_asked_at"] = _NOW.isoformat()
    record.update(overrides)
    store.put_question(dev_id, record)
    return record


async def _ok_send_dm(dev_id, text):
    return True


# --- handle_owner_reply: gate / no-open-question -------------------------------


def test_handle_owner_reply_false_when_gate_off(monkeypatch):
    monkeypatch.setenv("TWIN_INQUISITIVE_GATE", "0")
    store = _FakeStore()
    _asked_record(store)

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "yes", store, send_dm=_ok_send_dm, now=_NOW))

    assert consumed is False


def test_handle_owner_reply_false_when_no_records_at_all(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "some answer", store, send_dm=_ok_send_dm, now=_NOW))

    assert consumed is False


def test_handle_owner_reply_false_when_only_pending_not_asked(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    pending = inquiry.build_question_record("dev-a", "repo", "sha0000000", "q?", now=_NOW)
    store.put_question("dev-a", pending)

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "some answer", store, send_dm=_ok_send_dm, now=_NOW))

    assert consumed is False


# --- handle_owner_reply: free-text answer -> draft -> awaiting confirmation ----


def test_handle_owner_reply_free_text_drafts_and_saves_nothing(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)

    draft_calls = []

    def stub_draft(sop_text):
        draft_calls.append(sop_text)
        return "---\nname: why-abc1234\ndescription: captures the reasoning\n---\n\n## Procedure\n1. step -- why: because\n"

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append((dev_id, text))
        return True

    answer = "Because immutability prevents accidental cross-thread mutation."
    consumed = asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", answer, store, draft=stub_draft, send_dm=stub_send_dm, now=_NOW
        )
    )

    assert consumed is True
    assert len(draft_calls) == 1
    sop = draft_calls[0]
    assert record["question"] in sop
    assert answer in sop
    assert "hypothesis" not in sop.lower()

    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "asked"
    assert updated["answer_text"] == answer
    assert updated["draft_markdown"].startswith("---")
    assert inquiry.is_awaiting_confirmation(updated) is True

    assert len(sent) == 1
    assert "yes" in sent[0][1].lower()

    assert store.list_skills("dev-a") == []  # NOTHING reaches the corpus yet


def test_handle_owner_reply_draft_failure_keeps_answer_stays_asked(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)

    def raising_draft(sop_text):
        raise RuntimeError("no model loaded")

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    consumed = asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", "because reasons", store, draft=raising_draft, send_dm=stub_send_dm, now=_NOW
        )
    )

    assert consumed is True
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "asked"
    assert updated["answer_text"] == "because reasons"
    assert updated["draft_markdown"] is None
    assert store.list_skills("dev-a") == []
    assert len(sent) == 1


def test_handle_owner_reply_normalizes_invalid_draft_name_before_dm(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)

    def stub_draft(sop_text):
        return "---\nname: Not A Valid Name!\ndescription: ok\n---\n\nbody"

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", "because reasons", store, draft=stub_draft, send_dm=stub_send_dm, now=_NOW
        )
    )

    updated = store.get_question("dev-a", record["qid"])
    expected_name = f"why-{record['short_sha']}"
    assert updated["draft_name"] == expected_name
    assert f"name: {expected_name}" in updated["draft_markdown"]
    # what the developer is asked to approve is exactly what would be saved
    assert updated["draft_markdown"] in sent[0]
    assert store.list_skills("dev-a") == []


# --- handle_owner_reply: confirmation step --------------------------------------


def test_handle_owner_reply_exact_yes_saves_skill(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: captures the reasoning\n---\n\nbody"
    record = _asked_record(
        store, answer_text="because reasons", draft_markdown=draft_md, draft_name="why-abc1234"
    )

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "yes", store, send_dm=stub_send_dm, now=_NOW))

    assert consumed is True
    assert store.list_skills("dev-a") == ["why-abc1234"]
    assert store.read_skill("dev-a", "why-abc1234") == draft_md

    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "answered"
    assert updated["skill_name"] == "why-abc1234"
    assert len(sent) == 1


@pytest.mark.parametrize("confirm_phrase", ["yes", "y", "yep", "ok", "confirmed", "ship it"])
def test_handle_owner_reply_confirmation_allowlist_variants(monkeypatch, confirm_phrase):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    _asked_record(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", confirm_phrase, store, send_dm=_ok_send_dm, now=_NOW)
    )

    assert consumed is True
    assert store.list_skills("dev-a") == ["why-abc1234"]


# --- handle_owner_reply: ambiguity is a BOUNDED RE-ASK, not a decline ----------
#
# Contract updated 2026-10-18 (D-01 port, quick task 261017-p82). These four
# parametrizations previously asserted `state == "declined"` and were the only
# regressions the port introduced -- but the port did not cause them. A
# negative control against a pristine export of `rescue/k2-deployed-20260822`
# fails the identical four, and these three arbiter test files are
# byte-identical blobs on `main` and rescue, so K2's deployed snapshot has been
# serving code its own repository tests contradict since 2026-08.
#
# The implementation is the authority here, not this file's history. Quick task
# 260814-6qr Task 2 deliberately split ambiguity out of the decline path and
# documents why at `capture/inquiry.py` around the `_CONFIRM_AMBIGUOUS_REASK`
# constant: default-deny means nothing is FILED on ambiguity, it never meant
# ambiguity DESTROYS the draft. "yes but rename it" is a person still thinking.
# The live evidence is that 594's exact-match nudge never fired across ~10
# attempts over ~45 minutes, so declining on inexact prose would have made
# "he finally sees the draft, says 'yes please file that', and it gets thrown
# away" the most probable outcome of the recovery that surfaced the draft.
#
# The two terminal predicates are untouched: only an exact `is_explicit_
# confirmation` files and only an exact `is_decline` drops.


@pytest.mark.parametrize("ambiguous_reply", ["yes but rename it", "maybe", "looks close", "yes, thanks"])
def test_handle_owner_reply_ambiguous_confirmation_writes_nothing_and_reasks(monkeypatch, ambiguous_reply):
    """First ambiguous reply: nothing filed, nothing dropped, draft still open."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    record = _asked_record(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", ambiguous_reply, store, send_dm=stub_send_dm, now=_NOW)
    )

    assert consumed is True
    # Nothing FILED -- the default-deny half, unchanged from the old contract.
    assert store.list_skills("dev-a") == []
    updated = store.get_question("dev-a", record["qid"])
    # ...and nothing DROPPED either -- the half this test used to get wrong.
    assert updated["state"] == "asked"
    assert updated["confirm_reask_count"] == 1
    assert updated.get("confirm_reask_sent_at")
    assert sent == [inquiry.format_confirm_ambiguous_reask(updated)]


def test_handle_owner_reply_ambiguous_confirmation_declines_once_reask_budget_is_spent(monkeypatch):
    """The re-ask is BOUNDED: prose forever still terminates, but only after
    `_CONFIRM_REASK_MAX` explicit instructions naming the two words that act."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    record = _asked_record(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    for expected_count in range(1, inquiry._CONFIRM_REASK_MAX + 1):
        consumed = asyncio.run(
            inquiry.handle_owner_reply("dev-a", "looks close", store, send_dm=_ok_send_dm, now=_NOW)
        )
        assert consumed is True
        updated = store.get_question("dev-a", record["qid"])
        assert updated["state"] == "asked", f"declined early at re-ask {expected_count}"
        assert updated["confirm_reask_count"] == expected_count

    # One past the budget: today's exact decline behavior resumes.
    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", "looks close", store, send_dm=_ok_send_dm, now=_NOW)
    )

    assert consumed is True
    assert store.list_skills("dev-a") == []
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "declined"


def test_handle_owner_reply_ambiguous_confirmation_writes_no_marker_on_failed_send(monkeypatch):
    """Never mark on a failed delivery (same precedent as the confirm nudge and
    `record_rlpf_blurb_sent`): a send that reports failure must leave the record
    untouched rather than burn a re-ask the developer never saw."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    record = _asked_record(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    async def failing_send_dm(dev_id, text):
        return False

    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", "maybe", store, send_dm=failing_send_dm, now=_NOW)
    )

    assert consumed is True
    assert store.list_skills("dev-a") == []
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "asked"
    assert "confirm_reask_count" not in updated


def test_handle_owner_reply_ambiguous_confirmation_writes_nothing_when_sender_raises(monkeypatch):
    """A raising sender must never become a write, and never a decline -- that
    fail-safe is the whole point of splitting this branch off the decline path."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    draft_md = "---\nname: why-abc1234\ndescription: d\n---\n\nbody"
    record = _asked_record(store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234")

    async def raising_send_dm(dev_id, text):
        raise RuntimeError("discord is down")

    consumed = asyncio.run(
        inquiry.handle_owner_reply("dev-a", "maybe", store, send_dm=raising_send_dm, now=_NOW)
    )

    assert consumed is True
    assert store.list_skills("dev-a") == []
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "asked"
    assert "confirm_reask_count" not in updated


def test_handle_owner_reply_confirmation_writes_nothing_when_still_invalid(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    too_long_description = "x" * 2000
    draft_md = f"---\nname: why-abc1234\ndescription: {too_long_description}\n---\n\nbody"
    record = _asked_record(
        store, answer_text="a", draft_markdown=draft_md, draft_name="why-abc1234"
    )

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "yes", store, send_dm=stub_send_dm, now=_NOW))

    assert consumed is True
    assert store.list_skills("dev-a") == []
    assert len(sent) == 1
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "asked"  # unchanged -- nothing lost


# --- handle_owner_reply: decline at the QUESTION step, sticky by topic --------


def test_handle_owner_reply_decline_at_question_step_is_sticky(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)  # asked, not yet answered

    sent = []

    async def stub_send_dm(dev_id, text):
        sent.append(text)
        return True

    consumed = asyncio.run(inquiry.handle_owner_reply("dev-a", "skip", store, send_dm=stub_send_dm, now=_NOW))

    assert consumed is True
    assert store.list_skills("dev-a") == []
    updated = store.get_question("dev-a", record["qid"])
    assert updated["state"] == "declined"
    assert len(sent) == 1

    # sticky: a later commit touching the SAME topic never enqueues again
    result = inquiry.enqueue_question_for_commit(
        store, "dev-a", record["repo"], "another00sha", "subject", "diff", ["a.py"],
        generate=lambda messages: "In another0, why this?", now=_NOW,
    )
    assert result is None


# --- ground-truth chokepoint: exactly one write_skill call site ----------------


def test_capture_inquiry_has_exactly_one_write_skill_call_site():
    import inspect

    source = inspect.getsource(inquiry)
    assert source.count("store.write_skill(") == 1


# --- twin/discord_bots.py: owner-DM routing -------------------------------------


def _dm_message(content: str, author_id: int):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        channel=SimpleNamespace(type=discord.ChannelType.private),
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
    )


def test_build_bot_routes_private_channel_owner_message_to_handler():
    OWNER = 999
    on_question = AsyncMock()
    handled = []

    async def fake_handler(dev_id, text):
        handled.append((dev_id, text))
        return True

    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_owner_dm=fake_handler)
    client._connection.user = SimpleNamespace(id=111)

    msg = _dm_message("Because reasons.", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    assert handled == [("demo-dev", "Because reasons.")]
    on_question.assert_not_called()
    msg.reply.assert_not_awaited()


def test_build_bot_guild_message_from_owner_is_not_routed_to_handler():
    OWNER = 999
    handled = []

    async def fake_handler(dev_id, text):
        handled.append((dev_id, text))
        return True

    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_owner_dm=fake_handler)
    client._connection.user = SimpleNamespace(id=111)

    # No `channel` attribute at all -- matches this test suite's existing
    # SimpleNamespace fakes exactly; must be safe (getattr defaults to None).
    msg = SimpleNamespace(
        content="hello",
        mentions=[],
        author=SimpleNamespace(bot=False, id=OWNER),
        reference=None,
        reply=AsyncMock(),
    )
    asyncio.run(client.on_message(msg))

    assert handled == []


def test_build_bot_dm_from_non_owner_is_not_routed_to_handler():
    OWNER = 999
    handled = []

    async def fake_handler(dev_id, text):
        handled.append((dev_id, text))
        return True

    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_owner_dm=fake_handler)
    client._connection.user = SimpleNamespace(id=111)

    msg = _dm_message("hello", author_id=222)  # not the owner
    asyncio.run(client.on_message(msg))

    assert handled == []


def test_build_bot_owner_dm_default_handler_resolves_from_capture_inquiry(monkeypatch):
    OWNER = 999
    called = []

    async def fake_handle_owner_reply(dev_id, text):
        called.append((dev_id, text))
        return True

    monkeypatch.setattr(inquiry, "handle_owner_reply", fake_handle_owner_reply)

    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER)  # no on_owner_dm injected
    client._connection.user = SimpleNamespace(id=111)

    msg = _dm_message("my answer", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    assert called == [("demo-dev", "my answer")]


def test_build_bot_owner_dm_handler_returning_false_falls_through_to_mention_path():
    OWNER = 999
    on_question = AsyncMock(return_value=("answer", "🟢", "Confident", []))

    async def fake_handler(dev_id, text):
        return False  # not consumed -- must fall through

    bot_user = SimpleNamespace(id=111)
    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_owner_dm=fake_handler)
    client._connection.user = bot_user

    msg = SimpleNamespace(
        content=f"<@{bot_user.id}> some question",
        mentions=[bot_user],
        channel=SimpleNamespace(type=discord.ChannelType.private),
        author=SimpleNamespace(bot=False, id=OWNER),
        reference=None,
        reply=AsyncMock(),
    )
    asyncio.run(client.on_message(msg))

    on_question.assert_awaited_once()


def test_build_bot_owner_dm_handler_exception_never_kills_the_bot():
    OWNER = 999
    on_question = AsyncMock(return_value=("answer", "🟢", "Confident", []))

    async def raising_handler(dev_id, text):
        raise RuntimeError("boom")

    bot_user = SimpleNamespace(id=111)
    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_owner_dm=raising_handler)
    client._connection.user = bot_user

    # A DM (not a mention) whose handler raises -- must not propagate, and
    # since it's a DM with no mention/ctx, nothing else answers it either.
    msg = _dm_message("some answer", author_id=OWNER)
    asyncio.run(client.on_message(msg))  # must not raise

    on_question.assert_not_called()


# --- quick task 261020-cn8: seeded skills are named from the VERBATIM ANSWER ------
#
# A seeded (no-sha) record's topic_key IS the seed id ("seed:trip-up"), so the
# old fallback produced unretrievable names (seed-trip-up / seed-audience /
# seed-delivered). The name now comes from the developer's own answer, with
# standard English stopwords dropped. The fixtures below are the three live
# shapes: the model's description is abstract filler-first, the answer carries
# the concrete subject words up front. Illustrative test data, not real rows.

import re as _re

from capture.skill_validate import validate_skill_frontmatter

_QR_DESCRIPTION = (
    "When evaluating the potential for a sense of control and assurance in an event, "
    "the presence of a QR code can provide a clear path for verification"
)
_QR_ANSWER = "With QR code, there is more sense of control which you proving yourself you have pass for this event"
_DELIVERED_ANSWER = "The AI editing engine app is almost completed and will be delivered to early users soon"
_AUDIENCE_ANSWER = "The audience for the AI editing engine app is indie authors and small editing teams"
_SUBJECT_TOKENS_QR = ("qr", "code", "event", "pass")


def _seeded_asked_record(store, dev_id="dev-a", topic_key="seed:trip-up"):
    record = inquiry.build_question_record(dev_id, "", "", "", now=_NOW, topic_key=topic_key)
    assert record["short_sha"] == ""
    record["state"] = "asked"
    record["asked_count"] = 1
    record["last_asked_at"] = _NOW.isoformat()
    store.put_question(dev_id, record)
    return record


def _draft_with(name, description=_QR_DESCRIPTION):
    def stub_draft(sop_text):
        return f"---\nname: {name}\ndescription: {description}\nwhen_to_use: when needed\n---\n\n## Procedure\n1. step -- why: because\n"

    return stub_draft


def _answer_seeded(store, record, answer, draft):
    asyncio.run(
        inquiry.handle_owner_reply(
            record["dev_id"], answer, store, draft=draft, send_dm=_ok_send_dm, now=_NOW
        )
    )
    return store.get_question(record["dev_id"], record["qid"])


def test_seeded_name_from_verbatim_answer_is_topical_not_seed_id(monkeypatch):
    """MECHANISM, round-trip through handle_owner_reply. The draft stub PINS a valid
    NON-subject model name (seed-trip-up): on the unfixed code that valid name wins,
    so this test is red there."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _seeded_asked_record(store)

    updated = _answer_seeded(store, record, _QR_ANSWER, _draft_with("seed-trip-up"))

    name = updated["draft_name"]
    assert "seed" not in name
    assert "trip" not in name
    assert name != "seed-trip-up"
    assert any(tok in name for tok in _SUBJECT_TOKENS_QR), name
    assert f"name: {name}" in updated["draft_markdown"]
    assert validate_skill_frontmatter(name, "d", name) == []
    # CONTROL 1: the OLD topic_key slug is exactly the junk name, and is not what we produce.
    old_slug = _re.sub(r"[^a-z0-9]+", "-", "seed:trip-up").strip("-")[:64].rstrip("-")
    assert old_slug == "seed-trip-up"
    assert name != old_slug


def test_description_first_eight_tokens_slug_is_filler_fixture_sanity():
    """FIXTURE SANITY property (not a red-on-unfixed control): the model description's
    first-8-token slug carries NO subject word, which is why the ANSWER is the source."""
    desc_slug = "-".join(_re.sub(r"[^a-z0-9]+", " ", _QR_DESCRIPTION.lower()).split()[:8])
    assert desc_slug == "when-evaluating-the-potential-for-a-sense-of"
    assert not any(tok in desc_slug for tok in _SUBJECT_TOKENS_QR)


@pytest.mark.parametrize(
    "answer, expected_prefix, subject_tokens",
    [
        (_QR_ANSWER, "qr-code-sense-control-proving", _SUBJECT_TOKENS_QR),
        (_DELIVERED_ANSWER, "ai-editing-engine-app-almost", ("ai", "editing", "engine", "app", "delivered")),
        (_AUDIENCE_ANSWER, "audience-ai-editing-engine-app", ("audience", "authors", "editing", "app")),
    ],
)
def test_fallback_skill_name_seeded_slugs_real_answers(answer, expected_prefix, subject_tokens):
    record = {"short_sha": "", "topic_key": "seed:x", "qid": "q-11111111-2222-3333-4444-555555555555"}
    name = inquiry.fallback_skill_name(record, answer_text=answer)

    assert "seed" not in name
    assert name not in ("seed-trip-up", "seed-x")
    assert name.startswith(expected_prefix)
    assert any(tok in name for tok in subject_tokens)
    assert validate_skill_frontmatter(name, "", name) == []
    # without a qid the bare slug is returned (no suffix to derive)
    assert inquiry.fallback_skill_name({"short_sha": "", "topic_key": "seed:x"}, answer_text=answer) == expected_prefix


def test_seeded_name_ignores_model_name_even_when_valid_and_unrelated(monkeypatch):
    """AUTHORITATIVE: for a seeded record the model's drafted name (valid or not) is
    ignored in favour of the deterministic answer-slug."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _seeded_asked_record(store)

    updated = _answer_seeded(store, record, _QR_ANSWER, _draft_with("team-notes-draft"))

    assert updated["draft_name"].startswith("qr-code-sense-control-proving")
    assert updated["draft_name"] != "team-notes-draft"


def test_commit_skill_fallback_name_byte_identical_why_sha():
    """NEGATIVE CONTROL: the commit (short_sha) branch ignores answer/description/qid."""
    record = {"short_sha": "abc1234", "topic_key": "seed:anything", "qid": "q-zzz"}
    assert inquiry.fallback_skill_name(record, answer_text=_QR_ANSWER, description="filler") == "why-abc1234"
    assert inquiry.fallback_skill_name(record) == "why-abc1234"


def test_commit_record_round_trip_keeps_model_name_and_why_sha_fallback(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)  # short_sha == "abc1234"

    updated = _answer_seeded(store, record, "Because reasons.", _draft_with("deploy-runbook", "ok"))
    assert updated["draft_name"] == "deploy-runbook"  # model name still wins on the commit path

    store2 = _FakeStore()
    record2 = _asked_record(store2)
    updated2 = _answer_seeded(store2, record2, "Because reasons.", _draft_with("Not A Valid Name!", "ok"))
    assert updated2["draft_name"] == "why-abc1234"


def test_degenerate_answer_yields_last_resort_constant_valid():
    for degenerate in ("to the of a is", "!!! @@@ ###", "", "   "):
        bare = inquiry.fallback_skill_name({"short_sha": "", "topic_key": "seed:x"}, degenerate, "")
        assert bare == "developer-knowledge"
        assert validate_skill_frontmatter(bare, "", bare) == []
        with_qid = inquiry.fallback_skill_name(
            {"short_sha": "", "topic_key": "seed:x", "qid": "q-abc"}, degenerate, ""
        )
        assert with_qid.startswith("developer-knowledge-")
        assert "seed" not in with_qid
        assert validate_skill_frontmatter(with_qid, "", with_qid) == []


def test_non_sluggable_answer_and_description_yield_developer_knowledge():
    """W5: non-Latin answer AND non-Latin description -> the constant, never a seed id."""
    cjk_answer = "二维码让我更有掌控感"
    cjk_description = "二维码可以提供清晰的验证路径"
    name = inquiry.fallback_skill_name({"short_sha": "", "topic_key": "seed:trip-up"}, cjk_answer, cjk_description)
    assert name == "developer-knowledge"
    assert validate_skill_frontmatter(name, "", name) == []


def test_non_sluggable_answer_falls_back_to_description_slug_documented_choice():
    """W5, documented choice: when the ANSWER is non-sluggable but the description is
    sluggable, the description slug is used (secondary source) rather than the bare
    constant. It is the model's abstract text, so it is a last-but-one resort."""
    name = inquiry.fallback_skill_name(
        {"short_sha": "", "topic_key": "seed:trip-up"}, "二维码让我更有掌控感", _QR_DESCRIPTION
    )
    assert name.startswith("evaluating-potential-sense-control-assurance")
    assert "seed" not in name
    assert validate_skill_frontmatter(name, "", name) == []


def test_seeded_slug_uses_only_a_standard_stopword_list():
    """Guard against overfitting: no hand-picked abstract-filler words in the stopword set."""
    stopwords = inquiry._SKILL_NAME_STOPWORDS
    for filler in ("evaluating", "potential", "sense", "assurance", "control", "event", "code", "qr"):
        assert filler not in stopwords
    for standard in ("a", "an", "the", "is", "of", "to", "with", "there", "more", "this", "for"):
        assert standard in stopwords


def test_seeded_name_is_always_valid_and_capped_at_64():
    long_answer = " ".join(["supercalifragilisticexpialidocious" * 2] * 6)
    name = inquiry.fallback_skill_name({"short_sha": "", "topic_key": "seed:x", "qid": "q-abc"}, long_answer)
    assert len(name) <= 64
    assert not name.endswith("-")
    assert validate_skill_frontmatter(name, "", name) == []
    hostile = "../../etc/passwd; rm -rf / ```` \n\t --- name: x"
    hname = inquiry.fallback_skill_name({"short_sha": "", "topic_key": "seed:x", "qid": "q-abc"}, hostile)
    assert validate_skill_frontmatter(hname, "", hname) == []
    assert "/" not in hname and ".." not in hname


def test_draft_prompts_add_distinctive_name_clause():
    clause = "the `name` must never echo the question asked or any seed identifier"
    assert clause in skill_draft.DRAFT_SYSTEM_PROMPT
    assert clause in skill_draft.FRONTMATTER_SYSTEM_PROMPT
    # the clause is the SOLE carrier of "seed" / a `name` constraint: strip it and neither remains
    for prompt in (skill_draft.DRAFT_SYSTEM_PROMPT, skill_draft.FRONTMATTER_SYSTEM_PROMPT):
        legacy = prompt.replace(clause, "")
        assert clause not in legacy
        assert "seed" not in legacy.lower()


def test_w4_distinct_records_with_same_slug_get_distinct_skill_folders(monkeypatch, tmp_path):
    """W4 contract half (a): two DIFFERENT seeded records whose answers slug identically
    produce two DISTINCT folders -- no silent clobber of an approved skill."""
    from storage.fs_corpus_store import FsCorpusStore

    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    fs = FsCorpusStore(str(tmp_path))
    names = []
    for topic in ("seed:trip-up", "seed:other"):
        store = _FakeStore()  # one open question per store: the reply routes to the latest asked
        record = _seeded_asked_record(store, topic_key=topic)
        # same leading content tokens -> identical base slug, different tails
        answer = _QR_ANSWER if topic == "seed:trip-up" else _QR_ANSWER + " and later more detail"
        updated = _answer_seeded(store, record, answer, _draft_with("seed-trip-up"))
        names.append(updated["draft_name"])
        fs.write_skill("dev-a", updated["draft_name"], updated["draft_markdown"])
    assert names[0] != names[1]
    assert names[0].rsplit("-", 1)[0] == names[1].rsplit("-", 1)[0]  # same base slug, distinct suffix
    assert len(fs.list_skills("dev-a")) == 2


def test_w4_same_record_reapproved_overwrites_its_own_folder(tmp_path):
    """W4 contract half (b): the SAME record (same qid) re-approved resolves to the same
    name -- update in place, not a duplicate."""
    from storage.fs_corpus_store import FsCorpusStore

    fs = FsCorpusStore(str(tmp_path))
    record = inquiry.build_question_record("dev-a", "", "", "", now=_NOW, topic_key="seed:trip-up")
    n1 = inquiry.fallback_skill_name(record, _QR_ANSWER, _QR_DESCRIPTION)
    n2 = inquiry.fallback_skill_name(dict(record), _QR_ANSWER, "a different description")
    assert n1 == n2
    fs.write_skill("dev-a", n1, "v1")
    fs.write_skill("dev-a", n2, "v2")
    assert fs.list_skills("dev-a") == [n1]
    assert fs.read_skill("dev-a", n1) == "v2"
