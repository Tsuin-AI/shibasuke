"""Tests for twin.discord_bots — mention handling, embed building, and
token resolution (TWN-03, D-05) plus the FastAPI startup wiring (02-03 Task
2). All tests are fully offline: fake message/client objects, no real
Discord gateway connection, no live token required.
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import pytest

from twin import discord_bots

# main.py loads the real base model + demo-dev adapter at import time (a
# pre-existing, Phase-1-inherited pattern this plan doesn't change). That's a
# genuine, non-mocked import — not something to fake in a fast/portable unit
# suite, and it depends on a machine-specific local checkpoint path. Try the
# import once; if the local model/checkpoint isn't available on this
# machine, skip the startup-wiring tests below instead of failing the whole
# suite (they're exercising main.py's own object, not twin.discord_bots,
# which is already fully covered above without needing this import at all).
try:
    import main as _main_module

    _MAIN_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - environment-dependent
    _main_module = None
    _MAIN_IMPORT_ERROR = _e


class _FakeUser:
    """Stand-in for discord.ClientUser / discord.Member — equality by id,
    matching how `client.user in message.mentions` actually compares."""

    def __init__(self, id_: int):
        self.id = id_

    def __eq__(self, other):
        return isinstance(other, _FakeUser) and other.id == self.id

    def __hash__(self):
        return hash(self.id)


def _make_message(content: str, mentions: list, author_bot: bool = False):
    return SimpleNamespace(
        content=content,
        mentions=mentions,
        author=SimpleNamespace(bot=author_bot),
        reply=AsyncMock(),
    )


def _build_bot_with_fake_user(dev_id: str, on_question, user_id: int = 111):
    """build_bot(...) then wire client.user via the same internal slot
    discord.py itself populates on READY — no real gateway connection."""
    bot_user = _FakeUser(user_id)
    client = discord_bots.build_bot(dev_id, on_question)
    client._connection.user = bot_user
    return client, bot_user


# --- on_message: mention detection + question extraction -------------------------


def test_on_message_ignores_message_without_a_mention():
    on_question = AsyncMock()
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)

    message = _make_message("hello there, no mention here", mentions=[])
    asyncio.run(client.on_message(message))

    on_question.assert_not_called()
    message.reply.assert_not_called()


def test_on_message_ignores_messages_from_other_bots():
    on_question = AsyncMock()
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)

    message = _make_message(f"<@{bot_user.id}> hi", mentions=[bot_user], author_bot=True)
    asyncio.run(client.on_message(message))

    on_question.assert_not_called()
    message.reply.assert_not_called()






def test_on_message_replies_with_plain_answer_text_not_an_embed():
    hits = [
        {"source_id": "profile.md", "snippet": "x", "score": 3},
        {"source_id": "skill:deploy-runbook", "snippet": "y", "score": 2},
    ]
    on_question = AsyncMock(return_value=("The grounded answer.", "🟢", "Confident", hits))
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)

    message = _make_message(f"<@{bot_user.id}> question", mentions=[bot_user])
    asyncio.run(client.on_message(message))

    message.reply.assert_awaited_once()
    args, kwargs = message.reply.await_args
    assert args[0] == "The grounded answer."  # plain text, the answer itself
    assert "embed" not in kwargs  # no Confidence/Sources embed box
    assert kwargs["mention_author"] is False


def test_on_message_hedge_reply_is_plain_text():
    on_question = AsyncMock(return_value=("I don't have enough from demo-dev on this yet.", "—", "Don't know yet", []))
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)

    message = _make_message(f"<@{bot_user.id}> obscure question", mentions=[bot_user])
    asyncio.run(client.on_message(message))

    args, kwargs = message.reply.await_args
    assert args[0] == "I don't have enough from demo-dev on this yet."
    assert "embed" not in kwargs


def test_on_message_caps_question_length():
    on_question = AsyncMock(return_value=("ans", "🔴", "Tentative", []))
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)

    huge_question = "a" * 5000
    message = _make_message(f"<@{bot_user.id}> {huge_question}", mentions=[bot_user])
    asyncio.run(client.on_message(message))

    _, kwargs = on_question.await_args
    passed_question = on_question.await_args[0][1]
    assert len(passed_question) <= discord_bots._QUESTION_MAX_CHARS


# --- token resolution (V6 — env-only secrets, never leaked) -----------------------


def test_token_env_var_naming_convention():
    assert discord_bots.token_env_var("demo-dev") == "TWIN_DISCORD_TOKEN_DEMO_DEV"
    assert discord_bots.token_env_var("alice") == "TWIN_DISCORD_TOKEN_ALICE"


def test_resolve_token_missing_raises_runtimeerror_naming_the_var(monkeypatch):
    monkeypatch.delenv("TWIN_DISCORD_TOKEN_DEMO_DEV", raising=False)

    with pytest.raises(RuntimeError) as exc:
        discord_bots.resolve_token("demo-dev")

    assert "TWIN_DISCORD_TOKEN_DEMO_DEV" in str(exc.value)


def test_resolve_token_error_message_never_contains_a_token_value(monkeypatch):
    monkeypatch.delenv("TWIN_DISCORD_TOKEN_DEMO_DEV", raising=False)
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_OTHER_DEV", "should-never-appear-in-any-error")

    with pytest.raises(RuntimeError) as exc:
        discord_bots.resolve_token("demo-dev")

    assert "should-never-appear-in-any-error" not in str(exc.value)


def test_resolve_token_present_returns_the_value(monkeypatch):
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_DEMO_DEV", "a-fake-test-token")

    assert discord_bots.resolve_token("demo-dev") == "a-fake-test-token"


def test_discover_tokens_finds_only_twin_discord_token_prefixed_vars(monkeypatch):
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_DEMO_DEV", "tok-a")
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_ALICE", "tok-b")
    monkeypatch.setenv("TWIN_ADAPTER_PATH_DEMO_DEV", "/some/path")  # must NOT be picked up
    monkeypatch.setenv("UNRELATED_VAR", "ignore-me")

    tokens = discord_bots.discover_tokens()

    assert tokens == {"demo-dev": "tok-a", "alice": "tok-b"}


def test_discover_tokens_empty_when_no_token_vars_set(monkeypatch):
    for key in list(os.environ):
        if key.startswith("TWIN_DISCORD_TOKEN_"):
            monkeypatch.delenv(key, raising=False)

    assert discord_bots.discover_tokens() == {}


# --- run_all_bots: never the blocking client.run() ---------------------------------


def test_run_all_bots_starts_each_client_concurrently(monkeypatch):
    started = []

    class _FakeClient:
        def __init__(self, dev_id):
            self.dev_id = dev_id

        async def start(self, token):
            started.append((self.dev_id, token))

    fake_clients = {}

    def _fake_build_bot(dev_id, on_question, on_feedback=None, owner_id=None, on_train=None, on_style=None):
        client = _FakeClient(dev_id)
        fake_clients[dev_id] = client
        return client

    monkeypatch.setattr(discord_bots, "build_bot", _fake_build_bot)

    asyncio.run(discord_bots.run_all_bots({"demo-dev": "tok-a", "alice": "tok-b"}, AsyncMock()))

    assert sorted(started) == [("alice", "tok-b"), ("demo-dev", "tok-a")]


# --- main.py startup hook wiring (02-03 Task 2) -------------------------------------
#
# main.py has exactly one @app.on_event("startup") handler; source-level
# wiring (both `on_event("startup")` and `create_task(run_all_bots` present)
# is grep-gated by this plan's own acceptance criteria — see the plan's
# verify command. The behavioral tests below additionally exercise the real
# handler object when the local model/checkpoint is available on this
# machine (skipped, not failed, elsewhere — see the import guard above).

_needs_main = pytest.mark.skipif(
    _main_module is None,
    reason=f"main.py could not be imported in this environment: {_MAIN_IMPORT_ERROR!r}",
)


@_needs_main
def test_startup_hook_launches_bots_only_for_dev_ids_with_tokens_set(monkeypatch):
    for key in list(os.environ):
        if key.startswith("TWIN_DISCORD_TOKEN_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_DEMO_DEV", "fake-test-token")

    calls = []

    async def _fake_run_all_bots(tokens, on_question, on_feedback=None, on_train=None, on_style=None):
        calls.append((tokens, on_question))

    monkeypatch.setattr(_main_module, "run_all_bots", _fake_run_all_bots)
    monkeypatch.setattr(_main_module, "_twin_bots_launched", False)

    async def _drive():
        await _main_module._launch_twin_bots()
        await asyncio.sleep(0)  # let the scheduled create_task actually run

    asyncio.run(_drive())

    assert len(calls) == 1
    tokens, on_question = calls[0]
    assert tokens == {"demo-dev": "fake-test-token"}
    assert on_question is _main_module.handle_question


@_needs_main
def test_startup_hook_noops_with_zero_token_env_vars(monkeypatch):
    for key in list(os.environ):
        if key.startswith("TWIN_DISCORD_TOKEN_"):
            monkeypatch.delenv(key, raising=False)

    calls = []

    async def _fake_run_all_bots(tokens, on_question, on_feedback=None, on_train=None, on_style=None):
        calls.append((tokens, on_question))

    monkeypatch.setattr(_main_module, "run_all_bots", _fake_run_all_bots)
    monkeypatch.setattr(_main_module, "_twin_bots_launched", False)

    asyncio.run(_main_module._launch_twin_bots())  # must not raise

    assert calls == []


@_needs_main
def test_startup_hook_guards_against_double_launch(monkeypatch):
    monkeypatch.setenv("TWIN_DISCORD_TOKEN_DEMO_DEV", "fake-test-token")

    calls = []

    async def _fake_run_all_bots(tokens, on_question, on_feedback=None, on_train=None, on_style=None):
        calls.append((tokens, on_question))

    monkeypatch.setattr(_main_module, "run_all_bots", _fake_run_all_bots)
    monkeypatch.setattr(_main_module, "_twin_bots_launched", False)

    async def _drive_twice():
        await _main_module._launch_twin_bots()
        await _main_module._launch_twin_bots()
        await asyncio.sleep(0)

    asyncio.run(_drive_twice())

    assert len(calls) == 1  # second call is a no-op (already launched)


@_needs_main
def test_main_has_exactly_one_startup_handler():
    assert _main_module.app.router.on_startup.count(_main_module._launch_twin_bots) == 1


def test_main_source_wires_startup_hook_to_create_task_run_all_bots():
    """Static grep-equivalent check, importable-independent of whether the
    live model/checkpoint is available on this machine (unlike the tests
    above, this one always runs)."""
    main_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")
    with open(main_path, "r", encoding="utf-8") as f:
        source = f.read()
    assert 'on_event("startup")' in source
    assert "create_task(run_all_bots" in source
    assert source.count('@app.on_event("startup")') == 1


# --- conversation feedback capture (reply-to-correct, owner-gated) -----------------
#
# The second Personal-Feedback source: the twinned developer replies to one of
# the twin's answers with a correction, and that (question -> twin answer ->
# correction) turn is captured as a training row. Gated to a configured owner.

from unittest.mock import Mock  # noqa: E402


def _build_capture_bot(dev_id, on_question, on_feedback, owner_id, user_id: int = 111):
    bot_user = _FakeUser(user_id)
    client = discord_bots.build_bot(dev_id, on_question, on_feedback=on_feedback, owner_id=owner_id)
    client._connection.user = bot_user
    return client, bot_user


def _q_message(content, mentions, author_id, reply_id):
    """A question message; its .reply(...) returns an object with a known id
    so we can later reference it in a correction reply."""
    return SimpleNamespace(
        content=content,
        mentions=mentions,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(return_value=SimpleNamespace(id=reply_id)),
        add_reaction=AsyncMock(),
    )


def _reply_message(content, author_id, ref_message_id, mentions=None):
    return SimpleNamespace(
        content=content,
        mentions=mentions or [],
        author=SimpleNamespace(bot=False, id=author_id),
        reference=SimpleNamespace(message_id=ref_message_id),
        reply=AsyncMock(),
        add_reaction=AsyncMock(),
    )


def test_owner_reply_to_a_twin_answer_captures_conversation_feedback():
    OWNER = 999
    on_question = AsyncMock(return_value=("Because of the refresh race.", "🟢", "Confident", []))
    on_feedback = Mock(return_value={"row_id": "r1"})
    client, bot_user = _build_capture_bot("demo-dev", on_question, on_feedback, owner_id=OWNER)

    # 1) owner asks -> bot answers; reply message id 555 is remembered
    q = _q_message(f"<@{bot_user.id}> why the auth refactor?", [bot_user], author_id=OWNER, reply_id=555)
    asyncio.run(client.on_message(q))
    on_feedback.assert_not_called()

    # 2) owner replies to msg 555 with a correction -> captured + confirmed
    r = _reply_message("No — it was to fix the refresh-token race.", author_id=OWNER, ref_message_id=555)
    asyncio.run(client.on_message(r))

    on_feedback.assert_called_once_with(
        "demo-dev",
        "why the auth refactor?",
        "Because of the refresh race.",
        "No — it was to fix the refresh-token race.",
        "555",
    )
    r.add_reaction.assert_awaited_once_with("✅")


def test_non_owner_reply_is_not_captured():
    OWNER = 999
    on_question = AsyncMock(return_value=("answer", "🟢", "Confident", []))
    on_feedback = Mock()
    client, bot_user = _build_capture_bot("demo-dev", on_question, on_feedback, owner_id=OWNER)

    q = _q_message(f"<@{bot_user.id}> q?", [bot_user], author_id=OWNER, reply_id=555)
    asyncio.run(client.on_message(q))
    # a teammate (NOT the owner) replies to the twin's answer
    r = _reply_message("actually it's X", author_id=222, ref_message_id=555)
    asyncio.run(client.on_message(r))

    on_feedback.assert_not_called()


def test_owner_reply_to_unknown_message_is_ignored():
    OWNER = 999
    on_feedback = Mock()
    client, bot_user = _build_capture_bot("demo-dev", AsyncMock(), on_feedback, owner_id=OWNER)

    r = _reply_message("some correction", author_id=OWNER, ref_message_id=777)  # 777 was never an answer
    asyncio.run(client.on_message(r))

    on_feedback.assert_not_called()


def test_capture_disabled_when_no_owner_configured():
    on_question = AsyncMock(return_value=("answer", "🟢", "Confident", []))
    on_feedback = Mock()
    client, bot_user = _build_capture_bot("demo-dev", on_question, on_feedback, owner_id=None)

    q = _q_message(f"<@{bot_user.id}> q?", [bot_user], author_id=123, reply_id=555)
    asyncio.run(client.on_message(q))
    r = _reply_message("correction", author_id=123, ref_message_id=555)
    asyncio.run(client.on_message(r))

    on_feedback.assert_not_called()


def test_owner_env_var_naming_convention():
    assert discord_bots.owner_env_var("demo-dev") == "TWIN_DISCORD_OWNER_DEMO_DEV"
    assert discord_bots.owner_env_var("alice") == "TWIN_DISCORD_OWNER_ALICE"


def test_resolve_owner_id_reads_env_or_none(monkeypatch):
    monkeypatch.delenv("TWIN_DISCORD_OWNER_DEMO_DEV", raising=False)
    assert discord_bots.resolve_owner_id("demo-dev") is None
    monkeypatch.setenv("TWIN_DISCORD_OWNER_DEMO_DEV", "424242")
    assert discord_bots.resolve_owner_id("demo-dev") == 424242
    monkeypatch.setenv("TWIN_DISCORD_OWNER_DEMO_DEV", "not-an-int")
    assert discord_bots.resolve_owner_id("demo-dev") is None


def test_remember_answer_evicts_oldest_beyond_bound():
    from collections import OrderedDict

    ctx: "OrderedDict[int, dict]" = OrderedDict()
    for i in range(discord_bots._ANSWER_CONTEXT_MAX + 5):
        discord_bots._remember_answer(ctx, i, f"q{i}", f"a{i}")

    assert len(ctx) == discord_bots._ANSWER_CONTEXT_MAX
    assert 0 not in ctx and 4 not in ctx  # oldest evicted
    assert (discord_bots._ANSWER_CONTEXT_MAX + 4) in ctx  # newest kept


def test_run_all_bots_passes_owner_and_feedback_to_build_bot(monkeypatch):
    monkeypatch.setenv("TWIN_DISCORD_OWNER_DEMO_DEV", "777")
    captured = {}

    class _FakeClient:
        def __init__(self, dev_id):
            self.dev_id = dev_id

        async def start(self, token):
            pass

    def _fake_build_bot(dev_id, on_question, on_feedback=None, owner_id=None, on_train=None, on_style=None):
        captured[dev_id] = {"on_feedback": on_feedback, "owner_id": owner_id}
        return _FakeClient(dev_id)

    monkeypatch.setattr(discord_bots, "build_bot", _fake_build_bot)
    fb = object()
    asyncio.run(discord_bots.run_all_bots({"demo-dev": "tok"}, AsyncMock(), fb))

    assert captured["demo-dev"]["owner_id"] == 777
    assert captured["demo-dev"]["on_feedback"] is fb


# --- auto-prune: a reply that is itself a question is not a correction -------------


def test_looks_like_question_flags_questions_and_empty_only():
    assert discord_bots.looks_like_question("What is our startup name?") is True
    assert discord_bots.looks_like_question("Actually the reason is X?   ") is True  # trailing ws
    assert discord_bots.looks_like_question("   ") is True  # empty-ish
    assert discord_bots.looks_like_question("") is True
    # genuine corrections are NOT flagged
    assert discord_bots.looks_like_question("No — it was the refresh-token race.") is False
    assert discord_bots.looks_like_question("We are Tsuin.AI") is False




def test_owner_reply_that_is_a_real_correction_is_still_captured():
    OWNER = 999
    on_question = AsyncMock(return_value=("the twin answer", "🟢", "Confident", []))
    on_feedback = Mock(return_value={"row_id": "r1"})
    client, bot_user = _build_capture_bot("demo-dev", on_question, on_feedback, owner_id=OWNER)

    q = _q_message(f"<@{bot_user.id}> why?", [bot_user], author_id=OWNER, reply_id=555)
    asyncio.run(client.on_message(q))
    r = _reply_message("No — it was the refresh-token race.", author_id=OWNER, ref_message_id=555)
    asyncio.run(client.on_message(r))

    on_feedback.assert_called_once()
    r.add_reaction.assert_awaited_once_with("✅")


# --- role-mention handling + Discord length cap (regressions from live testing) ---




def test_on_message_ignores_role_mention_of_a_role_the_bot_lacks():
    on_question = AsyncMock(return_value=("x", "🟢", "y", []))
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)
    other_role = SimpleNamespace(id=99)  # a role the bot does NOT have
    message = SimpleNamespace(
        content="<@&99> hey team",
        mentions=[],
        role_mentions=[other_role],
        guild=SimpleNamespace(me=SimpleNamespace(roles=[SimpleNamespace(id=42)])),
        author=SimpleNamespace(bot=False, id=7),
        reference=None,
        reply=AsyncMock(),
    )
    asyncio.run(client.on_message(message))
    on_question.assert_not_called()


def test_on_message_truncates_over_long_answer_to_discord_limit():
    on_question = AsyncMock(return_value=("A" * 3000, "🟢", "Confident", []))
    client, bot_user = _build_bot_with_fake_user("demo-dev", on_question)
    message = _make_message(f"<@{bot_user.id}> long please", mentions=[bot_user])
    asyncio.run(client.on_message(message))
    args, _ = message.reply.await_args
    assert len(args[0]) <= discord_bots._DISCORD_MAX_MESSAGE_CHARS
    assert args[0].endswith("…")


# --- acknowledgment filter (a pleasantry reply is not a correction) ---------------


def test_looks_like_acknowledgment_flags_pleasantries_only():
    for ack in ["ok", "Ok, no worries!", "thanks 🙏", "got it", "makes sense",
                "sure", "no problem", "yep", "cool cool", "np"]:
        assert discord_bots.looks_like_acknowledgment(ack) is True, ack
    for real in ["We are Tsuin.AI", "No — it was the refresh-token race",
                 "It means Twin in Japanese", "Tsuin means twin"]:
        assert discord_bots.looks_like_acknowledgment(real) is False, real


def test_owner_acknowledgment_reply_is_ignored_not_captured_or_answered():
    OWNER = 999
    on_question = AsyncMock(return_value=("some answer", "🟢", "Confident", []))
    on_feedback = Mock()
    client, bot_user = _build_capture_bot("demo-dev", on_question, on_feedback, owner_id=OWNER)

    q = _q_message(f"<@{bot_user.id}> anything", [bot_user], author_id=OWNER, reply_id=555)
    asyncio.run(client.on_message(q))
    on_question.reset_mock()

    # owner replies to the twin's answer with a pleasantry, not a correction
    r = _reply_message("Ok, no worries!", author_id=OWNER, ref_message_id=555)
    asyncio.run(client.on_message(r))

    on_feedback.assert_not_called()   # not captured
    on_question.assert_not_called()   # not answered either — just closed quietly
    r.reply.assert_not_awaited()
    r.add_reaction.assert_not_awaited()


# --- /train command (owner-gated manual training trigger) --------------------------


def _train_message(content, author_id):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock()),
    )


def test_owner_slash_train_triggers_on_train():
    OWNER = 999
    on_question = AsyncMock(return_value=("a", "🟢", "c", []))
    on_train = AsyncMock()
    bot_user = _FakeUser(111)
    client = discord_bots.build_bot("demo-dev", on_question, on_feedback=None, owner_id=OWNER, on_train=on_train)
    client._connection.user = bot_user

    msg = _train_message("/train", author_id=OWNER)

    async def _drive():
        await client.on_message(msg)
        await asyncio.sleep(0)  # let the create_task'd on_train run

    asyncio.run(_drive())

    on_train.assert_called_once()
    assert on_train.call_args.args[0] == "demo-dev"  # dev_id threaded
    on_question.assert_not_called()  # /train is a command, never answered as a question


def test_non_owner_slash_train_is_ignored():
    OWNER = 999
    on_train = AsyncMock()
    bot_user = _FakeUser(111)
    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_train=on_train)
    client._connection.user = bot_user

    msg = _train_message("/train", author_id=222)  # not the owner
    asyncio.run(client.on_message(msg))

    on_train.assert_not_called()


def test_slash_train_ignored_when_no_on_train_wired():
    OWNER = 999
    on_question = AsyncMock(return_value=("a", "🟢", "c", []))
    bot_user = _FakeUser(111)
    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_train=None)
    client._connection.user = bot_user

    msg = _train_message("/train", author_id=OWNER)
    asyncio.run(client.on_message(msg))  # must not raise


# --- _resolve_notifier: thread-first lifecycle notifier for /train + /ama ----------
#
# Quick task 260902-d5i (coordinator addition): /train and /ama both post
# their whole start->progress->done lifecycle into a Discord thread on the
# invoking message when possible, so it doesn't clutter the channel, and
# fall back to the plain channel (today's behaviour) on any of: no thread
# permission, a DM channel, or a later thread-send failure. All offline.


def _thread_capable_message(content, author_id, thread_send=None, create_thread=None, is_dm=False):
    thread_send = thread_send if thread_send is not None else AsyncMock(return_value=SimpleNamespace(id=7001))
    fake_thread = SimpleNamespace(send=thread_send)
    create_thread = create_thread if create_thread is not None else AsyncMock(return_value=fake_thread)
    channel_type = discord.ChannelType.private if is_dm else discord.ChannelType.text
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=8001)), type=channel_type),
        create_thread=create_thread,
    ), fake_thread, create_thread


def test_resolve_notifier_happy_path_posts_into_the_created_thread():
    thread_send = AsyncMock(return_value=SimpleNamespace(id=7001))
    msg, fake_thread, create_thread = _thread_capable_message("/train", 999, thread_send=thread_send)

    async def _drive():
        notify = await discord_bots._resolve_notifier(msg, "demo-dev", "train")
        return await notify("hello")

    sent = asyncio.run(_drive())

    create_thread.assert_awaited_once()
    thread_send.assert_awaited_once_with("hello")
    msg.channel.send.assert_not_called()  # never touched the channel — the thread took it
    assert sent.id == 7001


def test_resolve_notifier_falls_back_to_channel_on_forbidden():
    forbidden = discord.ClientException("Missing Permissions")  # generic stand-in for discord.Forbidden;
    # this module's own convention is a broad `except Exception`, so any thread-creation
    # failure (Forbidden included) is handled identically without needing to construct
    # the real discord.Forbidden(response, message) object.
    create_thread = AsyncMock(side_effect=forbidden)
    msg, fake_thread, _ = _thread_capable_message("/train", 999, create_thread=create_thread)

    async def _drive():
        notify = await discord_bots._resolve_notifier(msg, "demo-dev", "train")
        return await notify("hello")

    sent = asyncio.run(_drive())

    create_thread.assert_awaited_once()
    fake_thread.send.assert_not_called()
    msg.channel.send.assert_awaited_once_with("hello")
    assert sent.id == 8001


def test_resolve_notifier_never_attempts_thread_creation_in_a_dm():
    msg, fake_thread, create_thread = _thread_capable_message("/train", 999, is_dm=True)

    async def _drive():
        notify = await discord_bots._resolve_notifier(msg, "demo-dev", "train")
        return await notify("hello")

    sent = asyncio.run(_drive())

    create_thread.assert_not_called()  # DMs can't have threads — never even try
    fake_thread.send.assert_not_called()
    msg.channel.send.assert_awaited_once_with("hello")
    assert sent.id == 8001


def test_resolve_notifier_falls_back_to_channel_when_thread_send_fails_later():
    thread_send = AsyncMock(side_effect=RuntimeError("thread archived"))
    msg, fake_thread, create_thread = _thread_capable_message("/train", 999, thread_send=thread_send)

    async def _drive():
        notify = await discord_bots._resolve_notifier(msg, "demo-dev", "train")
        return await notify("hello")

    sent = asyncio.run(_drive())

    create_thread.assert_awaited_once()  # thread creation succeeded
    thread_send.assert_awaited_once_with("hello")  # tried the thread first
    msg.channel.send.assert_awaited_once_with("hello")  # then fell back
    assert sent.id == 8001


def test_owner_slash_train_posts_lifecycle_into_a_thread_when_available():
    OWNER = 999
    on_question = AsyncMock(return_value=("a", "🟢", "c", []))
    thread_send = AsyncMock(return_value=SimpleNamespace(id=7001))
    msg, fake_thread, create_thread = _thread_capable_message("/train", OWNER, thread_send=thread_send)
    bot_user = _FakeUser(111)

    captured_notify = {}

    async def on_train(dev_id, notify):
        captured_notify["notify"] = notify
        await notify("🔧 Training started")

    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_train=on_train)
    client._connection.user = bot_user

    async def _drive():
        await client.on_message(msg)
        await asyncio.sleep(0)  # let the create_task'd on_train run

    asyncio.run(_drive())

    create_thread.assert_awaited_once()
    thread_send.assert_awaited_once_with("🔧 Training started")
    msg.channel.send.assert_not_called()


# --- /serving command (D-21/CL-04, owner-gated ledger visibility, plan 07-07) ------
# Mirrors test_ama.py's /ama dispatch idiom exactly: SimpleNamespace fakes, an
# injected async handler, asyncio.run(client.on_message(msg)). `on_serving` is
# the seam; left None, the bot falls back to routers.training._serving_ledger
# in-process -- the SAME computation the Settings UI's GET /training/serving/
# {dev_id} calls -- so the two surfaces can never disagree.


def _serving_message(content, author_id):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock()),
    )


_PASS_SERVING_LEDGER = {
    "dev_id": "demo-dev",
    "serving": {
        "version": 3, "path": "/adapters/demo-dev/v3", "path_exists": True,
        "adapter_sha256": "deadbeef", "triad_verdict": "PASS",
        "legs": {"behavior": "PASS", "voice": "PASS", "thinking": "PASS"},
        "n_train": 64, "corpus_sha256": "abc123def456", "realised_heldout": 64,
        "promoted_at": "2026-09-28T00:00:00Z",
        "record": "/adapters/demo-dev/v3/tt-triad-record.json", "record_status": "LOADED",
    },
    "versions": [
        {"version": 3, "promoted": True, "triad_verdict": "PASS", "blocking_legs": [], "is_serving": True},
    ],
    "why_null": None,
}


def test_owner_bare_serving_dispatches_and_replies_via_injected_handler():
    OWNER = 999
    on_question = AsyncMock()
    on_serving = AsyncMock(return_value=_PASS_SERVING_LEDGER)
    client = discord_bots.build_bot("demo-dev", on_question, owner_id=OWNER, on_serving=on_serving)

    msg = _serving_message("/serving", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    on_serving.assert_awaited_once_with("demo-dev")
    on_question.assert_not_called()  # /serving is a command, never answered as a question
    msg.channel.send.assert_awaited_once_with(discord_bots._serving_reply_text(_PASS_SERVING_LEDGER))


def test_non_owner_serving_is_ignored():
    OWNER = 999
    on_serving = AsyncMock()
    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_serving=on_serving)

    msg = _serving_message("/serving", author_id=222)  # not the owner
    asyncio.run(client.on_message(msg))

    on_serving.assert_not_called()  # owner-gated exactly like /ama and /train


def test_serving_falls_back_to_the_default_in_process_handler_when_none(monkeypatch):
    """The bot and the Settings UI must read the SAME endpoint -- the default
    reads routers.training._serving_ledger in-process with a fresh store,
    mirroring on_train's direct wiring to routers.training.run_manual_training."""
    import routers.training as training_router
    import storage.provider as storage_provider

    calls = []

    def fake_ledger(store, dev_id):
        calls.append((store, dev_id))
        return _PASS_SERVING_LEDGER

    monkeypatch.setattr(training_router, "_serving_ledger", fake_ledger)
    monkeypatch.setattr(storage_provider, "get_store", lambda: "the-store")

    OWNER = 999
    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_serving=None)

    msg = _serving_message("/serving", author_id=OWNER)
    asyncio.run(client.on_message(msg))

    assert calls == [("the-store", "demo-dev")]
    msg.channel.send.assert_awaited_once_with(discord_bots._serving_reply_text(_PASS_SERVING_LEDGER))


def test_serving_default_handler_failure_is_swallowed_and_never_kills_the_bot(monkeypatch):
    import routers.training as training_router

    def boom(store, dev_id):
        raise RuntimeError("backend unreachable")

    monkeypatch.setattr(training_router, "_serving_ledger", boom)

    OWNER = 999
    client = discord_bots.build_bot("demo-dev", AsyncMock(), owner_id=OWNER, on_serving=None)

    msg = _serving_message("/serving", author_id=OWNER)
    asyncio.run(client.on_message(msg))  # must not raise

    msg.channel.send.assert_not_called()


# --- _serving_reply_text (unit) -----------------------------------------------------


def test_serving_reply_text_pass_ledger_names_version_verdict_legs_and_n_train():
    from twin import notify as _notify

    text = discord_bots._serving_reply_text(_PASS_SERVING_LEDGER)

    assert "v3" in text
    assert "PASS" in text
    assert "behavior" in text and "voice" in text and "thinking" in text
    assert "64" in text  # n_train
    assert len(text) <= _notify._DISCORD_DM_MAX_CHARS


def test_serving_reply_text_nothing_serving_uses_why_null_not_an_empty_string():
    ledger = {"dev_id": "demo-dev", "serving": None, "versions": [],
             "why_null": "No adapter has been activated for dev_id='demo-dev' yet."}

    text = discord_bots._serving_reply_text(ledger)

    assert text == ledger["why_null"]


def test_serving_reply_text_blocked_version_names_it_and_its_blocking_legs():
    ledger = {
        "dev_id": "demo-dev", "serving": None, "why_null": "nothing is serving",
        "versions": [
            {"version": 2, "promoted": False, "triad_verdict": "FAIL",
             "blocking_legs": ["voice"], "is_serving": False},
        ],
    }

    text = discord_bots._serving_reply_text(ledger)

    assert "v2" in text
    assert "voice" in text


def test_serving_reply_text_non_loaded_record_status_appears():
    ledger = {
        "dev_id": "demo-dev",
        "serving": {**_PASS_SERVING_LEDGER["serving"], "record_status": "ABSENT"},
        "versions": _PASS_SERVING_LEDGER["versions"],
        "why_null": None,
    }

    text = discord_bots._serving_reply_text(ledger)

    assert "ABSENT" in text


def test_serving_reply_text_caps_at_discord_dm_max_chars_for_a_20_version_ledger():
    from twin import notify as _notify

    versions = [
        {"version": i, "promoted": False, "triad_verdict": "FAIL",
         "blocking_legs": ["voice", "thinking"], "is_serving": False}
        for i in range(1, 21)
    ]
    ledger = {"dev_id": "demo-dev", "serving": None,
             "why_null": "nothing is serving " * 10, "versions": versions}

    text = discord_bots._serving_reply_text(ledger)

    assert len(text) <= _notify._DISCORD_DM_MAX_CHARS


def test_serving_reply_text_reads_the_cap_from_twin_notify_not_a_local_redeclaration(monkeypatch):
    """Only possible if the cap is read through twin.notify at call time,
    never redeclared as a local constant in discord_bots.py."""
    from twin import notify as _notify

    monkeypatch.setattr(_notify, "_DISCORD_DM_MAX_CHARS", 40)

    text = discord_bots._serving_reply_text(_PASS_SERVING_LEDGER)

    assert len(text) <= 40
