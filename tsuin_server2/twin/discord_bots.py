"""Per-developer Discord bots — mention handling + rich embed reply (TWN-03, D-05).

D-03: one Discord bot per developer. Each bot @-mention → that developer's
twin, answered by twin.harness.handle_question and rendered as a rich embed
carrying the answer, the coarse confidence badge, and claim-level Sources.
All N bots share the single process-wide TwinAdapterServer (main.py's
startup hook launches them as background asyncio tasks — see 02-03's Task 2
— never a second model load).

Security (V6 / T-02-08): bot tokens are read from environment variables
only (TWIN_DISCORD_TOKEN_{DEV_ID}), never hardcoded, never logged, and never
included in any exception message. A missing token env var fails fast with
a RuntimeError naming the *variable*, not the value.

Security (V5 / T-02-10): the raw Discord mention markup is stripped and the
extracted question is length-capped before being handed to on_question —
Discord already caps message content at 2000 chars, but this module
re-validates rather than trusting that ceiling blindly.

Pitfall 5 (RESEARCH): `intents.message_content = True` is necessary but not
sufficient — each bot application must ALSO have the privileged "Message
Content Intent" toggled on in the Discord Developer Portal (Bot settings),
or message.content arrives empty for every message.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections import OrderedDict

import discord

from capture.config import get_inquiry_delivery_mode
# Bound into this module's namespace (same reason complete_alias binds it) so
# tests monkeypatch discord_bots.write_chat_statement. twin.chat_memory
# imports nothing from twin at module scope, so no import cycle.
from twin.chat_memory import write_chat_statement

# Discord already caps messages at 2000 chars; re-validate before use so a
# question reaching on_question via any future surface is bounded too.
_QUESTION_MAX_CHARS = 2000
# Discord's hard limit on a single message body — a plain-text answer longer
# than this raises HTTPException, so truncate before replying.
_DISCORD_MAX_MESSAGE_CHARS = 2000

_TOKEN_ENV_PREFIX = "TWIN_DISCORD_TOKEN_"
_OWNER_ENV_PREFIX = "TWIN_DISCORD_OWNER_"
_CHANNEL_ENV_PREFIX = "TWIN_DISCORD_CHANNEL_"

# How many recent twin answers to remember per bot for reply-to-correct
# association — bounded so a long-running bot never grows unboundedly.
_ANSWER_CONTEXT_MAX = 200

# Per-dev runtime status of each configured bot: {dev_id: {connected, user,
# guilds}}. Populated by run_all_bots (initial not-connected) and build_bot's
# on_ready (connected). Contains NO token/secret — safe to serialize.
_BOT_STATUS: dict = {}


def get_bot_status() -> dict:
    """Snapshot of each configured bot's runtime status (safe to serialize;
    no token). {dev_id: {connected, user, guilds}}."""
    return {k: dict(v) for k, v in _BOT_STATUS.items()}


def owner_env_var(dev_id: str) -> str:
    """Env var naming the Discord user id of the AUTHORITATIVE developer for
    dev_id's twin — the only user whose corrections become training data."""
    return _OWNER_ENV_PREFIX + dev_id.upper().replace("-", "_")


def channel_env_var(dev_id: str) -> str:
    """Env var naming a per-dev override for the research-digest post_to_channel
    target -- name-only (never a channel ID), mirrors owner_env_var."""
    return _CHANNEL_ENV_PREFIX + dev_id.upper().replace("-", "_")


def resolve_channel_name(dev_id: str, channel_name: str = "general") -> str:
    """The SINGLE source of truth for dev_id's target channel NAME, read by
    BOTH the outbound post (`post_to_channel_with_id`) and the inbound
    channel check in `build_bot`'s on_message (quick task 260812-iv5).

    `TWIN_DISCORD_CHANNEL_{DEV_ID}` overrides `channel_name`; default
    "general" -- exactly the expression `post_to_channel` computed inline
    before this function existed.

    This is the single most likely place for a silent split-brain: if send
    and receive each resolved the channel name independently, posting into
    #general while listening on an env-overridden channel would look exactly
    like "the developer never answered" -- an unanswerable, silent failure.
    Both callers MUST go through this one function."""
    return os.environ.get(channel_env_var(dev_id)) or channel_name or "general"


def resolve_owner_id(dev_id: str) -> int | None:
    """Read dev_id's owner Discord user id from TWIN_DISCORD_OWNER_{DEV_ID}.

    Returns None when unset/invalid — in which case reply-to-correct capture is
    DISABLED for that bot (the twin still answers questions, but trains on
    nobody rather than risk learning a non-developer's opinion). Owner gating
    is the RLPF-integrity guard: only the twinned developer's Personal Feedback
    should shape the twin.
    """
    raw = os.environ.get(owner_env_var(dev_id))
    if not raw:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _remember_bounded(context: "OrderedDict[int, dict]", key: int, payload: dict) -> None:
    """Record `payload` under `key` in a bounded, insertion-ordered map,
    evicting the oldest entry once `_ANSWER_CONTEXT_MAX` is exceeded
    (in-memory, single-process MVP — mirrors the training router's in-memory
    job bookkeeping). Shared by both `answer_context` (twin answers eligible
    for reply-to-correct) and `ama_context` (pending questionnaire questions)
    — same eviction discipline, deliberately separate maps (see build_bot's
    docstring for why they must never merge)."""
    context[key] = payload
    while len(context) > _ANSWER_CONTEXT_MAX:
        context.popitem(last=False)


def _remember_answer(context: "OrderedDict[int, dict]", message_id: int, question: str, answer: str) -> None:
    """Record a twin answer keyed by the bot's reply message id. Delegates to
    `_remember_bounded` — kept as a thin, differently-shaped wrapper so
    existing call sites (and tests) don't need to change."""
    _remember_bounded(context, message_id, {"question": question, "answer": answer})


def looks_like_question(text: str) -> bool:
    """Auto-prune heuristic: a reply that is itself a question (or empty) is
    NOT a correction, so it must never be captured as Personal Feedback.

    Uses the deliberately low-false-positive rule "ends with '?'": a genuine
    correction ("No -- it was the refresh-token race") never ends with a
    question mark, while a stray follow-up question ("What's our startup
    name?") does. Kept simple and predictable rather than trying to classify
    intent — a missed non-'?' question is far less harmful than wrongly
    dropping a real correction.
    """
    t = (text or "").strip()
    return (not t) or t.endswith("?")


# Short acknowledgments / pleasantries that are NOT corrections: a reply like
# "ok, thanks" accepts the twin's answer rather than correcting it, so it
# teaches nothing and should not be captured. Matched conservatively (exact
# short phrase, or ≤4 words all drawn from the acknowledgment vocabulary) so a
# real short correction is never dropped.
_ACK_PHRASES = frozenset({
    "ok", "okay", "k", "kk", "kay", "oki", "okey", "ok cool", "ok thanks",
    "ok no worries", "oh ok", "ah ok", "ok got it",
    "thanks", "thank you", "thankyou", "thx", "ty", "tysm",
    "no worries", "no problem", "no prob", "np",
    "got it", "gotcha", "understood", "noted", "makes sense", "i see", "fair enough",
    "cool", "nice", "great", "awesome", "sweet", "perfect", "good", "good stuff",
    "sounds good", "sg", "sure", "alright", "all right", "right",
    "yes", "yep", "yeah", "yup", "ya", "no", "nope", "nah",
    "fine", "cheers", "lol", "haha", "lmao", "nvm", "never mind", "word", "bet",
})
_ACK_TOKENS = frozenset({
    "ok", "okay", "k", "kk", "kay", "oki", "okey", "thanks", "thank", "you",
    "thankyou", "thx", "ty", "tysm", "no", "worries", "problem", "prob", "np",
    "got", "it", "gotcha", "understood", "noted", "makes", "sense", "i", "see",
    "fair", "enough", "cool", "nice", "great", "awesome", "sweet", "perfect",
    "good", "stuff", "sounds", "sg", "sure", "alright", "all", "right", "oh", "ah",
    "yes", "yep", "yeah", "yup", "ya", "nope", "nah", "fine", "cheers", "lol",
    "haha", "lmao", "nvm", "never", "mind", "word", "bet",
})


def looks_like_acknowledgment(text: str) -> bool:
    """True if `text` is a short acknowledgment/pleasantry (e.g. "ok, thanks",
    "no worries", "got it") rather than a correction. Normalizes away
    punctuation/emoji, then matches either an exact known phrase or a very short
    (≤4-word) reply composed only of acknowledgment tokens. Conservative by
    design — a real short correction ("no, it was X") carries non-ack words and
    is NOT flagged."""
    norm = re.sub(r"[^a-z' ]", " ", (text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return False  # emptiness is handled by looks_like_question
    if norm in _ACK_PHRASES:
        return True
    words = norm.split()
    return len(words) <= 4 and all(w in _ACK_TOKENS for w in words)


def token_env_var(dev_id: str) -> str:
    """The env var name a developer's Discord bot token is read from."""
    return _TOKEN_ENV_PREFIX + dev_id.upper().replace("-", "_")


def resolve_token(dev_id: str) -> str:
    """Read dev_id's bot token from TWIN_DISCORD_TOKEN_{DEV_ID}.

    Fail-fast: raises RuntimeError naming the missing/empty env var — never
    a token value — so a misconfigured deploy breaks loudly at startup
    instead of the bot silently failing to log in (V6).
    """
    var = token_env_var(dev_id)
    token = os.environ.get(var)
    if not token:
        raise RuntimeError(
            f"discord_bots: missing Discord bot token for dev_id={dev_id!r}. "
            f"Set the {var} environment variable "
            "(Discord Developer Portal -> Applications -> Bot -> Reset Token; "
            "see tsuin_server2/.env.example)."
        )
    return token


def discover_tokens() -> dict[str, str]:
    """Scan the environment for TWIN_DISCORD_TOKEN_{DEV_ID} vars.

    Returns {dev_id: token} for every var found with a non-empty value.
    Mirrors main.py's `_discover_adapter_paths` env-scanning convention. An
    empty dict (no TWIN_DISCORD_TOKEN_* vars set at all) is a valid, expected
    outcome — the Discord surface is optional; the backend must still boot
    without it.
    """
    tokens: dict[str, str] = {}
    for key, val in os.environ.items():
        if key.startswith(_TOKEN_ENV_PREFIX) and val:
            dev_id = key[len(_TOKEN_ENV_PREFIX):].lower().replace("_", "-")
            tokens[dev_id] = val
    return tokens


def _strip_mention(content: str, user_id: int) -> str:
    """Remove this bot's own mention markup (<@id> or <@!id>) from content."""
    pattern = rf"<@!?{user_id}>"
    return re.sub(pattern, "", content or "").strip()


async def _resolve_notifier(message: "discord.Message", dev_id: str, cmd: str):
    """Resolve a notifier for a command's whole start -> progress -> done
    lifecycle (`/train`, `/ama`): a Discord THREAD on the invoking message
    when possible, so a multi-message run stays in one collapsible place
    instead of cluttering the channel, else the plain channel (today's
    behaviour). Resolved ONCE per invocation and reused for every
    subsequent notify in that lifecycle -- a run can never start in a
    thread and finish in the channel, except per-message send fallback
    (below), which is a deliberate, narrower degradation.

    Three failure modes, all falling back rather than dropping the message:
      1. The bot lacks "Create Public Threads" (discord.Forbidden) ->
         thread creation fails -> fall back to `channel.send` for every
         notify in this lifecycle.
      2. The invoking channel is a DM -> threads cannot be created there at
         all (discord.py forbids it) -> same channel fallback, no attempt.
      3. The thread exists but an individual send later fails (archived,
         rate-limited, etc.) -> that ONE notify falls back to the channel;
         later notifies still try the thread again.

    Returns an `async def notify(text) -> discord.Message | None` — the
    caller may use the returned message's id (e.g. /ama remembers it in
    `ama_context` for the reply-answer path).
    """
    channel = getattr(message, "channel", None)
    is_dm = getattr(channel, "type", None) == discord.ChannelType.private
    thread = None
    if not is_dm:
        try:
            thread = await message.create_thread(name=f"{cmd} · {dev_id}"[:100])
        except Exception as exc:  # discord.Forbidden or any other creation failure
            print(f"[{dev_id}] {cmd} thread creation failed, using channel instead: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            thread = None

    async def _notify(text: str):
        if thread is not None:
            try:
                return await thread.send(text)
            except Exception as exc:  # thread send failed after creation succeeded
                print(f"[{dev_id}] {cmd} thread send failed, falling back to channel: "
                      f"{type(exc).__name__}: {exc}", flush=True)
        try:
            return await channel.send(text)
        except Exception as exc:  # never let a notify failure kill the bot
            print(f"[{dev_id}] {cmd} notify failed: {type(exc).__name__}: {exc}", flush=True)
            return None

    return _notify


_SERVING_LEG_ORDER = ("behavior", "voice", "thinking")


def _serving_reply_text(ledger: dict) -> str:
    """D-21/CL-04: the short `/serving` reply, built from the SAME ledger
    shape `routers.training._serving_ledger` returns (dev_id/serving/
    versions/why_null) -- the bot and the Settings UI read the same
    computation, so they can never disagree about what is serving.

    Line order: serving version + verdict (or `why_null` when nothing is
    serving); the three leg states; `n_train` + the truncated corpus sha;
    any registered-but-not-promoted (blocked) versions with their blocking
    legs; `record_status` when it is not "LOADED". Capped at `twin.notify.
    _DISCORD_DM_MAX_CHARS`, imported (never redeclared) so a change to that
    cap applies here too -- imported LAZILY because `twin.notify` itself
    imports this module at its own top level (circular import)."""
    from twin import notify as _notify  # noqa: PLC0415 -- circular at module level

    serving = ledger.get("serving")
    lines: list[str] = []
    if not serving:
        lines.append(ledger.get("why_null") or "Nothing is serving.")
    else:
        lines.append(f"Serving: v{serving.get('version')} -- {serving.get('triad_verdict')}")
        legs = serving.get("legs") or {}
        for leg in _SERVING_LEG_ORDER:
            lines.append(f"{leg}: {legs.get(leg, 'UNKNOWN')}")
        corpus = serving.get("corpus_sha256")
        corpus_short = corpus[:12] if corpus else "unknown"
        lines.append(f"n_train={serving.get('n_train')} corpus={corpus_short}")

    blocked = [v for v in (ledger.get("versions") or []) if not v.get("promoted")]
    if blocked:
        parts = [f"v{v.get('version')} ({', '.join(v.get('blocking_legs') or []) or 'blocked'})"
                for v in blocked]
        lines.append("Blocked: " + "; ".join(parts))

    if serving and serving.get("record_status") != "LOADED":
        lines.append(f"record: {serving.get('record_status')}")

    text = "\n".join(lines)
    return text[:_notify._DISCORD_DM_MAX_CHARS]


def build_bot(dev_id: str, on_question, on_feedback=None, owner_id: int | None = None,
              on_train=None, on_style=None, on_owner_dm=None, on_ama=None,
              on_ama_answer=None, on_serving=None, on_row_review=None) -> "discord.Client":
    """Build one Discord Client for dev_id's twin.

    Three message paths in on_message (bots are always ignored):

    1. **Reply-to-correct (Personal Feedback capture, owner-gated).** When the
       AUTHORITATIVE developer (`owner_id`) *replies* to one of this twin's
       own answer messages with a correction, the (question -> twin answer ->
       correction) turn is captured as a training row via
       `on_feedback(dev_id, question, twin_answer, correction, source_ref)`
       and the message is reacted to (✅ ok / ⚠️ failed). Disabled unless BOTH
       `on_feedback` and `owner_id` are provided — no owner means train on
       nobody rather than risk learning a non-developer's opinion.

    2. **Question.** On an @-mention, strip the markup, cap length, await
       `on_question(dev_id, question) -> (answer, badge_emoji, badge_label,
       sources)`, reply with a rich embed, and remember the answer keyed by the
       reply's message id so a later owner reply can correct it.

    Also routes an owner-authored message from `owner_id` to `on_owner_dm`
    (default: `capture.inquiry.handle_owner_reply`, resolved lazily so this
    module never imports `capture.inquiry` at load time) -- the inquisitive
    twin's answer-to-question / draft-confirmation path (quick task
    260809-ajk). Checked BEFORE the `/train` command, AFTER style capture.
    Two admissible surfaces:

      - A private-channel (DM) message, detected POSITIVELY via
        `channel.type == discord.ChannelType.private` (never `guild is
        None` -- this module's own test doubles are `SimpleNamespace`s with
        no `guild` attribute at all, so an absence check would swallow every
        existing mention/reply-to-correct test). Always admissible; the
        handler is called with exactly two positional args, unchanged since
        260809-ajk.
      - A CHANNEL message (quick task 260812-iv5), admissible ONLY when
        `capture.config.get_inquiry_delivery_mode() == "channel"` and the
        channel's name matches `resolve_channel_name(dev_id)` -- the SAME
        resolver the outbound channel post (`post_to_channel_with_id`)
        uses, so send and receive can never split-brain onto different
        channels. The handler additionally receives
        `reply_to_message_id=` (from `message.reference.message_id`,
        stringified, or `None`) so a Discord reply can be correlated back
        to a question record.

    The owner gate (`message.author.id == owner_id`) is the ONLY admission
    to this whole branch and applies identically to both surfaces -- in a
    PUBLIC channel it is the sole thing preventing a third party from
    answering, declining, or confirming on the developer's behalf. A
    non-owner message in the target channel is never routed here, and is
    separately logged (naming dev_id and the author id, never the message
    content) so that decline is never silent.

    3. **`/ama` (owner-gated, quick task 260902-d5i).** A bare `/ama` or
       `/ama <anything>` starts/resumes the ALREADY-BUILT onboarding
       questionnaire (`routers/questionnaire.py`), owner-gated exactly like
       `/train`. `on_ama`/`on_ama_answer` default to `None` and resolve
       lazily to `capture.ama.handle_ama_command` /
       `capture.ama.handle_ama_answer` at call time -- the same idiom as
       `on_owner_dm` above -- specifically so `run_all_bots` and `main.py`
       need NO change: both new kwargs are backwards-compatible defaults.
       The developer answers by REPLYING to the bot's question message (not
       a DM -- DMs are already owned by `on_owner_dm` above, and `send_dm`
       races bot login, see the filed defect); that reply is bound via the
       same `reference.message_id` mechanism as reply-to-correct, but kept
       in its OWN bounded map (`ama_context`, not `answer_context`) because
       the two maps mean different things: `answer_context` holds twin
       answers eligible to become Personal Feedback, and a questionnaire
       question is never that. Both `/ama` blocks are checked BEFORE the
       owner-DM block (0.5 below) and always `return`, so a command/answer
       can never fall through and be mistaken for a commit-question answer
       by `capture.inquiry` or for a correction by reply-to-correct.

       On the name: "/ama" reads as "ask me anything", but the direction is
       INVERTED here -- the TWIN asks the DEVELOPER. That inversion is the
       feature (elicitation, not Q&A) -- do not "fix" it into a
       question-answering command.

    4. **`/serving` (owner-gated, D-21/CL-04, plan 07-07).** A bare
       `/serving` reports which adapter version is SERVING right now, its
       re-derived triad verdict, its three leg states, and any registered-
       but-not-promoted (blocked) versions -- the G1 defect from
       HANDOFF-2026-08-20 ("a stale/blocked adapter must be visible, not
       silent"). `on_serving` is injected exactly like `on_ama` (a test
       seam needing no Discord connection and no backend); left `None`, it
       falls back to reading `routers.training._serving_ledger` in-process
       with a fresh store, mirroring how `on_train` is wired directly to
       `routers.training.run_manual_training` in main.py -- the bot and the
       Settings UI therefore always read the exact same ledger computation,
       never two independent views that could disagree. Checked in the SAME
       owner-gated block as `/ama` (reusing the already-stripped `cmd`), and
       always `return`s so it never falls through to the question path.

    5. **`/list-rs`, `/prune-rs N...`, `/unprune-rs N...` (owner-gated, quick
       task 261019-inh).** See the developer's training rows as the trainer
       will learn them, prune the junk by number (soft: `skipped=True`, the
       row stays on disk), and undo it. `on_row_review` is the ONE injection
       seam for all three, called as `await on_row_review(dev_id, action,
       args)` with `action` in `{"list", "prune", "unprune"}` and `args` the
       raw argument string; left `None`, it resolves lazily to
       `capture.row_review.handle_row_review_command`, the same idiom as
       `on_ama`. Dispatched in block (A3), in the SAME owner gate as `/ama`,
       and always `return`s -- see the placement comment above block (A3).
    """
    intents = discord.Intents.default()
    intents.message_content = True  # privileged — also toggle in Dev Portal (Pitfall 5)
    client = discord.Client(intents=intents)

    # Per-bot, in-memory: {bot_answer_message_id: {"question", "answer"}}.
    answer_context: "OrderedDict[int, dict]" = OrderedDict()
    # Per-bot, in-memory: {bot_question_message_id: {"dimension", "question_id"}}
    # for the /ama questionnaire flow. Deliberately separate from
    # answer_context -- see the docstring above.
    ama_context: "OrderedDict[int, dict]" = OrderedDict()
    capture_enabled = on_feedback is not None and owner_id is not None

    @client.event
    async def on_ready():
        print(f"[{dev_id}] logged in as {client.user}"
              f"{' (feedback capture ON)' if capture_enabled else ' (feedback capture off — no owner set)'}", flush=True)
        try:
            _BOT_STATUS[dev_id] = {"connected": True, "user": str(client.user), "guilds": len(client.guilds)}
        except Exception:
            _BOT_STATUS[dev_id] = {"connected": True, "user": None, "guilds": 0}

    @client.event
    async def on_message(message: "discord.Message"):
        if message.author.bot:
            return

        # (0) Style capture (owner-gated + privacy-switched). EVERY message the
        #     twinned developer writes is a sample of their own voice, whether or
        #     not it was addressed to the twin, so this runs BEFORE the routing
        #     paths below and deliberately does NOT return — capture is passive
        #     side work that must never change what the bot answers. Slash
        #     commands and too-short/too-long text are filtered inside
        #     capture_style_message, which is also a no-op unless
        #     TWIN_STYLE_CAPTURE is explicitly enabled. Failures are swallowed:
        #     a capture bug must never kill the bot (same convention as (1)).
        if on_style is not None and owner_id is not None and message.author.id == owner_id:
            try:
                styled = message.content or ""
                if client.user is not None:
                    styled = _strip_mention(styled, client.user.id)
                styled = re.sub(r"<@&\d+>", "", styled).strip()
                on_style(dev_id, styled, str(message.id),
                         str(getattr(message.channel, "id", "")))
            except Exception as exc:  # never let a capture error kill the bot
                print(f"[{dev_id}] style capture failed: "
                      f"{type(exc).__name__}: {exc}", flush=True)

        # Did this message reply to one of THIS twin's own answer messages?
        # Hoisted here (before the owner-DM block) so blocks (A)/(B) below
        # can use ref_id too, without a second, later computation of the
        # same thing (the duplicate that used to sit just above (1) is
        # removed -- `ctx = answer_context.get(ref_id)` stays where it was).
        ref = getattr(message, "reference", None)
        ref_id = getattr(ref, "message_id", None) if ref is not None else None

        # (A) Owner command: "/ama" starts/resumes the onboarding
        #     questionnaire (quick task 260902-d5i). Owner-gated exactly like
        #     "/train". Checked BEFORE the owner-DM block so an "/ama" typed
        #     in a DM is never handed to capture.inquiry as an answer to a
        #     commit question. See build_bot's docstring point 3 for the
        #     "direction is inverted" note -- the twin asks the developer.
        if owner_id is not None and message.author.id == owner_id:
            cmd = message.content or ""
            if client.user is not None:
                cmd = _strip_mention(cmd, client.user.id)
            cmd = re.sub(r"<@&\d+>", "", cmd).strip()
            if cmd.lower() == "/ama" or cmd.lower().startswith("/ama "):
                try:
                    handler = on_ama
                    if handler is None:
                        from capture.ama import handle_ama_command as handler
                    result = await handler(dev_id)
                    # Post into a thread on this command message when possible, so
                    # the multi-question walk stays in one collapsible place
                    # instead of cluttering the channel (falls back to the plain
                    # channel in a DM, on missing thread permission, or on any
                    # other thread-creation failure -- see _resolve_notifier).
                    # Block (B) below reuses whichever channel the reply actually
                    # arrives in (the thread, if one was created), so it needs no
                    # separate thread-aware logic of its own.
                    notify = await _resolve_notifier(message, dev_id, "ama")
                    sent = await notify(result["text"])
                    if sent is not None and not result.get("done"):
                        _remember_bounded(ama_context, sent.id, {
                            "dimension": result["dimension"],
                            "question_id": result["question_id"],
                        })
                except Exception as exc:  # never let an /ama error kill the bot
                    print(f"[{dev_id}] /ama failed: {type(exc).__name__}: {exc}", flush=True)
                return  # never fall through to the question path, matched or not

            # (A2) Owner command: "/serving" (D-21/CL-04, plan 07-07) --
            #      which adapter version is serving, and did it pass? Placed
            #      beside "/ama" so the owner-gate check above is shared,
            #      never duplicated. `on_serving` is injected for tests; the
            #      default reads the SAME ledger computation the Settings UI's
            #      GET /training/serving/{dev_id} uses, in-process (mirrors
            #      on_train -> routers.training.run_manual_training).
            if cmd.lower() == "/serving" or cmd.lower().startswith("/serving "):
                try:
                    handler = on_serving
                    if handler is None:
                        async def handler(dev_id_: str):  # noqa: PLW0640 -- default seam
                            from routers.training import _serving_ledger  # noqa: PLC0415
                            from storage.provider import get_store  # noqa: PLC0415

                            return _serving_ledger(get_store(), dev_id_)
                    ledger = await handler(dev_id)
                    notify = await _resolve_notifier(message, dev_id, "serving")
                    await notify(_serving_reply_text(ledger))
                except Exception as exc:  # never let a /serving error kill the bot
                    print(f"[{dev_id}] /serving failed: {type(exc).__name__}: {exc}", flush=True)
                return  # never fall through to the question path, matched or not

            # (A3) Owner commands: "/list-rs", "/prune-rs N...", "/unprune-rs N..."
            #      (quick task 261019-inh). See and clean the training rows.
            #
            #      PLACEMENT IS LOAD-BEARING. These dispatch HERE, inside the
            #      owner gate opened above, BEFORE the owner-DM block (which
            #      would hand a "/prune-rs 2" to capture.inquiry as an answer)
            #      and BEFORE the correction-capture branch further down (which
            #      would hand a "/prune-rs 2" sent as a REPLY to a twin answer
            #      to on_feedback, where it would itself become a training row
            #      -- reproducing the exact defect this feature exists to
            #      clean up). Block (A) also sits before `ctx =
            #      answer_context.get(ref_id)`, so a reply-form command returns
            #      from here and never reaches on_feedback. Pinned by
            #      tests/test_row_review.py::
            #      test_prune_rs_as_reply_dispatches_as_command_not_feedback.
            #
            #      DELIBERATE NON-FIX (INH-OOS-01): `looks_like_question` (the
            #      narrow `endswith("?")` rule) is STILL what the correction-
            #      capture call site uses, and is NOT swapped for
            #      `capture.self_knowledge.reads_as_question` in this task, by
            #      user decision -- so any change in the next session's capture
            #      yield can be attributed to these commands alone.
            _rs_action = None
            for _name, _act in (("/list-rs", "list"), ("/show-rs", "show"), ("/prune-rs", "prune"), ("/unprune-rs", "unprune")):
                if cmd.lower() == _name or cmd.lower().startswith(_name + " "):
                    _rs_action = _act
                    _rs_args = cmd[len(_name):].strip()
                    break
            if _rs_action is not None:
                try:
                    handler = on_row_review
                    if handler is None:
                        from capture.row_review import handle_row_review_command as handler
                    result = await handler(dev_id, _rs_action, _rs_args)
                    notify = await _resolve_notifier(message, dev_id, "rows")
                    await notify(result["text"])
                except Exception as exc:  # never let a row-review error kill the bot
                    print(f"[{dev_id}] /{_rs_action}-rs failed: {type(exc).__name__}: {exc}", flush=True)
                return  # never fall through to the question path, matched or not

        # (B) Owner reply to a pending /ama question -- the answer path.
        #     Gated on an EXACT ama_context hit by ref_id, so it can never
        #     steal an ordinary DM or a reply-to-correct. `skip`
        #     (case-insensitive) advances without recording an answer.
        if owner_id is not None and message.author.id == owner_id and ref_id is not None:
            ama_ctx = ama_context.get(ref_id)
            if ama_ctx is not None:
                content = (message.content or "").strip()[:_QUESTION_MAX_CHARS]
                skipped = content.lower() == "skip"
                try:
                    handler = on_ama_answer
                    if handler is None:
                        from capture.ama import handle_ama_answer as handler
                    result = await handler(
                        dev_id, ama_ctx["dimension"], ama_ctx["question_id"],
                        None if skipped else content, skipped=skipped,
                    )
                    if result.get("busy"):
                        # The 503 guard raises BEFORE the router saves state --
                        # the answer genuinely was not recorded, so leave the
                        # pending ama_context entry in place: a re-reply to
                        # THIS SAME message must still work.
                        await message.channel.send(result["text"])
                        return
                    ama_context.pop(ref_id, None)
                    sent = await message.channel.send(result["text"])
                    if sent is not None and not result.get("done"):
                        _remember_bounded(ama_context, sent.id, {
                            "dimension": result["dimension"],
                            "question_id": result["question_id"],
                        })
                except Exception as exc:  # never let an /ama error kill the bot
                    print(f"[{dev_id}] /ama answer failed: {type(exc).__name__}: {exc}", flush=True)
                return  # never fall through to the question/reply-to-correct path

        # Inquisitive twin (quick task 260809-ajk, extended by quick task
        # 260812-iv5): route an owner-authored message through the
        # answer-to-question / draft-confirmation state machine. Two
        # admissible surfaces:
        #   1. A DM (private channel, positively detected -- never
        #      `guild is None`) -- the original 260809-ajk surface, always
        #      admissible regardless of the delivery-mode knob.
        #   2. A CHANNEL message, admissible ONLY when
        #      `get_inquiry_delivery_mode() == "channel"` AND the channel's
        #      name matches `resolve_channel_name(dev_id)` (the SAME
        #      resolver the outbound channel post uses -- see
        #      `resolve_channel_name`'s docstring for the split-brain this
        #      prevents).
        # Checked BEFORE the "/train" command below. Both surfaces call the
        # handler with the SAME two positional args (dev_id, text); the
        # channel surface additionally passes `reply_to_message_id=` so a
        # Discord reply can be correlated back to a question record -- the
        # DM surface never passes it, keeping the DM call byte-identical to
        # its pre-260812-iv5 two-positional-arg shape.
        # Set when the owner asked the twin something that the inquisitive
        # path declined to consume -- see the assignment below for why.
        twin_directed = False
        if owner_id is not None and message.author.id == owner_id:
            channel = getattr(message, "channel", None)
            channel_type = getattr(channel, "type", None)
            is_dm = channel_type == discord.ChannelType.private
            channel_mode_on = get_inquiry_delivery_mode() == "channel"
            is_target_channel = (
                not is_dm
                and channel_mode_on
                and (getattr(channel, "name", None) or "").lower()
                == resolve_channel_name(dev_id).lower()
            )
            if is_dm or is_target_channel:
                dm_content = message.content or ""
                if client.user is not None:
                    dm_content = _strip_mention(dm_content, client.user.id)
                dm_content = re.sub(r"<@&\d+>", "", dm_content).strip()

                # Fast-Weight Memory write (closes the Discord write gap:
                # this surface previously only ever READ fast memory via
                # twin.harness.handle_question, so a fact stated here was
                # never recallable). Runs on EVERY path through this branch,
                # including the `if consumed: return` below, and strictly
                # BEFORE any routing decision, so it cannot perturb
                # handle_owner_reply, the is_twin_directed_question freeflow
                # escape hatch (260813-k43), or the mention gate. The
                # question guard and the kill-switch live inside the shared
                # helper (twin/chat_memory.py); these three guards are
                # call-site-only, filtering noise that is specific to this
                # surface (slash commands, the inquiry state machine's
                # constant "yes"/"ok"/"thanks" confirmations).
                if dm_content and not dm_content.startswith("/") and not looks_like_acknowledgment(dm_content):
                    try:
                        write_chat_statement(dev_id, dm_content, source="discord")
                    except Exception as exc:  # never let a capture error kill the bot
                        print(f"[{dev_id}] fastweights chat write failed: "
                              f"{type(exc).__name__}", flush=True)

                try:
                    handler = on_owner_dm
                    if handler is None:
                        from capture.inquiry import handle_owner_reply as handler
                    if is_dm:
                        consumed = await handler(dev_id, dm_content)
                    else:
                        # ref_id was hoisted above (before blocks (A)/(B)); reuse it
                        # rather than re-deriving message.reference.message_id here,
                        # which would also shadow the hoisted `ref`.
                        reply_to_message_id = str(ref_id) if ref_id is not None else None
                        consumed = await handler(
                            dev_id, dm_content, reply_to_message_id=reply_to_message_id
                        )
                    if consumed:
                        return
                    # Not consumed. If it reads as a question aimed at the
                    # TWIN, treat it as directed at the twin even without an
                    # @-mention (quick task 260813-k43).
                    #
                    # Without this, the routing fix trades one silent failure
                    # for another: `handle_owner_reply` correctly declines to
                    # eat his question as an answer, and then the mention gate
                    # below (`if not mentioned and ctx is None: return`) drops
                    # it unanswered. The RLPF blurb explicitly invites him to
                    # ask; an invitation that goes nowhere is worse than not
                    # extending it.
                    #
                    # Narrow on purpose -- this is already inside the
                    # owner-authored, DM-or-the-twin's-own-configured-channel
                    # branch, so it cannot make the bot answer a teammate or
                    # chime into an unrelated channel.
                    #
                    # Quick task 261019-7ij: this MUST use the same predicate
                    # as `handle_owner_reply`'s consume guard
                    # (`reads_as_question`), not the narrow
                    # `is_twin_directed_question`. The consume guard now leaves
                    # "what is 1+1" unconsumed; if this site still demanded a
                    # message naming the twin, that message would fall to the
                    # `not mentioned and ctx is None and not twin_directed`
                    # return below and be dropped UNANSWERED. Keep the two
                    # sites together -- do not "simplify" them apart.
                    from capture.self_knowledge import reads_as_question

                    if reads_as_question(dm_content):
                        twin_directed = True
                except Exception as exc:  # never let a handling error kill the bot
                    print(f"[{dev_id}] owner DM handling failed: "
                          f"{type(exc).__name__}: {exc}", flush=True)

        # Repudiation guard (T-iv5-04): a non-owner message in the target
        # channel is NEVER routed to the inquisitive handler -- the owner
        # gate above already prevents that -- but that decline must not be
        # silent, because a misrouted/ignored answer is worse than a visible
        # error when the sprint is irreversible. Deliberately OUTSIDE the
        # owner-gated block above and does NOT return: the message must keep
        # falling through to the existing mention/answer paths exactly as it
        # does today. Message CONTENT is never logged, only dev_id and the
        # author id.
        if (
            owner_id is not None
            and message.author.id != owner_id
            and get_inquiry_delivery_mode() == "channel"
        ):
            channel = getattr(message, "channel", None)
            channel_name = (getattr(channel, "name", None) or "").lower()
            if channel_name and channel_name == resolve_channel_name(dev_id).lower():
                print(
                    f"[{dev_id}] inquiry channel: ignored message from non-owner "
                    f"author_id={message.author.id!r} in #{channel_name} -- only the "
                    "twinned developer's replies are accepted.",
                    flush=True,
                )

        # Owner command: "/train" triggers a manual training run (same backend
        # flow the frontend's /train uses). Owner-gated — only the twinned
        # developer may spend compute. Checked before the reply/answer paths so
        # "/train" is never treated as a question or a correction. Progress is
        # reported back into the channel via on_train's notifier.
        if on_train is not None and owner_id is not None and message.author.id == owner_id:
            cmd = message.content or ""
            if client.user is not None:
                cmd = _strip_mention(cmd, client.user.id)
            cmd = re.sub(r"<@&\d+>", "", cmd).strip()
            if cmd.lower() == "/train" or cmd.lower().startswith("/train "):
                # Resolve the notifier ONCE for this run's whole start ->
                # progress -> done lifecycle (thread on this message when
                # possible, else the plain channel -- see _resolve_notifier),
                # and reuse it for every notify on_train posts, so a run
                # can't start in a thread and finish in the channel. The
                # training version isn't known yet at this point (only after
                # dispatch, inside run_manual_training), so it's not in the
                # thread name.
                notify = await _resolve_notifier(message, dev_id, "train")
                asyncio.create_task(on_train(dev_id, notify))
                return

        # ref_id was already computed above (0.5), before blocks (A)/(B).
        ctx = answer_context.get(ref_id) if ref_id is not None else None

        # (1) Reply-to-correct (owner only): a genuine correction of a prior
        #     twin answer becomes Personal Feedback. A reply that is empty or is
        #     itself a question is NOT feedback (auto-prune) — do NOT capture it,
        #     and DON'T return: fall through to (2) so a follow-up question in a
        #     reply thread is answered instead of being silently dropped.
        if capture_enabled and ctx is not None and message.author.id == owner_id:
            correction = (message.content or "").strip()[:_QUESTION_MAX_CHARS]
            if correction and not looks_like_question(correction):
                if looks_like_acknowledgment(correction):
                    # A pleasantry/acknowledgment ("ok, thanks") accepts the
                    # answer — it's not a correction and not worth answering;
                    # close the thread quietly (no capture, no reply).
                    return
                try:
                    on_feedback(dev_id, ctx["question"], ctx["answer"], correction, str(ref_id))
                    await message.add_reaction("✅")  # captured
                except Exception as exc:  # never let a capture error kill the bot
                    print(f"[{dev_id}] conversation feedback capture failed: "
                          f"{type(exc).__name__}: {exc}", flush=True)
                    await message.add_reaction("⚠️")
                return

        # (2) Answer if the message is directed at the twin: an @-mention of the
        #     bot user OR of a ROLE the bot has (many servers ping a role assigned
        #     to the bot, "<@&roleid>", rather than the bot user directly), OR a
        #     reply to one of the twin's own answers (so a follow-up question in a
        #     reply thread is answered — a reply may not carry a ping). Reply with
        #     the answer text directly (plain, no embed) and remember it so a
        #     later owner correction can attach to it.
        mentioned = client.user is not None and client.user in message.mentions
        if not mentioned:
            guild = getattr(message, "guild", None)
            me = getattr(guild, "me", None) if guild is not None else None
            role_mentions = getattr(message, "role_mentions", None) or []
            if me is not None and role_mentions:
                bot_role_ids = {r.id for r in getattr(me, "roles", [])}
                if any(r.id in bot_role_ids for r in role_mentions):
                    mentioned = True
        if not mentioned and ctx is None and not twin_directed:
            return

        content = message.content or ""
        if client.user is not None:
            content = _strip_mention(content, client.user.id)
        content = re.sub(r"<@&\d+>", "", content)  # strip role-mention markup (the twin's role ping)
        question = content.strip()[:_QUESTION_MAX_CHARS]
        if not question:
            return

        # Speaker-aware addressing: when the developer THEMSELVES (the owner) is
        # asking, the twin addresses them as "you" ("You built X"); anyone else
        # gets third-person ("Shibasuke built X"). Best-effort kwarg — on_question is
        # twin.harness.handle_question, which accepts asker_is_owner.
        _asker_is_owner = owner_id is not None and message.author.id == owner_id
        try:
            answer, _badge_emoji, _badge_label, _sources = await on_question(
                dev_id, question, asker_is_owner=_asker_is_owner)
        except TypeError:
            answer, _badge_emoji, _badge_label, _sources = await on_question(dev_id, question)
        answer = (answer or "").strip() or "I don't have an answer for that yet."
        if len(answer) > _DISCORD_MAX_MESSAGE_CHARS:
            answer = answer[: _DISCORD_MAX_MESSAGE_CHARS - 1] + "…"  # Discord caps a message at 2000 chars
        reply = await message.reply(answer, mention_author=False)
        if capture_enabled and reply is not None:
            _remember_answer(answer_context, reply.id, question, answer)

    return client


# Module-level exposure of the live per-dev bot clients (CRON-06). Populated
# by run_all_bots BEFORE the blocking asyncio.gather(...) call so a later
# send_dm can reach an already-running client. Currently local-only in
# run_all_bots was the gap this closes (04-PATTERNS.md #7) — the outbound
# send path needs a live client reference that outlives run_all_bots' own
# call frame (run_all_bots never returns while bots are up).
_clients: dict[str, "discord.Client"] = {}


async def send_dm(dev_id: str, text: str) -> bool:
    """Send a DM to dev_id's configured owner via the already-running bot
    client for dev_id (same event loop, no run_coroutine_threadsafe needed —
    04-RESEARCH.md "Don't Hand-Roll").

    Returns False (never raises) when there is no live client for dev_id,
    when resolve_owner_id(dev_id) is None, or when resolving/sending to the
    user fails for any reason — a Discord misconfiguration or transient API
    error must never propagate into the caller (Pitfall 6: the in-app
    notification this always follows must never be put at risk by this
    call).
    """
    client = _clients.get(dev_id)
    owner_id = resolve_owner_id(dev_id)
    if client is None or owner_id is None:
        return False
    try:
        user = client.get_user(owner_id)
        if user is None:
            user = await client.fetch_user(owner_id)
        await user.send(text[:_DISCORD_MAX_MESSAGE_CHARS])
        return True
    except Exception as exc:  # never let a DM failure propagate (Pitfall 6)
        print(f"[{dev_id}] send_dm failed: {type(exc).__name__}: {exc}", flush=True)
        return False


async def post_to_channel_with_id(
    dev_id: str, text: str, channel_name: str = "general"
) -> tuple[bool, str | None]:
    """Post `text` to dev_id's already-running bot client's text channel
    resolved BY NAME via `resolve_channel_name` (T-lg5-03), mirroring
    send_dm's discipline exactly, and additionally report the posted
    message's id -- the single id-returning entry point over the channel
    send path (quick task 260812-iv5).

    Matches the first channel among the client's own accessible channels
    (`client.get_all_channels()`) whose `.name` compares case-insensitively
    equal to the target name AND exposes an awaitable `send` (a text
    channel).

    Success is signalled by the FIRST element of the returned tuple and is
    NEVER inferred from the id: a channel object may legitimately return
    nothing from `send` (existing stub channels in tests/test_discord_channel.py
    do exactly this), so `(True, None)` is a valid, expected outcome. The id,
    when present, is what lets a later Discord reply be correlated back to a
    question record (`capture.inquiry.match_question_by_message_id`).

    Every failure path -- no live client, no matching channel, or the send
    itself raising -- returns `(False, None)` and never raises, the same
    never-crash-the-caller contract as send_dm.
    """
    client = _clients.get(dev_id)
    if client is None:
        return False, None

    target_name = resolve_channel_name(dev_id, channel_name)

    try:
        channel = None
        for candidate in client.get_all_channels():
            candidate_name = getattr(candidate, "name", None)
            if (
                candidate_name is not None
                and candidate_name.lower() == target_name.lower()
                and callable(getattr(candidate, "send", None))
            ):
                channel = candidate
                break

        if channel is None:
            print(
                f"[{dev_id}] post_to_channel: no channel named {target_name!r} found -- "
                "check the bot has access to that channel, or set "
                f"{channel_env_var(dev_id)} to an existing channel name.",
                flush=True,
            )
            return False, None

        sent_message = await channel.send(text[:_DISCORD_MAX_MESSAGE_CHARS])
        message_id = getattr(sent_message, "id", None)
        return True, (str(message_id) if message_id is not None else None)
    except Exception as exc:  # never let a post failure propagate (mirrors send_dm)
        print(f"[{dev_id}] post_to_channel failed: {type(exc).__name__}: {exc}", flush=True)
        return False, None


async def post_to_channel(dev_id: str, text: str, channel_name: str = "general") -> bool:
    """Post `text` to dev_id's already-running bot client's text channel
    resolved BY NAME (T-lg5-03). Now a thin bool-only view over the single
    send path, `post_to_channel_with_id` -- kept because
    scheduler/executor.py's research digest wants nothing more than
    success/failure.

    Never raises -- same never-crash-the-caller contract as send_dm.
    """
    sent, _message_id = await post_to_channel_with_id(dev_id, text, channel_name)
    return sent


async def run_all_bots(tokens: dict[str, str], on_question, on_feedback=None, on_train=None,
                       on_style=None) -> None:
    """Start one bot per dev_id in `tokens`, concurrently, on this loop.

    tokens: {dev_id: discord_bot_token}. Runs inside the caller's own event
    loop (e.g. a FastAPI startup task) via each client's non-blocking async
    start method — never the synchronous blocking run-forever entrypoint,
    which would block the whole event loop.

    `on_feedback` (optional) is the conversation-feedback capture callback
    (capture.conversation_feedback.capture_conversation_feedback). Each bot's
    owner is resolved from TWIN_DISCORD_OWNER_{DEV_ID}; capture stays off for
    any bot without a configured owner.

    `on_style` (optional) is the style-capture callback
    (capture.style_capture.capture_style_message) — every owner-authored message
    becomes a raw-text sample for the style pre-training phase. Owner-gated like
    on_feedback, and additionally a no-op unless TWIN_STYLE_CAPTURE is enabled.
    """
    for dev_id in tokens:
        _BOT_STATUS[dev_id] = {"connected": False, "user": None, "guilds": 0}
    clients = {
        dev_id: build_bot(dev_id, on_question, on_feedback=on_feedback,
                          owner_id=resolve_owner_id(dev_id), on_train=on_train,
                          on_style=on_style)
        for dev_id in tokens
    }
    _clients.update(clients)  # expose BEFORE gather so send_dm can reach them (CRON-06)
    await asyncio.gather(*(client.start(tokens[dev_id]) for dev_id, client in clients.items()))
