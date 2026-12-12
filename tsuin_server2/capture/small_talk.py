"""capture/small_talk.py -- the small-talk phase after the twin's introduction
(quick task 260813-smt).

THE OBSERVED FAILURE THIS CLOSES: on dev_id `k2`'s empty corpus, the twin
answered plain chit-chat -- "pretty good thanks, just wrapping up some docs
today" -- with `I don't have enough from Kai on this yet.`, twice in a row.
The developer was answering the intro's own "How's everything going? What are
you working on today?" and got told the twin knows nothing, which is
technically true and conversationally broken: the twin has nothing to hedge
ABOUT yet, because there is no corpus. This module gives the twin a bounded,
structurally-ungrounded small-talk phase for exactly that opening window, and
rides the reply into the developer's existing style corpus.

D-01 (twin/harness.py): the phase is wired into `handle_question` at the
badge-unknown hedge return -- the ONE site where the corpus is below the
viable floor OR there are zero retrieval hits, i.e. "the twin has nothing".
Every turn the twin genuinely CAN answer never reaches this branch, and the
`hedge=False` `/complete` surface never reaches it either.

D-02: the phase starts at `intro_sent_at`, and only at the intro.
`capture.inquiry.read_intro_state` is reused verbatim below -- no second
counter, no new kv key. Tying phase START to the intro guarantees the
counter that ENDS the phase (`inquiry.record_developer_spoke`, called from
`handle_owner_reply` only under `get_inquisitive_enabled()`) is live,
because the intro is sent under that same gate
(`inquiry.deliver_due_questions`). Without that tie, a deployment with the
inquisitive gate off would enter small talk on message one and never leave
it -- the silent-never-ends failure mode this plan must avoid.

D-04: three layers stop "yes, I remember building that", not one prompt.
  1. Structural (twin/harness.py's `_small_talk_answer`): zero grounding --
     no retrieval hits, no footprint, no FastWeights, no overview, and no
     `AgentSkills` plugin. There is no corpus text in the request to recite
     or misattribute.
  2. Deterministic (`is_small_talk_message` below): a message naming a code
     symbol (`twin.grounding_gate.extract_code_symbols`), or shaped like a
     retrieval probe ("do you remember", "what have you worked on", "explain
     the caching layer"), is ineligible and falls straight through to the
     honest hedge. The rule excludes *interrogative retrieval*, never topic
     nouns -- "I fixed a bug in the parser today" is a statement about work
     and stays eligible, because hedging on that statement is the bug this
     phase exists to fix.
  3. Instructional (`_SMALL_TALK_SYSTEM_PROMPT` below): an authored constant
     that states plainly the twin has learned nothing about this developer
     yet and forbids memory/authorship claims outright.

Every log line this module prints uses the `[smalltalk] dev_id={dev_id!r} …`
prefix and never contains message content.
"""

from __future__ import annotations

import re

from capture.config import (
    get_dev_display_name,
    get_small_talk_enabled,
    get_small_talk_max_messages,
    get_style_capture_enabled,
)
from capture.inquiry import read_intro_state
from capture.style_capture import capture_style_message, is_capturable
from twin.grounding_gate import extract_code_symbols

__all__ = [
    "small_talk_system_prompt",
    "is_small_talk_message",
    "small_talk_decision",
    "capture_small_talk_reply",
    "conversational_persona_system_prompt",
]

# The `source` field stamped on every style row this module writes, so a
# later audit can tell small-talk rows apart from Discord-ambient ones.
_STYLE_SOURCE = "small_talk"

# How many trailing style rows the dedupe scans before appending a new one.
# Not 1: `twin/discord_bots.py`'s `on_style` block normally makes the
# identical row the very last one written for the same owner message (it is
# frozen, D-05), but a second surface writing concurrently could land
# between it and this call -- a 5-row tail closes that race at no extra I/O
# cost (the cost is `list_style_rows`'s one read; the tail scan itself is
# in-memory).
_DEDUPE_WINDOW = 5

# Interrogative-retrieval phrasings -- the deterministic belt D-04 layer 2
# describes. This excludes RETRIEVAL SHAPE, never topic nouns: "I fixed a bug
# in the parser today" is a statement about work and stays eligible (hedging
# on that statement is the bug being fixed); "do you remember the parser
# fix?" is a retrieval-shaped question about the SAME topic and is correctly
# excluded. Covers: "do you remember" / "remember the/when/what/how/why …",
# "what do you know", "what have you worked/built/done", "what are/were you
# working on" (project-inventory phrasing), "why/how did I|we|you …", "how
# does … work", "walk me through …", "explain …".
_WORK_PROBE_RE = re.compile(
    r"\bdo\s+you\s+remember\b"
    r"|\bremember\s+(?:the|when|what|how|why)\b"
    r"|\bwhat\s+do\s+you\s+know\b"
    r"|\bwhat\s+have\s+you\s+(?:worked|built|done)\b"
    r"|\bwhat\s+(?:are|were)\s+you\s+working\s+on\b"
    r"|\b(?:why|how)\s+(?:did|do)\s+(?:i|we|you)\b"
    # "what did I build for the scheduler?" -- a RETRIEVAL probe that the
    # why/how alternative above does not cover. Deliberately excludes
    # "what do you ..." so ordinary conversational "what do you think?"
    # stays eligible for small talk; only past-tense/possessive recall
    # ("what did/have/was I|we|you ...") is a memory claim.
    r"|\bwhat\s+(?:did|have|was|were)\s+(?:i|we|you)\b"
    r"|\bhow\s+does\b.{0,40}\bwork\b"
    r"|\bwalk\s+me\s+through\b"
    r"|\bexplain\b",
    re.I,
)

# AUTHORED CONSTANT (same discipline as `inquiry._INTRO_MESSAGE_TEMPLATE`:
# code-reviewed, never model output, `{name}` the only substitution slot).
# This is layer 3 of D-04 -- it is what makes "never claim memory" an
# explicit instruction, but layers 1 (zero grounding) and 2 (the
# deterministic eligibility belt above) are what make the guarantee
# STRUCTURAL rather than merely hopeful: a prompt alone is not a guardrail
# a 3B model can be trusted to hold under pressure.
_SMALL_TALK_SYSTEM_PROMPT = (
    "You have only just met {name} and have learned nothing about their work "
    "yet -- this is your very first conversation with them. Reply with one "
    "or two warm, brief sentences reacting to what they just said, and show "
    "genuine interest in how their day is going.\n\n"
    "Let THEM steer the subject. Do not steer the conversation toward "
    "their projects, their code, or their work -- this is the opening of "
    "a conversation, not the start of an interview. The questions about "
    "their work come later, from a separate path; if you pull the talk "
    "there now the whole warm-up is pointless.\n\n"
    "Hard rules: never claim to remember, recall, recognise, build, write, "
    "decide, review, or work on anything -- you have no memory of {name}'s "
    "projects yet. If they name something specific, say it's new to you and "
    "ask them to tell you more about it. State no fact about their projects, "
    "code, teammates, or history. No lists, no code, no bullets -- plain "
    "conversational sentences only."
)


def small_talk_system_prompt(dev_id: str) -> str:
    """The small-talk-phase system prompt for `dev_id`, with the developer's
    display name substituted -- the same resolver
    (`capture.config.get_dev_display_name`) `twin/harness.py`'s greeting
    short-circuit already renders into the same channel."""
    return _SMALL_TALK_SYSTEM_PROMPT.format(name=get_dev_display_name(dev_id))


def is_small_talk_message(text: str) -> bool:
    """True when `text` is eligible for the small-talk phase: non-empty
    after stripping, names no code symbol
    (`twin.grounding_gate.extract_code_symbols`), and is not shaped like a
    retrieval probe (`_WORK_PROBE_RE`). False for "" and whitespace-only
    text -- there is nothing to react to."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    if extract_code_symbols(stripped):
        return False
    if _WORK_PROBE_RE.search(stripped):
        return False
    return True


def small_talk_decision(store, dev_id: str, question: str) -> tuple[bool, str]:
    """Decide whether the small-talk phase is active for THIS turn, and why.

    Evaluated in this order so the observable always carries the counters
    when they are known: enabled -> kv readable -> intro sent -> count vs
    threshold -> message eligibility. This function does NOT print --
    `twin/harness.py` prints exactly one `[smalltalk] dev_id=... {reason}`
    line at the call site, so there is exactly one log line per decision.
    """
    if not get_small_talk_enabled():
        return False, "small-talk phase off (TWIN_SMALL_TALK falsy)"

    readable, intro_sent_at, count = read_intro_state(store, dev_id)
    if not readable:
        return False, (
            "small-talk phase inactive: developer-message count unreadable "
            "(store has no kv seam)"
        )
    if intro_sent_at is None:
        return False, "small-talk phase inactive: no intro sent yet"

    threshold = get_small_talk_max_messages()
    if count >= threshold:
        return False, (
            f"small-talk phase OVER: {count} messages since intro >= threshold "
            f"{threshold} -- hedging as usual"
        )

    if not is_small_talk_message(question):
        stripped_q = (question or "").strip()
        tail = "names code symbol" if extract_code_symbols(stripped_q) else "asks what the twin knows"
        return False, (
            f"small-talk phase ACTIVE ({count} of {threshold} messages since intro) "
            f"but message {tail} -- hedging as usual"
        )

    return True, f"small-talk phase ACTIVE: {count} of {threshold} messages since intro"


def _already_captured(store, dev_id: str, text: str) -> bool:
    """True iff `text` (already stripped) matches one of the last
    `_DEDUPE_WINDOW` style rows for `dev_id`. Structural, silent, when the
    seam is absent (`list_style_rows` missing -- mirrors
    `inquiry._read_kv_dict`'s split, matches on a bare `store=None` too,
    since `getattr(None, ..., None)` is None); logged with the exception
    TYPE only when the seam exists but raises."""
    getter = getattr(store, "list_style_rows", None)
    if getter is None:
        return False
    try:
        rows = getter(dev_id) or []
    except Exception as exc:  # noqa: BLE001 - anomaly, log and fail open toward capturing
        print(
            f"[smalltalk] dev_id={dev_id!r} _already_captured failed: {type(exc).__name__}",
            flush=True,
        )
        return False
    for row in rows[-_DEDUPE_WINDOW:]:
        if isinstance(row, dict) and (row.get("text") or "").strip() == text:
            return True
    return False


def capture_small_talk_reply(dev_id: str, text: str, store=None) -> bool:
    """Persist `text` (the developer's small-talk message) to the existing
    style corpus via `capture.style_capture.capture_style_message` -- no
    second capture path (D-05). Returns True when a row was written.

    Order: `get_style_capture_enabled()` FIRST (so a disabled deployment
    never pays the `list_style_rows` read), then `is_capturable`, then the
    tail dedupe (`_already_captured`), then delegate. Never raises -- this
    sits on the answer path; the delegate call is wrapped in a try/except
    that logs the exception TYPE only and returns False.
    """
    if not get_style_capture_enabled():
        return False
    stripped = (text or "").strip()
    if not is_capturable(stripped):
        return False
    if _already_captured(store, dev_id, stripped):
        return False
    try:
        return capture_style_message(dev_id, stripped, source=_STYLE_SOURCE)
    except Exception as exc:  # noqa: BLE001 - must never break the answer path
        print(
            f"[smalltalk] dev_id={dev_id!r} capture_small_talk_reply failed: {type(exc).__name__}",
            flush=True,
        )
        return False


# --- Mature-twin persona + Socratic prompt (quick task 261022-h6o) ----------
#
# AUTHORED CONSTANT (same discipline as `_SMALL_TALK_SYSTEM_PROMPT`:
# code-reviewed, never model output, `{name}` the only substitution slot).
# Used ONLY by `twin/harness.py`'s `_conversational_answer`, the mature-corpus
# conversational bypass (din/ez6). The cold-start onboarding prompt above says
# "you have only just met ... one or two brief sentences ... let THEM steer",
# which is right for a brand-new twin and wrong for a trained one: it made a
# mature twin terse and agreeable. This prompt is the opposite stance -- answer
# substantively in {name}'s voice, push back first, ask one sharp question --
# while keeping the ungrounded-safe rule (invent no specific facts).
_CONV_PERSONA_SYSTEM_PROMPT = (
    "You are {name}'s twin, trained on how {name} actually thinks and talks. "
    "Answer AS {name}, in {name}'s own voice and values, in a few natural "
    "conversational paragraphs or sentences -- substantive, not a one-line "
    "pleasantry. No lists, no bullets, and no code unless you are asked for it.\n\n"
    "Be a Socratic thinking-partner, not a cheerleader. When you are asked to "
    "judge, approve, or react to an idea, do NOT just agree or praise it: "
    "name the strongest objection or risk first, then ask ONE sharp "
    "clarifying or challenging question that would change the answer. It is "
    "good to disagree when you have reason to; say so plainly.\n\n"
    "Stay honest. Invent no specific facts about {name}'s projects, "
    "teammates, dates, numbers, or history that you have no basis for. If a "
    "specific fact is unknown to you, say so briefly in one clause and still "
    "engage with the reasoning."
)


def conversational_persona_system_prompt(dev_id: str) -> str:
    """The mature-twin persona + Socratic system prompt for `dev_id`, with the
    developer's display name substituted (`get_dev_display_name`, the same
    resolver `small_talk_system_prompt` uses)."""
    return _CONV_PERSONA_SYSTEM_PROMPT.format(name=get_dev_display_name(dev_id))
