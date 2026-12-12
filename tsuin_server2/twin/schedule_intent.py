"""Phase-4 schedule_task intent detection + prompted JSON extraction (CRON-01).

**LOCKED (04-CONTEXT.md / 04-RESEARCH.md):** `schedule_task` is implemented as
**prompted JSON extraction**, NOT a Strands `Agent` tool dispatch (`tools=[...]`).
See 04-RESEARCH.md "Prompted JSON extraction for schedule_task" / Pitfall 1 /
Pitfall 8 for the full rationale.

UPDATE (quick task 260824-tlv, 2026-08-27): the original rationale was that
`twin/model_provider.py`'s `SmolLM3StrandsModel.stream()` accepted `tool_specs`,
silently ignored them, and never emitted a `toolUse` block, so Strands' native
tool-dispatch loop structurally COULD NOT fire against the live twin. That is no
longer true -- the provider now emits `toolUse` (TWIN_TOOL_DISPATCH=0 restores
the old behaviour). schedule_task nonetheless STAYS prompted-JSON extraction:
this module calls `server.invoke` directly and never goes through `stream()`, so
nothing here changes. What changed is that the impossibility argument no longer
holds, not the decision it was used to justify.

Flow: `is_schedule_request` (broad, fail-safe heuristic) -> `extract_schedule_job`
(dedicated extraction system prompt -> server.invoke -> defensive fence-strip
-> json.loads -> pydantic ScheduleJobSpec validation, extra="forbid" -> retry
ONCE on failure, then None) -> `create_schedule_from_message` (per-dev job
cap -> build_job_record -> store.save_schedule -> confirmation string, or a
clarifying fallback reply on extraction failure -- never an empty/broken job).

Untrusted-content boundary (mirrors twin/harness.py's discipline): the raw
user message is confined to a user-role turn in every server.invoke call
here; the fixed extraction/corrective system prompts are never concatenated
with untrusted content (T-04-04-02).
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

from pydantic import ValidationError

from capture import config
from twin.job_schema import ScheduleJobSpec, build_job_record

# Soft per-dev job cap (T-04-04-03, DoS guard from 04-RESEARCH.md Security
# Domain) -- refuse further creation past this many jobs for a single
# developer rather than allowing unbounded disk growth from repeated
# schedule_task requests.
_MAX_SCHEDULES_PER_DEV = 50

# Broad, fail-safe keyword pre-filter (04-RESEARCH.md Assumption A1): a false
# negative here just means the message falls through to the normal answer
# path -- never a mis-created job -- so this deliberately errs toward
# over-matching rather than under-matching.
_SCHEDULE_KEYWORDS = (
    "schedule",
    "remind me",
    "remind you",
    "ping me",
    "ping you",
    "notify me",
    "notify you",
    "every day",
    "everyday",
    "every morning",
    "every evening",
    "every night",
    "every hour",
    "every minute",
    "daily",
    "each day",
    "recurring",
    "cron",
    # One-off (fire-once) cue words -- NOT "today" (would over-match a
    # plain question like "what's the weather like today?").
    "tomorrow",
    "next",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    # Research-digest cue words (quick-260731-lg5) -- broad/fail-safe like
    # the rest of this list; a false negative just falls through to the
    # normal answer path.
    "post to discord channel",
    "post it in the channel",
    "post in the channel",
    "find and post",
)

# Catches phrasings like "every 30 minutes" / "every 2 hours" that the plain
# keyword list above wouldn't otherwise match on their own.
_INTERVAL_RE = re.compile(r"\bevery\s+\d+\s*(minute|hour|day)s?\b", re.IGNORECASE)


def is_schedule_request(message: str) -> bool:
    """Cheap heuristic pre-filter: does `message` look like a request to
    create a recurring/scheduled task? Returns False for a plain question.

    Deliberately broad/fail-safe -- see module docstring and 04-RESEARCH.md
    Pitfall 1 / Assumption A1.
    """
    if not message or not message.strip():
        return False
    lowered = message.lower()
    if any(keyword in lowered for keyword in _SCHEDULE_KEYWORDS):
        return True
    return bool(_INTERVAL_RE.search(lowered))


_EXTRACTION_SYSTEM_PROMPT = """You extract scheduled-task requests into \
strict JSON. Given the user's message, respond with ONLY a JSON object in \
this exact shape, no markdown fences, no explanation, no extra text:
{"schedule": {"kind": "daily", "at": "HH:MM"}, "action": {"intent": "weather", "location": "<place>"}, "condition": "<natural language predicate>", "notify": {"in_app": true, "discord": true}}
For a recurring-interval request instead of a daily time, use:
{"schedule": {"kind": "interval", "every_minutes": <int>}, "action": {...}, "condition": "...", "notify": {...}}
For a one-off (fire-once) plain reminder, use:
{"schedule": {"kind": "once", "on": "sunday", "at": "HH:MM"}, "action": {"intent": "reminder", "message": "<what to remind>"}, "notify": {"in_app": true, "discord": true}}
For a one-off (fire-once) conditional web-check, use:
{"schedule": {"kind": "once", "on": "tomorrow", "at": "HH:MM"}, "action": {"intent": "weather", "location": "<place>"}, "condition": "<natural language predicate>", "notify": {"in_app": true, "discord": true}}
For a research-digest request (the twin searches the web on a schedule and \
posts a curated result to a channel), use:
{"schedule": {"kind": "daily", "at": "HH:MM"}, "action": {"intent": "research", "query": "<what to search for>", "post_to": "general"}, "notify": {"in_app": true, "discord": true}}
A research action REQUIRES a non-empty "query", OMITS "condition" entirely, \
and posts to the channel named in "post_to" (default "general" if the user \
did not name one).
For "once" schedules, `on` must ALWAYS be a weekday name (monday..sunday), \
"today", or "tomorrow" -- NEVER an absolute date like "2026-08-03". A \
one-off reminder OMITS "condition" entirely and REQUIRES a non-empty \
"message". A one-off web-check KEEPS "condition" (like the daily/interval \
shapes above) and has no "message".
If the message does not describe a recurring/scheduled task, respond with \
exactly: {"is_schedule_request": false}"""

_CORRECTIVE_SUFFIX = """

Your previous response was not valid JSON matching the required shape. \
Respond again with ONLY the JSON object, no markdown fences, no \
explanation, no extra text."""


def _extraction_messages(message: str, *, corrective: bool = False) -> list[dict]:
    system_prompt = _EXTRACTION_SYSTEM_PROMPT + (_CORRECTIVE_SUFFIX if corrective else "")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ]


def _strip_fence(raw: str) -> str:
    """Defensively strip a leading/trailing ```json fence (04-RESEARCH.md
    Pitfall 8 -- 3B models reliably wrap JSON in markdown fences)."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    return cleaned


async def extract_schedule_job(dev_id: str, message: str, server) -> dict | None:
    """Prompted-JSON extraction (NOT a Strands tool dispatch -- see module
    docstring). Returns a validated job dict (ScheduleJobSpec.model_dump())
    for a clean model reply, or None if the message was not a schedule
    request (model replied {"is_schedule_request": false}) or extraction
    failed even after one corrective retry.
    """
    corrective = False
    for _attempt in range(2):
        raw = await server.invoke(dev_id, _extraction_messages(message, corrective=corrective))
        cleaned = _strip_fence(raw)
        try:
            parsed = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            corrective = True
            continue

        if not isinstance(parsed, dict):
            corrective = True
            continue

        if parsed.get("is_schedule_request") is False:
            return None

        try:
            return ScheduleJobSpec.model_validate(parsed).model_dump()
        except ValidationError:
            corrective = True
            continue

    return None


_CLARIFYING_REPLY = (
    "I couldn't quite parse that schedule — could you rephrase it as "
    "'every day at HH:MM' or 'every N minutes'?"
)


_RELATIVE_DAY_DISPLAY = {"today", "tomorrow"}


def _display_day(on: str) -> str:
    """Render a OnceSchedule.on value for display: a weekday name
    capitalizes ("sunday" -> "Sunday"); "today"/"tomorrow" stay lowercase."""
    if on in _RELATIVE_DAY_DISPLAY:
        return on
    return on.capitalize()


def _describe_schedule(schedule: dict) -> str:
    if schedule.get("kind") == "interval":
        return f"every {schedule['every_minutes']} minutes"
    if schedule.get("kind") == "once":
        return f"on {_display_day(schedule['on'])} at {schedule['at']}"
    return f"every day at {schedule['at']}"


def _confirmation_text(record: dict) -> str:
    action = record.get("action") or {}
    when = _describe_schedule(record["schedule"])
    intent = (action.get("intent") or "").lower()

    if intent == "reminder":
        message = (action.get("message") or "").strip()
        return f"Got it — I'll remind you {when} to {message}."

    if intent == "research":
        query = (action.get("query") or "").strip()
        channel = (action.get("post_to") or "general").strip() or "general"
        return f"Got it — {when} I'll find {query} and post it in #{channel}."

    if record["schedule"].get("kind") == "once":
        return f"Got it — I'll check once {when} and ping you if {record['condition']}."

    return f"Got it — I'll check {when} and ping you if {record['condition']}."


def _cap_refusal_text(count: int) -> str:
    return (
        f"You've already got {count} scheduled tasks running — that's the "
        "most I can juggle right now. Delete or disable one before adding "
        "another."
    )


# --- research-mode preference switch (quick-260731-lg5, T-lg5-05) ----------
#
# handle_search_mode_switch is a DELIBERATELY NARROW matcher -- the opposite
# of is_schedule_request's broad/fail-safe discipline. It must NEVER
# over-match normal chat: a false positive here would silently rewrite a
# developer's persisted researchSearchMode config on an unrelated message.
# Only an explicit "use/switch ... browser" or "use/switch/back to ...
# ddgs|duckduckgo" phrasing matches; everything else returns None (no
# schedule created, no config written).

_USE_SWITCH_VERB_RE = re.compile(r"\b(use|switch|back to)\b", re.IGNORECASE)
_BROWSER_MODE_RE = re.compile(r"\bbrowser\b", re.IGNORECASE)
_DDGS_MODE_RE = re.compile(r"\b(ddgs|duckduckgo)\b", re.IGNORECASE)


def handle_search_mode_switch(dev_id: str, message: str, store) -> str | None:
    """Recognize a deliberate researchSearchMode preference switch ("use the
    browser to do it" / "switch back to ddgs") and persist it via
    `store.set_config`. Returns a short confirmation string on a match, or
    None (no config write, no schedule created) for anything else --
    including a normal question that happens to mention "browser" in
    passing without a use/switch cue.
    """
    text = (message or "").strip()
    if not text:
        return None

    has_verb = bool(_USE_SWITCH_VERB_RE.search(text))
    if not has_verb:
        return None

    if _BROWSER_MODE_RE.search(text):
        store.set_config(dev_id, {"researchSearchMode": "browser"})
        return "Got it — I'll use the browser to research from now on."

    if _DDGS_MODE_RE.search(text):
        store.set_config(dev_id, {"researchSearchMode": "ddgs"})
        return "Got it — I'll use ddgs (fast search) to research from now on."

    return None


# --- identity-mode preference switch (persona <-> distinct) -----------------
#
# Same narrow-matcher discipline as handle_search_mode_switch. PERSONA (default,
# memorial): the twin answers AS the developer, first person ("I built X") —
# preserving their remembered voice. DISTINCT: the twin is a separate agent that
# attributes the developer's work to them by name and keeps its own work
# separate — for tasks where authorship matters. Only an explicit switch flips
# the persisted `identityMode`; a passing mention never rewrites it.

_MODE_SWITCH_VERB_RE = re.compile(
    r"\b(switch|use|go|turn|enable|answer|respond|talk|speak|be)\b", re.IGNORECASE)
_DISTINCT_MODE_RE = re.compile(
    r"\b(distinct|attribution|separate agent|distinguish|third[\s-]person)\b", re.IGNORECASE)
_PERSONA_MODE_RE = re.compile(
    r"\b(persona|memorial|embody|first[\s-]person|in character)\b", re.IGNORECASE)


def handle_identity_mode_switch(dev_id: str, message: str, store) -> str | None:
    """Recognize a deliberate identity-mode switch ("switch to distinct mode",
    "answer in persona mode") and persist it via store.set_config. Returns a
    short confirmation on a match, else None. Gated on the word "mode" OR a
    switch verb so a question that merely mentions "attribution"/"persona" in
    passing never rewrites the config."""
    text = (message or "").strip()
    if not text:
        return None
    lowered = text.lower()
    if "mode" not in lowered and not _MODE_SWITCH_VERB_RE.search(text):
        return None
    name = config.get_dev_display_name(dev_id)
    if _DISTINCT_MODE_RE.search(text):
        store.set_config(dev_id, {"identityMode": "distinct"})
        return (f"Switched to distinct mode — I'll speak as {name}'s twin, credit "
                f"{name}'s work to {name} by name, and keep any work I do myself separate.")
    if _PERSONA_MODE_RE.search(text):
        store.set_config(dev_id, {"identityMode": "persona"})
        return f"Back to persona mode — I'll answer as {name}, in the first person."
    return None


# --- answer-mode switch (conversational <-> coding/project) -----------------
#
# DEFAULT is "conversational": the twin just chats naturally and does NOT pull
# code/footprint grounding, so normal questions get a normal reply instead of a
# commit recital. An explicit "let's talk about the code/project" flips it to
# "coding" mode, where answers are grounded in the retrieved corpus + footprint.
# Narrow matchers: a real coding *question* ("what code did you write?") must NOT
# trip the switch — only a deliberate "let's talk about the code" style intent.

_CODING_MODE_RE = re.compile(
    r"\b(let'?s|lets|i (?:want|wanna|would like|'?d like)|can we|shall we|let me|time to|switch to|go into)\b"
    r".{0,40}?\b(talk|chat|ask|discuss|dive|get into|go over|look at|review)\b"
    r".{0,30}?\b(code|coding|codebase|the project|the repo|repository|implementation|technical)\b"
    r"|\b(coding|code|project|technical)\s+mode\b"
    r"|\bswitch to (coding|code|project|technical)\b",
    re.IGNORECASE,
)
_CONVERSATIONAL_MODE_RE = re.compile(
    # "just chat/talk", bare "chat", "talk normally", "have a conversation" —
    # but NOT bare "talk" (so "let's talk about the code" stays a coding switch).
    r"\b(let'?s|lets|can we|i (?:want|wanna))\b.{0,30}?\b(just\s+(?:chat|talk)|chat|talk\s+normally|"
    r"have a (?:normal )?(?:chat|conversation))\b"
    r"|\b(conversational|chat|normal|casual)\s+mode\b"
    r"|\b(stop|exit|leave|quit|out of|done with)\b.{0,20}?\b(coding|code|project)\b.{0,12}?\bmode\b"
    r"|\btalk about something else\b|\bchange (the )?(subject|topic)\b",
    re.IGNORECASE,
)


def handle_answer_mode_switch(dev_id: str, message: str, store) -> str | None:
    """Recognize a deliberate answer-mode switch and persist `answerMode` via
    store.set_config. DEFAULT is "conversational"; "let's talk about the code"
    flips to "coding". Returns a short confirmation on a match, else None."""
    text = (message or "").strip()
    if not text:
        return None
    name = config.get_dev_display_name(dev_id)
    # Check the conversational (back-to-normal) matcher first so "let's just
    # chat" never accidentally trips the coding matcher.
    if _CONVERSATIONAL_MODE_RE.search(text):
        store.set_config(dev_id, {"answerMode": "conversational"})
        return f"Sure — let's just chat. I'll talk normally; say \"let's talk about the code\" whenever you want to dig into {name}'s project."
    if _CODING_MODE_RE.search(text):
        store.set_config(dev_id, {"answerMode": "coding"})
        return f"Got it — let's talk code. Ask me about {name}'s project and I'll answer from the actual work. Say \"let's just chat\" to switch back."
    return None


async def create_schedule_from_message(dev_id: str, message: str, server, store) -> str:
    """Extract, validate, and persist a scheduled job from `message`.

    Returns a human-readable confirmation string on success, a polite
    refusal if the developer's per-dev job cap is already reached, or the
    clarifying fallback reply (no job saved) when extraction fails.
    """
    existing = store.list_schedules(dev_id)
    if len(existing) >= _MAX_SCHEDULES_PER_DEV:
        return _cap_refusal_text(len(existing))

    job_dict = await extract_schedule_job(dev_id, message, server)
    if job_dict is None:
        return _CLARIFYING_REPLY

    spec = ScheduleJobSpec.model_validate(job_dict)
    job_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    record = build_job_record(spec, job_id, created_at)
    store.save_schedule(dev_id, record)
    return _confirmation_text(record)


# --- Socratic-stance switch (quick task 261022-h6o) --------------------------
#
# Per-twin `socraticMode` ("on"/"off") self-serve toggle. Same DELIBERATELY
# NARROW discipline as the answer-mode matchers above: a false positive would
# silently rewrite a developer's persisted stance, so a bare verb anywhere in a
# message NEVER matches ("should I push back on my manager?" and "my manager
# wants me to challenge the deadline" are real questions and return None).
# Every matcher requires a deliberate switch intent: either the phrase opens a
# clause (an imperative: "challenge me", "push back more", "socratic mode") or
# it follows an explicit lead-in ("let's", "can you", "from now on", "please",
# "start", "stop", ...) within a short span, AND the verb phrase itself is
# self-directed (needs "me" / "on me" / a trailing "more" or end of message).
#
# Negation inversion resolves collisions deterministically, in this order:
#   1. negated AGREEMENT ("stop just agreeing", "don't just agree")  -> ON
#   2. OFF: base-OFF verbs ("just agree with me", "agreeable mode") and
#      negated PUSH-BACK verbs ("stop pushing back", "stop challenging me",
#      "don't challenge me", "stop being critical")                  -> OFF
#   3. base-ON verbs ("push back on me", "challenge me", "be more critical",
#      "play devil's advocate", "socratic mode")                      -> ON
# Verbs are word-boundary anchored and inflection-specific so "pushing back"
# cannot trip the base-ON "push back" and "being critical" cannot trip
# "be critical"; "critical path analysis" never matches (only "critical mode"
# and "be (more) critical" are ON).

_SOC_FILLER = r"(?:(?:please|pls|ok(?:ay)?|hey|now|so|and|also|then)\b[,\s]*)*"
_SOC_LEAD = (
    r"(?:let'?s|lets|can\s+we|could\s+we|can\s+you|could\s+you|would\s+you|will\s+you"
    r"|i\s+(?:want|wanna|need|would\s+like)|i'?d\s+like|from\s+now\s+on|going\s+forward"
    r"|please|pls|switch\s+to|turn\s+on|enable|activate|go\s+into|go\s+back\s+to"
    r"|be\s+in|try|start|keep)"
)


def _soc_gate(verb: str) -> re.Pattern:
    """Compile `verb` behind a deliberate-intent gate: it must open a clause
    (optionally after a politeness filler) or follow a lead-in within 40
    non-terminal characters."""
    return re.compile(
        r"(?:(?:^|[.!?;:]\s+)" + _SOC_FILLER + r"|\b" + _SOC_LEAD + r"\b[^.?!;]{0,40}?)" + verb,
        re.IGNORECASE,
    )


_SOC_PUSH_TAIL = (
    r"(?:\s+(?:on\s+me|on\s+everything|so\s+(?:much|hard|often)|as\s+(?:much|hard|often)"
    r"|anymore|any\s+more|all\s+the\s+time|again)\b|\s*[.!]*\s*$)"
)
_SOC_PUSH_ON_TAIL = (
    r"(?:\s+(?:on\s+me|on\s+my\s+(?:ideas?|assumptions?|thinking)|more|harder"
    r"|a\s+(?:bit|little)(?:\s+more)?|when|whenever|sometimes|occasionally)\b|\s*[.!]*\s*$)"
)
# "critical" as a stance, not as a noun modifier / "critical of <thing>".
_SOC_CRIT_TAIL = (
    r"(?!\s+(?:path|bug|issue|section|mass|system|systems|infrastructure|error|fix|failure|point|data)\b)"
    r"(?!\s+(?:of|about|toward|towards|with)\s+(?!me\b|my\b|what\b))"
)
_SOC_MODE_WORD = r"(?:socratic|critical|challenge|devil'?s\s+advocate)"

# 1. negated agreement -> ON
_SOC_ON_INV_RE = _soc_gate(
    r"(?:(?:stop|quit|no\s+more)\s+(?:just\s+|always\s+|simply\s+)?agreeing\b"
    r"|(?:don'?t|do\s+not|never)\s+(?:just|always|simply|only)\s+agree\b"
    r"|(?:stop|quit|don'?t|do\s+not)\s+(?:being|be)\s+(?:so\s+)?(?:agreeable|a\s+yes[-\s]?man)\b"
    r"|(?:don'?t|do\s+not)\s+stop\s+(?:pushing\s+back|challenging\s+me)\b)"
)
# 2. base-OFF verbs and negated push-back verbs -> OFF
_SOC_OFF_RE = _soc_gate(
    r"(?:(?:just|simply|always)\s+agree(?:\s+with\s+me\b|\s*[.!]*\s*$)"
    r"|agree\s+with\s+me\s+(?:more|always|from\s+now\s+on)\b"
    r"|be\s+(?:more\s+)?agreeable\b"
    r"|(?:agreeable|yes[-\s]?man|supportive|cheerleader)\s+mode\b"
    r"|(?:stop|quit|no\s+more|don'?t|do\s+not|never)\s+push(?:ing)?\s+back" + _SOC_PUSH_TAIL +
    r"|(?:stop|quit|no\s+more|don'?t|do\s+not|never)\s+challeng(?:e|ing)\s+me\b"
    r"|(?:stop|quit|don'?t|do\s+not|never)\s+(?:being|be)\s+(?:so\s+|too\s+)?critical\b" + _SOC_CRIT_TAIL +
    r"|(?:stop|quit|don'?t|do\s+not|never)\s+(?:playing|play|being|be)\s+(?:the\s+)?devil'?s\s+advocate\b"
    r"|(?:turn\s+off|disable|stop|exit|leave|quit|no\s+more)\s+(?:the\s+)?" + _SOC_MODE_WORD + r"\s+mode\b"
    r"|" + _SOC_MODE_WORD + r"\s+mode\s+off\b)"
)
# 3. base-ON verbs -> ON
_SOC_ON_RE = _soc_gate(
    r"(?:push(?:ing)?\s+back" + _SOC_PUSH_ON_TAIL +
    r"|challeng(?:e|ing)\s+(?:me|my\s+(?:ideas?|assumptions?|thinking|views?|plans?))\b"
    r"|(?:be|get)\s+(?:more\s+|a\s+bit\s+more\s+|really\s+|very\s+)?critical\b" + _SOC_CRIT_TAIL +
    r"|(?:play|be)\s+(?:the\s+)?devil'?s\s+advocate\b"
    r"|" + _SOC_MODE_WORD + r"\s+mode\b(?!\s+off\b))"
)


def handle_socratic_mode_switch(dev_id: str, message: str, store) -> str | None:
    """Recognize a deliberate Socratic-stance switch ("push back on me more",
    "challenge me", "socratic mode" -> ON; "just agree with me", "stop
    challenging me" -> OFF) and persist `socraticMode` via store.set_config.
    Returns a short confirmation naming the behavior and how to revert on a
    match, else None (no config write) -- including a normal question that
    merely mentions pushing back / challenging / critical in passing."""
    text = (message or "").strip()
    if not text:
        return None
    name = config.get_dev_display_name(dev_id)
    if _SOC_ON_INV_RE.search(text):
        mode = "on"
    elif _SOC_OFF_RE.search(text):
        mode = "off"
    elif _SOC_ON_RE.search(text):
        mode = "on"
    else:
        return None
    store.set_config(dev_id, {"socraticMode": mode})
    if mode == "on":
        return (
            f"Got it — I'll push back and challenge your ideas, as {name} would, instead of just "
            "agreeing. Say \"just agree with me\" whenever you want me to stop."
        )
    return (
        f"Okay — I'll stop pushing back and just go along with you. "
        "Say \"push back on me\" whenever you want me to challenge you again."
    )
