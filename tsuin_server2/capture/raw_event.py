"""The model-agnostic raw-event envelope + the raw-purity structural guard
(BETA-03: the system of record).

Operational definition of "raw" (ARCHITECTURE.md's test): a field in a raw
event is raw ONLY IF it would be captured identically regardless of which
model or prompt format eventually consumes it. Concretely: no ChatML
`role`/`messages` keys at any depth (unqualified -- this applies inside
verbatim-content subtrees too), no ChatML prompt scaffolding tags
(`<think>`/`<code>`/`<question>`/`<|im_start|>`) in the envelope's
STRUCTURAL and METADATA fields, and no depth-truncated diff text
(`apply_diff_depth`'s output is a live-serving prompt-fit concern, never
the permanent record).

quick-260811-nqg: the scaffolding clause above is deliberately scoped to
non-content fields. Raw CONTENT -- a developer's own commit message or diff,
a Discord DM reply, the twin's own generated text -- is exactly what must
survive verbatim, so scanning it for scaffolding tokens rejects legitimate
developer text the moment it happens to contain `<think>`, `</code>`, or
similar. Because the four live dual-write sites (routers/events.py,
routers/feedback.py, capture/conversation_feedback.py, capture/inquiry.py)
each swallow that AssertionError best-effort and drop the event silently,
every such rejection was a SILENT loss, not a visible error -- and during
this project's one-week irreversible off-boarding capture sprint, an
unrecoverable one. Measured against this repo's own history (see this
quick task's BASELINE.md): 21 of 303 keepable commits were rejected this
way, and the full-history backfill died outright before writing anything at
all. The developer being captured works on LLM code, so these tokens are
native to his diffs, not an edge case. See `_VERBATIM_CONTENT_FIELDS` below
for exactly which fields are exempted from the substring scan and why.

This module is pure: no CorpusStore import, no model import, no file IO, no
network. Every raw-event write crosses the D-15/D-16 storage boundary via
`storage.corpus_store.CorpusStore.append_raw_event` — this module only
builds and validates the envelope, never persists it.

`event_id` and `ts` are REQUIRED keyword arguments on `build_raw_event` with
no defaults: a caller decides them once, at capture time, and threads them
through. There is no `uuid.uuid4()` and no `datetime.now()` anywhere in this
module — every id and timestamp is either derived from a stable key
(`deterministic_event_id`) or supplied by the caller, mirroring
`training/build_commit_corpus.py::build_row`'s uuid5 discipline. This is the
single property that makes Phase 8's BETA-04 re-derivation possible: a
re-run of the git backfill (plan 07-04) is byte-identical.
"""

from __future__ import annotations

import uuid

SCHEMA_VERSION = 1  # A version counter, never inferred from field presence (STACK.md rule 1).

# The event_kind discriminator axis (ARCHITECTURE.md Q1's eight kinds),
# deliberately separate from SCHEMA_VERSION (STACK.md rule 5): "what kind of
# event" and "what shape of that kind" are two different axes and must never
# be conflated onto one counter.
EVENT_KINDS = frozenset(
    {
        "commit_observed",
        "hypothesis_generated",
        "feedback_given",
        "question_asked",
        "twin_answered",
        "correction_given",
        "twin_question_asked",
        "developer_answered",
    }
)

SOURCES = frozenset({"git_commit", "discord_dm", "web_elicit", "cli_backfill", "desktop_chat"})

# The four concrete BETA-03 leak surfaces: the opening/closing forms of the
# three ChatML scaffolding regions `capture/chatml.py` builds (think region,
# code region, question region), plus `chat_template01.jinja`'s per-turn
# chat-template marker. Do not add more — these are the exact literal
# spellings already in production, not an invented allowlist.
_FORBIDDEN_SUBSTRINGS = (
    "<think>",
    "</think>",
    "<code>",
    "</code>",
    "<question>",
    "</question>",
    "<|im_start|>",
)

# The payload keys that hold a developer's or the twin's own VERBATIM text --
# exempted from `_walk_for_forbidden_substring` ONLY (never from
# `_walk_for_forbidden_keys`; see that function's docstring). Ten of these
# twelve keys are read directly off the five call sites that build raw-event
# payloads today; the remaining two (`subject`, `body`) are git's own
# verbatim commit-message halves that `training/build_commit_corpus.py::
# _developer_feedback` splits on, and that this test module's own fixture
# already uses as its commit-message field -- included as verbatim commit
# prose rather than discovered at a call site.
#
#   message            -- routers/events.py commit_observed;
#                          training/backfill_raw_events.py _build_commit_event
#   subject            -- git's own commit-message subject half (no builder
#                          emits it directly today; see note above)
#   body               -- git's own commit-message body half (same as subject)
#   diff               -- routers/events.py commit_observed;
#                          training/backfill_raw_events.py _build_commit_event
#   twin_think         -- routers/events.py hypothesis_generated;
#                          capture/conversation_feedback.py twin_answered
#   twin_hypothesis    -- routers/events.py hypothesis_generated
#   free_text          -- routers/feedback.py feedback_given
#   structured_fields  -- routers/feedback.py feedback_given; a DICT of the
#                          developer's typed intent/why/alternatives/gotchas
#                          prose, so the exemption below skips its WHOLE
#                          value subtree, not just direct string values
#   question           -- capture/conversation_feedback.py question_asked;
#                          capture/inquiry.py twin_question_asked
#   twin_answer        -- capture/conversation_feedback.py twin_answered
#   correction         -- capture/conversation_feedback.py correction_given
#   answer_text        -- capture/inquiry.py developer_answered, the
#                          developer's verbatim Discord DM reply
#
# This set is a CONTRACT with the builders above: a new dual-write site that
# invents a new content key and does not add it here starts silently
# dropping that content again -- the precise bug this change fixes.
_VERBATIM_CONTENT_FIELDS = frozenset(
    {
        "message",
        "subject",
        "body",
        "diff",
        "twin_think",
        "twin_hypothesis",
        "free_text",
        "structured_fields",
        "question",
        "twin_answer",
        "correction",
        "answer_text",
    }
)

# `apply_diff_depth`'s truncating output values — a live-serving prompt-fit
# concern that must never reach the permanent record.
_TRUNCATING_DIFF_DEPTHS = frozenset({"truncated", "files_only", "summary"})

__all__ = [
    "SCHEMA_VERSION",
    "EVENT_KINDS",
    "SOURCES",
    "deterministic_event_id",
    "build_raw_event",
    "assert_raw_event_shape",
]


def deterministic_event_id(event_kind: str, stable_key: str) -> str:
    """Return a deterministic event id for (event_kind, stable_key).

    uuid5 over a fixed namespace + a stable string — NEVER uuid4. Two calls
    with identical arguments, in two separate processes, return the same
    string (mirrors `training/build_commit_corpus.py::build_row`'s
    `uuid.uuid5(uuid.NAMESPACE_URL, ...)` idiom exactly), so a re-run of the
    git backfill (plan 07-04) is byte-identical.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{event_kind}:{stable_key}"))


def build_raw_event(
    dev_id: str,
    event_kind: str,
    source: str,
    payload: dict,
    *,
    event_id: str,
    ts: str,
) -> dict:
    """Build the raw-event envelope in insertion order (schema_version,
    event_id, dev_id, event_kind, ts, source, payload).

    `json.dumps` is called WITHOUT `sort_keys` on the append path (mirroring
    `FsCorpusStore.append_training_row`), so this insertion order IS the
    on-disk order. `event_id`/`ts` are required keyword-only arguments with
    no default — this builder never invents either.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "dev_id": dev_id,
        "event_kind": event_kind,
        "ts": ts,
        "source": source,
        "payload": payload,
    }


def _walk_for_forbidden_keys(node) -> str | None:
    """Recursively walk `node` (dicts inside lists inside dicts, any depth)
    and return the first forbidden key name found ('messages' or 'role'), or
    None if none is present."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("messages", "role"):
                return key
            found = _walk_for_forbidden_keys(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _walk_for_forbidden_keys(item)
            if found is not None:
                return found
    return None


def _walk_for_forbidden_substring(node) -> str | None:
    """Recursively walk every string value in `node` (dicts inside lists
    inside dicts, any depth) and return the first `_FORBIDDEN_SUBSTRINGS`
    member found inside it, or None if none is present.

    Any dict key in `_VERBATIM_CONTENT_FIELDS` is skipped entirely -- the
    WHOLE value subtree under that key, not just a direct string value --
    because that key holds verbatim developer/twin text (quick-260811-nqg).
    `_walk_for_forbidden_keys` has no such exemption and keeps descending
    into every subtree, content included: a `messages`/`role` key is ChatML
    STRUCTURE wherever it sits, while a scaffolding tag inside a diff is
    only a character sequence in someone's source file."""
    if isinstance(node, str):
        for substring in _FORBIDDEN_SUBSTRINGS:
            if substring in node:
                return substring
        return None
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _VERBATIM_CONTENT_FIELDS:
                continue
            found = _walk_for_forbidden_substring(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _walk_for_forbidden_substring(item)
            if found is not None:
                return found
    return None


def assert_raw_event_shape(event: dict) -> None:
    """The raw-purity structural guard. Raises AssertionError naming the
    offending field/reason. Enforced in this order:

    1. Envelope shape: schema_version/event_kind/source, non-empty
       event_id/dev_id/ts strings, payload is a dict.
    2. No ChatML structure: no 'messages' or 'role' key at any nesting depth
       -- UNQUALIFIED, no exemption, not even inside a `_VERBATIM_CONTENT_
       FIELDS` subtree such as `structured_fields`. A `messages`/`role` key
       is ChatML STRUCTURE wherever it appears.
    3. No ChatML prompt scaffolding in the envelope's structural/metadata
       fields: no <think>/<code>/<question> tags or the chat-template's
       <|im_start|> marker in any string value, any depth -- EXCEPT inside a
       `_VERBATIM_CONTENT_FIELDS` key's value subtree (quick-260811-nqg),
       which is the developer's or the twin's own verbatim text and must
       survive unscanned. This is the asymmetry with rule 2: a scaffolding
       tag inside a diff is only a character sequence in someone's source
       file, never ChatML structure, so content is exempt from THIS rule
       but never from rule 2.
    4. No depth-truncated diff text: payload['diff_depth'] must never be a
       truncating value; a commit_observed payload carrying `sha` must also
       carry a non-empty `diff`.
    """
    assert event.get("schema_version") == SCHEMA_VERSION, (
        f"schema_version must be {SCHEMA_VERSION}, got {event.get('schema_version')!r}"
    )
    assert event.get("event_kind") in EVENT_KINDS, (
        f"event_kind {event.get('event_kind')!r} is not a known EVENT_KINDS member"
    )
    assert event.get("source") in SOURCES, f"source {event.get('source')!r} is not a known SOURCES member"
    for field in ("event_id", "dev_id", "ts"):
        value = event.get(field)
        assert isinstance(value, str) and value, f"{field} must be a non-empty string"

    payload = event.get("payload")
    assert isinstance(payload, dict), "payload must be a dict"

    forbidden_key = _walk_for_forbidden_keys(payload)
    assert forbidden_key is None, f"payload contains forbidden ChatML key {forbidden_key!r}"

    forbidden_substring = _walk_for_forbidden_substring(payload)
    assert forbidden_substring is None, (
        f"payload contains forbidden ChatML scaffolding substring {forbidden_substring!r}"
    )

    diff_depth = payload.get("diff_depth")
    assert diff_depth not in _TRUNCATING_DIFF_DEPTHS, (
        f"payload['diff_depth'] must not be a truncating value, got {diff_depth!r}"
    )

    if event.get("event_kind") == "commit_observed" and payload.get("sha"):
        assert payload.get("diff"), "commit_observed payload carrying 'sha' must also carry a non-empty 'diff'"
