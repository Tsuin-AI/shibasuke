"""The answer-derived sibling of `capture.inquiry.enqueue_question_for_commit`
(quick task 260814-8re).

Kai (`k2`) has no git repo wired, so the twin's only enqueue path has never
fired for him once -- but he has produced a genuinely rich corpus the OTHER
way: 18 `correction_given` events plus 2 `developer_answered`, his own words
about a Java charger TCP gateway. This module reads those already-captured
answers out of `store.list_raw_events(dev_id)` and turns them into ordinary
`pending` question records that ride the EXISTING state machine, pacing
gate, turn-taking gate, quiet hours, channel delivery, reply matching and
raw-event dual-write completely unchanged. It adds NOTHING to delivery or
pacing.

THE ANCHOR IS THE GROUNDING TOKEN. In the commit path the short sha is what
`generate_question` checks a cleaned candidate against: a candidate that
does not name the short sha is treated as UNGROUNDED and replaced by the
authored fallback. An answer has no sha, so `extract_anchor` lifts a
concrete term out of the developer's OWN words -- `Crc16Util`, `sessions`,
`SND_0x08_START` -- deterministically, by ordered regex tiers, and
`generate_answer_followup` enforces the identical containment discipline
against it. A candidate that does not name the anchor falls back to an
authored template that does. An answer from which no anchor can be
extracted enqueues NOTHING -- there is no other gate that would catch an
ungrounded generic probe, because `inquiry._clean_question` validates
SHAPE, not GROUNDING.

THE ANCHOR MUST NAME A DECISION, NOT BE A VALUE: a class, method, constant,
file or config name, never a numeric literal or a raw byte value. This was
learned from a live acceptance run in which a CRC field value out of a
worked frame-decode example (`92D3`) was selected as the published subject
of a question.

MODEL REALITY, stated plainly and not designed around: this runs on the
LOCAL SmolLM3-3B on an UNTRAINED STUB adapter (`TWIN_ADAPTER_PATH_K2`,
registered purely so generation stops raising). `big_brain_enabled()` is
OFF and stays off; nothing here reads `TWIN_BRAIN_BASE_URL`.
`inquiry._clean_question` catches MALFORMED questions (multi-question,
over-length, yes/no openers, diff-restating openers) and cannot catch
SHALLOW ones. The anchor rule, the informativeness floor, the authored
fallbacks, the render-time experimental label
(`capture.inquiry._EXPERIMENTAL_TAG`) and his own corrections are the
mitigation the user chose in place of an operator review queue.

Import discipline inherited from `capture/seed_questions.py`: no Discord
import, no model import at module level (`capture.inference.
generate_completion` is resolved lazily, function-level, inside
`generate_answer_followup` only when not injected), and
`storage.provider.get_store` is resolved lazily inside `main` only, never
at import time.

This module is reached ONLY by its operator CLI below -- it is not wired
into `sweep_due_questions`, `deliver_due_questions` or `handle_owner_reply`
-- so a generation failure, a store hiccup, or a malformed raw event cannot
break capture or answering by construction. The CLI defaults to a DRY RUN:
`--enqueue` is required to persist anything, because this is a brand-new
experimental generator pointed at a live team channel with a real departing
developer on the other end.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone

from capture import inquiry

# --- Anchor extraction: constants and filters --------------------------------

# General length bounds for every tier except "fenced" (which uses its own,
# tighter floor below -- a fence marks everything inside it indiscriminately,
# including loop variables, so it needs a higher bar to be worth surfacing).
_ANCHOR_MIN_CHARS = 3
_ANCHOR_MAX_CHARS = 48
_FENCED_ANCHOR_MIN_CHARS = 5

# Tokens that survive a tier's regex but are never a useful anchor: Java/
# Python keywords a fenced code block leaks as bare identifiers, plus
# doc/protocol noise, plus common English a fence or a loose sentence can
# leak. Single lowercased tokens only -- a multi-segment CONSTANT_CASE or
# PascalCase anchor is never accidentally caught by this set.
_ANCHOR_STOPWORDS = frozenset(
    {
        # Java/Python keywords
        "public", "private", "protected", "static", "final", "void", "class",
        "interface", "return", "import", "package", "extends", "implements",
        "throws", "throw", "catch", "finally", "string", "integer", "boolean",
        "null", "true", "false", "new", "this", "super", "while", "break",
        "continue", "switch", "default", "print", "println", "int", "long",
        "byte", "self", "def",
        # doc/protocol noise
        "todo", "fixme", "note", "http", "https", "json", "yaml", "readme",
        "license",
        # common English a fenced block or loose sentence can leak
        "the", "and", "but", "for", "with", "that", "from", "into", "when",
        "then", "than", "you", "not",
    }
)

# BEST-EFFORT DEFENCE IN DEPTH, not a secret scanner (T-8re-01): an anchor is
# lifted VERBATIM into a team-visible channel message, so a credential-shaped
# token in his answer must never become the published subject of a question.
_SECRET_ANCHOR_PREFIX_RE = re.compile(
    r"(?i)^(?:akia|asia|sk-|ghp_|gho_|ghu_|ghs_|github_pat_|xox[baprs]-|aiza|hf_|-----begin)"
)
_HAS_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def _is_secret_shaped(token: str) -> bool:
    """True for a credential-prefixed token, or a >=24-char mixed
    alphanumeric run with no separator (`_`, `-`, `.`, `/`) -- the second
    rule catches unprefixed high-entropy tokens the prefix regex alone would
    miss. Best-effort, not exhaustive."""
    if _SECRET_ANCHOR_PREFIX_RE.match(token):
        return True
    if len(token) >= 24:
        has_letter = any(c.isalpha() for c in token)
        has_digit = any(c.isdigit() for c in token)
        no_separator = not any(c in "_-./" for c in token)
        if has_letter and has_digit and no_separator:
            return True
    return False


# BEST-EFFORT DEFENCE IN DEPTH, ALSO NOT A SECRET SCANNER (T-bw0-01): an
# anchor is lifted VERBATIM into a team-visible channel message, so it must
# plausibly NAME A DECISION (a class, method, constant, file or config
# name) rather than BE A VALUE. The live acceptance run selected a CRC
# field VALUE out of a worked frame-decode example (`92D3`) as the
# published subject of a question -- this filter is the fix for that
# measured defect, not a hypothetical hardening.
_NUMERIC_LITERAL_RE = re.compile(r"^0[xXbB][0-9A-Fa-f]+[lLuU]*$")
_DIGIT_RUN_RE = re.compile(r"^[0-9]+$")
_HEX_RUN_RE = re.compile(r"^[0-9A-Fa-f]+$")
_UPPER_HEX_RUN_RE = re.compile(r"^[0-9A-F]+$")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_MAX_UPPER_HEX_VALUE_CHARS = 8


def _is_value_shaped(token: str) -> bool:
    """True when `token` plausibly names a VALUE rather than a DECISION.

    Every rule below examines the WHOLE token and never a segment -- that
    is precisely what protects `SND_0x08_START`, whose underscores and
    non-hex letters mean no rule can match it.

    1. `_NUMERIC_LITERAL_RE` matches -- an explicit numeric literal.
       Catches `0x11`, `0xFFFF`, `0b1010`, `0xFFL`.
    2. `_DIGIT_RUN_RE` matches -- a pure digit run. Catches `1234`, `0080`.
       Belt and braces: `anchor_candidates` already requires an ASCII
       letter, so this rule is defence in depth against a future
       relaxation of that requirement, not the primary gate.
    3. `_HEX_RUN_RE` matches AND `_HAS_DIGIT_RE` finds a digit -- an
       all-hex-alphabet run carrying at least one digit. Catches `92D3`,
       `FF00`, `ABCD1234`, `DEAD00`. The required digit is what keeps
       ordinary words made only of hex letters (`cafe`, `add`, `face`)
       out of this rule.
    4. `_UPPER_HEX_RUN_RE` matches AND the token is at most
       `_MAX_UPPER_HEX_VALUE_CHARS` long -- a short ALL-CAPS hex run,
       which in this corpus is always a frame byte value. Catches `FE`,
       `CAFE`, `DEADBEEF`, `AB`. One known and accepted cost: a
       hypothetical all-caps identifier made only of the letters A-F
       would be rejected. NONE of his real protocol field names is
       affected, because SOP, LEN, SERIAL, CTR, CHILD, CMD, DATA, CRC,
       REC and SND each contain at least one letter outside the hex
       alphabet -- that is the property this rule leans on.
    """
    if _NUMERIC_LITERAL_RE.match(token):
        return True
    if _DIGIT_RUN_RE.match(token):
        return True
    if _HEX_RUN_RE.match(token) and _HAS_DIGIT_RE.search(token):
        return True
    if _UPPER_HEX_RUN_RE.match(token) and len(token) <= _MAX_UPPER_HEX_VALUE_CHARS:
        return True
    return False


# Ordered tuple of (tier_name, pattern, group). The ORDER IS THE DESIGN --
# `extract_anchor` selects tier index ascending first, so an earlier tier
# always beats a later one regardless of anything else.
_ANCHOR_TIERS: tuple[tuple[str, "re.Pattern[str]", int], ...] = (
    # 1. inline -- a single-backtick span, and only when the WHOLE span is
    #    one whitespace-free token. He marked it himself; that is the
    #    strongest intent signal available, and it is why `sessions` is
    #    reachable at all.
    ("inline", re.compile(r"(?<!`)`([^`\s]+)`(?!`)"), 1),
    # 2. constant -- CONSTANT_CASE. The segments deliberately allow
    #    lowercase (`[A-Za-z0-9]`, not `[A-Z0-9]`): a strict all-caps segment
    #    rejects `SND_0x08_START`, a real golden-frame constant in his
    #    corpus.
    ("constant", re.compile(r"\b[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"), 0),
    # 3. pascal -- an INTERNAL capital hump is required (a second
    #    `[A-Z][A-Za-z0-9]*` group after the first), which is what keeps
    #    sentence-initial words and bare proper nouns out. Known cost,
    #    stated: `Netty` (no internal hump) is excluded.
    ("pascal", re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+\b"), 0),
    # 4. path -- a source-file-shaped path/filename.
    (
        "path",
        re.compile(
            r"\b[\w./-]*\w+\.(?:java|py|ts|tsx|js|json|xml|ya?ml|md|sql|sh|gradle|properties)\b"
        ),
        0,
    ),
    # 5. call -- `Owner.member(`. The required trailing `(` is what stops
    #    a capitalised owner followed by a sentence-initial word right after
    #    a period from being misread as a member access.
    ("call", re.compile(r"\b([A-Z][A-Za-z0-9_]+\.[a-z][A-Za-z0-9_]*)\s*\("), 1),
    # 6. separated -- lowercase, hyphen/underscore joined, TWO separators
    #    minimum: one separator would admit ordinary hyphenated English
    #    (`half-done`, `well-known`).
    ("separated", re.compile(r"\b[a-z][a-z0-9]*(?:[_-][a-z0-9]+){2,}\b"), 0),
    # 7. fenced -- any bare identifier harvested from inside a triple-
    #    backtick fence. LAST because a fence marks everything inside it
    #    indiscriminately, including loop variables.
    ("fenced", re.compile(r"[A-Za-z_][A-Za-z0-9_]*"), 0),
)

# Matches a fenced code block (with or without a language tag on the opening
# fence), capturing its inner text. Used both to harvest the "fenced" tier's
# tokens and, in `score_answer_informativeness`, to detect a code block at
# all.
_FENCE_BLOCK_RE = re.compile(r"```(?:[^\n`]*\n)?(.*?)```", re.DOTALL)


def anchor_candidates(answer_text: str) -> dict[str, list[str]]:
    """Tier name -> first-occurrence-ordered UNIQUE token list, after the
    length bounds, the stopword filter, the secret filters, the
    value-shape filter (`_is_value_shaped` -- a numeric literal, a digit
    run, or a short hex-alphabet run cannot be an anchor), and a
    requirement that the token contain at least one ASCII letter.

    Deduplicated with `dict.fromkeys`, never a `set`: `set` iteration order
    is PYTHONHASHSEED-dependent, and this function must be reproducible
    across processes.

    Note: the value-shape filter also slightly reduces the `identifiers`
    component of `score_answer_informativeness` (which counts distinct
    candidates across all tiers). Measured during planning: ZERO change
    for every existing test fixture, because the value-shaped tokens in
    them were already excluded by the fenced tier's leading-letter
    requirement or its 5-character floor.
    """
    text = answer_text or ""
    fenced_text = "\n".join(m.group(1) for m in _FENCE_BLOCK_RE.finditer(text))

    candidates: dict[str, list[str]] = {}
    for tier_name, pattern, group in _ANCHOR_TIERS:
        substrate = fenced_text if tier_name == "fenced" else text
        min_chars = _FENCED_ANCHOR_MIN_CHARS if tier_name == "fenced" else _ANCHOR_MIN_CHARS

        tokens: list[str] = []
        for match in pattern.finditer(substrate):
            token = match.group(group)
            if not token:
                continue
            if not (min_chars <= len(token) <= _ANCHOR_MAX_CHARS):
                continue
            if not _HAS_ASCII_LETTER_RE.search(token):
                continue
            if token.lower() in _ANCHOR_STOPWORDS:
                continue
            if _is_secret_shaped(token):
                continue
            # Filtering HERE, at the candidate level -- not in
            # `extract_anchor` -- is what makes a rejected token fall
            # through to the next candidate and then the next tier in the
            # EXISTING precedence order, and what makes an answer with
            # nothing decision-shaped left return `(None, "")` rather than
            # abort extraction entirely.
            if _is_value_shaped(token):
                continue
            tokens.append(token)
        candidates[tier_name] = list(dict.fromkeys(tokens))
    return candidates


def extract_anchor(answer_text: str) -> tuple[str | None, str]:
    """Return `(anchor, tier_name)`, or `(None, "")` when nothing survives
    every tier's filters.

    Selection key, in order: tier index ascending, then occurrence count in
    the FULL answer text descending (the term he keeps coming back to wins
    within a tier), then first-occurrence index ascending, then the token
    lexicographically. Every component is a total order over deterministic
    values, so two calls on the same input always return the same anchor.
    """
    text = answer_text or ""
    candidates = anchor_candidates(text)

    best_key: tuple | None = None
    best_token: str | None = None
    best_tier = ""
    for tier_index, (tier_name, _pattern, _group) in enumerate(_ANCHOR_TIERS):
        for token in candidates.get(tier_name, []):
            occurrence_count = text.count(token)
            first_index = text.find(token)
            key = (tier_index, -occurrence_count, first_index, token)
            if best_key is None or key < best_key:
                best_key = key
                best_token = token
                best_tier = tier_name

    if best_token is None:
        return None, ""
    return best_token, best_tier


# --- Answer informativeness scoring -------------------------------------------

# Lines whose first non-space characters mark them as a bullet or a numbered
# item -- the "structure" scoring component. Mirrors
# `seed_questions._BULLET_OR_NUMBER_RE`.
_ENUM_LINE_RE = re.compile(r"^(?:[-*•]|\d+[.)])")

# The single tuning knob below which an answer is not worth following up.
# Deliberately a module constant, NOT a new env var: the dry-run CLI prints
# every score so the operator calibrates by reading, and `--min-score`
# overrides it for one invocation.
_ANSWER_SCORE_FLOOR = 1.0


def score_answer_informativeness(answer_text: str) -> tuple[float, dict]:
    """The answer-shaped analogue of `inquiry.score_commit_informativeness`:
    four named additive components, deterministic plain arithmetic (no
    clock, no randomness), `(round(score, 4), signals)`, capped at 5.5.

    - `length`: `min(len(text) / 1200, 1.0) * 2.0`.
    - `identifiers`: `min(distinct_anchor_candidates / 5, 1.0) * 1.5`, the
      count being the total distinct tokens across ALL tiers from
      `anchor_candidates`.
    - `code`: `1.0` when the text holds a triple-backtick fence or at least
      two inline (single-backtick) spans, else `0.0`.
    - `structure`: `min(enumerated_lines / 4, 1.0) * 1.0`.

    Worked numbers from his real corpus: a 23-character non-answer like
    "The start flag is `FE`." scores ~0.04 (below `_ANSWER_SCORE_FLOOR`);
    the 1888-character frame-decode answer saturates length, identifiers
    and code.
    """
    text = answer_text or ""
    chars = len(text)

    length = min(chars / 1200, 1.0) * 2.0

    candidates = anchor_candidates(text)
    distinct_anchors = len({token for tokens in candidates.values() for token in tokens})
    identifiers = min(distinct_anchors / 5, 1.0) * 1.5

    has_code_block = bool(_FENCE_BLOCK_RE.search(text))
    inline_span_count = len(_ANCHOR_TIERS[0][1].findall(text))
    code = 1.0 if has_code_block or inline_span_count >= 2 else 0.0

    enumerated_lines = sum(1 for line in text.splitlines() if _ENUM_LINE_RE.match(line.strip()))
    structure = min(enumerated_lines / 4, 1.0) * 1.0

    score = round(length + identifiers + code + structure, 4)
    signals = {
        "length": round(length, 4),
        "identifiers": round(identifiers, 4),
        "code": round(code, 4),
        "structure": round(structure, 4),
        "chars": chars,
        "distinct_anchors": distinct_anchors,
        "enumerated_lines": enumerated_lines,
        "has_code_block": has_code_block,
    }
    return score, signals


# --- Grounded question generation ---------------------------------------------

_ANSWER_EXCERPT_MAX_CHARS = 2000  # matches inquiry._DIFF_EXCERPT_MAX_CHARS

_ANSWER_FOLLOWUP_SYSTEM_PROMPT = (
    "The developer has already explained the thing below, in his own words. "
    "Ask EXACTLY ONE follow-up probe about the DECISION behind it: what he "
    "was WEIGHING, what he TRIED AND REJECTED before landing here, or what "
    "would TRIP UP the next person who touches it. Never ask him to repeat "
    "something already present below. Never ask a yes/no or leading "
    "question -- he must not be able to answer in one word. Name the anchor "
    "term exactly as it is spelled below. One sentence, under 200 "
    "characters, ending in a question mark. Output the question only."
)


def build_answer_question_messages(
    anchor: str, answer_excerpt: str, asked_question: str = ""
) -> list[dict]:
    """Two-message ChatML list. The user turn is `anchor: {anchor}`, then
    `he was answering: {asked_question}` ONLY when non-empty, then
    `his answer:\n{excerpt}` truncated to `_ANSWER_EXCERPT_MAX_CHARS`.

    `asked_question` is a QUESTION TEXT and never a `topic_key` -- handing a
    routing key to a drafter is precisely the defect quick task 260814-723
    removed, and this module must not re-open that door from the other
    side.
    """
    excerpt = (answer_excerpt or "")[:_ANSWER_EXCERPT_MAX_CHARS]
    parts = [f"anchor: {anchor}"]
    if asked_question:
        parts.append(f"he was answering: {asked_question}")
    parts.append(f"his answer:\n{excerpt}")
    return [
        {"role": "system", "content": _ANSWER_FOLLOWUP_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


# Weighing / rejected / trip-up, in that order -- the same probe names the
# system prompt uses. `{anchor}` is the ONLY load-bearing substitution:
# `generate_answer_followup` treats a candidate that doesn't contain it as
# ungrounded. Each opens with "On {anchor} -- " so no member of
# `inquiry._CLOSED_OPENERS` or `inquiry._REJECTED_OPENERS` can ever be the
# first token, and each carries exactly one question mark.
_ANSWER_FALLBACK_TEMPLATES = (
    "On {anchor} -- what were you weighing when you decided to handle it "
    "this way, and what should whoever inherits it know?",
    "On {anchor} -- what approach did you try and reject before landing "
    "here?",
    "On {anchor} -- what would trip up the next person who touches this "
    "without knowing what you know?",
)


# RETAINED DELIBERATELY as a reference and a negative control (quick task
# 260814-bw0): this is what an authored teach-back probe looks like, and
# two tests still pin its wording. It is NOT reachable from the enqueue
# path -- `generate_answer_followup` now returns `None` on rejection
# instead of calling this -- and an ast.walk test asserts zero call sites
# of this function in this module.
def _answer_fallback_question(anchor: str) -> str:
    """Deterministic, teach-back-framed fallback text. Kept as a reference
    template only; not called from anywhere in this module.

    Selected by `sum(ord(c) for c in anchor) % 3`, never `hash()`: `hash()`
    on a `str` is PYTHONHASHSEED-randomised, so the same anchor would draw a
    different probe in a different process, and the whole point of a
    deterministic fallback is that it is reproducible.
    """
    index = sum(ord(c) for c in anchor) % 3
    text = _ANSWER_FALLBACK_TEMPLATES[index].format(anchor=anchor)
    return text[: inquiry._MAX_QUESTION_CHARS]


def generate_answer_followup(
    anchor: str, answer_text: str, *, asked_question: str = "", generate=None
) -> str | None:
    """Produce a grounded, single follow-up question for this answer, or
    `None` when nothing usable was produced.

    SILENCE IS BETTER THAN BOILERPLATE on this path. The live acceptance
    run put 7 of the top 9 generated questions on the authored generic
    template, and on a data-literal anchor the template produced a
    published-shaped probe about a checksum value (`On 92D3 -- what
    approach did you try and reject before landing here?`). The caller
    distinguishes no-question from a question by the `None` sentinel and
    never by inspecting text. On his real corpus this reduces yield to
    roughly 2 questions from 20 answers -- the intended trade: low volume,
    every one worth his time.

    Resolves `generate` lazily from `capture.inference.generate_completion`
    when not injected, calls it inside a try/except that catches Exception
    (including the RuntimeError `generate_completion` raises when no model
    is loaded), then runs the result through `inquiry._clean_question`.
    Every rejection or exception is logged, exactly once, to stderr,
    naming the anchor and the reason (`generator-unavailable` when the
    call raised or returned falsy, `malformed` when `_clean_question`
    rejected a non-empty candidate, `ungrounded` when a cleaned candidate
    failed the containment check).

    The ONE deliberate deviation from `inquiry.generate_question`: this
    containment check is case-INSENSITIVE. A sha is a literal token, so
    `generate_question` compares it exactly; an identifier gets
    case-mangled by a 3B, and a case-variant mention (`crc16util` for
    `Crc16Util`) still proves the model read his answer -- grounding is the
    property being enforced, not spelling.
    """
    gen = generate
    if gen is None:
        from capture.inference import generate_completion

        gen = generate_completion

    raw: str | None = None
    try:
        messages = build_answer_question_messages(anchor, answer_text, asked_question)
        raw = gen(messages)
    except Exception:  # noqa: BLE001 - no model loaded, network error, etc.
        raw = None

    if not raw:
        reason = "generator-unavailable"
        cleaned: str | None = None
    else:
        cleaned = inquiry._clean_question(raw)
        if cleaned is None:
            reason = "malformed"
        elif anchor.lower() not in cleaned.lower():
            reason = "ungrounded"
            cleaned = None
        else:
            reason = ""

    if cleaned is None:
        print(
            f"[followup] anchor={anchor!r} -- DROPPED ({reason}); nothing enqueued for "
            "this source",
            file=sys.stderr,
        )
        return None
    return cleaned


# --- Reading his already-captured answers off the raw-event stream -----------

# Both payload keys are already in `capture.raw_event._VERBATIM_CONTENT_
# FIELDS`, so both hold his untouched words.
_SOURCE_EVENT_KINDS = {"developer_answered": "answer_text", "correction_given": "correction"}


def collect_answer_sources(store, dev_id: str) -> list[dict]:
    """Read `store.list_raw_events(dev_id)` inside try/except -> `[]`, keep
    only `developer_answered` and `correction_given` events, and return
    `{"event_id", "event_kind", "ts", "answer_text", "asked_question"}`
    NEWEST FIRST (reverse of write order -- the freshest ground is the most
    likely to be still in his head).

    `asked_question` is resolved best-effort from the SAME event list and
    never from a second store call: a `developer_answered` event's `qid`
    matches a `twin_question_asked` event's payload `qid`; a
    `correction_given` event's payload `question_ref` matches a
    `question_asked` event's `event_id` or that event's payload
    `source_ref`. Empty string on any miss.
    """
    try:
        events = store.list_raw_events(dev_id)
    except Exception:  # noqa: BLE001 - a store hiccup must degrade to no sources
        return []

    question_by_qid: dict[str, str] = {}
    question_asked_by_ref: dict[str, str] = {}
    for event in events:
        kind = event.get("event_kind")
        payload = event.get("payload") or {}
        if kind == "twin_question_asked":
            qid = payload.get("qid")
            if qid:
                question_by_qid[qid] = payload.get("question", "")
        elif kind == "question_asked":
            text = payload.get("question", "")
            event_id = event.get("event_id")
            if event_id:
                question_asked_by_ref[event_id] = text
            source_ref = payload.get("source_ref")
            if source_ref:
                question_asked_by_ref[source_ref] = text

    sources: list[dict] = []
    for event in events:
        kind = event.get("event_kind")
        payload_key = _SOURCE_EVENT_KINDS.get(kind)
        if payload_key is None:
            continue
        payload = event.get("payload") or {}
        answer_text = payload.get(payload_key) or ""
        if not answer_text:
            continue

        asked_question = ""
        if kind == "developer_answered":
            asked_question = question_by_qid.get(payload.get("qid"), "")
        elif kind == "correction_given":
            asked_question = question_asked_by_ref.get(payload.get("question_ref"), "")

        sources.append(
            {
                "event_id": event.get("event_id", ""),
                "event_kind": kind,
                "ts": event.get("ts", ""),
                "answer_text": answer_text,
                "asked_question": asked_question,
            }
        )

    sources.reverse()
    return sources


def _topic_key_for_anchor(anchor: str) -> str:
    """`f"answer:{slug}"`, or `""` when the slug is empty (the caller must
    skip the candidate in that case)."""
    slug = re.sub(r"[^a-z0-9]+", "-", anchor.lower()).strip("-")[:64].rstrip("-")
    return f"answer:{slug}" if slug else ""


def _scan_candidates(store, dev_id: str, *, floor: float) -> tuple[list[dict], dict]:
    """The shared read-and-rank pipeline: score every source, extract its
    anchor, derive its topic_key, skip anything already covered, then sort
    and rank. Never generates a question and never writes -- that is the
    caller's job (`enqueue_followups_from_answers` for the write path,
    `main`'s dry run for the print path), so this one function is the
    single place the two can never drift apart.

    Every per-source step is wrapped so one malformed event cannot end the
    scan, and every skip is printed to stderr, prefixed `[followup]` --
    silence must never be indistinguishable from success.

    Returns `(ranked_candidates, stats)`, `stats` holding `sources_seen`/
    `skipped_low_score`/`skipped_no_anchor`/`skipped_covered`.
    """
    existing = store.list_questions(dev_id)
    # The asked-ledger alone excludes `pending`, correct for the live commit
    # path and wrong for a re-runnable operator command -- a still-pending
    # follow-up must not be duplicated on the second run (mirrors
    # `seed_questions.enqueue_seed_questions`'s RD-4 reasoning). That union
    # already subsumes sticky-decline, so `inquiry.is_topic_declined` is
    # deliberately NOT called a second time.
    coverage = inquiry.already_asked_topics(existing) | {
        record.get("topic_key") for record in existing if record.get("state") == "pending"
    }

    sources = collect_answer_sources(store, dev_id)
    stats = {
        "sources_seen": len(sources),
        "skipped_low_score": 0,
        "skipped_no_anchor": 0,
        "skipped_covered": 0,
    }

    candidates: list[dict] = []
    claimed_topics: set[str] = set()
    for source in sources:
        try:
            answer_text = source.get("answer_text") or ""
            score, score_signals = score_answer_informativeness(answer_text)
            if score < floor:
                stats["skipped_low_score"] += 1
                print(
                    f"[followup] event={source.get('event_kind')} id={source.get('event_id')} "
                    f"score={score} signals={score_signals} -- BELOW FLOOR {floor}",
                    file=sys.stderr,
                )
                continue

            anchor, tier = extract_anchor(answer_text)
            if anchor is None:
                stats["skipped_no_anchor"] += 1
                print(
                    f"[followup] event={source.get('event_kind')} id={source.get('event_id')} "
                    f"score={score} signals={score_signals} -- NO ANCHOR",
                    file=sys.stderr,
                )
                continue

            topic_key = _topic_key_for_anchor(anchor)
            if not topic_key or topic_key in coverage or topic_key in claimed_topics:
                stats["skipped_covered"] += 1
                print(
                    f"[followup] event={source.get('event_kind')} id={source.get('event_id')} "
                    f"anchor={anchor!r} tier={tier} -- topic {topic_key!r} already covered",
                    file=sys.stderr,
                )
                continue

            claimed_topics.add(topic_key)
            print(
                f"[followup] event={source.get('event_kind')} id={source.get('event_id')} "
                f"score={score} signals={score_signals} anchor={anchor!r} tier={tier}",
                file=sys.stderr,
            )
            candidates.append(
                {
                    "topic_key": topic_key,
                    "anchor": anchor,
                    "anchor_tier": tier,
                    "selection_score": score,
                    "score_signals": score_signals,
                    "sha": "",  # every answer candidate is sha-less; see the tie-break note below
                    "source": source,
                }
            )
        except Exception as exc:  # noqa: BLE001 - one malformed source must not end the scan
            print(
                f"[followup] source {source.get('event_id', '?')!r} failed: {type(exc).__name__}",
                file=sys.stderr,
            )
            continue

    # Pre-sort by topic_key ascending, THEN hand to inquiry.rank_question_
    # candidates: that ranker tie-breaks on `sha`, every answer candidate
    # has `sha == ""`, and Python's sort is stable -- so this pre-sort is
    # what makes equal scores deterministic. Do NOT put a fake value in
    # `sha` to influence the tie-break.
    candidates.sort(key=lambda c: c["topic_key"])
    ranked = inquiry.rank_question_candidates(candidates)
    return ranked, stats


def _questions_for_candidates(ranked: list[dict], *, limit: int, generate=None) -> list[dict]:
    """Generate a follow-up question for each of the top `limit` entries of
    `ranked`, in rank order. NEVER writes -- this is the single generation
    step both the dry run and `--enqueue` share (via `main` and
    `enqueue_followups_from_answers` respectively), so the previewed text
    and the enqueued text can never be two samples from a stochastic model.

    Returns `[{**candidate, "question": <str or None>}, ...]`. Each
    candidate is individually wrapped in try/except so one failure yields
    `question: None` plus a `[followup]` stderr line and never ends the
    run.
    """
    generated: list[dict] = []
    for candidate in ranked[:limit]:
        question: str | None = None
        try:
            source = candidate["source"]
            question = generate_answer_followup(
                candidate["anchor"],
                source.get("answer_text") or "",
                asked_question=source.get("asked_question") or "",
                generate=generate,
            )
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop the run
            print(
                f"[followup] candidate topic={candidate.get('topic_key')!r} anchor="
                f"{candidate.get('anchor')!r} -- generation failed: {type(exc).__name__}",
                file=sys.stderr,
            )
            question = None
        generated.append({**candidate, "question": question})
    return generated


def _write_questions(store, dev_id: str, generated: list[dict], *, now: datetime) -> list[dict]:
    """Persist a `pending` record for every entry of `generated` whose
    `question` is not `None`; skip and log (to stderr) the rest. NEVER
    generates -- `question` is read off each entry exactly as
    `_questions_for_candidates` produced it.

    Each written record has `sha == "" `/`repo == ""` (plan 07-08 RD-1: a
    commit-less question is a normal record with an overridden topic_key,
    never a faked commit) -- that emptiness is exactly what routes it to
    `inquiry.build_sop_text`'s headerless branch and `inquiry.
    fallback_skill_name`'s slug branch. `origin` is added HERE, on the
    already-built base record, rather than as a new keyword-only parameter
    on `build_question_record`: a parameter there would put an `origin` key
    on every commit-derived and seeded record too, and the commit path's
    record output must stay byte-identical.
    """
    written: list[dict] = []
    for candidate in generated:
        question = candidate.get("question")
        if question is None:
            print(
                f"[followup] topic={candidate.get('topic_key')!r} anchor="
                f"{candidate.get('anchor')!r} -- NOT ENQUEUED (question dropped)",
                file=sys.stderr,
            )
            continue
        try:
            source = candidate["source"]
            selection_signals = {
                "answer_followup": True,
                "anchor": candidate["anchor"],
                "anchor_tier": candidate["anchor_tier"],
                "source_event_id": source.get("event_id", ""),
                "source_event_kind": source.get("event_kind", ""),
                "score_signals": candidate["score_signals"],
            }
            base = inquiry.build_question_record(
                dev_id,
                "",
                "",
                question,
                now=now,
                changed_files=[],
                selection_score=candidate["selection_score"],
                selection_rank=candidate["selection_rank"],
                selection_signals=selection_signals,
                topic_key=candidate["topic_key"],
            )
            record = {**base, "origin": inquiry._ORIGIN_ANSWER_FOLLOWUP}
            written.append(store.put_question(dev_id, record))
            # Moved to stderr (quick task 260814-bw0): this line used to go
            # to stdout, which is the only reason `--enqueue` did not
            # already emit exactly one clean JSON line on stdout.
            print(
                f"[followup] enqueued qid={record['qid']} topic={candidate['topic_key']!r} "
                f"anchor={candidate['anchor']!r}",
                file=sys.stderr,
            )
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop the run
            print(
                f"[followup] candidate topic={candidate.get('topic_key')!r} failed to "
                f"enqueue: {type(exc).__name__}",
                file=sys.stderr,
            )
            continue

    return written


def enqueue_followups_from_answers(
    store,
    dev_id: str,
    *,
    now: datetime,
    limit: int = 1,
    min_score: float | None = None,
    generate=None,
) -> list[dict]:
    """Enqueue up to `limit` fresh `pending` follow-up records, highest
    score first, and return the list written (empty when nothing was
    written).

    `limit` bounds how many top-ranked candidates are ATTEMPTED, not how
    many records are written: a dropped question writes nothing and the
    run does not reach further down the list to make up the count.
    Interpreting `limit` as a write count would make a `--limit N` preview
    and a `--limit N` write cover different depths of the ranked list --
    exactly the drift the shared three-step composition below exists to
    remove.

    Just the gate check plus the three shared steps -- `_scan_candidates`
    -> `_questions_for_candidates` -> `_write_questions` -- so this
    function and `main`'s dry run can never drift apart. `main` composes
    the same three steps itself rather than calling this function, which
    is what keeps generation to exactly one pass per invocation.
    """
    if not inquiry.get_inquisitive_enabled():
        return []

    floor = _ANSWER_SCORE_FLOOR if min_score is None else min_score
    ranked, _stats = _scan_candidates(store, dev_id, floor=floor)
    generated = _questions_for_candidates(ranked, limit=limit, generate=generate)
    return _write_questions(store, dev_id, generated, now=now)


# --- Operator CLI --------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    now: datetime | None = None,
    store=None,
    generate=None,
) -> dict:
    """CLI entry point. `now`/`store`/`generate` are keyword-only test
    seams, never CLI flags; `store` is resolved lazily from
    `storage.provider.get_store` only when not injected.

    DEFAULT IS DRY RUN -- this inverts `seed_questions.main`'s
    write-by-default, deliberately: this is a brand-new experimental
    generator pointed at a live team channel and a real departing
    developer. In dry run (the default), the pipeline is walked, questions
    are GENERATED (not merely ranked) for the top `--limit` candidates, and
    the exact text that would be enqueued is PRINTED to stderr alongside
    every source's score/signals/anchor/skip-reason -- and nothing is
    written. `--limit` bounds how many top-ranked candidates are ATTEMPTED
    in BOTH modes, so a dry run at a given `--limit` shows
    character-for-character what the same `--limit` with `--enqueue` would
    write. `--enqueue` is required to persist.

    Generation runs EXACTLY ONCE per invocation, via
    `_questions_for_candidates`, called unconditionally right after
    `_scan_candidates` -- this is the A3 fix; generation used to live only
    inside the `--enqueue` branch, which is why the dry run ranked
    candidates it never showed and the acceptance gate could not be run
    without committing to post. `--enqueue` then calls `_write_questions`
    with that SAME generated list, never a second generation pass. `main`
    does not call `enqueue_followups_from_answers` for the same reason:
    composing the same three helpers itself is what keeps generation to
    exactly one pass -- calling the public function and separately
    building a preview would run a stochastic model twice and print text
    that is not the text that got posted.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Read Kai's already-captured answers and preview (dry run, "
            "the default) or enqueue (--enqueue) grounded follow-up "
            "questions anchored on his own words. The dry run now "
            "GENERATES and PRINTS the exact question text that would be "
            "enqueued, and still writes nothing. --limit bounds how many "
            "top-ranked candidates are attempted in BOTH modes -- raise it "
            "(e.g. --limit 9) to preview more; a dry run at a given "
            "--limit shows character-for-character what the same --limit "
            "with --enqueue would write."
        )
    )
    parser.add_argument("--dev-id", required=True)
    parser.add_argument("--enqueue", action="store_true")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args(argv)

    now = now or datetime.now(timezone.utc)

    resolved_store = store
    if resolved_store is None:
        from storage.provider import get_store

        resolved_store = get_store()

    gate_enabled = inquiry.get_inquisitive_enabled()
    floor = _ANSWER_SCORE_FLOOR if args.min_score is None else args.min_score

    ranked, stats = _scan_candidates(resolved_store, args.dev_id, floor=floor)
    candidates_report = [
        {
            "event_id": c["source"].get("event_id", ""),
            "event_kind": c["source"].get("event_kind", ""),
            "score": c["selection_score"],
            "anchor": c["anchor"],
            "anchor_tier": c["anchor_tier"],
            "topic_key": c["topic_key"],
        }
        for c in ranked
    ]

    # Generation runs UNCONDITIONALLY, once, regardless of --enqueue -- see
    # the docstring above for why this is the fix, not an optimisation.
    generated = _questions_for_candidates(ranked, limit=args.limit, generate=generate)

    preview = []
    for c in generated:
        question = c["question"]
        preview.append(
            {
                "event_id": c["source"].get("event_id", ""),
                "event_kind": c["source"].get("event_kind", ""),
                "score": c["selection_score"],
                "anchor": c["anchor"],
                "anchor_tier": c["anchor_tier"],
                "topic_key": c["topic_key"],
                "question": question,
            }
        )
        marker = repr(question) if question is not None else "DROPPED"
        print(
            f"[followup] rank={c.get('selection_rank')} score={c['selection_score']} "
            f"anchor={c['anchor']!r} tier={c['anchor_tier']} topic={c['topic_key']!r} "
            f"-- {marker}",
            file=sys.stderr,
        )

    enqueued: list[dict] = []
    if args.enqueue and gate_enabled:
        written = _write_questions(resolved_store, args.dev_id, generated, now=now)
        enqueued = [
            {"qid": r["qid"], "topic_key": r["topic_key"], "question": r["question"]}
            for r in written
        ]

    skipped_no_question = sum(1 for c in generated if c["question"] is None)

    summary = {
        "dev_id": args.dev_id,
        "gate_enabled": gate_enabled,
        "delivery_mode": inquiry.get_inquiry_delivery_mode(),
        "dry_run": not args.enqueue,
        "min_score": floor,
        "sources_seen": stats["sources_seen"],
        "skipped_low_score": stats["skipped_low_score"],
        "skipped_no_anchor": stats["skipped_no_anchor"],
        "skipped_covered": stats["skipped_covered"],
        "candidates": candidates_report,
        "enqueued": enqueued,
        "preview": preview,
        "skipped_no_question": skipped_no_question,
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
