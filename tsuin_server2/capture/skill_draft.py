"""SOP -> SKILL.md draft, the ONE shared implementation (CAP-05 / D-11/D-12).

Moved out of `routers/skills.py` (quick task 260809-ajk) so the inquisitive
twin's owner-DM answer flow (`capture/inquiry.py`) and `POST /skills/draft`
share the exact same system prompt and generation call -- no second copy of
the prompt exists anywhere in the tree. `capture/` must not import
`routers/` (that would pull in `twin` and a model load in tests), so this
module lives here and `routers/skills.py` imports FROM it, never the other
way around.

Quick task 260814-egu added a SECOND, narrower path for the owner-DM answer
flow: `draft_skill_frontmatter` + `compose_skill_markdown`. Measured on the
live box against a real developer answer, through the already-fixed
leak-free SOP path, four regenerations of the model-written `## Procedure`
produced empty steps in all four and an INVERTED fact in the best-scoring
one -- a failure no structural validator catches, because faithfulness is
not deterministically checkable. The model is measurably good at the
one-sentence `description`/`when_to_use` (accurate, leak-free, in both
regenerations) and measurably bad at the body, so the body is now composed
in code from authored constants + the record's own `question` +
`answer_text`, and the model is confined to the three frontmatter scalars.
`draft_skill_markdown` and `DRAFT_SYSTEM_PROMPT` below are UNCHANGED and
stay the shared implementation for `POST /skills/draft`, which has no
record, no question and no separately-captured answer to compose a
deterministic body FROM.
"""

from __future__ import annotations

import re

VERBATIM_HEADING = "## Developer's own words"

# Quick task 260814-egu. Names the AUTHOR of the question section without
# attaching any provenance claim to its text -- deliberately, because the
# question's provenance genuinely varies by path: `generate_question`
# (capture/inquiry.py) writes it with the local 3B on the commit-derived
# path and only falls back to an authored template when `_clean_question`
# rejects the result, while seeded questions are authored constants. Do not
# "simplify" this heading into wording that implies the question was
# authored -- that would be true for some skills and false for others.
QUESTION_HEADING = "## The question the twin asked"

# Quick task 260814-egu, fixed by <open_question_decision> in the plan.
# ONE line, blockquote, zero substitution slots. Its scope is deliberately
# the section BENEATH it (his verbatim answer) and nothing else -- it makes
# no claim about the question above it, which is why it is emitted LAST by
# `compose_skill_markdown`, not first. See that function's emission-site
# comment for why moving this line to the top of the body would make it a
# false claim on the commit-derived path.
PROVENANCE_LINE = (
    "> The section below is the developer's own reply, quoted exactly and "
    "not summarised. No model wrote or edited it."
)

# Quick task 260814-723. This prompt is SHARED with `POST /skills/draft`
# (`routers/skills.py`), which drafts directly from a developer-typed SOP --
# not from an owner-DM answer. The clauses appended below are deliberately
# generic ("stay grounded in the developer's text, keep the specifics,
# don't repeat yourself") and correct for that endpoint too, and the output
# contract sentence above them is byte-identical, so `POST /skills/draft`
# cannot regress from this change.
#
# The last appended clause -- about not inventing subject matter from an
# identifier absent from the answer -- is defence in depth for the
# routing-key leak, not the fix for it: Task 1 already deleted `topic_key`
# from the seeded SOP at its source, and this prompt must never be trusted
# as the primary mitigation for that class of bug (a model can still be
# handed a bad input elsewhere and asked to be careful with it; that is a
# weaker guarantee than the input never containing the leak at all).
#
# `max_new_tokens` (see `draft_skill_markdown` below) is deliberately NOT
# raised here. A larger generation budget makes a 3B summarise at greater
# length, not more faithfully -- it does not, by itself, stop the model
# from dropping specifics or restating a point twice. The deterministic
# verbatim-answer append (`append_verbatim_answer`, Task 2) is the actual
# guarantee; this prompt is a best-effort improvement layered on top of it,
# not a replacement for it.
DRAFT_SYSTEM_PROMPT = (
    "You are an AI Twin drafting a reusable SKILL.md for the developer, "
    "following the Anthropic Agent Skills convention. Output ONLY the "
    "markdown file: YAML frontmatter with `name` (lowercase-hyphen, <=64 "
    "chars), `description` (<=1024 chars), and `when_to_use`, followed by a "
    "`## Procedure` section (numbered steps, each with an inline "
    "\"-- why: ...\" annotation) and a `## Rationale` section. Do not add "
    "any commentary outside the markdown file. "
    "Ground every statement strictly in the developer's own words below. "
    "Do not add facts, tools, or steps that are not present in them. "
    "Preserve their concrete specifics exactly as written -- identifiers, "
    "file and component names, the direction data flows, and any testing "
    "details -- instead of generalising them into abstract wording; those "
    "specifics are the entire value of the skill. Each numbered step must "
    "add new information: never restate the same point as two steps. Write "
    "`description` and `when_to_use` about the technical subject matter of "
    "the developer's answer -- what it is about, and when that knowledge "
    "is needed -- never about the process of being asked, and never about "
    "an identifier that appears in the input but not in the answer. Likewise, "
    "the `name` must never echo the question asked or any seed identifier: "
    "name the skill for the technical subject matter of the answer."
)

# Quick task 261020-cn8. Both prompts now also constrain `name` (it must not
# echo the question asked or a seed identifier). This is DEFENSE IN DEPTH only,
# best-effort like the rest of this prompt: the actual guarantee is the
# deterministic answer-slug in `capture.inquiry.fallback_skill_name`, which is
# authoritative for seeded (no-sha) records regardless of what the model names.

# Quick task 260814-egu. A NEW prompt, NOT a variant of DRAFT_SYSTEM_PROMPT:
# this one asks for the frontmatter block ONLY and forbids a body in as many
# words, because the measured failure is a model that keeps writing after
# the metadata (empty procedure steps, sevenfold repetition, and a factual
# inversion of the developer's own words -- see the module docstring). The
# three anti-leak clauses 260814-723 authored for DRAFT_SYSTEM_PROMPT
# (subject-matter-not-process, never an identifier absent from the answer,
# ground strictly in his words) are retained here too: they were written
# against an observed leak and are still correct for a metadata-only task.
FRONTMATTER_SYSTEM_PROMPT = (
    "You are an AI Twin writing ONLY the YAML frontmatter for a SKILL.md, "
    "following the Anthropic Agent Skills convention. Output ONLY the "
    "frontmatter block, delimited above and below by a line of three "
    "hyphens, containing `name` (lowercase-hyphen, <=64 chars), "
    "`description` (one sentence, <=1024 chars), and `when_to_use` (one "
    "sentence). Write NOTHING after the closing delimiter -- no steps, no "
    "numbered list, no `## Procedure` section, no `## Rationale` section, "
    "and no commentary of any kind. Each field is a single line. Write "
    "`description` and `when_to_use` about the technical subject matter of "
    "the developer's answer -- what it is about, and when that knowledge "
    "is needed -- never about the process of being asked, and never about "
    "an identifier that appears in the input but not in the answer. Likewise, "
    "the `name` must never echo the question asked or any seed identifier: "
    "name the skill for the technical subject matter of the answer. Ground "
    "both strictly in the developer's own words below and do not add "
    "facts, tools, or steps that are not present in them."
)

# Quick task 260814-egu. The fail-safe fallback constants for
# `resolve_frontmatter_fields`: substituted when the model's frontmatter is
# missing, empty, or over the `validate_skill_frontmatter` length ceiling,
# so a drafting failure degrades the METADATA rather than the SAVE. The two
# "no question" constants are zero-slot -- used only for the RD-1 seeded-
# opener edge case where a record's `question` is itself empty.
_FALLBACK_DESCRIPTION_PREFIX = "The developer's own answer to the question: "
_FALLBACK_WHEN_TO_USE_PREFIX = "Use when you need the developer's own answer to: "
_FALLBACK_DESCRIPTION_NO_QUESTION = "The developer's own answer, recorded verbatim."
_FALLBACK_WHEN_TO_USE_NO_QUESTION = "Use when you need this developer's own account of how their system works."
_UNNAMED_SKILL_NAME = "unnamed-skill"
# The `validate_skill_frontmatter` ceiling (capture/skill_validate.py),
# duplicated here as a fixed constant so `resolve_frontmatter_fields` can
# fall back BEFORE validation ever runs, rather than let an over-long
# description reach `_save_confirmed_skill` and answer an explicit "yes"
# with "I couldn't save that skill".
_FRONTMATTER_VALUE_MAX_CHARS = 1024

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*", re.DOTALL)
_NAME_LINE_RE = re.compile(r"^name:\s*(.+?)\s*$", re.MULTILINE)
_DESCRIPTION_LINE_RE = re.compile(r"^description:\s*(.+?)\s*$", re.MULTILINE)
# Quick task 260814-egu. Same shape as `_DESCRIPTION_LINE_RE` above.
_WHEN_TO_USE_LINE_RE = re.compile(r"^when_to_use:\s*(.+?)\s*$", re.MULTILINE)
_WHITESPACE_RUN_RE = re.compile(r"\s+")


def _strip_code_fence(text: str) -> str:
    """Strip a leading fenced code block wrapper (```markdown / ``` / etc.)
    some models wrap their whole output in, and surrounding whitespace.
    Lifted out of `parse_skill_frontmatter` (quick task 260814-egu) so
    `parse_frontmatter_fields` shares the exact same behaviour and the two
    parsers cannot drift. Never raises; `None` is treated as `""`.
    """
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
        stripped = stripped.strip()
    return stripped


def _sanitize_frontmatter_value(value: str | None, *, quoted: bool) -> str:
    """Strip `value`, collapse every run of whitespace (including newlines,
    carriage returns and tabs) to a single space, and -- when `quoted` is
    true -- also remove every `"` and `\\` character. May return `""`.

    WHY (quick task 260814-egu): the whitespace collapse makes multi-line
    injection into a single-line YAML scalar impossible. The `"` removal is
    what lets the value be emitted double-quoted by `compose_skill_markdown`,
    which is what stops a model sentence containing a colon (e.g. "uses
    SND: the encode form") from producing an invalid YAML mapping. The `\\`
    removal exists because YAML double-quoted scalars process backslash
    escapes, so a stray backslash would make the file unparseable, and
    frontmatter metadata never needs one. `parse_skill_frontmatter` already
    does `.strip().strip("'\\\"")`, so a double-quoted value round-trips
    through it, and through `_save_confirmed_skill`, unchanged.
    """
    text = (value or "").strip()
    text = _WHITESPACE_RUN_RE.sub(" ", text)
    if quoted:
        text = text.replace('"', "").replace("\\", "")
    return text


def draft_skill_markdown(sop_text: str, *, generate=None, max_new_tokens: int = 768) -> str:
    """Draft a SKILL.md body from `sop_text` using `DRAFT_SYSTEM_PROMPT`.

    Resolves `generate` lazily from `capture.inference.generate_completion`
    when not injected. Lets a RuntimeError (no model loaded) propagate --
    `POST /skills/draft` maps that to a 503; `capture.inquiry.handle_owner_reply`
    catches it itself so a drafting failure there degrades to a DM instead of
    crashing the Discord bot.
    """
    gen = generate
    if gen is None:
        from capture.inference import generate_completion

        gen = generate_completion

    messages = [
        {"role": "system", "content": DRAFT_SYSTEM_PROMPT},
        {"role": "user", "content": sop_text},
    ]
    return gen(messages, max_new_tokens=max_new_tokens)


def draft_skill_frontmatter(sop_text: str, *, generate=None, max_new_tokens: int = 192) -> str:
    """Draft ONLY a SKILL.md frontmatter block from `sop_text`, using
    `FRONTMATTER_SYSTEM_PROMPT` (quick task 260814-egu).

    Structurally identical to `draft_skill_markdown`: lazy-resolve
    `capture.inference.generate_completion` when `generate` is None, build
    the two ChatML messages, return the raw completion, let exceptions
    propagate so the call site's existing `except` keeps degrading exactly
    as today.

    `max_new_tokens` is 192, not 768: three short lines is roughly 60
    tokens, nothing past the frontmatter block is ever read by the caller,
    and a smaller budget is not a quality lever here -- it just stops the
    model spending seconds writing a body we discard unread.
    """
    gen = generate
    if gen is None:
        from capture.inference import generate_completion

        gen = generate_completion

    messages = [
        {"role": "system", "content": FRONTMATTER_SYSTEM_PROMPT},
        {"role": "user", "content": sop_text},
    ]
    return gen(messages, max_new_tokens=max_new_tokens)


def parse_skill_frontmatter(markdown: str) -> tuple[str | None, str | None]:
    """Extract `(name, description)` from a fenced or unfenced `---`
    delimited YAML frontmatter block at the top of `markdown`. Returns
    `(None, None)` when there is no frontmatter block, or when a field is
    absent. Never raises -- this is a best-effort read, not a validator
    (`capture.skill_validate.validate_skill_frontmatter` is the validator).
    """
    stripped = _strip_code_fence(markdown or "")

    match = _FRONTMATTER_RE.match(stripped)
    if not match:
        return None, None

    block = match.group(1)
    name_match = _NAME_LINE_RE.search(block)
    description_match = _DESCRIPTION_LINE_RE.search(block)
    name = name_match.group(1).strip().strip("'\"") if name_match else None
    description = description_match.group(1).strip().strip("'\"") if description_match else None
    return name, description


def parse_frontmatter_fields(text: str) -> tuple[str | None, str | None, str | None]:
    """Extract `(name, description, when_to_use)` from a model's drafted
    frontmatter, each `str | None` (quick task 260814-egu). Never raises;
    `""`/`None`/garbage give `(None, None, None)`.

    Tries a delimited `---`/fenced block first (via `_strip_code_fence` +
    `_FRONTMATTER_RE`, same as `parse_skill_frontmatter`). When there is NO
    delimited block, searches the three line regexes across the WHOLE
    stripped text instead -- a 3B asked for frontmatter frequently emits the
    three bare `key: value` lines without delimiters, and recovering them is
    strictly better than falling straight back to the question-derived
    fallback.
    """
    stripped = _strip_code_fence(text or "")
    if not stripped:
        return None, None, None

    match = _FRONTMATTER_RE.match(stripped)
    block = match.group(1) if match else stripped

    name_match = _NAME_LINE_RE.search(block)
    description_match = _DESCRIPTION_LINE_RE.search(block)
    when_to_use_match = _WHEN_TO_USE_LINE_RE.search(block)

    name = name_match.group(1).strip().strip("'\"") if name_match else None
    description = description_match.group(1).strip().strip("'\"") if description_match else None
    when_to_use = when_to_use_match.group(1).strip().strip("'\"") if when_to_use_match else None
    return name, description, when_to_use


def resolve_frontmatter_fields(drafted_text: str, question: str) -> tuple[str | None, str, str]:
    """Resolve `(name_or_None, description, when_to_use)` from a model's
    drafted frontmatter text, with the two strings GUARANTEED non-empty
    (quick task 260814-egu).

    Parses `drafted_text` with `parse_frontmatter_fields`, sanitizes `name`
    unquoted and `description`/`when_to_use` quoted. For `description` and
    `when_to_use`, the model's sanitized value is kept only when it is
    non-empty AND `len(value) <= _FRONTMATTER_VALUE_MAX_CHARS`; otherwise the
    question-derived fallback is substituted -- built as the fixed prefix
    plus the sanitized `question`, sliced so the total length never exceeds
    `_FRONTMATTER_VALUE_MAX_CHARS`. When `question` is itself empty (or
    whitespace-only), the two zero-slot no-question fallback constants are
    used instead.

    WHY fall back instead of truncating: truncating a sentence can invert
    it by cutting a trailing negation, and this is metadata about a
    departing developer's knowledge -- silently flipping its meaning is
    worse than a generic-but-honest fallback. And today an over-long model
    description reaches `_save_confirmed_skill` and answers an explicit
    "yes" with "I couldn't save that skill"; this closes that dead end.

    The resolved `name` is returned as-is (sanitized, or `None`) -- the
    caller owns the fallback-NAME decision, since `fallback_skill_name`
    lives in `capture/inquiry.py` and needs the full record, not just the
    drafted text.
    """
    name, description, when_to_use = parse_frontmatter_fields(drafted_text)

    sanitized_name = _sanitize_frontmatter_value(name, quoted=False) if name else None
    sanitized_description = _sanitize_frontmatter_value(description, quoted=True) if description else ""
    sanitized_when_to_use = _sanitize_frontmatter_value(when_to_use, quoted=True) if when_to_use else ""

    sanitized_question = _sanitize_frontmatter_value(question, quoted=True) if question else ""

    if sanitized_question:
        fallback_description = (_FALLBACK_DESCRIPTION_PREFIX + sanitized_question)[:_FRONTMATTER_VALUE_MAX_CHARS]
        fallback_when_to_use = (_FALLBACK_WHEN_TO_USE_PREFIX + sanitized_question)[:_FRONTMATTER_VALUE_MAX_CHARS]
    else:
        fallback_description = _FALLBACK_DESCRIPTION_NO_QUESTION
        fallback_when_to_use = _FALLBACK_WHEN_TO_USE_NO_QUESTION

    description_ok = bool(sanitized_description) and len(sanitized_description) <= _FRONTMATTER_VALUE_MAX_CHARS
    when_to_use_ok = bool(sanitized_when_to_use) and len(sanitized_when_to_use) <= _FRONTMATTER_VALUE_MAX_CHARS

    resolved_description = sanitized_description if description_ok else fallback_description
    resolved_when_to_use = sanitized_when_to_use if when_to_use_ok else fallback_when_to_use

    return (sanitized_name or None), resolved_description, resolved_when_to_use


def compose_skill_markdown(
    *,
    name: str,
    description: str,
    when_to_use: str,
    question: str,
    verbatim_answer_follows: bool,
) -> str:
    """Build the DETERMINISTIC SKILL.md body (quick task 260814-egu): the
    only model-derived content in the output is the three frontmatter
    scalars, already sanitized by `resolve_frontmatter_fields`; everything
    else is an authored constant or the record's own `question`, byte-exact.

    Emits, in order: a `---` frontmatter block with `name` (unquoted,
    matching `_rewrite_frontmatter_name`'s own emission so a later rewrite
    stays consistent), `description` and `when_to_use` (double-quoted); then,
    only when `question` is truthy and not whitespace-only, `QUESTION_HEADING`
    followed by `question` BYTE-EXACT; then, only when `verbatim_answer_follows`
    is true, `PROVENANCE_LINE`. Returns a string ending in exactly one
    newline.

    `question` is inserted BYTE-EXACT and is NOT sanitized: it is the twin's
    own authored or `_clean_question`-cleaned single-line text, already the
    text posted to the channel, and mutating it here would mean the artifact
    quotes a question that was never asked. Mirrors `append_verbatim_answer`'s
    discipline exactly -- `.strip()` may be used to DECIDE whether to emit
    the section, never to produce the inserted value, and the question is
    never wrapped in a code fence.
    """
    # THE NON-EMPTY GUARD IS LOAD-BEARING. `_FRONTMATTER_NAME_LINE_RE` in
    # `capture/inquiry.py` is `(?m)^name:\s*.*$`, and `\s` matches a
    # newline: on a value-less `name:` line, `\s*` would consume the line
    # break and `.*` would swallow the FOLLOWING line, so
    # `_rewrite_frontmatter_name`'s `count=1` substitution would delete the
    # `description:` line outright. `_DESCRIPTION_LINE_RE` has the same
    # shape and the same failure on an empty value. `handle_owner_reply`
    # always passes a non-empty `name` (falling back to
    # `fallback_skill_name(record)` itself), so this guard is
    # belt-and-braces for any future caller of this function.
    sanitized_name = _sanitize_frontmatter_value(name, quoted=False) or _UNNAMED_SKILL_NAME
    sanitized_description = _sanitize_frontmatter_value(description, quoted=True) or _FALLBACK_DESCRIPTION_NO_QUESTION
    sanitized_when_to_use = (
        _sanitize_frontmatter_value(when_to_use, quoted=True) or _FALLBACK_WHEN_TO_USE_NO_QUESTION
    )

    lines = [
        "---",
        f"name: {sanitized_name}",
        f'description: "{sanitized_description}"',
        f'when_to_use: "{sanitized_when_to_use}"',
        "---",
    ]

    if question and question.strip():
        lines += ["", QUESTION_HEADING, "", question]

    # PROVENANCE_LINE IS EMITTED LAST, AND THAT IS A CORRECTNESS PROPERTY,
    # NOT A LAYOUT PREFERENCE. `append_verbatim_answer` does
    # `body.rstrip("\n")` and then appends
    # `\n\n{VERBATIM_HEADING}\n\n{answer}\n`, so a provenance line emitted
    # last lands directly above the section it describes, separated by the
    # one blank line markdown requires -- its claim is therefore scoped to
    # his verbatim answer, which is true on every path. Moved to the top of
    # the body it would instead be claiming something about the question
    # section above it, and on the commit-derived path `generate_question`
    # writes that question with the local 3B -- the claim would be true for
    # a developer on authored seed questions and FALSE for the next
    # developer with a repo wired. Do not move this line upward.
    #
    # `verbatim_answer_follows` exists so the line and the section it
    # describes are emitted TOGETHER OR NOT AT ALL:
    # `append_verbatim_answer` returns its input unchanged for a falsy or
    # whitespace-only `answer_text`, and an unconditional provenance line
    # here would then dangle above nothing. The call site in
    # `capture/inquiry.py` passes the SAME emptiness test
    # (`bool(answer_text and answer_text.strip())`) that
    # `append_verbatim_answer` applies -- the two conditions must stay
    # identical.
    if verbatim_answer_follows:
        lines += ["", PROVENANCE_LINE]

    return "\n".join(lines) + "\n"


def skill_body_after_frontmatter(markdown: str) -> str:
    """Return everything after the closing `---` delimiter of a leading
    frontmatter block in `markdown` (after `_strip_code_fence`), or the
    whole string when there is no such block. Never raises.

    This exists (quick task 260814-egu) so the traceability invariant --
    NO model output reaches the body below the frontmatter -- can be
    expressed as an executable assertion rather than as a comment. That
    invariant is the product of this task.
    """
    stripped = _strip_code_fence(markdown or "")
    match = _FRONTMATTER_RE.match(stripped)
    if not match:
        return stripped
    return stripped[match.end() :]


def append_verbatim_answer(markdown: str, answer_text: str) -> str:
    """Append the developer's answer to `markdown`, byte-exact, as a
    `## Developer's own words` section (quick task 260814-723).

    This is the structural guarantee behind the whole task: a 3B drafter can
    paraphrase, drop specifics, or restate the same point twice, but it
    cannot delete what it never touched. `answer_text` is interpolated
    ITSELF -- never a stripped, escaped, or normalised copy (`.strip()` is
    used only to DECIDE whether the answer is empty, never to produce the
    inserted value) -- and is never wrapped in a code fence, since an answer
    containing a fence of its own would break out of it and byte-exact
    presence in the file is the entire point. The value is not truncated
    here: it is already capped upstream at `_ANSWER_TEXT_MAX_CHARS` (2000,
    `capture/inquiry.py`) before it ever reaches this function.

    Deliberately NO idempotency guard against `VERBATIM_HEADING` already
    appearing in `markdown`: skipping the append because the heading text
    happens to already be present would risk losing his words if his own
    answer happened to quote or mention that heading, and losing his words
    is exactly the failure this function exists to prevent -- a duplicated
    section is merely cosmetic. Callers are expected to invoke this exactly
    once per draft.

    Layering: this helper is called by `capture/inquiry.py` only, after a
    developer has actually answered a question and a record exists.
    `POST /skills/draft` (`routers/skills.py`) must NOT call it -- that
    endpoint receives a developer-typed SOP directly, has no record and no
    separately-captured `answer_text`, and persists nothing.

    Args:
        markdown: The drafted (or partially-normalised) SKILL.md body.
            `None` is treated as `""`.
        answer_text: The developer's verbatim answer. When falsy or
            whitespace-only, `markdown` is returned unchanged and no section
            is emitted.

    Returns:
        `markdown` with the verbatim section appended, or `markdown`
        unchanged when there is no answer to append.
    """
    if not answer_text or not answer_text.strip():
        return markdown or ""
    body = (markdown or "").rstrip("\n")
    return f"{body}\n\n{VERBATIM_HEADING}\n\n{answer_text}\n"


__all__ = [
    "DRAFT_SYSTEM_PROMPT",
    "FRONTMATTER_SYSTEM_PROMPT",
    "PROVENANCE_LINE",
    "QUESTION_HEADING",
    "VERBATIM_HEADING",
    "append_verbatim_answer",
    "compose_skill_markdown",
    "draft_skill_frontmatter",
    "draft_skill_markdown",
    "parse_frontmatter_fields",
    "parse_skill_frontmatter",
    "resolve_frontmatter_fields",
    "skill_body_after_frontmatter",
]
