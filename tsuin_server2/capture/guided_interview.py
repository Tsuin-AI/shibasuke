"""capture/guided_interview.py -- Auto-Generated Guided Interview, first
increment (quick task 261023-gxq; spec 261023-ej6).

Productizes the measured highest-yield capture channel (the Oct-20 late
batch: 68-word mean answer, 89% substantive) behind a j2-FIRST gate
(`capture.config.resolve_guided_interview_enabled`, OFF by default).

This module is the GENERATION ENGINE (SPEC-3 / SPEC-4.1-4.4):
  * FACETS ............ the fixed six-facet coverage taxonomy (4.1)
  * enforce_facet_cap . no facet above ~35% of a batch (4.1)
  * is_first_person_valid  first-person-only for persona twins; forbids
                        yes/no and pure-fact questions (3 / 4.2)
  * is_duplicate ...... token-Jaccard >= 0.5 OR sequence-ratio >= 0.6 (4.3)
  * score_facets / thinnest_facets_first  gap-seeding (4.4)
  * generate_candidates  authored-prompt model seam, NEVER raises (4.2)

The on-demand command + batch enqueue (4.6) live further down this file.

Every log line uses the `[guided-interview] dev_id={dev_id!r} ...` prefix and
never contains message content.
"""

from __future__ import annotations

import difflib
import inspect
import re
import uuid
from datetime import datetime, timezone

from capture import config, inquiry

__all__ = [
    "FACETS",
    "enforce_facet_cap",
    "is_first_person_valid",
    "is_duplicate",
    "score_facets",
    "thinnest_facets_first",
    "generate_candidates",
    "facet_cap",
    "is_interview_command",
    "parse_batch_size",
    "build_batch",
    "run_on_demand_interview",
    "handle_guided_interview_command",
]

# SPEC-4.1: the fixed coverage set, in tie-break order.
FACETS: tuple[str, ...] = (
    "values-ethics",
    "decision-criteria",
    "boundaries",
    "work-process",
    "voice-style",
    "domain-reasoning",
)

_FACET_BLURB = {
    "values-ethics": "the values and ethics I hold and why",
    "decision-criteria": "how I weigh options and decide between them",
    "boundaries": "what I would never do, or never hand over to anyone else",
    "work-process": "how I actually go about my work, step by step",
    "voice-style": "my writing rules and the specific way I phrase things",
    "domain-reasoning": "how I reason about problems in my own field",
}

# Keyword classifier for gap-seeding (SPEC-4.4). Narrow and deterministic;
# a question matching nothing is simply uncounted.
_FACET_KEYWORDS: dict[str, tuple[str, ...]] = {
    "values-ethics": ("value", "ethic", "honest", "integrity", "fair", "principle", "believe", "right thing", "trust"),
    "decision-criteria": ("decide", "decision", "choose", "criteria", "trade-off", "tradeoff", "weigh", "prioriti", "versus", " vs "),
    "boundaries": ("never", "refuse", "won't", "wont", "line i", "boundar", "hand over", "say no", "not willing"),
    "work-process": ("process", "workflow", "step", "routine", "start my", "approach", "review", "plan my", "how do i work"),
    "voice-style": ("quote", "phrase", "wording", "tone", "write", "writing", "voice", "style", "word choice", "sentence"),
    "domain-reasoning": ("customer", "client", "business", "market", "design", "code", "architecture", "tool", "ai ", "product"),
}

# SPEC-4.1: no single facet above ~35% of a batch. Rounding choice (Claude's
# discretion, documented): cap = max(1, int(0.35 * n + 0.5)) -- round half up,
# so N=8 -> 3, N=12 -> 4, N=10 -> 4 -- which with six facets still spreads
# every 8-12 batch across at least three facets.
_FACET_CAP_FRACTION = 0.35

# SPEC-4.3 dedup thresholds.
_JACCARD_THRESHOLD = 0.5
_SEQUENCE_THRESHOLD = 0.6

# CLAUDE.md context budget (SPEC-6): the generator's own prompt must be
# bounded. These caps keep the user turn small however large the bank grows.
_MAX_BANK_QUESTIONS = 25
_MAX_BANK_QUESTION_CHARS = 160
_MAX_CONTEXT_CHARS = 600

_WORD_RE = re.compile(r"[a-z0-9']+")

# AUTHORED CONSTANT (same discipline as small_talk._SMALL_TALK_SYSTEM_PROMPT:
# code-reviewed text, never model output, `{name}` the only substitution slot,
# resolved through capture.config.get_dev_display_name). Encodes the SPEC-3
# effective styles and the SPEC-4.2 HARD RULES.
_GENERATOR_SYSTEM_PROMPT = (
    "You write interview questions that will be put to {name} about their own "
    "thinking, so a twin of them can learn how they reason. Write every "
    "question in the FIRST PERSON, as {name} would ask it of themselves "
    "(\"Why do I ...\", \"How do I decide ...\", \"What would I never ...\"). "
    "Never write a question in the third person: never use {name}'s name, "
    "\"he\", \"she\", or \"the developer\" in a question.\n\n"
    "Prefer these four styles: (1) why/how reasoning (\"Why do I ...\", \"How "
    "do I decide ...\") so the answer is reasoning, not facts; (2) boundary "
    "or negative framing (\"What would I never ...\", \"Which decision would I "
    "never hand over ...\"); (3) scenario-grounding, a concrete situation "
    "whose answer is applied reasoning; (4) hyper-specific voice or style "
    "probes about one exact habit of phrasing.\n\n"
    "Hard rules: no yes/no questions; no pure-fact questions (dates, names, "
    "ages); exactly one facet and one question per line -- no compound "
    "questions; do not repeat or paraphrase any question in the already-asked "
    "list; state no fact about {name} -- only ask. Output one question per "
    "line, nothing else."
)

_YES_NO_OPENER_RE = re.compile(
    r"^\s*(?:do|does|did|is|are|was|were|have|has|had|can|could|will|would|should|shall|am)\b",
    re.I,
)
_PURE_FACT_RE = re.compile(
    r"\bbirthday\b|\bbirth\s*date\b|\bdate\s+of\s+birth\b|\bhow\s+old\b|\b(?:my|your)\s+age\b"
    r"|\bphone\s+number\b|\be-?mail\s+address\b|\bhome\s+address\b|\bzip\s*code\b|\bsocial\s+security\b"
    r"|^\s*(?:when|where)\s+(?:is|was|were)\s+(?:my|your)\b",
    re.I,
)
_THIRD_PERSON_RE = re.compile(r"\b(?:he|she|him|his|her|hers|himself|herself)\b|\bthe\s+developer\b", re.I)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|our|ours)\b", re.I)


def _log(dev_id: str, message: str) -> None:
    print(f"[guided-interview] dev_id={dev_id!r} {message}", flush=True)


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def facet_cap(n: int) -> int:
    """Per-facet ceiling for a batch of `n` (SPEC-4.1): `max(1, int(0.35 * n
    + 0.5))`."""
    return max(1, int(_FACET_CAP_FRACTION * n + 0.5))


def enforce_facet_cap(selected_by_facet: dict, n: int) -> dict:
    """Trim `{facet: [questions]}` so no facet exceeds the per-facet cap
    (`facet_cap(n)`, SPEC-4.1). Order within a facet is preserved (earliest
    questions win); returns a NEW dict."""
    cap = facet_cap(n)
    return {facet: list(questions)[:cap] for facet, questions in selected_by_facet.items()}


def is_first_person_valid(question: str, name: str, identity_mode: str = "persona") -> bool:
    """SPEC-3 / SPEC-4.2 HARD RULE gate. Rejects a yes/no opener and a
    pure-fact probe for every twin. For a persona twin (identity_mode !=
    "distinct") also rejects any third-person self-reference (the developer's
    name, he/she, "the developer") and requires a first-person marker. A
    `distinct`-identity twin may use the third person."""
    text = (question or "").strip()
    if not text:
        return False
    if _YES_NO_OPENER_RE.match(text):
        return False
    if _PURE_FACT_RE.search(text):
        return False
    if (identity_mode or "persona") == "distinct":
        return True
    name = (name or "").strip()
    if name and re.search(r"\b" + re.escape(name) + r"\b", text, re.I):
        return False
    if _THIRD_PERSON_RE.search(text):
        return False
    return bool(_FIRST_PERSON_RE.search(text))


def is_duplicate(candidate: str, asked_questions) -> bool:
    """SPEC-4.3: True when the candidate's token-Jaccard >= 0.5 OR
    difflib sequence-ratio >= 0.6 against ANY already-asked question."""
    cand_tokens = _tokens(candidate)
    cand_set = set(cand_tokens)
    cand_norm = " ".join(cand_tokens)
    if not cand_set:
        return False
    for asked in asked_questions or []:
        asked_tokens = _tokens(asked)
        asked_set = set(asked_tokens)
        if not asked_set:
            continue
        union = cand_set | asked_set
        if len(cand_set & asked_set) / len(union) >= _JACCARD_THRESHOLD:
            return True
        ratio = difflib.SequenceMatcher(None, cand_norm, " ".join(asked_tokens)).ratio()
        if ratio >= _SEQUENCE_THRESHOLD:
            return True
    return False


def classify_facet(question: str, topic_key: str = "") -> str | None:
    """Facet of a stored question: the `interview:{facet}:...` topic_key when
    present, else the first FACETS entry whose keywords appear. None when no
    facet matches."""
    parts = (topic_key or "").split(":")
    if len(parts) >= 3 and parts[0] == "interview" and parts[1] in FACETS:
        return parts[1]
    low = f" {(question or '').lower()} "
    best, best_hits = None, 0
    for facet in FACETS:
        hits = sum(1 for kw in _FACET_KEYWORDS[facet] if kw in low)
        if hits > best_hits:
            best, best_hits = facet, hits
    return best


def asked_bank(dev_id: str, store) -> list[str]:
    """Every question text the twin has already put to this developer: the
    QUESTION records (any state) plus `twin_question_asked` raw events.
    Defensive -- an unreadable seam contributes nothing, never raises."""
    bank: list[str] = []
    seen: set[str] = set()

    def _add(text) -> None:
        text = (text or "").strip()
        if text and text not in seen:
            seen.add(text)
            bank.append(text)

    try:
        for record in store.list_questions(dev_id) or []:
            _add(record.get("question"))
    except Exception as exc:  # noqa: BLE001
        _log(dev_id, f"asked-bank list_questions failed: {type(exc).__name__}")
    try:
        for event in store.list_raw_events(dev_id) or []:
            if event.get("event_kind") == "twin_question_asked":
                _add((event.get("payload") or {}).get("question"))
    except Exception as exc:  # noqa: BLE001
        _log(dev_id, f"asked-bank list_raw_events failed: {type(exc).__name__}")
    return bank


def score_facets(dev_id: str, store) -> dict:
    """SPEC-4.4: per-facet count of the developer's ANSWERED questions.
    A missing/empty/unreadable store yields all-zero counts, never raises."""
    counts = {facet: 0 for facet in FACETS}
    try:
        for record in store.list_questions(dev_id) or []:
            if not (record.get("answer_text") or "").strip():
                continue
            facet = classify_facet(record.get("question", ""), record.get("topic_key", ""))
            if facet:
                counts[facet] += 1
    except Exception as exc:  # noqa: BLE001
        _log(dev_id, f"score_facets read failed: {type(exc).__name__}")
    return counts


def thinnest_facets_first(scores: dict) -> list[str]:
    """Facets ascending by answered count; ties broken by FACETS order, so a
    batch fills under-captured facets first (SPEC-4.4)."""
    return sorted(FACETS, key=lambda facet: (scores.get(facet, 0), FACETS.index(facet)))


def _parse_candidates(raw: str) -> list[str]:
    out: list[str] = []
    for line in str(raw or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if len(line) >= 12 and "?" in line:
            out.append(line)
    return out


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def generate_candidates(
    dev_id: str,
    facet: str,
    bank,
    recent_context: str | None = None,
    *,
    generate=None,
    n: int = 3,
) -> list[str]:
    """SPEC-4.2: ask the twin model for up to `n` candidate questions on one
    facet. `generate=` is the injectable model seam: a callable
    `generate(system_prompt, user_turn) -> str` (sync or async). Without it
    the twin model is resolved LAZILY inside this body, exactly as
    `twin.harness._small_talk_answer` does (the `twin` imports are deferred
    because twin/harness.py imports this module -- a top-level twin import
    would be circular).

    NEVER raises: any Exception logs `[guided-interview] dev_id=... generation
    failed: <Type>` and returns []. The system prompt is the AUTHORED
    `_GENERATOR_SYSTEM_PROMPT`; the developer's name is its only slot. The
    bank and context are truncated (CLAUDE.md context budget)."""
    try:
        name = config.get_dev_display_name(dev_id)
        system_prompt = _GENERATOR_SYSTEM_PROMPT.replace("{name}", name)
        recent = list(bank or [])[-_MAX_BANK_QUESTIONS:]
        asked_block = "\n".join(f"- {_clip(q, _MAX_BANK_QUESTION_CHARS)}" for q in recent) or "- (none yet)"
        user_turn = (
            f"Facet to target: {facet} -- {_FACET_BLURB.get(facet, facet)}.\n"
            f"Write {int(n)} new first-person questions on this facet.\n\n"
            f"Already asked (do not repeat or paraphrase):\n{asked_block}"
        )
        if recent_context:
            user_turn += f"\n\nRecent context for scenario-grounding:\n{_clip(recent_context, _MAX_CONTEXT_CHARS)}"

        if generate is not None:
            raw = generate(system_prompt, user_turn)
            if inspect.isawaitable(raw):
                raw = await raw
        else:
            from strands import Agent
            from twin import get_server
            from twin.big_brain import big_brain_enabled, select_twin_model

            server = None if big_brain_enabled() else get_server()
            agent = Agent(
                model=select_twin_model(dev_id, server, temperature=None),
                system_prompt=system_prompt,
            )
            raw = str(await agent.invoke_async([{"role": "user", "content": [{"text": user_turn}]}])).strip()
        return _parse_candidates(raw)[: max(int(n), 1)]
    except Exception as exc:  # noqa: BLE001 - generation must fail safe to "no candidates", never error at the developer
        _log(dev_id, f"generation failed: {type(exc).__name__}")
        return []


# ---------------------------------------------------------------------------
# SPEC-4.6 / SPEC-7-D1 -- on-demand owner command + batch enqueue
# ---------------------------------------------------------------------------

# SPEC-7-S2: one batch = ~8-12 questions; default to the middle of the window.
_BATCH_MIN = 8
_BATCH_MAX = 12
_BATCH_DEFAULT = 10
# Attempts per batch: one generator call per facet visit, a few laps at most.
_MAX_FACET_VISITS = len(FACETS) * 4
# Fatigue guard (SPEC-7-S2): never stack another batch on top of this many
# still-pending interview questions.
_MAX_PENDING_INTERVIEW = 12

# NARROW matcher in the schedule_intent._soc_gate style (that module is
# mirrored, not edited): the interview verb must open a clause OR follow an
# explicit lead-in within a short span, AND be self-directed ("me"). A bare
# "interview" anywhere ("I had an interview today", "should I interview the
# candidate?") never matches, so a real question is never hijacked (T-gxq-01).
_GI_FILLER = r"(?:(?:please|pls|ok(?:ay)?|hey|now|so|and|also|then)\b[,\s]*)*"
_GI_LEAD = (
    r"(?:let'?s|lets|can\s+we|could\s+we|can\s+you|could\s+you|would\s+you|will\s+you"
    r"|i\s+(?:want|wanna|need|would\s+like)|i'?d\s+like|please|pls|go\s+ahead\s+and"
    r"|start|begin|time\s+to)"
)


def _gi_gate(verb: str) -> re.Pattern:
    return re.compile(
        r"(?:(?:^|[.!?;:]\s+)" + _GI_FILLER + r"|\b" + _GI_LEAD + r"\b[^.?!;]{0,40}?)" + verb,
        re.IGNORECASE,
    )


_INTERVIEW_ME_RE = _gi_gate(r"(?:interview\s+me\b|(?:run|do|start|begin|conduct|give)\s+(?:me\s+)?(?:an?\s+)?interview\s+(?:on|with|of|for)\s+me\b)")
_ASK_ME_RE = _gi_gate(r"ask\s+me\s+(?:(?P<n>\d{1,3})\s+|(?:a\s+few|some|a\s+bunch\s+of|several|more)\s+)?(?:[\w'-]+\s+){0,2}?questions?\b")


def is_interview_command(message: str) -> bool:
    """SPEC-4.6: True for a deliberate, self-directed owner request such as
    "interview me" or "ask me 10 questions about my decisions"."""
    text = message or ""
    return bool(_INTERVIEW_ME_RE.search(text) or _ASK_ME_RE.search(text))


def parse_batch_size(message: str) -> int:
    """Optional N from "ask me N questions", clamped to the 8-12 batch
    window (SPEC-7-S2); the window's middle when absent."""
    m = _ASK_ME_RE.search(message or "")
    raw = m.group("n") if m else None
    if not raw:
        return _BATCH_DEFAULT
    return max(_BATCH_MIN, min(_BATCH_MAX, int(raw)))


def _identity_mode(dev_id: str, store) -> str:
    try:
        return ((store.get_config(dev_id) or {}).get("identityMode") or "persona").strip().lower()
    except Exception:  # noqa: BLE001
        return "persona"


async def build_batch(dev_id: str, store, n: int, *, generate=None, now: datetime | None = None) -> list[dict]:
    """Build up to `n` pending question records (never persisted here):
    gap-seed the facet order (SPEC-4.4) -> generate candidates per facet
    visit -> first-person/yes-no/pure-fact filter -> dedup against the asked
    bank AND everything already accepted (SPEC-4.3) -> per-facet cap
    (SPEC-4.1). One accepted question per facet visit, so a batch spreads
    across facets, thinnest first."""
    now = now or datetime.now(timezone.utc)
    bank = asked_bank(dev_id, store)
    order = thinnest_facets_first(score_facets(dev_id, store))
    name = config.get_dev_display_name(dev_id)
    identity = _identity_mode(dev_id, store)
    cap = facet_cap(n)

    seen = list(bank)
    per_facet: dict[str, int] = {}
    accepted: list[tuple[str, str]] = []
    for visit in range(_MAX_FACET_VISITS):
        if len(accepted) >= n:
            break
        facet = order[visit % len(order)]
        if per_facet.get(facet, 0) >= cap:
            continue
        candidates = await generate_candidates(dev_id, facet, seen, generate=generate)
        for cand in candidates:
            if not is_first_person_valid(cand, name, identity):
                continue
            if is_duplicate(cand, seen):
                continue
            accepted.append((facet, cand))
            seen.append(cand)
            per_facet[facet] = per_facet.get(facet, 0) + 1
            break

    records = []
    for facet, text in accepted[:n]:
        records.append(
            inquiry.build_question_record(
                dev_id,
                "",
                "",
                text,
                now=now,
                changed_files=[],
                selection_signals={"origin": "guided_interview", "facet": facet},
                topic_key=f"interview:{facet}:{uuid.uuid4()}",
            )
        )
    return records


async def run_on_demand_interview(dev_id: str, question: str, store, *, generate=None) -> str:
    """SPEC-4.6: build a batch and enqueue each record into the EXISTING
    pending-question channel (`store.put_question`); delivery is then the
    usual one-at-a-time inquiry sweep. Never raises on the answer path."""
    try:
        pending = sum(
            1
            for r in (store.list_questions(dev_id) or [])
            if r.get("state") == "pending" and (r.get("selection_signals") or {}).get("origin") == "guided_interview"
        )
        if pending >= _MAX_PENDING_INTERVIEW:
            return (
                f"I already have {pending} interview questions waiting for you. "
                "Answer a few of those first and ask me again."
            )
        n = parse_batch_size(question)
        records = await build_batch(dev_id, store, n, generate=generate)
        if not records:
            _log(dev_id, "batch empty -- nothing enqueued")
            return "I couldn't come up with good new questions just now. Try again in a bit."
        for record in records:
            store.put_question(dev_id, record)
        _log(dev_id, f"enqueued {len(records)} interview questions")
        reply = (
            f"Okay -- I've queued {len(records)} questions about how you think. "
            "They'll arrive one at a time in this channel; answer in your own words, "
            "and say stop if you want to pause."
        )
        if not inquiry.get_inquisitive_enabled():
            reply += " (Delivery is switched off on this box right now, so they will wait until it is on.)"
        return reply
    except Exception as exc:  # noqa: BLE001 - never error at the developer on the answer path
        _log(dev_id, f"on-demand interview failed: {type(exc).__name__}")
        return "I couldn't set up the interview just now. Try again in a moment."


async def handle_guided_interview_command(dev_id: str, question: str, store) -> str | None:
    """Harness dispatch seam (str | None, like `handle_socratic_mode_switch`
    but async). The j2-first gate is checked FIRST: gate OFF (the default,
    and every non-enabled twin) returns None before the matcher even runs, so
    those twins are byte-unchanged. None also when the message is not an
    interview command."""
    try:
        enabled = config.resolve_guided_interview_enabled(store.get_config(dev_id))
    except Exception:  # noqa: BLE001 - unreadable config => gate treated OFF
        return None
    if not enabled:
        return None
    if not is_interview_command(question):
        return None
    return await run_on_demand_interview(dev_id, question, store)
