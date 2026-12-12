"""Multi-turn SFT: reconstruct conversation threads from raw events and tokenize
them with an assistant-only loss mask.

Parallel to the 4-turn single-exchange path in dataset_builder.py -- it does NOT
touch that path's positional contract. The raw-event store records each Discord
exchange as three linked events:

    question_asked   payload: {question, source_ref}
    twin_answered    payload: {question_ref, twin_answer, twin_think}
    correction_given payload: {question_ref, correction, row_id}

linked by `question_asked.payload.source_ref == twin_answered.payload.question_ref
== correction_given.payload.question_ref`. The TRAINABLE target is the
`correction` (what the developer wanted said), never the twin's own answer.

Exchanges close in time form a session (a topical thread); a session becomes ONE
multi-turn ChatML example `[system, user=Q1, assistant=C1, user=Q2, assistant=C2,
...]` whose loss falls only on the assistant (correction) turns.

Import-light on purpose: stdlib only at module level. The tokenizer is passed in.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

try:  # package form (tests, `python -m training...`)
    from training.dataset_builder import _assistant_target
except ImportError:  # bare form (training/ self-inserted on sys.path, as local_pipeline does)
    from dataset_builder import _assistant_target

_IGNORE = -100


def _parse_ts(raw: Any) -> datetime | None:
    """Parse an ISO8601 timestamp defensively; naive values are taken as UTC.
    Returns None when unparseable."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _turn_index(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _gap_minutes_default(gap_minutes: int) -> int:
    raw = os.environ.get("TWIN_MT_GAP_MIN")
    if raw is None:
        return gap_minutes
    try:
        return int(raw)
    except ValueError:
        return gap_minutes


def reconstruct_threads(raw_events: list[dict], gap_minutes: int = 10) -> list[list[dict]]:
    """Group question/twin_answer/correction raw events into time-ordered
    sessions of exchanges.

    Each exchange is `{"ref","ts","question","twin_answer","correction"}`. Only
    exchanges with a non-empty question AND non-empty correction are kept. A new
    session starts when the gap to the previous exchange exceeds `gap_minutes`
    (default from TWIN_MT_GAP_MIN when set). Robust to missing/duplicate refs
    and unparseable timestamps (those exchanges are dropped).
    """
    gap_minutes = _gap_minutes_default(gap_minutes)

    questions: dict[str, dict] = {}
    answers: dict[str, dict] = {}
    corrections: dict[str, dict] = {}
    for ev in raw_events or []:
        if not isinstance(ev, dict):
            continue
        kind = ev.get("event_kind")
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        ts = _parse_ts(ev.get("ts"))
        if kind == "question_asked":
            ref = payload.get("source_ref")
            if ref and ref not in questions:  # first question for a ref wins
                questions[ref] = {"question": _text(payload.get("question")), "ts": ts,
                                  "session_id": _text(payload.get("session_id")),
                                  "turn_index": _turn_index(payload.get("turn_index"))}
        elif kind == "twin_answered":
            ref = payload.get("question_ref")
            if ref:
                prev = answers.get(ref)
                if prev is None or (ts and (prev["ts"] is None or ts >= prev["ts"])):
                    answers[ref] = {"twin_answer": _text(payload.get("twin_answer")), "ts": ts}
        elif kind == "correction_given":
            ref = payload.get("question_ref")
            if ref:
                prev = corrections.get(ref)
                # latest correction for a ref wins (the developer's final word)
                if prev is None or (ts and (prev["ts"] is None or ts >= prev["ts"])):
                    corrections[ref] = {"correction": _text(payload.get("correction")), "ts": ts,
                                        "session_id": _text(payload.get("session_id")),
                                        "turn_index": _turn_index(payload.get("turn_index"))}

    exchanges: list[dict] = []
    for ref, q in questions.items():
        corr = corrections.get(ref)
        if not q["question"] or corr is None or not corr["correction"]:
            continue
        if q["ts"] is None:
            continue
        ex = {
            "ref": ref,
            "ts": q["ts"],
            "question": q["question"],
            "twin_answer": (answers.get(ref) or {}).get("twin_answer", ""),
            "correction": corr["correction"],
        }
        # Explicit teaching-session tag (quick 261119-0jm): correction payload
        # wins, else the question payload. Carried only when present so untagged
        # exchanges keep their exact prior shape.
        sid = corr["session_id"] or q["session_id"]
        if sid:
            tidx = corr["turn_index"] if corr["turn_index"] is not None else q["turn_index"]
            ex["session_id"] = sid
            ex["turn_index"] = tidx
        exchanges.append(ex)

    exchanges.sort(key=lambda e: (e["ts"], e["ref"]))

    # Partition: explicit session_id groups (one thread per id) vs the legacy
    # time-gap clustering for untagged exchanges.
    by_session: dict[str, list[dict]] = {}
    untagged: list[dict] = []
    for ex in exchanges:
        sid = ex.get("session_id")
        if sid:
            by_session.setdefault(sid, []).append(ex)
        else:
            untagged.append(ex)

    session_threads: list[list[dict]] = []
    for sid, group in by_session.items():
        group.sort(key=lambda e: (e["turn_index"] if e["turn_index"] is not None else 0,
                                  e["ts"], e["ref"]))
        session_threads.append(group)
    # deterministic: session groups ordered by first ts (then id), before time-clustered
    session_threads.sort(key=lambda g: (min(e["ts"] for e in g), g[0]["session_id"]))

    sessions: list[list[dict]] = []
    prev_ts: datetime | None = None
    for ex in untagged:
        if prev_ts is None or (ex["ts"] - prev_ts).total_seconds() > gap_minutes * 60:
            sessions.append([])
        sessions[-1].append(ex)
        prev_ts = ex["ts"]
    return session_threads + sessions


def build_multiturn_messages(thread: list[dict], system_text: str,
                             think_symmetry: bool = True) -> list[dict]:
    """`[system, user=Q1, assistant=C1, user=Q2, assistant=C2, ...]`.

    Roles are ONLY system/user/assistant -- never "twin" (the chat template has
    no branch for it and silently drops the turn). The assistant content shares
    the single-turn SFT target shape via `_assistant_target`.
    """
    messages: list[dict] = [{"role": "system", "content": system_text}]
    for ex in thread:
        messages.append({"role": "user", "content": ex["question"]})
        messages.append({"role": "assistant",
                         "content": _assistant_target(ex["correction"], think_symmetry)})
    return messages


def _render_ids(messages: list[dict], tokenizer, add_generation_prompt: bool) -> list[int]:
    """apply_chat_template -> flat list of ids (handles list or dict/BatchEncoding)."""
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
    ids = list(ids)
    if ids and isinstance(ids[0], (list, tuple)):  # batched (1, n) shape
        ids = list(ids[0])
    return [int(i) for i in ids]


def _assistant_indices(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def tokenize_multiturn_example(messages: list[dict], tokenizer, max_length: int,
                               min_turns: int = 1) -> dict | None:
    """Tokenize a multi-turn conversation to `{"input_ids","labels"}` with an
    assistant-only mask (every non-assistant token is -100).

    The mask comes from INCREMENTAL rendering, which is template-agnostic: for
    the k-th assistant turn at index j, `prefix_k` = render(messages[:j],
    add_generation_prompt=True) and `full_k` = render(messages[:j+1],
    add_generation_prompt=False); the assistant span is `[len(prefix_k),
    len(full_k))`. input_ids is the FINAL full render.

    Tail-windowing: when the render exceeds `max_length`, whole leading
    exchanges (a user+assistant pair; the system turn is kept) are dropped until
    it fits. A turn is never split. Returns None if even system + the last
    exchange does not fit, if fewer than `min_turns` assistant turns remain, if
    the template's incremental renders are not prefix-consistent, or if no
    assistant span survives.
    """
    msgs = list(messages)
    has_system = bool(msgs) and msgs[0].get("role") == "system"
    head = msgs[:1] if has_system else []

    def _body(m: list[dict]) -> list[dict]:
        return m[1:] if has_system else m

    final_ids = _render_ids(msgs, tokenizer, add_generation_prompt=False)
    while len(final_ids) > max_length:
        body = _body(msgs)
        if len(body) <= 2:  # only the last exchange left and it still does not fit
            return None
        msgs = head + body[2:]
        final_ids = _render_ids(msgs, tokenizer, add_generation_prompt=False)

    a_idx = _assistant_indices(msgs)
    if len(a_idx) < max(1, min_turns):
        return None

    labels = [_IGNORE] * len(final_ids)
    for j in a_idx:
        prefix = _render_ids(msgs[:j], tokenizer, add_generation_prompt=True)
        full = _render_ids(msgs[:j + 1], tokenizer, add_generation_prompt=False)
        # Prefix-consistency: the incremental renders must be literal prefixes of
        # the final render, else the span arithmetic would mislabel tokens.
        if (full != final_ids[:len(full)] or prefix != full[:len(prefix)]
                or len(prefix) >= len(full)):
            return None
        for p in range(len(prefix), len(full)):
            labels[p] = final_ids[p]

    if len(final_ids) != len(labels):
        raise AssertionError("input_ids/labels length mismatch")
    if not any(lab != _IGNORE for lab in labels):
        return None
    return {"input_ids": final_ids, "labels": labels}
