"""capture/interview_answer_gate.py -- answer-quality gate MECHANISM for the
guided interview (quick task 261023-gxq; SPEC-4.5 / SPEC-7-D3).

What ships here (unit-tested against a FakeStore ONLY):
  * interview_row_id(qid) .. the LINKAGE PRIMITIVE:
        deterministic_event_id("developer_answered", qid)
  * classify_answer ....... pure classifier for low-value answers
  * flag_row_pending_review  the reversible /prune-rs skip flag; HARD-FAILS
                            when the row cannot be resolved
  * review_interview_answers the scan that ties them together

What does NOT ship (deferred -- see 261023-gxq-deferred-items.md #4):
LIVE flagging. No current training-row writer produces a row keyed by
interview_row_id(qid) (capture/chatml.py and capture/style_capture.py mint
uuid4; an interview answer today becomes a draft SKILL plus a
`developer_answered` raw event, not an examples.jsonl row). So on live data
there is no interview row to flag yet.

BINDING CONTRACT for the deferred follow-up: when it materializes an
interview answer's training row it MUST set `row_id = interview_row_id(qid)`
(idempotently -- check existing row_ids first), NOT uuid4. Only then does
this gate bite in production.

FLAG-FOR-REVIEW, never delete, never auto-train: the flag is the existing
reversible `skipped` flag (`/prune-rs`; `/unprune-rs` restores the row, which
stays on disk). Every log line uses the `[interview-gate] dev_id={dev_id!r}`
prefix and never contains answer content.
"""

from __future__ import annotations

import re

from capture.raw_event import deterministic_event_id

__all__ = [
    "GuidedInterviewLinkageError",
    "interview_row_id",
    "classify_answer",
    "flag_row_pending_review",
    "review_interview_answers",
]

_ORIGIN = "guided_interview"
_MIN_WORDS = 5  # SPEC-4.5: <=4 words is low-value
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_PLACEHOLDER_RE = re.compile(
    r"^\W*(?:test(?:ing)?(?:\s+test(?:ing)?)*|asdf+|qwerty|xxx+|lorem(?:\s+ipsum)?|todo|tbd|n/?a|none|nothing|\.+|-+)\W*$",
    re.I,
)
_OBVIOUS_TEST_RE = re.compile(
    r"^\W*(?:what\s+is\s+)?\d+\s*(?:\+|-|\*|/|x|plus|minus|times)\s*\d+\s*[?=]?\s*\d*\W*$"
    r"|\bthis\s+is\s+a\s+test\b|\btesting[,\s]+1[,\s]+2\b|\b(?:deliberately|intentionally|on\s+purpose)\s+wrong\b",
    re.I,
)


class GuidedInterviewLinkageError(RuntimeError):
    """An interview answer's training row could not be resolved for
    flagging. A HARD failure: never a silent or logged-and-ignored skip."""


def interview_row_id(qid: str) -> str:
    """The training-row id for an interview answer: the SAME id
    capture/inquiry.py stamps on the `developer_answered` raw event for this
    qid. The deferred row-materialization MUST use it (binding contract)."""
    return deterministic_event_id("developer_answered", qid)


def _log(dev_id: str, message: str) -> None:
    print(f"[interview-gate] dev_id={dev_id!r} {message}", flush=True)


def _norm(text: str) -> str:
    return " ".join(w.lower() for w in _WORD_RE.findall(text or ""))


def classify_answer(answer_text: str, question_text: str = "") -> tuple[bool, str]:
    """SPEC-4.5. Returns (is_low_value, reason). Pure and deterministic.

    Checked in order: test-noise (empty / punctuation / placeholder), obvious
    test ("what is 1+1", "this is a test"), too-short (<=4 words),
    counter-question (a short answer that is itself a question or merely
    echoes the question). A long answer that happens to end in a rhetorical
    "?" is substantive and passes. Substantive -> (False, "ok")."""
    text = (answer_text or "").strip()
    words = _WORD_RE.findall(text)
    if not words or _PLACEHOLDER_RE.match(text):
        return True, "test-noise"
    if _OBVIOUS_TEST_RE.search(text):
        return True, "obvious-test"
    if len(words) < _MIN_WORDS:
        return True, "too-short"
    if question_text and _norm(text) == _norm(question_text):
        return True, "counter-question"
    if text.endswith("?") and len(words) < 25:
        return True, "counter-question"
    return False, "ok"


def flag_row_pending_review(dev_id: str, row_id: str, store, *, reason: str, qid: str | None = None) -> dict:
    """Mark `row_id` skipped-pending-owner-review via the existing /prune-rs
    backend `store.update_training_rows_skipped(dev_id, [row_id], True)`
    (reversible, row stays on disk, `/unprune-rs` overrides). Raises
    GuidedInterviewLinkageError if the store reports the row `not_found` --
    no silent skip. Never deletes, never auto-trains (SPEC-7-D3)."""
    result = store.update_training_rows_skipped(dev_id, [row_id], True)
    if row_id in (result or {}).get("not_found", []):
        raise GuidedInterviewLinkageError(
            f"interview answer row {row_id} (qid={qid}) not found for flagging -- "
            "the answer path must materialize it with row_id=interview_row_id(qid)"
        )
    return {"qid": qid, "row_id": row_id, "reason": reason, "action": "owner-review", "result": result}


def review_interview_answers(dev_id: str, store) -> list[dict]:
    """Scan this developer's guided-interview answers and flag every
    low-value one for owner review, keyed by `interview_row_id(qid)`.

    Origin comes from the QUESTION record (`selection_signals.origin ==
    "guided_interview"`, stamped at enqueue) -- never from a training row,
    which carries no such field. The answer text comes from the matching
    `developer_answered` raw event (payload qid/answer_text).

    A totally unreadable store (the top-level reads raise) logs and returns
    []. A RESOLVED low-value interview answer whose row cannot be flagged
    raises GuidedInterviewLinkageError -- it is NOT swallowed. Not wired as a
    live owner command in this increment (deferred)."""
    try:
        interview_qs = {
            r["qid"]: r
            for r in (store.list_questions(dev_id) or [])
            if (r.get("selection_signals") or {}).get("origin") == _ORIGIN and r.get("qid")
        }
        events = store.list_raw_events(dev_id) or []
    except Exception as exc:  # noqa: BLE001 - an unreadable store is fail-safe empty
        _log(dev_id, f"review read failed: {type(exc).__name__}")
        return []

    answers: dict[str, str] = {}
    for event in events:
        if event.get("event_kind") != "developer_answered":
            continue
        payload = event.get("payload") or {}
        qid = payload.get("qid")
        if qid in interview_qs:
            answers[qid] = payload.get("answer_text") or ""

    surfaced: list[dict] = []
    for qid, answer in answers.items():
        low, reason = classify_answer(answer, interview_qs[qid].get("question", ""))
        if not low:
            continue
        surfaced.append(flag_row_pending_review(dev_id, interview_row_id(qid), store, reason=reason, qid=qid))
    return surfaced
