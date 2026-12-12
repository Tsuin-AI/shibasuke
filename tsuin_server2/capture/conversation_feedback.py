"""Capture Personal Feedback from a corrected conversation turn (CAP-04, D-07).

The second Personal-Feedback source alongside git commits: when the developer
corrects the twin's answer in a live conversation (Discord today), that
(question -> twin answer -> correction) turn becomes a ChatML training row and
is appended to the SAME data/{dev_id}/examples/training_rows.jsonl the commit
path writes and the trainer (training/dataset_builder.py) reads. No new storage
surface, no new training path — just a new elicitation surface.

Wiring (main.py -> twin.discord_bots.run_all_bots): the Discord bot invokes
`capture_conversation_feedback` as its `on_feedback` callback, gated to the
authoritative developer (see discord_bots.resolve_owner_id). This module does
NOT import discord — it is surface-agnostic, so a future chat surface can reuse
it unchanged.
"""

from __future__ import annotations

from capture.chatml import assert_row_shape, build_conversation_training_row
from capture.config import get_raw_events_enabled
from capture.raw_event import assert_raw_event_shape, build_raw_event, deterministic_event_id
from storage.provider import get_store


def capture_conversation_feedback(
    dev_id: str,
    question: str,
    twin_answer: str,
    correction: str,
    source_ref: str = "",
    twin_think: str = "",
    source: str = "discord_dm",
    session_id: str = "",
    turn_index: int | None = None,
) -> dict:
    """Build a conversation-sourced ChatML training row and append it.

    Returns the written row (its `row_id` is used by the caller to confirm
    capture to the developer). Raises AssertionError via `assert_row_shape`
    if the row drifts from the contract before it is ever written.
    """
    row = build_conversation_training_row(
        dev_id=dev_id,
        dev_name=dev_id,  # dev_id is the display-name stand-in, matching the commit path
        question=question,
        twin_think=twin_think,
        twin_answer=twin_answer,
        developer_feedback=correction,
        structured_fields=None,
        source_ref=source_ref,
    )
    assert_row_shape(row)

    # Raw-event dual-write, question_asked/twin_answered/correction_given
    # (Phase 7 plan 07-05, BETA-03): this is the path research/ARCHITECTURE.md
    # flags as "the same problem, worse" -- today the question, the twin's
    # answer, and the correction exist nowhere except inside this row's
    # `messages` array. Built AFTER `row` so `row_id`/`timestamp` are
    # available to copy (never minted here -- same load-bearing reasoning as
    # the feedback-router dual-write), appended BEFORE the training row
    # itself. Best-effort: this function previously had NO exception
    # handling at all, so this try/except wraps ONLY the new code, leaving
    # `assert_row_shape`'s existing raise-on-shape-drift behavior untouched.
    # Gated on get_raw_events_enabled() (the Pitfall-7 rollback lever).
    if get_raw_events_enabled():
        try:
            store_ = get_store()
            question_ref = source_ref or deterministic_event_id("question_asked", row["row_id"])
            # Explicit teaching-session tag (quick 261119-0jm): added to each
            # payload ONLY when set, so untagged events stay byte-identical.
            session_extra: dict = {}
            if session_id:
                session_extra["session_id"] = session_id
                if turn_index is not None:
                    session_extra["turn_index"] = turn_index
            question_event = build_raw_event(
                dev_id,
                "question_asked",
                source,
                {"question": question, "source_ref": question_ref, **session_extra},
                event_id=deterministic_event_id("question_asked", row["row_id"]),
                ts=row["timestamp"],
            )
            # twin_answered stores the twin's exact answer/reasoning ONCE, at
            # the moment it was said -- machine output that must be REPLAYED
            # later, never regenerated (same principle as hypothesis_generated
            # on the commit path).
            answered_event = build_raw_event(
                dev_id,
                "twin_answered",
                source,
                {"question_ref": question_ref, "twin_answer": twin_answer, "twin_think": twin_think,
                 **session_extra},
                event_id=deterministic_event_id("twin_answered", row["row_id"]),
                ts=row["timestamp"],
            )
            correction_event = build_raw_event(
                dev_id,
                "correction_given",
                source,
                {"question_ref": question_ref, "correction": correction, "row_id": row["row_id"],
                 **session_extra},
                event_id=deterministic_event_id("correction_given", row["row_id"]),
                ts=row["timestamp"],
            )
            for event in (question_event, answered_event, correction_event):
                assert_raw_event_shape(event)
            for event in (question_event, answered_event, correction_event):
                store_.append_raw_event(dev_id, event)
        except Exception as _exc:  # noqa: BLE001 - must never break the conversation-feedback path
            print(f"[raw_event] conversation dual-write failed: {type(_exc).__name__}", flush=True)

    get_store().append_training_row(dev_id, row)
    return row
