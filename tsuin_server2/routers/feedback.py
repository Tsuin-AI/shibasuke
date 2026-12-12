"""Hypothesis delivery + Personal Feedback capture (CAP-03/CAP-04).

POST /feedback is the single, shape-checked writer of
examples/training_rows.jsonl (D-07/Pitfall 5): it builds the row via
capture.chatml.build_training_row, runs chatml.assert_row_shape as a
conformance guard, then persists it through CorpusStore -- no other code
path in this router (or anywhere else) writes to that file. Skips are a
distinct, instrumented event (D-03) that re-surfaces the hypothesis once
before being dropped -- a skip NEVER produces a training row.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from capture import config  # get_fastweights_enabled() -- checked FIRST, before any fastweights import (Pitfall 8)
from capture.chatml import assert_row_shape, build_training_row
from capture.conversation_feedback import capture_conversation_feedback
from capture.raw_event import assert_raw_event_shape, build_raw_event, deterministic_event_id
from capture.security import require_secret
from cloud_memory import get_memory_provider  # optional pluggable cloud memory (quick task 260725-hv7)
from diff_store import commit_key  # join-key format shared with the local diff store (quick task 260725-l62)
from storage.corpus_store import CorpusStore
from storage.provider import get_store

router = APIRouter(prefix="/feedback", tags=["feedback"], dependencies=[Depends(require_secret)])

_MAX_SKIPS_BEFORE_DROP = 2  # D-03: re-surfaces once, dropped on the second skip


class FeedbackSubmission(BaseModel):
    dev_id: str
    hypothesis_id: str
    free_text: str = Field(..., max_length=10_000)
    intent: Optional[str] = Field(default=None, max_length=2_000)
    why: Optional[str] = Field(default=None, max_length=2_000)
    alternatives: Optional[str] = Field(default=None, max_length=2_000)
    gotchas: Optional[str] = Field(default=None, max_length=2_000)


class FeedbackSkip(BaseModel):
    dev_id: str
    hypothesis_id: str


class ConversationFeedback(BaseModel):
    dev_id: str
    question: str = Field(min_length=1, max_length=8000)
    twin_answer: str = Field(min_length=1, max_length=8000)
    correction: Optional[str] = Field(default=None, max_length=8000)
    endorse: bool = False
    # Desktop "Teach (multi-turn)" session tagging (quick 261119-0jm). Optional:
    # absent => single-turn behavior, byte-identical to before.
    session_id: Optional[str] = Field(default=None, max_length=200)
    turn_index: Optional[int] = Field(default=None, ge=0)


@router.get("/health")
def health():
    return {"status": "ok", "router": "feedback"}


@router.post("")
def submit_feedback(payload: FeedbackSubmission, store: CorpusStore = Depends(get_store)):
    pending = store.get_pending_hypothesis(payload.dev_id, payload.hypothesis_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="pending hypothesis not found")

    structured_fields = {
        k: v
        for k, v in {
            "intent": payload.intent,
            "why": payload.why,
            "alternatives": payload.alternatives,
            "gotchas": payload.gotchas,
        }.items()
        if v
    }

    # dev_name: no separate display-name field exists yet in the corpus
    # schema -- dev_id is the same stand-in already used by the
    # hypothesis-generation path (01-02 decision), kept consistent here.
    row = build_training_row(
        dev_id=payload.dev_id,
        dev_name=payload.dev_id,
        repo=pending.get("repo", ""),
        commit_sha=pending.get("sha", ""),
        diff_or_summary=pending.get("diff_or_summary", ""),
        twin_think=pending.get("twin_think", ""),
        twin_hypothesis=pending.get("twin_hypothesis", ""),
        developer_feedback=payload.free_text,
        structured_fields=structured_fields or None,
        diff_depth=pending.get("diff_depth", ""),
    )
    assert_row_shape(row)

    # Raw-event dual-write, feedback_given (Phase 7 plan 07-05, BETA-03):
    # ADDITIVE alongside the training-row write below, never in place of it.
    # `row_id`/`timestamp` are COPIED from the row just built, never minted
    # here -- this is the single most load-bearing detail in the plan:
    # capture/chatml.py mints row_id with uuid4() and timestamp with now(),
    # so the only way Phase 8 can re-derive this row byte-for-byte is if the
    # raw event carries the values decided once, at capture time. A later
    # editor "tidying up" by regenerating either value here would silently
    # break BETA-04. `structured_fields` is the SAME dict object built above
    # (not rebuilt/re-sorted) so its key insertion order is preserved.
    # Placed BEFORE remove_pending_hypothesis so nothing is lost if the
    # pending record is deleted before this append runs. Best-effort, same
    # try/except+print idiom as the cloud-memory/fastweights blocks below,
    # gated on config.get_raw_events_enabled() (the Pitfall-7 rollback lever).
    if config.get_raw_events_enabled():
        try:
            feedback_event = build_raw_event(
                payload.dev_id,
                "feedback_given",
                "web_elicit",
                {
                    "hypothesis_id": payload.hypothesis_id,
                    "sha": pending.get("sha", ""),
                    "free_text": payload.free_text,
                    "structured_fields": structured_fields,
                    "row_id": row["row_id"],
                },
                event_id=deterministic_event_id("feedback_given", row["row_id"]),
                ts=row["timestamp"],
            )
            assert_raw_event_shape(feedback_event)
            store.append_raw_event(payload.dev_id, feedback_event)
        except Exception as _exc:  # noqa: BLE001 - must never break the feedback path
            print(f"[raw_event] feedback_given append failed: {type(_exc).__name__}", flush=True)

    store.append_training_row(payload.dev_id, row)
    store.remove_pending_hypothesis(payload.dev_id, payload.hypothesis_id)

    # Optional pluggable cloud memory (quick task 260725-hv7): this is the
    # TRUE outcome source -- the developer's Personal Feedback + the twin's
    # commit-hypothesis genuinely produce a resolved outcome here (POST
    # /complete has no such outcome). Best-effort: never let a cloud-memory
    # problem affect the 200 "saved" response or the training-row write
    # above, both of which already completed by this point.
    try:
        memory_provider = get_memory_provider()
        repo = pending.get("repo", "")
        sha = pending.get("sha", "")
        diff_or_summary = pending.get("diff_or_summary", "")
        twin_hypothesis = pending.get("twin_hypothesis", "")
        feedback_text = payload.free_text
        if structured_fields:
            feedback_text = f"{feedback_text}\n\n{json.dumps(structured_fields)}"
        # conv_id join (quick task 260725-l62): commit_key(sha) is the SAME
        # value events.py keyed the local verbatim DiffStore record with, so
        # xtrace facts ingested for this commit share a stable, deterministic
        # conv_id that a later recall can join back to the exact local diff.
        # Falls back to payload.hypothesis_id only when sha is empty (no
        # commit to key off of).
        conv_id = commit_key(sha) if sha else payload.hypothesis_id
        memory_provider.ingest(
            messages=[
                {
                    "role": "user",
                    "content": f"Commit {sha[:7]} in {repo}:\n{diff_or_summary}",
                },
                {"role": "assistant", "content": twin_hypothesis},
                {"role": "user", "content": feedback_text},
            ],
            user_id=payload.dev_id,
            conv_id=conv_id,
            outcome="resolved",
        )
    except Exception as _exc:  # noqa: BLE001 - belt-and-suspenders on top of the provider's own guard
        print(f"[cloud_memory] feedback ingest failed: {type(_exc).__name__}", flush=True)

    # Fast-Weight Memory (Tier 1) write trigger (FW-01/FW-07): a substantive
    # Personal Feedback correction is the ONLY event this phase writes to the
    # fast memory on. Gated behind the kill-switch FIRST -- twin.fastweights
    # is imported INSIDE this guard/try, never at module top level, so a
    # disabled deployment (the default) never pays any of its import cost and
    # this whole block is a no-op. Best-effort, mirrors the cloud-memory
    # block above: a fast-memory write failure must never affect the 200
    # "saved" response or the training-row write, both already completed.
    if config.get_fastweights_enabled():
        free_text = payload.free_text.strip()
        if free_text:
            try:
                from twin.fastweights import get_memory

                key_text = pending.get("diff_or_summary", "") or pending.get("twin_hypothesis", "")
                value_text = free_text
                if structured_fields:
                    value_text = f"{value_text}\n\n{json.dumps(structured_fields)}"
                sha = pending.get("sha", "")
                source = f"commit:{sha[:7]}" if sha else payload.hypothesis_id
                ts = datetime.now(timezone.utc).isoformat()

                get_memory(payload.dev_id).write(key_text, value_text, source=source, ts=ts)
            except Exception as _exc:  # noqa: BLE001 - a fast-memory write must never affect the response
                print(f"[fastweights] write failed: {type(_exc).__name__}", flush=True)

    summary = payload.intent or payload.free_text
    if len(summary) > 200:
        summary = summary[:200] + "..."
    store.append_profile_observation(
        payload.dev_id,
        f"Commit {pending.get('sha', '')[:7]} in {pending.get('repo', '')}: {summary}",
    )

    return {"status": "saved", "row_id": row["row_id"]}


@router.post("/skip")
def skip_feedback(payload: FeedbackSkip, store: CorpusStore = Depends(get_store)):
    store.record_skip_event(payload.dev_id, payload.hypothesis_id)

    pending = store.get_pending_hypothesis(payload.dev_id, payload.hypothesis_id)
    if pending is None:
        raise HTTPException(status_code=404, detail="pending hypothesis not found")

    skip_count = pending.get("skip_count", 0) + 1
    if skip_count >= _MAX_SKIPS_BEFORE_DROP:
        store.remove_pending_hypothesis(payload.dev_id, payload.hypothesis_id)
    else:
        store.update_pending_hypothesis(payload.dev_id, payload.hypothesis_id, {"skip_count": skip_count})

    return {"status": "skipped", "skip_count": skip_count}


@router.get("/pending/{dev_id}")
def list_pending(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.list_pending_hypotheses(dev_id)


@router.post("/conversation")
def submit_conversation_feedback(payload: ConversationFeedback, store: CorpusStore = Depends(get_store)):
    """Desktop-chat feedback. endorse=True logs an isolated positive SIGNAL (KV
    'chat_endorsements', no training row -- a row with correction==answer would
    create degenerate chosen==rejected DPO pairs). Otherwise a non-empty
    correction becomes a conversation-feedback ChatML training row (source
    'desktop_chat')."""
    if payload.endorse:
        kv = store.get_kv(payload.dev_id) or {}
        endorsements = list(kv.get("chat_endorsements", []))
        endorsements.append(
            {
                "question": payload.question,
                "twin_answer": payload.twin_answer,
                "ts": datetime.now(timezone.utc).isoformat(),
                "session_id": payload.session_id,
            }
        )
        store.set_kv(payload.dev_id, {"chat_endorsements": endorsements})
        return {"status": "endorsed", "count": len(endorsements)}

    correction = (payload.correction or "").strip()
    if not correction:
        raise HTTPException(status_code=422, detail="correction required unless endorse=true")
    row = capture_conversation_feedback(
        dev_id=payload.dev_id,
        question=payload.question,
        twin_answer=payload.twin_answer,
        correction=correction,
        source="desktop_chat",
        session_id=(payload.session_id or ""),
        turn_index=payload.turn_index,
    )
    return {"status": "saved", "row_id": row.get("row_id")}
