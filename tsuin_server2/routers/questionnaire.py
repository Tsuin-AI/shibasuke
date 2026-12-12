"""Adaptive onboarding questionnaire -> profile.md (CAP-02 / D-08/D-09/D-10).

Bounded to at most one LLM-generated follow-up per dimension (D-09) so the
flow "starts short" rather than becoming an open-ended interrogation
(01-RESEARCH.md Anti-Feature). Per-question "Prefer not to answer" is
honored non-blockingly -- a skip still advances past the dimension, it
never raises or halts the flow.

State lives in the per-developer key-value memory (memory/kv.json, via
CorpusStore.get_kv/set_kv) under the "questionnaire" key so GET /next and
POST /answer -- independent HTTP requests -- can resume the same flow.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import twin as _twin
from capture.inference import generate_completion
from capture.profile import DIMENSIONS, build_profile_markdown
from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.provider import get_store

router = APIRouter(prefix="/questionnaire", tags=["questionnaire"], dependencies=[Depends(require_secret)])


def _training_detail() -> dict:
    """The 503 detail body for a busy GPU (training or a research experiment,
    quick task 260903-gbz). Name kept as-is (callers/tests depend on the
    shape); `status` is now the busy reason rather than a hardcoded literal,
    so an experiment surfaces as "experiment" instead of falsely claiming
    "training"."""
    return {"status": _twin.busy_reason(), "message": _twin.busy_wait_message(), "retry_after": 30}

BASE_QUESTIONS = {
    "decision_making": "When you hit a tricky implementation choice, how do you usually decide what to do?",
    "tech_tooling": "What tools, languages, or frameworks do you reach for by default, and why?",
    "domains": "What parts of the codebase or problem domains do you know best?",
    "communication": (
        "How do you like feedback and explanations delivered -- terse and direct, "
        "or detailed with context?"
    ),
}

_KV_KEY = "questionnaire"

# Allowlist mapping the app language code -> language name interpolated into the
# follow-up prompt. The raw client-supplied code is NEVER put in the prompt; an
# unknown/absent code collapses to "English" (T-g84-01).
LANG_NAMES = {
    "en": "English",
    "zh-Hans": "Simplified Chinese",
    "zh-Hant": "Traditional Chinese",
    "ms": "Malay",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
}


class QuestionnaireAnswer(BaseModel):
    dev_id: str
    dimension: str
    question_id: str
    answer: Optional[str] = Field(default=None, max_length=5_000)
    skipped: bool = False
    language: Optional[str] = None


@router.get("/health")
def health():
    return {"status": "ok", "router": "questionnaire"}


def _fresh_state() -> dict:
    return {
        "dimension_index": 0,
        "stage": "base",  # "base" | "followup"
        "answers": {},
        "current_followup_question": None,
        "max_reached": 0,
    }


def _load_state(store: CorpusStore, dev_id: str) -> dict:
    kv = store.get_kv(dev_id)
    state = kv.get(_KV_KEY)
    return state if state else _fresh_state()


def _frontier(state: dict) -> int:
    """Highest reachable dimension index: the furthest the user has visited,
    clamped to the last dimension (so a completed questionnaire exposes all)."""
    mr = state.get("max_reached", state.get("dimension_index", 0))
    return min(len(DIMENSIONS) - 1, max(state.get("dimension_index", 0), mr))


def _reached_dims(state: dict) -> list:
    return [DIMENSIONS[i] for i in range(_frontier(state) + 1)]


def _save_state(store: CorpusStore, dev_id: str, state: dict) -> None:
    store.set_kv(dev_id, {_KV_KEY: state})


def _maybe_generate_followup(dimension: str, answer: str, language: Optional[str] = None) -> Optional[str]:
    """Return one follow-up question, or None if unavailable/unwanted.

    Bounded to a single call per dimension by the caller (D-09) -- this
    helper never loops or retries. Degrades gracefully (returns None
    instead of raising) if the model isn't loaded, e.g. in a unit-test
    context, so the questionnaire flow never hard-fails on a missing model.
    """
    if not answer or not answer.strip():
        return None
    lang_name = LANG_NAMES.get(language or "en", "English")
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an AI Twin conducting a short onboarding interview. "
                    "Ask exactly ONE brief, specific follow-up question based on the "
                    f"developer's answer, written in {lang_name}. "
                    "If no follow-up is needed, reply with exactly 'NONE' (in English)."
                ),
            },
            {"role": "user", "content": f"Dimension: {dimension}\nDeveloper's answer: {answer}"},
        ]
        text = generate_completion(messages, max_new_tokens=128).strip()
    except RuntimeError:
        return None
    if not text or text.upper().startswith("NONE"):
        return None
    return text


@router.get("/next")
def next_question(dev_id: str, store: CorpusStore = Depends(get_store)):
    state = _load_state(store, dev_id)

    if state["dimension_index"] >= len(DIMENSIONS):
        return {"done": True, "profile_path": "profile.md"}

    dimension = DIMENSIONS[state["dimension_index"]]

    if state["stage"] == "followup" and state.get("current_followup_question"):
        return {
            "done": False,
            "dimension": dimension,
            "question_id": f"{dimension}_followup",
            "question": state["current_followup_question"],
            "answer": "",
            "answered": list(state["answers"].keys()),
            "reached": _reached_dims(state),
        }

    return {
        "done": False,
        "dimension": dimension,
        "question_id": f"{dimension}_base",
        "question": BASE_QUESTIONS[dimension],
        "answer": state["answers"].get(dimension, ""),
        "answered": list(state["answers"].keys()),
        "reached": _reached_dims(state),
    }


@router.post("/answer")
def submit_answer(payload: QuestionnaireAnswer, store: CorpusStore = Depends(get_store)):
    if payload.dimension not in DIMENSIONS:
        raise HTTPException(status_code=422, detail="unknown dimension")

    state = _load_state(store, payload.dev_id)
    dimension = payload.dimension
    answer_text = None if payload.skipped else (payload.answer or None)

    if payload.question_id.endswith("_base"):
        if answer_text:
            state["answers"][dimension] = answer_text

        # _maybe_generate_followup is the ONLY generate_completion call site in
        # this flow, reached only when there's a non-empty answer to follow up
        # on -- guard right before it so submit_answer degrades with a clear
        # 503 instead of racing the offloaded model (or silently swallowing
        # the RuntimeError into "no follow-up" while training).
        if not payload.skipped and answer_text and _twin.busy_reason() is not None:
            raise HTTPException(status_code=503, detail=_training_detail())
        followup = None if payload.skipped else _maybe_generate_followup(dimension, answer_text or "", payload.language)
        if followup:
            state["stage"] = "followup"
            state["current_followup_question"] = followup
        else:
            state["dimension_index"] += 1
            state["max_reached"] = max(state.get("max_reached", 0), state["dimension_index"])
            state["stage"] = "base"
            state["current_followup_question"] = None
    else:  # "_followup"
        if answer_text:
            prior = state["answers"].get(dimension, "")
            state["answers"][dimension] = f"{prior}\n\nFollow-up: {answer_text}".strip()
        state["dimension_index"] += 1
        state["max_reached"] = max(state.get("max_reached", 0), state["dimension_index"])
        state["stage"] = "base"
        state["current_followup_question"] = None

    done = state["dimension_index"] >= len(DIMENSIONS)
    profile_path = None
    if done:
        markdown = build_profile_markdown(payload.dev_id, state["answers"])
        store.write_profile(payload.dev_id, markdown)
        profile_path = "profile.md"

    _save_state(store, payload.dev_id, state)

    return {"status": "answer_saved", "done": done, "profile_path": profile_path}


class QuestionnaireGoto(BaseModel):
    dev_id: str
    dimension: str


@router.post("/goto")
def goto_dimension(payload: QuestionnaireGoto, store: CorpusStore = Depends(get_store)):
    """Jump the cursor to an already-reached dimension so the user can review/
    edit its answer (clickable progress chips). Only dimensions at/before the
    reached frontier (max_reached) may be visited; you cannot skip ahead. The
    frontier is never lowered here -- only the cursor moves."""
    if payload.dimension not in DIMENSIONS:
        raise HTTPException(status_code=422, detail="unknown dimension")
    state = _load_state(store, payload.dev_id)
    idx = DIMENSIONS.index(payload.dimension)
    if idx > _frontier(state):
        raise HTTPException(status_code=409, detail="dimension not reached yet")
    state["dimension_index"] = idx
    state["stage"] = "base"
    state["current_followup_question"] = None
    _save_state(store, payload.dev_id, state)
    return {
        "done": False,
        "dimension": payload.dimension,
        "question_id": f"{payload.dimension}_base",
        "question": BASE_QUESTIONS[payload.dimension],
        "answer": state["answers"].get(payload.dimension, ""),
        "answered": list(state["answers"].keys()),
        "reached": _reached_dims(state),
    }


class QuestionnaireReset(BaseModel):
    dev_id: str


@router.post("/reset")
def reset_questionnaire(payload: QuestionnaireReset, store: CorpusStore = Depends(get_store)):
    """Re-enter the questionnaire from the first dimension, KEEPING answers so
    they pre-fill (used by "Redo onboarding"). Preserves the reached frontier so
    every previously-visited dimension stays clickable."""
    state = _load_state(store, payload.dev_id)
    # Preserve how far they'd gotten so all visited dims remain reachable.
    state["max_reached"] = _frontier(state)
    state["dimension_index"] = 0
    state["stage"] = "base"
    state["current_followup_question"] = None
    _save_state(store, payload.dev_id, state)
    return {"status": "reset", "reached": _reached_dims(state)}
