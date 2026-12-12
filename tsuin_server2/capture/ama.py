"""Thin async wrapper over `routers.questionnaire` for the Discord `/ama`
surface (quick task 260902-d5i).

This module owns NO question logic, NO dimension list, and NO follow-up
prompt -- all of that already exists in `routers/questionnaire.py` and is
called here, never re-implemented. It is the lazily resolved default for
`discord_bots`' `on_ama` / `on_ama_answer` handlers, exactly the same idiom
`capture.inquiry.handle_owner_reply` already uses as the default for
`on_owner_dm`.

On the name: "/ama" reads as "ask me anything", but the direction here is
INVERTED -- the TWIN asks the DEVELOPER a few onboarding questions it might
have missed. That inversion is the feature (elicitation, not Q&A).

The questionnaire is a ONE-SHOT onboarding pass (four dimensions, at most
one follow-up each -- eight questions, once, forever). It writes
`profile.md`, a retrieval source the twin grounds on. It writes ZERO
training rows. The RECURRING elicitation path -- one grounded "why"
question per landed commit, filed as a SKILL.md -- is `capture/inquiry.py`,
reached via the owner-DM route. This module does not touch that path.
"""

from __future__ import annotations

import asyncio

# The exact pre-registered suffix appended to twin.training_wait_message()'s
# prefix when the questionnaire's /answer route 503s because a training run
# is in progress. The mirrored site is webserver/app.py -- that file is a
# separate deployable and cannot import from tsuin_server2, so the literal
# is duplicated there with a comment naming this file; the two must stay
# byte-identical (verified by an automated comparison in this plan's Task 2
# verify block, not by inspection).
AMA_BUSY_SUFFIX = "Your answer wasn't recorded — send it again once training finishes."

# The sibling suffix for a non-training busy reason (quick task 260903-gbz:
# a research experiment holding the GPU). AMA_BUSY_SUFFIX above says "once
# training finishes" -- appending it unconditionally would make an
# experiment-busy reply say "training" even after the prefix was fixed to
# stop saying it, which is exactly the false impression this whole task
# exists to remove. webserver/app.py has no experiment path yet (it has no
# sentinel-aware busy layer to route through), so there is nothing to mirror
# here today.
AMA_BUSY_SUFFIX_EXPERIMENT = "Your answer wasn't recorded — send it again shortly."

# The terminal message once all four dimensions are done. States plainly
# that the pass is one-shot, that profile.md was written, and that the
# RECURRING "what were you thinking" questions come from commits (the
# inquisitive-twin path), not from this command. No reset instruction is
# invented here -- none exists yet (see the filed todo).
AMA_DONE_TEXT = (
    "That's the full onboarding pass — four questions, done, once. Your profile.md has "
    "been written from your answers, and I'll ground future answers on it.\n\n"
    "This is a one-shot pass, not an ongoing thing: I won't keep asking you /ama "
    "questions. The way I keep learning day to day is when you land a commit — I'll "
    "ask you a short grounded \"why\" about it and file your answer, if you confirm it."
)


def _question_text(dimension: str, question_id: str, question: str) -> str:
    return (
        f"**{dimension.replace('_', ' ').title()}** — reply to *this* message with your "
        f"answer, or reply `skip` to move on.\n\n{question}"
    )


async def handle_ama_command(dev_id: str, *, store=None) -> dict:
    """Start (or resume) the questionnaire for dev_id and return the next
    question (or the terminal message if already done).

    Return shape (same for both functions in this module):
        {"text": str, "done": bool, "busy": bool,
         "dimension": str | None, "question_id": str | None}

    The caller (discord_bots' /ama command handler) needs `dimension` /
    `question_id` to remember alongside the message id it just sent, so a
    later reply can be routed back to `handle_ama_answer`.
    """
    from routers.questionnaire import next_question  # lazy: avoid pulling the router graph at import time
    from storage.provider import get_store

    store = store or get_store()
    result = await asyncio.to_thread(next_question, dev_id, store)

    if result.get("done"):
        return {"text": AMA_DONE_TEXT, "done": True, "busy": False, "dimension": None, "question_id": None}

    dimension = result["dimension"]
    question_id = result["question_id"]
    text = _question_text(dimension, question_id, result["question"])
    return {"text": text, "done": False, "busy": False, "dimension": dimension, "question_id": question_id}


async def handle_ama_answer(
    dev_id: str,
    dimension: str,
    question_id: str,
    answer: str,
    *,
    skipped: bool = False,
    store=None,
) -> dict:
    """Submit an answer (or a skip) for the remembered (dimension,
    question_id), then return the next question / terminal message.

    Runs the sync router calls in a thread (`asyncio.to_thread`) because
    `submit_answer` can invoke a 128-token `generate_completion`, which
    would otherwise block the bot's whole event loop for its duration --
    this restores the same concurrency the HTTP path already gets for free
    from Starlette's threadpool, it does not introduce new behaviour.

    On a 503 (training in progress): the router's guard raises BEFORE
    `_save_state`, so the answer genuinely was not recorded. Returns
    `busy=True` and a message ending in the exact pre-registered
    `AMA_BUSY_SUFFIX` -- and, critically, does NOT advance/consume anything,
    so the caller's remembered `ama_context` entry for this message should
    be left in place: a re-reply must still work.
    """
    import twin as _twin
    from fastapi import HTTPException
    from routers.questionnaire import QuestionnaireAnswer, next_question, submit_answer
    from storage.provider import get_store

    store = store or get_store()
    payload = QuestionnaireAnswer(
        dev_id=dev_id,
        dimension=dimension,
        question_id=question_id,
        answer=None if skipped else answer,
        skipped=skipped,
    )

    try:
        await asyncio.to_thread(submit_answer, payload, store)
    except HTTPException as exc:
        if exc.status_code == 503:
            # The router's _training_detail() dict carries the busy reason
            # under "status" (quick task 260903-gbz) -- reuse it so the
            # message and the suffix agree on why we're busy, rather than
            # re-reading twin state a second time. detail.get("message") is
            # the training OR experiment text; fall back to
            # busy_wait_message()/training_wait_message() if the 503 wasn't
            # one of ours (no dict detail), so any other 503 still produces
            # text. Only "training" gets AMA_BUSY_SUFFIX's "training
            # finishes" wording -- an experiment gets a reason-appropriate
            # sibling (AMA_BUSY_SUFFIX_EXPERIMENT) so the /ama surface never
            # says "training" while a research experiment holds the GPU.
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            reason = detail.get("status")
            message = detail.get("message") or _twin.busy_wait_message() or _twin.training_wait_message()
            suffix = AMA_BUSY_SUFFIX_EXPERIMENT if reason == "experiment" else AMA_BUSY_SUFFIX
            text = f"{message} {suffix}"
            return {"text": text, "done": False, "busy": True, "dimension": dimension, "question_id": question_id}
        return {
            "text": f"Sorry — that didn't go through (status {exc.status_code}). Try again.",
            "done": False,
            "busy": False,
            "dimension": dimension,
            "question_id": question_id,
        }

    result = await asyncio.to_thread(next_question, dev_id, store)
    if result.get("done"):
        return {"text": AMA_DONE_TEXT, "done": True, "busy": False, "dimension": None, "question_id": None}

    next_dimension = result["dimension"]
    next_question_id = result["question_id"]
    text = _question_text(next_dimension, next_question_id, result["question"])
    return {
        "text": text,
        "done": False,
        "busy": False,
        "dimension": next_dimension,
        "question_id": next_question_id,
    }
