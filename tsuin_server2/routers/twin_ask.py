"""Public 'ask the twin' endpoint (Phase 3 demo surface).

The web demo (webserver/) proxies here to let external users chat with the
trained twin. Reuses twin.harness.handle_question (the same grounded/attributed/
badged answer-or-hedge path the Discord bots use) — no separate inference path.

Auth: behind require_secret like the other twin routers, so only the demo
webserver (which holds X-Twin-Secret) can reach it, not the open internet. In
pure-local dev with no TWIN_SHARED_SECRET set, it passes through with a warning
(same convention as capture/security.py).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from capture.security import require_secret
from twin.harness import get_test_mode, handle_question, set_test_mode

router = APIRouter(prefix="/twin", tags=["twin"], dependencies=[Depends(require_secret)])

_QUESTION_MAX_CHARS = 2000


class AskRequest(BaseModel):
    question: str
    dev_id: str = "demo-dev"


class TestModeBody(BaseModel):
    on: bool
    msg: str | None = None


@router.post("/ask")
async def ask(payload: AskRequest) -> dict:
    """Answer a question as `dev_id`'s twin. Returns the answer, the coarse
    confidence badge, and the claim-level source ids used to ground it."""
    question = (payload.question or "").strip()[:_QUESTION_MAX_CHARS]
    if not question:
        return {"answer": "Ask me something about the developer's work.",
                "confidence": {"emoji": "—", "label": "No question"}, "sources": []}

    answer, emoji, label, sources = await handle_question(payload.dev_id, question)
    return {
        "answer": answer,
        "confidence": {"emoji": emoji, "label": label},
        "sources": [s.get("source_id") for s in (sources or []) if isinstance(s, dict)],
    }


@router.post("/test-mode")
async def post_test_mode(body: TestModeBody) -> dict:
    """Flip runtime TEST/MAINTENANCE MODE on the twin — behind require_secret,
    same auth gate as /ask. Returns the resulting {on, msg} state."""
    return set_test_mode(body.on, body.msg)


@router.get("/test-mode")
async def get_test_mode_route() -> dict:
    """Current TEST/MAINTENANCE MODE state — behind require_secret."""
    return get_test_mode()
