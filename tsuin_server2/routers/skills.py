"""SOP -> SKILL.md draft-then-approve (CAP-05 / D-11/D-12).

POST /skills/draft asks the twin to draft a SKILL.md body from a
developer-described SOP -- text only, returned for the developer to
edit/approve. It is NEVER persisted here (D-11: twin drafts, developer
approves). POST /skills/save runs the shared validator
(capture.skill_validate.validate_skill_frontmatter) against the
(possibly-edited) frontmatter before writing -- CorpusStore.write_skill also
re-sanitizes the folder segment, but validating first gives the developer a
clear 422 error list instead of a silently-renamed folder (T-03-01).

The draft prompt + generation call live in capture/skill_draft.py (quick
task 260809-ajk) -- the ONE shared implementation this endpoint and the
inquisitive twin's owner-DM answer flow (capture/inquiry.py) both use.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import twin as _twin
from capture.security import require_secret
from capture.skill_draft import draft_skill_markdown
from capture.skill_validate import validate_skill_frontmatter
from storage.corpus_store import CorpusStore
from storage.provider import get_store

router = APIRouter(prefix="/skills", tags=["skills"], dependencies=[Depends(require_secret)])


def _training_detail() -> dict:
    """The 503 detail body for a busy GPU (training or a research experiment,
    quick task 260903-gbz). Name kept as-is (callers/tests depend on the
    shape); `status` is now the busy reason rather than a hardcoded literal,
    so an experiment surfaces as "experiment" instead of falsely claiming
    "training"."""
    return {"status": _twin.busy_reason(), "message": _twin.busy_wait_message(), "retry_after": 30}


class SkillDraftRequest(BaseModel):
    dev_id: str
    sop_text: str = Field(..., max_length=20_000)


class SkillSaveRequest(BaseModel):
    dev_id: str
    name: str = Field(..., max_length=200)
    description: str = Field(..., max_length=2_000)
    markdown: str = Field(..., max_length=50_000)


@router.get("/health")
def health():
    return {"status": "ok", "router": "skills"}


@router.post("/draft")
def draft_skill(payload: SkillDraftRequest):
    if _twin.busy_reason() is not None:
        raise HTTPException(status_code=503, detail=_training_detail())
    try:
        draft_markdown = draft_skill_markdown(payload.sop_text)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"draft": draft_markdown}


@router.post("/save")
def save_skill(payload: SkillSaveRequest, store: CorpusStore = Depends(get_store)):
    errors = validate_skill_frontmatter(payload.name, payload.description, payload.name)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    store.write_skill(payload.dev_id, payload.name, payload.markdown)
    return {"status": "saved", "name": payload.name}
