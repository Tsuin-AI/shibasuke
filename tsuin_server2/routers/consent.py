"""Per-repo consent endpoints (CAP-07 / D-13) + the retention-scope record
(BETA-01).

POST /consent grants (or re-grants) consent for (dev_id, repo). When the
request carries the triggering `sha` — the sha carried back from a prior
`consent_required` response (see routers/events.py) — this handler is the
SOLE caller of `reprocess_after_consent`, closing the single-commit demo
loop (RESEARCH Pattern 5 / A4 — locked) so the very commit that prompted
the consent prompt is fetched + hypothesized immediately, without needing a
second commit.

DELETE /consent revokes AND deletes the repo's captured data (commits,
feedback/training-rows, pending hypotheses) — a real access-control
guarantee, not a flag flip (D-13).

POST /consent/retention-scope and GET /consent/retention-scope/{dev_id}
(BETA-01) record a durable retention-scope record for a scope the developer
has ALREADY accepted — he was briefed and opted in before this milestone
began. This exists so a later training run can point back at something he
actually agreed to. It is NOT a consent flow, and no legal question is in
scope.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.provider import get_store

router = APIRouter(prefix="/consent", tags=["consent"], dependencies=[Depends(require_secret)])


class ConsentRequest(BaseModel):
    dev_id: str
    repo: str
    sha: Optional[str] = None


class RetentionScopeRequest(BaseModel):
    dev_id: str
    accepted_on: str  # ISO date the developer actually accepted -- required.
    accepted_scope_text: str = Field(..., max_length=4000)
    reuse_for_future_training: bool = True


@router.get("/health")
def health():
    return {"status": "ok", "router": "consent"}


@router.post("")
def grant_consent(payload: ConsentRequest, store: CorpusStore = Depends(get_store)):
    record = store.set_consent(payload.dev_id, payload.repo)

    if payload.sha:
        # Import locally (not at module scope) to avoid module import-order
        # coupling between routers/consent.py and routers/events.py.
        from routers.events import reprocess_after_consent

        reprocess_after_consent(store, payload.dev_id, payload.repo, payload.sha)

    return record


# CRITICAL ordering hazard: both retention-scope routes MUST stay declared
# ABOVE `GET /{dev_id}` below. FastAPI matches routes in declaration order,
# so a literal path declared AFTER a path-parameter catch-all (`/{dev_id}`)
# would be shadowed by it -- exactly the reason `/pending/{dev_id}` is also
# declared before `/{dev_id}`. Do not move these below that route.
@router.post("/retention-scope")
def set_retention_scope(payload: RetentionScopeRequest, store: CorpusStore = Depends(get_store)):
    return store.set_retention_scope(
        payload.dev_id,
        {
            "accepted_on": payload.accepted_on,
            "accepted_scope_text": payload.accepted_scope_text,
            "reuse_for_future_training": payload.reuse_for_future_training,
        },
    )


@router.get("/retention-scope/{dev_id}")
def get_retention_scope(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.get_retention_scope(dev_id)


@router.get("/pending/{dev_id}")
def list_pending_consents(dev_id: str, store: CorpusStore = Depends(get_store)):
    """Outstanding consent_required signals (repo + triggering sha).

    Lets a polling Electron client discover a consent_required event raised
    by a direct post-commit-hook call to POST /events/commit (which bypasses
    the app) so it can still render the ConsentModal and, on Allow Access,
    thread the stored sha into POST /consent to reprocess that single commit
    (Blocker #1).
    """
    return store.list_pending_consents(dev_id)


@router.get("/{dev_id}")
def list_consents(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.list_consents(dev_id)


@router.delete("")
def revoke_consent(payload: ConsentRequest, store: CorpusStore = Depends(get_store)):
    record = store.revoke_consent(payload.dev_id, payload.repo)
    store.delete_repo_data(payload.dev_id, payload.repo)
    return record
