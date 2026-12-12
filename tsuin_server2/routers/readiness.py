"""Per-developer corpus-readiness endpoints (observability, not configuration).

Diagnosed 2026-08-08: the twin logged "no skills were loaded" for S2 and the
only signal was a third-party plugin's generic stdout warning. Investigation
showed this is data, not a bug -- S2 simply has zero captured skills. This
router makes "which corpus component is empty for this dev_id" a queryable
state instead of an implicit one.

Placement: a NEW module, not an addition to `config.py`. `config.py` owns the
per-developer CaptureConfig read/write surface under prefix `/config` --
HOW the capture pipeline is configured. Corpus readiness is a different
concern -- WHAT the twin currently holds -- and every one of the eleven
existing routers is one concern per module. Folding a readiness route into
`/config` would put a data-inspection route behind a configuration prefix
and make the privacy response-model boundary below harder to see.

Privacy contract (T-wrn-01): `CorpusReadiness` is a pydantic `response_model`
whose every leaf field is int/bool/str-name/list-of-str-names. FastAPI
filters the outgoing payload to exactly those declared fields, so this route
structurally cannot return corpus content (profile body, skill body, training
row text, kv values) -- a future edit that fetches one of those cannot leak
it through this route without also editing the response model. This
developer's captured knowledge is private; this endpoint must not become an
exfiltration path.

Codeweights is DELIBERATELY OMITTED from the readiness shape, and this is a
checked decision, not an oversight. `CorpusStore` exposes only
`list_codeweights_chunks(dev_id, embedder, snapshot_key)`, which REQUIRES an
(embedder, snapshot_key) pair the caller must already know. There is no
`list_codeweights_snapshots` and no embedder-enumeration method anywhere in
`storage/` (confirmed by grep against `storage/corpus_store.py` and
`storage/fs_corpus_store.py`). A codeweights count could therefore only be
produced by inventing a new CorpusStore method (out of scope for this plan)
or by globbing `data/{dev_id}/codeweights/` directly, which the D-15/D-16
boundary forbids (only `storage/` may construct or list `data/{dev_id}/...`
paths). Recording that here so a later reader sees a decision, not a gap.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.paths import sanitize_segment
from storage.provider import get_store

router = APIRouter(prefix="/readiness", tags=["readiness"], dependencies=[Depends(require_secret)])

# Fixed, deterministic component order -- never set/dict iteration order.
_COMPONENT_ORDER = ["skills", "training_rows", "profile", "memory"]


class CountComponent(BaseModel):
    count: int
    ready: bool


class PresenceComponent(BaseModel):
    present: bool
    ready: bool


class CorpusReadiness(BaseModel):
    """Per-dev_id corpus-readiness report -- counts and booleans ONLY.

    This is the structural privacy boundary described in the module
    docstring: every leaf here is int/bool/component-name, so FastAPI's
    response_model filtering is what makes it impossible for this route to
    leak corpus content, not a convention that a future edit could quietly
    break.
    """

    dev_id: str
    skills: CountComponent
    training_rows: CountComponent
    profile: PresenceComponent
    memory: CountComponent
    empty_components: list[str]
    ready: bool


@router.get("/health")
def health():
    """Liveness only -- deliberately carries NO readiness data.

    Complementary to `GET /readiness/{dev_id}`, which reports DATA
    readiness. This route mirrors every other router's `/health` shape
    exactly and must never be overloaded with readiness fields.
    """
    return {"status": "ok", "router": "readiness"}


@router.get("/{dev_id}", response_model=CorpusReadiness)
def get_readiness(dev_id: str, store: CorpusStore = Depends(get_store)):
    """Report which corpus components are empty for dev_id -- always 200.

    Absence of data is a reported state, not a failure: a never-seen dev_id
    returns 200 with every component empty, never a 404 and never an error.
    """
    try:
        safe_dev_id = sanitize_segment(dev_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid dev_id")

    # counts() counts JSONL LINES without json.loads (poll-cheap, T-wrn-04);
    # list_training_rows() parses every row and must NOT be used here, or
    # this route stops being cheap enough to poll. `feedbacks` IS the
    # training-row count -- see CorpusStore.counts' docstring.
    c = store.counts(safe_dev_id)
    skills_n = int(c.get("skills", 0))
    rows_n = int(c.get("feedbacks", 0))

    # Body intentionally never bound to a name -- only presence crosses
    # the boundary.
    profile_present = store.read_profile(safe_dev_id) is not None

    # LENGTH only -- never the keys, never the values (both are corpus
    # content).
    memory_n = len(store.get_kv(safe_dev_id) or {})

    values = {
        "skills": skills_n > 0,
        "training_rows": rows_n > 0,
        "profile": profile_present,
        "memory": memory_n > 0,
    }
    empty_components = [name for name in _COMPONENT_ORDER if not values[name]]

    return CorpusReadiness(
        dev_id=safe_dev_id,
        skills=CountComponent(count=skills_n, ready=values["skills"]),
        training_rows=CountComponent(count=rows_n, ready=values["training_rows"]),
        profile=PresenceComponent(present=profile_present, ready=values["profile"]),
        memory=CountComponent(count=memory_n, ready=values["memory"]),
        empty_components=empty_components,
        ready=not empty_components,
    )
