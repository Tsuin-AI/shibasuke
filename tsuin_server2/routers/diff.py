"""GET /twin/diff/{key} — serve a stored verbatim commit diff on demand
(quick task 260725-l62).

Behind require_secret like the other /twin routes (twin_ask.py). Accepts
either the full commit_key(sha) form ("commit-{sha}") or a bare sha (short
or full) -- DiffStore.resolve handles both. 404 (never 500/leak) when the
store is unavailable (TWIN_DIFF_STORE off, or the data dir is unusable) or
no matching record exists.

Dependency-light by design (fastapi + capture.security + diff_store only)
so importing this router stays GPU-free, mirroring twin_ask.py's
lightweight-router convention.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from capture.security import require_secret
from diff_store import get_diff_store

router = APIRouter(prefix="/twin", tags=["twin"], dependencies=[Depends(require_secret)])


@router.get("/diff/{key}")
def get_diff(key: str) -> dict:
    """Return the stored verbatim diff record for `key` (a commit_key(sha)
    or a bare/short sha), 404 when the store is unavailable or no record
    matches."""
    store = get_diff_store()
    if store is None:
        raise HTTPException(status_code=404, detail="diff store unavailable")

    record = store.get(key) or store.resolve(key)
    if record is None:
        raise HTTPException(status_code=404, detail="diff not found")

    return record
