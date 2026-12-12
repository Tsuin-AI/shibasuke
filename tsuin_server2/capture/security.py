"""Shared-secret request authentication for the AI Twin capture backend.

Security Domain (01-RESEARCH.md, ASVS V2/V4): new Phase 1 endpoints are
reachable by any local process. `require_secret` is a FastAPI dependency
that, when `TWIN_SHARED_SECRET` is configured, rejects requests whose
`X-Twin-Secret` header does not match. In pure-local dev (no secret
configured) it passes through but logs a one-time warning so the gap is
visible rather than silent.
"""

from __future__ import annotations

from fastapi import Header, HTTPException

from capture.config import get_shared_secret

_warned_no_secret = False


def require_secret(x_twin_secret: str = Header(default=None)) -> None:
    global _warned_no_secret
    secret = get_shared_secret()
    if secret is None:
        if not _warned_no_secret:
            print(
                "WARN: TWIN_SHARED_SECRET is not set — new Phase 1 endpoints are "
                "unauthenticated. Set TWIN_SHARED_SECRET in tsuin_server2/.env "
                "before exposing this backend beyond pure-local dev."
            )
            _warned_no_secret = True
        return
    if x_twin_secret != secret:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Twin-Secret header")
