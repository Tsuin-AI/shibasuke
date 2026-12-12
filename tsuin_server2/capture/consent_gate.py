"""Consent gate as a hard backend precondition (CAP-07 / D-13).

Verbatim contract from 01-RESEARCH.md "Code Examples — Consent gate as a
hard precondition": `require_consent` raises `ConsentRequired` when there is
no consent record OR when `revoked_at` is set, and returns cleanly for an
active (non-revoked) record. `routers/events.py` calls this as the FIRST
statement in the commit-ingest handler, before any diff fetch or
persistence (Pitfall 1 — consent must be a backend-owned invariant, not a
UI convention).
"""

from __future__ import annotations

from storage.corpus_store import CorpusStore


class ConsentRequired(Exception):
    """Raised when (dev_id, repo) has no active consent record."""


def require_consent(store: CorpusStore, dev_id: str, repo: str) -> None:
    consent = store.get_consent(dev_id, repo)
    if consent is None or consent.get("revoked_at") is not None:
        raise ConsentRequired(f"No active consent for dev_id={dev_id} repo={repo}")
