"""Pending-notification poll + dismiss (CRON-05).

`GET /notifications/pending/{dev_id}` mirrors `routers/feedback.py:155-157`
and `routers/events.py:252-254`'s identical one-line `list_pending` pattern
exactly, just against the new `store.list_notifications_pending`. The
dismiss endpoint marks a notification read so it drops out of the next
pending poll.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.provider import get_store

router = APIRouter(prefix="/notifications", tags=["notifications"], dependencies=[Depends(require_secret)])


@router.get("/pending/{dev_id}")
def list_pending(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.list_notifications_pending(dev_id)


@router.post("/{dev_id}/{nid}/dismiss")
def dismiss(dev_id: str, nid: str, store: CorpusStore = Depends(get_store)):
    marked = store.mark_notification_read(dev_id, nid)
    if not marked:
        raise HTTPException(status_code=404, detail="notification not found")
    return {"status": "dismissed"}
