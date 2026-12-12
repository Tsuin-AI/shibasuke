"""Job CRUD + secret-gated trigger endpoint (CRON-07 CRUD, CRON-08 trigger
seam).

Mirrors `routers/config.py`'s `require_secret`-gated `APIRouter`
construction and one-line store-delegating handlers exactly. The trigger
endpoint (`POST /schedules/{dev_id}/{job_id}/run`) calls the SAME
standalone `scheduler.executor.run_job` that the in-process cron loop
(`scheduler/cron_loop.py`) calls -- this is the CRON-08 drop-in seam: a
future external cron server (driving a pooled/co-hosted twin) calls this
endpoint instead of relying on an in-process scheduler, without any change
to `run_job` itself (04-CONTEXT.md "Decouple execution from triggering").

`run_job` and `get_server` are imported as plain module-level names (not
accessed via `scheduler.executor.run_job`/`twin.get_server` at call time)
so tests can monkeypatch them directly on this module, matching
`scheduler/executor.py`'s own collaborator-import convention.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from capture.security import require_secret
from scheduler.executor import run_job
from storage.corpus_store import CorpusStore
from storage.provider import get_store
from twin import get_server

router = APIRouter(prefix="/schedules", tags=["schedules"], dependencies=[Depends(require_secret)])


class ScheduleUpdate(BaseModel):
    enabled: Optional[bool] = None


@router.get("/{dev_id}")
def list_schedules(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.list_schedules(dev_id)


@router.patch("/{dev_id}/{job_id}")
def update_schedule(
    dev_id: str, job_id: str, payload: ScheduleUpdate, store: CorpusStore = Depends(get_store)
):
    patch = {k: v for k, v in payload.model_dump().items() if v is not None}
    updated = store.update_schedule(dev_id, job_id, patch)
    if updated is None:
        raise HTTPException(status_code=404, detail="schedule not found")
    return updated


@router.delete("/{dev_id}/{job_id}")
def delete_schedule(dev_id: str, job_id: str, store: CorpusStore = Depends(get_store)):
    deleted = store.delete_schedule(dev_id, job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="schedule not found")
    return {"status": "deleted"}


@router.post("/{dev_id}/{job_id}/run")
async def run_schedule(dev_id: str, job_id: str, store: CorpusStore = Depends(get_store)):
    """The CRON-08 trigger seam: runs a single job right now via the same
    standalone executor the in-process cron loop calls -- no inlined
    web-check/condition-eval/notify logic here."""
    job = store.get_schedule(dev_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="schedule not found")
    return await run_job(dev_id, job, store, get_server())
