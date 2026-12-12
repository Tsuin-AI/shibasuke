"""Per-developer CaptureConfig endpoints (D-00/D-01/D-06).

Exposes `CorpusStore.get_config`/`set_config` over HTTP. Not present in
01-01's shipped router set even though the storage-layer methods were
already declared and implemented there — the delivery-mode/diff-depth
configurability the whole capture pipeline is built around (D-00) had no
way to reach the Electron client until this router existed. Mirrors the
consent/feedback router conventions exactly (require_secret dependency,
CorpusStore via get_store).
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.provider import get_store
from twin import discord_bots

router = APIRouter(prefix="/config", tags=["config"], dependencies=[Depends(require_secret)])


class CaptureConfigUpdate(BaseModel):
    dev_id: str
    deliveryMode: Optional[str] = Field(default=None, max_length=32)
    diffDepth: Optional[str] = Field(default=None, max_length=32)
    # CRON-06: Discord DM on/off toggle for scheduled-task pings (04-06,
    # floating-avatar-test-v4 SettingsPanel). Field existed in
    # CAPTURE_CONFIG_DEFAULTS (capture/config.py) since 04-05 but was never
    # added to this update model, so a client-set value would have been
    # silently dropped -- fixed here (Rule 1/3: bug in existing scope that
    # blocks this plan's own acceptance criteria).
    discordNotifyEnabled: Optional[bool] = Field(default=None)


@router.get("/health")
def health():
    return {"status": "ok", "router": "config"}


@router.get("/discord-status")
def discord_status():
    """Runtime status of the Discord bots (connected, bot user, guild count).
    Empty when no bot is configured/launched. Contains no secrets."""
    return {"bots": discord_bots.get_bot_status()}


@router.get("/{dev_id}")
def get_capture_config(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.get_config(dev_id)


@router.post("")
def set_capture_config(payload: CaptureConfigUpdate, store: CorpusStore = Depends(get_store)):
    patch = {
        k: v
        for k, v in {
            "deliveryMode": payload.deliveryMode,
            "diffDepth": payload.diffDepth,
            "discordNotifyEnabled": payload.discordNotifyEnabled,
        }.items()
        if v is not None
    }
    return store.set_config(payload.dev_id, patch)
