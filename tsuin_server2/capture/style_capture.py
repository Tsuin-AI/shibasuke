"""Style capture — persist the developer's OWN sentences for style pre-training.

Companion to `conversation_feedback.py`, and deliberately the same shape: a thin,
SURFACE-AGNOSTIC function (no `discord` import) that the caller invokes with
already-extracted text. Discord specifics (owner gating, mention stripping) stay
in `twin/discord_bots.py`.

Why a separate corpus rather than a training row: a style row is RAW TEXT — the
developer's own sentence, with no question, no twin answer, no `<think>` block.
It cannot satisfy `chatml.assert_row_shape` (exactly 4 turns + `<think>`), and
`storage.list_training_rows()` is consumed undifferentiated by SFT/DPO/PPO, so a
raw-text row landing there would be silently fed to DPO/GRPO where it is
meaningless (no chosen/rejected pair, no label). Style rows therefore live in
`examples/style_rows.jsonl` and are read only by the style pre-training phase.

PRIVACY: this records messages the developer never addressed to the twin, so the
capture path is OFF unless `TWIN_STYLE_CAPTURE` is explicitly enabled
(`config.get_style_capture_enabled()`), and the caller must additionally gate on
the message being authored by the twinned developer (`owner_id`).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from capture.config import get_style_capture_enabled
from storage.provider import get_store

# Cap a single captured sentence. Style is carried by ordinary message-length
# prose; a giant paste (a log dump, a stack trace) is not the developer's voice
# and would dominate the next-token loss.
STYLE_MAX_CHARS = 2000
# Below this, there is no style signal to learn ("ok", "yep", a bare emoji).
STYLE_MIN_CHARS = 8


def build_style_row(dev_id: str, text: str, source_ref: str = "",
                    channel_ref: str = "", source: str = "discord") -> dict:
    """Build one raw-text style row. Intentionally NOT the 4-turn ChatML shape."""
    return {
        "row_id": str(uuid.uuid4()),
        "dev_id": dev_id,
        "kind": "style",
        "text": text,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "source_ref": source_ref,      # e.g. the Discord message id
        "channel_ref": channel_ref,    # e.g. the Discord channel id
    }


def is_capturable(text: str) -> bool:
    """True when `text` is a developer sentence worth learning style from.

    Rejects slash commands (`/train` is an instruction to the bot, not the
    developer's voice) and anything too short/long to carry style.
    """
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("/"):
        return False
    return STYLE_MIN_CHARS <= len(stripped) <= STYLE_MAX_CHARS


def capture_style_message(dev_id: str, text: str, source_ref: str = "",
                          channel_ref: str = "", source: str = "discord") -> bool:
    """Persist one developer sentence to the style corpus.

    Returns True when a row was written, False when skipped (switch off, or the
    text is not capturable). Never raises for a skip — the caller treats capture
    as best-effort side work.
    """
    if not get_style_capture_enabled():
        return False
    stripped = (text or "").strip()
    if not is_capturable(stripped):
        return False
    row = build_style_row(dev_id, stripped, source_ref, channel_ref, source)
    get_store().append_style_row(dev_id, row)
    return True
