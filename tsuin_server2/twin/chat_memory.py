"""Shared declarative-statement write helper for FastWeights (Tier 1).

`twin/complete_alias.py` (the Electron `POST /complete` path) and
`twin/discord_bots.py` (the Discord owner-message path) both need to write a
developer's DECLARATIVE statements to fast-weight memory so a later question
can retrieve them. Before this module existed, the write was inlined once
inside `complete_alias.py` and Discord had no write at all -- the developer
could state a fact in Discord, re-ask about it, and his twin would have no
memory of it (the read side, `twin/harness.py`, was already dev_id-keyed and
correct; only the write was missing).

This module is the SINGLE implementation. `dev_id` is always an explicit
PARAMETER -- this module never reads `TWIN_DEV_ID` itself -- because the two
callers resolve dev_id differently (`complete_alias` from the `TWIN_DEV_ID`
env var; `discord_bots` from `build_bot`'s own per-bot dev_id). If this
module read `TWIN_DEV_ID` internally, every Discord write would silently land
under the wrong dev_id and the recall would never fire.

Why questions are excluded: storing "the user asked X" pollutes recall with
meta-conversation noise that accumulates and contaminates later answers (the
documented "gets worse over time" failure). Only facts the developer states
are worth remembering -- `is_question` is the guard.

IMPORT-LIGHT CONTRACT: this module imports only stdlib at module scope.
`capture.config` and `twin.fastweights` are imported INSIDE
`write_chat_statement`, and in a specific order -- `capture.config` (the
kill-switch check) FIRST, `twin.fastweights` (which lazily pulls in the
embedder machinery once actually used) SECOND, strictly after the kill-switch
returns True. A disabled deployment (`TWIN_FASTWEIGHTS_ENABLED` unset, the
default) therefore never reaches the `twin.fastweights` import at all.

`write_chat_statement` never raises: a fast-memory write must never break
answering. Any exception is caught, logged by TYPE only (never message
content), and the function returns False.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

# Compiled once at module scope. Moved VERBATIM from the block that used to
# live inline in twin/complete_alias.py -- do not retype the alternation from
# memory, do not add or drop an interrogative word.
_LEADING_INTERROGATIVE_RE = re.compile(
    r"^(who|what|when|where|why|how|which|whose|whom|can|could|would|will|shall|should|"
    r"may|might|did|do|does|is|are|was|were|have|has|had)\b",
    re.IGNORECASE,
)


def is_question(text: str) -> bool:
    """True if `text` reads as a question: a trailing '?' OR a leading
    interrogative word (case-insensitive). Used to keep meta-conversation
    ("the user asked X") out of fast-weight memory -- see module docstring."""
    t = (text or "").strip()
    return t.endswith("?") or bool(_LEADING_INTERROGATIVE_RE.match(t))


def write_chat_statement(dev_id: str, text: str, *, source: str = "chat") -> bool:
    """Write a developer's declarative statement to his fast-weight memory.

    Order of operations is load-bearing:
      1. Strip `text`; empty/whitespace-only -> False, no further work.
      2. `is_question(text)` -> False, no further work (never store questions).
      3. `capture.config.get_fastweights_enabled()` -> False if the
         kill-switch is off. Checked BEFORE the `twin.fastweights` import so
         a disabled deployment never pays the embedder import cost.
      4. Only then import `twin.fastweights.get_memory` and write.

    Returns True iff the write was attempted and did not raise. Never raises:
    any exception from the underlying store is caught, logged by exception
    TYPE only, and turned into a False return -- a fast-memory write must
    never break answering.

    `dev_id` is a required PARAMETER; this function never reads TWIN_DEV_ID.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    if is_question(stripped):
        return False

    from capture import config as _cap_config

    if not _cap_config.get_fastweights_enabled():
        return False

    try:
        from twin.fastweights import get_memory

        get_memory(dev_id).write(
            key_text=stripped,
            value_text=f'Earlier in this conversation the user said: "{stripped}"',
            source=source,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        return True
    except Exception as exc:  # noqa: BLE001 - a fast-memory write must never break answering
        print(f"[fastweights] chat write failed: {type(exc).__name__}", flush=True)
        return False
