"""The twin's three memory-write tools, as Strands tools bound to one dev_id.

These are the same three capabilities main.py's (dead) agentic loop offered --
user / assistant / project-context memory -- rebuilt for the live Phase-2 path:

  * PER-DEV, not global. main.py's originals mutate module-level dicts and write
    cwd-relative core_memory.json / code_memory.json, which is a single shared
    memory for every developer. The twin is per-developer, so these write through
    the store's per-dev kv instead.
  * Bound at Agent-construction time. A Strands tool receives no dev_id, so
    `make_memory_tools(dev_id)` returns closures over it rather than reading it
    from ambient state.

Untrusted content: the `memory` argument originates from a model that has read
the developer's message, so it is untrusted text being persisted. It is length-
capped per write and in total, and control characters are stripped -- an
unbounded append is a denial-of-service on the store and on every later prompt
that reads it back. The dedupe check mirrors the originals: re-saving an existing
memory reports that instead of appending a duplicate, which matters because a
spuriously-fired tool would otherwise grow the store on every turn.
"""

from __future__ import annotations

import re

from strands import tool

from storage.provider import get_store

MAX_MEMORY_CHARS = 2000
MAX_FIELD_CHARS = 64_000

USER_FIELD = "userMemory"
ASSISTANT_FIELD = "assistantMemory"
PROJECT_FIELD = "projectContextMemory"

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean(memory: str) -> str:
    return _CONTROL_RE.sub("", (memory or "").strip())[:MAX_MEMORY_CHARS]


def _save(dev_id: str, field: str, memory: str, label: str) -> str:
    text = _clean(memory)
    if not text:
        return "Nothing to save: the memory was empty."

    store = get_store()
    existing = (store.get_kv(dev_id) or {}).get(field) or ""
    if text in existing:
        # Mirrors the original tools: never append a duplicate. Also the only
        # thing standing between a mis-fired tool and unbounded growth.
        return "Memory exists. Perform another action."
    if len(existing) + len(text) + 1 > MAX_FIELD_CHARS:
        return f"{label} memory is full; not saved."

    updated = f"{existing}\n{text}" if existing else text
    store.set_kv(dev_id, {field: updated})
    return f"Saved memory: {text}"


def make_memory_tools(dev_id: str) -> list:
    """Return the three memory tools bound to `dev_id`."""

    @tool
    def user_memory_save(memory: str) -> str:
        """Save important information about the user.

        Args:
            memory: Memory to save about the user.

        Returns:
            The result of the save.
        """
        return _save(dev_id, USER_FIELD, memory, "User")

    @tool
    def assistant_memory_save(memory: str) -> str:
        """Save important information about you, the assistant.

        Args:
            memory: Memory to save in assistant memory.

        Returns:
            The result of the save.
        """
        return _save(dev_id, ASSISTANT_FIELD, memory, "Assistant")

    @tool
    def project_context_memory_save(memory: str) -> str:
        """Save important information about the project context.

        Args:
            memory: Memory to save in the project context.

        Returns:
            The result of the save.
        """
        return _save(dev_id, PROJECT_FIELD, memory, "Project context")

    return [user_memory_save, assistant_memory_save, project_context_memory_save]


def read_memories(dev_id: str) -> dict:
    """The three memory fields for `dev_id` (for grounding or inspection)."""
    kv = get_store().get_kv(dev_id) or {}
    return {
        "user": kv.get(USER_FIELD) or "",
        "assistant": kv.get(ASSISTANT_FIELD) or "",
        "project_context": kv.get(PROJECT_FIELD) or "",
    }
