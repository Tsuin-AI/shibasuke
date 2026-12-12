"""Reader for the cached stock-completion ANCHOR fixture (quick 261031-rmz A5).

Lives in its own module because `dataset_builder` is, by contract, free of direct
filesystem access (callers hand it rows already read -- see its module docstring
and test_dataset_builder_module_never_opens_files_directly). The fixture is
written by `build_anchor_fixture.py` and mixed into the SFT corpus by
`dataset_builder.build_sft_dataset(anchor_rows=..., anchor_frac=...)`.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_anchor_rows(path: str) -> list[dict]:
    """Read the cached stock-completion anchor fixture (jsonl).

    Returns `[]` -- never raises -- when the file is absent, unreadable or has no
    usable lines, so a missing fixture is a clean no-op (today's behaviour). A
    usable line is a JSON object whose `messages` are the prompt turns followed
    by ONE final `assistant` turn with a non-empty STOCK completion; anything
    else is skipped. See training/build_anchor_fixture.py for the writer.
    """
    rows: list[dict] = []
    try:
        fh = open(path, encoding="utf-8")
    except OSError:
        return rows
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            msgs = row.get("messages") if isinstance(row, dict) else None
            if (
                isinstance(msgs, list) and len(msgs) >= 2
                and all(isinstance(m, dict) for m in msgs)
                and msgs[-1].get("role") == "assistant"
                and isinstance(msgs[-1].get("content"), str) and msgs[-1]["content"].strip()
                and all(m.get("role") != "assistant" for m in msgs[:-1])
            ):
                rows.append(row)
    return rows


# --- COMMITTED hand-written pools (quick 261114-dax, FU11 harddefer8 / emit8) -----------
#
# Unlike `load_anchor_rows` (a box-local, gitignored fixture that degrades to []),
# these two assets are COMMITTED synthetic exemplars shipped next to this module, so a
# malformed one is a repo bug and RAISES rather than silently no-op'ing.

_TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_HARDDEFER_PATH = _TRAINING_DIR / "harddefer_prompts.json"
DEFAULT_EMIT_PATH = _TRAINING_DIR / "emit_prompts.json"
DEFAULT_DEFER_PATH = _TRAINING_DIR / "defer_prompts.json"


def _load_committed_pool(path, dev_name: str, label: str) -> list[dict]:
    """Read + validate one committed [system, tool, assistant] pool and
    substitute `{dev_name}` in every turn (never mutating the loaded dict).
    Raises ValueError on any malformed entry."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    prompts = doc["prompts"]
    seen: set = set()
    rows: list[dict] = []
    for p in prompts:
        pid = p["id"]
        if pid in seen:
            raise ValueError(f"duplicate {label} prompt id {pid!r}")
        seen.add(pid)
        msgs = p["messages"]
        roles = [m["role"] for m in msgs]
        if roles != ["system", "tool", "assistant"]:
            raise ValueError(f"{pid}: messages must be [system, tool, assistant], got {roles}")
        target = msgs[-1].get("content")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{pid}: empty assistant target")
        rows.append({
            "id": pid,
            "messages": [
                {**m, "content": m["content"].replace("{dev_name}", dev_name)} for m in msgs
            ],
        })
    return rows


def load_harddefer_rows(dev_name: str, path=None) -> list[dict]:
    """The committed harddefer8 pool: real-time/personal DEFERRAL exemplars
    (FU11 lever B), `{dev_name}` substituted, ready for
    `build_sft_dataset(harddefer_rows=...)`. Raises on a malformed asset."""
    return _load_committed_pool(path or DEFAULT_HARDDEFER_PATH, dev_name, "harddefer")


def load_emit_rows(dev_name: str, path=None) -> list[dict]:
    """The committed emit8 pool: get_weather tool-call EMISSION exemplars
    (FU9/10), `{dev_name}` substituted, ready for
    `build_sft_dataset(emit_rows=...)`. Raises on a malformed asset."""
    return _load_committed_pool(path or DEFAULT_EMIT_PATH, dev_name, "emit")


def load_defer_rows(dev_name: str, path=None) -> list[dict]:
    """The committed defer pool: defer(reason) tool-call DEFERRAL exemplars
    (quick 261116-2fg; deferral as a TOOL CALL, not prose), `{dev_name}`
    substituted, ready for `build_sft_dataset(defer_rows=...)`. Raises on a
    malformed asset."""
    return _load_committed_pool(path or DEFAULT_DEFER_PATH, dev_name, "defer")
