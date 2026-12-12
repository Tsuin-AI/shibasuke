"""Path sanitization + corpus-root resolution for the per-developer corpus.

D-15/D-16: this is the ONLY module that constructs `data/{dev_id}/...`
paths from external input. Pitfall 6 (01-RESEARCH.md): `dev_id` (from
`git config user.email`) and repo names are developer-controlled, not
validated identifiers — they must be sanitized before touching the
filesystem, or a malicious/malformed value (e.g. containing `../`) could
escape the intended corpus directory.
"""

from __future__ import annotations

import re
from pathlib import Path

_ALLOWED_CHARS = re.compile(r"[^A-Za-z0-9._@-]")


def sanitize_segment(s: str) -> str:
    """Allow-list a single path segment (dev_id, repo name, skill name, ...).

    - Strips/replaces any character outside [A-Za-z0-9._@-].
    - Removes '..' sequences and any path separator, so the result can
      never be used to escape a base directory via `Path(base) / result`.
    - Raises ValueError if the sanitized result is empty (e.g. an input
      that was entirely path-traversal characters).
    """
    if s is None:
        raise ValueError("segment must not be None")
    # Path separators are already outside the allow-list, but be explicit
    # and defensive: normalize backslashes to nothing before the allow-list
    # pass, and strip '..' tokens outright regardless of surrounding chars.
    cleaned = s.replace("/", "").replace("\\", "")
    cleaned = cleaned.replace("..", "")
    cleaned = _ALLOWED_CHARS.sub("", cleaned)
    cleaned = cleaned.strip(".")
    if not cleaned:
        raise ValueError(f"segment sanitizes to empty string: {s!r}")
    return cleaned


def corpus_root(base_dir: str, dev_id: str) -> Path:
    """Resolve data/{sanitize_segment(dev_id)} under base_dir.

    Asserts the resolved path is contained within the resolved base_dir —
    a defense-in-depth check even though sanitize_segment should already
    make escape impossible.
    """
    base = Path(base_dir).resolve()
    root = (base / sanitize_segment(dev_id)).resolve()
    if root != base and base not in root.parents:
        raise ValueError(f"corpus_root escaped base_dir: {root} not under {base}")
    return root
