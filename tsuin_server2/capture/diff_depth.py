"""apply_diff_depth — CaptureConfig.diffDepth application (D-06, V5 size guard).

No existing analog in this codebase (01-PATTERNS.md "No Analog Found").
Uses naive line/byte truncation for "truncated" per 01-RESEARCH.md
Alternatives ("start naive; only reach for python-unidiff if naive proves
too crude") — no new dependency added this phase. The output is size-capped
before it ever reaches a prompt or disk (Security Domain V5 — oversized
diff into prompt/disk, T-02-04).
"""

from __future__ import annotations

# Naive caps for "truncated" depth — generous enough to keep real signal,
# small enough to protect the model context window and disk (V5).
_TRUNCATE_MAX_LINES = 200
_TRUNCATE_MAX_BYTES = 20_000


def apply_diff_depth(diff_text: str, changed_files: list[str], depth: str) -> str:
    """Return diff content shaped per `depth` (one of CaptureConfig.diffDepth's
    three values):

    - "full": the diff, unmodified.
    - "truncated": a line/byte-capped diff plus the changed-files list.
    - "files_only": the commit's changed-files list only (no diff body).
    """
    files_list = "\n".join(changed_files)

    if depth == "full":
        return diff_text

    if depth == "files_only":
        return f"Changed files:\n{files_list}"

    if depth == "truncated":
        lines = diff_text.splitlines()
        kept_lines = lines[:_TRUNCATE_MAX_LINES]
        truncated = "\n".join(kept_lines)
        # Byte cap on top of the line cap, in case individual lines are huge.
        encoded = truncated.encode("utf-8")
        if len(encoded) > _TRUNCATE_MAX_BYTES:
            truncated = encoded[:_TRUNCATE_MAX_BYTES].decode("utf-8", errors="ignore")
        suffix = ""
        omitted = len(lines) - len(kept_lines)
        if omitted > 0:
            suffix = f"\n... (truncated, {omitted} more line{'s' if omitted != 1 else ''})"
        return f"{truncated}{suffix}\n\nChanged files:\n{files_list}"

    raise ValueError(f"unknown diff depth: {depth!r} (expected 'full', 'truncated', or 'files_only')")
