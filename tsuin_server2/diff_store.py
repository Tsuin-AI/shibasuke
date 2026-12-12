"""Local, best-effort store for VERBATIM git commit diffs (quick task
260725-l62).

xtrace's cloud memory empirically preserves only prose facts (0 verbatim
artifacts survive its extraction), so verbatim code must live on-prem.
Privacy is the feature: only reasoning/prose crosses to xtrace; the
verbatim diff body never does (see cloud_memory.CompositeMemory, which
appends metadata-only pointers to recall() output -- never the diff text).

JOIN KEY: commit_key(sha) == "commit-{sha}" is the SINGLE canonical key
used both as this store's on-disk key AND as the xtrace conv_id stamped on
the same commit's ingested facts (routers/feedback.py). This module is the
single source of truth for that format -- both events.py and feedback.py
import commit_key from here rather than reformatting it locally.

Record schema written by callers (events.py's commit-time write site):
  {
    "key": str,               # commit_key(sha), same value on disk
    "sha": str,                # full commit sha
    "ts": str,                 # ISO-8601 UTC timestamp
    "repo": str,
    "author": str | None,      # best-effort, may be omitted
    "branch": str | None,      # best-effort, may be omitted
    "message": str,
    "files": list[str],
    "additions": int,
    "deletions": int,
    "diff": str,                # VERBATIM diff text (possibly size-capped)
    "xtrace_conv_id": str,       # == key, documents the join explicitly
  }

Env vars this module reads (documented here per the project's convention,
see cloud_memory.py's module docstring):
  - TWIN_DIFF_STORE: on/off flag for the whole local diff store. Default is
    ON (truthy) when unset -- mirrors cloud_memory.py's _FALSEY_VALUES
    convention exactly ("0"/"false"/"off"/"no"/"" (case-insensitive) => OFF;
    anything else, including unset, => ON). When OFF, get_diff_store()
    returns None and no diffs/ directory is ever created or written to --
    behavior is byte-for-byte the same as before this module existed.
  - TWIN_DIFF_STORE_MAX_BYTES: max size (bytes, UTF-8 encoded) of a stored
    record's "diff" field before it is truncated with a trailing marker
    naming how many bytes were dropped. Default 65536. Malformed values
    fall back to the default (never raises).
  - TWIN_DATA_DIR: (read indirectly via capture.config.get_data_dir()) the
    root data directory; the diff store lives at
    {TWIN_DATA_DIR}/diffs/{safe_key}.json.

BEST-EFFORT CONTRACT (mirrors cloud_memory.py): every PUBLIC function in
this module -- commit_key, parse_commit_shas, diff_line_counts, and every
DiffStore method (put/get/get_many/resolve), plus get_diff_store() itself
-- MUST NEVER raise. Filesystem errors degrade to a silent no-op (put) or
None (get/get_many/resolve); a missing/unwritable root directory is just
another failure mode covered by the same guard.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# --- env / constants --------------------------------------------------------

_FALSEY_VALUES = {"0", "false", "off", "no", ""}

_DEFAULT_MAX_BYTES = 65536

# Hex-token sha matcher: 7..40 lowercase/uppercase hex chars, word-bounded so
# it doesn't match inside a longer alphanumeric token.
_SHA_TOKEN_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")

# Cap on how many distinct shas parse_commit_shas will ever return, and how
# long an input it will run the regex over -- mirrors cloud_memory.py's
# _MAX_NORMALIZE_LEN size-cap-guard pattern (cheap ReDoS/oversized-input
# defense; commit-derived recall text can be long).
_MAX_PARSE_LEN = 20000
_MAX_SHA_TOKENS = 10

# Filesystem-safe key charset: alnum, dash, underscore only.
_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_-]+")

# Diff-line-count prefixes to SKIP (unified-diff file headers, not real
# added/removed lines).
_DIFF_HEADER_PREFIXES = ("+++", "---")


def commit_key(sha: str) -> str:
    """Canonical join key: the SAME value is used as this store's on-disk
    key and as the xtrace conv_id for facts ingested about that commit.

    "commit-" + sha. Never raises: a non-str/None sha degrades to "commit-".
    """
    try:
        if sha is None:
            return "commit-"
        return f"commit-{sha}"
    except Exception:  # noqa: BLE001 - best-effort, must never raise
        return "commit-"


def parse_commit_shas(text) -> list[str]:
    """Return ordered, de-duplicated hex-sha tokens (len 7..40) found in
    `text`, capped at _MAX_SHA_TOKENS. "" / non-str / oversized input -> [].
    Never raises."""
    try:
        if not isinstance(text, str) or not text or len(text) > _MAX_PARSE_LEN:
            return []
        seen: dict[str, None] = {}
        for m in _SHA_TOKEN_RE.finditer(text):
            token = m.group(0)
            if token not in seen:
                seen[token] = None
                if len(seen) >= _MAX_SHA_TOKENS:
                    break
        return list(seen.keys())
    except Exception:  # noqa: BLE001 - best-effort, must never raise
        return []


def diff_line_counts(diff_text) -> tuple[int, int]:
    """Count (additions, deletions) in a unified diff: lines beginning with
    a single '+' or '-', excluding the '+++'/'---' file-header lines. Never
    raises; non-str input -> (0, 0)."""
    try:
        if not isinstance(diff_text, str) or not diff_text:
            return (0, 0)
        additions = 0
        deletions = 0
        for line in diff_text.splitlines():
            if line.startswith(_DIFF_HEADER_PREFIXES):
                continue
            if line.startswith("+"):
                additions += 1
            elif line.startswith("-"):
                deletions += 1
        return (additions, deletions)
    except Exception:  # noqa: BLE001 - best-effort, must never raise
        return (0, 0)


def _max_bytes() -> int:
    raw = os.environ.get("TWIN_DIFF_STORE_MAX_BYTES", str(_DEFAULT_MAX_BYTES))
    try:
        value = int(raw)
        return value if value > 0 else _DEFAULT_MAX_BYTES
    except (ValueError, TypeError):
        return _DEFAULT_MAX_BYTES


def _diff_store_enabled() -> bool:
    raw = os.environ.get("TWIN_DIFF_STORE", "1").strip().lower()
    return raw not in _FALSEY_VALUES


class DiffStore:
    """One JSON file per key under `root`. Best-effort: every method
    degrades gracefully (no-op / None) rather than raising."""

    def __init__(self, root: str) -> None:
        self._root = Path(root)

    def _safe_key(self, key: str) -> str:
        """Sanitize `key` to a filesystem-safe basename. Strips path
        separators and any dot-dot traversal so the resolved path can never
        escape `root`. Returns "" when nothing safe survives (caller must
        treat that as a no-op)."""
        try:
            if not isinstance(key, str):
                return ""
            # Keep only the final path component (defeats separators/../).
            base = os.path.basename(key.replace("\\", "/"))
            safe = _SAFE_KEY_RE.sub("_", base).strip("._-")
            return safe
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return ""

    def _path_for(self, key: str) -> Path | None:
        safe = self._safe_key(key)
        if not safe:
            return None
        try:
            root_resolved = self._root.resolve()
            candidate = (self._root / f"{safe}.json").resolve()
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return None
        if candidate != root_resolved and root_resolved not in candidate.parents:
            return None
        return candidate

    def put(self, key: str, record: dict) -> None:
        """Write `record` as JSON to <root>/<safe_key>.json. Truncates an
        oversized record["diff"] with a trailing byte-count marker. Silent
        no-op on any failure (empty-after-sanitize key, unwritable root,
        serialization error) -- NEVER raises."""
        try:
            path = self._path_for(key)
            if path is None:
                return
            record = dict(record)
            diff = record.get("diff")
            if isinstance(diff, str):
                cap = _max_bytes()
                encoded = diff.encode("utf-8", errors="replace")
                if len(encoded) > cap:
                    dropped = len(encoded) - cap
                    truncated = encoded[:cap].decode("utf-8", errors="ignore")
                    record["diff"] = (
                        f"{truncated}\n"
                        f"...[TRUNCATED: {dropped} bytes dropped, "
                        f"TWIN_DIFF_STORE_MAX_BYTES={cap}]"
                    )
            self._root.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf-8")
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return None

    def get(self, key: str) -> dict | None:
        """Return the stored record for `key`, or None on any failure
        (missing file, unreadable dir, empty-after-sanitize key, malformed
        JSON). Never raises."""
        try:
            path = self._path_for(key)
            if path is None or not path.is_file():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return None

    def get_many(self, keys: list[str]) -> dict[str, dict]:
        """Return {key: record} for every key that resolves to a present,
        readable record. Missing/unreadable keys are simply absent from the
        result. Never raises."""
        result: dict[str, dict] = {}
        try:
            for key in keys or []:
                record = self.get(key)
                if record is not None:
                    result[key] = record
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return result
        return result

    def resolve(self, token: str) -> dict | None:
        """Resolve `token` to a stored record. Tries the exact
        commit_key(token) first (also accepts a raw "commit-..." key
        as-is), then falls back to a bounded short-prefix match over the
        store directory when `token` looks like a short sha. None when
        nothing matches or on any failure. Never raises."""
        try:
            if not isinstance(token, str) or not token:
                return None

            exact_key = token if token.startswith("commit-") else commit_key(token)
            record = self.get(exact_key)
            if record is not None:
                return record

            # Short-prefix fallback: feedback.py embeds sha[:7] in ingested
            # message bodies, so a recalled short sha must still resolve.
            prefix = token[len("commit-"):] if token.startswith("commit-") else token
            if not prefix or not re.fullmatch(r"[0-9a-fA-F]{4,40}", prefix):
                return None

            if not self._root.is_dir():
                return None

            match_prefix = f"commit-{prefix}".lower()
            for entry in sorted(self._root.iterdir())[: _MAX_SHA_TOKENS * 20]:
                if not entry.is_file() or entry.suffix != ".json":
                    continue
                if entry.stem.lower().startswith(match_prefix):
                    try:
                        return json.loads(entry.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001 - skip unreadable entry
                        continue
            return None
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return None


def get_diff_store() -> "DiffStore | None":
    """Return a DiffStore rooted at get_data_dir()/diffs when TWIN_DIFF_STORE
    is enabled and the data dir is usable; None when disabled (or on any
    failure resolving the data dir) -- callers must treat None as "diff
    store unavailable, skip silently". Never raises."""
    try:
        if not _diff_store_enabled():
            return None
        # Lazy import: capture.config has no heavy deps, but keep this
        # module importable standalone (mirrors cloud_memory.py's lazy
        # import convention used elsewhere in this codebase).
        from capture.config import get_data_dir

        root = os.path.join(get_data_dir(), "diffs")
        return DiffStore(root)
    except Exception:  # noqa: BLE001 - best-effort, must never raise
        return None
