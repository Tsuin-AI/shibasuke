"""Coarse, non-numeric confidence bucketing + hedge-before-generate (TWN-05,
TWN-06, D-05, D-06).

Decides the badge from `counts` (minimum-viable-corpus floor) and `hits`
(retrieval results) BEFORE any model call, so a thin corpus never produces a
confabulated answer — `handle_question` (harness.py) short-circuits to the
hedge without invoking the agent when this returns the "Don't know yet"
tuple.

Thresholds are [ASSUMED] starting points (02-RESEARCH.md Assumptions Log
A1), not a calibrated standard — they are deliberately tunable via env
(`TWIN_MIN_VIABLE_CORPUS`, `TWIN_STRONG_HIT`) rather than hard-coded magic
numbers, so they can be adjusted against real questions without a code
change.
"""

from __future__ import annotations

import os

DEFAULT_MIN_VIABLE_CORPUS = 3
DEFAULT_STRONG_HIT = 2

BADGES = {
    "confident": ("🟢", "Confident"),
    "fairly_sure": ("🟡", "Fairly sure"),
    "tentative": ("🔴", "Tentative"),
    "unknown": ("—", "Don't know yet"),
}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _min_viable_corpus() -> int:
    return _env_int("TWIN_MIN_VIABLE_CORPUS", DEFAULT_MIN_VIABLE_CORPUS)


def _strong_hit() -> int:
    return _env_int("TWIN_STRONG_HIT", DEFAULT_STRONG_HIT)


# Module-level snapshot at import time, for introspection/tooling that wants
# the resolved default without reaching into os.environ. `confidence_badge`
# itself re-reads the env on every call (via `_min_viable_corpus`/
# `_strong_hit`) so tests can flip TWIN_MIN_VIABLE_CORPUS/TWIN_STRONG_HIT at
# runtime and observe a different bucketing without a module reload.
MIN_VIABLE_CORPUS = _min_viable_corpus()
STRONG_HIT = _strong_hit()


def confidence_badge(counts: dict, hits: list[dict]) -> tuple[str, str]:
    """Return (emoji, label) from `counts` (corpus size) and `hits` (retrieval).

    - ("—", "Don't know yet") when the total corpus is below the
      minimum-viable floor OR no retrieval hits were found (TWN-06 hedge).
    - ("🟢", "Confident") when >= 2 strong hits (score >= STRONG_HIT).
    - ("🟡", "Fairly sure") when exactly 1 strong hit, or >= 2 total hits.
    - ("🔴", "Tentative") otherwise.
    """
    total = counts.get("commits", 0) + counts.get("feedbacks", 0) + counts.get("skills", 0)
    if total < _min_viable_corpus() or not hits:
        return BADGES["unknown"]

    strong_hit_floor = _strong_hit()
    strong = [h for h in hits if h.get("score", 0) >= strong_hit_floor]
    if len(strong) >= 2:
        return BADGES["confident"]
    if len(strong) == 1 or len(hits) >= 2:
        return BADGES["fairly_sure"]
    return BADGES["tentative"]
