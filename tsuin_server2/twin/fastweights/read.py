"""twin.fastweights.read -- read_fastweights helper (FW-04).

Delegates to the `twin.fastweights.get_memory` facade (05-03) to fetch
top-k fast-memory hits for a query, returning them in the SAME
{"source_id", "snippet", "score"} contract `twin/retrieval.py`'s
`retrieve()` returns -- so `twin/harness.py`'s `_format_grounding` renders
them unmodified when merged into the keyword-retrieval hit list.

Deliberately its OWN module, not folded into `twin/retrieval.py` --
05-PATTERNS.md #6's HARD INDEPENDENCE rationale: keyword retrieval and
embedding-based fast-memory retrieval stay two mechanically separate code
paths, never mixed into one function.

Belt-and-suspenders: `read_fastweights` never raises. The harness caller
(twin/harness.py) already wraps its own call site in a try/except, but this
helper is defensive on its own terms too -- any embedder/store failure
inside `get_memory(dev_id).read(...)` is swallowed and reported as an empty
hit list, never propagated.
"""

from __future__ import annotations

# Mirrors the harness's own defensive question-length cap (twin/harness.py
# `_QUESTION_MAX_CHARS`) -- this module has no import on harness.py (that
# would create a cycle: harness imports this module), so the cap is
# duplicated here rather than shared.
_QUESTION_MAX_CHARS = 2000


def read_fastweights(dev_id: str, question: str, top_k: int) -> list[dict]:
    """Return up to `top_k` fast-memory hits for `question`, or [] on a
    blank question or any internal failure (embedder/store errors never
    raise into the caller)."""
    question = (question or "").strip()[:_QUESTION_MAX_CHARS]
    if not question:
        return []

    try:
        from twin.fastweights import get_memory

        return get_memory(dev_id).read(question, top_k)
    except Exception as exc:  # noqa: BLE001 - a fast-memory read must never raise
        print(f"[fastweights] read failed: {type(exc).__name__}", flush=True)
        return []


def form_self_abstains(dev_id: str) -> bool:
    """True iff `dev_id`'s ACTIVE (already-cached) form declares
    `self_abstains = True` -- i.e. it already applied its own calibrated
    relevance bar to the scores it returns, so a caller must not re-apply a
    second, possibly foreign-scale threshold on top (quick task 260808-t41).

    Two contracts, both load-bearing:

    (1) CACHE-ONLY. This calls `twin.fastweights.peek_memory`, never
        `get_memory` -- it must NOT trigger `FastWeightMemory.build()`'s
        embedder model load just to answer "which form is active". That
        means it must be called AFTER `read_fastweights` in the same
        request: `read_fastweights` is what warms the per-dev cache this
        lookup depends on. Call it first and this always returns False.

    (2) FAIL CLOSED. Every miss returns False, never raises: a cold cache
        (nothing cached yet for this dev_id), a legacy duck-typed form
        double with no `self_abstains` attribute, or any exception inside
        this lookup all preserve TODAY's exact behavior -- the caller keeps
        applying its pre-existing threshold. This helper only ever widens
        behavior on an explicit True; it never fails open.
    """
    try:
        from twin.fastweights import peek_memory

        mem = peek_memory(dev_id)
        if mem is None:
            return False
        return bool(getattr(mem.form, "self_abstains", False))
    except Exception as exc:  # noqa: BLE001 - fail closed to today's behavior, never raise
        print(f"[fastweights] form_self_abstains lookup failed: {type(exc).__name__}", flush=True)
        return False
