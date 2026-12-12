"""Keyword-overlap retrieval + claim-level source attribution (TWN-04).

Hand-rolled term-overlap scoring over the three source kinds in a
developer's corpus — profile, skills, and feedback free_text from training
rows — rather than a BM25/vector-search dependency (02-RESEARCH.md "Don't
Hand-Roll": the per-developer corpus is small enough that a retrieval
*library* would be the over-engineering direction here, not the
under-engineering one).

`source_id` is exactly what the Discord embed's Sources field shows
(02-03) and what `confidence.py`'s strong-hit bucketing scores against —
this module owns the entire claim-level attribution surface.

Storage-interface boundary (D-15/D-16): every read goes through the
injected CorpusStore (`read_profile`, `list_skills`, `read_skill`,
`list_training_rows`) — this module never opens the per-developer corpus
directory tree directly.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    """Lowercase, split on non-alphanumerics, drop tokens of length <= 2."""
    return {w for w in _TOKEN_RE.findall(text.lower()) if len(w) > 2}


def score_source(query_tokens: set[str], source_text: str) -> int:
    """Count of distinct query terms present in the source text's tokens."""
    return len(query_tokens & _tokens(source_text))


def retrieve(dev_id: str, question: str, store, top_k: int = 3) -> list[dict]:
    """Return up to `top_k` sources with score > 0, sorted score-descending.

    Each item carries:
      - source_id: "profile.md" | "skill:{name}" | "commit:{sha7}"
      - snippet:   the raw source text the score was computed against
      - score:     count of distinct query terms present in the source

    Reads exclusively through `store` (CorpusStore) — profile.md, each
    skill body (over `list_skills`/`read_skill`), and feedback free_text
    from `list_training_rows`. Never touches the corpus directory tree
    directly.
    """
    query_tokens = _tokens(question)
    candidates: list[dict] = []

    profile = store.read_profile(dev_id) or ""
    if profile:
        candidates.append(
            {"source_id": "profile.md", "snippet": profile, "score": score_source(query_tokens, profile)}
        )

    for name in store.list_skills(dev_id):
        text = store.read_skill(dev_id, name) or ""
        candidates.append(
            {"source_id": f"skill:{name}", "snippet": text, "score": score_source(query_tokens, text)}
        )

    for row in store.list_training_rows(dev_id):
        feedback = (row.get("feedback") or {}).get("free_text", "") or ""
        sha = row.get("commit_sha", "") or ""
        candidates.append(
            {
                "source_id": f"commit:{sha[:7]}",
                "snippet": feedback,
                "score": score_source(query_tokens, feedback),
            }
        )

    hits = [c for c in candidates if c["score"] > 0]
    hits.sort(key=lambda c: -c["score"])
    return hits[:top_k]
