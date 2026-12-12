"""Shared vector math for fast-weight memory forms (FW-01/FW-03).

Hand-rolled (no scipy/scikit-learn) -- mirrors `twin/retrieval.py`'s own
documented reasoning for hand-rolling keyword scoring instead of pulling in
a library at this corpus scale (05-RESEARCH.md "Don't Hand-Roll").

numpy is a light, already-declared dependency (unlike torch/sentence_transformers)
so it is imported at module top level here -- this module is NOT part of the
"stays import-free when disabled" boundary; only torch/sentence_transformers/
embedder modules must stay out of `twin/fastweights/__init__.py`'s module top.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Return `v` scaled to unit L2 norm. Never divides by exactly zero."""
    return v / (np.linalg.norm(v) + 1e-8)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors. Never divides by exactly zero."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)
