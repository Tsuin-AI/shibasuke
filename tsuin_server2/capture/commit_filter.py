"""Merge-commit / empty-diff commit filtering (D-14, CAP-01).

No existing analog in this codebase (01-PATTERNS.md "No Analog Found") —
built directly from 01-RESEARCH.md's D-14 spec: skip merge commits and
empty/no-op diffs to protect signal quality; every other commit is
capturable. Which commits actually get annotated ultimately rests with the
developer via the skip mechanism (D-03) — this filter is a coarser,
upstream gate that never even reaches the hypothesis step.
"""

from __future__ import annotations

try:
    from git import NULL_TREE
except ImportError:  # pragma: no cover — GitPython is a required dependency
    NULL_TREE = None


def should_capture(commit) -> bool:
    """Return False for merge commits (>1 parent) or empty/no-op diffs.

    `commit` is expected to expose GitPython's Commit shape: a `.parents`
    list and a `.diff(other, create_patch=...)` method. A root commit (no
    parents) is diffed against NULL_TREE, matching how routers/events.py
    computes the diff for persistence.
    """
    if len(commit.parents) > 1:
        return False
    parent = commit.parents[0] if commit.parents else NULL_TREE
    diffs = commit.diff(parent, create_patch=True)
    return bool(diffs)
