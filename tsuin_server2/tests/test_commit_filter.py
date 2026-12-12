"""Tests for capture/commit_filter.py — merge/empty-diff filtering (D-14, CAP-01).

Uses lightweight fakes (`.parents` list + a `.diff()` method) rather than a
real git repo, per the plan's own guidance — should_capture only needs the
shape GitPython's Commit object exposes.
"""

from __future__ import annotations

from capture.commit_filter import should_capture


class FakeCommit:
    def __init__(self, parents, diffs):
        self.parents = parents
        self._diffs = diffs

    def diff(self, other, create_patch=False):
        return self._diffs


def test_should_capture_false_for_merge_commit():
    commit = FakeCommit(parents=[object(), object()], diffs=["some diff"])
    assert should_capture(commit) is False


def test_should_capture_false_for_empty_diff():
    commit = FakeCommit(parents=[object()], diffs=[])
    assert should_capture(commit) is False


def test_should_capture_true_for_normal_non_merge_commit():
    commit = FakeCommit(parents=[object()], diffs=["diff --git a/x b/x"])
    assert should_capture(commit) is True


def test_should_capture_true_for_root_commit_with_content():
    # A root commit (no parents) diffed against NULL_TREE still counts as
    # capturable as long as it isn't empty/no-op.
    commit = FakeCommit(parents=[], diffs=["diff --git a/new b/new"])
    assert should_capture(commit) is True
