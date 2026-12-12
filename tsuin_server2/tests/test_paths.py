"""Tests for storage/paths.py — sanitization + corpus-root containment (D-15/D-16, Pitfall 6)."""

import tempfile
from pathlib import Path

import pytest

from storage.paths import sanitize_segment, corpus_root


def test_sanitize_segment_rejects_path_traversal():
    result = sanitize_segment("../etc")
    assert ".." not in result
    assert "/" not in result
    assert "\\" not in result


def test_sanitize_segment_preserves_allowed_email_like_id():
    assert sanitize_segment("alex@example.com") == "alex@example.com"


def test_sanitize_segment_rejects_empty_result():
    with pytest.raises(ValueError):
        sanitize_segment("../../..")


def test_corpus_root_stays_inside_base():
    with tempfile.TemporaryDirectory() as base:
        root = corpus_root(base, "alex@example.com")
        resolved_base = Path(base).resolve()
        assert str(root.resolve()).startswith(str(resolved_base))


def test_corpus_root_rejects_traversal_attempt():
    with tempfile.TemporaryDirectory() as base:
        # Even a maximally hostile dev_id must resolve inside base — never above it.
        root = corpus_root(base, "../../etc/passwd")
        resolved_base = Path(base).resolve()
        assert str(root.resolve()).startswith(str(resolved_base))
