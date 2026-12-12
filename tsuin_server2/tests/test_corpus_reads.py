"""Tests for the two new CorpusStore read methods (TWN-04 grounding read path):
FsCorpusStore.read_skill and FsCorpusStore.list_training_rows.

These mirror the Phase 1 precedent (get_kv/set_kv) of extending the declared
interface as new needs surface — here the twin harness needs to read a skill
body and iterate training rows without touching data/{dev_id}/... directly.
"""

from __future__ import annotations

import json

import pytest

from storage.fs_corpus_store import FsCorpusStore


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


# --- read_skill ---------------------------------------------------------------

def test_read_skill_returns_body_for_existing_skill(store):
    body = "# Deploy runbook\n\nStep 1: do the thing.\n"
    store.write_skill("demo-dev", "deploy-runbook", body)
    assert store.read_skill("demo-dev", "deploy-runbook") == body


def test_read_skill_returns_none_for_missing_skill(store):
    assert store.read_skill("demo-dev", "does-not-exist") is None


# --- list_training_rows -------------------------------------------------------

def test_list_training_rows_returns_rows_in_order(store):
    rows = [
        {"row_id": "1", "commit_sha": "aaa", "feedback": {"free_text": "first"}},
        {"row_id": "2", "commit_sha": "bbb", "feedback": {"free_text": "second"}},
        {"row_id": "3", "commit_sha": "ccc", "feedback": {"free_text": "third"}},
    ]
    for r in rows:
        store.append_training_row("demo-dev", r)

    got = store.list_training_rows("demo-dev")
    assert got == rows
    assert [r["row_id"] for r in got] == ["1", "2", "3"]


def test_list_training_rows_returns_empty_when_file_absent(store):
    assert store.list_training_rows("nobody") == []


def test_list_training_rows_skips_blank_lines(store):
    # Write a file with a trailing blank line manually to confirm robustness.
    path = store._examples_path("demo-dev")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"row_id": "x"}) + "\n")
        f.write("\n")  # blank line must be skipped, not crash json.loads
    got = store.list_training_rows("demo-dev")
    assert got == [{"row_id": "x"}]
