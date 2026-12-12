"""Tests for capture/consent_gate.py — hard-precondition consent gate (CAP-07 / D-13).

require_consent must raise ConsentRequired when there is no consent record
OR when revoked_at is set, and return cleanly for an active record. These
tests also cover FsCorpusStore.delete_repo_data, the D-13 "revoke really
deletes captured data" guarantee consumed by routers/consent.py's
DELETE /consent handler.
"""

from __future__ import annotations

import tempfile

import pytest

from capture.consent_gate import ConsentRequired, require_consent
from storage.fs_corpus_store import FsCorpusStore


def _store() -> FsCorpusStore:
    return FsCorpusStore(tempfile.mkdtemp())


def test_require_consent_raises_when_no_record():
    store = _store()
    with pytest.raises(ConsentRequired):
        require_consent(store, "dev@example.com", "repo-a")


def test_require_consent_passes_for_active_consent():
    store = _store()
    store.set_consent("dev@example.com", "repo-a")
    require_consent(store, "dev@example.com", "repo-a")  # must not raise


def test_require_consent_raises_after_revoke():
    store = _store()
    store.set_consent("dev@example.com", "repo-a")
    store.revoke_consent("dev@example.com", "repo-a")
    with pytest.raises(ConsentRequired):
        require_consent(store, "dev@example.com", "repo-a")


def test_delete_repo_data_removes_commits_pending_and_training_rows():
    dev_id = "dev@example.com"
    other_repo = "other-repo"
    target_repo = "target-repo"
    store = _store()

    store.save_commit_event(dev_id, {"sha": "sha1", "repo": target_repo, "message": "m1"})
    store.save_commit_event(dev_id, {"sha": "sha2", "repo": other_repo, "message": "m2"})

    store.put_pending_hypothesis(
        dev_id, {"hid": "hid1", "repo": target_repo, "sha": "sha1", "twin_hypothesis": "guess"}
    )
    store.put_pending_hypothesis(
        dev_id, {"hid": "hid2", "repo": other_repo, "sha": "sha2", "twin_hypothesis": "guess2"}
    )

    store.append_training_row(dev_id, {"repo": target_repo, "commit_sha": "sha1", "messages": []})
    store.append_training_row(dev_id, {"repo": other_repo, "commit_sha": "sha2", "messages": []})

    store.delete_repo_data(dev_id, target_repo)

    assert store.get_commit_event(dev_id, "sha1") is None
    assert store.get_commit_event(dev_id, "sha2") is not None

    remaining_pending = store.list_pending_hypotheses(dev_id)
    assert all(item.get("repo") != target_repo for item in remaining_pending)
    assert any(item.get("repo") == other_repo for item in remaining_pending)

    counts = store.counts(dev_id)
    assert counts["commits"] == 1
    assert counts["feedbacks"] == 1
