"""Tests for routers/events.py — consent-gated diff fetch -> hypothesis -> pending
store (CAP-01/CAP-03). Exercises the real GitPython path against a temp repo;
no model is needed (`generate_training_hypothesis` is monkeypatched on the
symbol `routers.events` actually calls -- 03-06 D-04 switched this call site
from the crisp `generate_hypothesis` default to the training-row think-mode
wrapper, since its output becomes the stored training row's twin turn)."""

from __future__ import annotations

from pathlib import Path

import git
import pytest
from fastapi import HTTPException

import routers.events as events_module
from storage.fs_corpus_store import FsCorpusStore


@pytest.fixture()
def temp_watch_dir(monkeypatch, tmp_path):
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    monkeypatch.setenv("TWIN_WATCH_DIR", str(watch_dir))
    return watch_dir


def _init_repo_with_commit(watch_dir: Path, repo_name: str) -> str:
    repo_path = watch_dir / repo_name
    repo_path.mkdir()
    repo = git.Repo.init(repo_path)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test Dev")
        cw.set_value("user", "email", "dev@example.com")
    file_path = repo_path / "hello.txt"
    file_path.write_text("hello world\n")
    repo.index.add([str(file_path)])
    commit = repo.index.commit("initial commit")
    return commit.hexsha


def test_reprocess_after_consent_saves_event_and_pending_hypothesis(temp_watch_dir, monkeypatch, tmp_path):
    dev_id = "dev@example.com"
    repo_name = "sample-repo"
    sha = _init_repo_with_commit(temp_watch_dir, repo_name)

    data_dir = tmp_path / "data"
    # quick task 260725-l62: _process_commit now also best-effort-writes to
    # the local DiffStore, which roots at get_data_dir()/diffs. Isolate
    # TWIN_DATA_DIR to this test's own tmp_path so that write can never
    # escape into the real project data/ directory.
    monkeypatch.setenv("TWIN_DATA_DIR", str(data_dir))
    store = FsCorpusStore(str(data_dir))
    store.set_consent(dev_id, repo_name)

    monkeypatch.setattr(events_module, "generate_training_hypothesis", lambda dev_name, diff: ("think", "guess"))

    result = events_module.reprocess_after_consent(store, dev_id, repo_name, sha)

    assert result["status"] == "hypothesis_ready"
    assert "hypothesis_id" in result

    event_path = data_dir / dev_id / "events" / "commits" / f"{sha}.json"
    assert event_path.is_file()

    pending = store.list_pending_hypotheses(dev_id)
    assert pending
    assert pending[0]["twin_hypothesis"] == "guess"

    # quick task 260725-l62: the verbatim diff was also persisted locally,
    # keyed by commit_key(sha) -- isolated under this test's own data_dir.
    diff_path = data_dir / "diffs" / f"commit-{sha}.json"
    assert diff_path.is_file()


def test_unconsented_commit_persists_no_content(temp_watch_dir, tmp_path):
    dev_id = "dev@example.com"
    repo_name = "sample-repo"
    sha = _init_repo_with_commit(temp_watch_dir, repo_name)

    data_dir = tmp_path / "data"
    store = FsCorpusStore(str(data_dir))
    # No set_consent call — repo is unconsented.

    from capture.consent_gate import ConsentRequired, require_consent

    with pytest.raises(ConsentRequired):
        require_consent(store, dev_id, repo_name)

    store.record_pending_consent(dev_id, repo_name)

    event_path = data_dir / dev_id / "events" / "commits" / f"{sha}.json"
    assert not event_path.is_file()
    assert store.list_pending_hypotheses(dev_id) == []


def test_resolve_repo_path_raises_4xx_for_unresolvable_repo(temp_watch_dir):
    with pytest.raises(HTTPException) as exc_info:
        events_module.resolve_repo_path("does-not-exist")
    assert 400 <= exc_info.value.status_code < 500


def test_resolve_repo_path_raises_422_for_non_git_directory(temp_watch_dir):
    not_git_dir = temp_watch_dir / "plain-folder"
    not_git_dir.mkdir()
    with pytest.raises(HTTPException) as exc_info:
        events_module.resolve_repo_path("plain-folder")
    assert exc_info.value.status_code == 422
