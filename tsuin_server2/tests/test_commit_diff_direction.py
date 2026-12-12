"""Regression test for the inverted commit-diff bug (quick task 260725-*).

`routers.events._commit_diffs` must return the patch a commit INTRODUCED
(additions shown as '+'), matching `git diff parent..commit` / `git show`.
The old `commit.diff(parent)` form was reversed, feeding the twin a backwards
patch. GPU-free; does not import main.py.
"""

from __future__ import annotations

import subprocess

import git

from routers.events import _commit_diffs, _diff_text_and_files


def _run(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True,
                   capture_output=True, text=True)


def _init_repo(path):
    _run(path, "init", "-q")
    _run(path, "config", "user.email", "t@t.local")
    _run(path, "config", "user.name", "tester")


def _added_lines(diff_text):
    return [ln for ln in diff_text.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")]


def _removed_lines(diff_text):
    return [ln for ln in diff_text.splitlines()
            if ln.startswith("-") and not ln.startswith("---")]


def test_second_commit_additions_are_plus_not_minus(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "auth.py").write_text("def get_key():\n    return fetch()\n")
    _run(tmp_path, "add", "auth.py")
    _run(tmp_path, "commit", "-q", "-m", "initial")

    # second commit ADDS a distinctive TTL-cache line
    (tmp_path / "auth.py").write_text(
        "CACHE = {}\ndef get_key():\n    if not CACHE:\n"
        "        CACHE.update(fetch())  # SENTINEL_ADDED_LINE\n    return CACHE\n"
    )
    _run(tmp_path, "add", "auth.py")
    _run(tmp_path, "commit", "-q", "-m", "add cache")

    repo = git.Repo(str(tmp_path))
    head = repo.head.commit
    diff_text, files = _diff_text_and_files(_commit_diffs(head))

    added = _added_lines(diff_text)
    removed = _removed_lines(diff_text)
    assert files == ["auth.py"]
    # the line the commit ADDED must appear as an addition (+), never a deletion
    assert any("SENTINEL_ADDED_LINE" in ln for ln in added), diff_text
    assert not any("SENTINEL_ADDED_LINE" in ln for ln in removed), diff_text


def test_initial_commit_lines_are_additions(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "seed.py").write_text("X = 1  # SENTINEL_INITIAL_LINE\n")
    _run(tmp_path, "add", "seed.py")
    _run(tmp_path, "commit", "-q", "-m", "root")

    repo = git.Repo(str(tmp_path))
    root = repo.head.commit
    assert not root.parents  # genuinely the initial commit
    diff_text, files = _diff_text_and_files(_commit_diffs(root))

    added = _added_lines(diff_text)
    assert files == ["seed.py"]
    assert any("SENTINEL_INITIAL_LINE" in ln for ln in added), diff_text
