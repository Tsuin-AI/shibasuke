"""Tests for diff_store.py -- the local, best-effort verbatim commit-diff
store (quick task 260725-l62).

GPU-free, no network. Uses tmp_path + monkeypatch(TWIN_DATA_DIR) to isolate
filesystem writes per test.
"""

from __future__ import annotations

import json

import diff_store


def setup_function(_fn):
    pass


# --- commit_key / parse_commit_shas / diff_line_counts ----------------------


def test_commit_key_format():
    assert diff_store.commit_key("abc123def") == "commit-abc123def"


def test_commit_key_never_raises_on_none():
    assert diff_store.commit_key(None) == "commit-"


def test_parse_commit_shas_ordered_deduped():
    text = "Commit abc1234 fixed bug. Later abc1234 referenced again, then def5678."
    result = diff_store.parse_commit_shas(text)
    assert result == ["abc1234", "def5678"]


def test_parse_commit_shas_length_bounds():
    text = "short abcd12 (6 chars, too short) but abcdef1 (7 chars, ok) works"
    result = diff_store.parse_commit_shas(text)
    assert "abcd12" not in result
    assert "abcdef1" in result


def test_parse_commit_shas_caps_count():
    tokens = " ".join(f"{i:07x}" for i in range(1, 30))
    result = diff_store.parse_commit_shas(tokens)
    assert len(result) <= 10


def test_parse_commit_shas_empty_and_non_str():
    assert diff_store.parse_commit_shas("") == []
    assert diff_store.parse_commit_shas(None) == []
    assert diff_store.parse_commit_shas(123) == []


def test_parse_commit_shas_oversized_input_returns_empty():
    huge = "abc1234 " * 5000  # well over _MAX_PARSE_LEN
    assert diff_store.parse_commit_shas(huge) == []


def test_diff_line_counts_basic():
    diff_text = (
        "--- a/file.py\n"
        "+++ b/file.py\n"
        "@@ -1,2 +1,3 @@\n"
        "-old line\n"
        "+new line 1\n"
        "+new line 2\n"
        " unchanged\n"
    )
    additions, deletions = diff_store.diff_line_counts(diff_text)
    assert additions == 2
    assert deletions == 1


def test_diff_line_counts_excludes_file_headers():
    diff_text = "--- a/x\n+++ b/x\n+added\n-removed\n"
    additions, deletions = diff_store.diff_line_counts(diff_text)
    assert additions == 1
    assert deletions == 1


def test_diff_line_counts_non_str_returns_zero():
    assert diff_store.diff_line_counts(None) == (0, 0)
    assert diff_store.diff_line_counts(123) == (0, 0)


# --- DiffStore.put / get / get_many roundtrip -------------------------------


def test_put_get_roundtrip(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    record = {"key": "commit-abc1234", "sha": "abc1234", "diff": "some diff text"}

    store.put("commit-abc1234", record)
    result = store.get("commit-abc1234")

    assert result == record


def test_put_writes_one_file_per_key(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("commit-abc1234", {"key": "commit-abc1234", "diff": "d"})

    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert files[0].name == "commit-abc1234.json"


def test_get_many_returns_only_present_keys(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("commit-aaa1111", {"key": "commit-aaa1111", "diff": "d1"})
    store.put("commit-bbb2222", {"key": "commit-bbb2222", "diff": "d2"})

    result = store.get_many(["commit-aaa1111", "commit-bbb2222", "commit-missing"])

    assert set(result.keys()) == {"commit-aaa1111", "commit-bbb2222"}
    assert result["commit-aaa1111"]["diff"] == "d1"


def test_get_missing_key_returns_none(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    assert store.get("commit-nonexistent") is None


# --- size cap / truncation --------------------------------------------------


def test_put_truncates_oversized_diff(tmp_path, monkeypatch):
    monkeypatch.setenv("TWIN_DIFF_STORE_MAX_BYTES", "100")
    store = diff_store.DiffStore(str(tmp_path))
    big_diff = "+line\n" * 1000  # well over 100 bytes

    store.put("commit-big", {"key": "commit-big", "diff": big_diff})
    result = store.get("commit-big")

    assert result is not None
    assert len(result["diff"]) < len(big_diff)
    assert "TRUNCATED" in result["diff"]


def test_put_does_not_truncate_when_under_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("TWIN_DIFF_STORE_MAX_BYTES", "65536")
    store = diff_store.DiffStore(str(tmp_path))
    small_diff = "+small change\n"

    store.put("commit-small", {"key": "commit-small", "diff": small_diff})
    result = store.get("commit-small")

    assert result["diff"] == small_diff
    assert "TRUNCATED" not in result["diff"]


def test_max_bytes_falls_back_to_default_on_malformed_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TWIN_DIFF_STORE_MAX_BYTES", "not-an-int")
    assert diff_store._max_bytes() == diff_store._DEFAULT_MAX_BYTES


# --- key sanitization / traversal safety ------------------------------------


def test_traversal_key_does_not_escape_store_dir(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("../../evil", {"key": "../../evil", "diff": "malicious"})

    # Nothing should exist outside tmp_path.
    parent_files = list(tmp_path.parent.glob("evil*"))
    assert parent_files == []
    # And nothing unexpected should exist inside tmp_path either, since the
    # sanitized basename of "../../evil" is "evil".
    written = list(tmp_path.glob("*.json"))
    for f in written:
        assert f.parent == tmp_path


def test_traversal_key_resolves_under_root_when_written(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("../../etc/passwd", {"key": "x", "diff": "d"})

    result = store.get("../../etc/passwd")
    # Sanitized to a safe basename ("passwd") and readable back via the same
    # traversal-y key (safe_key is deterministic).
    assert result is not None
    assert result["diff"] == "d"


def test_key_with_path_separators_sanitized(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("foo/bar/baz", {"key": "foo/bar/baz", "diff": "d"})

    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert files[0].parent == tmp_path  # no subdirectories created


def test_empty_after_sanitize_key_is_noop(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("../..", {"key": "x", "diff": "d"})

    files = list(tmp_path.rglob("*.json")) if tmp_path.exists() else []
    assert files == []


def test_empty_string_key_get_returns_none(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    assert store.get("") is None


# --- missing/unwritable root directory --------------------------------------


def test_missing_root_get_returns_none(tmp_path):
    nonexistent = tmp_path / "does" / "not" / "exist"
    store = diff_store.DiffStore(str(nonexistent))
    assert store.get("commit-abc") is None


def test_missing_root_put_does_not_raise_and_creates_dir(tmp_path):
    nested = tmp_path / "nested" / "diffs"
    store = diff_store.DiffStore(str(nested))
    store.put("commit-abc", {"key": "commit-abc", "diff": "d"})  # must not raise
    assert store.get("commit-abc") is not None


def test_put_unwritable_root_is_silent_noop(tmp_path, monkeypatch):
    # Simulate an unwritable root by pointing at a path that is actually a
    # file (mkdir will fail).
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a dir")
    store = diff_store.DiffStore(str(blocker))

    store.put("commit-abc", {"key": "commit-abc", "diff": "d"})  # must not raise
    assert store.get("commit-abc") is None


# --- resolve() exact + short-prefix -----------------------------------------


def test_resolve_exact_commit_key(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put(diff_store.commit_key("abc1234full"), {"key": "commit-abc1234full", "diff": "d"})

    result = store.resolve("abc1234full")
    assert result is not None
    assert result["diff"] == "d"


def test_resolve_accepts_raw_commit_prefixed_key(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("commit-abc1234full", {"key": "commit-abc1234full", "diff": "d"})

    result = store.resolve("commit-abc1234full")
    assert result is not None


def test_resolve_short_prefix_fallback(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    full_sha = "abcdef1234567890"
    store.put(diff_store.commit_key(full_sha), {"key": diff_store.commit_key(full_sha), "diff": "d"})

    result = store.resolve("abcdef1")  # 7-char short sha
    assert result is not None
    assert result["diff"] == "d"


def test_resolve_no_match_returns_none(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    assert store.resolve("nomatchhere") is None


def test_resolve_empty_and_non_str_returns_none(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    assert store.resolve("") is None
    assert store.resolve(None) is None


# --- get_diff_store() factory ------------------------------------------------


def test_get_diff_store_returns_none_when_disabled(monkeypatch):
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")
    assert diff_store.get_diff_store() is None


def test_get_diff_store_returns_store_when_enabled(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_DIFF_STORE", raising=False)
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))

    store = diff_store.get_diff_store()

    assert isinstance(store, diff_store.DiffStore)


def test_get_diff_store_default_on_when_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_DIFF_STORE", raising=False)
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))
    assert diff_store.get_diff_store() is not None


def test_get_diff_store_falsey_values_all_disable(monkeypatch, tmp_path):
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))
    for falsey in ("0", "false", "off", "no", "", "FALSE", "Off"):
        monkeypatch.setenv("TWIN_DIFF_STORE", falsey)
        assert diff_store.get_diff_store() is None, f"failed for {falsey!r}"


def test_get_diff_store_roots_under_data_dir_diffs(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_DIFF_STORE", raising=False)
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))

    store = diff_store.get_diff_store()
    store.put("commit-x", {"key": "commit-x", "diff": "d"})

    assert (tmp_path / "diffs" / "commit-x.json").is_file()


# --- put never raises even on record without "diff" key --------------------


def test_put_record_without_diff_field_does_not_raise(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("commit-nodiff", {"key": "commit-nodiff", "sha": "x"})  # no "diff" key
    result = store.get("commit-nodiff")
    assert result["sha"] == "x"


def test_stored_file_is_valid_json(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put("commit-json", {"key": "commit-json", "diff": "d", "files": ["a.py", "b.py"]})

    raw = (tmp_path / "commit-json.json").read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert parsed["files"] == ["a.py", "b.py"]
