"""Tests for CodeWeights chunk persistence on FsCorpusStore (Phase 6, CW-02):

append_codeweights_chunk / list_codeweights_chunks, keyed by
(dev_id, embedder, snapshot_key). Mirrors test_fastweights_store.py's KV-form
test conventions (tmp_path fixture, FsCorpusStore constructed directly), with
one deliberate deviation: no capacity/prune coverage -- a code snapshot at a
given `T` is a fixed, complete corpus, not an unbounded stream (see the
class-level docstring note on CorpusStore.append_codeweights_chunk).
"""

from __future__ import annotations

import json

import pytest

from storage.fs_corpus_store import FsCorpusStore


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


def test_append_and_list_codeweights_chunks_round_trips_in_write_order(store):
    for i in range(3):
        store.append_codeweights_chunk(
            "demo-dev",
            "sentence_transformer",
            "aaa1111",
            {"path": f"src/File{i}.java", "symbol": f"method{i}", "text": f"chunk {i}"},
        )
    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert [e["text"] for e in entries] == ["chunk 0", "chunk 1", "chunk 2"]


def test_list_codeweights_chunks_returns_empty_when_snapshot_never_written(store):
    assert store.list_codeweights_chunks("demo-dev", "sentence_transformer", "never-written") == []


def test_listing_never_creates_a_chunks_file_for_a_missing_snapshot(store):
    store.list_codeweights_chunks("demo-dev", "sentence_transformer", "never-written")
    # A pure read must never materialize the chunks jsonl itself (mirrors
    # _read_fastweights_kv_unlocked's not-a-file -> [] contract). The
    # snapshot directory MAY be created as a side effect of path
    # resolution (same convention as _fastweights_dir), but the file
    # must not be.
    chunks_path = store._codeweights_chunks_path("demo-dev", "sentence_transformer", "never-written")
    assert not chunks_path.is_file()


def test_cross_snapshot_isolation_different_snapshot_keys_never_see_each_other(store):
    store.append_codeweights_chunk(
        "demo-dev", "sentence_transformer", "aaa1111", {"path": "A.java", "text": "chunk-a"}
    )
    assert store.list_codeweights_chunks("demo-dev", "sentence_transformer", "bbb2222") == []
    # And the original snapshot is unaffected/still readable.
    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert [e["text"] for e in entries] == ["chunk-a"]


def test_cross_embedder_isolation_different_embedders_under_same_snapshot_are_isolated(store):
    store.append_codeweights_chunk(
        "demo-dev", "sentence_transformer", "aaa1111", {"path": "A.java", "text": "st-chunk"}
    )
    assert store.list_codeweights_chunks("demo-dev", "hidden_state", "aaa1111") == []
    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert [e["text"] for e in entries] == ["st-chunk"]


def test_appending_many_entries_never_prunes(store):
    n = 250  # deliberately well above the KV form's default capacity (200)
    for i in range(n):
        store.append_codeweights_chunk(
            "demo-dev", "sentence_transformer", "aaa1111", {"path": f"F{i}.java", "text": f"c{i}"}
        )
    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert len(entries) == n
    assert [e["text"] for e in entries] == [f"c{i}" for i in range(n)]


def test_non_ascii_chunk_text_round_trips_unchanged(store):
    text = "// café 日本語 comment — non-ascii"
    store.append_codeweights_chunk(
        "demo-dev", "sentence_transformer", "aaa1111", {"path": "A.java", "text": text}
    )
    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert entries[0]["text"] == text

    # Also assert the on-disk bytes are NOT \uXXXX-escaped (ensure_ascii=False).
    chunks_path = store._codeweights_chunks_path("demo-dev", "sentence_transformer", "aaa1111")
    raw = chunks_path.read_text(encoding="utf-8")
    assert "café" in raw


def test_snapshot_key_path_traversal_is_contained(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    chunks_path = store._codeweights_chunks_path("demo-dev", "sentence_transformer", "../../etc/passwd")
    resolved = chunks_path.resolve()
    base = tmp_path.resolve()
    assert base == resolved or base in resolved.parents


def test_snapshot_key_sanitizing_to_empty_raises_value_error(store):
    with pytest.raises(ValueError):
        store._codeweights_chunks_path("demo-dev", "sentence_transformer", "../..")


def test_codeweights_chunks_path_is_sanitized_and_scoped(store):
    chunks_path = store._codeweights_chunks_path("demo-dev", "sentence_transformer", "aaa1111")
    assert chunks_path.name == "chunks_sentence_transformer.jsonl"
    assert chunks_path.parent.name == "aaa1111"
    assert chunks_path.parent.parent.name == "codeweights"


def test_codeweights_reader_tolerates_malformed_trailing_blank_line(store):
    store.append_codeweights_chunk(
        "demo-dev", "sentence_transformer", "aaa1111", {"path": "A.java", "text": "chunk-a"}
    )
    chunks_path = store._codeweights_chunks_path("demo-dev", "sentence_transformer", "aaa1111")
    with open(chunks_path, "a", encoding="utf-8") as f:
        f.write("\n")

    entries = store.list_codeweights_chunks("demo-dev", "sentence_transformer", "aaa1111")
    assert len(entries) == 1
    assert entries[0]["text"] == "chunk-a"


def test_codeweights_abc_surface_is_fully_implemented_and_instantiates(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    assert store is not None
    for method_name in ("append_codeweights_chunk", "list_codeweights_chunks"):
        assert callable(getattr(store, method_name))
