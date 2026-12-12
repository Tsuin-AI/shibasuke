"""Tests for fast-weight memory persistence on FsCorpusStore (FW-01/FW-06):

- Matrix form: load_or_init_fastweights_matrix / save_fastweights_matrix (+ meta
  sidecar) / append_fastweights_matrix_value / list_fastweights_matrix_values.
- KV form (added in Task 2): append_fastweights_kv / list_fastweights_kv.

Mirrors test_adapter_registry.py's structure (tmp_path fixture, FsCorpusStore
constructed directly against a throwaway base_dir) for the new
`data/{dev_id}/fastweights/` artifacts.
"""

from __future__ import annotations

import json

import pytest

from storage.fs_corpus_store import FsCorpusStore


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


# --- Matrix form (Task 1) ------------------------------------------------------


def test_load_or_init_fastweights_matrix_returns_zeros_when_absent(store):
    import numpy as np

    matrix = store.load_or_init_fastweights_matrix("demo-dev", "sentence_transformer", 4)
    assert matrix.shape == (4, 4)
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix, np.zeros((4, 4), dtype=np.float32))


def test_save_and_reload_fastweights_matrix_round_trips_byte_identical(store):
    import numpy as np

    matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
    store.save_fastweights_matrix("demo-dev", "sentence_transformer", matrix, {"decay": 0.9})

    reloaded = store.load_or_init_fastweights_matrix("demo-dev", "sentence_transformer", 4)
    assert np.array_equal(reloaded, matrix)
    assert reloaded.dtype == np.float32


def test_save_fastweights_matrix_meta_sidecar_round_trips(store):
    import numpy as np

    matrix = np.zeros((4, 4), dtype=np.float32)
    meta = {"decay": 0.9, "write_rate": 0.1, "updated_at": "2026-07-30T00:00:00+00:00"}
    store.save_fastweights_matrix("demo-dev", "sentence_transformer", matrix, meta)

    meta_path = store._fastweights_matrix_meta_path("demo-dev", "sentence_transformer")
    assert meta_path.is_file()
    with open(meta_path, "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)
    assert loaded_meta == meta


def test_fastweights_matrix_path_names_are_sanitized_and_scoped(store):
    matrix_path = store._fastweights_matrix_path("demo-dev", "sentence_transformer")
    assert matrix_path.name == "matrix_sentence_transformer.npy"
    assert matrix_path.parent.name == "fastweights"

    meta_path = store._fastweights_matrix_meta_path("demo-dev", "sentence_transformer")
    assert meta_path.name == "meta_matrix_sentence_transformer.json"


def test_append_fastweights_matrix_value_appends_and_reads_in_order(store):
    for i in range(3):
        store.append_fastweights_matrix_value(
            "demo-dev",
            "sentence_transformer",
            {"value_text": f"correction {i}", "value_vec": [float(i)], "ts": f"t{i}"},
            capacity=10,
        )
    values = store.list_fastweights_matrix_values("demo-dev", "sentence_transformer")
    assert [v["value_text"] for v in values] == ["correction 0", "correction 1", "correction 2"]


def test_append_fastweights_matrix_value_prunes_to_capacity_most_recent(store):
    for i in range(5):
        store.append_fastweights_matrix_value(
            "demo-dev",
            "sentence_transformer",
            {"value_text": f"correction {i}", "value_vec": [float(i)], "ts": f"t{i}"},
            capacity=3,
        )
    values = store.list_fastweights_matrix_values("demo-dev", "sentence_transformer")
    # Only the 3 most-recent entries survive; the oldest 2 are dropped.
    assert [v["value_text"] for v in values] == ["correction 2", "correction 3", "correction 4"]


def test_list_fastweights_matrix_values_returns_empty_when_absent(store):
    assert store.list_fastweights_matrix_values("nobody", "sentence_transformer") == []


def test_fastweights_matrix_dev_id_path_traversal_is_contained(tmp_path):
    store = FsCorpusStore(str(tmp_path))
    # A malicious dev_id must never escape base_dir -- either sanitize_segment
    # raises, or the resolved path stays contained under base_dir. Never both
    # silent AND outside base_dir.
    try:
        matrix_path = store._fastweights_matrix_path("../../etc", "sentence_transformer")
    except ValueError:
        return  # sanitize_segment/corpus_root rejected the escape -- acceptable.
    resolved = matrix_path.resolve()
    base = tmp_path.resolve()
    assert base == resolved or base in resolved.parents


def test_numpy_not_imported_at_fs_corpus_store_module_top_level():
    # numpy must not already be a required module-level name inside
    # fs_corpus_store's own namespace -- it's only pulled in lazily inside
    # the matrix methods' function bodies (keeps the storage module
    # importable at ~0 cost when the matrix form is unused).
    import storage.fs_corpus_store as mod

    assert "np" not in vars(mod)
    assert "numpy" not in vars(mod)


# --- KV form (Task 2) -----------------------------------------------------------


def test_append_fastweights_kv_appends_and_reads_in_write_order(store):
    for i in range(3):
        store.append_fastweights_kv(
            "demo-dev",
            "sentence_transformer",
            {"key_vec": [float(i)], "value_vec": [float(i)], "source": f"commit:{i}", "ts": f"t{i}"},
            capacity=10,
        )
    entries = store.list_fastweights_kv("demo-dev", "sentence_transformer")
    assert [e["source"] for e in entries] == ["commit:0", "commit:1", "commit:2"]


def test_append_fastweights_kv_prunes_to_capacity_most_recent_dropping_oldest(store):
    for i in range(5):
        store.append_fastweights_kv(
            "demo-dev",
            "sentence_transformer",
            {"key_vec": [float(i)], "value_vec": [float(i)], "source": f"commit:{i}", "ts": f"t{i}"},
            capacity=3,
        )
    entries = store.list_fastweights_kv("demo-dev", "sentence_transformer")
    assert [e["source"] for e in entries] == ["commit:2", "commit:3", "commit:4"]
    assert len(entries) == 3


def test_list_fastweights_kv_returns_empty_when_file_absent(store):
    assert store.list_fastweights_kv("nobody", "sentence_transformer") == []


def test_fastweights_kv_reader_tolerates_malformed_trailing_blank_line(store):
    store.append_fastweights_kv(
        "demo-dev",
        "sentence_transformer",
        {"source": "commit:0", "ts": "t0"},
        capacity=10,
    )
    kv_path = store._fastweights_kv_path("demo-dev", "sentence_transformer")
    # Simulate a trailing blank line (e.g. from a partial/aborted write).
    with open(kv_path, "a", encoding="utf-8") as f:
        f.write("\n")

    entries = store.list_fastweights_kv("demo-dev", "sentence_transformer")
    assert len(entries) == 1
    assert entries[0]["source"] == "commit:0"


def test_fastweights_kv_path_is_sanitized_and_scoped(store):
    kv_path = store._fastweights_kv_path("demo-dev", "sentence_transformer")
    assert kv_path.name == "kv_sentence_transformer.jsonl"
    assert kv_path.parent.name == "fastweights"


def test_fastweights_abc_surface_is_fully_implemented_and_instantiates(tmp_path):
    # Every fastweights CorpusStore abstract method must have a concrete
    # FsCorpusStore implementation -- the class must instantiate cleanly
    # (no un-implemented abstractmethod left over).
    store = FsCorpusStore(str(tmp_path))
    assert store is not None
    for method_name in (
        "load_or_init_fastweights_matrix",
        "save_fastweights_matrix",
        "append_fastweights_matrix_value",
        "list_fastweights_matrix_values",
        "append_fastweights_kv",
        "list_fastweights_kv",
    ):
        assert callable(getattr(store, method_name))
