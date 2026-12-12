"""Tests for the two fast-weight memory forms (Tasks 2/3, FW-03):

- MatrixForm: decayed outer-product write, M@q read, side-buffer text decode,
  single unattributed cold-start-safe hit.
- KVForm: append-only write, top-k cosine*read-time-decay read, per-hit real
  source attribution.

Both forms are exercised against a real FsCorpusStore over a tmp_path (not a
hand-rolled fake) so the persistence contract from 05-02 is exercised for
real, matching test_fastweights_store.py's own fixture convention.
"""

from __future__ import annotations

import numpy as np
import pytest

from storage.fs_corpus_store import FsCorpusStore
from twin.fastweights.forms.matrix import MatrixForm
from twin.fastweights.forms.kv_store import KVForm


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


# --- MatrixForm (Task 2) --------------------------------------------------


def test_matrix_form_needs_value_vector_is_true():
    form = MatrixForm(4, 0.9, 1.0, 50, "sentence_transformer")
    assert form.needs_value_vector is True


def test_matrix_form_write_then_read_decodes_nearest_value_text(store):
    form = MatrixForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")

    k1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    k2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    form.write(store, "demo-dev", k1, "value1", v1, source="commit:aaa", ts="t0")
    form.write(store, "demo-dev", k2, "value2", v2, source="commit:bbb", ts="t1")

    hits = form.read(store, "demo-dev", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)

    assert len(hits) == 1
    assert hits[0]["source_id"] == "fastweights:matrix"
    assert hits[0]["snippet"] == "value1"
    assert isinstance(hits[0]["score"], float)


def test_matrix_form_persists_matrix_and_meta_via_store(store):
    form = MatrixForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")
    k1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    form.write(store, "demo-dev", k1, "value1", v1, source="commit:aaa", ts="t0")

    matrix = store.load_or_init_fastweights_matrix("demo-dev", "sentence_transformer", 4)
    assert matrix.shape == (4, 4)
    assert not np.array_equal(matrix, np.zeros((4, 4), dtype=np.float32))

    meta_path = store._fastweights_matrix_meta_path("demo-dev", "sentence_transformer")
    assert meta_path.is_file()


def test_matrix_form_cold_start_read_on_never_written_dev_returns_empty(store):
    form = MatrixForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")

    hits = form.read(store, "never-written-dev", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)

    assert hits == []


def test_matrix_form_write_requires_value_vector(store):
    form = MatrixForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")
    k1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):
        form.write(store, "demo-dev", k1, "value1", None, source="commit:aaa", ts="t0")


# --- KVForm (Task 3) ------------------------------------------------------


def test_kv_form_needs_value_vector_is_false():
    form = KVForm(4, 0.9, 1.0, 50, "sentence_transformer")
    assert form.needs_value_vector is False


def test_kv_form_read_ranks_by_cosine_and_attributes_real_source(store):
    form = KVForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")

    form.write(
        store, "demo-dev",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), "corr0", None,
        source="commit:aaa0", ts="t0",
    )
    form.write(
        store, "demo-dev",
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), "corr1", None,
        source="commit:aaa1", ts="t1",
    )
    form.write(
        store, "demo-dev",
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), "corr2", None,
        source="commit:aaa2", ts="t2",
    )

    hits = form.read(store, "demo-dev", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=3)

    assert hits[0]["source_id"] == "fastweights:commit:aaa1"
    assert hits[0]["snippet"] == "corr1"
    assert isinstance(hits[0]["score"], float)


def test_kv_form_read_time_decay_favors_more_recent_entry_at_equal_cosine(store):
    form = KVForm(dim=4, decay=0.5, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")

    same_key = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    form.write(store, "demo-dev", same_key, "old correction", None, source="commit:old", ts="t0")
    form.write(store, "demo-dev", same_key, "new correction", None, source="commit:new", ts="t1")

    hits = form.read(store, "demo-dev", same_key, top_k=2)

    assert len(hits) == 2
    assert hits[0]["source_id"] == "fastweights:commit:new"
    assert hits[0]["score"] > hits[1]["score"]


def test_kv_form_write_never_mutates_store_on_write_only_appends(store):
    form = KVForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")
    k = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    form.write(store, "demo-dev", k, "corr0", None, source="commit:aaa0", ts="t0")
    form.write(store, "demo-dev", k, "corr1", None, source="commit:aaa1", ts="t1")

    entries = store.list_fastweights_kv("demo-dev", "sentence_transformer")
    assert [e["source"] for e in entries] == ["commit:aaa0", "commit:aaa1"]
    assert entries[0]["write_index"] == 0
    assert entries[1]["write_index"] == 1


def test_kv_form_read_on_empty_store_returns_empty(store):
    form = KVForm(dim=4, decay=0.9, write_rate=1.0, capacity=50, embedder_name="sentence_transformer")

    hits = form.read(store, "nobody", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)

    assert hits == []
