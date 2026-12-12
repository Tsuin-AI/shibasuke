"""Tests for CodeChunkForm -- the attributable snapshot code-chunk retrieval
memory form (Phase 6, plan 06-04, CW-02).

Task 1 covers the form's own write/read contract in isolation, against an
in-memory fake store implementing only `append_codeweights_chunk`/
`list_codeweights_chunks` (mirrors the acceptance-check's own fake-store
shape) -- the real FsCorpusStore persistence contract is already covered by
test_codeweights_store.py (06-01).

Task 2 extends this file with registry (`_FORMS["code_chunks"]`),
import-light, `FastWeightMemory.build()`, `read_fastweights`, and
`_format_grounding` round-trip coverage.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import twin.fastweights as fw
from twin.fastweights import MemoryForm
from twin.fastweights.forms.code_chunks import CodeChunkForm


class _FakeCodeweightsStore:
    """In-memory fake implementing only the two codeweights persistence
    methods this form calls -- keyed by (dev_id, embedder, snapshot_key),
    mirroring the plan's acceptance-check fake-store shape."""

    def __init__(self):
        self.rows: dict[tuple, list[dict]] = {}

    def append_codeweights_chunk(self, dev_id, embedder, snapshot_key, entry):
        self.rows.setdefault((dev_id, embedder, snapshot_key), []).append(entry)

    def list_codeweights_chunks(self, dev_id, embedder, snapshot_key):
        return self.rows.get((dev_id, embedder, snapshot_key), [])


class _FakeEmbedderForBuild:
    """Deterministic, torch-free embedder used ONLY to exercise
    FastWeightMemory.build()'s call shape -- never the real
    sentence_transformer embedder (this test module must not load torch)."""

    def encode(self, text: str) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)

    @property
    def dim(self) -> int:
        return 4


# --- Constructor / uniform call shape ---------------------------------------


def test_is_a_memory_form_subclass():
    assert issubclass(CodeChunkForm, MemoryForm)


def test_constructs_with_uniform_five_positional_args_plus_kw_snapshot_key():
    form = CodeChunkForm(4, 0.9, 0.2, 50, "sentence_transformer", snapshot_key="t1")
    assert form.embedder_name == "sentence_transformer"
    assert form.snapshot_key == "t1"


def test_needs_value_vector_is_false():
    form = CodeChunkForm(4, 0.9, 0.2, 50, "sentence_transformer", snapshot_key="t1")
    assert form.needs_value_vector is False


def test_snapshot_key_falls_back_to_config_when_not_given(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_SNAPSHOT", "abc1234")
    form = CodeChunkForm(4, 0.9, 0.2, 50, "sentence_transformer")
    assert form.snapshot_key == "abc1234"


# --- write() -----------------------------------------------------------------


def test_write_appends_one_entry_with_expected_shape_via_store():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "sentence_transformer", snapshot_key="t1")
    key_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    form.write(
        store, "dev1", key_vec, "class A {}", None,
        "src/main/java/driver/SimulatorUI.java:step", "2020-01-01T00:00:00+00:00",
    )

    entries = store.rows[("dev1", "sentence_transformer", "t1")]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["key"] == [1.0, 0.0, 0.0, 0.0]
    assert entry["value"] == "class A {}"
    assert entry["source"] == "src/main/java/driver/SimulatorUI.java:step"
    assert entry["ts"] == "2020-01-01T00:00:00+00:00"
    assert entry["write_index"] == 0


def test_write_value_vec_argument_is_accepted_and_unused():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    key_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Passing a non-None value_vec must not raise or change behavior.
    form.write(store, "dev1", key_vec, "text", key_vec, "A.java:m", "t0")
    assert len(store.rows[("dev1", "fake", "t1")]) == 1


# --- read() -- attribution, contract, empty, ranking -------------------------


def test_read_source_id_is_byte_for_byte_the_written_source():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    form.write(store, "dev1", v, "void step(){}", None, "src/main/java/driver/SimulatorUI.java:step", "t0")

    hits = form.read(store, "dev1", v, top_k=3)

    assert hits[0]["source_id"] == "src/main/java/driver/SimulatorUI.java:step"
    assert set(hits[0]) == {"source_id", "snippet", "score"}
    assert hits[0]["snippet"] == "void step(){}"
    assert abs(hits[0]["score"] - 1.0) < 1e-5


def test_read_on_empty_or_missing_snapshot_returns_empty_list():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="never-written")
    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    assert form.read(store, "dev1", v, top_k=3) == []
    assert form.read(_FakeCodeweightsStore(), "dev1", v, top_k=3) == []


def test_read_respects_top_k_and_sorts_descending():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    form.write(store, "dev1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), "chunk0", None, "A.java:m0", "t0")
    form.write(store, "dev1", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), "chunk1", None, "B.java:m1", "t1")
    form.write(store, "dev1", np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32), "chunk2", None, "C.java:m2", "t2")

    hits = form.read(store, "dev1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)

    assert len(hits) == 2
    assert hits[0]["score"] >= hits[1]["score"]
    assert hits[0]["source_id"] == "A.java:m0"


def test_ranking_ignores_write_index_equal_keys_get_equal_scores():
    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    same_key = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    form.write(store, "dev1", same_key, "chunk0", None, "A.java:m0", "t0")
    form.write(store, "dev1", same_key, "chunk1", None, "A.java:m1", "t1")

    hits = form.read(store, "dev1", same_key, top_k=2)

    assert len(hits) == 2
    assert hits[0]["score"] == pytest.approx(hits[1]["score"])


def test_reversing_ingest_order_leaves_ranked_source_ids_unchanged():
    chunks = [
        ("A.java:m0", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("B.java:m1", np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float32)),
        ("C.java:m2", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
    ]
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    store_forward = _FakeCodeweightsStore()
    form_forward = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    for source, vec in chunks:
        form_forward.write(store_forward, "dev1", vec, f"text for {source}", None, source, "t0")
    hits_forward = form_forward.read(store_forward, "dev1", query, top_k=3)

    store_reversed = _FakeCodeweightsStore()
    form_reversed = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    for source, vec in reversed(chunks):
        form_reversed.write(store_reversed, "dev1", vec, f"text for {source}", None, source, "t0")
    hits_reversed = form_reversed.read(store_reversed, "dev1", query, top_k=3)

    assert [h["source_id"] for h in hits_forward] == [h["source_id"] for h in hits_reversed]


def test_two_forms_differing_only_in_snapshot_key_never_see_each_others_entries():
    store = _FakeCodeweightsStore()
    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    form_t1 = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    form_t2 = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t2")

    form_t1.write(store, "dev1", v, "chunk-t1", None, "A.java:m0", "t0")

    hits_t1 = form_t1.read(store, "dev1", v, top_k=3)
    hits_t2 = form_t2.read(store, "dev1", v, top_k=3)

    assert len(hits_t1) == 1
    assert hits_t2 == []


# --- Task 2: registry, import-light, build(), read_fastweights, grounding ----


def test_forms_registry_has_exactly_four_entries_including_code_chunks():
    # Quick task 260808-r15 added "code_chunks_hybrid" as a fourth,
    # sibling form -- see test_codeweights_hybrid_form.py for its own
    # registry coverage.
    assert sorted(fw._FORMS) == ["code_chunks", "code_chunks_hybrid", "kv", "matrix"]
    assert fw._FORMS["code_chunks"]() is CodeChunkForm


def test_importing_twin_fastweights_pulls_no_torch_sentence_transformers_or_code_chunks_form():
    """Extends test_fastweights_facade.py's subprocess-isolated import check
    with the new code_chunks form module -- a disabled deployment must not
    pay any import cost for it either."""
    script = (
        "import sys\n"
        "import twin.fastweights\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
        "assert 'twin.fastweights.forms.code_chunks' not in sys.modules, "
        "'code_chunks form module leaked into sys.modules'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert result.returncode == 0, (
        f"subprocess import check failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "OK" in result.stdout


def test_fastweightmemory_build_constructs_code_chunk_form_via_unchanged_uniform_call(monkeypatch):
    import capture.config as config

    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "code_chunks")
    monkeypatch.setattr(config, "get_fastweights_decay", lambda: 0.9)
    monkeypatch.setattr(config, "get_fastweights_write_rate", lambda: 0.2)
    monkeypatch.setattr(config, "get_fastweights_capacity", lambda: 50)
    monkeypatch.setattr(config, "get_codeweights_snapshot_key", lambda: "abc1234")
    monkeypatch.setattr("storage.provider.get_store", lambda: object())

    mem = fw.FastWeightMemory.build("demo-dev")

    assert isinstance(mem.form, CodeChunkForm)
    assert mem.form.snapshot_key == "abc1234"
    assert mem.form.embedder_name == "fake_embedder"
    fw.reset_memory_cache()


def test_read_fastweights_with_code_chunks_form_and_no_snapshot_on_disk_returns_empty(monkeypatch, tmp_path):
    import capture.config as config
    from storage.fs_corpus_store import FsCorpusStore

    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "code_chunks")
    monkeypatch.setattr(config, "get_codeweights_snapshot_key", lambda: "never-written")
    monkeypatch.setattr("storage.provider.get_store", lambda: FsCorpusStore(str(tmp_path)))

    from twin.fastweights.read import read_fastweights

    result = read_fastweights("no-such-dev", "what does the simulator do", 3)

    assert result == []
    fw.reset_memory_cache()


def test_read_fastweights_blank_question_returns_empty_without_touching_store(monkeypatch):
    from twin.fastweights.read import read_fastweights

    called = {"n": 0}

    def _tripwire(dev_id):
        called["n"] += 1
        raise AssertionError("get_memory must not be called for a blank question")

    monkeypatch.setattr(fw, "get_memory", _tripwire)

    assert read_fastweights("dev1", "", 3) == []
    assert read_fastweights("dev1", "   ", 3) == []
    assert called["n"] == 0


def test_hits_render_through_format_grounding_with_real_path_symbol_id():
    from twin.harness import _format_grounding

    store = _FakeCodeweightsStore()
    form = CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    form.write(
        store, "dev1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), "void step(){}", None,
        "src/main/java/driver/SimulatorUI.java:step", "t0",
    )
    form.write(
        store, "dev1", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), "class B {}", None,
        "src/main/java/model/B.java:B", "t1",
    )

    hits = form.read(store, "dev1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    out = _format_grounding(hits)

    for hit in hits:
        assert f"[{hit['source_id']}]" in out
    assert "[src/main/java/driver/SimulatorUI.java:step]" in out

    assert _format_grounding([]) == ""
