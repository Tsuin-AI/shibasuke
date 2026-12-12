"""Tests for HybridCodeChunkForm -- hybrid lexical+cosine retrieval with
calibrated abstention (quick task 260808-r15).

Task 1 covers the form's own write/read contract in isolation, against an
in-memory fake store implementing only `append_codeweights_chunk`/
`list_codeweights_chunks` (mirrors test_codeweights_forms.py's own fake
store shape) -- no torch, no network, no model load.

Task 2 extends this file with registry (`_FORMS["code_chunks_hybrid"]`),
import-light, `FastWeightMemory.build()`, the query-text seam,
`read_fastweights`, and `_format_grounding` round-trip coverage.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np
import pytest

import twin.fastweights as fw
from twin.fastweights import MemoryForm
from twin.fastweights.forms.code_chunks import CodeChunkForm
from twin.fastweights.forms.code_chunks_hybrid import (
    _PATH_WEIGHT,
    _RELEVANT_COSINE_BAND_HI,
    _SYMBOL_WEIGHT,
    HybridCodeChunkForm,
)
from twin.fastweights.forms.kv_store import KVForm
from twin.fastweights.forms.matrix import MatrixForm


class _FakeCodeweightsStore:
    """In-memory fake implementing only the two codeweights persistence
    methods this form calls -- keyed by (dev_id, embedder, snapshot_key),
    mirroring test_codeweights_forms.py's own fake-store shape exactly."""

    def __init__(self):
        self.rows: dict[tuple, list[dict]] = {}

    def append_codeweights_chunk(self, dev_id, embedder, snapshot_key, entry):
        self.rows.setdefault((dev_id, embedder, snapshot_key), []).append(entry)

    def list_codeweights_chunks(self, dev_id, embedder, snapshot_key):
        return self.rows.get((dev_id, embedder, snapshot_key), [])


# Construct 2-D unit vectors so cosines are exact and readable: query
# [1.0, 0.0]; the wrong-but-similar file [1.0, 0.0] (cosine 1.0); the right
# file [0.4883, sqrt(1 - 0.4883**2)] (cosine exactly the measured
# relevant-hit band's LOW endpoint -- the worst-case true positive).
_BAND_LO = 0.4883
_QUERY_VEC = np.array([1.0, 0.0], dtype=np.float32)
_RIGHT_FILE_VEC = np.array([_BAND_LO, math.sqrt(1.0 - _BAND_LO**2)], dtype=np.float32)
_WRONG_FILE_VEC = np.array([1.0, 0.0], dtype=np.float32)
_ORTHOGONAL_VEC = np.array([0.0, 1.0], dtype=np.float32)  # cosine 0.0 with the query


# --- constructor / calibration -------------------------------------------------


def test_is_a_code_chunk_form_subclass():
    assert issubclass(HybridCodeChunkForm, CodeChunkForm)


def test_wants_query_text_is_true():
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    assert form.wants_query_text is True


def test_default_alpha_and_floor_come_from_config(monkeypatch):
    import capture.config as config

    monkeypatch.setattr(config, "get_codeweights_hybrid_alpha", lambda: 0.6)
    monkeypatch.setattr(config, "get_codeweights_hybrid_floor_override", lambda: None)

    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1")

    assert form.alpha == pytest.approx(0.6)
    assert form.floor == pytest.approx((1.0 - 0.6) * _RELEVANT_COSINE_BAND_HI)


def test_constructing_with_different_alpha_rederives_floor():
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.2)
    assert form.alpha == pytest.approx(0.2)
    assert form.floor == pytest.approx(0.8 * _RELEVANT_COSINE_BAND_HI)


def test_explicit_floor_kwarg_wins_over_derivation():
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.2, floor=0.9)
    assert form.floor == pytest.approx(0.9)


def test_alpha_clamped_into_zero_one_range():
    form_hi = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=5.0)
    form_lo = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=-3.0)
    assert form_hi.alpha == 1.0
    assert form_lo.alpha == 0.0


def test_floor_kwarg_clamped_to_non_negative():
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", floor=-1.0)
    assert form.floor == 0.0


# --- ranking behavior ------------------------------------------------------------


def test_exact_path_match_outranks_higher_cosine_wrong_file():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)

    form.write(store, "dev1", _WRONG_FILE_VEC, "wrong file text", None, "src/Wrong.java", "t0")
    form.write(store, "dev1", _RIGHT_FILE_VEC, "right file text", None, "src/Right.java", "t1")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")

    assert hits[0]["source_id"] == "src/Right.java"
    assert hits[1]["source_id"] == "src/Wrong.java"
    assert hits[0]["score"] > hits[1]["score"]


def test_symbol_match_breaks_tie_within_same_file():
    """The symbol rung is opt-in as of quick task 260808-v62 -- this test
    passes symbol_matching=True explicitly and is the proof the rung still
    WORKS when asked for, not a test of the shipped default."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, symbol_matching=True)
    same_key = np.array([1.0, 0.0], dtype=np.float32)

    form.write(store, "dev1", same_key, "class Foo {}", None, "Foo.java", "t0")
    form.write(store, "dev1", same_key, "void step(){}", None, "Foo.java:step", "t1")

    hits = form.read(store, "dev1", same_key, top_k=2, query_text="Foo.java public void step()")

    assert hits[0]["source_id"] == "Foo.java:step"
    assert hits[1]["source_id"] == "Foo.java"
    assert hits[0]["score"] > hits[1]["score"]


def test_nothing_relevant_returns_empty_list():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _ORTHOGONAL_VEC, "unrelated text", None, "Unrelated.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=3, query_text="src/SomethingElse.java")

    assert hits == []


def test_unanswerable_control_style_query_returns_empty():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _RIGHT_FILE_VEC, "existing file text", None, "src/Existing.java", "t0")

    # Names a path absent from the snapshot -- no lexical evidence for the
    # one chunk that IS present, and its cosine sits inside the measured
    # relevant-hit band, i.e. below the no-lexical-evidence floor.
    hits = form.read(store, "dev1", _QUERY_VEC, top_k=3, query_text="src/DoesNotExist.java")

    assert hits == []


def test_source_id_byte_for_byte_bare_path():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _QUERY_VEC, "text", None, "src/Right.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="src/Right.java")

    assert hits[0]["source_id"] == "src/Right.java"
    assert set(hits[0]) == {"source_id", "snippet", "score"}


def test_source_id_byte_for_byte_path_symbol_shape():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _QUERY_VEC, "void step(){}", None, "src/Right.java:step", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="src/Right.java step")

    assert hits[0]["source_id"] == "src/Right.java:step"
    assert set(hits[0]) == {"source_id", "snippet", "score"}


def test_path_rung_hit_score_clears_harness_default_min_score():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _ORTHOGONAL_VEC, "text", None, "src/Right.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="src/Right.java")

    assert hits[0]["score"] >= 0.4  # TWIN_FASTWEIGHTS_MIN_SCORE default


def test_entries_written_by_hybrid_form_equal_code_chunk_form_entries():
    store_hybrid = _FakeCodeweightsStore()
    store_plain = _FakeCodeweightsStore()
    hybrid = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    plain = CodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1")

    key_vec = np.array([1.0, 0.0], dtype=np.float32)
    hybrid.write(store_hybrid, "dev1", key_vec, "class A {}", None, "A.java", "2020-01-01T00:00:00+00:00")
    plain.write(store_plain, "dev1", key_vec, "class A {}", None, "A.java", "2020-01-01T00:00:00+00:00")

    assert store_hybrid.rows[("dev1", "fake", "t1")] == store_plain.rows[("dev1", "fake", "t1")]


def test_degenerate_alpha_one_does_not_disable_abstention():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=1.0)
    assert form.floor == 0.0  # derived floor for alpha=1.0

    form.write(store, "dev1", _ORTHOGONAL_VEC, "text", None, "src/Unrelated.java", "t0")

    # No lexical evidence for the query below, so lexical=0; alpha=1.0 makes
    # the cosine term vanish too -- score is exactly 0.0, which must NOT
    # clear the `score > 0.0` guard even though the derived floor itself is
    # 0.0.
    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="src/SomethingElse.java")

    assert hits == []


def test_read_without_query_text_returns_empty_and_prints_notice(capsys):
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _QUERY_VEC, "text", None, "src/Right.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1)

    assert hits == []
    captured = capsys.readouterr()
    assert "code_chunks_hybrid" in captured.out


def test_read_with_blank_query_text_returns_empty():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _QUERY_VEC, "text", None, "src/Right.java", "t0")

    assert form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="   ") == []
    assert form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text=None) == []


# --- get_fastweights_form() extension ---------------------------------------------


def test_get_fastweights_form_accepts_code_chunks_hybrid(monkeypatch):
    import capture.config as config

    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "code_chunks_hybrid")
    assert config.get_fastweights_form() == "code_chunks_hybrid"


def test_get_fastweights_form_still_fails_safe_to_kv_for_unset_and_garbage(monkeypatch):
    import capture.config as config

    monkeypatch.delenv("TWIN_FASTWEIGHTS_FORM", raising=False)
    assert config.get_fastweights_form() == "kv"

    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "typo_value")
    assert config.get_fastweights_form() == "kv"


# --- Task 2: registry, import-light, query-text seam, build(), grounding ---------


class _FakeEmbedderForBuild:
    """Deterministic, torch-free embedder used ONLY to exercise
    FastWeightMemory.build()'s call shape -- never the real
    sentence_transformer embedder (this test module must not load torch)."""

    def encode(self, text: str) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)

    @property
    def dim(self) -> int:
        return 4


class _TripwireFormNoQueryText:
    """A form declaring the default `wants_query_text` (False, inherited,
    never overridden) whose `read` accepts NO extra kwarg and asserts it
    was called with exactly the legacy 4 positional arguments -- proves
    FastWeightMemory.read() does not pass query_text to a form that never
    asked for it."""

    needs_value_vector = False

    def __init__(self, dim, decay, write_rate, capacity, embedder_name):
        pass

    def write(self, store, dev_id, key_vec, value_text, value_vec, source, ts):
        pass

    def read(self, store, dev_id, query_vec, top_k):
        return [{"source_id": "tripwire:1", "snippet": "no query_text passed", "score": 1.0}]


class _TripwireFormWantsQueryText:
    """Declares wants_query_text=True and asserts query_text arrives."""

    needs_value_vector = False

    def __init__(self, dim, decay, write_rate, capacity, embedder_name):
        pass

    @property
    def wants_query_text(self) -> bool:
        return True

    def write(self, store, dev_id, key_vec, value_text, value_vec, source, ts):
        pass

    def read(self, store, dev_id, query_vec, top_k, *, query_text=None):
        assert query_text == "the real query text"
        return [{"source_id": "tripwire:2", "snippet": "query_text received", "score": 1.0}]


def test_forms_registry_has_exactly_four_entries_including_hybrid():
    assert sorted(fw._FORMS) == ["code_chunks", "code_chunks_hybrid", "kv", "matrix"]
    assert fw._FORMS["code_chunks_hybrid"]() is HybridCodeChunkForm


def test_importing_twin_fastweights_pulls_no_torch_sentence_transformers_or_hybrid_form():
    """Extends the existing subprocess-isolated import check with the new
    hybrid form module -- a disabled deployment must not pay any import
    cost for it either."""
    script = (
        "import sys\n"
        "import twin.fastweights\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
        "assert 'twin.fastweights.forms.code_chunks_hybrid' not in sys.modules, "
        "'code_chunks_hybrid form module leaked into sys.modules'\n"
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


def test_fastweightmemory_build_constructs_hybrid_form_via_unchanged_uniform_call(monkeypatch):
    import capture.config as config

    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "code_chunks_hybrid")
    monkeypatch.setattr(config, "get_fastweights_decay", lambda: 0.9)
    monkeypatch.setattr(config, "get_fastweights_write_rate", lambda: 0.2)
    monkeypatch.setattr(config, "get_fastweights_capacity", lambda: 50)
    monkeypatch.setattr(config, "get_codeweights_snapshot_key", lambda: "abc1234")
    monkeypatch.setattr(config, "get_codeweights_hybrid_alpha", lambda: 0.6)
    monkeypatch.setattr(config, "get_codeweights_hybrid_floor_override", lambda: None)
    monkeypatch.setattr("storage.provider.get_store", lambda: object())

    mem = fw.FastWeightMemory.build("demo-dev")

    assert isinstance(mem.form, HybridCodeChunkForm)
    assert mem.form.snapshot_key == "abc1234"
    assert mem.form.embedder_name == "fake_embedder"
    fw.reset_memory_cache()


def test_read_passes_query_text_only_to_forms_that_want_it(monkeypatch):
    import capture.config as config

    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setitem(fw._FORMS, "tripwire_no_query_text", lambda: _TripwireFormNoQueryText)
    monkeypatch.setitem(fw._FORMS, "tripwire_wants_query_text", lambda: _TripwireFormWantsQueryText)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_decay", lambda: 0.9)
    monkeypatch.setattr(config, "get_fastweights_write_rate", lambda: 0.2)
    monkeypatch.setattr(config, "get_fastweights_capacity", lambda: 50)
    monkeypatch.setattr("storage.provider.get_store", lambda: object())

    monkeypatch.setattr(config, "get_fastweights_form", lambda: "tripwire_no_query_text")
    mem_a = fw.FastWeightMemory.build("dev-a")
    hits_a = mem_a.read("the real query text", top_k=1)
    assert hits_a == [{"source_id": "tripwire:1", "snippet": "no query_text passed", "score": 1.0}]

    fw.reset_memory_cache()
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "tripwire_wants_query_text")
    mem_b = fw.FastWeightMemory.build("dev-b")
    hits_b = mem_b.read("the real query text", top_k=1)
    assert hits_b == [{"source_id": "tripwire:2", "snippet": "query_text received", "score": 1.0}]
    fw.reset_memory_cache()


def test_existing_forms_report_wants_query_text_false_through_inherited_default():
    assert CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1").wants_query_text is False
    assert KVForm(4, 0.9, 0.2, 50, "fake").wants_query_text is False
    assert MatrixForm(4, 0.9, 0.2, 50, "fake").wants_query_text is False
    # And the property lives on MemoryForm itself, not re-declared per form.
    assert MemoryForm.wants_query_text.fget(CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")) is False


def test_read_fastweights_with_hybrid_form_and_no_snapshot_on_disk_returns_empty(monkeypatch, tmp_path):
    import capture.config as config
    from storage.fs_corpus_store import FsCorpusStore

    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "code_chunks_hybrid")
    monkeypatch.setattr(config, "get_codeweights_snapshot_key", lambda: "never-written")
    monkeypatch.setattr(config, "get_codeweights_hybrid_alpha", lambda: 0.6)
    monkeypatch.setattr(config, "get_codeweights_hybrid_floor_override", lambda: None)
    monkeypatch.setattr("storage.provider.get_store", lambda: FsCorpusStore(str(tmp_path)))

    from twin.fastweights.read import read_fastweights

    result = read_fastweights("no-such-dev", "what does the simulator do", 3)

    assert result == []
    fw.reset_memory_cache()


def test_hybrid_hits_render_through_format_grounding_and_classify_as_codeweights():
    from training.codeweights_qa_benchmark import SOURCE_KIND_CODEWEIGHTS, classify_source_id
    from twin.harness import _format_grounding

    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    form.write(store, "dev1", _QUERY_VEC, "void step(){}", None, "src/main/java/driver/SimulatorUI.java:step", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="src/main/java/driver/SimulatorUI.java step")

    out = _format_grounding(hits)
    for hit in hits:
        assert f"[{hit['source_id']}]" in out
        assert classify_source_id(hit["source_id"]) == SOURCE_KIND_CODEWEIGHTS

    assert _format_grounding([]) == ""


# --- Task 1 (260808-t41): self_abstains seam + cache-only form lookup ------------


def test_self_abstains_defaults_false_on_every_pre_existing_form():
    assert CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1").self_abstains is False
    assert KVForm(4, 0.9, 0.2, 50, "fake").self_abstains is False
    assert MatrixForm(4, 0.9, 0.2, 50, "fake").self_abstains is False
    # And the property lives on MemoryForm itself, not re-declared per form.
    assert MemoryForm.self_abstains.fget(CodeChunkForm(4, 0.9, 0.2, 50, "fake", snapshot_key="t1")) is False


def test_hybrid_form_self_abstains_is_true():
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    assert form.self_abstains is True


def test_peek_memory_cold_cache_returns_none_and_never_builds(monkeypatch):
    fw.reset_memory_cache()

    def _tripwire(dev_id):
        raise AssertionError("peek_memory must never call FastWeightMemory.build()")

    monkeypatch.setattr(fw.FastWeightMemory, "build", classmethod(lambda cls, dev_id: _tripwire(dev_id)))

    assert fw.peek_memory("nobody") is None
    fw.reset_memory_cache()


def test_peek_memory_returns_the_same_cached_instance_after_get_memory(monkeypatch):
    fw.reset_memory_cache()
    store = _FakeCodeweightsStore()
    real_form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    fake_mem = fw.FastWeightMemory("dev-peek", _FakeEmbedderForBuild(), real_form, store)

    monkeypatch.setattr(fw.FastWeightMemory, "build", classmethod(lambda cls, dev_id: fake_mem))

    built = fw.get_memory("dev-peek")
    peeked = fw.peek_memory("dev-peek")

    assert peeked is built
    assert peeked is fake_mem
    fw.reset_memory_cache()


def test_form_self_abstains_reads_the_cached_forms_flag(monkeypatch):
    import twin.fastweights.read as read_mod

    fw.reset_memory_cache()
    store = _FakeCodeweightsStore()
    hybrid_mem = fw.FastWeightMemory(
        "dev-hybrid", _FakeEmbedderForBuild(), HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1"), store
    )
    plain_mem = fw.FastWeightMemory(
        "dev-plain", _FakeEmbedderForBuild(), CodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1"), store
    )

    monkeypatch.setattr(fw, "_MEMORY_CACHE", {"dev-hybrid": hybrid_mem, "dev-plain": plain_mem})

    assert read_mod.form_self_abstains("dev-hybrid") is True
    assert read_mod.form_self_abstains("dev-plain") is False
    fw.reset_memory_cache()


def test_form_self_abstains_false_for_legacy_duck_typed_double_with_no_attribute(monkeypatch):
    import twin.fastweights.read as read_mod

    class _LegacyForm:
        pass

    fw.reset_memory_cache()
    store = _FakeCodeweightsStore()
    legacy_mem = fw.FastWeightMemory("dev-legacy", _FakeEmbedderForBuild(), _LegacyForm(), store)
    monkeypatch.setattr(fw, "_MEMORY_CACHE", {"dev-legacy": legacy_mem})

    assert read_mod.form_self_abstains("dev-legacy") is False
    fw.reset_memory_cache()


def test_form_self_abstains_false_on_cold_cache(monkeypatch):
    import twin.fastweights.read as read_mod

    fw.reset_memory_cache()
    assert read_mod.form_self_abstains("nobody-cached") is False


def test_form_self_abstains_fails_closed_when_peek_memory_raises(monkeypatch):
    import twin.fastweights.read as read_mod

    def _boom(dev_id):
        raise RuntimeError("peek boom")

    monkeypatch.setattr("twin.fastweights.peek_memory", _boom)

    assert read_mod.form_self_abstains("whatever") is False


def test_importing_twin_fastweights_still_import_light_after_self_abstains_seam():
    """Extends the FW-07 subprocess check: the self_abstains/peek_memory
    seam must not introduce a new import-time dependency either."""
    script = (
        "import sys\n"
        "import twin.fastweights\n"
        "import twin.fastweights.read\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
        "assert 'twin.fastweights.forms.code_chunks_hybrid' not in sys.modules, "
        "'code_chunks_hybrid form module leaked into sys.modules'\n"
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


# --- quick task 260808-ues, Task 2: independently-ablatable component toggles ----
# quick task 260808-ues introduced these three toggles, every one defaulting
# ON. quick task 260808-v62 flipped the symbol rung's shipped default to
# OFF on measured evidence (see capture/config.py and the module
# docstring's "Component toggles (ablation)" section): path_matching and
# abstention still default True, symbol_matching now defaults False. Each
# toggle fails safe to its own shipped default, not uniformly to ON.

_TOGGLE_ENVVARS = (
    "TWIN_CODEWEIGHTS_HYBRID_PATH_MATCHING",
    "TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING",
    "TWIN_CODEWEIGHTS_HYBRID_ABSTENTION",
)


def _delenv_all_toggles(monkeypatch):
    for name in _TOGGLE_ENVVARS:
        monkeypatch.delenv(name, raising=False)


def test_default_construction_reports_shipped_defaults(monkeypatch):
    """As of quick task 260808-v62: path_matching and abstention still
    default True, symbol_matching now defaults False."""
    _delenv_all_toggles(monkeypatch)
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)

    assert form.path_matching is True
    assert form.symbol_matching is False
    assert form.abstention is True


def test_explicit_kwarg_false_wins_over_config_true(monkeypatch):
    import capture.config as config

    monkeypatch.setattr(config, "get_codeweights_hybrid_path_matching", lambda: True)

    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, path_matching=False)

    assert form.path_matching is False


def test_explicit_kwarg_true_wins_over_config_false(monkeypatch):
    import capture.config as config

    monkeypatch.setattr(config, "get_codeweights_hybrid_path_matching", lambda: False)

    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, path_matching=True)

    assert form.path_matching is True


def test_default_equals_explicit_shipped_defaults_hit_lists(monkeypatch):
    """As of quick task 260808-v62 the shipped defaults are path_matching
    True, symbol_matching False, abstention True -- a default-constructed
    form must equal a form constructed with those three explicitly."""
    _delenv_all_toggles(monkeypatch)
    store = _FakeCodeweightsStore()
    ingest_form = CodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1")
    ingest_form.write(store, "dev1", _WRONG_FILE_VEC, "wrong file text", None, "src/Wrong.java", "t0")
    ingest_form.write(store, "dev1", _RIGHT_FILE_VEC, "right file text", None, "src/Right.java", "t1")

    default_form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    explicit_form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=True, symbol_matching=False, abstention=True,
    )

    default_hits = default_form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")
    explicit_hits = explicit_form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")

    assert default_hits == explicit_hits
    assert default_hits != []


def test_path_off_and_abstention_off_lets_higher_cosine_wrong_file_outrank_right_file():
    """Reuses the exact-path-vs-higher-cosine fixture: with the path ladder
    off, the right file's score no longer carries the 0.8 path
    contribution, so the higher-cosine wrong file now outranks it."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=False, abstention=False,
    )

    form.write(store, "dev1", _WRONG_FILE_VEC, "wrong file text", None, "src/Wrong.java", "t0")
    form.write(store, "dev1", _RIGHT_FILE_VEC, "right file text", None, "src/Right.java", "t1")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")

    assert hits[0]["source_id"] == "src/Wrong.java"
    assert hits[1]["source_id"] == "src/Right.java"
    right_hit = hits[1]
    # No lexical contribution at all -- pure (1 - alpha) * cosine.
    assert right_hit["score"] == pytest.approx((1.0 - form.alpha) * _BAND_LO)


def test_symbol_off_makes_same_file_chunks_score_equal():
    """Reuses the same-file symbol tie-break fixture: with the symbol rung
    off, the only tie-breaker is gone and both chunks score equal."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, symbol_matching=False)
    same_key = np.array([1.0, 0.0], dtype=np.float32)

    form.write(store, "dev1", same_key, "class Foo {}", None, "Foo.java", "t0")
    form.write(store, "dev1", same_key, "void step(){}", None, "Foo.java:step", "t1")

    hits = form.read(store, "dev1", same_key, top_k=2, query_text="Foo.java public void step()")

    assert len(hits) == 2
    assert hits[0]["score"] == pytest.approx(hits[1]["score"])


def test_path_off_leaves_symbol_matching_active():
    """Each toggle is independent: turning the path ladder off must not
    silently disable the symbol rung too. symbol_matching=True is passed
    explicitly (it no longer defaults ON as of quick task 260808-v62) --
    this path-off / symbol-on arm is exactly the recorded `no-path`
    ablation row (P@1 0.506), which is why it is worth keeping."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, path_matching=False, symbol_matching=True
    )
    same_key = np.array([1.0, 0.0], dtype=np.float32)

    form.write(store, "dev1", same_key, "class Foo {}", None, "Foo.java", "t0")
    form.write(store, "dev1", same_key, "void step(){}", None, "Foo.java:step", "t1")

    hits = form.read(store, "dev1", same_key, top_k=2, query_text="Foo.java public void step()")

    assert hits[0]["source_id"] == "Foo.java:step"
    assert hits[1]["source_id"] == "Foo.java"
    assert hits[0]["score"] - hits[1]["score"] == pytest.approx(form.alpha * _SYMBOL_WEIGHT)


def test_symbol_off_leaves_path_matching_active():
    """Each toggle is independent: turning the symbol rung off must not
    silently disable the path ladder too."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, symbol_matching=False)

    form.write(store, "dev1", _WRONG_FILE_VEC, "wrong file text", None, "src/Wrong.java", "t0")
    form.write(store, "dev1", _RIGHT_FILE_VEC, "right file text", None, "src/Right.java", "t1")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")

    assert hits[0]["source_id"] == "src/Right.java"
    assert hits[1]["source_id"] == "src/Wrong.java"
    assert hits[0]["score"] > hits[1]["score"]


def test_abstention_off_returns_hit_where_default_returns_empty():
    """Reuses the 'nothing relevant' fixture (orthogonal vector, no lexical
    evidence, score exactly 0.0): abstention off must return the hit, the
    default form must still abstain."""
    store_default = _FakeCodeweightsStore()
    store_off = _FakeCodeweightsStore()
    default_form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    off_form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, abstention=False)

    default_form.write(store_default, "dev1", _ORTHOGONAL_VEC, "unrelated text", None, "Unrelated.java", "t0")
    off_form.write(store_off, "dev1", _ORTHOGONAL_VEC, "unrelated text", None, "Unrelated.java", "t0")

    default_hits = default_form.read(store_default, "dev1", _QUERY_VEC, top_k=3, query_text="src/SomethingElse.java")
    off_hits = off_form.read(store_off, "dev1", _QUERY_VEC, top_k=3, query_text="src/SomethingElse.java")

    assert default_hits == []
    assert len(off_hits) == 1
    assert off_hits[0]["source_id"] == "Unrelated.java"


def test_abstention_off_ignores_explicit_floor_too():
    """The floor gate is SKIPPED, not lowered -- an explicit floor=0.9 must
    not resurrect any relevance gate when abstention is off."""
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, floor=0.9, abstention=False
    )
    form.write(store, "dev1", _ORTHOGONAL_VEC, "unrelated text", None, "Unrelated.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=3, query_text="src/SomethingElse.java")

    assert len(hits) == 1


def test_abstention_off_still_caps_at_top_k():
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, abstention=False)
    for i in range(5):
        form.write(store, "dev1", _ORTHOGONAL_VEC, f"text{i}", None, f"File{i}.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=2, query_text="src/SomethingElse.java")

    assert len(hits) == 2


def test_self_abstains_true_with_abstention_off():
    """self_abstains is UNCONDITIONAL -- a statement about scale
    compatibility, not about whether a bar is currently applied."""
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6, abstention=False)
    assert form.self_abstains is True


def test_wants_query_text_true_with_both_lexical_components_off():
    form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=False, symbol_matching=False,
    )
    assert form.wants_query_text is True


def test_empty_query_text_guard_still_fires_with_all_toggles_off(capsys):
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=False, symbol_matching=False, abstention=False,
    )
    form.write(store, "dev1", _QUERY_VEC, "text", None, "src/Right.java", "t0")

    hits = form.read(store, "dev1", _QUERY_VEC, top_k=1, query_text="   ")

    assert hits == []
    captured = capsys.readouterr()
    assert "code_chunks_hybrid" in captured.out


def test_write_output_byte_equal_to_code_chunk_form_with_all_toggles_off():
    """Only `read` is overridden -- `write` must stay byte-identical to
    CodeChunkForm's regardless of toggle state."""
    store_hybrid = _FakeCodeweightsStore()
    store_plain = _FakeCodeweightsStore()
    hybrid = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=False, symbol_matching=False, abstention=False,
    )
    plain = CodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1")

    key_vec = np.array([1.0, 0.0], dtype=np.float32)
    hybrid.write(store_hybrid, "dev1", key_vec, "class A {}", None, "A.java", "2020-01-01T00:00:00+00:00")
    plain.write(store_plain, "dev1", key_vec, "class A {}", None, "A.java", "2020-01-01T00:00:00+00:00")

    assert store_hybrid.rows[("dev1", "fake", "t1")] == store_plain.rows[("dev1", "fake", "t1")]


def test_fastweightmemory_build_hybrid_form_reports_shipped_defaults(monkeypatch):
    """Proves the symbol-rung default flip (quick task 260808-v62) reaches
    the real serving construction path, not just direct construction."""
    import capture.config as config

    _delenv_all_toggles(monkeypatch)
    fw.reset_memory_cache()
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedderForBuild)
    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: "fake_embedder")
    monkeypatch.setattr(config, "get_fastweights_form", lambda: "code_chunks_hybrid")
    monkeypatch.setattr(config, "get_fastweights_decay", lambda: 0.9)
    monkeypatch.setattr(config, "get_fastweights_write_rate", lambda: 0.2)
    monkeypatch.setattr(config, "get_fastweights_capacity", lambda: 50)
    monkeypatch.setattr(config, "get_codeweights_snapshot_key", lambda: "abc1234")
    monkeypatch.setattr(config, "get_codeweights_hybrid_alpha", lambda: 0.6)
    monkeypatch.setattr(config, "get_codeweights_hybrid_floor_override", lambda: None)
    monkeypatch.setattr("storage.provider.get_store", lambda: object())

    mem = fw.FastWeightMemory.build("demo-dev")

    assert mem.form.path_matching is True
    assert mem.form.symbol_matching is False
    assert mem.form.abstention is True
    fw.reset_memory_cache()


# --- quick task 260808-v62: symbol rung default flipped OFF ----------------------


def test_symbol_matching_default_is_off(monkeypatch):
    """The explicit PIN: this test exists so a future edit cannot flip the
    symbol-matching default back to ON silently. It asserts BOTH the
    config getter and a default-constructed form report the rung OFF.

    Cites the ablation: with the path ladder on, dropping the symbol rung
    (snapshot 4b835376b4, 81 records, deduped) left P@1 (0.728) and R@10
    (0.637) identical -- the rung contributes nothing in the shipped
    configuration."""
    import capture.config as config

    _delenv_all_toggles(monkeypatch)

    assert config.get_codeweights_hybrid_symbol_matching() is False

    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    assert form.symbol_matching is False


def test_symbol_rung_off_by_default_ties_same_file_chunks(monkeypatch):
    """Reuses the same-file symbol fixture with a DEFAULT-constructed form
    (rung off): both chunks must score approximately equal (no tie-break
    applied), AND the symbol-suffixed source id `Foo.java:step` must still
    be returned byte-exactly -- only the SCORING rung is off, the id shape
    (path:symbol) is unaffected and still renders."""
    _delenv_all_toggles(monkeypatch)
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6)
    same_key = np.array([1.0, 0.0], dtype=np.float32)

    form.write(store, "dev1", same_key, "class Foo {}", None, "Foo.java", "t0")
    form.write(store, "dev1", same_key, "void step(){}", None, "Foo.java:step", "t1")

    hits = form.read(store, "dev1", same_key, top_k=2, query_text="Foo.java public void step()")

    assert len(hits) == 2
    assert hits[0]["score"] == pytest.approx(hits[1]["score"])
    assert {h["source_id"] for h in hits} == {"Foo.java", "Foo.java:step"}


def test_all_rungs_on_still_reachable_and_ranks_as_before(monkeypatch):
    """The all-rungs-on configuration is still REACHABLE and still ranks
    exactly as it did pre-flip -- constructs the form with all three
    components explicitly True and reproduces BOTH pre-flip behaviors."""
    _delenv_all_toggles(monkeypatch)

    # Behavior 1: an exact path match outranks a higher-cosine wrong file.
    store1 = _FakeCodeweightsStore()
    form1 = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=True, symbol_matching=True, abstention=True,
    )
    form1.write(store1, "dev1", _WRONG_FILE_VEC, "wrong file text", None, "src/Wrong.java", "t0")
    form1.write(store1, "dev1", _RIGHT_FILE_VEC, "right file text", None, "src/Right.java", "t1")

    hits1 = form1.read(store1, "dev1", _QUERY_VEC, top_k=2, query_text="src/Right.java")

    assert hits1[0]["source_id"] == "src/Right.java"
    assert hits1[1]["source_id"] == "src/Wrong.java"
    assert hits1[0]["score"] > hits1[1]["score"]

    # Behavior 2: the same-file symbol tie-break separates the two chunks
    # by exactly alpha * _SYMBOL_WEIGHT.
    store2 = _FakeCodeweightsStore()
    form2 = HybridCodeChunkForm(
        2, 0.9, 0.2, 50, "fake", snapshot_key="t1", alpha=0.6,
        path_matching=True, symbol_matching=True, abstention=True,
    )
    same_key = np.array([1.0, 0.0], dtype=np.float32)
    form2.write(store2, "dev1", same_key, "class Foo {}", None, "Foo.java", "t0")
    form2.write(store2, "dev1", same_key, "void step(){}", None, "Foo.java:step", "t1")

    hits2 = form2.read(store2, "dev1", same_key, top_k=2, query_text="Foo.java public void step()")

    assert hits2[0]["source_id"] == "Foo.java:step"
    assert hits2[1]["source_id"] == "Foo.java"
    assert hits2[0]["score"] - hits2[1]["score"] == pytest.approx(form2.alpha * _SYMBOL_WEIGHT)


def test_alpha_and_floor_unchanged_by_symbol_default_flip(monkeypatch):
    """This is a simplification, not a re-calibration -- the measured
    abstention rate did not move (`empty` stayed 3 in both arms). On a
    default-constructed form, alpha and floor must be exactly what they
    were before the flip, and the unanswerable-control fixture must still
    return []."""
    _delenv_all_toggles(monkeypatch)
    store = _FakeCodeweightsStore()
    form = HybridCodeChunkForm(2, 0.9, 0.2, 50, "fake", snapshot_key="t1")

    assert form.alpha == pytest.approx(0.6)
    assert form.floor == pytest.approx((1.0 - 0.6) * _RELEVANT_COSINE_BAND_HI)

    form.write(store, "dev1", _RIGHT_FILE_VEC, "existing file text", None, "src/Existing.java", "t0")
    hits = form.read(store, "dev1", _QUERY_VEC, top_k=3, query_text="src/DoesNotExist.java")

    assert hits == []
