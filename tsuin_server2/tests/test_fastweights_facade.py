"""Tests for the FastWeightMemory facade + cached get_memory factory (Task 1,
FW-01/FW-03).

Uses a FAKE embedder + FAKE forms registered via monkeypatching
`twin.fastweights._EMBEDDERS`/`_FORMS` -- no torch/sentence_transformers and
no real matrix/KV math involved here (those are exercised in
test_fastweights_forms.py). This file proves the composition seam itself:
config-selected embedder+form, the needs_value_vector gate, the cached
per-dev_id factory, and the import-light guarantee (FW-07).
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import twin.fastweights as fw


class _FakeEmbedder:
    """Deterministic embedder -- same text always maps to the same vector."""

    def __init__(self):
        self.encode_calls: list[str] = []

    def encode(self, text: str) -> np.ndarray:
        self.encode_calls.append(text)
        v = np.zeros(4, dtype=np.float32)
        v[len(text) % 4] = 1.0
        return v

    @property
    def dim(self) -> int:
        return 4


class _FakeFormNeedsValue:
    needs_value_vector = True

    def __init__(self, dim, decay, write_rate, capacity, embedder_name):
        self.init_args = (dim, decay, write_rate, capacity, embedder_name)
        self.writes: list[tuple] = []

    def write(self, store, dev_id, key_vec, value_text, value_vec, source, ts):
        self.writes.append((dev_id, key_vec, value_text, value_vec, source, ts))

    def read(self, store, dev_id, query_vec, top_k):
        return [{"source_id": "fake:1", "snippet": "hit", "score": 1.0}]


class _FakeFormNoValue:
    needs_value_vector = False

    def __init__(self, dim, decay, write_rate, capacity, embedder_name):
        self.init_args = (dim, decay, write_rate, capacity, embedder_name)
        self.writes: list[tuple] = []

    def write(self, store, dev_id, key_vec, value_text, value_vec, source, ts):
        self.writes.append((dev_id, key_vec, value_text, value_vec, source, ts))

    def read(self, store, dev_id, query_vec, top_k):
        return []


@pytest.fixture(autouse=True)
def _reset_cache():
    fw.reset_memory_cache()
    yield
    fw.reset_memory_cache()


@pytest.fixture
def fake_store():
    return object()  # the facade never touches the store directly; forms do


def _patch_config(
    monkeypatch,
    *,
    embedder="fake_embedder",
    form="fake_needs_value",
    decay=0.9,
    write_rate=0.1,
    capacity=50,
):
    import capture.config as config

    monkeypatch.setattr(config, "get_fastweights_embedder", lambda: embedder)
    monkeypatch.setattr(config, "get_fastweights_form", lambda: form)
    monkeypatch.setattr(config, "get_fastweights_decay", lambda: decay)
    monkeypatch.setattr(config, "get_fastweights_write_rate", lambda: write_rate)
    monkeypatch.setattr(config, "get_fastweights_capacity", lambda: capacity)


def _patch_registries(monkeypatch):
    monkeypatch.setitem(fw._EMBEDDERS, "fake_embedder", lambda: _FakeEmbedder)
    monkeypatch.setitem(fw._FORMS, "fake_needs_value", lambda: _FakeFormNeedsValue)
    monkeypatch.setitem(fw._FORMS, "fake_no_value", lambda: _FakeFormNoValue)


def test_build_composes_config_selected_embedder_and_form(monkeypatch, fake_store):
    _patch_registries(monkeypatch)
    _patch_config(monkeypatch)
    monkeypatch.setattr("storage.provider.get_store", lambda: fake_store)

    mem = fw.FastWeightMemory.build("demo-dev")

    assert isinstance(mem.embedder, _FakeEmbedder)
    assert isinstance(mem.form, _FakeFormNeedsValue)
    assert mem.dev_id == "demo-dev"
    assert mem.store is fake_store
    assert mem.form.init_args == (4, 0.9, 0.1, 50, "fake_embedder")


def test_write_skips_value_embedding_when_form_needs_value_vector_is_false(monkeypatch, fake_store):
    _patch_registries(monkeypatch)
    _patch_config(monkeypatch, form="fake_no_value")
    monkeypatch.setattr("storage.provider.get_store", lambda: fake_store)

    mem = fw.FastWeightMemory.build("demo-dev")
    mem.write("key text", "value text", source="commit:abc", ts="t0")

    assert mem.embedder.encode_calls == ["key text"]  # value NOT encoded
    assert len(mem.form.writes) == 1
    _, key_vec, value_text, value_vec, source, ts = mem.form.writes[0]
    assert value_vec is None
    assert value_text == "value text"
    assert source == "commit:abc"
    assert ts == "t0"


def test_write_encodes_value_when_form_needs_value_vector_is_true(monkeypatch, fake_store):
    _patch_registries(monkeypatch)
    _patch_config(monkeypatch, form="fake_needs_value")
    monkeypatch.setattr("storage.provider.get_store", lambda: fake_store)

    mem = fw.FastWeightMemory.build("demo-dev")
    mem.write("key text", "value text", source="commit:abc", ts="t0")

    assert mem.embedder.encode_calls == ["key text", "value text"]
    _, _, _, value_vec, _, _ = mem.form.writes[0]
    assert value_vec is not None


def test_read_encodes_query_and_delegates_to_form(monkeypatch, fake_store):
    _patch_registries(monkeypatch)
    _patch_config(monkeypatch)
    monkeypatch.setattr("storage.provider.get_store", lambda: fake_store)

    mem = fw.FastWeightMemory.build("demo-dev")
    hits = mem.read("some query", top_k=3)

    assert mem.embedder.encode_calls == ["some query"]
    assert hits == [{"source_id": "fake:1", "snippet": "hit", "score": 1.0}]


def test_get_memory_caches_per_dev_id(monkeypatch, fake_store):
    _patch_registries(monkeypatch)
    _patch_config(monkeypatch)
    monkeypatch.setattr("storage.provider.get_store", lambda: fake_store)

    mem_a1 = fw.get_memory("dev-a")
    mem_a2 = fw.get_memory("dev-a")
    mem_b = fw.get_memory("dev-b")

    assert mem_a1 is mem_a2
    assert mem_a1 is not mem_b


def test_importing_twin_fastweights_pulls_no_torch_or_sentence_transformers():
    """Importing twin.fastweights must never drag torch/sentence_transformers
    (or the embedder modules) into sys.modules -- run in a subprocess so a
    prior test module's torch import in the parent pytest process can't mask
    a real leak (mirrors 05-01's test_config_import_pulls_no_torch_...)."""
    script = (
        "import sys\n"
        "import twin.fastweights\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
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
