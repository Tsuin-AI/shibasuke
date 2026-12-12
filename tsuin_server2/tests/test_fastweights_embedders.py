"""Tests for the two config-selectable Embedder implementations (FW-02):
`SentenceTransformerEmbedder` (light default arm) and `HiddenStateEmbedder`
(Hinton-true arm).

Both are exercised entirely with FAKES/stubs -- no real sentence-transformers
model download and no real 3B-parameter forward pass ever runs in this file
(per 05-04-PLAN.md's must_haves and threat_model T-05-04 mitigation).
"""

from __future__ import annotations

import os
import subprocess
import sys
import types

import numpy as np
import pytest

from twin.fastweights.embedders.sentence_transformer import (
    _MAX_INPUT_CHARS,
    SentenceTransformerEmbedder,
)


# --------------------------------------------------------------------------
# SentenceTransformerEmbedder (Task 2)
# --------------------------------------------------------------------------


class _FakeSentenceTransformerModel:
    """Deterministic stand-in for sentence_transformers.SentenceTransformer.
    Records the text it was asked to encode and returns a fixed, already
    unit-norm 384-dim vector (mirrors the real model's
    normalize_embeddings=True contract)."""

    def __init__(self):
        self.encode_calls: list[str] = []

    def encode(self, text: str, normalize_embeddings: bool = True):
        self.encode_calls.append(text)
        v = np.zeros(384, dtype=np.float32)
        v[0] = 1.0  # already unit-norm
        return v


def test_sentence_transformer_embedder_dim_is_384():
    embedder = SentenceTransformerEmbedder()
    assert embedder.dim == 384


def test_sentence_transformer_embedder_encode_returns_unit_norm_float32_vector(monkeypatch):
    embedder = SentenceTransformerEmbedder()
    fake_model = _FakeSentenceTransformerModel()
    monkeypatch.setattr(embedder, "_resolve", lambda: fake_model)

    vec = embedder.encode("hello world")

    assert vec.dtype == np.float32
    assert vec.shape == (384,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5


def test_sentence_transformer_embedder_caps_input_length_before_encoding(monkeypatch):
    embedder = SentenceTransformerEmbedder()
    fake_model = _FakeSentenceTransformerModel()
    monkeypatch.setattr(embedder, "_resolve", lambda: fake_model)

    over_long = "x" * (_MAX_INPUT_CHARS + 5000)
    embedder.encode(over_long)

    assert len(fake_model.encode_calls) == 1
    assert len(fake_model.encode_calls[0]) <= _MAX_INPUT_CHARS


def test_sentence_transformer_embedder_lazy_resolve_caches_model(monkeypatch):
    embedder = SentenceTransformerEmbedder()
    build_calls: list[str] = []

    class _FakeSentenceTransformerClass:
        def __init__(self, model_name):
            build_calls.append(model_name)

        def encode(self, text, normalize_embeddings=True):
            v = np.zeros(384, dtype=np.float32)
            v[1] = 1.0
            return v

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _FakeSentenceTransformerClass
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder.encode("first call")
    embedder.encode("second call")

    assert len(build_calls) == 1  # constructed once, cached on the instance


def test_importing_sentence_transformer_embedder_does_not_import_sentence_transformers():
    """Importing the embedder module alone must not eagerly import the heavy
    `sentence_transformers` package -- proven in a subprocess so a prior test
    module's import in the parent pytest process can't mask a real leak."""
    script = (
        "import sys\n"
        "import twin.fastweights.embedders.sentence_transformer\n"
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


# --------------------------------------------------------------------------
# HiddenStateEmbedder (Task 3)
# --------------------------------------------------------------------------


class _FakeHiddenStates:
    """Stand-in for a transformers ModelOutput carrying .hidden_states."""

    def __init__(self, hidden_states):
        self.hidden_states = hidden_states


class _FakeTensor:
    """Minimal numpy-backed stand-in for a torch.Tensor, just enough surface
    for the mean-pool/normalize/cpu().numpy() path in hidden_state.py."""

    def __init__(self, array: np.ndarray):
        self._array = array.astype(np.float32)
        self.dtype = np.float32

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self._array, axis=dim))

    def to(self, dtype):
        return self

    def __mul__(self, other):
        other_arr = other._array if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._array * other_arr)

    __rmul__ = __mul__

    def sum(self, dim):
        return _FakeTensor(self._array.sum(axis=dim))

    def clamp(self, min=None):
        return _FakeTensor(np.clip(self._array, a_min=min, a_max=None))

    def __truediv__(self, other):
        other_arr = other._array if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._array / other_arr)

    def norm(self, dim=-1, keepdim=False):
        return _FakeTensor(
            np.linalg.norm(self._array, axis=dim, keepdims=keepdim).astype(np.float32)
        )

    def __getitem__(self, idx):
        return _FakeTensor(self._array[idx])

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeTokenizerOutput(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    def __init__(self, seq_len: int = 4):
        self.seq_len = seq_len
        self.calls: list[dict] = []

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=512):
        self.calls.append({"text": text, "truncation": truncation, "max_length": max_length})
        # batch=1, seq_len tokens
        attn = np.ones((1, self.seq_len), dtype=np.float32)
        return _FakeTokenizerOutput(
            {"input_ids": _FakeTensor(np.ones((1, self.seq_len))), "attention_mask": _FakeTensor(attn)}
        )


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _DisableAdapterSpy:
    def __init__(self):
        self.entered = False

    def __call__(self):
        spy = self

        class _Ctx:
            def __enter__(ctx_self):
                spy.entered = True
                return ctx_self

            def __exit__(ctx_self, *args):
                return False

        return _Ctx()


class _FakeModel:
    def __init__(self, hidden_size: int = 2048, seq_len: int = 4, with_disable_adapter: bool = True):
        self.hidden_size = hidden_size
        self.seq_len = seq_len
        self.forward_calls: list[dict] = []
        if with_disable_adapter:
            self.disable_adapter = _DisableAdapterSpy()

    def __call__(self, **kwargs):
        self.forward_calls.append(kwargs)
        batch, seq_len = 1, self.seq_len
        # Distinct per-token values so mean pooling is verifiable.
        last_hidden = np.stack(
            [np.full(self.hidden_size, float(i + 1), dtype=np.float32) for i in range(seq_len)]
        )[np.newaxis, ...]
        return _FakeHiddenStates(hidden_states=(_FakeTensor(last_hidden),))


@pytest.fixture(autouse=True)
def _reset_hidden_state_module_singleton():
    """hidden_state.py caches a separate-model singleton at module level;
    reset it before/after each test so tests don't leak state."""
    import twin.fastweights.embedders.hidden_state as hs

    hs._SEPARATE_MODEL = None
    hs._SEPARATE_TOKENIZER = None
    yield
    hs._SEPARATE_MODEL = None
    hs._SEPARATE_TOKENIZER = None


def test_hidden_state_embedder_dim_reflects_resident_model_hidden_size(monkeypatch):
    import capture.inference as _inference
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    fake_model = _FakeModel(hidden_size=2048)
    fake_model.config = type("Cfg", (), {"hidden_size": 2048})()
    monkeypatch.setattr(_inference, "MODEL", fake_model)
    monkeypatch.setattr(_inference, "TOKENIZER", _FakeTokenizer())

    embedder = HiddenStateEmbedder()
    assert embedder.dim == 2048


def test_hidden_state_embedder_dim_defaults_when_model_not_resident(monkeypatch):
    import capture.inference as _inference
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    monkeypatch.setattr(_inference, "MODEL", None)

    embedder = HiddenStateEmbedder()
    assert embedder.dim == 2048  # documented default for SmolLM3-3B


def test_hidden_state_embedder_encode_mean_pools_and_normalizes(monkeypatch):
    import capture.inference as _inference
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    fake_model = _FakeModel(hidden_size=8, seq_len=3, with_disable_adapter=False)
    fake_tokenizer = _FakeTokenizer(seq_len=3)
    monkeypatch.setattr(_inference, "MODEL", fake_model)
    monkeypatch.setattr(_inference, "TOKENIZER", fake_tokenizer)

    embedder = HiddenStateEmbedder()
    vec = embedder.encode("hello")

    assert vec.dtype == np.float32
    assert vec.shape == (8,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
    # mean of [1,1,1,1,1,1,1,1]*1, *2, *3 over seq -> constant-vector direction
    # after L2-normalize every component should be equal.
    assert np.allclose(vec, vec[0], atol=1e-5)


def test_hidden_state_embedder_enters_disable_adapter_when_available(monkeypatch):
    import capture.inference as _inference
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    fake_model = _FakeModel(hidden_size=8, seq_len=3, with_disable_adapter=True)
    fake_tokenizer = _FakeTokenizer(seq_len=3)
    monkeypatch.setattr(_inference, "MODEL", fake_model)
    monkeypatch.setattr(_inference, "TOKENIZER", fake_tokenizer)

    embedder = HiddenStateEmbedder()
    embedder.encode("hello")

    assert fake_model.disable_adapter.entered is True


def test_hidden_state_embedder_truncates_input(monkeypatch):
    import capture.inference as _inference
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    fake_model = _FakeModel(hidden_size=8, seq_len=3, with_disable_adapter=False)
    fake_tokenizer = _FakeTokenizer(seq_len=3)
    monkeypatch.setattr(_inference, "MODEL", fake_model)
    monkeypatch.setattr(_inference, "TOKENIZER", fake_tokenizer)

    embedder = HiddenStateEmbedder()
    embedder.encode("x" * 10000)

    assert fake_tokenizer.calls[-1]["truncation"] is True
    assert fake_tokenizer.calls[-1]["max_length"] <= 512


def test_hidden_state_embedder_uses_separate_lazy_load_when_model_none(monkeypatch):
    """When capture.inference.MODEL is None (vLLM mode), the embedder must
    select the separate-copy loader -- exercised via a stub loader, never
    the real 3B weights."""
    import capture.inference as _inference
    import twin.fastweights.embedders.hidden_state as hs

    monkeypatch.setattr(_inference, "MODEL", None)
    monkeypatch.setattr(_inference, "TOKENIZER", None)

    fake_model = _FakeModel(hidden_size=8, seq_len=2, with_disable_adapter=False)
    fake_tokenizer = _FakeTokenizer(seq_len=2)
    load_calls: list[str] = []

    def _fake_loader():
        load_calls.append("loaded")
        return fake_model, fake_tokenizer

    monkeypatch.setattr(hs, "_load_separate_copy_impl", _fake_loader)

    embedder = hs.HiddenStateEmbedder()
    vec = embedder.encode("hello")

    assert len(load_calls) == 1
    assert vec.shape == (8,)

    # Second call reuses the cached module-level singleton, not a fresh load.
    embedder.encode("world")
    assert len(load_calls) == 1


def test_hidden_state_embedder_separate_load_defaults_to_cpu_device(monkeypatch):
    import capture.config as _config
    import capture.inference as _inference
    import twin.fastweights.embedders.hidden_state as hs

    monkeypatch.setattr(_inference, "MODEL", None)
    monkeypatch.setattr(_config, "get_fastweights_hidden_device", lambda: "cpu")

    seen_devices: list[str] = []

    def _fake_loader():
        seen_devices.append(_config.get_fastweights_hidden_device())
        return _FakeModel(hidden_size=8, seq_len=2, with_disable_adapter=False), _FakeTokenizer(seq_len=2)

    monkeypatch.setattr(hs, "_load_separate_copy_impl", _fake_loader)

    embedder = hs.HiddenStateEmbedder()
    embedder.encode("hello")

    assert seen_devices == ["cpu"]


def test_importing_hidden_state_embedder_does_not_import_torch():
    """Importing the embedder module alone must not eagerly import torch --
    proven in a subprocess so a prior test module's import in the parent
    pytest process can't mask a real leak."""
    script = (
        "import sys\n"
        "import twin.fastweights.embedders.hidden_state\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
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
