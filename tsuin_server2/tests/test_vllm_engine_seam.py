"""Tests for the TWIN_SERVE_ENGINE=vllm dispatch seam (quick task 260723-5sn,
Task 2): capture/inference.py's generate_completion/generate_hypothesis
branch to capture.vllm_engine.generate_text with a self-rendered
(tokenize=False) prompt + threaded adapter_id, while the default
transformers path (TWIN_SERVE_ENGINE unset) stays byte-for-byte unchanged.

MODEL/TOKENIZER are monkeypatched with a tiny stub, mirroring
test_think_mode.py's style -- no real model load is needed to prove the
*contract* (which path is taken, what kwargs/args each receives).
"""

from __future__ import annotations

import asyncio

import capture.inference as inference_module
import capture.vllm_engine as vllm_engine_module


class _FakeTensor(list):
    """Minimal stand-in for a torch.Tensor supporting .to(device) and the
    outputs[0][len(inputs[0]):] slicing generate_hypothesis/generate_completion
    perform (mirrors test_think_mode.py's _FakeTensor)."""

    def to(self, device):
        return self

    def __getitem__(self, item):
        result = super().__getitem__(item)
        return _FakeTensor(result) if isinstance(result, list) else result


class _FakeParam:
    device = "cpu"


class _StubTokenizer:
    """Records the kwargs apply_chat_template was called with. Returns a
    plain string when tokenize=False (the vllm path) or a trivial 1-token
    tensor when tokenize=True (the transformers path, unchanged)."""

    def __init__(self):
        self.last_call_kwargs: dict = {}

    def apply_chat_template(self, messages, **kwargs):
        self.last_call_kwargs = kwargs
        if kwargs.get("tokenize") is False:
            return "RENDERED_PROMPT_STRING"
        return _FakeTensor([[1]])

    def decode(self, tokens, **kwargs):
        return "<think>\nreasoned about it\n</think>\n\nthe hypothesis"

    def encode(self, text, **kwargs):
        # Short enough to always fit the default TWIN_VLLM_MAX_LEN budget
        # (quick task 260723-er0's _fit_prompt_to_context guard) -- these
        # tests exercise the vllm dispatch seam, not truncation, which has
        # its own dedicated stub/tests below.
        return list(range(5))


class _StubModel:
    def __init__(self):
        self.generate_called = False
        self.last_generate_kwargs: dict = {}

    def parameters(self):
        return iter([_FakeParam()])

    def generate(self, inputs, **kwargs):
        self.generate_called = True
        self.last_generate_kwargs = kwargs
        return _FakeTensor([[1, 2]])


def _install_stub(monkeypatch):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    monkeypatch.setattr(inference_module, "MODEL", model)
    monkeypatch.setattr(inference_module, "TOKENIZER", tokenizer)
    return model, tokenizer


def _install_vllm_generate_text_stub(monkeypatch, reply: str = "<think>\nr\n</think>\n\nh"):
    recorded = {"prompt": None, "max_tokens": None, "adapter_id": "unset", "extra": "unset"}

    def fake_generate_text(prompt, max_tokens, adapter_id=None, extra=None):
        recorded["prompt"] = prompt
        recorded["max_tokens"] = max_tokens
        recorded["adapter_id"] = adapter_id
        recorded["extra"] = extra
        return reply

    monkeypatch.setattr(vllm_engine_module, "generate_text", fake_generate_text)
    return recorded


# --- (a) vllm dispatch: tokenize=False render, threaded adapter_id, no MODEL.generate ---


def test_generate_completion_vllm_dispatch_renders_tokenize_false_and_threads_adapter_id(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_SERVE_ENGINE", "vllm")
    recorded = _install_vllm_generate_text_stub(monkeypatch)

    inference_module.generate_completion(
        [{"role": "user", "content": "hi"}], max_new_tokens=99, adapter_id="demo-dev-v27"
    )

    assert tokenizer.last_call_kwargs["tokenize"] is False
    assert recorded["adapter_id"] == "demo-dev-v27"
    assert recorded["max_tokens"] == 99
    assert recorded["prompt"] == "RENDERED_PROMPT_STRING"
    assert model.generate_called is False


def test_generate_hypothesis_vllm_dispatch_renders_tokenize_false_and_threads_adapter_id(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_SERVE_ENGINE", "vllm")
    recorded = _install_vllm_generate_text_stub(monkeypatch)

    inference_module.generate_hypothesis("demo-dev", "diff content", adapter_id="alice")

    assert tokenizer.last_call_kwargs["tokenize"] is False
    assert recorded["adapter_id"] == "alice"
    assert model.generate_called is False


# --- (b) generate_hypothesis vllm path still splits think/hypothesis unchanged ---


def test_generate_hypothesis_vllm_path_splits_think_and_hypothesis(monkeypatch):
    _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_SERVE_ENGINE", "vllm")
    _install_vllm_generate_text_stub(monkeypatch, reply="<think>\nr\n</think>\n\nh")

    think, hypothesis = inference_module.generate_hypothesis("demo-dev", "diff content")

    assert (think, hypothesis) == ("r", "h")


# --- (c) generate_completion vllm path returns stripped raw text, no split ---


def test_generate_completion_vllm_path_returns_stripped_raw_text(monkeypatch):
    _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_SERVE_ENGINE", "vllm")
    _install_vllm_generate_text_stub(monkeypatch, reply="<think>\nr\n</think>\n\nh")

    text = inference_module.generate_completion([{"role": "user", "content": "hi"}])

    assert text == "<think>\nr\n</think>\n\nh"


# --- (d) default/transformers path is unchanged (TWIN_SERVE_ENGINE unset) ---


def test_generate_hypothesis_default_path_still_uses_model_generate_and_tokenize_true(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)
    monkeypatch.delenv("TWIN_SERVE_ENGINE", raising=False)

    think, hypothesis = inference_module.generate_hypothesis("demo-dev", "diff content")

    assert tokenizer.last_call_kwargs["tokenize"] is True
    assert model.generate_called is True
    assert (think, hypothesis) == ("reasoned about it", "the hypothesis")


def test_generate_completion_default_path_still_uses_model_generate_and_tokenize_true(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)
    monkeypatch.delenv("TWIN_SERVE_ENGINE", raising=False)

    inference_module.generate_completion([{"role": "user", "content": "hi"}])

    assert tokenizer.last_call_kwargs["tokenize"] is True
    assert model.generate_called is True


# --- (e) invoke() graceful degradation on VllmSidecarUnavailable (quick 260723-er0) ---


def test_invoke_returns_graceful_reply_on_vllm_sidecar_unavailable(monkeypatch):
    from twin.adapter_server import TwinAdapterServer

    server = TwinAdapterServer(
        base_model=None,
        tokenizer=object(),
        adapter_paths={"demo-dev": "/stub/path"},
        checkpoint=None,
        engine="vllm",
    )

    def _raise(*a, **k):
        raise vllm_engine_module.VllmSidecarUnavailable("sidecar unreachable after respawn")

    monkeypatch.setattr(inference_module, "generate_completion", _raise)

    reply = asyncio.run(server.invoke("demo-dev", [{"role": "user", "content": "hi"}]))

    assert "recovering" in reply.lower() or "try again" in reply.lower()


# --- (f) prompt-size guard left-truncates an oversized prompt (quick 260723-er0) -----


class _LenTokenizer:
    """Stub whose apply_chat_template(tokenize=False) returns a long string,
    whose encode() reports an oversized token count, and whose decode()
    returns a marker naming exactly how many ids it was asked to decode --
    lets the test assert the truncated prompt's shape without needing a
    real tokenizer's vocabulary."""

    def apply_chat_template(self, messages, **kwargs):
        return "A" * 10_000  # long rendered prompt

    def encode(self, text, **kwargs):
        return list(range(500))  # 500 "tokens" -- exceeds the small test budget below

    def decode(self, ids, **kwargs):
        return f"TRUNC:{len(ids)}"


def test_fit_prompt_to_context_left_truncates_an_oversized_prompt(monkeypatch):
    monkeypatch.setattr(inference_module, "MODEL", object())  # vllm branch only needs TOKENIZER
    monkeypatch.setattr(inference_module, "TOKENIZER", _LenTokenizer())
    monkeypatch.setenv("TWIN_SERVE_ENGINE", "vllm")
    monkeypatch.setenv("TWIN_VLLM_MAX_LEN", "100")
    monkeypatch.setenv("TWIN_VLLM_LEN_MARGIN", "20")
    recorded = _install_vllm_generate_text_stub(monkeypatch)

    inference_module.generate_completion(
        [{"role": "user", "content": "hi"}], max_new_tokens=10
    )

    # budget = 100 - 20 = 80; max_new_tokens clamped to min(10, 79) = 10;
    # allowed_prompt = 80 - 10 = 70
    assert recorded["prompt"] == "TRUNC:70"
    assert recorded["max_tokens"] == 10
