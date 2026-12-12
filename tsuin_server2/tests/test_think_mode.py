"""Tests for capture/inference.py's hybrid think-mode (D-04, 03-06 Task 1).

MODEL/TOKENIZER are monkeypatched with a tiny stub per the module's own
test guidance (capture/inference.py's RuntimeError message) -- no real
model load is needed to prove the *contract* (which enable_thinking /
max_new_tokens values each path requests).
"""

from __future__ import annotations

import capture.inference as inference_module
from capture.inference import (
    _split_think_and_hypothesis,
    generate_hypothesis,
    generate_training_hypothesis,
)


class _StubTokenizer:
    """Records the kwargs apply_chat_template was called with, and returns
    a trivial 1-token tensor so generate_hypothesis's slicing logic
    (outputs[0][len(inputs[0]):]) works unchanged."""

    def __init__(self):
        self.last_call_kwargs: dict = {}

    def apply_chat_template(self, messages, **kwargs):
        self.last_call_kwargs = kwargs
        return _FakeTensor([[1]])

    def decode(self, tokens, **kwargs):
        return "<think>\nreasoned about it\n</think>\n\nthe hypothesis"


class _FakeTensor(list):
    """Minimal stand-in for a torch.Tensor supporting .to(device) and the
    outputs[0][len(inputs[0]):] slicing generate_hypothesis performs."""

    def to(self, device):
        return self

    def __getitem__(self, item):
        result = super().__getitem__(item)
        return _FakeTensor(result) if isinstance(result, list) else result


class _StubModel:
    def __init__(self):
        self.last_generate_kwargs: dict = {}

    def parameters(self):
        return iter([_FakeParam()])

    def generate(self, inputs, **kwargs):
        self.last_generate_kwargs = kwargs
        # One extra "generated" token beyond the single input token.
        return _FakeTensor([[1, 2]])


class _FakeParam:
    device = "cpu"


def _install_stub(monkeypatch):
    tokenizer = _StubTokenizer()
    model = _StubModel()
    monkeypatch.setattr(inference_module, "MODEL", model)
    monkeypatch.setattr(inference_module, "TOKENIZER", tokenizer)
    return model, tokenizer


def test_training_row_path_requests_enable_thinking_true_and_larger_budget(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)

    generate_training_hypothesis("demo-dev", "diff content")

    assert tokenizer.last_call_kwargs["enable_thinking"] is True
    assert model.last_generate_kwargs["max_new_tokens"] == 1280


def test_training_row_path_honors_env_tunable_budget(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_TRAIN_THINK_TOKENS", "1536")

    generate_training_hypothesis("demo-dev", "diff content")

    assert tokenizer.last_call_kwargs["enable_thinking"] is True
    assert model.last_generate_kwargs["max_new_tokens"] == 1536


def test_live_path_defaults_to_enable_thinking_false(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)

    generate_hypothesis("demo-dev", "diff content")

    assert tokenizer.last_call_kwargs["enable_thinking"] is False
    assert model.last_generate_kwargs["max_new_tokens"] == 512


def test_live_path_toggle_can_force_enable_thinking_true(monkeypatch):
    model, tokenizer = _install_stub(monkeypatch)

    generate_hypothesis("demo-dev", "diff content", enable_thinking=True)

    assert tokenizer.last_call_kwargs["enable_thinking"] is True


def test_split_think_and_hypothesis_returns_tail_for_unterminated_think_block():
    # No closing </think> tag -- the overflow fallback (D-04's "robust
    # _split_think_and_hypothesis fallback") must surface the whole raw
    # generation as the hypothesis rather than raising or losing the text.
    unterminated = "<think>\nstill reasoning and never closes"

    think, hypothesis = _split_think_and_hypothesis(unterminated)

    assert think == ""
    assert hypothesis == unterminated.strip()


def test_split_think_and_hypothesis_splits_well_formed_block():
    generated = "<think>\nreasoning here\n</think>\n\nthe final answer"

    think, hypothesis = _split_think_and_hypothesis(generated)

    assert think == "reasoning here"
    assert hypothesis == "the final answer"


# --- TWIN_NO_REPEAT_NGRAM (serving-path degeneration fix; default OFF) -------
# The resolver is read at CALL time and applied at BOTH MODEL.generate sites
# (generate_hypothesis and generate_completion). Unset / 0 / blank / negative /
# unparseable must pass NOTHING extra, so the default call is byte-for-byte what
# it was before the knob existed.

import pytest

from capture.inference import generate_completion

_MSGS = [{"role": "user", "content": "hi"}]


def _call_hypothesis():
    generate_hypothesis("demo-dev", "diff content")


def _call_completion():
    generate_completion(_MSGS)


_SITES = [
    pytest.param(_call_hypothesis, id="site1-generate_hypothesis"),
    pytest.param(_call_completion, id="site2-generate_completion"),
]


@pytest.fixture(autouse=False)
def _reset_no_repeat_log(monkeypatch):
    monkeypatch.setattr(inference_module, "_NO_REPEAT_LOGGED", False)


@pytest.mark.parametrize("call", _SITES)
def test_no_repeat_unset_passes_no_kwarg(monkeypatch, call):
    model, _ = _install_stub(monkeypatch)
    monkeypatch.delenv("TWIN_NO_REPEAT_NGRAM", raising=False)

    call()

    assert "no_repeat_ngram_size" not in model.last_generate_kwargs


def test_no_repeat_default_generate_kwargs_are_byte_identical(monkeypatch):
    # The exact kwargs dict each site passed before the knob existed.
    model, _ = _install_stub(monkeypatch)
    monkeypatch.delenv("TWIN_NO_REPEAT_NGRAM", raising=False)

    generate_hypothesis("demo-dev", "diff content")
    assert model.last_generate_kwargs == {"max_new_tokens": 512}

    generate_completion(_MSGS)
    assert model.last_generate_kwargs == {"max_new_tokens": 512}

    generate_completion(_MSGS, greedy=True)
    assert model.last_generate_kwargs == {"max_new_tokens": 512, "do_sample": False}


@pytest.mark.parametrize("call", _SITES)
@pytest.mark.parametrize("raw", ["0", "", "  ", "-1", "abc", "6.5"])
def test_no_repeat_off_or_garbage_passes_no_kwarg_and_does_not_raise(monkeypatch, call, raw):
    model, _ = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", raw)

    call()  # must not raise

    assert "no_repeat_ngram_size" not in model.last_generate_kwargs


@pytest.mark.parametrize("call", _SITES)
def test_no_repeat_six_passes_kwarg_at_both_sites(monkeypatch, call, _reset_no_repeat_log):
    model, _ = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "6")

    call()

    assert model.last_generate_kwargs["no_repeat_ngram_size"] == 6
    assert model.last_generate_kwargs["max_new_tokens"] == 512


def test_no_repeat_coexists_with_greedy_at_site2(monkeypatch, _reset_no_repeat_log):
    model, _ = _install_stub(monkeypatch)
    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "6")

    generate_completion(_MSGS, greedy=True)
    assert model.last_generate_kwargs == {
        "max_new_tokens": 512,
        "do_sample": False,
        "no_repeat_ngram_size": 6,
    }

    generate_completion(_MSGS, greedy=False)
    assert "do_sample" not in model.last_generate_kwargs
    assert model.last_generate_kwargs["no_repeat_ngram_size"] == 6


def test_no_repeat_is_read_at_call_time(monkeypatch, _reset_no_repeat_log):
    model, _ = _install_stub(monkeypatch)

    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "4")
    generate_completion(_MSGS)
    assert model.last_generate_kwargs["no_repeat_ngram_size"] == 4

    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "0")
    generate_completion(_MSGS)
    assert "no_repeat_ngram_size" not in model.last_generate_kwargs


def test_no_repeat_logs_once_when_active_and_silent_when_off(monkeypatch, capsys, _reset_no_repeat_log):
    _install_stub(monkeypatch)

    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "0")
    generate_completion(_MSGS)
    assert "[gen]" not in capsys.readouterr().out

    monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", "6")
    generate_completion(_MSGS)
    generate_completion(_MSGS)
    generate_hypothesis("demo-dev", "diff content")
    out = capsys.readouterr().out
    assert out.count("[gen] no_repeat_ngram_size=6") == 1


def test_get_no_repeat_ngram_resolver(monkeypatch):
    from capture.config import get_no_repeat_ngram

    monkeypatch.delenv("TWIN_NO_REPEAT_NGRAM", raising=False)
    assert get_no_repeat_ngram() == 0
    for raw, want in [("6", 6), (" 6 ", 6), ("0", 0), ("", 0), ("-3", 0), ("abc", 0), ("2.5", 0)]:
        monkeypatch.setenv("TWIN_NO_REPEAT_NGRAM", raw)
        assert get_no_repeat_ngram() == want, raw
