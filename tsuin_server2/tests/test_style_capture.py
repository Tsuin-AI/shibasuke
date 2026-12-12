"""Style capture + style pre-training dataset tests.

The load-bearing property here is the PRIVACY DEFAULT: style capture records
messages the developer never addressed to the twin, so it must stay OFF unless
TWIN_STYLE_CAPTURE is explicitly enabled.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capture import style_capture  # noqa: E402
from capture.config import get_style_capture_enabled  # noqa: E402
from training.dataset_builder import build_style_dataset  # noqa: E402


class _FakeStore:
    def __init__(self):
        self.style_rows = []

    def append_style_row(self, dev_id, row):
        self.style_rows.append((dev_id, row))


@pytest.fixture
def fake_store(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(style_capture, "get_store", lambda: store)
    return store


# --- privacy switch ---------------------------------------------------------
def test_style_capture_is_off_by_default(monkeypatch):
    monkeypatch.delenv("TWIN_STYLE_CAPTURE", raising=False)
    assert get_style_capture_enabled() is False


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", "On"])
def test_style_capture_enabled_for_truthy_values(monkeypatch, raw):
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", raw)
    assert get_style_capture_enabled() is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", "", "  ", "maybe", "2"])
def test_style_capture_fails_safe_for_non_truthy_values(monkeypatch, raw):
    # A typo must never silently widen data collection (mirrors get_training_provider).
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", raw)
    assert get_style_capture_enabled() is False


def test_capture_writes_nothing_when_switch_off(monkeypatch, fake_store):
    monkeypatch.delenv("TWIN_STYLE_CAPTURE", raising=False)
    assert style_capture.capture_style_message("demo-dev", "a real sentence here") is False
    assert fake_store.style_rows == []


# --- capture behavior -------------------------------------------------------
def test_capture_writes_a_style_row_when_enabled(monkeypatch, fake_store):
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", "1")
    ok = style_capture.capture_style_message(
        "demo-dev", "  I rewrote the retry logic because it double-wrote.  ", "msg-1", "chan-9")
    assert ok is True
    assert len(fake_store.style_rows) == 1
    dev_id, row = fake_store.style_rows[0]
    assert dev_id == "demo-dev"
    assert row["text"] == "I rewrote the retry logic because it double-wrote."  # stripped
    assert row["kind"] == "style"
    assert row["source"] == "discord"
    assert row["source_ref"] == "msg-1"
    assert row["channel_ref"] == "chan-9"
    assert row["dev_id"] == "demo-dev"
    assert row["row_id"] and row["timestamp"]
    # A style row is RAW TEXT — never the 4-turn ChatML shape (it must not be
    # mistakable for a training row that DPO/RL would consume).
    assert "messages" not in row


def test_slash_commands_are_not_style(monkeypatch, fake_store):
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", "1")
    assert style_capture.capture_style_message("demo-dev", "/train now please") is False
    assert fake_store.style_rows == []


@pytest.mark.parametrize("text", ["", "   ", "ok", "yep!"])
def test_too_short_is_not_style(monkeypatch, fake_store, text):
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", "1")
    assert style_capture.capture_style_message("demo-dev", text) is False
    assert fake_store.style_rows == []


def test_oversized_paste_is_not_style(monkeypatch, fake_store):
    # A log dump is not the developer's voice and would dominate the LM loss.
    monkeypatch.setenv("TWIN_STYLE_CAPTURE", "1")
    assert style_capture.capture_style_message("demo-dev", "x" * 5000) is False
    assert fake_store.style_rows == []


# --- dataset builder --------------------------------------------------------
def test_build_style_dataset_yields_plain_text_field():
    rows = [
        {"text": "first sentence"},
        {"text": "  second sentence  "},
        {"text": ""},          # skipped
        {"no_text": "x"},      # skipped
    ]
    items = list(build_style_dataset(rows))
    assert items == [{"text": "first sentence"}, {"text": "second sentence"}]


def test_build_style_dataset_empty_is_empty():
    assert list(build_style_dataset([])) == []


# --- per-run sampling (bounded cost as the corpus grows) --------------------
def _sample(style_rows, sample_n, version):
    """Mirror of _style_pretrain_stage's sampling policy (the trainer itself
    needs a GPU/model, so the policy is exercised directly here)."""
    import random as _random
    if sample_n > 0 and len(style_rows) > sample_n:
        return _random.Random(version).sample(style_rows, sample_n)
    return style_rows


def test_sampling_is_reproducible_within_a_version():
    rows = [{"text": f"s{i}"} for i in range(100)]
    assert _sample(rows, 10, version=3) == _sample(rows, 10, version=3)


def test_sampling_draws_a_different_slice_per_version():
    # Each run rebuilds the LoRA from base, so a run only learns the slice it
    # saw; different versions must draw different slices or every run would
    # train on an identical subset forever.
    rows = [{"text": f"s{i}"} for i in range(100)]
    assert _sample(rows, 10, version=1) != _sample(rows, 10, version=2)


def test_sampling_respects_the_cap_and_returns_real_rows():
    rows = [{"text": f"s{i}"} for i in range(100)]
    got = _sample(rows, 10, version=1)
    assert len(got) == 10
    assert all(r in rows for r in got)
    assert len({r["text"] for r in got}) == 10  # no duplicates


def test_sampling_disabled_by_default_uses_whole_corpus():
    rows = [{"text": f"s{i}"} for i in range(100)]
    assert _sample(rows, 0, version=1) == rows


def test_sampling_noop_when_corpus_smaller_than_cap():
    rows = [{"text": f"s{i}"} for i in range(5)]
    assert _sample(rows, 50, version=1) == rows


# --- cloze (MLM-as-completion, causal-safe) ---------------------------------
import random as _r  # noqa: E402

from training.dataset_builder import build_cloze_text  # noqa: E402


def test_cloze_puts_right_context_in_the_prompt_and_answer_last():
    # The whole reason this works on a causal decoder: the right-hand context
    # sits in the PROMPT, left of the answer token.
    out = build_cloze_text("I hardened the retry logic against duplicate writes", _r.Random(0))
    assert out is not None
    prompt, _, answer = out.partition("Fill in the blank. Answer: ")
    assert "_____" in prompt
    assert answer and answer in "I hardened the retry logic against duplicate writes"
    # the blank is filled by a word that really came out of the sentence
    assert prompt.split("_____")[1].strip()  # there IS right-context after the blank


def test_cloze_masks_a_content_word_not_a_function_word():
    rng = _r.Random(1)
    for _ in range(25):
        out = build_cloze_text("I hardened the retry logic against duplicate writes", rng)
        answer = out.split("Fill in the blank. Answer: ")[1]
        assert answer.lower() not in {"the", "i", "against"}  # function words never masked


def test_cloze_skips_too_short_sentences():
    assert build_cloze_text("nope too short", _r.Random(0)) is None


def test_cloze_skips_sentences_with_no_content_word():
    assert build_cloze_text("it is the one that we do to it so", _r.Random(0)) is None


def test_cloze_ratio_zero_yields_only_plain_rows():
    rows = [{"text": "I hardened the retry logic against duplicate writes"}] * 5
    items = list(build_style_dataset(rows, cloze_ratio=0.0, seed=1))
    assert len(items) == 5
    assert all("Fill in the blank" not in i["text"] for i in items)


def test_cloze_augments_rather_than_replaces_plain_rows():
    # Style is the MARGINAL P(text); cloze is an extra conditional task layered on
    # top — the plain rows must survive intact.
    rows = [{"text": "I hardened the retry logic against duplicate writes"}] * 20
    items = list(build_style_dataset(rows, cloze_ratio=1.0, seed=1))
    plain = [i for i in items if "Fill in the blank" not in i["text"]]
    cloze = [i for i in items if "Fill in the blank" in i["text"]]
    assert len(plain) == 20          # every plain row still present
    assert len(cloze) > 0            # plus augmented cloze variants
    assert len(items) == len(plain) + len(cloze)


def test_style_dataset_is_reproducible_for_a_given_seed():
    rows = [{"text": "I hardened the retry logic against duplicate writes"}] * 10
    a = list(build_style_dataset(rows, cloze_ratio=0.5, seed=7))
    b = list(build_style_dataset(rows, cloze_ratio=0.5, seed=7))
    assert a == b
