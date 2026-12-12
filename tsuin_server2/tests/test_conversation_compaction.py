"""Tests for capture/conversation_compaction.py (quick task 260724-a41).

Plain-python stubs for `token_count_fn` (whitespace word count) and
`generate_fn` (a call-recording stub returning a fixed summary string) --
no torch/transformers import anywhere in this file, matching
tests/test_think_mode.py's stub-not-real-model convention.
"""

from __future__ import annotations

from capture.conversation_compaction import compact_conversation


def _word_count(text: str) -> int:
    return len(text.split())


class _RecordingGenerateFn:
    """Records every `messages` list it is called with and returns a fixed
    summary string, so tests can assert on both the call count and the
    exact input the summarization request received."""

    def __init__(self, summary_text: str = "the folded summary"):
        self.summary_text = summary_text
        self.calls: list[list[dict]] = []

    def __call__(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        return self.summary_text


def _messages(n: int) -> list[dict]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} word " * 3}
        for i in range(n)
    ]


def test_under_budget_returns_messages_and_prior_summary_unchanged():
    gen = _RecordingGenerateFn()
    messages = _messages(4)

    out, summary = compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=10_000,
        keep_recent=2,
        prior_summary="keepme",
    )

    assert out == messages
    assert summary == "keepme"


def test_under_budget_does_not_call_generate_fn():
    gen = _RecordingGenerateFn()
    messages = _messages(4)

    compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=10_000,
        keep_recent=2,
    )

    assert len(gen.calls) == 0


def test_over_budget_folds_old_and_keeps_exactly_keep_recent_verbatim():
    gen = _RecordingGenerateFn()
    messages = _messages(6)
    keep_recent = 2

    out, _summary = compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=keep_recent,
    )

    assert out[1:] == messages[-keep_recent:]
    assert len(out) == keep_recent + 1


def test_summary_turn_is_assistant_role_and_shaped():
    gen = _RecordingGenerateFn(summary_text="a concise fold")
    messages = _messages(6)

    out, summary = compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=2,
    )

    assert out[0]["role"] == "assistant"
    assert out[0]["content"].startswith("[CONVERSATION SUMMARY]")
    assert "a concise fold" in out[0]["content"]
    assert summary == "a concise fold"


def test_incremental_prior_summary_reaches_generate_fn():
    gen = _RecordingGenerateFn()
    messages = _messages(6)
    sentinel = "SENTINEL-PRIOR-SUMMARY-TEXT"

    compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=2,
        prior_summary=sentinel,
    )

    assert len(gen.calls) == 1
    captured_input = gen.calls[0]
    joined = "\n".join((m.get("content") or "") for m in captured_input)
    assert sentinel in joined


def test_empty_messages_returns_unchanged():
    gen = _RecordingGenerateFn()

    out, summary = compact_conversation(
        [],
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=2,
        prior_summary="unused",
    )

    assert out == []
    assert summary == "unused"
    assert len(gen.calls) == 0


def test_keep_recent_greater_or_equal_len_returns_unchanged():
    gen = _RecordingGenerateFn()
    messages = _messages(3)

    out, summary = compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=5,
        prior_summary="p",
    )

    assert out == messages
    assert summary == "p"
    assert len(gen.calls) == 0


def test_over_budget_call_count_is_exactly_one():
    gen = _RecordingGenerateFn()
    messages = _messages(10)

    compact_conversation(
        messages,
        token_count_fn=_word_count,
        generate_fn=gen,
        token_budget=1,
        keep_recent=2,
    )

    assert len(gen.calls) == 1
