"""Conversation-context compaction for Path A (the legacy agentic /complete
endpoint), quick task 260724-a41.

When the accumulated conversation history exceeds a token budget, older
turns are folded into ONE running summary turn instead of being
blunt-dropped by the current `conversation_buff[-MAX_HISTORY_MSGS:]` tail
window (main.py). This keeps long conversations coherent (the earliest
context survives, summarized) rather than losing it outright.

The core function, `compact_conversation`, is PURE and GPU-free: both the
tokenizer (`token_count_fn`) and the model call (`generate_fn`) are
injected, so this module never imports torch/transformers at module load
and is fully unit-testable with plain-python stubs (see
tests/test_conversation_compaction.py). `compact_with_model` is a thin
adapter that wires the real tokenizer + `capture.inference.generate_completion`
-- any heavy import it needs is deferred INSIDE the function body so this
module stays cheap/importable on the macOS/MPS dev box.

Path B (`capture.inference._fit_prompt_to_context` and friends) is
untouched by this module; it can adopt `compact_conversation` later
without any change to this file.
"""

from __future__ import annotations


def compact_conversation(
    messages: list[dict],
    *,
    token_count_fn,
    generate_fn,
    token_budget: int,
    keep_recent: int,
    prior_summary: str | None = None,
) -> tuple[list[dict], str | None]:
    """Fold older turns of `messages` into one running summary turn when the
    total is over `token_budget`, keeping the most recent `keep_recent`
    turns verbatim.

    Returns `(compacted_messages, new_summary)`. `new_summary` is the
    running summary to pass back in as `prior_summary` on the NEXT call
    (incremental compaction) -- it is `prior_summary` unchanged whenever no
    folding occurred.

    Precedence (first match wins):
      1. Empty guard: `messages` is empty -> return `(messages, prior_summary)`
         unchanged. This function NEVER returns an empty message list.
      2. keep-recent guard: `keep_recent >= len(messages)` -> return
         `(messages, prior_summary)` unchanged (cannot fold without dropping
         the recent window).
      3. Under-budget: total tokens (via `token_count_fn` on the joined
         message contents) <= `token_budget` -> return `(messages,
         prior_summary)` unchanged. `generate_fn` is NOT called.
      4. Over-budget (fold): split into `old` (the turns being folded) and
         `recent` (the last `keep_recent` turns, kept verbatim). `old` (plus
         `prior_summary`, when present) is summarized via ONE call to
         `generate_fn`, producing a single new running summary. The result
         is `([summary_turn] + recent, new_summary)`.

    Both `token_count_fn(text: str) -> int` and `generate_fn(messages:
    list[dict]) -> str` are injected so this function never touches a real
    model or tokenizer -- it is fully exercised by tests/test_
    conversation_compaction.py with plain-python stubs.

    Non-mutating: the input `messages` list and its dicts are never mutated
    -- only sliced/copied.

    The summary turn is built with `role="assistant"` (not "system"): the
    /complete custom chat template only renders user/assistant/tool turns
    inside its message loop (main.py's `custom_template`), so a mid-history
    "system" turn would be silently dropped by the template.
    """
    if not messages:
        return messages, prior_summary

    if keep_recent >= len(messages):
        return messages, prior_summary

    joined_text = "\n".join((m.get("content", "") or "") for m in messages)
    total_tokens = token_count_fn(joined_text)
    if total_tokens <= token_budget:
        return messages, prior_summary

    # Explicit split index avoids the Python negative-zero slice bug
    # (messages[-0:] returns the WHOLE list, not an empty slice).
    split = len(messages) - max(0, keep_recent)
    old = messages[:split]
    recent = messages[split:]

    summary_request = _build_summary_request(old, prior_summary)
    new_summary = generate_fn(summary_request).strip()

    summary_turn = {
        "role": "assistant",
        "content": "[CONVERSATION SUMMARY]\n" + new_summary,
    }
    return [summary_turn] + list(recent), new_summary


def _build_summary_request(old: list[dict], prior_summary: str | None) -> list[dict]:
    """Build the ChatML message list handed to `generate_fn` to produce ONE
    concise running summary of `old`, extending `prior_summary` when
    present (INCREMENTAL: the prior summary is folded in rather than
    re-summarizing from scratch on every call)."""
    rendered_old = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '') or ''}" for m in old
    )
    user_content_parts = []
    if prior_summary:
        user_content_parts.append("Prior running summary:\n" + prior_summary)
    user_content_parts.append("Conversation turns to fold in:\n" + rendered_old)
    user_content = "\n\n".join(user_content_parts)

    return [
        {
            "role": "system",
            "content": (
                "Write ONE concise running summary of the conversation so "
                "far, preserving key facts, decisions, and context needed "
                "to continue the conversation naturally. If a prior "
                "summary is given, extend/update it rather than starting "
                "over."
            ),
        },
        {"role": "user", "content": user_content},
    ]


def default_token_count_fn(tokenizer):
    """Return a `token_count_fn(text) -> int` closure over `tokenizer`
    (a real HF tokenizer, e.g. main.py's `tokenizer` global)."""
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def default_generate_fn(generate_completion_fn, summary_tokens: int):
    """Return a `generate_fn(messages) -> str` closure over
    `generate_completion_fn` (matching capture.inference.generate_completion's
    `(messages, max_new_tokens, ...) -> str` shape), bounding the
    summarization call to `summary_tokens` new tokens."""
    return lambda msgs: generate_completion_fn(msgs, max_new_tokens=summary_tokens)


def compact_with_model(
    messages: list[dict],
    tokenizer,
    generate_completion_fn=None,
    *,
    token_budget: int,
    keep_recent: int,
    summary_tokens: int,
    prior_summary: str | None = None,
) -> tuple[list[dict], str | None]:
    """Thin adapter wiring the real tokenizer + a real completion function
    into `compact_conversation`.

    When `generate_completion_fn` is None, `capture.inference.generate_completion`
    is imported and used as the default -- the import is DEFERRED inside
    this function body (not at module load) so `capture.conversation_compaction`
    stays importable without pulling in torch/transformers on the macOS/MPS
    dev box.
    """
    if generate_completion_fn is None:
        from capture.inference import generate_completion as generate_completion_fn

    token_count_fn = default_token_count_fn(tokenizer)
    generate_fn = default_generate_fn(generate_completion_fn, summary_tokens)

    return compact_conversation(
        messages,
        token_count_fn=token_count_fn,
        generate_fn=generate_fn,
        token_budget=token_budget,
        keep_recent=keep_recent,
        prior_summary=prior_summary,
    )
