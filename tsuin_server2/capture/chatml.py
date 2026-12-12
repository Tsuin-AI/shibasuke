"""The exact ChatML training-row contract (D-07 / CAP-04).

This shape is NOT a green-field design decision — it is the literal
contract already hand-written into the vendored RLPF training script
(`training_smollm_3b_cuda_..._rlpf_only.py`, lines 183-208/363-400) and
cross-checked against `tsuin_server2/chat_template01.jinja`'s live
`<|im_start|>{role}` framing. Roles are exactly `system`/`tool`/`twin`/
`user`, in that order (01-RESEARCH.md Pitfall 5 — a shape mismatch here is
invisible until Phase 3's training script tries to consume the data).

The diff/commit content is confined to the `tool` turn, inside a `<code>`
region — never concatenated into the `system` turn. This is the
prompt-injection boundary the diff must respect (01-RESEARCH.md Security
Domain: "Prompt injection via commit diff/message content").
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

ROLES = ("system", "tool", "twin", "user")

# `Reply w/ "<text>"` / `Reply with <text>` directive prefix. Anchored, with a
# single bounded alternation and one trailing greedy capture (no nested
# quantifiers) so it is linear-time / ReDoS-safe.
_REPLY_DIRECTIVE_RE = re.compile(r"^\s*reply\s+w(?:/|ith)\s*:?\s*(.*)$", re.IGNORECASE | re.DOTALL)

# Recognised (open, close) quote pairs stripped as ONE layer from a directive.
_QUOTE_PAIRS = {
    ("\"", "\""),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
}


def parse_reply_directive(text: str) -> str | None:
    """Parse a `Reply w/ "<text>"` dictated-answer directive.

    A developer correction of the form `Reply w/ "<text>"` (quotes optional;
    also `Reply with <text>`, optional colon after the prefix, case-insensitive,
    surrounding whitespace tolerated) means "the right answer is <text>".

    Args:
        text: The raw correction string.

    Returns:
        The unwrapped dictated text (one layer of matching straight/smart
        quotes stripped), or None if `text` is not a directive or the
        remainder is empty.
    """
    if not isinstance(text, str):
        return None
    m = _REPLY_DIRECTIVE_RE.match(text)
    if not m:
        return None
    rest = m.group(1).strip()
    if len(rest) >= 2 and (rest[0], rest[-1]) in _QUOTE_PAIRS:
        rest = rest[1:-1]
    rest = rest.strip()
    return rest or None


def build_hypothesis_prompt(dev_name: str, diff_or_summary: str) -> list[dict]:
    """Return the system+tool pair fed to the model to produce the twin turn.

    Only two messages — the model generates the twin's turn itself;
    `generate_hypothesis` (capture/inference.py) is the caller that runs
    this prompt through the loaded model.
    """
    return [
        {"role": "system", "content": f"You are an AI Twin of the user. The user is {dev_name}."},
        {"role": "tool", "content": f"code committed\n<code>\n{diff_or_summary}\n</code>"},
    ]


def build_training_row(
    dev_id: str,
    dev_name: str,
    repo: str,
    commit_sha: str,
    diff_or_summary: str,
    twin_think: str,
    twin_hypothesis: str,
    developer_feedback: str,
    structured_fields: dict | None,
    diff_depth: str,
    skipped: bool = False,
    skip_count: int = 0,
) -> dict:
    """Build one ChatML training row matching the vendored RLPF script's shape exactly.

    structured_fields: optional {"intent":..., "why":..., "alternatives":...,
    "gotchas":...} per D-04/D-05 — merged into `feedback` alongside the
    developer's free_text.
    """
    messages = [
        {"role": "system", "content": f"You are an AI Twin of the user. The user is {dev_name}."},
        {"role": "tool", "content": f"code committed\n<code>\n{diff_or_summary}\n</code>"},
        {"role": "twin", "content": f"<think>\n{twin_think}\n</think>\n\n{twin_hypothesis}"},
        {"role": "user", "content": developer_feedback},
    ]
    return {
        "row_id": str(uuid.uuid4()),
        "dev_id": dev_id,
        "repo": repo,
        "commit_sha": commit_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "diff_depth": diff_depth,
        "messages": messages,
        "feedback": {
            "free_text": developer_feedback,
            **(structured_fields or {}),
        },
        "provenance": "elicited",  # vs "inferred" — confirmed-by-developer, not raw inference
        "skipped": skipped,
        "skip_count": skip_count,
    }


def build_conversation_training_row(
    dev_id: str,
    dev_name: str,
    question: str,
    twin_think: str,
    twin_answer: str,
    developer_feedback: str,
    structured_fields: dict | None = None,
    source_ref: str = "",
) -> dict:
    """Build one ChatML training row from a live conversation turn the
    developer corrected (Discord today) — the SECOND Personal-Feedback source
    alongside commits (CAP-04). Same 4-turn shape the trainer consumes; the
    `tool` turn frames the developer's QUESTION (not a commit diff), inside a
    `<question>` region that is the same untrusted-content boundary the
    `<code>` region enforces for commits:

      system : "You are an AI Twin of the user. The user is {dev_name}."
      tool   : "question asked\\n<question>\\n{question}\\n</question>"
      twin   : "<think>\\n{twin_think}\\n</think>\\n\\n{twin_answer}"   (what the twin said)
      user   : {developer_feedback}                                    (the correction)

    So DPO/BC see the twin's own answer as the rejected/hypothesis turn and the
    developer's correction as the chosen/feedback turn — exactly the commit
    path's structure, sourced from a conversation instead of a diff. `twin_think`
    may be empty (the harness does not currently expose the twin's reasoning);
    the DPO builder's think-symmetry default already tolerates an empty block.

    `source_ref` is a traceability handle (e.g. the Discord message id the
    correction replied to), stored in the row's `commit_sha` slot so the row
    schema stays uniform with commit rows.
    """
    # `Reply w/ "X"` is a dictated answer: train on X, keep the raw string as
    # provenance. Non-directive feedback is left byte-for-byte unchanged.
    directive = parse_reply_directive(developer_feedback)
    effective_feedback = developer_feedback if directive is None else directive
    messages = [
        {"role": "system", "content": f"You are an AI Twin of the user. The user is {dev_name}."},
        {"role": "tool", "content": f"question asked\n<question>\n{question}\n</question>"},
        {"role": "twin", "content": f"<think>\n{twin_think}\n</think>\n\n{twin_answer}"},
        {"role": "user", "content": effective_feedback},
    ]
    feedback = {"free_text": effective_feedback}
    if directive is not None:
        feedback["reply_directive"] = developer_feedback
    feedback.update(structured_fields or {})
    return {
        "row_id": str(uuid.uuid4()),
        "dev_id": dev_id,
        "repo": "discord",
        "commit_sha": source_ref,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "diff_depth": "conversation",
        "messages": messages,
        "feedback": feedback,
        "provenance": "elicited",  # confirmed-by-developer, not raw inference
        "source": "discord",  # distinguishes conversation feedback from commit feedback
        "skipped": False,
        "skip_count": 0,
    }


def assert_row_shape(row: dict) -> None:
    """Conformance check a written/loaded row must pass (Pitfall 5 guard).

    Called by the feedback append paths before writing, so a shape drift is
    caught immediately rather than discovered in Phase 3. Accepts BOTH event
    kinds: a commit row (tool turn = 'code committed' + <code>) and a
    conversation row (tool turn = 'question asked' + <question>).
    """
    messages = row.get("messages")
    assert isinstance(messages, list), "row['messages'] must be a list"
    assert len(messages) == 4, f"row['messages'] must have exactly 4 turns, got {len(messages)}"
    roles = tuple(m.get("role") for m in messages)
    assert roles == ROLES, f"row['messages'] roles must be {ROLES}, got {roles}"
    tool_content = messages[1]["content"]
    is_commit = (
        tool_content.startswith("code committed")
        and "<code>" in tool_content
        and "</code>" in tool_content
    )
    is_question = (
        tool_content.startswith("question asked")
        and "<question>" in tool_content
        and "</question>" in tool_content
    )
    assert is_commit or is_question, (
        "tool turn must be a 'code committed'/<code> (commit) or "
        "'question asked'/<question> (conversation) event"
    )
    assert "<think>" in messages[2]["content"] and "</think>" in messages[2]["content"], (
        "twin turn must contain a <think>...</think> block"
    )
