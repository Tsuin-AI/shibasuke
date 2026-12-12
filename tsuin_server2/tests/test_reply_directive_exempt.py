"""Quick task 261031-p3d: a developer-dictated `Reply w/ "<text>"` correction is
authoritative and must be exempt from the question/instruction target
heuristics (prune_rows + the /list-rs `_marker`), plus coverage for the
ported 261031-ob9 parse/normalize helpers.
"""

from __future__ import annotations

import copy

import pytest

from capture import row_review
from capture.chatml import (
    assert_row_shape,
    build_conversation_training_row,
    parse_reply_directive,
)
from training import dataset_builder as DB

QUESTION_TARGET = "How can I help you today?"


def _row(target: str, directive: str | None = None) -> dict:
    row = build_conversation_training_row(
        dev_id="dev1",
        dev_name="Jamy",
        question="hello there",
        twin_think="",
        twin_answer="Hi, what are you working on this afternoon?.",
        developer_feedback=target,
    )
    # Force the exact target text; the helper may already have unwrapped a directive.
    row["messages"][3]["content"] = target
    row["feedback"]["free_text"] = target
    if directive is not None:
        row["feedback"]["reply_directive"] = directive
    return row


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('Reply w/ "How can I help?"', "How can I help?"),
        ("reply w/ 'hi there'", "hi there"),
        ("REPLY WITH: Sure thing", "Sure thing"),
        ("  Reply w/ “smart quotes”  ", "smart quotes"),
        ("Reply w/ unquoted text", "unquoted text"),
    ],
)
def test_parse_reply_directive_positive(raw, expected):
    assert parse_reply_directive(raw) == expected


@pytest.mark.parametrize("raw", ["just a normal correction", "I will reply w/ nothing special later", "", "Reply w/", 'Reply w/ ""', None, 42])
def test_parse_reply_directive_none(raw):
    assert parse_reply_directive(raw) is None


# ------------------------------------------------- conversation row build


def test_build_conversation_row_unwraps_directive_and_keeps_provenance():
    raw = 'Reply w/ "How can I help you today?"'
    row = build_conversation_training_row("d", "Jamy", "q?", "", "ans.", raw)
    assert row["messages"][3]["content"] == "How can I help you today?"
    assert row["feedback"]["free_text"] == "How can I help you today?"
    assert row["feedback"]["reply_directive"] == raw
    assert_row_shape(row)


def test_build_conversation_row_non_directive_unchanged():
    row = build_conversation_training_row("d", "Jamy", "q?", "", "ans.", "plain correction")
    assert row["messages"][3]["content"] == "plain correction"
    assert "reply_directive" not in row["feedback"]


# -------------------------------------------------------------- normalize


def test_normalize_reply_directive_row_idempotent_and_non_mutating():
    raw = 'Reply w/ "Use the cache."'
    row = _row(raw)
    snapshot = copy.deepcopy(row)
    out = DB.normalize_reply_directive_row(row)
    assert row == snapshot  # non-mutating
    assert out is not row
    assert out["messages"][3]["content"] == "Use the cache."
    assert out["feedback"]["free_text"] == "Use the cache."
    assert out["feedback"]["reply_directive"] == raw
    again = DB.normalize_reply_directive_row(out)
    assert again == out  # idempotent
    plain = _row("plain")
    assert DB.normalize_reply_directive_row(plain) is plain


# ---------------------------------------------------------- is_dictated_row


def test_is_dictated_row():
    assert DB.is_dictated_row(_row("x.", directive='Reply w/ "x."')) is True
    assert DB.is_dictated_row(_row("x.")) is False
    row = _row("x.")
    row["feedback"]["reply_directive"] = ""
    assert DB.is_dictated_row(row) is False
    assert DB.is_dictated_row({}) is False
    assert DB.is_dictated_row({"feedback": None}) is False
    assert DB.is_dictated_row({"feedback": "str"}) is False
    assert DB.is_dictated_row(None) is False


# ------------------------------------------------------------- prune_rows


def test_prune_rows_keeps_dictated_question_target_and_drops_plain_one():
    assert DB.classify_target_reason(QUESTION_TARGET) == "question"  # premise
    dictated = _row(QUESTION_TARGET, directive=f'Reply w/ "{QUESTION_TARGET}"')
    plain = _row(QUESTION_TARGET)
    plain["row_id"] = "plain-row"
    dictated["row_id"] = "dictated-row"
    # Distinct commit_sha so the dedup pass can never conflate them.
    dictated["commit_sha"] = "ref-d"
    plain["commit_sha"] = "ref-p"
    # Padding rows keep the conservative floor from restoring the dropped one.
    pad = []
    for i in range(12):
        r = _row(f"Use the retry wrapper around call number {i}.")
        r["commit_sha"] = f"pad-{i}"
        pad.append(r)

    kept, dropped = DB.prune_rows([dictated, plain] + pad)
    kept_ids = [r["row_id"] for r in kept]
    assert "dictated-row" in kept_ids
    dropped_map = {r["row_id"]: reason for r, reason in dropped}
    assert "dictated-row" not in dropped_map
    assert dropped_map.get("plain-row") == "question"


# ----------------------------------------------------------------- _marker


def test_marker_ok_for_dictated_and_warn_question_for_plain():
    dictated = _row(QUESTION_TARGET, directive=f'Reply w/ "{QUESTION_TARGET}"')
    plain = _row(QUESTION_TARGET)
    assert row_review._marker(dictated) == "ok"
    assert row_review._marker(plain) == "warn question"


def test_marker_pruned_beats_dictated():
    dictated = _row(QUESTION_TARGET, directive=f'Reply w/ "{QUESTION_TARGET}"')
    dictated["skipped"] = True
    assert row_review._marker(dictated) == "pruned"
