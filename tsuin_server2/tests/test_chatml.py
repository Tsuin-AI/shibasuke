"""Tests for capture/chatml.py — the exact ChatML training-row contract (D-07, Pitfall 5)."""

import pytest

from capture.chatml import (
    build_training_row,
    build_conversation_training_row,
    build_hypothesis_prompt,
    ROLES,
    assert_row_shape,
)


def _build_row(**overrides):
    kwargs = dict(
        dev_id="d@e",
        dev_name="Dev",
        repo="repo",
        commit_sha="abc",
        diff_or_summary="DIFF",
        twin_think="thought",
        twin_hypothesis="my guess",
        developer_feedback="I refactored auth",
        structured_fields={"why": "clarity"},
        diff_depth="truncated",
    )
    kwargs.update(overrides)
    return build_training_row(**kwargs)


def test_messages_roles_are_exactly_system_tool_twin_user_in_order():
    row = _build_row()
    assert len(row["messages"]) == 4
    assert [m["role"] for m in row["messages"]] == list(ROLES)
    assert list(ROLES) == ["system", "tool", "twin", "user"]


def test_tool_turn_carries_code_committed_and_code_block():
    row = _build_row()
    tool_content = row["messages"][1]["content"]
    assert tool_content.startswith("code committed")
    assert "<code>" in tool_content and "</code>" in tool_content
    assert "DIFF" in tool_content


def test_twin_turn_has_think_block_then_hypothesis():
    row = _build_row()
    twin_content = row["messages"][2]["content"]
    assert "<think>" in twin_content and "</think>" in twin_content
    assert "my guess" in twin_content
    # hypothesis must appear after the closing </think>
    assert twin_content.index("</think>") < twin_content.index("my guess")


def test_row_metadata_and_feedback_merge():
    row = _build_row()
    assert row["dev_id"] == "d@e"
    assert row["repo"] == "repo"
    assert row["commit_sha"] == "abc"
    assert row["diff_depth"] == "truncated"
    assert row["provenance"] == "elicited"
    assert "row_id" in row and row["row_id"]
    assert "timestamp" in row and row["timestamp"]
    assert row["feedback"]["free_text"] == "I refactored auth"
    assert row["feedback"]["why"] == "clarity"
    assert row["skipped"] is False
    assert row["skip_count"] == 0


def test_build_hypothesis_prompt_returns_system_and_tool_only():
    prompt = build_hypothesis_prompt("Dev", "DIFF")
    assert len(prompt) == 2
    assert [m["role"] for m in prompt] == ["system", "tool"]
    assert "Dev" in prompt[0]["content"]
    assert "DIFF" in prompt[1]["content"]


def test_assert_row_shape_passes_for_well_formed_row_and_fails_otherwise():
    row = _build_row()
    assert_row_shape(row)  # should not raise

    bad_row = dict(row)
    bad_row["messages"] = row["messages"][:3]  # missing 'user' turn
    with pytest.raises(AssertionError):
        assert_row_shape(bad_row)


# --- conversation-sourced rows (Discord Personal Feedback, CAP-04) ----------------

def _conv_row(**overrides):
    kwargs = dict(
        dev_id="demo-dev",
        dev_name="demo-dev",
        question="why did you refactor the auth flow?",
        twin_think="",
        twin_answer="You moved token validation into middleware for cleanliness.",
        developer_feedback="No — it was to fix the refresh-token race, not cleanliness.",
        source_ref="555",
    )
    kwargs.update(overrides)
    return build_conversation_training_row(**kwargs)


def test_conversation_row_has_the_same_4_turn_roles_as_a_commit_row():
    row = _conv_row()
    assert [m["role"] for m in row["messages"]] == list(ROLES)


def test_conversation_row_tool_turn_frames_the_question_not_a_diff():
    row = _conv_row()
    tool = row["messages"][1]["content"]
    assert tool.startswith("question asked")
    assert "<question>" in tool and "</question>" in tool
    assert "why did you refactor the auth flow?" in tool
    # never the commit framing
    assert "code committed" not in tool and "<code>" not in tool


def test_conversation_row_twin_turn_is_the_answer_and_user_turn_is_the_correction():
    row = _conv_row()
    assert "<think>" in row["messages"][2]["content"] and "</think>" in row["messages"][2]["content"]
    assert "middleware for cleanliness" in row["messages"][2]["content"]  # what the twin said (rejected)
    assert row["messages"][3]["content"] == "No — it was to fix the refresh-token race, not cleanliness."


def test_conversation_row_feedback_and_source_metadata():
    row = _conv_row()
    assert row["feedback"]["free_text"] == "No — it was to fix the refresh-token race, not cleanliness."
    assert row["source"] == "discord"
    assert row["provenance"] == "elicited"
    assert row["commit_sha"] == "555"  # traceability handle


def test_assert_row_shape_accepts_a_conversation_row():
    assert_row_shape(_conv_row())  # must not raise


def test_assert_row_shape_still_accepts_a_commit_row():
    assert_row_shape(_build_row())  # the generalization must not regress commits


def test_assert_row_shape_rejects_a_tool_turn_that_is_neither_event():
    bad = _conv_row()
    bad["messages"][1]["content"] = "just some text with no event framing"
    with pytest.raises(AssertionError):
        assert_row_shape(bad)
