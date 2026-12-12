"""Tests for capture/raw_event.py — the model-agnostic raw-event envelope
and the raw-purity structural guard (BETA-03).

Task 1: pure, offline, no store, no model, injected values only (mirrors
tests/test_inquiry_state.py's style). Task 2 (below the marker) extends this
file with a real FsCorpusStore-over-tmp_path section covering
append_raw_event/list_raw_events and the retention-scope accessors.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from capture import raw_event
from storage.fs_corpus_store import FsCorpusStore

_RAW_EVENT_PATH = Path(__file__).resolve().parent.parent / "capture" / "raw_event.py"


def _well_formed_commit_event() -> dict:
    payload = {
        "sha": "abc123def456",
        "repo": "demo-repo",
        "subject": "Make Location immutable",
        "diff": "diff --git a/src/Location.java b/src/Location.java\n"
        "@@ -1,5 +1,5 @@\n"
        "-class Location {\n"
        "+final class Location {\n",
        "changed_files": ["src/Location.java"],
    }
    return raw_event.build_raw_event(
        "demo-dev",
        "commit_observed",
        "git_commit",
        payload,
        event_id=raw_event.deterministic_event_id("commit_observed", "abc123def456"),
        ts="2026-08-11T12:00:00+00:00",
    )


# --- build_raw_event -----------------------------------------------------------


def test_build_raw_event_has_exact_keys_in_order():
    event = _well_formed_commit_event()
    assert list(event.keys()) == [
        "schema_version",
        "event_id",
        "dev_id",
        "event_kind",
        "ts",
        "source",
        "payload",
    ]
    assert event["schema_version"] == 1


def test_build_raw_event_requires_event_id_and_ts_as_kwargs():
    with pytest.raises(TypeError):
        raw_event.build_raw_event("demo-dev", "commit_observed", "git_commit", {})


# --- deterministic_event_id -----------------------------------------------------


def test_deterministic_event_id_is_stable_across_calls():
    first = raw_event.deterministic_event_id("commit_observed", "abc123")
    second = raw_event.deterministic_event_id("commit_observed", "abc123")
    assert first == second


def test_deterministic_event_id_differs_by_event_kind():
    a = raw_event.deterministic_event_id("commit_observed", "abc123")
    b = raw_event.deterministic_event_id("hypothesis_generated", "abc123")
    assert a != b


# --- assert_raw_event_shape: accepts well-formed events -------------------------


def test_assert_raw_event_shape_accepts_well_formed_commit_event():
    raw_event.assert_raw_event_shape(_well_formed_commit_event())  # must not raise


# --- assert_raw_event_shape: rejects ChatML structure ---------------------------


def test_assert_raw_event_shape_rejects_messages_key():
    event = _well_formed_commit_event()
    event["payload"]["messages"] = [{"content": "hi"}]
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_nested_role_key():
    event = _well_formed_commit_event()
    event["payload"]["turns"] = [{"role": "system", "content": "hi"}]
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_role_key_nested_inside_list_inside_dict():
    event = _well_formed_commit_event()
    event["payload"]["wrapper"] = {"turns": [{"nested": [{"role": "user"}]}]}
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


# --- assert_raw_event_shape: rejects ChatML scaffolding in NON-CONTENT fields ----
# quick-260811-nqg re-scoped the substring scan to skip `_VERBATIM_CONTENT_FIELDS`
# subtrees only. Every test in this section probes a NON-content field (`note`,
# `wrapper`, `repo`, `sha`, `topic_key`, `changed_files`), so the scan must still
# fire on all of them -- this is the actual leak surface the guard protects.


@pytest.mark.parametrize(
    "scaffold_text",
    [
        "<think>\nsome reasoning\n</think>",
        "code committed\n<code>\ndiff\n</code>",
        "question asked\n<question>\nwhy?\n</question>",
        "<|im_start|>system\nYou are a twin<|im_end|>",
    ],
)
def test_assert_raw_event_shape_rejects_chatml_scaffolding_substrings_in_non_content_fields(scaffold_text):
    event = _well_formed_commit_event()
    event["payload"]["note"] = scaffold_text
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_scaffolding_nested_deep_in_non_content_field():
    event = _well_formed_commit_event()
    event["payload"]["wrapper"] = {"list": [{"deep": "<think>leak</think>"}]}
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_scaffolding_in_repo_field():
    event = _well_formed_commit_event()
    event["payload"]["repo"] = "demo-repo <think>"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_scaffolding_in_sha_field():
    event = _well_formed_commit_event()
    event["payload"]["sha"] = "abc<think>123"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_scaffolding_in_topic_key_field():
    event = _well_formed_commit_event()
    event["payload"]["topic_key"] = "location-<think>-immutability"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_scaffolding_inside_changed_files_list_element():
    # Also proves the substring walk still descends into lists.
    event = _well_formed_commit_event()
    event["payload"]["changed_files"] = ["src/Location.java", "src/<think>Leak.java"]
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_messages_key_nested_inside_structured_fields():
    # Content-field subtree exemption applies to the SUBSTRING scan only --
    # the key scan (_walk_for_forbidden_keys) has no exemption and must still
    # catch ChatML structure hidden inside a verbatim-content subtree.
    event = _well_formed_commit_event()
    event["payload"]["structured_fields"] = {"messages": []}
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_role_key_nested_inside_list_inside_dict_inside_structured_fields():
    event = _well_formed_commit_event()
    event["payload"]["structured_fields"] = {"turns": [{"nested": [{"role": "user"}]}]}
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


# --- assert_raw_event_shape: accepts ChatML scaffolding in CONTENT fields --------
# The fix under test (quick-260811-nqg): a developer's own verbatim words are
# never rejected for containing characters that look like ChatML scaffolding.


def _well_formed_developer_answered_event(answer_text: str = "the reasoning behind it") -> dict:
    """Shaped like capture/inquiry.py's developer_answered payload -- the
    developer's verbatim Discord DM reply."""
    payload = {
        "qid": "q-1",
        "answer_text": answer_text,
        "sha": "abc123def456",
        "topic_key": "location-immutability",
    }
    return raw_event.build_raw_event(
        "demo-dev",
        "developer_answered",
        "discord_dm",
        payload,
        event_id=raw_event.deterministic_event_id("developer_answered", "q-1"),
        ts="2026-08-11T12:10:00+00:00",
    )


def _well_formed_feedback_given_event(free_text: str = "that's right", structured_fields=None) -> dict:
    """Shaped like routers/feedback.py's feedback_given payload."""
    payload = {
        "hypothesis_id": "h-1",
        "sha": "abc123def456",
        "free_text": free_text,
        "structured_fields": structured_fields if structured_fields is not None else {},
        "row_id": "r-1",
    }
    return raw_event.build_raw_event(
        "demo-dev",
        "feedback_given",
        "web_elicit",
        payload,
        event_id=raw_event.deterministic_event_id("feedback_given", "r-1"),
        ts="2026-08-11T12:15:00+00:00",
    )


def test_assert_raw_event_shape_accepts_scaffolding_in_commit_message():
    event = _well_formed_commit_event()
    event["payload"]["message"] = "fix: stop emitting <think> twice"
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_scaffolding_in_commit_subject():
    event = _well_formed_commit_event()
    event["payload"]["subject"] = "fix: stop emitting <think> twice"
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_chat_template_turn_marker_in_diff():
    event = _well_formed_commit_event()
    event["payload"]["diff"] = "diff --git a/x b/x\n+<|im_start|>system\n"
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_diff_line_assigning_think_tag_to_prompt_string():
    # The problem statement's literal case: a diff line that assigns a
    # think-region tag to a prompt string, in the developer's own source.
    event = _well_formed_commit_event()
    event["payload"]["diff"] = 'diff --git a/x b/x\n+ prompt += "<think>"\n'
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_code_close_tag_in_developer_answer_text():
    event = _well_formed_developer_answered_event(answer_text="see </code> below for the fix")
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_question_tag_in_feedback_free_text():
    event = _well_formed_feedback_given_event(free_text="I used <question> tags in the elicitation prompt")
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_assert_raw_event_shape_accepts_think_tag_inside_structured_fields_value():
    # Subtree exemption: structured_fields is a dict of the developer's typed
    # prose, so a scaffolding tag inside one of ITS values must also be exempt,
    # not just a scaffolding tag directly assigned to the structured_fields key.
    event = _well_formed_feedback_given_event(
        structured_fields={
            "intent": "wanted immutability",
            "why": "avoid <think> leaking mutable state across calls",
            "alternatives": "defensive copies",
            "gotchas": "none",
        }
    )
    raw_event.assert_raw_event_shape(event)  # must not raise


@pytest.mark.parametrize("field", sorted(raw_event._VERBATIM_CONTENT_FIELDS))
def test_assert_raw_event_shape_accepts_scaffolding_under_every_verbatim_content_field(field):
    event = _well_formed_commit_event()
    if field == "structured_fields":
        event["payload"][field] = {"note": "<think>reasoning</think>"}
    else:
        event["payload"][field] = "prefix <think> suffix"
    raw_event.assert_raw_event_shape(event)  # must not raise


def test_260811_nqg_regression_message_and_diff_both_carry_scaffolding_in_same_event():
    # Reproduces the problem statement's exact pair: a commit message quoting
    # a think tag AND a diff line assigning one to a prompt string, together
    # in a single event.
    event = _well_formed_commit_event()
    event["payload"]["message"] = "fix: stop emitting <think> twice"
    event["payload"]["diff"] = 'diff --git a/x b/x\n+ prompt += "<think>"\n'
    raw_event.assert_raw_event_shape(event)  # must not raise


# --- _VERBATIM_CONTENT_FIELDS: traceability + guard-strength pins ----------------


def test_verbatim_content_fields_is_exactly_the_twelve_documented_keys():
    assert raw_event._VERBATIM_CONTENT_FIELDS == frozenset(
        {
            "message",  # routers/events.py commit_observed; training/backfill_raw_events.py _build_commit_event
            "subject",  # git's own verbatim subject half; build_commit_corpus._developer_feedback splits on it
            "body",  # git's own verbatim body half; build_commit_corpus._developer_feedback splits on it
            "diff",  # routers/events.py commit_observed; training/backfill_raw_events.py _build_commit_event
            "twin_think",  # routers/events.py hypothesis_generated; capture/conversation_feedback.py twin_answered
            "twin_hypothesis",  # routers/events.py hypothesis_generated
            "free_text",  # routers/feedback.py feedback_given
            "structured_fields",  # routers/feedback.py feedback_given (dev's typed intent/why/alternatives/gotchas)
            "question",  # capture/conversation_feedback.py question_asked; capture/inquiry.py twin_question_asked
            "twin_answer",  # capture/conversation_feedback.py twin_answered
            "correction",  # capture/conversation_feedback.py correction_given
            "answer_text",  # capture/inquiry.py developer_answered (the developer's verbatim DM reply)
        }
    )


def test_forbidden_substrings_still_has_exactly_seven_members():
    # Pins that a future "fix" cannot pass by emptying/shrinking the tuple
    # instead of re-scoping WHERE the scan applies.
    assert len(raw_event._FORBIDDEN_SUBSTRINGS) == 7


# --- assert_raw_event_shape: rejects depth-truncated diff text -------------------


@pytest.mark.parametrize("truncating_value", ["truncated", "files_only", "summary"])
def test_assert_raw_event_shape_rejects_truncating_diff_depth(truncating_value):
    event = _well_formed_commit_event()
    event["payload"]["diff_depth"] = truncating_value
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_commit_observed_with_sha_but_no_diff():
    event = _well_formed_commit_event()
    del event["payload"]["diff"]
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


# --- assert_raw_event_shape: rejects malformed envelopes -------------------------


def test_assert_raw_event_shape_rejects_unknown_event_kind():
    event = _well_formed_commit_event()
    event["event_kind"] = "not_a_real_kind"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_missing_schema_version():
    event = _well_formed_commit_event()
    del event["schema_version"]
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_unknown_source():
    event = _well_formed_commit_event()
    event["source"] = "carrier_pigeon"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_empty_event_id():
    event = _well_formed_commit_event()
    event["event_id"] = ""
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


def test_assert_raw_event_shape_rejects_non_dict_payload():
    event = _well_formed_commit_event()
    event["payload"] = "not-a-dict"
    with pytest.raises(AssertionError):
        raw_event.assert_raw_event_shape(event)


# --- determinism guard: no uuid4/now() anywhere in the module (AST-inspected) ----
# Mirrors tests/test_rl_algo_default.py's precedent of parsing the SOURCE with
# `ast` rather than a brittle text grep.


def _call_names(tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            names.append(func.attr)
        elif isinstance(func, ast.Name):
            names.append(func.id)
    return names


def test_module_source_contains_no_uuid4_or_now_calls():
    tree = ast.parse(_RAW_EVENT_PATH.read_text(encoding="utf-8"), filename=str(_RAW_EVENT_PATH))
    names = _call_names(tree)
    assert "uuid4" not in names, "capture/raw_event.py must never call uuid.uuid4()"
    assert "now" not in names, "capture/raw_event.py must never call datetime.now()"


# =================================================================================
# Task 2: FsCorpusStore raw-event stream + retention-scope accessors
# =================================================================================


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


# --- append_raw_event / list_raw_events -----------------------------------------


def test_append_then_list_round_trips_event_unchanged_in_write_order(store):
    first = _well_formed_commit_event()
    second = raw_event.build_raw_event(
        "demo-dev",
        "feedback_given",
        "discord_dm",
        {"text": "that's right, we chose immutability over defensive copies"},
        event_id=raw_event.deterministic_event_id("feedback_given", "msg-1"),
        ts="2026-08-11T12:05:00+00:00",
    )

    store.append_raw_event("demo-dev", first)
    store.append_raw_event("demo-dev", second)

    got = store.list_raw_events("demo-dev")
    assert got == [first, second]


def test_list_raw_events_returns_empty_and_creates_no_file_for_unknown_dev(store, tmp_path):
    assert store.list_raw_events("nobody") == []
    assert not (tmp_path / "nobody" / "events" / "raw_events.jsonl").exists()


def test_two_appends_both_persist_second_never_overwrites_first(store):
    event_a = _well_formed_commit_event()
    event_b = _well_formed_commit_event()
    event_b["event_id"] = "a-different-event-id"

    store.append_raw_event("demo-dev", event_a)
    store.append_raw_event("demo-dev", event_b)

    got = store.list_raw_events("demo-dev")
    assert len(got) == 2
    assert got[0]["event_id"] != got[1]["event_id"]


def test_append_raw_event_does_not_touch_training_rows_jsonl(store, tmp_path):
    # Additive-not-replacement invariant, checked mechanically.
    training_rows_path = store._examples_path("demo-dev")
    assert not training_rows_path.exists()

    store.append_raw_event("demo-dev", _well_formed_commit_event())

    assert not training_rows_path.exists()
    store.append_training_row("demo-dev", {"row_id": "r1", "messages": []})
    before = training_rows_path.read_text(encoding="utf-8")

    store.append_raw_event("demo-dev", _well_formed_commit_event())

    assert training_rows_path.read_text(encoding="utf-8") == before


# --- get_retention_scope / set_retention_scope -----------------------------------


def _sample_scope() -> dict:
    return {
        "accepted_on": "2026-08-04",
        "accepted_scope_text": "I agree my commits, DM replies, and elicited answers may be used to train my AI twin.",
        "reuse_for_future_training": True,
    }


def test_set_then_get_retention_scope_round_trips(store):
    stored = store.set_retention_scope("demo-dev", _sample_scope())

    assert stored["accepted_on"] == "2026-08-04"
    assert stored["accepted_scope_text"] == _sample_scope()["accepted_scope_text"]
    assert stored["reuse_for_future_training"] is True
    assert "recorded_at" in stored and stored["recorded_at"]

    got = store.get_retention_scope("demo-dev")
    assert got == stored


def test_set_retention_scope_does_not_disturb_existing_repos_and_pending(store):
    store.set_consent("demo-dev", "demo-repo")
    store.record_pending_consent("demo-dev", "other-repo", sha="deadbeef")

    store.set_retention_scope("demo-dev", _sample_scope())

    consents = store.list_consents("demo-dev")
    assert "demo-repo" in consents
    pending = store.list_pending_consents("demo-dev")
    assert any(p["repo"] == "other-repo" for p in pending)


def test_get_retention_scope_returns_none_for_dev_who_never_recorded_one(store):
    assert store.get_retention_scope("nobody") is None
