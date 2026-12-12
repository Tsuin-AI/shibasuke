"""Tests for the answer-misattribution guard (quick task 261019-7ij).

Source of every string below: the live tsuin-j2 session of 2026-10-18, in which
Jordan's own QUESTIONS to the twin were consumed as his ANSWERS to the twin's
seeded questions, drafted as skills and filed under a header asserting they were
his own words (see .planning/quick/261019-7ij-*/261019-7ij-PLAN.md).

This is the first test the guard (`capture.self_knowledge`) has ever had.

Layout
------
* Group 1 -- the predicate matrix (24 distinct texts).
* Group 2 -- the subject gate: widening the shape test must not leak into the
  authored data-handling answer.
* Group 3 -- the REAL `inquiry.handle_owner_reply`, asserting on what the store
  holds afterwards. These two tests contain no copy of the predicate, no regex
  and no reimplemented routing: this repo has had two vacuous-test defects in a
  week, both tests that restated production logic so the change under test
  could not break them.

Symbol discipline: the NEW predicate is referenced as an ATTRIBUTE of the
imported module inside each test body, never via a module-scope
`from ... import`. Against the unfixed module that yields clean per-test
FAILURES instead of a collection error, which is what makes a per-test RED
(rather than an undifferentiated pile of errors) measurable. Every control
string therefore also has a leg that calls only EXISTING symbols.

Strings are copied from the plan's <live_strings> block. Lowercase, apostrophes,
the stray capital on "Alex" and the spacing are load-bearing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from capture import inquiry, self_knowledge
from tests.test_inquiry_answer import _FakeStore, _asked_record

_NOW = datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc)

# --- live strings -----------------------------------------------------------

Q1 = "what is 1+1"
Q2 = "can you give me some examples? i don't know what you mean"
Q3 = "what is an api?"
Q4 = "what question did I ask just now"

AUDIENCE = (
    "i'm writing it for myself and potentially for people who don't want to "
    "spend a long time learning about editing apps"
)
DELIVERED = "right now the ai editing engine app is almost completed"
STAKEHOLDERS = (
    "i'm jordan and i'm currently marketing tsuin ai. i am the one who is doing "
    "the work. Alex is the one who give the final check of a work."
)
RHETORICAL_BECAUSE = "why did I do it that way? because the lock was contended"

# --- Group 1: predicate matrix ----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(Q1, id="q1_what_is_1plus1"),
        pytest.param(Q2, id="q2_examples_mid_question"),
        pytest.param(Q3, id="q3_what_is_an_api"),
        pytest.param(Q4, id="q4_what_question_did_i_ask"),
        pytest.param("what happens to my data", id="q5_what_happens_to_my_data"),
        pytest.param("do you store what i say", id="q6_do_you_store_what_i_say"),
    ],
)
def test_catches_the_misattributed_live_strings(text):
    """The shapes that were consumed as answers must read as questions."""
    assert self_knowledge.reads_as_question(text) is True


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(AUDIENCE, id="ctl_audience"),
        pytest.param(DELIVERED, id="ctl_delivered"),
        pytest.param(STAKEHOLDERS, id="ctl_stakeholders"),
        pytest.param(RHETORICAL_BECAUSE, id="ctl_rhetorical_because"),
        # Synthetic guards. O2 is wh + noun + DO-SUPPORT only: wh + noun + a
        # copula is a free relative, i.e. declarative.
        pytest.param("what worked was the email campaign", id="ctl_what_worked_was"),
        pytest.param(
            "what underperformed was the paid ads channel", id="ctl_what_underperformed_was"
        ),
        pytest.param(
            "when i was on call the pager went off nightly", id="ctl_when_i_was_on_call"
        ),
        # A mid-string wh-word must never trip the START-anchored openers.
        pytest.param(
            "the campaign that worked best was the email one", id="ctl_campaign_that_worked_best"
        ),
        pytest.param(
            "we shipped it because the deadline moved", id="ctl_we_shipped_it_because"
        ),
        # The W2 narrowing: `it`/`the` after a leading auxiliary front short
        # declaratives, so O3 must not admit them.
        pytest.param("do it right, always", id="ctl_do_it_right"),
        pytest.param("was the lock contention, took a day", id="ctl_was_the_lock_contention"),
        pytest.param("is the reason we froze it", id="ctl_is_the_reason"),
    ],
)
def test_control_still_reads_as_an_answer(text):
    """The STRONG control: must read as an answer once the fix is in. Only
    meaningful after the fix -- pre-fix it is an AttributeError."""
    assert self_knowledge.reads_as_question(text) is False


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(AUDIENCE, id="ctl_audience"),
        pytest.param(DELIVERED, id="ctl_delivered"),
        pytest.param(STAKEHOLDERS, id="ctl_stakeholders"),
        pytest.param(RHETORICAL_BECAUSE, id="ctl_rhetorical_because"),
    ],
)
def test_control_unchanged_under_todays_guard(text):
    """Uses ONLY the existing symbol, so it passes on the UNFIXED code and must
    still pass after the fix. It exists to prove the four real controls are live
    and meaningful pre-fix: the RED run is then a real discrimination, not an
    undifferentiated pile of AttributeErrors."""
    assert self_knowledge.is_twin_directed_question(text) is False


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("hi", id="7IJ_OOS_01_greeting_hi"),
        pytest.param(
            "yes you have. jordan' birthday is on 1999 september 9.",
            id="7IJ_OOS_02_open_question_attribution_birthday",
        ),
        pytest.param(
            "is it a monorepo we ship nightly", id="7IJ_OOS_06_unmarked_is_it_question"
        ),
    ],
)
def test_documented_boundary_not_fixed_here(text):
    """Strings this change KNOWINGLY leaves classified as answers.

    If this goes red, the boundary MOVED -- go read the named defect id in the
    param id and in 261019-7ij-PLAN.md; do NOT edit the expectation.

    7IJ-OOS-01  a greeting is not a question (empty-content turn).
    7IJ-OOS-02  not interrogative; the open-question-attribution defect.
    7IJ-OOS-06  a GENUINE unmarked yes/no question. This is a known COST of the
                O3 narrowing (`it` is deliberately not a question-shaped
                pronoun, because `do it right, always` fronts a declarative),
                NOT a control: a correct future fix will turn this red, and
                that is the intended signal -- not something to preserve.
    """
    assert self_knowledge.reads_as_question(text) is False


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("who is the reviewer, Alex", id="fp_who_is_the_reviewer"),
        pytest.param("did you delete the old draft", id="fp_did_you_delete_the_old_draft"),
        # Residual O3 false positive (Correction C): `my`/`your`/`our`/`any`/
        # `some` stay in O3's pronoun set, so a leading auxiliary plus one of
        # them still fronts a declarative with no "?". Not narrowed further
        # without re-measuring; see the plan's named false-positive table.
        pytest.param("was my lock contention, took a day", id="fp_was_my_lock_contention"),
    ],
)
def test_named_false_positive_is_accepted(text):
    """Pins the ACCEPTED false positives so narrowing one later is a deliberate
    decision with a visible cost. A genuine answer misread as a question costs
    one binding for one turn (he can reply again); the reverse costs a
    fabricated attributed quote in the permanent corpus."""
    assert self_knowledge.reads_as_question(text) is True


# --- Group 2: the subject gate did not widen --------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(Q1, id="sg_what_is_1plus1"),
        pytest.param(Q3, id="sg_what_is_an_api"),
    ],
)
def test_subject_gate_still_refuses_unrelated_question(text):
    """Existing symbols only. An unrelated question must neither count as
    twin-directed nor draw the authored data-handling answer -- that would be a
    false claim about data handling."""
    assert self_knowledge.is_twin_directed_question(text) is False
    assert self_knowledge.match_self_knowledge(text) is None


def test_data_handling_question_without_a_question_mark_is_answered():
    """Existing symbols only, so pre-fix this is a real assertion failure."""
    text = "what happens to my data"
    assert self_knowledge.is_twin_directed_question(text) is True
    answer = self_knowledge.match_self_knowledge(text)
    assert answer is not None
    assert "I record more than I file" in answer


# --- Group 3: assert the mechanism ran, against the REAL handle_owner_reply --


def test_handle_owner_reply_leaves_a_question_unconsumed(monkeypatch):
    """3a. MISATTRIBUTION BLOCKED."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)
    snapshot = store.get_question("dev-a", record["qid"])

    draft_calls = []
    sent = []

    def stub_draft(sop_text):
        draft_calls.append(sop_text)
        return "---\nname: should-never-exist\ndescription: x\n---\n"

    async def stub_send_dm(dev_id, text):
        sent.append((dev_id, text))
        return True

    consumed = asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", "what is 1+1", store, draft=stub_draft, send_dm=stub_send_dm, now=_NOW
        )
    )

    after = store.get_question("dev-a", record["qid"])
    assert consumed is False
    assert after == snapshot  # whole dict: a future field cannot slip through
    assert not after.get("answer_text")
    assert not after.get("draft_markdown")
    assert inquiry.is_awaiting_confirmation(after) is False
    assert draft_calls == []
    assert sent == []
    assert store.list_skills("dev-a") == []


def test_handle_owner_reply_still_attributes_a_real_answer(monkeypatch):
    """3b. ATTRIBUTION STILL WORKS: the integration-level negative control.
    Uses only existing symbols and today's correct behavior."""
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeStore()
    record = _asked_record(store)

    draft_calls = []
    sent = []

    def stub_draft(sop_text):
        draft_calls.append(sop_text)
        return "---\nname: why-abc1234\ndescription: captures the reasoning\n---\n\n## Procedure\n1. step\n"

    async def stub_send_dm(dev_id, text):
        sent.append((dev_id, text))
        return True

    consumed = asyncio.run(
        inquiry.handle_owner_reply(
            "dev-a", STAKEHOLDERS, store, draft=stub_draft, send_dm=stub_send_dm, now=_NOW
        )
    )

    after = store.get_question("dev-a", record["qid"])
    assert consumed is True
    assert after["answer_text"] == STAKEHOLDERS  # character-for-character
    assert after["draft_markdown"]
    assert len(draft_calls) == 1
    assert len(sent) == 1
    # The consent gate is untouched by this change: nothing is filed yet.
    assert store.list_skills("dev-a") == []
