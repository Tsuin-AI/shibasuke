"""Quick 261023-gxq Task 3: interview answer-quality gate MECHANISM (SPEC-4.5,
SPEC-7-D3). FakeStore ONLY -- live flagging is deferred (no live writer keys a
training row by interview_row_id(qid) yet). GPU-free; never imports main.py."""

from __future__ import annotations

import pytest

from capture import interview_answer_gate as gate
from capture.raw_event import deterministic_event_id

SUBSTANTIVE = (
    "I weigh correctness over speed because a wrong answer shipped fast still costs "
    "the team a full day of rework, so I gate merges on tests rather than on calendar pressure."
)


class _Store:
    def __init__(self, questions=None, events=None, present_rows=(), raises_events=False):
        self._questions = list(questions or [])
        self._events = list(events or [])
        self.present = set(present_rows)
        self.skip_calls = []
        self._raises_events = raises_events

    def list_questions(self, dev_id):
        return list(self._questions)

    def list_raw_events(self, dev_id):
        if self._raises_events:
            raise RuntimeError("[#0001] events boom")
        return list(self._events)

    def update_training_rows_skipped(self, dev_id, row_ids, skipped):
        self.skip_calls.append((dev_id, list(row_ids), skipped))
        found = [r for r in row_ids if r in self.present]
        return {"updated": found, "unchanged": [], "not_found": [r for r in row_ids if r not in self.present]}


def _q(qid, origin="guided_interview", text="Why do I gate merges on tests?"):
    sig = {"origin": origin} if origin else {"seeded": True}
    return {"qid": qid, "question": text, "state": "answered", "selection_signals": sig}


def _ans(qid, text):
    return {"event_kind": "developer_answered", "payload": {"qid": qid, "answer_text": text}}


# --- classifier --------------------------------------------------------------

@pytest.mark.parametrize("text,reason", [
    ("yes you have", "too-short"),
    ("what is 1+1", "obvious-test"),
    ("What is 2 + 2?", "obvious-test"),
    ("Why would you ask me that [#0002]?", "counter-question"),
    ("asdf", "test-noise"),
    ("   ...  ", "test-noise"),
    ("", "test-noise"),
    ("this is a test of the gate", "obvious-test"),
])
def test_classify_answer_flags_low_value(text, reason):
    low, why = gate.classify_answer(text, "Why do I gate merges on tests?")
    assert low is True and why == reason


def test_classify_answer_passes_substantive_and_long_rhetorical():
    assert gate.classify_answer(SUBSTANTIVE, "q") == (False, "ok")  # negative control
    long_q = SUBSTANTIVE + " Does that make sense?"
    assert gate.classify_answer(long_q, "q") == (False, "ok")
    assert gate.classify_answer("I mostly just read the diff first", "q") == (False, "ok")  # 7 words


def test_classify_answer_flags_echo_of_the_question():
    q = "Why do I gate merges on tests"
    assert gate.classify_answer("why do I gate merges on tests", q) == (True, "counter-question")


# --- linkage primitive -------------------------------------------------------

def test_interview_row_id_is_the_developer_answered_event_id():
    assert gate.interview_row_id("q-xyz") == deterministic_event_id("developer_answered", "q-xyz")
    assert gate.interview_row_id("q-xyz") != gate.interview_row_id("q-abc")


# --- flagger -----------------------------------------------------------------

def test_flag_row_pending_review_calls_prune_flag_and_surfaces():
    store = _Store(present_rows={"row-1"})
    out = gate.flag_row_pending_review("dev", "row-1", store, reason="too-short", qid="q-1")
    assert store.skip_calls == [("dev", ["row-1"], True)]  # the /prune-rs mechanism executed
    assert out["action"] == "owner-review" and out["row_id"] == "row-1"
    assert out["reason"] == "too-short" and out["qid"] == "q-1"
    assert out["result"]["updated"] == ["row-1"]


def test_flag_row_pending_review_hard_fails_on_not_found():
    store = _Store(present_rows=set())
    with pytest.raises(gate.GuidedInterviewLinkageError):
        gate.flag_row_pending_review("dev", "row-missing", store, reason="too-short", qid="q-1")
    assert store.skip_calls  # it DID try the real flag first; the failure is not a skip


def test_flagger_module_never_deletes_or_trains():
    store = _Store(present_rows={"r"})
    forbidden = [n for n in dir(store) if n.startswith(("delete", "mark_training", "train"))]
    assert forbidden == []
    gate.flag_row_pending_review("dev", "r", store, reason="x")
    assert [c[2] for c in store.skip_calls] == [True]  # only ever the reversible skip=True flag


# --- scan, end to end ---------------------------------------------------------

def _seeded_store(present):
    return _Store(
        questions=[_q("q-low"), _q("q-good"), _q("q-seed", origin=None, text="What is your role?")],
        events=[
            _ans("q-low", "yes you have"),
            _ans("q-good", SUBSTANTIVE),
            _ans("q-seed", "ok"),  # non-interview low-value answer: must be IGNORED
            {"event_kind": "twin_question_asked", "payload": {"qid": "q-low", "question": "x"}},
        ],
        present_rows=present,
    )


def test_review_flags_low_value_interview_answer_only():
    low_row = gate.interview_row_id("q-low")
    good_row = gate.interview_row_id("q-good")
    store = _seeded_store({low_row, good_row, gate.interview_row_id("q-seed")})
    out = gate.review_interview_answers("dev", store)
    assert [o["qid"] for o in out] == ["q-low"]
    assert out[0]["row_id"] == low_row and out[0]["reason"] == "too-short"
    assert store.skip_calls == [("dev", [low_row], True)]
    flagged = {c[1][0] for c in store.skip_calls}
    assert good_row not in flagged  # substantive: not flagged
    assert gate.interview_row_id("q-seed") not in flagged  # non-interview: ignored


def test_review_hard_fails_when_interview_row_unresolvable():
    store = _seeded_store({gate.interview_row_id("q-good")})  # the low-value row is MISSING
    with pytest.raises(gate.GuidedInterviewLinkageError):
        gate.review_interview_answers("dev", store)


def test_review_unreadable_store_returns_empty(capsys):
    store = _Store(questions=[_q("q-low")], raises_events=True)
    assert gate.review_interview_answers("dev", store) == []
    assert "[interview-gate] dev_id='dev' review read failed: RuntimeError" in capsys.readouterr().out
    assert store.skip_calls == []


def test_review_with_no_interview_questions_does_nothing():
    store = _Store(questions=[_q("q-seed", origin=None)], events=[_ans("q-seed", "no")], present_rows=set())
    assert gate.review_interview_answers("dev", store) == []
    assert store.skip_calls == []
