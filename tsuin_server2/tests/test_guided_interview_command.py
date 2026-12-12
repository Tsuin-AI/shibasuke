"""Quick 261023-gxq Task 2: on-demand "interview me" command + batch enqueue +
harness dispatch (SPEC-4.6, SPEC-7-D1/S2/D4). GPU-free; asyncio.run for the
async handler; never imports main.py."""

from __future__ import annotations

import asyncio

import pytest

from capture import config, guided_interview as gi
from twin import harness


def _run(coro):
    return asyncio.run(coro)


class _Store:
    """Recording FakeStore (get_config/set_config/put_question/list_questions/
    list_raw_events), mirroring tests/test_conv_socratic.py's _FakeStore."""

    def __init__(self, config=None, questions=None, events=None):
        self._config = dict(config or {})
        self._questions = list(questions or [])
        self._events = list(events or [])
        self.put_calls = []

    def counts(self, dev_id):
        return {"commits": 0, "feedbacks": 100, "skills": 0}

    def get_config(self, dev_id):
        return dict(self._config)

    def set_config(self, dev_id, cfg):
        self._config.update(cfg)
        return dict(self._config)

    def put_question(self, dev_id, record):
        self.put_calls.append(record)
        self._questions.append(record)
        return record

    def list_questions(self, dev_id):
        return list(self._questions)

    def list_raw_events(self, dev_id):
        return list(self._events)


ON = {"guidedInterviewEnabled": True}

# A candidate bank deliberately spread across topics, with one third-person,
# one yes/no, and (later) one near-duplicate so the filters are exercised.
_CANDS = {
    "values-ethics": ["Why do I refuse to oversell what AI tools can do?"],
    "decision-criteria": ["Do I always pick the cheaper option?", "How do I decide which client request to turn down?"],
    "boundaries": ["What would I never hand over to an automated reviewer?"],
    "work-process": ["Why does Jordan start every task by writing the test?", "How do I plan my first hour on a new codebase?"],
    "voice-style": ["Why do I quote the exact message instead of describing it?"],
    "domain-reasoning": ["Which tradeoff do I explain first to a business owner burned by generic AI advice?"],
}


def _spy_generate():
    calls = []

    def generate(system_prompt, user_turn):
        facet = user_turn.split("Facet to target: ")[1].split(" --")[0]
        calls.append(facet)
        return "\n".join(_CANDS.get(facet, []))

    generate.calls = calls
    return generate


# --- matcher -----------------------------------------------------------------

@pytest.mark.parametrize("msg", [
    "interview me",
    "Interview me about my decisions.",
    "can you interview me",
    "please interview me on how I work",
    "run an interview on me",
    "ask me 10 questions about my decisions",
    "ask me some questions",
    "Let's go -- ask me a few questions about my writing",
])
def test_is_interview_command_positive(msg):
    assert gi.is_interview_command(msg) is True


@pytest.mark.parametrize("msg", [
    "should I interview the candidate?",
    "I had an interview today",
    "interview",
    "Who will interview me tomorrow [#0001]?",
    "my manager will ask me 3 questions tomorrow",
    "what is the interview process for new hires?",
    "ask me",
    "tell me about your day",
])
def test_is_interview_command_negative_controls(msg):
    assert gi.is_interview_command(msg) is False


def test_parse_batch_size_clamps_to_window():
    assert gi.parse_batch_size("ask me 10 questions about my decisions") == 10
    assert gi.parse_batch_size("ask me 3 questions") == 8
    assert gi.parse_batch_size("ask me 50 questions") == 12
    assert gi.parse_batch_size("interview me") == 10


# --- gate --------------------------------------------------------------------

def test_gate_off_returns_none_and_never_enqueues(monkeypatch):
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    store = _Store()  # no guidedInterviewEnabled -> OFF by default
    assert _run(gi.handle_guided_interview_command("demo-dev", "interview me", store)) is None
    assert store.put_calls == []


def test_gate_on_but_not_a_command_returns_none(monkeypatch):
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    store = _Store(ON)
    for msg in ("should I interview the candidate?", "I had an interview today", "interview"):
        assert _run(gi.handle_guided_interview_command("demo-dev", msg, store)) is None
    assert store.put_calls == []


def test_unreadable_config_is_treated_as_gate_off():
    class _Broken(_Store):
        def get_config(self, dev_id):
            raise RuntimeError("[#0002] config boom")

    store = _Broken()
    assert _run(gi.handle_guided_interview_command("demo-dev", "interview me", store)) is None
    assert store.put_calls == []


# --- enqueue -----------------------------------------------------------------

def test_gate_on_and_match_enqueues_interview_batch(monkeypatch):
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    store = _Store(ON)
    spy = _spy_generate()
    reply = _run(gi.run_on_demand_interview("demo-dev", "ask me 8 questions about my decisions", store, generate=spy))
    assert spy.calls, "generator spy never ran -- batch mechanism did not execute"
    assert store.put_calls, "put_question never called -- ENQUEUE mechanism did not execute"
    assert str(len(store.put_calls)) in reply and "one at a time" in reply
    for rec in store.put_calls:
        assert rec["topic_key"].startswith("interview:")
        assert rec["selection_signals"]["origin"] == "guided_interview"
        assert rec["topic_key"].split(":")[1] == rec["selection_signals"]["facet"]
        assert rec["state"] == "pending" and rec["sha"] == "" and rec["repo"] == ""
    texts = [r["question"] for r in store.put_calls]
    assert len(texts) == len(set(texts))


def test_batch_filters_third_person_yes_no_and_respects_cap_and_dedup():
    store = _Store(questions=[
        {"qid": "q-old", "question": "How do I decide which client request to turn down for good reasons?", "state": "answered", "answer_text": "x"},
    ])
    records = _run(gi.build_batch("demo-dev", store, 12, generate=_spy_generate()))
    texts = [r["question"] for r in records]
    assert records
    assert not any("Jordan" in t for t in texts)  # negative control: third person filtered
    assert not any(t.startswith("Do I") for t in texts)  # yes/no filtered
    # dedup against the asked bank
    assert "How do I decide which client request to turn down?" not in texts
    cap = gi.facet_cap(12)
    per_facet = {}
    for r in records:
        f = r["selection_signals"]["facet"]
        per_facet[f] = per_facet.get(f, 0) + 1
    assert max(per_facet.values()) <= cap
    # persona twin: every accepted question has a first-person marker
    assert all(gi.is_first_person_valid(t, config.get_dev_display_name("demo-dev"), "persona") for t in texts)


def test_batch_targets_thinnest_facets_first():
    store = _Store(questions=[
        {"qid": f"q{i}", "question": "x", "topic_key": "interview:values-ethics:%d" % i, "answer_text": "a"}
        for i in range(3)
    ])
    spy = _spy_generate()
    _run(gi.build_batch("demo-dev", store, 8, generate=spy))
    assert spy.calls[0] != "values-ethics"  # the well-covered facet is visited last
    assert spy.calls[0] == "decision-criteria"  # first zero-count facet in FACETS order


def test_batch_dedups_within_itself():
    def generate(system_prompt, user_turn):
        return "Why do I prefer writing short commit messages every time?"

    records = _run(gi.build_batch("demo-dev", _Store(), 8, generate=generate))
    assert len(records) == 1  # identical candidate from every facet visit accepted once


def test_empty_batch_enqueues_nothing_and_never_raises():
    store = _Store(ON)

    def generate(system_prompt, user_turn):
        raise RuntimeError("[#0003] model boom")

    reply = _run(gi.run_on_demand_interview("demo-dev", "interview me", store, generate=generate))
    assert store.put_calls == []
    assert "couldn't" in reply


def test_pending_interview_backlog_blocks_a_new_batch():
    pending = [
        {"qid": f"q{i}", "question": f"q{i}?", "state": "pending",
         "selection_signals": {"origin": "guided_interview", "facet": "boundaries"}}
        for i in range(12)
    ]
    store = _Store(ON, questions=pending)
    spy = _spy_generate()
    reply = _run(gi.run_on_demand_interview("demo-dev", "interview me", store, generate=spy))
    assert store.put_calls == [] and spy.calls == []
    assert "12" in reply


# --- harness dispatch --------------------------------------------------------

@pytest.fixture
def _h(monkeypatch):
    before = dict(harness._TEST_MODE)
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    monkeypatch.setattr(harness, "is_training", lambda: False)
    monkeypatch.setattr(harness, "busy_reason", lambda: None)
    harness._TEST_MODE["on"] = False
    yield monkeypatch
    harness._TEST_MODE["on"] = before["on"]
    harness._TEST_MODE["msg"] = before["msg"]


def test_harness_dispatch_short_circuits_when_gate_on(_h):
    store = _Store(ON)
    _h.setattr(harness, "get_store", lambda: store)

    async def fake_candidates(dev_id, facet, bank, recent_context=None, *, generate=None, n=3):
        return _CANDS.get(facet, [])

    _h.setattr(gi, "generate_candidates", fake_candidates)
    out = _run(harness.handle_question("demo-dev", "interview me"))
    assert out[1:] == ("", "", [])
    assert "queued" in out[0]
    assert store.put_calls and all(r["topic_key"].startswith("interview:") for r in store.put_calls)


def test_harness_dispatch_is_inert_when_gate_off(_h):
    store = _Store()
    _h.setattr(harness, "get_store", lambda: store)
    seen = {}

    class _Stop(Exception):
        pass

    real = gi.handle_guided_interview_command

    async def wrapper(dev_id, question, st):
        seen["result"] = await real(dev_id, question, st)
        raise _Stop  # the dispatch block WAS reached; stop before the normal answer path

    _h.setattr(gi, "handle_guided_interview_command", wrapper)
    with pytest.raises(_Stop):
        _run(harness.handle_question("demo-dev", "interview me"))
    assert seen["result"] is None  # gate OFF => the dispatch would fall through unchanged
    assert store.put_calls == []
