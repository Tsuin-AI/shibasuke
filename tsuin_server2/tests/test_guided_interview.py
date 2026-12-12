"""Quick 261023-gxq Task 1: guided-interview generation engine (SPEC-3,
4.1-4.4, SPEC-7-D4). GPU-free: no torch/transformers, never imports main.py."""

import asyncio

import pytest

from capture import config, guided_interview as gi


def _run(coro):
    return asyncio.run(coro)


class _Store:
    def __init__(self, questions=None, events=None, raises=False):
        self._questions = questions or []
        self._events = events or []
        self._raises = raises

    def list_questions(self, dev_id):
        if self._raises:
            raise RuntimeError("[#0001] store boom")
        return list(self._questions)

    def list_raw_events(self, dev_id):
        if self._raises:
            raise RuntimeError("[#0002] store boom")
        return list(self._events)


# --- 4.1 facets / cap ---------------------------------------------------------

def test_facets_are_exactly_the_six():
    assert gi.FACETS == (
        "values-ethics", "decision-criteria", "boundaries",
        "work-process", "voice-style", "domain-reasoning",
    )
    assert len(set(gi.FACETS)) == 6


@pytest.mark.parametrize("n,cap", [(8, 3), (12, 4)])
def test_facet_cap_trims_single_facet_to_about_35_percent(n, cap):
    over = {"boundaries": [f"q{i}" for i in range(n)], "voice-style": ["only"]}
    out = gi.enforce_facet_cap(over, n)
    assert len(out["boundaries"]) == cap  # negative control: the over-full facet WAS trimmed
    assert out["boundaries"] == [f"q{i}" for i in range(cap)]
    assert out["voice-style"] == ["only"]
    assert len(over["boundaries"]) == n  # input not mutated


# --- 3 / 4.2 first-person -----------------------------------------------------

def test_first_person_accepts_first_person_and_rejects_third_person_for_persona():
    assert gi.is_first_person_valid("Why do I decide to push back on scope creep?", "Jordan", "persona")
    assert not gi.is_first_person_valid("Why does Jordan decide to push back on scope creep?", "Jordan", "persona")
    assert not gi.is_first_person_valid("Why do I think he pushes back on scope creep?", "Jordan", "persona")
    # no first-person marker at all -> rejected for a persona twin
    assert not gi.is_first_person_valid("What is the reasoning behind scope pushback?", "Jordan", "persona")


def test_distinct_identity_twin_may_use_third_person():
    assert gi.is_first_person_valid("Why does Jordan decide to push back on scope creep?", "Jordan", "distinct")


@pytest.mark.parametrize("bad", [
    "Do I always review my own pull requests before merging them?",
    "Is it true that I prefer small commits over large ones [#0003]?",
    "when is my birthday",
    "How old am I and what is my age [#0004]?",
])
def test_first_person_rejects_yes_no_and_pure_fact(bad):
    assert not gi.is_first_person_valid(bad, "Jordan", "persona")
    # even a distinct twin may not use yes/no or pure-fact questions
    assert not gi.is_first_person_valid(bad, "Jordan", "distinct")


# --- 4.3 dedup ----------------------------------------------------------------

def test_is_duplicate_flags_near_duplicate_and_passes_distinct():
    asked = ["Why do I prefer small commits over large ones?", "How do I decide what to say no to?"]
    assert gi.is_duplicate("Why do I prefer small commits to large ones?", asked)
    assert not gi.is_duplicate("What would I never hand over to a junior engineer unreviewed?", asked)
    assert not gi.is_duplicate("anything [#0005]", [])


def test_is_duplicate_sequence_ratio_leg_alone_can_fire():
    # Low token overlap (Jaccard < 0.5) but near-identical character sequence.
    a, b = "reviewing deployments carefully mornings", "reviews deployment carefully morning"
    assert len(set(gi._tokens(a)) & set(gi._tokens(b))) / len(set(gi._tokens(a)) | set(gi._tokens(b))) < 0.5
    assert gi.is_duplicate(a, [b])


# --- 4.4 gap seeding ----------------------------------------------------------

def test_score_facets_and_thinnest_first_orders_under_covered_first():
    store = _Store(questions=[
        {"question": "Why do I choose speed over polish?", "topic_key": "interview:decision-criteria:1", "answer_text": "because"},
        {"question": "Why do I choose X?", "topic_key": "interview:decision-criteria:2", "answer_text": "because"},
        {"question": "What would I never ship?", "topic_key": "interview:boundaries:3", "answer_text": "ok"},
        {"question": "unanswered boundary", "topic_key": "interview:boundaries:4", "answer_text": None},
    ])
    scores = gi.score_facets("dev", store)
    assert scores["decision-criteria"] == 2 and scores["boundaries"] == 1  # unanswered not counted
    order = gi.thinnest_facets_first(scores)
    assert order[-1] == "decision-criteria"
    assert order[:4] == ["values-ethics", "work-process", "voice-style", "domain-reasoning"]  # zeros, FACETS order
    assert order.index("boundaries") == 4


def test_score_facets_unreadable_store_is_all_zero_never_raises():
    scores = gi.score_facets("dev", _Store(raises=True))
    assert scores == {f: 0 for f in gi.FACETS}
    assert gi.thinnest_facets_first(scores) == list(gi.FACETS)


# --- 4.2 generator ------------------------------------------------------------

def test_generate_candidates_uses_authored_prompt_and_spy_executes():
    seen = {}

    def spy(system_prompt, user_turn):
        seen["system"], seen["user"] = system_prompt, user_turn
        return "1. Why do I weigh reversibility so heavily?\n- What would I never ship without review?\nnoise line"

    out = _run(gi.generate_candidates("demo-dev", "boundaries", ["old question?"], "ctx", generate=spy))
    assert seen, "generate= spy was never called -- mechanism did not execute"
    assert out == ["Why do I weigh reversibility so heavily?", "What would I never ship without review?"]
    # {name} is the ONLY slot and is resolved through get_dev_display_name
    assert "{name}" not in seen["system"]
    assert config.get_dev_display_name("demo-dev") in seen["system"]
    assert "FIRST PERSON" in seen["system"]
    assert "boundaries" in seen["user"] and "old question?" in seen["user"]


def test_generate_candidates_accepts_async_generate():
    async def agen(system_prompt, user_turn):
        return "Why do I keep my commit messages so terse?"

    assert _run(gi.generate_candidates("demo-dev", "voice-style", [], generate=agen)) == [
        "Why do I keep my commit messages so terse?"
    ]


def test_generate_candidates_never_raises_and_logs(capsys):
    calls = {"n": 0}

    def boom(system_prompt, user_turn):
        calls["n"] += 1
        raise RuntimeError("[#0006] model boom")

    assert _run(gi.generate_candidates("demo-dev", "values-ethics", [], generate=boom)) == []
    assert calls["n"] == 1  # the raising seam WAS reached
    out = capsys.readouterr().out
    assert "[guided-interview] dev_id='demo-dev' generation failed: RuntimeError" in out
    assert "[#0006]" not in out  # never logs message content


def test_generate_candidates_prompt_is_bounded():
    seen = {}

    def spy(system_prompt, user_turn):
        seen["user"] = user_turn
        return ""

    huge_bank = [f"question number {i} " + "x" * 500 + "?" for i in range(500)]
    _run(gi.generate_candidates("demo-dev", "boundaries", huge_bank, "c" * 5000, generate=spy))
    assert len(seen["user"]) < 25 * 200 + 1500


# --- SPEC-7-D4 j2-first gate --------------------------------------------------

def test_guided_interview_gate_is_off_by_default(monkeypatch):
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    assert config.get_guided_interview_enabled() is False
    assert config.resolve_guided_interview_enabled({}) is False
    assert config.resolve_guided_interview_enabled(None) is False
    monkeypatch.setenv("TWIN_GUIDED_INTERVIEW", "garbage-typo")
    assert config.get_guided_interview_enabled() is False  # typo stays OFF


def test_guided_interview_gate_honors_per_dev_value_and_env(monkeypatch):
    monkeypatch.delenv("TWIN_GUIDED_INTERVIEW", raising=False)
    assert config.resolve_guided_interview_enabled({"guidedInterviewEnabled": True}) is True
    assert config.resolve_guided_interview_enabled({"guidedInterviewEnabled": "on"}) is True
    assert config.resolve_guided_interview_enabled({"guidedInterviewEnabled": False}) is False
    monkeypatch.setenv("TWIN_GUIDED_INTERVIEW", "1")
    assert config.get_guided_interview_enabled() is True
    assert config.resolve_guided_interview_enabled({}) is True
    # per-dev explicit OFF beats the env default
    assert config.resolve_guided_interview_enabled({"guidedInterviewEnabled": "off"}) is False
