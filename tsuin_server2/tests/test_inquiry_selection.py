"""Tests for capture/inquiry.py's coverage-priority selection (Task 1),
grounded question wording (Task 2), and sprint pacing profile (Task 3) --
Phase 7 plan 07-02. Fully offline: injected `now`, no store roundtrip beyond
a local fake, no model, no network, no Discord, no sleep -- in the offline
style of tests/test_inquiry_pacing.py.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from capture import inquiry

_NOW = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)


# --- score_commit_informativeness (Task 1) --------------------------------------


def test_score_commit_informativeness_long_diff_terse_message_scores_higher():
    long_diff = "diff --git a/a.py b/a.py\n" + ("+line\n" * 200)
    terse_score, _ = inquiry.score_commit_informativeness(
        "fix", "", long_diff, ["a.py"]
    )
    explanatory_score, _ = inquiry.score_commit_informativeness(
        "fix",
        "This change reworks the validation path because the previous "
        "approach double-counted retries under load and made the timeout "
        "budget unpredictable for downstream callers relying on it.",
        long_diff,
        ["a.py"],
    )
    assert terse_score > explanatory_score


def test_score_commit_informativeness_keyword_scores_strictly_higher():
    diff = "diff --git a/a.py b/a.py\n+line\n"
    without, _ = inquiry.score_commit_informativeness("adjust timeout", "", diff, ["a.py"])
    with_keyword, signals = inquiry.score_commit_informativeness(
        "workaround for flaky timeout", "", diff, ["a.py"]
    )
    assert with_keyword > without
    assert "workaround" in signals["keyword_hits"]


def test_score_commit_informativeness_deterministic():
    diff = "diff --git a/a.py b/a.py\n+line\n-line\n"
    a = inquiry.score_commit_informativeness("hack: revert temp fix for now", "todo", diff, ["a.py", "b.py"])
    b = inquiry.score_commit_informativeness("hack: revert temp fix for now", "todo", diff, ["a.py", "b.py"])
    assert a == b


def test_score_commit_informativeness_returns_named_signals():
    score, signals = inquiry.score_commit_informativeness(
        "workaround hack", "", "diff\n+x\n", ["a.py"]
    )
    assert isinstance(score, float)
    assert set(["unexplained", "keywords", "breadth", "ratio", "keyword_hits"]).issubset(signals.keys())


# --- build_question_record: selection fields (Task 1) ---------------------------


def test_build_question_record_stores_selection_fields():
    record = inquiry.build_question_record(
        "dev-a",
        "repo",
        "abc1234def",
        "why?",
        now=_NOW,
        selection_score=2.5,
        selection_rank=1,
        selection_signals={"unexplained": 2.0, "keywords": 0.5},
    )
    assert record["selection_score"] == 2.5
    assert record["selection_rank"] == 1
    assert record["selection_signals"] == {"unexplained": 2.0, "keywords": 0.5}


def test_build_question_record_selection_fields_default_safely():
    record = inquiry.build_question_record("dev-a", "repo", "abc1234def", "why?", now=_NOW)
    assert record["selection_score"] == 0.0
    assert record["selection_rank"] == 0
    assert record["selection_signals"] == {}


# --- rank_question_candidates (Task 1) -------------------------------------------


def test_rank_question_candidates_orders_desc_with_deterministic_tiebreak():
    candidates = [
        {"sha": "bbb", "selection_score": 1.0},
        {"sha": "aaa", "selection_score": 3.0},
        {"sha": "ccc", "selection_score": 3.0},
    ]
    ranked = inquiry.rank_question_candidates(candidates)
    assert [c["sha"] for c in ranked] == ["aaa", "ccc", "bbb"]
    assert [c["selection_rank"] for c in ranked] == [1, 2, 3]


def test_rank_question_candidates_does_not_mutate_input():
    original = [{"sha": "aaa", "selection_score": 1.0}]
    snapshot = dict(original[0])
    inquiry.rank_question_candidates(original)
    assert original[0] == snapshot
    assert "selection_rank" not in original[0]


# --- already_asked_topics (Task 1) -----------------------------------------------


def test_already_asked_topics_excludes_only_pending():
    records = [
        {"topic_key": "repo:a.py", "state": "pending"},
        {"topic_key": "repo:b.py", "state": "asked"},
        {"topic_key": "repo:c.py", "state": "answered"},
        {"topic_key": "repo:d.py", "state": "declined"},
        {"topic_key": "repo:e.py", "state": "expired"},
    ]
    topics = inquiry.already_asked_topics(records)
    assert topics == {"repo:b.py", "repo:c.py", "repo:d.py", "repo:e.py"}
    assert "repo:a.py" not in topics


# --- select_next_to_send: highest-scoring pending (Task 1) ----------------------


def test_select_next_to_send_returns_highest_scoring_pending_not_first_in_order():
    low = {"qid": "q-low", "state": "pending", "selection_score": 0.5, "created_at": "2026-08-01T00:00:00+00:00"}
    high = {"qid": "q-high", "state": "pending", "selection_score": 4.0, "created_at": "2026-08-02T00:00:00+00:00"}
    mid = {"qid": "q-mid", "state": "pending", "selection_score": 2.0, "created_at": "2026-08-03T00:00:00+00:00"}
    candidate, to_expire = inquiry.select_next_to_send([low, high, mid], now=_NOW, max_reasks=2)
    assert candidate is high
    assert to_expire == []


def test_select_next_to_send_pending_tiebreak_is_deterministic():
    a = {"qid": "q-a", "state": "pending", "selection_score": 1.0, "created_at": "2026-08-01T00:00:00+00:00"}
    b = {"qid": "q-b", "state": "pending", "selection_score": 1.0, "created_at": "2026-08-01T00:00:00+00:00"}
    candidate1, _ = inquiry.select_next_to_send([a, b], now=_NOW, max_reasks=2)
    candidate2, _ = inquiry.select_next_to_send([b, a], now=_NOW, max_reasks=2)
    assert candidate1["qid"] == candidate2["qid"]


# --- select_next_to_send: four pre-existing behaviors, unchanged (Task 1) -------


def test_select_next_to_send_still_expires_past_cap_and_returns_none():
    record = {
        "qid": "q-1",
        "state": "asked",
        "asked_count": 3,
        "last_asked_at": (_NOW - timedelta(days=1)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([record], now=_NOW, max_reasks=2)
    assert candidate is None
    assert to_expire == [record]


def test_select_next_to_send_still_skips_within_reask_interval():
    record = {
        "qid": "q-1",
        "state": "asked",
        "asked_count": 1,
        "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([record], now=_NOW, max_reasks=2)
    assert candidate is None
    assert to_expire == []


def test_select_next_to_send_still_returns_pending_record():
    pending = {"qid": "q-1", "state": "pending", "asked_count": 0}
    candidate, to_expire = inquiry.select_next_to_send([pending], now=_NOW, max_reasks=2)
    assert candidate is pending
    assert to_expire == []


def test_select_next_to_send_still_returns_asked_record_past_interval_under_cap():
    asked = {
        "qid": "q-2",
        "state": "asked",
        "asked_count": 1,
        "last_asked_at": (_NOW - timedelta(hours=13)).isoformat(),
    }
    candidate, to_expire = inquiry.select_next_to_send([asked], now=_NOW, max_reasks=2)
    assert candidate is asked
    assert to_expire == []


# --- Question wording: CDM-lite + teach-back + anti-confirmation (Task 2) ------


def test_clean_question_rejects_closed_leading_opener():
    assert inquiry._clean_question("Did you consider a different approach here?") is None
    assert inquiry._clean_question("Were you aware this would break the cache?") is None
    assert inquiry._clean_question("Is it intentional that this skips validation?") is None
    assert inquiry._clean_question("Do you think this needs a test?") is None


def test_clean_question_still_rejects_no_question_line():
    assert inquiry._clean_question("This commit changes some validation logic.") is None


def test_clean_question_still_rejects_multiple_question_lines():
    assert inquiry._clean_question("Which files were touched?\n\nWhy did you do this instead?") is None


def test_clean_question_still_rejects_over_length():
    long_q = ("why " * 100) + "?"
    assert inquiry._clean_question(long_q) is None


def test_clean_question_still_rejects_multiple_question_marks():
    assert inquiry._clean_question("Why did you do this, and why now??") is None


def test_clean_question_still_rejects_diff_restating_opener():
    assert inquiry._clean_question("What files did you change in this commit?") is None


def test_clean_question_accepts_a_good_open_probe():
    q = inquiry._clean_question("In d39acc7, what were you weighing when you chose this approach?")
    assert q == "In d39acc7, what were you weighing when you chose this approach?"


def test_fallback_question_names_sha_uses_teach_back_and_is_deterministic():
    q1 = inquiry._fallback_question("d39acc7", "make Location immutable", "src/Location.java")
    q2 = inquiry._fallback_question("d39acc7", "make Location immutable", "src/Location.java")
    assert q1 == q2
    assert "d39acc7" in q1
    assert "src/Location.java" in q1
    assert q1.endswith("?")


def test_fallback_question_three_distinct_templates_reachable():
    # Pick three short shas whose hex value lands on three different
    # residues mod 3.
    shas = {int(s, 16) % 3: s for s in ("0000000", "0000001", "0000002")}
    assert set(shas.keys()) == {0, 1, 2}
    questions = {
        residue: inquiry._fallback_question(sha, "subject", "src/a.py")
        for residue, sha in shas.items()
    }
    assert len(set(questions.values())) == 3


def test_fallback_question_non_hex_sha_falls_back_to_index_zero():
    q = inquiry._fallback_question("zzzzzzz", "subject", "src/a.py")
    assert q.endswith("?")
    assert "zzzzzzz" in q


def test_generate_question_still_falls_back_when_generator_raises():
    def stub(messages):
        raise RuntimeError("boom")

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_still_falls_back_on_unusable_text():
    def stub(messages):
        return "no question mark here"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    assert q.endswith("?")


def test_generate_question_still_falls_back_on_text_not_naming_short_sha():
    def stub(messages):
        return "What were you weighing when you made this change?"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q


def test_generate_question_still_falls_back_on_closed_leading_candidate():
    def stub(messages):
        return "Did you consider the alternative in d39acc7?"

    q = inquiry.generate_question("d39acc7abc123", "subject", "diff", ["a.py"], generate=stub)
    assert "d39acc7" in q
    # the fallback (not the closed candidate) was used
    assert q != "Did you consider the alternative in d39acc7?"


def test_system_prompt_forbids_yes_no_and_names_cdm_lite_probes():
    prompt = inquiry._QUESTION_SYSTEM_PROMPT.lower()
    assert "yes/no" in prompt
    assert "weigh" in prompt
    assert "reject" in prompt
    assert "trip" in prompt


# --- sweep pacing log line (Task 3) ----------------------------------------------


class _EmptyDevIdsStore:
    def list_dev_ids_with_questions(self):
        return []


def test_sweep_due_questions_logs_effective_pacing_values(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "3")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "30")

    asyncio.run(inquiry.sweep_due_questions(_EmptyDevIdsStore(), now=_NOW))

    out = capsys.readouterr().out
    assert "[inquiry] sweep pacing:" in out
    assert "max_open=3" in out
    assert "daily_budget=30" in out


def test_sweep_due_questions_logs_pacing_values_track_env(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "1")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "12")

    asyncio.run(inquiry.sweep_due_questions(_EmptyDevIdsStore(), now=_NOW))

    out = capsys.readouterr().out
    assert "max_open=1" in out
    assert "daily_budget=12" in out
