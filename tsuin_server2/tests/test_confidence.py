"""Tests for twin.confidence — coarse, env-tunable confidence bucketing +
hedge-before-generate heuristic (TWN-05/TWN-06, D-05/D-06).
"""

from __future__ import annotations

from twin import confidence


# --- hedge path (TWN-06) ----------------------------------------------------------

def test_hedge_fires_on_sub_floor_corpus_even_with_a_strong_hit():
    counts = {"commits": 1, "feedbacks": 0, "skills": 0}  # total 1 < default floor 3
    hits = [{"source_id": "profile.md", "score": 5}]
    assert confidence.confidence_badge(counts, hits) == ("—", "Don't know yet")


def test_hedge_fires_on_empty_hits_even_with_a_rich_corpus():
    counts = {"commits": 5, "feedbacks": 5, "skills": 5}
    assert confidence.confidence_badge(counts, []) == ("—", "Don't know yet")


# --- graded badges (D-05 vocabulary) -----------------------------------------------

def test_confident_badge_on_two_strong_hits():
    counts = {"commits": 3, "feedbacks": 0, "skills": 0}
    hits = [{"score": 2}, {"score": 3}]
    assert confidence.confidence_badge(counts, hits) == ("🟢", "Confident")


def test_fairly_sure_badge_on_exactly_one_strong_hit():
    counts = {"commits": 3, "feedbacks": 0, "skills": 0}
    hits = [{"score": 2}]
    assert confidence.confidence_badge(counts, hits) == ("🟡", "Fairly sure")


def test_fairly_sure_badge_on_two_or_more_weak_hits():
    counts = {"commits": 3, "feedbacks": 0, "skills": 0}
    hits = [{"score": 1}, {"score": 1}]
    assert confidence.confidence_badge(counts, hits) == ("🟡", "Fairly sure")


def test_tentative_badge_on_a_single_weak_hit():
    counts = {"commits": 3, "feedbacks": 0, "skills": 0}
    hits = [{"score": 1}]
    assert confidence.confidence_badge(counts, hits) == ("🔴", "Tentative")


# --- tunability: thresholds are env-driven, not hard-coded magic numbers -----------

def test_min_viable_corpus_env_override_changes_the_outcome(monkeypatch):
    counts = {"commits": 2, "feedbacks": 0, "skills": 0}  # below default floor 3
    hits = [{"score": 5}]
    assert confidence.confidence_badge(counts, hits) == ("—", "Don't know yet")

    monkeypatch.setenv("TWIN_MIN_VIABLE_CORPUS", "2")
    emoji, label = confidence.confidence_badge(counts, hits)
    assert (emoji, label) != ("—", "Don't know yet")


def test_strong_hit_env_override_changes_the_outcome(monkeypatch):
    counts = {"commits": 3, "feedbacks": 0, "skills": 0}
    hits = [{"score": 1}]
    assert confidence.confidence_badge(counts, hits) == ("🔴", "Tentative")

    monkeypatch.setenv("TWIN_STRONG_HIT", "1")
    assert confidence.confidence_badge(counts, hits) == ("🟡", "Fairly sure")
