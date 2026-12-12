"""Tests for twin.retrieval — keyword-overlap retrieval + claim-level
source attribution (TWN-04). Uses a fake CorpusStore so no real corpus is
touched (retrieval must read exclusively through the store interface).
"""

from __future__ import annotations

from twin.retrieval import _tokens, retrieve, score_source


class _FakeStore:
    def __init__(self, profile=None, skills=None, rows=None):
        self._profile = profile
        self._skills = skills or {}
        self._rows = rows or []

    def read_profile(self, dev_id):
        return self._profile

    def list_skills(self, dev_id):
        return list(self._skills.keys())

    def read_skill(self, dev_id, name):
        return self._skills.get(name)

    def list_training_rows(self, dev_id):
        return self._rows


# --- _tokens / score_source -----------------------------------------------------

def test_tokens_lowercases_splits_and_drops_short_tokens():
    assert _tokens("Refactor Auth: is-it OK?") == {"refactor", "auth"}


def test_score_source_counts_distinct_query_terms_present():
    q = {"deploy", "runbook"}
    assert score_source(q, "the deploy runbook covers rollback steps") == 2
    assert score_source(q, "no overlap here") == 0
    # Repeats of the same term don't inflate the score beyond distinct-term count.
    assert score_source(q, "deploy deploy deploy") == 1


# --- retrieve: source_id formatting ----------------------------------------------

def test_retrieve_returns_profile_skill_and_commit_source_ids():
    store = _FakeStore(
        profile="I deploy using the runbook process.",
        skills={"deploy-runbook": "Steps to deploy safely using the runbook."},
        rows=[{"commit_sha": "abc1234567", "feedback": {"free_text": "deploy runbook fix"}}],
    )
    hits = retrieve("demo-dev", "how do you deploy with the runbook?", store)
    source_ids = {h["source_id"] for h in hits}
    assert "profile.md" in source_ids
    assert "skill:deploy-runbook" in source_ids
    assert "commit:abc1234" in source_ids  # first 7 chars of commit_sha


# --- retrieve: ordering + top_k cap -----------------------------------------------

def test_retrieve_orders_by_descending_score():
    store = _FakeStore(
        profile="deploy",
        skills={"a": "deploy runbook"},
        rows=[{"commit_sha": "0000000000", "feedback": {"free_text": "runbook"}}],
    )
    hits = retrieve("demo-dev", "deploy runbook", store, top_k=10)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0]["source_id"] == "skill:a"
    assert hits[0]["score"] == 2


def test_retrieve_caps_at_top_k():
    store = _FakeStore(
        profile="deploy runbook",
        skills={"a": "deploy runbook", "b": "deploy runbook", "c": "deploy runbook"},
        rows=[],
    )
    hits = retrieve("demo-dev", "deploy runbook", store, top_k=2)
    assert len(hits) == 2


# --- retrieve: empty on zero overlap ----------------------------------------------

def test_retrieve_returns_empty_on_zero_overlap():
    store = _FakeStore(profile="completely unrelated content", skills={}, rows=[])
    assert retrieve("demo-dev", "deploy runbook", store) == []


def test_retrieve_skips_missing_profile_and_empty_feedback():
    store = _FakeStore(
        profile=None,
        skills={},
        rows=[{"commit_sha": "aaaaaaaaaa", "feedback": {}}],
    )
    assert retrieve("demo-dev", "anything", store) == []
