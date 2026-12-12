"""Tests for training.reward_validate -- pre-PPO reward validation harness
(D-05, TRN-04, RESEARCH.md Pattern 4).

Uses a lambda-backed Reward stub (no real embedding model needed) and
synthetic rows built via capture.chatml.build_training_row -- the same
row-construction function the real corpus uses -- so the messages[]/
feedback shape exercised here matches the real schema (mirrors
test_dataset_builder.py's convention).
"""

from __future__ import annotations

import pytest

from capture.chatml import build_training_row
from training.reward import Reward
from training import reward_validate


class _LambdaReward(Reward):
    """A Reward whose score() is an injected function -- lets tests script
    exact reward behavior (well-behaved, constant, or broken-identity)."""

    def __init__(self, fn):
        self._fn = fn

    def score(self, hypothesis: str, accepted: str) -> float:
        return self._fn(hypothesis, accepted)


def _row(twin_hypothesis: str, developer_feedback: str, commit_sha: str = "sha1") -> dict:
    return build_training_row(
        dev_id="demo-dev",
        dev_name="Alex",
        repo="demo-repo",
        commit_sha=commit_sha,
        diff_or_summary="diff",
        twin_think="reasoning",
        twin_hypothesis=twin_hypothesis,
        developer_feedback=developer_feedback,
        structured_fields=None,
        diff_depth="truncated",
    )


def _well_behaved_score(hypothesis: str, accepted: str) -> float:
    return 1.0 if hypothesis == accepted else 0.3


# --- well-behaved reward ------------------------------------------------------------

def test_well_behaved_reward_passes():
    rows = [
        _row("a rough guess", "the accepted text", commit_sha="sha1"),
        _row("another guess", "final accepted text", commit_sha="sha2"),
    ]
    r = _LambdaReward(_well_behaved_score)

    result = reward_validate.validate_reward(r, rows)

    assert result["passed"] is True
    assert result["pass_rate"]["identity_near_1"] == 1.0
    assert result["pass_rate"]["twin_vs_truth_lower_than_truth_vs_truth"] == 1.0


# --- degenerate constant reward: passes identity, fails twin-vs-truth ---------------

def test_constant_max_reward_fails_twin_vs_truth_check_without_blocking():
    rows = [
        _row("a rough guess", "the accepted text", commit_sha="sha1"),
        _row("another guess", "final accepted text", commit_sha="sha2"),
    ]
    r = _LambdaReward(lambda h, a: 1.0)  # always maximal -- can't tell hyp from truth

    result = reward_validate.validate_reward(r, rows)

    assert result["passed"] is True  # identity_near_1 still 1.0 -- doesn't block
    assert result["pass_rate"]["twin_vs_truth_lower_than_truth_vs_truth"] == 0.0


# --- broken-identity reward: triggers the blocking failure --------------------------

def test_identity_broken_reward_triggers_blocking_failure():
    rows = [
        _row("a rough guess", "the accepted text", commit_sha="sha1"),
        _row("another guess", "final accepted text", commit_sha="sha2"),
    ]
    r = _LambdaReward(lambda h, a: 0.1)  # never recognizes even an exact match

    with pytest.raises(ValueError, match="pre-PPO sanity gate"):
        reward_validate.validate_reward(r, rows)


def test_block_if_invalid_raises_on_broken_identity():
    rows = [_row("guess", "truth", commit_sha="sha1")]
    r = _LambdaReward(lambda h, a: 0.0)

    with pytest.raises(ValueError):
        reward_validate.block_if_invalid(r, rows)


def test_block_if_invalid_returns_pass_rate_on_success():
    rows = [_row("guess", "truth", commit_sha="sha1")]
    r = _LambdaReward(_well_behaved_score)

    result = reward_validate.block_if_invalid(r, rows)

    assert result["passed"] is True


# --- twin_hyp extraction reuses the existing splitter (no duplicated logic) ---------

def test_twin_hyp_is_extracted_via_existing_splitter():
    # An "echo" reward that only returns 1.0 for an exact string match proves
    # the extracted twin_hyp is the bare hypothesis text (think block stripped),
    # not the raw "<think>...</think>\n\n{hypothesis}" turn content.
    rows = [_row("the extracted hypothesis text", "the extracted hypothesis text", commit_sha="sha1")]
    r = _LambdaReward(lambda h, a: 1.0 if h == a else 0.0)

    result = reward_validate.validate_reward(r, rows)

    assert result["pass_rate"]["twin_vs_truth_lower_than_truth_vs_truth"] == 0.0
    # (twin_hyp == truth here by construction, so twin_vs_truth == truth_vs_truth
    # == 1.0 -- proving the splitter recovered the bare hypothesis, not the
    # "<think>...</think>\n\n" wrapped raw turn content, which would never
    # exact-match the plain developer_feedback string.)


def test_validate_reward_raises_on_empty_rows():
    r = _LambdaReward(_well_behaved_score)
    with pytest.raises(ValueError):
        reward_validate.validate_reward(r, [])
