"""Pre-PPO reward validation harness (D-05, TRN-04, RESEARCH.md Pattern 4).

No pre-flight reward-validation harness exists elsewhere in this codebase
(03-PATTERNS.md "No Analog Found") -- this operationalizes the "How to
Evaluate Reward Models for RLHF" (arxiv 2410.14872) guidance of checking
proxy-reward vs. ground-truth correlation *before* spending GPU time on
training, which is precisely the discipline the reference training script
skipped (Pitfall 4: an unvalidated reward can be gamed without the reward
score revealing anything wrong).

Two sanity checks are run per row, using the training corpus's own
(twin hypothesis, developer feedback) pairs as known-good/known-bad
examples:

  - identity_near_1: reward(truth, truth) is close to 1 -- the reward
    recognizes an exact match as maximally similar.
  - twin_vs_truth_lower_than_truth_vs_truth: reward(twin_hyp, truth) is
    strictly lower than reward(truth, truth) -- the reward can tell the
    twin's original (imperfect) hypothesis apart from the ground truth.

validate_reward aggregates pass-rates for both checks but only BLOCKS
(raises) on identity_near_1 falling below `identity_threshold` -- a broken
identity check means the reward is fundamentally untrustworthy. A low
twin_vs_truth pass-rate (e.g. from a degenerate constant-output reward)
is still surfaced in the returned pass_rate dict for the operator to
notice, per Pattern 4.

block_if_invalid is the thin pre-flight gate the PPO stage (03-05) calls
before its training loop starts -- PPO dispatch must not proceed if this
raises.
"""

from __future__ import annotations

from capture.inference import _split_think_and_hypothesis
from training.reward import Reward


def validate_reward(
    reward: Reward, rows: list[dict], identity_threshold: float = 0.95
) -> dict:
    """Run the Pattern 4 sanity checks against `rows` (CorpusStore.list_training_rows
    -shaped rows). Returns {"passed": bool, "pass_rate": {check_name: float}}.

    Raises ValueError if identity_near_1's pass-rate falls below
    `identity_threshold` -- this is the blocking failure that must stop
    PPO dispatch (guards reward hacking, TRN-04).
    """
    if not rows:
        raise ValueError(
            "validate_reward: rows is empty -- cannot sanity-check the reward "
            "without at least one training row (identity/twin-vs-truth checks "
            "need real (twin_hypothesis, developer_feedback) pairs)."
        )

    checks = {"identity_near_1": [], "twin_vs_truth_lower_than_truth_vs_truth": []}
    for row in rows:
        truth = row["feedback"]["free_text"]
        _, twin_hyp = _split_think_and_hypothesis(row["messages"][2]["content"])

        truth_vs_truth = reward.score(truth, truth)
        twin_vs_truth = reward.score(twin_hyp, truth)

        checks["identity_near_1"].append(truth_vs_truth > identity_threshold)
        checks["twin_vs_truth_lower_than_truth_vs_truth"].append(
            twin_vs_truth < truth_vs_truth
        )

    pass_rate = {name: sum(results) / len(results) for name, results in checks.items()}
    passed = pass_rate["identity_near_1"] >= identity_threshold

    if not passed:
        raise ValueError(
            "Reward failed its pre-PPO sanity gate: identity_near_1 pass rate "
            f"{pass_rate['identity_near_1']:.2f} is below threshold "
            f"{identity_threshold}. PPO must not dispatch until the reward is "
            "fixed -- an unvalidated reward is the reward-hacking risk this "
            "gate exists to catch (TRN-04, RESEARCH.md Pattern 4/Pitfall 4)."
        )

    return {"passed": passed, "pass_rate": pass_rate}


def block_if_invalid(
    reward: Reward, rows: list[dict], identity_threshold: float = 0.95
) -> dict:
    """Pre-flight gate the PPO stage (03-05) calls immediately before its
    training loop starts. Thin wrapper around validate_reward -- raises
    ValueError (propagated) if the reward fails its sanity checks, which
    the PPO stage must treat as "do not dispatch"."""
    return validate_reward(reward, rows, identity_threshold=identity_threshold)
