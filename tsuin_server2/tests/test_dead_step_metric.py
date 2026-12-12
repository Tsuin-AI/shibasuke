"""`dead_step_fraction` must count steps with ZERO ADVANTAGE, not zero reward
spread (quick task 260903-jgb, follow-up).

A "dead" step is one that contributes no gradient. Under group normalisation
that is exactly a step whose rewards are all equal, so the original
reward-std==0 test was correct. Under `TWIN_GRPO_ADV_BASELINE=batch` it stops
being correct: a group whose rollouts all score -1.0 gets a real negative
advantage against the rolling window and DOES train, while the reward-std test
still calls it dead.

That mattered immediately: the batchadv arm reported 25/60 "dead" against the
baseline's 10/60, which reads as the lever failing when it is the metric being
blind to the change the lever makes.

The redefinition is a NO-OP for every previously banked run, because all of them
used group mode, where the two tests coincide -- pinned below.
"""

from __future__ import annotations

import torch

from training.local_pipeline import _grpo_advantage, _step_is_dead


def _uniform(v, n=6):
    return torch.full((n,), float(v))


# --- the equivalence that keeps old runs comparable --------------------------


def test_group_mode_zero_advantage_iff_zero_reward_spread():
    """Every run banked before this change used group mode. If the two tests
    agree there, redefining the metric cannot move a historical number."""
    cases = [
        _uniform(-1.0), _uniform(0.0), _uniform(1.0),
        torch.tensor([0.0, 1.0, 0.5, 0.5, 0.25, 0.75]),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        torch.tensor([-1.0, -1.0, -1.0, -1.0, -1.0, 0.4]),
    ]
    for r in cases:
        adv = _grpo_advantage(r, mode="group", history=[])
        by_reward = float(r.std(unbiased=False)) == 0.0
        assert _step_is_dead(adv) is by_reward, r.tolist()


# --- the case the old metric got wrong ---------------------------------------


def test_batch_mode_uniformly_penalised_group_is_NOT_dead():
    """Six rollouts that all called a tool on a no-tool prompt. Zero reward
    spread, but a real gradient against the window -- the most informative step
    in the run, and the old metric discarded it."""
    r = _uniform(-1.0)
    history = [0.0, 0.5, 1.0, 0.25, 0.75, 1.0, 0.5, 0.0]
    adv = _grpo_advantage(r, mode="batch", history=history)
    assert float(r.std(unbiased=False)) == 0.0, "reward spread is zero by construction"
    assert _step_is_dead(adv) is False


def test_batch_mode_group_matching_the_window_exactly_is_dead():
    """The genuine zero-gradient case under batch mode."""
    hist = [0.5] * 4 + [0.3, 0.7] * 4
    mean = sum(hist) / len(hist)
    adv = _grpo_advantage(_uniform(mean), mode="batch", history=hist)
    assert _step_is_dead(adv) is True


# --- the predicate itself -----------------------------------------------------


def test_exact_zeros_are_dead():
    assert _step_is_dead(torch.zeros(6)) is True


def test_tiny_but_nonzero_advantage_is_not_dead():
    assert _step_is_dead(torch.tensor([1e-4, -1e-4, 0.0, 0.0, 0.0, 0.0])) is False


def test_denormal_noise_is_treated_as_dead():
    """Float error around a true zero must not be counted as a live step."""
    assert _step_is_dead(torch.full((6,), 1e-12)) is True


def test_empty_group_is_dead_and_does_not_raise():
    assert _step_is_dead(torch.tensor([])) is True
