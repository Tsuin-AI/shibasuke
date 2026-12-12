"""Tests for the GRPO KL estimator (quick task 260902-sjs).

The loop used the k1 form `logp_policy - logp_ref` both as the logged KL and as
the loss term. k1 is unbiased for KL but unbounded below (observed negative on
22-29 of 60 steps across three runs, mean -0.53) and -- the reason it matters --
its gradient w.r.t. theta is `grad log p`, whose expectation under the sampling
policy is ZERO. So it applied no KL constraint while adding gradient noise.

These tests pin the k3 replacement: k3 = exp(r) - r - 1 with r = logp_ref -
logp_policy. GPU-free; CPU tensors only, no model is loaded.
"""

from __future__ import annotations

import math

import pytest
import torch

from training.local_pipeline import _kl_k3


def _k1(logp, logref):
    """The estimator being replaced, kept here so the contrast is executable."""
    return logp - logref


# --- the property k1 violates -----------------------------------------------


def test_k3_is_zero_when_policy_equals_reference():
    lp = torch.tensor(-12.5)
    assert _kl_k3(lp, lp.clone()).abs().item() < 1e-6


@pytest.mark.parametrize("r", [-8.0, -3.0, -1.0, -0.1, 0.1, 1.0, 3.0, 8.0])
def test_k3_is_strictly_positive_off_zero(r):
    logp = torch.tensor(0.0)
    logref = torch.tensor(r)  # r = logref - logp
    assert _kl_k3(logp, logref).item() > 0.0


def test_k1_goes_negative_exactly_where_k3_does_not():
    """Regression witness for the observed defect: half of a symmetric sweep of
    log-ratios drives k1 below zero; k3 stays non-negative throughout."""
    logp = torch.tensor(0.0)
    ks1, ks3 = [], []
    for r in [x * 0.5 for x in range(-8, 9)]:
        logref = torch.tensor(r)
        ks1.append(_k1(logp, logref).item())
        ks3.append(_kl_k3(logp, logref).item())
    assert min(ks1) < 0.0, "k1 should go negative -- that is the bug being fixed"
    assert min(ks3) >= 0.0, "k3 must never be negative"
    assert sum(1 for v in ks1 if v < 0) == 8


# --- the property that makes k1 useless as a loss term ----------------------


def test_k1_gradient_is_constant_and_carries_no_restoring_force():
    """d k1 / d logp == 1 for every r. It does not depend on how far the policy
    has drifted, which is why its expectation under the policy is zero."""
    for r in (-3.0, 0.0, 3.0):
        logp = torch.tensor(0.0, requires_grad=True)
        _k1(logp, torch.tensor(r)).backward()
        assert logp.grad.item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "r,expect_sign",
    [(3.0, -1.0), (0.5, -1.0), (-0.5, 1.0), (-3.0, 1.0)],
)
def test_k3_gradient_restores_toward_the_reference(r, expect_sign):
    """d k3 / d logp = 1 - exp(r). Policy below the reference (r>0) -> negative
    gradient, so raising logp lowers the penalty; policy above (r<0) -> positive.
    A genuine restoring force, which k1 has none of."""
    logp = torch.tensor(0.0, requires_grad=True)
    _kl_k3(logp, torch.tensor(r)).backward()
    g = logp.grad.item()
    assert math.copysign(1.0, g) == expect_sign
    assert g == pytest.approx(1.0 - math.exp(r), rel=1e-5)


def test_k3_gradient_is_zero_at_the_reference():
    logp = torch.tensor(0.0, requires_grad=True)
    _kl_k3(logp, torch.tensor(0.0)).backward()
    assert logp.grad.item() == pytest.approx(0.0, abs=1e-6)


# --- numerical safety at sequence level -------------------------------------


def test_k3_stays_finite_for_extreme_log_ratios():
    """logp here is a SEQUENCE-summed log-prob, so r can be large -- exp(r)
    would overflow without the clamp. Must stay finite, never inf/nan."""
    for r in (-500.0, -50.0, 50.0, 500.0):
        v = _kl_k3(torch.tensor(0.0), torch.tensor(r))
        assert torch.isfinite(v).all(), f"k3 not finite at r={r}"
        assert v.item() >= 0.0


def test_k3_clamp_still_grows_monotonically_up_to_the_bound():
    prev = -1.0
    for r in (0.5, 1.0, 2.0, 4.0, 8.0):
        v = _kl_k3(torch.tensor(0.0), torch.tensor(r)).item()
        assert v > prev
        prev = v


# --- statistical sanity ------------------------------------------------------


def test_k3_is_an_unbiased_estimator_of_kl_for_a_known_pair():
    """Sample from p, average k3, compare to the analytic KL(p||q) for two
    categorical distributions. k1's mean also converges to KL -- the point of
    this test is that k3 gets there with far less spread."""
    torch.manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.4, 0.4, 0.15, 0.05])
    kl_true = (p * (p / q).log()).sum().item()

    idx = torch.multinomial(p, 40000, replacement=True)
    logp, logq = p.log()[idx], q.log()[idx]
    est3 = _kl_k3(logp, logq)
    est1 = _k1(logp, logq)

    assert est3.mean().item() == pytest.approx(kl_true, abs=0.01)
    assert est1.mean().item() == pytest.approx(kl_true, abs=0.01)
    assert est3.std().item() < est1.std().item(), "k3 must be the lower-variance estimator"
