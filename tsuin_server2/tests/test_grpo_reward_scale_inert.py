"""Pin the scale-invariance `_grpo_advantage`'s docstring claims.

The claim is that under `group` mode, multiplying every reward by k leaves the
advantage unchanged -- so the ABSOLUTE size of a reward ladder is inert and only
its SHAPE reaches the gradient. That is load-bearing: it means tuning a ladder's
magnitude is wasted effort, and it means a ladder redesign only counts if it
changes relative spacing.

It is a claim about a REGIME, not an identity, because eps is added rather than
scaled: adv_k = k(r-mean)/(k*std + eps), so the relative error is ~eps/(k*std).
These tests pin both the invariance and the floor where it fails.
"""
import pytest

torch = pytest.importorskip("torch")

from training.local_pipeline import _grpo_advantage, _step_is_dead

LADDER = [1.0, 0.6, 0.3, 0.0]


def _adv(vals, mode="group", history=None):
    return _grpo_advantage(torch.tensor(vals, dtype=torch.float64), mode, history)


def _maxdev(a, b):
    return float((a - b).abs().max())


EPS = 1e-8  # _grpo_advantage's additive epsilon


@pytest.mark.parametrize("k", [1e-3, 0.5, 2.0, 1e3, 1e6])
def test_scaling_every_reward_is_inert(k):
    """Asserted against the PREDICTED error rather than a magic tolerance.

    adv_k = k(r-mean)/(k*std + eps), so the deviation from adv_1 is bounded by
    ~eps/(k*std) times the advantage's own magnitude. A fixed 1e-6 tolerance
    failed here at k=1e-3 -- not because the invariance broke but because the
    tolerance was tighter than the arithmetic allows. Pin the model instead, so
    this test fails only if the RELATIONSHIP changes."""
    base = _adv(LADDER)
    std = float(torch.tensor(LADDER, dtype=torch.float64).std(unbiased=False))
    # BOTH sides carry an eps error, and at large k the RESIDUAL is dominated by
    # the k=1 baseline's own eps/std -- not by the scaled arm's, which vanishes.
    # Bounding only the scaled arm made k=1e3 and k=1e6 "fail" an invariance
    # that was in fact holding to 4e-8.
    predicted = EPS * (1.0 / (k * std) + 1.0 / std) * float(base.abs().max())
    assert _maxdev(_adv([v * k for v in LADDER]), base) <= 10 * predicted + 1e-12


@pytest.mark.parametrize("b", [-50.0, 0.25, 100.0])
def test_offsetting_every_reward_is_inert(b):
    assert _maxdev(_adv([v + b for v in LADDER]), _adv(LADDER)) < 1e-6


def test_any_affine_map_is_inert():
    """a*r + b -- the general case of the two above, together."""
    assert _maxdev(_adv([0.5 * v + 0.5 for v in LADDER]), _adv(LADDER)) < 1e-6


@pytest.mark.parametrize("ladder", [
    [1.0, 0.9, 0.4, 0.0],    # gaps 0.4/0.3/0.3 -> 0.1/0.5/0.4
    [1.0, 0.3, 0.15, 0.0],   # top rung pulled away
    [1.0, 0.5, 0.5, 0.0],    # middle squashed flat
])
def test_non_affine_reshaping_DOES_change_the_advantage(ladder):
    """The converse, so the invariance test above cannot pass vacuously."""
    assert _maxdev(_adv(ladder), _adv(LADDER)) > 0.1


def test_invariance_fails_once_eps_dominates():
    """eps is ADDITIVE, so scaling DOWN far enough breaks it. Relative error is
    ~eps/(k*std); with std~0.37 that is ~10% at k=1e-6, not the ~0 the
    docstring's unqualified wording would suggest."""
    assert _maxdev(_adv([v * 1e-7 for v in LADDER]), _adv(LADDER)) > 0.1


def test_an_exactly_flat_group_is_inert_and_dead_at_every_scale():
    for k in (1.0, 1e6, 1e-6):
        adv = _adv([0.5 * k] * 4)
        assert float(adv.abs().max()) == 0.0
        assert _step_is_dead(adv)


def test_batch_mode_is_inert_only_if_the_history_is_scaled_too():
    hist = [0.1 * i for i in range(12)]
    k = 100.0
    both = _adv([v * k for v in LADDER], "batch", [h * k for h in hist])
    assert _maxdev(both, _adv(LADDER, "batch", hist)) < 1e-6

    # Rescaling the ladder MID-RUN leaves stale unscaled rewards in the rolling
    # window, and the baseline is then meaningless.
    mixed = _adv([v * k for v in LADDER], "batch", hist)
    assert _maxdev(mixed, _adv(LADDER, "batch", hist)) > 1.0
