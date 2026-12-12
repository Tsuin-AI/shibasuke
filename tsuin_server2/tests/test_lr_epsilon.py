"""Epsilon-greedy learning rate: occasional large step to leave a basin.

The default (eps=0) must be byte-identical to the fixed-lr path -- this sits in
the GRPO inner loop, and a schedule that perturbs the baseline would invalidate
every comparison against it.
"""
import pytest

from training.local_pipeline import LrEpsilon


class _Opt:
    """Minimal optimizer stand-in: param_groups is the whole contract."""
    def __init__(self, *lrs):
        self.param_groups = [{"lr": lr} for lr in lrs]


def test_eps_zero_never_deviates_from_the_base_lr():
    s = LrEpsilon(3e-5, eps=0.0)
    assert [s.lr_for_step(i) for i in range(200)] == [3e-5] * 200
    assert s.spikes == 0


def test_eps_one_spikes_every_step():
    s = LrEpsilon(3e-5, eps=1.0, spike=10.0)
    assert s.lr_for_step(0) == pytest.approx(3e-4)
    assert s.spikes == 1


def test_spike_frequency_tracks_epsilon():
    s = LrEpsilon(1e-5, eps=0.1, spike=10.0, seed=0)
    for i in range(1000):
        s.lr_for_step(i)
    assert 60 <= s.spikes <= 140          # ~100 expected, generous band


def test_the_schedule_is_deterministic_for_a_given_seed():
    """Two arms must be comparable step for step, and a result reproducible."""
    # Build the scheduler ONCE and step it -- constructing a fresh one per
    # element makes every entry the same first draw, which is how the first
    # draft of this test compared two constant sequences and "passed" nothing.
    def seq(seed):
        s = LrEpsilon(1e-5, eps=0.2, seed=seed)
        return [s.lr_for_step(i) for i in range(50)]

    a, b, c = seq(7), seq(7), seq(8)
    assert a == b
    assert a != c
    assert len(set(a)) == 2, "eps=0.2 over 50 steps must produce BOTH lrs"


def test_it_uses_its_OWN_rng_not_the_global_one():
    import random
    random.seed(1234)
    before = random.random()
    random.seed(1234)
    s = LrEpsilon(1e-5, eps=0.5, seed=99)
    for i in range(50):
        s.lr_for_step(i)
    assert random.random() == before      # global stream untouched


def test_warmup_suppresses_spikes_entirely():
    s = LrEpsilon(1e-5, eps=1.0, warmup=10)
    assert [s.lr_for_step(i) for i in range(10)] == [1e-5] * 10
    assert s.spikes == 0
    assert s.lr_for_step(10) == pytest.approx(1e-4)


def test_apply_preserves_per_group_lr_RATIOS():
    """The DUS path runs gate params at their own (much larger) lr. A spike
    must scale groups relative to their OWN base, not flatten them."""
    opt = _Opt(3e-5, 1e-2)
    s = LrEpsilon(3e-5, eps=1.0, spike=10.0)
    s.apply(opt, 0)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-1)   # ratio held


def test_apply_returns_to_base_on_a_non_spike_step():
    opt = _Opt(3e-5)
    s = LrEpsilon(3e-5, eps=1.0, spike=10.0)
    s.apply(opt, 0)
    s.eps = 0.0
    s.apply(opt, 1)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)


def test_every_spike_is_recorded():
    s = LrEpsilon(1e-5, eps=1.0)
    for i in range(5):
        s.lr_for_step(i)
    assert s.spikes == 5 and s.spike_steps == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("eps", [-0.1, 1.5])
def test_an_out_of_range_epsilon_raises(eps):
    with pytest.raises(ValueError, match="lr_epsilon"):
        LrEpsilon(1e-5, eps=eps)


def test_a_non_positive_spike_raises():
    with pytest.raises(ValueError, match="lr_spike"):
        LrEpsilon(1e-5, eps=0.1, spike=0.0)
