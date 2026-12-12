"""The `sharp` rung profile, and the limit on what ANY reshaping can do.

Reward scale is inert under GRPO's within-group normalisation
(tests/test_grpo_reward_scale_inert.py), so the only reward lever that reaches
the gradient is a NON-AFFINE one. `sharp` is that lever. These tests pin both
that it is genuinely non-affine and the boundary where it cannot help.
"""
import pytest

torch = pytest.importorskip("torch")

from training.reward import _CALL_SHAPED_RUNGS, _RUNG_PROFILES, _TOOL_CALL_RUNGS, tool_call_rungs
from training.local_pipeline import _grpo_advantage


def _adv(vals):
    return _grpo_advantage(torch.tensor(vals, dtype=torch.float64), "group")


def test_default_profile_is_the_untouched_ladder(monkeypatch):
    monkeypatch.delenv("TWIN_GRPO_RUNG_PROFILE", raising=False)
    assert tool_call_rungs() is _TOOL_CALL_RUNGS


def test_unknown_profile_raises_rather_than_falling_back(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_RUNG_PROFILE", "sharpe")
    with pytest.raises(ValueError, match="must be one of"):
        tool_call_rungs()


def test_sharp_preserves_the_ORDER_of_every_rung():
    """The ranking arguments in reward.py (unoffered below nameless,
    strict_malformed below lenient) must survive the reshaping."""
    d, sh = _TOOL_CALL_RUNGS, _RUNG_PROFILES["sharp"]
    assert sorted(d, key=d.get) == sorted(sh, key=sh.get)


def test_sharp_leaves_the_target_and_the_penalties_alone():
    sh = _RUNG_PROFILES["sharp"]
    assert sh["strict"] == 1.0
    assert sh["fabricated"] == -1.0
    assert sh["nothing"] == 0.0


def test_sharp_is_NOT_an_affine_map_of_the_default():
    """If it were affine it would be INERT, and the whole exercise pointless."""
    d, sh = _TOOL_CALL_RUNGS, _RUNG_PROFILES["sharp"]
    keys = ["nothing", "refusal", "lenient", "strict"]
    base = _adv([d[k] for k in keys])
    assert float((_adv([sh[k] for k in keys]) - base).abs().max()) > 0.1


def test_sharp_widens_the_near_miss_to_strict_distinction():
    """A group spanning refusal / lenient / strict: the normalised distance
    between the near-miss and the target grows."""
    d, sh = _TOOL_CALL_RUNGS, _RUNG_PROFILES["sharp"]
    keys = ["refusal", "lenient", "strict", "strict"]
    gap = lambda t: float(_adv([t[k] for k in keys])[2] - _adv([t[k] for k in keys])[1])
    assert gap(sh) > gap(d)


def test_reshaping_CANNOT_help_a_two_valued_group():
    """The hard limit. Any group landing on exactly two distinct rungs
    normalises to the same advantages under ANY order-preserving ladder, so
    reshaping is inert there -- it only acts on 3+ valued groups. Stated as a
    test so nobody expects the lever to be bigger than it is."""
    d, sh = _TOOL_CALL_RUNGS, _RUNG_PROFILES["sharp"]
    keys = ["lenient", "strict", "strict", "lenient"]
    a, b = _adv([d[k] for k in keys]), _adv([sh[k] for k in keys])

    # NOT exactly zero, and the residual is arithmetic rather than signal:
    # _grpo_advantage adds eps=1e-8 to std, and the two ladders have different
    # stds (0.25 vs 0.375), so the bound is eps*|1/s_d - 1/s_sh| ~ 1.3e-8. A
    # tolerance tighter than that fails on the epsilon, not on the property --
    # the same trap as tests/test_grpo_reward_scale_inert.py. Assert the bound.
    s_d = float(torch.tensor([d[k] for k in keys], dtype=torch.float64).std(unbiased=False))
    s_sh = float(torch.tensor([sh[k] for k in keys], dtype=torch.float64).std(unbiased=False))
    predicted = 1e-8 * abs(1.0 / s_d - 1.0 / s_sh)
    assert float((a - b).abs().max()) <= 10 * predicted

    # And the advantages themselves are the SAME +-1 pattern -- which is the
    # actual claim: reshaping buys nothing on a two-valued group.
    assert [round(v) for v in a.tolist()] == [round(v) for v in b.tolist()] == [-1, 1, 1, -1]


# --- `raised`: sharp's opposite sign ---------------------------------------
# sharp FAILED in the direction that identifies the axis (near-miss share
# 2.5-5% -> 20%, natural strict 18-21 -> 9/24), so raised moves the near-miss
# band the other way: away from silence rather than toward it.


def test_raised_preserves_the_order_of_every_rung():
    d, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["raised"]
    assert sorted(d, key=d.get) == sorted(ra, key=ra.get)


def test_raised_leaves_the_SILENCE_axis_untouched():
    """nothing/refusal/fabricated are a different axis from the envelope.
    Lifting them too would confound the two effects."""
    d, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["raised"]
    for k in ("nothing", "refusal", "fabricated", "strict"):
        assert ra[k] == d[k]


def test_raised_widens_the_gap_to_silence_and_narrows_the_gap_to_strict():
    """The deliberate trade, stated as a test so it cannot be forgotten when
    reading the result: if near-miss share falls but strict does not rise, the
    narrowed pull toward the target is the explanation."""
    d, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["raised"]
    assert ra["lenient"] - ra["nothing"] > d["lenient"] - d["nothing"]
    assert ra["strict"] - ra["lenient"] < d["strict"] - d["lenient"]


def test_sharp_and_raised_are_mirror_images_around_the_default():
    d, sh, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["sharp"], _RUNG_PROFILES["raised"]
    to_strict = lambda t: t["strict"] - t["lenient"]
    to_silence = lambda t: t["lenient"] - t["nothing"]
    assert to_strict(sh) > to_strict(d) > to_strict(ra)
    assert to_silence(sh) < to_silence(d) < to_silence(ra)


def test_raised_is_NOT_an_affine_map_of_the_default():
    d, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["raised"]
    keys = ["nothing", "refusal", "lenient", "strict"]
    assert float((_adv([ra[k] for k in keys]) - _adv([d[k] for k in keys])).abs().max()) > 0.1


def test_every_call_shaped_rung_moved_and_nothing_else_did():
    """Assert the mechanism touched exactly what it claims to touch."""
    d, ra = _TOOL_CALL_RUNGS, _RUNG_PROFILES["raised"]
    moved = {k for k in d if d[k] != ra[k]}
    assert moved == set(_CALL_SHAPED_RUNGS)


def test_raised_profile_is_selectable(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_RUNG_PROFILE", "raised")
    assert tool_call_rungs()["lenient"] == 0.75
