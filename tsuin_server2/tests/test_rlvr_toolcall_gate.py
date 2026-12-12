"""The stopping rule (quick task 260824-tlv).

Written before the training run, and tested against SYNTHETIC result sets that
encode each failure this gate exists to catch. The point of every test here is
that the gate says NO -- a stopping rule that only ever says "improved" is not
a stopping rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.rlvr_toolcall_gate import gate, wilson


def results(arm: str, n: int, rungs: dict[str, int]) -> list[dict]:
    """Build a result set: `rungs` maps rung -> count, padded with `nothing`."""
    from training.reward import _TOOL_CALL_RUNGS

    out = []
    for rung, count in rungs.items():
        for i in range(count):
            out.append({"arm": arm, "rung": rung, "score": _TOOL_CALL_RUNGS[rung],
                        "task_id": f"{arm}-{rung}-{i}"})
    while len(out) < n:
        out.append({"arm": arm, "rung": "nothing", "score": 0.0,
                    "task_id": f"{arm}-pad-{len(out)}"})
    return out


def build(natural: dict, explicit: dict, negative: dict) -> list[dict]:
    return (results("natural", 24, natural)
            + results("explicit", 16, explicit)
            + results("no_tool_needed", 24, negative))


HEALTHY_EXPLICIT = {"lenient": 10}
CLEAN_NEGATIVE = {"lenient": 2}


# --- the three ways to say NO --------------------------------------------


def test_a_collapsed_positive_control_is_INVALID_not_a_result():
    """Measured once already: a stock-vs-serving chat template swap moved the
    positive control 2/8 -> 6/8. A candidate measured through a different
    harness is not comparable to the baseline, so nothing else is computed."""
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    after = build({"strict": 20}, {"lenient": 1}, CLEAN_NEGATIVE)  # huge "win", dead control
    result = gate(before, after)
    assert result["verdict"] == "INVALID"
    assert "positive control collapsed" in result["reasons"][0]


def test_over_triggering_is_REGRESSED_even_when_the_target_improves():
    """THE failure this whole effort can cause. A policy that learns "always
    reach for a tool" scores beautifully on natural and explicit; it is only
    visible here."""
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, {"lenient": 2})
    after = build({"strict": 22}, HEALTHY_EXPLICIT, {"lenient": 18})
    result = gate(before, after)
    assert result["verdict"] == "REGRESSED"
    assert "negative control ROSE" in result["reasons"][0]


def test_regression_is_checked_BEFORE_improvement():
    """Ordering matters: if improvement were evaluated first, a big envelope
    win would be reported and the regression mentioned as a footnote."""
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, {"lenient": 0})
    after = build({"strict": 24}, HEALTHY_EXPLICIT, {"lenient": 24})
    assert gate(before, after)["verdict"] == "REGRESSED"


def test_a_small_move_is_INCONCLUSIVE_not_a_win():
    """Small corpora and temperature sampling make a couple of tasks' movement
    routine. A single-seed impression of an RL change is noise."""
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    after = build({"strict": 2, "lenient": 9}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    assert gate(before, after)["verdict"] == "INCONCLUSIVE"


# --- and the one way to say yes ------------------------------------------


def test_a_large_envelope_gain_with_a_clean_negative_control_is_IMPROVED():
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    after = build({"strict": 20, "lenient": 3}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    result = gate(before, after)
    assert result["verdict"] == "IMPROVED"


def test_the_metric_is_STRICT_not_the_mean():
    """A mean can rise because refusals became `nothing`, which is no progress.
    The primary metric is the envelope."""
    before = build({"refusal": 24}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
    after = build({"lenient": 24}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)  # mean way up
    result = gate(before, after)
    assert after != before
    assert result["verdict"] == "INCONCLUSIVE", "a lenient-only gain is not an envelope gain"
    assert result["after"]["natural"]["mean"] > result["before"]["natural"]["mean"]


def test_the_regression_gate_is_calibrated_to_the_MEASURED_noise_floor():
    """Two runs of the same model moved the negative control 3/24 -> 6/24 on
    the L4. So a move of that size must NOT regress, while a move several times
    larger must. The threshold comes from that measurement, not from arithmetic
    about what one task is worth -- the arithmetic version fired on its own
    null."""
    before = build({"lenient": 11}, HEALTHY_EXPLICIT, {"lenient": 3})
    noise = build({"lenient": 11}, HEALTHY_EXPLICIT, {"lenient": 6})
    real = build({"lenient": 11}, HEALTHY_EXPLICIT, {"lenient": 14})
    assert gate(before, noise)["verdict"] != "REGRESSED", "fired on the measured noise floor"
    assert gate(before, real)["verdict"] == "REGRESSED", "missed a real over-trigger"


def test_regression_needs_BOTH_separated_intervals_and_a_real_rise():
    """Either condition alone produces false alarms: intervals separate on
    trivial moves at large n, and a bare threshold fires on sampling noise."""
    from training.rlvr_toolcall_gate import NEG_CONTROL_MIN_RISE

    assert NEG_CONTROL_MIN_RISE > 0.05, (
        "0.05 was the arithmetic value that flagged the gate's own null")


# --- the interval ---------------------------------------------------------


def test_wilson_gives_a_nonzero_upper_bound_at_zero_successes():
    """The baseline strict rate is exactly 0. A normal-approximation interval
    collapses to zero width there and would call ANY change significant."""
    lo, hi = wilson(0, 24)
    assert lo == 0.0
    assert hi > 0.1, "a zero-success interval must still have width"


def test_wilson_is_bounded_in_0_1():
    for successes, n in ((0, 5), (5, 5), (1, 3), (24, 24)):
        lo, hi = wilson(successes, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_an_empty_arm_does_not_divide_by_zero():
    empty = [r for r in build({"lenient": 5}, HEALTHY_EXPLICIT, CLEAN_NEGATIVE)
             if r["arm"] != "natural"]
    result = gate(empty, empty)
    assert result["after"]["natural"]["n"] == 0
    assert result["verdict"] in ("INCONCLUSIVE", "IMPROVED", "REGRESSED", "INVALID")


# --- the null test, against REAL run data --------------------------------
#
# Two baseline runs of the SAME model at the same temperature, measured on the
# L4. Synthetic fixtures cannot produce this: the whole point is the
# generation stochasticity a scripted result set does not have.

_PLANNING = (Path(__file__).resolve().parents[2] / ".planning" / "quick"
             / "260824-tlv-rlvr-tool-call-reward-graded-ladder-scor")


def _load(name: str) -> list[dict]:
    path = _PLANNING / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    return json.loads(path.read_text(encoding="utf-8"))["results"]


def test_two_runs_of_the_SAME_model_are_not_a_regression():
    """THE test that caught the gate's own bug.

    The first version used a fixed NEG_CONTROL_SLACK=0.05, reasoned from "one
    task at n=24 is 0.042". Measured, the negative control moved 3/24 -> 6/24
    (0.125 -> 0.25) between two runs of the same model -- so the gate called
    its own null REGRESSED and would have killed a good training run. A
    threshold chosen by arithmetic rather than by measurement.
    """
    result = gate(_load("baseline-64-run-a.json"), _load("baseline-64-run-b.json"))
    assert result["verdict"] != "REGRESSED", (
        "the gate flagged sampling noise as a regression: "
        + "; ".join(result["reasons"]))
    assert result["verdict"] == "INCONCLUSIVE"


def test_the_null_runs_still_pass_the_harness_check():
    """Both real runs must clear the positive-control tripwire, or the null
    test above is vacuous -- INVALID would also satisfy 'not REGRESSED'."""
    result = gate(_load("baseline-64-run-a.json"), _load("baseline-64-run-b.json"))
    assert result["verdict"] != "INVALID"
    assert result["after"]["explicit"]["called_rate"] >= 0.30


def test_a_real_over_trigger_is_still_caught():
    """Tolerating the measured floor must not mean tolerating everything. Half
    the negative arm flipping (3/24 -> 12/24) is a regression."""
    base = _load("baseline-64-run-a.json")
    over = [dict(r) for r in base]
    flipped = 0
    for row in over:
        if row["arm"] == "no_tool_needed" and row["rung"] != "lenient" and flipped < 9:
            row["rung"], row["score"] = "lenient", 0.5
            flipped += 1
    assert gate(base, over)["verdict"] == "REGRESSED"


# --- power, measured across four real runs -------------------------------


@pytest.mark.parametrize("x,y", [(x, y) for x in "abcd" for y in "abcd" if x != y])
def test_no_pairing_of_four_same_model_runs_regresses(x, y):
    """All four are the SAME model. Any REGRESSED here is a false alarm that
    would kill a good training run."""
    result = gate(_load(f"baseline-64-run-{x}.json"), _load(f"baseline-64-run-{y}.json"))
    assert result["verdict"] != "REGRESSED", (
        f"{x}->{y} false alarm: " + "; ".join(result["reasons"]))


@pytest.mark.parametrize("base", list("abcd"))
def test_a_nine_task_over_trigger_is_caught_from_EVERY_baseline(base):
    """The interval-overlap rule missed this from baselines B and D -- their
    negative control started higher, so a 9/24 rise still had touching
    intervals. Comparing 95% CIs is roughly a p<0.005 test, far stricter than
    it looks; Fisher at alpha=0.05 catches all four."""
    rows = _load(f"baseline-64-run-{base}.json")
    over, flipped = [dict(r) for r in rows], 0
    for row in over:
        if row["arm"] == "no_tool_needed" and row["rung"] != "lenient" and flipped < 9:
            row["rung"], row["score"] = "lenient", 0.5
            flipped += 1
    assert gate(rows, over)["verdict"] == "REGRESSED"


def test_fisher_separates_the_measured_noise_from_a_real_move():
    from training.rlvr_toolcall_gate import ALPHA, fisher_one_sided

    # The observed run-to-run swing on the negative control: 3/24 -> 6/24.
    assert fisher_one_sided(3, 21, 6, 18) > ALPHA
    # A real over-trigger from the highest observed baseline: 6/24 -> 15/24.
    assert fisher_one_sided(6, 18, 15, 9) < ALPHA


def test_the_floor_is_at_or_above_the_measured_range():
    """Four runs put the negative control at 3, 6, 3, 4 of 24 -- a range of
    0.125. A floor below that is rubber-stamping: only the significance test
    would be doing protective work."""
    from training.rlvr_toolcall_gate import NEG_CONTROL_MIN_RISE

    assert NEG_CONTROL_MIN_RISE >= 0.125


# --- Avenue 0: the release check -----------------------------------------


def test_the_release_check_would_have_caught_v6():
    """The incident: S2's adapter v6 took the base from 20/24 natural strict to
    ZERO, shipped, and served live traffic for three weeks because nothing
    measured the capability before and after."""
    from training.rlvr_toolcall_regression_check import check

    result = check(_load("baseline-64-base-no-adapter.json"),
                   _load("baseline-64-run-a.json"))
    assert result["verdict"] == "CAPABILITY_LOST"
    assert result["retention"] == 0.0


def test_the_release_check_passes_the_base_against_itself():
    from training.rlvr_toolcall_regression_check import check

    base = _load("baseline-64-base-no-adapter.json")
    assert check(base, base)["verdict"] == "RETAINED"


def test_a_zero_capability_BASE_is_reported_as_a_harness_problem():
    """Comparing against a base that scores 0 would make every adapter look
    perfect (retention defaults to 1.0). That must be named, not passed."""
    from training.rlvr_toolcall_regression_check import check

    dead = [{"arm": "natural", "rung": "nothing", "score": 0.0} for _ in range(24)]
    dead += [{"arm": "explicit", "rung": "nothing", "score": 0.0} for _ in range(16)]
    result = check(dead, dead)
    assert result["verdict"] == "NO_BASELINE_CAPABILITY"


def test_retention_is_a_RATIO_not_an_absolute_threshold():
    """An adapter keeping 80% of a base scoring 22/24 is in far better shape
    than one keeping 80% of a base scoring 5/24, and a fixed count cannot say
    so -- it would also rot as the base model, template or temperature drift."""
    from training.rlvr_toolcall_regression_check import check

    def make(strict, n=24):
        rows = [{"arm": "natural", "rung": "strict", "score": 1.0} for _ in range(strict)]
        rows += [{"arm": "natural", "rung": "nothing", "score": 0.0} for _ in range(n - strict)]
        rows += [{"arm": "explicit", "rung": "strict", "score": 1.0} for _ in range(16)]
        return rows

    strong = check(make(22), make(18))      # 82% retained off a strong base
    weak = check(make(5), make(4))          # 80% retained off a weak base
    assert strong["verdict"] == "RETAINED"
    assert weak["verdict"] == "RETAINED"
    assert strong["candidate"]["natural_strict"] > weak["candidate"]["natural_strict"]
