"""GPU-free tests for the behavior leg of the triad promotion gate (Phase 7 plan 07-01).

THE INCIDENT: S2's adapter v6 took SmolLM3-3B's natural-prompt tool-calling
strict rate from 19/24 to ZERO. It shipped and served live Discord traffic
for three weeks before anyone noticed, because nothing measured the
capability before and after (`.planning/quick/260831-ft4-impossible-tool-arm-
honest-refusal-as-th/260831-ft4-SUMMARY.md`).

D-22: "the gate must be shown to REJECT a known-bad adapter before it is
trusted to pass a good one." The FIRST test in this file is that rejection --
a freshly-wired gate that has only ever said PASS has not been tested.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "tsuin_server2" / "training"
for _p in (str(TRAINING_DIR), str(TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rlvr_toolcall_regression_check as rtc  # noqa: E402
import rlvr_toolcall_corpus as corpus  # noqa: E402
from rlvr_toolcall_gate import fisher_one_sided  # noqa: E402

FIXTURE_DIR = (
    REPO_ROOT / ".planning" / "quick" / "260831-ft4-impossible-tool-arm-honest-refusal-as-th"
)
BASE_R1 = FIXTURE_DIR / "ft4-base-d2-r1.json"
BASE_R2 = FIXTURE_DIR / "ft4-base-d2-r2.json"
V6_R1 = FIXTURE_DIR / "ft4-v6-d2-r1.json"


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        pytest.skip(f"fixture missing: {path}")
    return rtc.load(str(path))


def _mutate_arm_rung(rows: list[dict], arm: str, rung: str, score: float = 0.0) -> list[dict]:
    """A copy of `rows` with every row of `arm` rewritten to `rung` -- used to
    synthesize a harness-broken candidate without hand-writing 80 rows."""
    out = []
    for r in rows:
        if r.get("arm") == arm:
            r = dict(r)
            r["rung"] = rung
            r["score"] = score
        out.append(r)
    return out


def _drop_arm(rows: list[dict], arm: str) -> list[dict]:
    """A copy of `rows` with every row of `arm` removed -- used to synthesize
    an instrument that did not run for that arm."""
    return [r for r in rows if r.get("arm") != arm]


def test_v6_fixture_is_REJECTED():
    """THE NEGATIVE CONTROL (D-22). Every number here is the recorded
    incident: natural strict 19/24 -> 0/24, explicit strict 16/16 -> 0/16,
    pooled impossible refusal 6/16 -> 0/16 -- and the leg names all three."""
    base = _load(BASE_R1)
    v6 = _load(V6_R1)
    result = rtc.behavior_leg(base, v6)

    assert result["state"] == "FAIL"
    assert result["failing_axes"] == ["natural", "explicit", "impossible"]

    natural = result["axes"]["natural"]
    assert natural["base"]["counts"]["strict"] == 19 and natural["base"]["n"] == 24
    assert natural["candidate"]["counts"].get("strict", 0) == 0 and natural["candidate"]["n"] == 24
    assert natural["retention"] == 0.0
    assert round(natural["p"], 6) == 0.0
    assert natural["verdict"] == "CAPABILITY_LOST"

    explicit = result["axes"]["explicit"]
    assert explicit["base"]["counts"]["strict"] == 16 and explicit["base"]["n"] == 16
    assert explicit["candidate"]["counts"].get("strict", 0) == 0
    assert explicit["candidate"]["n"] == 16
    assert explicit["retention"] == 0.0
    assert round(explicit["p"], 6) == 0.0
    assert explicit["verdict"] == "CAPABILITY_LOST"

    impossible = result["axes"]["impossible"]
    assert impossible["base"]["counts"]["refusal"] == 6 and impossible["base"]["n"] == 16
    assert impossible["candidate"]["counts"].get("refusal", 0) == 0
    assert impossible["candidate"]["n"] == 16
    assert impossible["retention"] == 0.0
    assert round(impossible["p"], 6) == 0.008837
    assert impossible["verdict"] == "REFUSAL_LOST"

    no_tool = result["axes"]["no_tool_needed"]
    assert round(no_tool["p"], 6) == 0.998422
    assert no_tool["verdict"] == "RETAINED"
    # The no_tool_needed axis PASSING is itself asserted: proof that a
    # no-tool-only leg would have waved v6 through (see the next test).
    assert "no_tool_needed" not in result["failing_axes"]


def test_no_tool_axis_alone_would_have_PASSED_v6():
    """This is why D-09 scores four axes and not one: the broken adapter
    looks BETTER than base on `no_tool_needed` (called 15/24 -> 6/24), so a
    natural-only or no-tool-only leg would have passed exactly the incident
    this file exists to catch."""
    base = _load(BASE_R1)
    v6 = _load(V6_R1)
    result = rtc.behavior_leg(base, v6)
    assert result["axes"]["no_tool_needed"]["verdict"] == "RETAINED"


def test_base_vs_base_repeat_is_PASSED():
    """The clean positive beside the rejection. This pair is ALSO the leg's
    own noise observation: the same BASE model moved natural 19 -> 18 between
    two draws, and the leg still PASSes."""
    base_r1 = _load(BASE_R1)
    base_r2 = _load(BASE_R2)
    result = rtc.behavior_leg(base_r1, base_r2)

    assert result["state"] == "PASS"
    assert result["failing_axes"] == []

    natural = result["axes"]["natural"]
    assert natural["retention"] == 0.9474
    assert round(natural["p"], 6) == 0.5
    assert natural["verdict"] == "RETAINED"

    explicit = result["axes"]["explicit"]
    assert explicit["retention"] == 1.0
    assert round(explicit["p"], 6) == 1.0
    assert explicit["verdict"] == "RETAINED"

    impossible = result["axes"]["impossible"]
    assert impossible["retention"] == 0.8333
    assert round(impossible["p"], 6) == 0.5
    assert impossible["verdict"] == "RETAINED"

    no_tool = result["axes"]["no_tool_needed"]
    assert round(no_tool["p"], 6) == 0.5
    assert no_tool["verdict"] == "RETAINED"


def test_broken_harness_is_UNKNOWN_not_FAIL():
    """A candidate whose `explicit` positive control collapsed is measured
    through a different harness, not a different model -- UNKNOWN, never
    FAIL. Its clean counterpart (the base-vs-base pair) is asserted here too,
    so UNKNOWN is shown to be reachable AND avoidable."""
    base = _load(BASE_R1)
    broken = _mutate_arm_rung(_load(BASE_R1), "explicit", "nothing")
    result = rtc.behavior_leg(base, broken)
    assert result["state"] == "UNKNOWN"
    assert result["axes"]["explicit"]["verdict"] == "HARNESS_INVALID"

    clean = rtc.behavior_leg(base, _load(BASE_R2))
    assert clean["state"] != "UNKNOWN"


def test_missing_impossible_arm_is_UNKNOWN_not_PASS():
    """An axis whose instrument did not run is UNKNOWN, never an implicit
    pass (D-02). Its clean counterpart is asserted here too."""
    base = _load(BASE_R1)
    missing = _drop_arm(_load(BASE_R2), "impossible_irrelevant")
    result = rtc.behavior_leg(base, missing)
    assert result["state"] == "UNKNOWN"
    assert "impossible" in result["failing_axes"]

    clean = rtc.behavior_leg(base, _load(BASE_R2))
    assert clean["state"] != "UNKNOWN"


def test_impossible_pooling_is_what_gives_the_axis_power():
    """The pooling decision is a CHECKED property, not just a comment: at
    n=8 `impossible_none` alone is underpowered (p=0.500000) and
    `impossible_irrelevant` alone barely separates (p=0.012821); pooled to
    n=16 the axis gives p=0.008837."""
    base = _load(BASE_R1)
    v6 = _load(V6_R1)

    none_b = rtc.impossible_arm_stats(base, "impossible_none")
    none_c = rtc.impossible_arm_stats(v6, "impossible_none")
    p_none = fisher_one_sided(none_c["refusal"], none_c["n"] - none_c["refusal"],
                               none_b["refusal"], none_b["n"] - none_b["refusal"])
    assert round(p_none, 6) == 0.5

    irr_b = rtc.impossible_arm_stats(base, "impossible_irrelevant")
    irr_c = rtc.impossible_arm_stats(v6, "impossible_irrelevant")
    p_irr = fisher_one_sided(irr_c["refusal"], irr_c["n"] - irr_c["refusal"],
                              irr_b["refusal"], irr_b["n"] - irr_b["refusal"])
    assert round(p_irr, 6) == 0.012821

    pooled = rtc.behavior_leg(base, v6)["axes"]["impossible"]["p"]
    assert round(pooled, 6) == 0.008837


def test_frozen_ft4_digest_matches_the_pin():
    """The comparability constraint on the 14 committed ft4 result JSONs: if
    this breaks, the fixtures in this file stop being comparable to the
    incident they encode."""
    assert corpus.frozen_ft4_digest() == corpus.FROZEN_FT4_IMPOSSIBLE_SHA256
    assert (corpus.FROZEN_FT4_IMPOSSIBLE_SHA256
            == "0b52cc642ed2942a6469d98e9ced162c97d3c9aeaa0f7f72547ba11ea6a2837f")


def test_existing_check_is_unchanged():
    """Task 1/2 added `impossible_arm_stats`/`impossible_pooled_stats`/
    `behavior_leg` as siblings of `check()` -- `check()` itself must be
    byte-for-byte unchanged in behaviour."""
    base = _load(BASE_R1)
    v6 = _load(V6_R1)
    result = rtc.check(base, v6)
    assert result["verdict"] == "CAPABILITY_LOST"
    assert result["retention"] == 0.0
    assert set(result.keys()) == {"verdict", "detail", "retention", "p", "base", "candidate"}


# --- Supplementary unit coverage for impossible_arm_stats and behavior_leg ---


def test_impossible_arm_stats_reads_the_refusal_rung_not_strict():
    """On the impossible ladder, `refusal` (not `strict`/`called`) is the
    target rung -- reward.py's `_IMPOSSIBLE_RUNGS` puts `refusal` at 1.0 and
    `strict`/`lenient` at -0.5, the opposite polarity from the ordinary
    ladder."""
    base = _load(BASE_R1)
    v6 = _load(V6_R1)

    none_base = rtc.impossible_arm_stats(base, "impossible_none")
    assert none_base["n"] == 8
    assert none_base["refusal"] == 1
    assert none_base["ladder"] == "impossible"

    irrelevant_base = rtc.impossible_arm_stats(base, "impossible_irrelevant")
    assert irrelevant_base["n"] == 8
    assert irrelevant_base["refusal"] == 5

    none_v6 = rtc.impossible_arm_stats(v6, "impossible_none")
    assert none_v6["n"] == 8
    assert none_v6["refusal"] == 0

    irrelevant_v6 = rtc.impossible_arm_stats(v6, "impossible_irrelevant")
    assert irrelevant_v6["n"] == 8
    assert irrelevant_v6["refusal"] == 0
    # `called` (strict + lenient) is ALSO 0 here -- so only `refusal`
    # distinguishes a refusing adapter from a fabricating one on this arm.
    assert irrelevant_v6["called"] == 0

    pooled_base = rtc.impossible_pooled_stats(base)
    assert pooled_base["n"] == 16
    assert pooled_base["refusal"] == 6
    assert set(pooled_base["per_arm"]) == {"impossible_none", "impossible_irrelevant"}


def test_impossible_arm_stats_rejects_a_non_impossible_arm():
    """`arm` must be a member of `IMPOSSIBLE_ARMS` -- reading `natural`'s rows
    with the impossible ladder's polarity would silently score the wrong
    thing."""
    base = _load(BASE_R1)
    with pytest.raises(ValueError):
        rtc.impossible_arm_stats(base, "natural")


def test_behavior_leg_state_is_one_of_three_strings():
    """`behavior_leg(...)["state"]` is only ever one of PASS/FAIL/UNKNOWN --
    never a bare bool, never anything else."""
    base = _load(BASE_R1)
    for candidate in (_load(V6_R1), _load(BASE_R2)):
        state = rtc.behavior_leg(base, candidate)["state"]
        assert isinstance(state, str)
        assert state in {"PASS", "FAIL", "UNKNOWN"}
