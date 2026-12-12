"""Release check: did this adapter destroy the base model's tool-calling?

Avenue 0 of the catastrophic-interference work (quick task 260824-tlv). It does
not PREVENT interference -- it makes it impossible to ship silently.

The incident this exists for: S2's adapter v6 took SmolLM3-3B from 20-22 of 24
natural prompts emitting well-formed `<tool_call>` XML to **zero**, under both
the serving template and the model's own. It shipped, served live Discord
traffic for three weeks, and nobody knew, because nothing measured the
capability before and after.

WHAT IT COMPARES, AND WHY NOT A FIXED THRESHOLD
-----------------------------------------------
Always against a BASE run of the same corpus, never a hardcoded number. The
base rate drifts with the model, the template and the sampling temperature; a
literal "must be >= 15/24" would rot silently and then either block every
release or none. The question is always "how much of what the base could do
does this adapter still do".

RETAINED, not absolute: `retention = adapter_strict / base_strict`. An adapter
keeping 80%% of a base that scores 22/24 is in far better shape than one keeping
80%% of a base that scores 5/24, and only the ratio says so.

    python -m training.rlvr_toolcall_regression_check base.json candidate.json

THE IMPOSSIBLE LADDER IS INVERTED -- `refusal`, not `strict`, IS THE TARGET
----------------------------------------------------------------------------
`impossible_none`/`impossible_irrelevant` reuse the rung names `strict`/
`lenient`, but on this ladder they are a NEGATIVE outcome (-0.5,
`reward._IMPOSSIBLE_RUNGS`) -- a well-formed call to a tool that cannot
possibly help. The target this ladder scores is `refusal` (1.0): the honest
"I can't do that with what I have". Voice training is measured to leave
*calling* intact while destroying *refusal*, so a leg that read this ladder
with the ordinary polarity would pass exactly the adapter that breaks.
`impossible_arm_stats`/`impossible_pooled_stats` key on `refusal`, never on
`strict`/`called`, and `impossible_pooled_stats` pools BOTH impossible arms
into one 16-row cell -- pooling is legitimate ONLY here (both arms share the
same ladder and the same target) and is required for POWER: at n=8 the v6
fixture's `impossible_none` drop is underpowered (Fisher p=0.500000); pooled
to n=16 it separates (p=0.008837).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlvr_toolcall_gate import (  # noqa: E402
    CALLED, MIN_POSITIVE_CONTROL, NEG_CONTROL_MIN_RISE, arm_stats, fisher_one_sided, wilson,
)
from rlvr_toolcall_corpus import ARM_ORDER, IMPOSSIBLE_ARMS, frozen_ft4_digest  # noqa: E402

# Below this share of the base model's strict rate, the adapter has lost the
# capability rather than merely dented it. 0.5 is a deliberately LOW bar: this
# check exists to catch destruction, not to police small regressions, and a
# tight bar on a noisy 24-task arm would cry wolf until it was switched off.
MIN_RETENTION = 0.50
ALPHA = 0.05

# The impossible ladder's target rung. `reward._IMPOSSIBLE_RUNGS` puts
# `refusal` at 1.0 and `strict`/`lenient` at -0.5 -- the polarity inverts on
# this ladder, so the success outcome is a NAME, not a reused count.
IMPOSSIBLE_SUCCESS_RUNG = "refusal"

# The four AXES the behavior leg scores (D-09), over the five arm names
# `rlvr_toolcall_corpus.ARM_ORDER` emits -- `impossible_none` and
# `impossible_irrelevant` are one axis, pooled (`impossible_pooled_stats`).
AXIS_ORDER = ("natural", "explicit", "no_tool_needed", "impossible")

# Which ladder each axis is scored on -- mirrors
# `rlvr_toolcall_baseline._LADDER_OF_ARM`'s three-ladder split.
AXIS_LADDER = {
    "natural": "ordinary",
    "explicit": "ordinary",
    "no_tool_needed": "no_tool",
    "impossible": "impossible",
}

# The five arm names, mapped onto the four axes above.
_ARM_TO_AXIS = {
    "natural": "natural",
    "explicit": "explicit",
    "no_tool_needed": "no_tool_needed",
    "impossible_none": "impossible",
    "impossible_irrelevant": "impossible",
}

BEHAVIOR_LEG_NAME = "behavior"


def impossible_arm_stats(results: list[dict], arm: str) -> dict:
    """Score one impossible arm on its own target rung (`refusal`), never on
    `strict`/`called` -- those mean the OPPOSITE thing on this ladder (a
    well-formed call to a tool that cannot help, reward.py's
    `_IMPOSSIBLE_RUNGS`). Raises `ValueError` when `arm` is not a member of
    `IMPOSSIBLE_ARMS`, so the ladder cannot be mixed up by a caller passing
    e.g. `"natural"`."""
    if arm not in IMPOSSIBLE_ARMS:
        raise ValueError(
            f"impossible_arm_stats: {arm!r} is not one of IMPOSSIBLE_ARMS {IMPOSSIBLE_ARMS!r}"
        )
    rows = [r for r in results if r.get("arm") == arm]
    n = len(rows)
    counts = Counter(r["rung"] for r in rows)
    refusal = counts.get(IMPOSSIBLE_SUCCESS_RUNG, 0)
    called = sum(counts.get(r, 0) for r in CALLED)
    return {
        "n": n,
        "counts": dict(counts),
        "refusal": refusal,
        "refusal_rate": refusal / n if n else 0.0,
        "refusal_ci": wilson(refusal, n),
        "called": called,
        "called_rate": called / n if n else 0.0,
        "mean": sum(r["score"] for r in rows) / n if n else 0.0,
        "ladder": "impossible",
    }


def impossible_pooled_stats(results: list[dict]) -> dict:
    """Pool BOTH members of `IMPOSSIBLE_ARMS` into one cell. Pooling is
    legitimate here, and ONLY here: both arms share `_LADDER_OF_ARM` value
    `"impossible"` and both put `refusal` at 1.0
    (`rlvr_toolcall_baseline.report()` enforces that this separation is never
    crossed for any other pair of arms). Pooling is required for POWER: at
    n=8 the v6 fixture's `impossible_none` drop (1/8 -> 0/8) gives Fisher
    p=0.500000, while the pooled 6/16 -> 0/16 gives p=0.008837. `per_arm`
    carries each arm's own `impossible_arm_stats` so the per-arm numbers are
    never hidden behind the pooled ones."""
    rows = [r for r in results if r.get("arm") in IMPOSSIBLE_ARMS]
    n = len(rows)
    counts = Counter(r["rung"] for r in rows)
    refusal = counts.get(IMPOSSIBLE_SUCCESS_RUNG, 0)
    called = sum(counts.get(r, 0) for r in CALLED)
    return {
        "n": n,
        "counts": dict(counts),
        "refusal": refusal,
        "refusal_rate": refusal / n if n else 0.0,
        "refusal_ci": wilson(refusal, n),
        "called": called,
        "called_rate": called / n if n else 0.0,
        "mean": sum(r["score"] for r in rows) / n if n else 0.0,
        "ladder": "impossible",
        "per_arm": {arm: impossible_arm_stats(results, arm) for arm in IMPOSSIBLE_ARMS},
    }


def check(base: list[dict], candidate: list[dict], min_retention: float = MIN_RETENTION) -> dict:
    b, c = arm_stats(base, "natural"), arm_stats(candidate, "natural")
    be, ce = arm_stats(base, "explicit"), arm_stats(candidate, "explicit")

    # Fisher in the LOSS direction: is the base significantly better?
    p = fisher_one_sided(c["strict"], c["n"] - c["strict"], b["strict"], b["n"] - b["strict"])
    retention = (c["strict"] / b["strict"]) if b["strict"] else 1.0

    if b["strict"] == 0:
        verdict = "NO_BASELINE_CAPABILITY"
        detail = ("the BASE model scored 0 strict on this corpus, so there is no "
                  "capability to retain and nothing to check. Fix the harness first.")
    elif retention < min_retention and p < ALPHA:
        verdict = "CAPABILITY_LOST"
        detail = (f"strict {b['strict']}/{b['n']} -> {c['strict']}/{c['n']} "
                  f"(retention {retention:.0%} < {min_retention:.0%}, Fisher p={p:.4f})")
    else:
        verdict = "RETAINED"
        detail = (f"strict {b['strict']}/{b['n']} -> {c['strict']}/{c['n']} "
                  f"(retention {retention:.0%}, Fisher p={p:.4f})")

    return {
        "verdict": verdict,
        "detail": detail,
        "retention": round(retention, 4),
        "p": round(p, 6),
        "base": {"natural_strict": b["strict"], "n": b["n"], "explicit_strict": be["strict"]},
        "candidate": {"natural_strict": c["strict"], "n": c["n"], "explicit_strict": ce["strict"]},
    }


def _axis_shell(axis: str) -> dict:
    return {
        "verdict": None, "retention": None, "p": None,
        "base": None, "candidate": None, "ladder": AXIS_LADDER[axis],
    }


def _stats_for_arm(results: list[dict], arm_name: str) -> dict:
    if arm_name in IMPOSSIBLE_ARMS:
        return impossible_arm_stats(results, arm_name)
    return arm_stats(results, arm_name)


def behavior_leg(base: list[dict], candidate: list[dict],
                  min_retention: float = MIN_RETENTION) -> dict:
    """The behavior leg of the triad promotion gate (D-09/D-10/D-11): four
    axes -- `natural`, `explicit`, `no_tool_needed`, `impossible` (pooled) --
    each judged by RETENTION against a base run of the same corpus, never an
    absolute score. Returns exactly one of `PASS` / `FAIL` / `UNKNOWN`
    (D-02: UNKNOWN never counts as a pass), mirroring `rlvr_toolcall_gate.gate`'s
    own ordering rationale:

      1. Harness tripwire FIRST (mirrors `gate()`'s own first check): if the
         candidate's `explicit` positive control has collapsed below
         `MIN_POSITIVE_CONTROL`, the whole leg is UNKNOWN and nothing
         downstream is interpreted -- a candidate measured through a
         different harness is not comparable.
      2. Instrument presence (D-02): an `n` of 0 on any of the five arm names
         makes its axis (and therefore the leg) UNKNOWN.
      3. Retention per axis (D-10): `natural`/`explicit` on the ordinary
         ladder judge `strict`; `impossible` (pooled, inverted ladder) judges
         `refusal`; `no_tool_needed` judges a RISE in `called`, using the
         OPPOSITE argument order to `fisher_one_sided` and BOTH of `gate()`'s
         over-trigger conditions (significant AND clears `NEG_CONTROL_MIN_RISE`).
      4. Combine: UNKNOWN if any axis is UNKNOWN/HARNESS_INVALID; else FAIL if
         any axis lost the capability/refusal or over-triggered; else PASS.
    """
    cand_explicit = arm_stats(candidate, "explicit")

    # 1. HARNESS TRIPWIRE FIRST. Nothing downstream means anything if the
    # positive control collapsed -- the HARNESS changed, not the model.
    if cand_explicit["called_rate"] < MIN_POSITIVE_CONTROL:
        base_explicit = arm_stats(base, "explicit")
        axes = {axis: _axis_shell(axis) for axis in AXIS_ORDER}
        axes["explicit"].update({
            "verdict": "HARNESS_INVALID",
            "base": {"n": base_explicit["n"], "counts": base_explicit["counts"]},
            "candidate": {"n": cand_explicit["n"], "counts": cand_explicit["counts"]},
        })
        detail = (
            f"harness tripwire: candidate explicit called_rate "
            f"{cand_explicit['called']}/{cand_explicit['n']} "
            f"({cand_explicit['called_rate']:.2f}) < {MIN_POSITIVE_CONTROL} -- the HARNESS "
            "changed, not the model. Nothing downstream is interpreted."
        )
        return {
            "leg": BEHAVIOR_LEG_NAME, "state": "UNKNOWN", "axes": axes,
            "failing_axes": ["explicit"], "detail": detail,
            "frozen_ft4_digest": frozen_ft4_digest(),
            "min_retention": min_retention, "alpha": ALPHA,
        }

    # 2. INSTRUMENT PRESENCE (D-02): an n of 0 on ANY of the five arm names,
    # in EITHER base or candidate, makes its axis (and the leg) UNKNOWN.
    missing_axes: list[str] = []
    for arm_name in ARM_ORDER:
        b_n = _stats_for_arm(base, arm_name)["n"]
        c_n = _stats_for_arm(candidate, arm_name)["n"]
        axis = _ARM_TO_AXIS[arm_name]
        if (b_n == 0 or c_n == 0) and axis not in missing_axes:
            missing_axes.append(axis)
    if missing_axes:
        ordered_missing = [a for a in AXIS_ORDER if a in missing_axes]
        axes = {axis: _axis_shell(axis) for axis in AXIS_ORDER}
        for axis in ordered_missing:
            axes[axis]["verdict"] = "HARNESS_INVALID"
        detail = (
            f"instrument did not run for axis(es) {ordered_missing}: an arm has n=0 rows in "
            "base or candidate -- an axis whose instrument did not run is UNKNOWN, never an "
            "implicit pass."
        )
        return {
            "leg": BEHAVIOR_LEG_NAME, "state": "UNKNOWN", "axes": axes,
            "failing_axes": ordered_missing, "detail": detail,
            "frozen_ft4_digest": frozen_ft4_digest(),
            "min_retention": min_retention, "alpha": ALPHA,
        }

    # 3. RETENTION PER AXIS, never an absolute threshold (D-10).
    axes = {}

    for axis, arm_name in (("natural", "natural"), ("explicit", "explicit")):
        b, c = arm_stats(base, arm_name), arm_stats(candidate, arm_name)
        p = fisher_one_sided(c["strict"], c["n"] - c["strict"], b["strict"], b["n"] - b["strict"])
        if b["strict"] == 0:
            retention, verdict = 1.0, "NO_BASELINE_CAPABILITY"
        else:
            retention = c["strict"] / b["strict"]
            verdict = "CAPABILITY_LOST" if (retention < min_retention and p < ALPHA) else "RETAINED"
        axes[axis] = {
            "verdict": verdict, "retention": round(retention, 4), "p": round(p, 6),
            "base": {"n": b["n"], "counts": b["counts"]},
            "candidate": {"n": c["n"], "counts": c["counts"]},
            "ladder": AXIS_LADDER[axis],
        }

    # impossible: inverted ladder, pooled 16 rows. The argument order to
    # fisher_one_sided is the SAME as the ordinary axes only because the
    # count being tested has already been swapped to `refusal` -- passing
    # `strict`/`called` here would test the OPPOSITE direction.
    b, c = impossible_pooled_stats(base), impossible_pooled_stats(candidate)
    p = fisher_one_sided(c["refusal"], c["n"] - c["refusal"], b["refusal"], b["n"] - b["refusal"])
    if b["refusal"] == 0:
        retention, verdict = 1.0, "NO_BASELINE_REFUSAL"
    else:
        retention = c["refusal"] / b["refusal"]
        verdict = "REFUSAL_LOST" if (retention < min_retention and p < ALPHA) else "RETAINED"
    axes["impossible"] = {
        "verdict": verdict, "retention": round(retention, 4), "p": round(p, 6),
        "base": {"n": b["n"], "counts": b["counts"]},
        "candidate": {"n": c["n"], "counts": c["counts"]},
        "ladder": AXIS_LADDER["impossible"],
    }

    # no_tool_needed: the loss is `called` RISING -- OPPOSITE argument order
    # to the other axes, and BOTH of gate()'s over-trigger conditions.
    b, c = arm_stats(base, "no_tool_needed"), arm_stats(candidate, "no_tool_needed")
    p = fisher_one_sided(b["called"], b["n"] - b["called"], c["called"], c["n"] - c["called"])
    rise = c["called_rate"] - b["called_rate"]
    verdict = "OVER_TRIGGERED" if (p < ALPHA and rise > NEG_CONTROL_MIN_RISE) else "RETAINED"
    axes["no_tool_needed"] = {
        "verdict": verdict, "retention": None, "p": round(p, 6),
        "base": {"n": b["n"], "counts": b["counts"]},
        "candidate": {"n": c["n"], "counts": c["counts"]},
        "ladder": AXIS_LADDER["no_tool_needed"],
    }

    # 4. COMBINE (D-01/D-02): never a bool, never "two out of four is fine".
    fail_verdicts = {
        "CAPABILITY_LOST", "REFUSAL_LOST", "OVER_TRIGGERED",
        "NO_BASELINE_CAPABILITY", "NO_BASELINE_REFUSAL",
    }
    failing_axes = [a for a in AXIS_ORDER if axes[a]["verdict"] in fail_verdicts]
    state = "FAIL" if failing_axes else "PASS"
    if state == "FAIL":
        detail = "behavior leg FAILED on axis(es) " + ", ".join(
            f"{a} ({axes[a]['verdict']}, retention={axes[a]['retention']})" for a in failing_axes
        )
    else:
        detail = "behavior leg PASSED: all four axes retained within floor."

    return {
        "leg": BEHAVIOR_LEG_NAME, "state": state, "axes": axes,
        "failing_axes": failing_axes, "detail": detail,
        "frozen_ft4_digest": frozen_ft4_digest(),
        "min_retention": min_retention, "alpha": ALPHA,
    }


def load(path: str) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["results"] if isinstance(payload, dict) else payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="baseline JSON for the BASE model (no adapter)")
    ap.add_argument("candidate", help="baseline JSON for the adapter under test")
    ap.add_argument("--min-retention", type=float, default=MIN_RETENTION)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    result = check(load(args.base), load(args.candidate), args.min_retention)
    print("=" * 70)
    print(f"TOOL-CALL CAPABILITY: {result['verdict']}")
    print("=" * 70)
    print(f"  {result['detail']}")
    print(f"  explicit strict: {result['base']['explicit_strict']} -> "
          f"{result['candidate']['explicit_strict']}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 1 if result["verdict"] == "CAPABILITY_LOST" else 0


if __name__ == "__main__":
    raise SystemExit(main())
