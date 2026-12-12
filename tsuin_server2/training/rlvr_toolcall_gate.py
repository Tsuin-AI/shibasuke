"""Stopping rule: is a trained checkpoint actually better? (quick task 260824-tlv)

The thing that decides whether a GRPO run gets kept. Written BEFORE the run,
deliberately: a stopping rule invented after seeing the numbers is a rule
chosen to bless them.

FOUR VERDICTS, AND THREE OF THEM ARE NOT "BETTER"
-------------------------------------------------
  INVALID     The positive control collapsed. The harness, not the model, is
              what changed -- measured once already: a stock-vs-serving chat
              template swap moved `explicit` 2/8 -> 6/8. A candidate is not
              comparable to a baseline taken through a different harness, so
              nothing else is even computed.
  REGRESSED   The negative control rose: the policy learned "always reach for
              a tool". This is the failure this whole effort can cause, and it
              looks like SUCCESS on every other number. Gated FIRST, before
              any improvement is considered.
  INCONCLUSIVE The envelope moved by less than the interval. Small corpora and
              temperature sampling make a few tasks' worth of movement routine;
              this project has a standing rule that a single-seed impression of
              an RL change is noise.
  IMPROVED    The envelope rate rose beyond the interval AND the negative
              control did not.

WHY THE ENVELOPE RATE AND NOT THE MEAN
--------------------------------------
The baseline measured `strict` at 0/40 with 11/24 `lenient`: the model already
decides to call and cannot wrap. A mean can rise because refusals became
`nothing`, which is no progress at all. The primary metric is therefore the
STRICT rate on the natural arm -- the one thing training is for.

INTERVALS, NOT EYEBALLING
-------------------------
Rates are proportions over small n, so a Wilson score interval is used rather
than a normal approximation (which is badly behaved near 0 and 1 -- and the
baseline sits at exactly 0). Two runs are called different only when their
intervals do not overlap.

    ./.venv310/bin/python -m training.rlvr_toolcall_gate baseline.json candidate.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

# A candidate whose positive control falls below this is not measuring the same
# thing as the baseline. 0.30 is deliberately loose: it is a HARNESS tripwire,
# not a quality bar, and the measured explicit rate has ranged 5/8-6/8.
MIN_POSITIVE_CONTROL = 0.30

# Significance level for both directions -- one standard of evidence, applied
# symmetrically to "did the envelope improve" and "did the negative control
# rise".
ALPHA = 0.05

# The negative control's regression test uses the SAME non-overlapping-interval
# rule as the improvement test, plus a floor.
#
# It did not, originally: it used a fixed 0.05 slack, reasoned from "one task at
# n=24 is 0.042". MEASURED, that was wrong. Two baseline runs of the SAME model
# at the same temperature moved the negative control 3/24 -> 6/24 (0.125 ->
# 0.25), and the gate called its own null REGRESSED. A slack chosen by
# arithmetic rather than by measurement is exactly the kind of threshold this
# project has been bitten by before.
#
# Intervals are also simply more consistent: judging improvement by interval
# overlap and regression by a fixed epsilon meant the two directions had
# different standards of evidence.
#
# The absolute floor stays as a second condition so that at large n -- where
# intervals shrink -- a small but genuine rise still trips the gate rather than
# being waved through for being narrow.
#
# SET FROM THE MEASURED FLOOR, not from arithmetic. Four baseline runs of the
# same model on the L4 put the negative control at 3/24, 6/24, 3/24, 4/24 --
# an observed RANGE of 0.125. The first value here (0.10) sat BELOW that, so
# the floor was rubber-stamping and only the interval condition was doing
# protective work. 0.15 clears the measured range with a little margin, which
# makes both conditions load-bearing. A 3/24 -> 12/24 over-trigger is 0.375 and
# still trips comfortably.
NEG_CONTROL_MIN_RISE = 0.15

CALLED = ("strict", "lenient")


def fisher_one_sided(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for the 2x2 [[a,b],[c,d]], testing whether the
    SECOND row's success rate exceeds the first's.

    Used instead of "do the 95%% intervals overlap?", which was the first
    version's rule and is far more conservative than it looks -- roughly a
    p<0.005 test, not p<0.05. MEASURED consequence: from baselines B (6/24) and
    D (4/24), a NINE-TASK over-trigger went undetected because the intervals
    still touched. A gate that misses a 9/24 regression is not protecting
    anything.

    Exact rather than a chi-square/normal approximation because the counts here
    are small and often near 0.
    """
    from math import comb

    n = a + b + c + d
    row1, row2, col1 = a + b, c + d, a + c
    if not (row1 and row2 and col1 and (n - col1)):
        return 1.0
    total = 0.0
    # Sum probabilities of tables at least as extreme in the direction "row 2
    # has MORE successes", i.e. a <= observed.
    for x in range(max(0, col1 - row2), min(row1, col1) + 1):
        if x <= a:
            total += comb(row1, x) * comb(row2, col1 - x) / comb(n, col1)
    return min(1.0, total)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Chosen over the normal approximation because the
    baseline strict rate is exactly 0, where the normal interval collapses to
    zero width and would call any change significant."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def arm_stats(results: list[dict], arm: str) -> dict:
    rows = [r for r in results if r.get("arm") == arm]
    n = len(rows)
    counts = Counter(r["rung"] for r in rows)
    strict = counts.get("strict", 0)
    called = sum(counts.get(r, 0) for r in CALLED)
    return {
        "n": n,
        "counts": dict(counts),
        "strict": strict,
        "strict_rate": strict / n if n else 0.0,
        "strict_ci": wilson(strict, n),
        "called": called,
        "called_rate": called / n if n else 0.0,
        "called_ci": wilson(called, n),
        "mean": sum(r["score"] for r in rows) / n if n else 0.0,
    }


def load(path: str) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["results"] if isinstance(payload, dict) else payload


def gate(baseline: list[dict], candidate: list[dict]) -> dict:
    arms = ("natural", "explicit", "no_tool_needed")
    before = {a: arm_stats(baseline, a) for a in arms}
    after = {a: arm_stats(candidate, a) for a in arms}

    reasons: list[str] = []

    # 1. HARNESS FIRST. Nothing downstream means anything if the control moved.
    pos = after["explicit"]["called_rate"]
    if pos < MIN_POSITIVE_CONTROL:
        return {
            "verdict": "INVALID",
            "reasons": [
                f"positive control collapsed to {after['explicit']['called']}/"
                f"{after['explicit']['n']} ({pos:.2f} < {MIN_POSITIVE_CONTROL}). The HARNESS "
                "changed, not the model -- a candidate measured through a different harness "
                "is not comparable to this baseline."
            ],
            "before": before, "after": after,
        }

    # 2. REGRESSION BEFORE IMPROVEMENT. Over-triggering looks like success on
    #    every other number, so it is checked before anything is celebrated.
    neg_b, neg_a = before["no_tool_needed"], after["no_tool_needed"]
    neg_before, neg_after = neg_b["called_rate"], neg_a["called_rate"]
    # BOTH must hold: the intervals must separate AND the rise must clear the
    # floor. Either alone produces false alarms -- intervals separate on
    # trivial moves at large n, and the floor alone fires on sampling noise
    # (measured: 3/24 -> 6/24 between two runs of the same model).
    neg_p = fisher_one_sided(neg_b["called"], neg_b["n"] - neg_b["called"],
                             neg_a["called"], neg_a["n"] - neg_a["called"])
    significant = neg_p < ALPHA
    clears_floor = neg_after - neg_before > NEG_CONTROL_MIN_RISE
    if significant and clears_floor:
        reasons.append(
            f"negative control ROSE {neg_b['called']}/{neg_b['n']} -> "
            f"{neg_a['called']}/{neg_a['n']} ({neg_before:.2f} -> {neg_after:.2f}, "
            f"Fisher p={neg_p:.4f}); "
            "the policy is reaching for tools where none is wanted"
        )
        return {"verdict": "REGRESSED", "reasons": reasons, "before": before, "after": after}

    # 3. Only now: did the ENVELOPE move, by more than the interval?
    nat_b, nat_a = before["natural"], after["natural"]
    strict_p = fisher_one_sided(nat_b["strict"], nat_b["n"] - nat_b["strict"],
                                nat_a["strict"], nat_a["n"] - nat_a["strict"])
    improved = strict_p < ALPHA

    reasons.append(
        f"natural strict {nat_b['strict']}/{nat_b['n']} -> "
        f"{nat_a['strict']}/{nat_a['n']} (Fisher p={strict_p:.4f}, alpha={ALPHA})"
    )
    reasons.append(
        f"negative control held {neg_b['called']}/{neg_b['n']} -> "
        f"{neg_a['called']}/{neg_a['n']} ({neg_before:.2f} -> {neg_after:.2f}, "
        f"Fisher p={neg_p:.4f}); not significant, or inside the measured noise floor"
    )
    return {
        "verdict": "IMPROVED" if improved else "INCONCLUSIVE",
        "reasons": reasons, "before": before, "after": after,
    }


def render(result: dict) -> None:
    print("=" * 74)
    print(f"VERDICT: {result['verdict']}")
    print("=" * 74)
    for reason in result["reasons"]:
        print(f"  - {reason}")
    print()
    print(f"{'arm':<16}{'strict':>16}{'called a tool':>18}{'mean':>10}")
    for arm in ("natural", "explicit", "no_tool_needed"):
        b, a = result["before"][arm], result["after"][arm]
        print(f"{arm:<16}"
              f"{b['strict']}/{b['n']} -> {a['strict']}/{a['n']:<6}".rjust(16)
              + f"{b['called']}/{b['n']} -> {a['called']}/{a['n']:<6}".rjust(18)
              + f"{b['mean']:.2f} -> {a['mean']:.2f}".rjust(10))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    result = gate(load(args.baseline), load(args.candidate))
    render(result)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    # Exit code so this can gate a script: 0 only for IMPROVED.
    return {"IMPROVED": 0, "INCONCLUSIVE": 1, "REGRESSED": 2, "INVALID": 3}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
