"""codeweights_stats.py -- CW-06's paired-delta statistical reporting layer.

This module makes the four-arm CodeWeights comparison honest by
construction, so the CW-08 recommendation cannot accidentally over-claim.

Design contract:
  - The per-prompt `pairs` list (returned by `paired_deltas`, carried through
    `summarize_arm_pair`/`pool_across_t`) is the PRIMARY output. A mean is a
    secondary summary of it -- never returned alone, never without an
    accompanying interval and detectability caveat.
  - Pairing is ENFORCED, not assumed: `paired_deltas` raises `PairingError`
    the moment two arms' held-out commit-sha sets disagree, or either side
    contains a duplicate `commit_sha`. This exists specifically to prevent
    the two-independent-code-paths-drift failure mode (06-RESEARCH.md
    Pitfall 6) where Path A's ingest and Path B's training-data split could
    silently derive slightly different held-out lists for the same T,
    invalidating every "paired" delta without any error.
  - The bootstrap is seeded (`numpy.random.default_rng`) so a published
    confidence interval is byte-identically reproducible by a reviewer
    re-running the same call (T-06-10).
  - `numpy` is this module's only non-stdlib import, matching the
    fastweights package's own numpy-only baseline. `scipy` is deliberately
    NOT used for the primary statistics (paired table, bootstrap CI, sign
    test) -- it is imported lazily, and only inside the optional
    `wilcoxon_cross_check`, so the deciding numbers carry no optional
    dependency.
"""

from __future__ import annotations

import math

import numpy as np

# Two documented p-value thresholds that collapse the sign test's exact
# binomial p-value into a coarse reporting adjective -- these are qualifiers
# for a human reader, NOT decision rules (mirrors this project's existing
# "coarse confidence badge, not a numeric percentage" philosophy).
_P_THRESHOLD_STRONG = 0.01
_P_THRESHOLD_MODERATE = 0.05


class PairingError(Exception):
    """Raised when two arms' held-out commit-sha sets differ, or when
    either side contains a duplicate `commit_sha`. There is no lenient
    mode and no `strict=False` parameter -- a mismatched pairing must
    always be a hard error, never a silently-produced mean-of-different-
    things (06-RESEARCH.md Pitfall 6, T-06-09)."""


def _find_duplicates(shas: list[str]) -> set[str]:
    seen: set[str] = set()
    dupes: set[str] = set()
    for sha in shas:
        if sha in seen:
            dupes.add(sha)
        seen.add(sha)
    return dupes


def paired_deltas(rows_a: list[dict], rows_b: list[dict]) -> list[dict]:
    """Pair two arms' per-commit score rows into a per-prompt delta table.

    `rows_a`/`rows_b` are lists of `{"commit_sha": str, "score": float}`.
    Returns a list of `{"commit_sha", "score_a", "score_b", "delta"}`
    ordered by `commit_sha`, where `delta = score_a - score_b`.

    Raises `PairingError` if:
      - either input contains a duplicate `commit_sha`, or
      - the two inputs' `commit_sha` sets differ in either direction.

    `paired_deltas([], [])` returns `[]` without raising.
    """
    shas_a = [row["commit_sha"] for row in rows_a]
    shas_b = [row["commit_sha"] for row in rows_b]

    dupes_a = _find_duplicates(shas_a)
    if dupes_a:
        raise PairingError(f"rows_a contains duplicate commit_sha values: {sorted(dupes_a)}")
    dupes_b = _find_duplicates(shas_b)
    if dupes_b:
        raise PairingError(f"rows_b contains duplicate commit_sha values: {sorted(dupes_b)}")

    set_a, set_b = set(shas_a), set(shas_b)
    if set_a != set_b:
        missing_from_b = sorted(set_a - set_b)
        missing_from_a = sorted(set_b - set_a)
        raise PairingError(
            "paired_deltas: commit_sha sets differ across arms -- "
            f"{len(missing_from_b)} sha(s) missing from rows_b ({missing_from_b}), "
            f"{len(missing_from_a)} sha(s) missing from rows_a ({missing_from_a})"
        )

    by_a = {row["commit_sha"]: row["score"] for row in rows_a}
    by_b = {row["commit_sha"]: row["score"] for row in rows_b}

    pairs = []
    for sha in sorted(set_a):
        score_a = by_a[sha]
        score_b = by_b[sha]
        pairs.append(
            {
                "commit_sha": sha,
                "score_a": score_a,
                "score_b": score_b,
                "delta": score_a - score_b,
            }
        )
    return pairs


def bootstrap_ci(
    deltas: list[float],
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI over paired deltas, seeded for determinism.

    Resamples `deltas` with replacement `n_resamples` times via
    `numpy.random.default_rng(seed)`, takes the mean of each resample, and
    returns the `(100*alpha/2, 100*(1-alpha/2))` percentile bounds. Calling
    this twice with identical arguments returns exactly equal floats --
    the reproducibility guarantee a published interval depends on
    (T-06-10).

    `bootstrap_ci([])` returns `(0.0, 0.0)`. A single-element input returns
    that element for both bounds (n=1 has no resampling variance to speak
    of). An all-identical-delta input returns that value for both bounds --
    a degenerate but valid interval, since every resample mean equals the
    single repeated value.
    """
    if not deltas:
        return (0.0, 0.0)

    arr = np.asarray(list(deltas), dtype=np.float64)
    if arr.size == 1:
        value = float(arr[0])
        return (value, value)

    rng = np.random.default_rng(seed)
    n = arr.size
    idx = rng.integers(0, n, size=(n_resamples, n))
    resample_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(resample_means, 100 * alpha / 2))
    hi = float(np.percentile(resample_means, 100 * (1 - alpha / 2)))
    return (lo, hi)


def _sign_test_marker(p_value: float, n_effective: int) -> str:
    """Coarse weak/moderate/strong reporting adjective derived from the
    p-value and the two documented thresholds above -- a reporting
    qualifier, never a decision rule."""
    if n_effective == 0:
        return "no-signal"
    if p_value <= _P_THRESHOLD_STRONG:
        return "strong"
    if p_value <= _P_THRESHOLD_MODERATE:
        return "moderate"
    return "weak"


def sign_test(deltas: list[float]) -> dict:
    """Hand-rolled, stdlib-only two-sided exact sign test (`math.comb` at
    p=0.5), dropping exact-zero ties per the standard sign-test convention.

    Returns `{"n_pos", "n_neg", "n_tie", "n_effective", "p_value",
    "verdict"}`. `n_effective = n_pos + n_neg` (ties excluded). `p_value`
    is `1.0` when `n_effective` is 0. `verdict` is one of "more wins than
    losses", "more losses than wins", "tied", qualified by a weak/moderate/
    strong marker derived from the p-value -- never a bare numeric claim.

    Never imports scipy.
    """
    n_pos = sum(1 for d in deltas if d > 0)
    n_neg = sum(1 for d in deltas if d < 0)
    n_tie = sum(1 for d in deltas if d == 0)
    n_effective = n_pos + n_neg

    if n_effective == 0:
        p_value = 1.0
    else:
        k = min(n_pos, n_neg)
        tail = sum(math.comb(n_effective, i) for i in range(0, k + 1)) / (2**n_effective)
        p_value = min(1.0, 2 * tail)

    if n_pos == n_neg:
        base = "tied"
    elif n_pos > n_neg:
        base = "more wins than losses"
    else:
        base = "more losses than wins"

    marker = _sign_test_marker(p_value, n_effective)
    verdict = f"{marker}: {base}"

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_tie": n_tie,
        "n_effective": n_effective,
        "p_value": p_value,
        "verdict": verdict,
    }


def detectability_note(n_effective: int) -> str:
    """A sentence stating that at this N only medium-to-large effects are
    reliably detectable, so a null result reads as 'no detectable
    improvement at this N', never as 'no effect' (CONTEXT.md's honest-
    reporting constraint; RESEARCH.md Pitfall 9)."""
    return (
        f"At n_effective={n_effective} paired (non-tied) comparisons, only "
        "medium-to-large effects (rule-of-thumb Cohen's d roughly 0.5-0.8) "
        "are reliably detectable by any paired test; a null result here "
        "means 'no detectable improvement at this N', never 'no effect'."
    )


def summarize_arm_pair(
    t_key: str,
    arm_a: str,
    arm_b: str,
    rows_a: list[dict],
    rows_b: list[dict],
    seed: int = 0,
) -> dict:
    """Build the full per-T summary for one arm-pair comparison.

    Returns a dict carrying `t`, `arm_a`, `arm_b`, the full `pairs` list
    (the primary output -- always present, never dropped in favor of the
    mean), `n`, `mean_delta`, `ci_low`, `ci_high`, the `sign_test`
    sub-dict, and `detectability`.
    """
    pairs = paired_deltas(rows_a, rows_b)
    deltas = [pair["delta"] for pair in pairs]
    n = len(pairs)
    mean_delta = float(sum(deltas) / n) if n else 0.0
    ci_low, ci_high = bootstrap_ci(deltas, seed=seed)
    sign = sign_test(deltas)
    detectability = detectability_note(sign["n_effective"])

    return {
        "t": t_key,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "pairs": pairs,
        "n": n,
        "mean_delta": mean_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sign_test": sign,
        "detectability": detectability,
    }


def pool_across_t(summaries: list[dict]) -> dict:
    """Concatenate per-T `pairs` lists and recompute mean/CI/sign-test/
    detectability over the pooled set, so per-T AND pooled numbers are
    always both available (RESEARCH.md Pitfall 9: never report a single
    T's result alone).

    Raises `PairingError` if two summaries in the list compare different
    arm pairs (pooling base-vs-+A with base-vs-+B would silently average
    two different comparisons together).

    `pool_across_t([])` returns a zeroed summary with `n = 0` rather than
    raising.
    """
    if not summaries:
        return {
            "t": "pooled",
            "arm_a": None,
            "arm_b": None,
            "pairs": [],
            "n": 0,
            "mean_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "sign_test": sign_test([]),
            "detectability": detectability_note(0),
        }

    arm_a = summaries[0]["arm_a"]
    arm_b = summaries[0]["arm_b"]
    for summary in summaries[1:]:
        if summary["arm_a"] != arm_a or summary["arm_b"] != arm_b:
            raise PairingError(
                "pool_across_t: summaries compare different arm pairs -- "
                f"({arm_a!r}, {arm_b!r}) vs ({summary['arm_a']!r}, {summary['arm_b']!r})"
            )

    pairs = [pair for summary in summaries for pair in summary["pairs"]]
    deltas = [pair["delta"] for pair in pairs]
    n = len(pairs)
    mean_delta = float(sum(deltas) / n) if n else 0.0
    ci_low, ci_high = bootstrap_ci(deltas, seed=0)
    sign = sign_test(deltas)
    detectability = detectability_note(sign["n_effective"])

    return {
        "t": "pooled",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "pairs": pairs,
        "n": n,
        "mean_delta": mean_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sign_test": sign,
        "detectability": detectability,
    }


def wilcoxon_cross_check(deltas: list[float]) -> float | None:
    """OPTIONAL, TERTIARY cross-check only -- never the deciding number.

    Returns the two-sided p-value from `scipy.stats.wilcoxon` over the
    non-zero deltas, or `None` when scipy is unavailable (import is lazy,
    performed INSIDE this function) or when there are too few non-zero
    deltas for scipy to compute a result. This statistic is explicitly
    unreliable below roughly 20-30 non-tied pairs (its normal-
    approximation p-value is a poor fit at the N this phase will actually
    see) and must never be treated as the deciding number for CW-08 --
    the sign test and bootstrap CI above are primary.
    """
    try:
        import scipy.stats
    except ImportError:
        return None

    non_zero = [d for d in deltas if d != 0]
    if len(non_zero) < 1:
        return None

    try:
        result = scipy.stats.wilcoxon(non_zero)
    except ValueError:
        return None

    return float(result.pvalue)
