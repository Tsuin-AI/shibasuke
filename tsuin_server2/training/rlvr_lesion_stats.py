"""Exact-permutation stats + pooling gate for the depth-lesion sweep (quick
task 260830-dvo).

Written BEFORE the sweep runs, for the same reason `rlvr_toolcall_gate.py`
was: a stopping rule invented after seeing the numbers is a rule chosen to
bless them. The predecessor's own trap, recorded in its Traps section: "one
run lies" -- tools-header cost moved 15% -> 9.1% with 4 runs/arm, and layer 9
scored 0.0843 then 0.0671 retrained. This module exists so "is window W
different from the anchor" is a command, not mental arithmetic over a table
of means.

WHY EXACT PERMUTATION, NOT A T-TEST
------------------------------------
With 4 runs per arm there is no asymptotic justification for a normal
approximation. An exact permutation test over all C(n_a+n_b, n_a) partitions
of the pooled run means has no such assumption and is exactly what the
predecessor used to reach p=0.0286 (quick task 260824-tlv, tools-header
cost). At n=4 vs n=4 that is 70 partitions and a floor of 2/70 = 0.0286 --
the smallest p-value this test can ever report at this sample size.

WHY A POOLING GATE
-------------------
Two boxes ran this sweep in parallel and the box is a confound the split
introduces. A masked-arm result JSON with no lesion record in its `config`
block is a plausible number from a mask that may not have run at all (the
project's standing "assert the mechanism ran" rule); pooling files recorded
on different boxes into one permutation test compares numbers that were
never measured under the same conditions. Both are refused as ERRORS, not
warnings -- the pooling gate raises rather than printing a caveat, because a
caveat is easy to skim past and a raised exception is not.

    ./.venv310/bin/python -m training.rlvr_lesion_stats \\
        --arm-a lesion-keep-08-11-r1.json ... --arm-b anchor-zeroed-tsuin-s2-r1.json ...
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path


def natural_strict(result_json: dict) -> int:
    """Pull the natural arm's `strict` count out of a baseline result JSON's
    `summary` block."""
    return result_json["summary"]["natural"]["counts"].get("strict", 0)


def voice_rouge(result_json: dict) -> float:
    """Pull the voice-quality mean ROUGE-L out of an `rlvr_twin_quality`
    result JSON. Voice result JSONs carry the metric at the TOP LEVEL as
    `mean_rougeL` and have no `summary` block at all -- they are a different
    shape from the calling-baseline JSONs `natural_strict` reads.

    Raises rather than defaulting to 0.0: a reader that quietly returns 0.0
    on a missing key would make every voice arm look identical and
    manufacture p=1.0 from a reader bug, not from the data -- the same
    "plausible number from machinery doing nothing" failure this project has
    hit repeatedly (see module docstring).
    """
    if "mean_rougeL" not in result_json:
        raise ValueError(
            "expected a voice-shaped result with a top-level 'mean_rougeL' key, "
            f"got keys {sorted(result_json.keys())} -- this looks like a "
            "calling-shaped result JSON (summary.natural...), not a voice one"
        )
    return float(result_json["mean_rougeL"])


METRICS = {
    "natural-strict": natural_strict,
    "voice-rougeL": voice_rouge,
}

# Label used in the final p-value line and, for natural-strict, must remain
# EXACTLY "natural strict" for back-compat with every committed 260830-dvo
# calling command.
METRIC_LABELS = {
    "natural-strict": "natural strict",
    "voice-rougeL": "voice-rougeL",
}


def _between_run_sem(vals: list[float]) -> float:
    """Sample standard error of the mean over BETWEEN-RUN means (i.e. over
    the n run-level values themselves, not over the within-run rows). This is
    a different quantity from a voice JSON's own `sem` field, which is a
    WITHIN-RUN standard error across the 45 held-out rows of that one run --
    conflating the two is the specific error this task's pre-registration
    forbids."""
    n = len(vals)
    if n < 2:
        return 0.0
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return (var ** 0.5) / (n ** 0.5)


def exact_permutation_p(a: list[float], b: list[float]) -> float:
    """Two-sided exact permutation test on the difference of means, over all
    C(n_a+n_b, n_a) partitions of the pooled values into groups of size n_a
    and n_b. With 4 vs 4 this is 70 partitions and a floor of 2/70 = 0.0286,
    the same instrument that produced the predecessor's p=0.0286.
    """
    pooled = list(a) + list(b)
    n = len(pooled)
    n_a = len(a)
    if n_a == 0 or n_a == n:
        raise ValueError("both arms must be non-empty to run a permutation test")
    observed = abs(sum(a) / len(a) - sum(b) / len(b))

    indices = range(n)
    count = 0
    total = 0
    for combo in itertools.combinations(indices, n_a):
        combo_set = set(combo)
        group_a = [pooled[i] for i in combo]
        group_b = [pooled[i] for i in indices if i not in combo_set]
        stat = abs(sum(group_a) / len(group_a) - sum(group_b) / len(group_b))
        total += 1
        if stat >= observed - 1e-9:
            count += 1
    return count / total


class PoolingGateError(ValueError):
    """A file failed the pooling gate: it must not be combined into one test."""


def _load_result(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pooling_gate(named: list[tuple[str, dict]]) -> None:
    """Refuse to pool a set of result files unless BOTH:

    1. every masked-arm file (config.adapter_layers is set) carries its
       lesion record (config.lesion_touched is truthy) -- a masked file with
       no lesion record cannot prove its mask actually ran;
    2. every file that recorded a `config.host` agrees on that host -- window
       results measured on different boxes are not comparable and must not
       be ranked or tested against each other.

    Anchor files (no `adapter_layers`) are exempt from rule 1: they carry no
    mask to prove.
    """
    hosts: dict[str, str] = {}
    for path, data in named:
        cfg = data.get("config", {})
        if cfg.get("adapter_layers") and not cfg.get("lesion_touched"):
            raise PoolingGateError(
                f"{path}: masked arm (adapter_layers={cfg.get('adapter_layers')}) has "
                "no lesion record in config (lesion_touched is missing/zero) -- "
                "refusing to pool a file that cannot prove its mask ran."
            )
        host = cfg.get("host")
        if host:
            hosts[path] = host
    distinct = sorted(set(hosts.values()))
    if len(distinct) > 1:
        detail = ", ".join(f"{p}={h}" for p, h in hosts.items())
        raise PoolingGateError(
            f"files were recorded on different boxes ({distinct}) -- window results "
            f"measured on different boxes are not comparable and must not be pooled "
            f"into one permutation test. ({detail})"
        )


def _arm_summary(label: str, paths: list[str], results: list[dict], metric: str) -> list[float]:
    extractor = METRICS[metric]
    vals = [extractor(d) for d in results]
    print(f"\n{label} ({len(paths)} runs):")
    if metric == "voice-rougeL":
        for p, d, v in zip(paths, results, vals):
            cfg = d.get("config", {})
            print(f"  {p}")
            print(f"    n={d.get('n')}  mean_rougeL={v:.4f}  "
                  f"sem(WITHIN-RUN, {d.get('n')} rows)={d.get('sem', float('nan')):.4f}  "
                  f"adapter_layers={cfg.get('adapter_layers')}  "
                  f"adapter_layer_mode={cfg.get('adapter_layer_mode')}  "
                  f"lesion_touched={cfg.get('lesion_touched')}")
        mean = sum(vals) / len(vals) if vals else 0.0
        between_sem = _between_run_sem(vals)
        print(f"  run means: {[f'{v:.4f}' for v in vals]}")
        print(f"  arm mean={mean:.4f}  sem(BETWEEN-RUN, n={len(vals)} runs)={between_sem:.4f}")
    else:
        for p, d, v in zip(paths, results, vals):
            nat, exp, neg = (d["summary"]["natural"], d["summary"]["explicit"],
                            d["summary"]["no_tool_needed"])
            print(f"  {p}")
            print(f"    natural strict={v}/{nat['n']}  explicit={exp['called_a_tool']}/{exp['n']}  "
                  f"no_tool_needed={neg['called_a_tool']}/{neg['n']}")
        mean = sum(vals) / len(vals) if vals else 0.0
        print(f"  run means: {vals}  mean={mean:.2f}")
    return vals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-a", nargs="+", required=True, help="result JSONs for arm A")
    ap.add_argument("--arm-b", nargs="+", required=True, help="result JSONs for arm B")
    ap.add_argument("--label-a", default="arm-a")
    ap.add_argument("--label-b", default="arm-b")
    ap.add_argument("--metric", default="natural-strict", choices=tuple(METRICS.keys()),
                     help="Which metric to extract from each result JSON. "
                          "'natural-strict' (default) reads calling-baseline JSONs "
                          "(summary.natural.counts.strict), unchanged from before this flag "
                          "existed. 'voice-rougeL' reads rlvr_twin_quality voice JSONs "
                          "(top-level mean_rougeL).")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    results_a = [_load_result(p) for p in args.arm_a]
    results_b = [_load_result(p) for p in args.arm_b]

    pooling_gate(list(zip(args.arm_a, results_a)) + list(zip(args.arm_b, results_b)))

    a_vals = _arm_summary(args.label_a, args.arm_a, results_a, args.metric)
    b_vals = _arm_summary(args.label_b, args.arm_b, results_b, args.metric)

    p_value = exact_permutation_p(a_vals, b_vals)

    print(f"\nexact permutation p-value ({METRIC_LABELS[args.metric]}, "
          f"{args.label_a} vs {args.label_b}, "
          f"n={len(a_vals)} vs {len(b_vals)}): {p_value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
