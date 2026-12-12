"""Pre-registered gates + Stage-2 window selection for 260913-jo2 (teacher-DPO layer
localization sweep). Written and committed BEFORE any GPU result JSON exists to look at,
per this project's standing discipline (see hmb_gates.py / wo2_gates.py / dvo's own gates).

Every formula here is transcribed verbatim from `jo2-prereg.json` (noise_floors,
stage1_gates, stage2_window_selection_rule, stage2_arms) -- this module does not invent a
threshold, it only implements the ones already fixed in the prereg. `exact_permutation_p` /
`_between_run_sem` / `pooling_gate` are imported UNCHANGED from `rlvr_lesion_stats` (per the
plan's key_links), never reimplemented.

Subcommands:
    stage1   -- reads results/stage1/*.json, writes jo2-stage1-gates.json +
                jo2-stage2-selection.json (or, with --check, re-derives both and diffs
                against the committed files, exiting nonzero on any difference).
    stage2   -- same shape for results/stage2/*.json -> jo2-stage2-gates.json.
    order    -- asserts, via `git log`, that the prereg commit precedes the APPROVAL
                commit, which precedes the first commit touching results/.
    parity   -- G6: local sha256 == on-box sha256 for a pinned file set (see `pin`),
                after a local-root-to-actual-root rewrite. Exits 3 on any mismatch.
    pin      -- writes jo2-instrument-pin.json: sha256 of every instrument/module/data
                file this run reads, grouped by sync root (training/teacher_twin/quick).
    per-check -- PR-18 Correction 2 (dated 2026-09-14 UTC): reads results/stage1/*.json
                and/or results/stage2/*.json (no GPU, no new generation) and writes, per
                arm, the mean +/- sd over draws of each of the 7 S checks plus the 3
                guards. DESCRIPTIVE SECONDARY ONLY -- no new gates, no effect on the
                primary S verdict, windows, n, recipe or verdict precedence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlvr_lesion_stats import exact_permutation_p, _between_run_sem, pooling_gate  # noqa: E402,F401

NUM_WINDOWS = 9
WINDOW_SIZE = 4
S_BINOMIAL_N = 840  # 7 style markers * 120 completions/draw -- PR-9's fixed floor denominator.
EXIT_G6_MISMATCH = 3

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"


# =============================================================================
# pure stats
# =============================================================================


def mean(xs: Sequence[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def sample_var(xs: Sequence[float]) -> Tuple[float, int]:
    """(variance, degrees_of_freedom). ddof=1; (0.0, 0) when n < 2 -- contributes
    nothing to a pooled SD (its df is 0), never a divide-by-zero."""
    xs = list(xs)
    n = len(xs)
    if n < 2:
        return 0.0, 0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - 1), n - 1


def pooled_sd(groups: Sequence[Sequence[float]]) -> float:
    """df-weighted pooled SD across groups: sqrt(sum(df_i * var_i) / sum(df_i))."""
    total_dfvar = 0.0
    total_df = 0
    for g in groups:
        var, df = sample_var(g)
        total_dfvar += df * var
        total_df += df
    if total_df == 0:
        return 0.0
    return math.sqrt(total_dfvar / total_df)


def ceil4(x: float) -> float:
    """Ceil to 4 decimals -- PR-9: 'every band ceil'd to 4 decimals (only widens it)'."""
    return math.ceil(x * 10000) / 10000


def binomial_floor(sbar: float, n: int = S_BINOMIAL_N) -> float:
    sbar = min(max(sbar, 0.0), 1.0)
    return math.sqrt(sbar * (1 - sbar) / n)


def compute_sigma_eval(stock: Sequence[float], zeroed: Sequence[float], intact: Sequence[float]) -> float:
    pooled = pooled_sd([stock, zeroed, intact])
    floor = binomial_floor(mean(stock))
    return ceil4(max(pooled, floor))


def h1(sigma_eval_val: float) -> float:
    return ceil4(2 * sigma_eval_val * math.sqrt(1 + 1 / 4))


def se4(sigma_eval_val: float) -> float:
    return ceil4(sigma_eval_val * math.sqrt(1 / 2))


def compute_sigma_train(arm_scores: Dict[str, Sequence[float]], floor: float) -> float:
    pooled = pooled_sd(list(arm_scores.values()))
    return ceil4(max(pooled, floor))


def se_pair(sigma_train_val: float) -> float:
    return ceil4(sigma_train_val * math.sqrt(1 / 2))


def h_stock(sigma_train_val: float, sigma_eval_val: float) -> float:
    return ceil4(2 * math.sqrt(sigma_train_val ** 2 / 4 + sigma_eval_val ** 2 / 3))


# =============================================================================
# Stage-1 gates
# =============================================================================


def instrument_gate(
    stock: Sequence[float], zeroed: Sequence[float], intact_r101: float, intact_drift: float,
    oracle_mean: float, sigma_eval_val: float, h1_val: float, lesion_counts_exact: bool,
) -> Dict[str, Any]:
    checks = {
        "zeroed_vs_stock_within_band": abs(mean(zeroed) - mean(stock)) <= 2 * sigma_eval_val * math.sqrt(1 / 4 + 1 / 3),
        "oracle_at_least_0_95": oracle_mean >= 0.95,
        "intact_drift_within_h1": abs(intact_drift - intact_r101) <= h1_val,
        "lesion_record_counts_exact": bool(lesion_counts_exact),
    }
    return {"pass": all(checks.values()), "checks": checks}


def positive_control_gate(posctrl: Sequence[float], stock: Sequence[float], sigma_eval_val: float) -> Dict[str, Any]:
    diff = mean(posctrl) - mean(stock)
    threshold = 2 * sigma_eval_val * math.sqrt(2 / 3)
    if diff >= threshold:
        state = "PASS"
    elif diff <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "diff": diff, "threshold": threshold}


def s1a_gate(intact: Sequence[float], zeroed: Sequence[float], se4_val: float) -> Dict[str, Any]:
    d = mean(intact) - mean(zeroed)
    p = exact_permutation_p(list(intact), list(zeroed))
    if d >= 2 * se4_val and p <= 0.0286:
        state = "PASS"
    elif d <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "d": d, "p": p, "threshold": 2 * se4_val}


def s1b_gate(s_keep: Dict[int, float], zeroed_mean: float, h1_val: float) -> Dict[str, Any]:
    separated = sorted(w for w, v in s_keep.items() if (v - zeroed_mean) >= h1_val)
    return {"state": "PASS" if separated else "FAIL", "separated_windows": separated}


def lesion_has_power(s1a_state: str, s1b_state: str) -> bool:
    return s1a_state == "PASS" and s1b_state == "PASS"


def sufficiency_necessity(
    s_keep: Dict[int, float], s_zero: Dict[int, float], intact_mean: float, zeroed_mean: float,
) -> Dict[int, Dict[str, Any]]:
    denom = intact_mean - zeroed_mean
    out: Dict[int, Dict[str, Any]] = {}
    for w in sorted(set(s_keep) | set(s_zero)):
        suff = ((s_keep[w] - zeroed_mean) / denom) if (w in s_keep and denom != 0) else None
        nec = ((intact_mean - s_zero[w]) / denom) if (w in s_zero and denom != 0) else None
        localized = (suff is not None and nec is not None and suff >= 0.5 and nec >= 0.5)
        out[w] = {"sufficiency": suff, "necessity": nec, "localized": bool(localized)}
    return out


# =============================================================================
# Stage-2 window selection (PR-11)
# =============================================================================


def rank_windows(s_keep: Dict[int, float], norm_share: Dict[int, float]) -> List[int]:
    """Descending by S_keep; ties -> lower update-norm share, then lower index."""
    windows = list(range(NUM_WINDOWS))
    return sorted(windows, key=lambda w: (-s_keep.get(w, 0.0), norm_share.get(w, 0.0), w))


def rank_windows_by_norm_share(norm_share: Dict[int, float]) -> List[int]:
    windows = list(range(NUM_WINDOWS))
    return sorted(windows, key=lambda w: (-norm_share.get(w, 0.0), w))


def rule_a_candidates(ranking: List[int], separated: Sequence[int]) -> List[int]:
    separated_set = set(separated)
    candidates = [w for w in ranking if w in separated_set][:3]
    if len(candidates) == 1:
        for w in ranking:
            if w not in candidates:
                candidates.append(w)
                break
    return candidates


def rule_b_candidates(norm_share: Dict[int, float]) -> List[int]:
    return rank_windows_by_norm_share(norm_share)[:3]


def select_control(candidates: Sequence[int], ranking: List[int]) -> Tuple[int, bool]:
    """Lowest-ranked (worst) non-candidate window not adjacent (index differs by 1) to
    any candidate; if none exists, the lowest-ranked non-candidate overall, flagged
    adjacency-relaxed."""
    cand_set = set(candidates)
    worst_first = list(reversed(ranking))
    for w in worst_first:
        if w not in cand_set and not any(abs(w - c) == 1 for c in cand_set):
            return w, False
    for w in worst_first:
        if w not in cand_set:
            return w, True
    raise ValueError("select_control: no non-candidate window available")


def select_stage2_windows(
    lesion_power: bool, s_keep: Dict[int, float], norm_share: Dict[int, float],
    separated_windows: Sequence[int],
) -> Dict[str, Any]:
    if lesion_power:
        ranking = rank_windows(s_keep, norm_share)
        candidates = rule_a_candidates(ranking, separated_windows)
        rule = "A"
    else:
        ranking = rank_windows_by_norm_share(norm_share)
        candidates = rule_b_candidates(norm_share)
        rule = "B"
    control, relaxed = select_control(candidates, ranking)
    return {
        "rule": rule,
        "candidates": candidates,
        "control": control,
        "adjacency_relaxed": relaxed,
        "ranking": ranking,
    }


# =============================================================================
# Stage-2 gates (PR-12)
# =============================================================================


def installs_gate(arm_scores: Sequence[float], stock_scores: Sequence[float], h_stock_val: float) -> Dict[str, Any]:
    diff = mean(arm_scores) - mean(stock_scores)
    all_exceed = bool(arm_scores) and all(s > max(stock_scores) for s in arm_scores)
    if diff >= h_stock_val and all_exceed:
        state = "PASS"
    elif diff <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "diff": diff, "threshold": h_stock_val, "all_seeds_exceed_max_stock": all_exceed}


def better_gate(candidate_scores: Sequence[float], ctrl_scores: Sequence[float], se_pair_val: float) -> Dict[str, Any]:
    diff = mean(candidate_scores) - mean(ctrl_scores)
    p = exact_permutation_p(list(candidate_scores), list(ctrl_scores))
    if p <= 0.0286 and diff >= 2 * se_pair_val:
        state = "PASS"
    elif diff <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "diff": diff, "p": p, "threshold": 2 * se_pair_val}


def recovery_fraction(candidate_scores: Sequence[float], stock_scores: Sequence[float], full_scores: Sequence[float]) -> Dict[str, Any]:
    denom = mean(full_scores) - mean(stock_scores)
    f = ((mean(candidate_scores) - mean(stock_scores)) / denom) if denom != 0 else None
    p = exact_permutation_p(list(candidate_scores), list(full_scores))
    return {"f": f, "p_vs_full": p}


def void_gate(full_scores: Sequence[float], stock_scores: Sequence[float], sigma_train_full_only: float, sigma_eval_val: float) -> Dict[str, Any]:
    h_stock_full = h_stock(sigma_train_full_only, sigma_eval_val)
    diff = mean(full_scores) - mean(stock_scores)
    is_void = diff < 2 * h_stock_full
    return {"is_void": is_void, "h_stock_full": h_stock_full, "diff": diff}


VERDICT_PRECEDENCE = [
    "VOID-NO-DYNAMIC-RANGE", "DEPTH-SELECTIVE", "DEPTH-FREE", "WINDOW-REFUSES", "UNREADABLE",
]


def stage2_verdict(
    is_void: bool, candidate_better: Dict[str, str], ctrl_installs: str, full_installs: str,
    window_installs: Dict[str, str],
) -> str:
    if is_void:
        return "VOID-NO-DYNAMIC-RANGE"
    if any(v == "PASS" for v in candidate_better.values()):
        return "DEPTH-SELECTIVE"
    if all(v != "PASS" for v in candidate_better.values()) and ctrl_installs == "PASS":
        return "DEPTH-FREE"
    if full_installs == "PASS" and all(v != "PASS" for v in window_installs.values()):
        return "WINDOW-REFUSES"
    return "UNREADABLE"


# =============================================================================
# TRADE flag (PR-13)
# =============================================================================


def trade_flag(stock_guard_rate: float, arm_guard_rate: float, n: int = 120) -> bool:
    band = 2 * math.sqrt(
        stock_guard_rate * (1 - stock_guard_rate) / n + arm_guard_rate * (1 - arm_guard_rate) / n
    )
    return (stock_guard_rate - arm_guard_rate) > band


# =============================================================================
# Per-check secondary output (PR-18 Correction 2, dated 2026-09-14 UTC).
#
# DESCRIPTIVE SECONDARY ONLY -- adds NO new gates, has NO effect on the primary S verdict,
# the windows, n, the recipe, or the verdict precedence (PR-1..PR-17 unchanged). For every
# Stage-2 arm (and a re-tabulation of every Stage-1 arm from its existing result JSONs),
# reports the pass rate of each of the 7 S checks plus the 3 guards, as mean +/- sd over the
# arm's draws. Reads only `aggregate.marker_rates` / `aggregate.guard_rates`, which every
# result JSON already carries (teacher_style_eval writes them per draw) -- this tabulation
# is GPU-free: it never touches the model or the GPU, only completions already stored.
# =============================================================================

PER_CHECK_NAMES: List[str] = [
    # 7 S markers (PR-7)
    "addresses_by_name", "second_person", "no_third_person", "one_question",
    "numbered_steps", "quotes_student", "length_in_band",
    # 3 guards (PR-7), never folded into S
    "headers_present", "rewrites_clean", "name_leak_clean",
]


def per_check_rates_for_draw(result: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """One draw's per-check pass rates, keyed by PER_CHECK_NAMES. A check absent from a
    draw's aggregate (e.g. a synthetic/test fixture with only mean_s) reads as None and is
    excluded from that check's mean/sd, never coerced to 0.0."""
    agg = result.get("aggregate", {}) or {}
    rates: Dict[str, float] = {}
    rates.update(agg.get("marker_rates", {}) or {})
    rates.update(agg.get("guard_rates", {}) or {})
    return {name: rates.get(name) for name in PER_CHECK_NAMES}


def per_check_secondary_for_arm(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """draws: the raw result-JSON dicts for one arm's eval-seed draws. Returns, per check,
    {mean, sd, n_draws} -- sd is the sample SD (ddof=1) over the arm's draws, 0.0 when fewer
    than 2 draws carry that check (matches `sample_var`'s df=0 convention elsewhere in this
    module: never a divide-by-zero, never fabricated spread)."""
    per_draw = [per_check_rates_for_draw(d) for d in draws]
    out: Dict[str, Any] = {}
    for check in PER_CHECK_NAMES:
        vals = [pd[check] for pd in per_draw if pd.get(check) is not None]
        var, df = sample_var(vals)
        out[check] = {
            "mean": mean(vals) if vals else None,
            "sd": math.sqrt(var) if df > 0 else 0.0,
            "n_draws": len(vals),
        }
    return out


def _load_glob(results_dir: Path, pattern: str) -> List[Dict[str, Any]]:
    return [_load_json(p) for p in sorted(Path(results_dir).glob(pattern))]


def stage1_arm_raw_groups(results_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Every Stage-1 arm's raw draws, grouped by arm name -- the same file-naming
    convention `load_stage1_results` already reads, kept in one place so a future rename
    only has to change one function."""
    results_dir = Path(results_dir)
    groups: Dict[str, List[Dict[str, Any]]] = {
        "stock": _load_glob(results_dir, "stock-seed*.json"),
        "posctrl": _load_glob(results_dir, "posctrl-seed*.json"),
        "zeroed": _load_glob(results_dir, "zeroed-seed*.json"),
        "intact": _load_glob(results_dir, "intact-seed*.json"),
        "intact_drift": _load_glob(results_dir, "intact-drift-seed*.json"),
        "oracle": _load_glob(results_dir, "oracle.json"),
        "rejected_ref": _load_glob(results_dir, "rejected-ref.json"),
    }
    for w in range(NUM_WINDOWS):
        groups[f"keep_w{w}"] = _load_glob(results_dir, f"keep-w{w}-seed10*.json")
        groups[f"zero_w{w}"] = _load_glob(results_dir, f"zero-w{w}-seed10*.json")
    return {name: draws for name, draws in groups.items() if draws}


def stage2_arm_raw_groups(results_dir: Path, selection: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Every Stage-2 arm's raw draws: STOCK re-draws, FULL, the selected CTRL and each
    candidate -- the same naming convention `load_stage2_results` reads and
    `run-jo2-stage2.sh` writes (`stock2-seed*`, `full-seed*`, `win<idx>-seed*`)."""
    results_dir = Path(results_dir)
    groups: Dict[str, List[Dict[str, Any]]] = {
        "stock2": _load_glob(results_dir, "stock2-seed*.json"),
        "full": _load_glob(results_dir, "full-seed*.json"),
    }
    ctrl_idx = selection["control"]
    groups["ctrl"] = _load_glob(results_dir, f"win{ctrl_idx}-seed*.json")
    for idx in selection["candidates"]:
        groups[f"c{idx}"] = _load_glob(results_dir, f"win{idx}-seed*.json")
    return {name: draws for name, draws in groups.items() if draws}


def per_check_secondary_report(groups: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    return {name: per_check_secondary_for_arm(draws) for name, draws in groups.items()}


def cmd_per_check(args: argparse.Namespace) -> int:
    report: Dict[str, Any] = {}
    if args.stage1_results_dir:
        report["stage1"] = per_check_secondary_report(stage1_arm_raw_groups(Path(args.stage1_results_dir)))
    if args.stage2_results_dir:
        if not args.selection:
            print("[teacher_gates] per-check: --stage2-results-dir requires --selection", file=sys.stderr)
            return 1
        selection = _load_json(Path(args.selection))
        report["stage2"] = per_check_secondary_report(stage2_arm_raw_groups(Path(args.stage2_results_dir), selection))
    if not report:
        print("[teacher_gates] per-check: nothing to do (give --stage1-results-dir and/or --stage2-results-dir)", file=sys.stderr)
        return 1
    if args.check:
        existing = _load_json(Path(args.out))
        normalized = json.loads(json.dumps(report))
        if existing != normalized:
            print("[teacher_gates] per-check --check: MISMATCH", file=sys.stderr)
            return 1
        print("per-check --check: OK")
        return 0
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# G6 parity (module + data file hashing, local vs on-box)
# =============================================================================


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_group_hashes(root: Path, relative_files: Sequence[str]) -> Dict[str, str]:
    return {rel: sha256_file(Path(root) / rel) for rel in relative_files}


def compute_pin(groups: Dict[str, Tuple[Path, Sequence[str]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"groups": {}}
    for name, (root, files) in groups.items():
        out["groups"][name] = {"root_local": str(root), "files": compute_group_hashes(root, files)}
    return out


def check_parity(pin: Dict[str, Any], roots: Dict[str, str]) -> Dict[str, Any]:
    """`roots`: {group_name: actual_root_on_this_machine}. Recomputes sha256 for every
    file the pin recorded for that group under the actual root, and diffs. A group
    named in the pin but absent from `roots` is itself a mismatch (nothing to check
    against silently passes otherwise)."""
    mismatches: List[str] = []
    for name, group in pin.get("groups", {}).items():
        if name not in roots:
            mismatches.append(f"group {name!r}: no root given to check against")
            continue
        root = Path(roots[name])
        for rel, expected in group.get("files", {}).items():
            path = root / rel
            if not path.is_file():
                mismatches.append(f"{name}/{rel}: missing at {path}")
                continue
            actual = sha256_file(path)
            if actual != expected:
                mismatches.append(f"{name}/{rel}: local={expected} on-box={actual}")
    return {"ok": not mismatches, "mismatches": mismatches}


# =============================================================================
# result-JSON loading (I/O glue -- thin, the arithmetic above is what's unit-tested)
# =============================================================================


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_stage1_results(results_dir: Path) -> Dict[str, Any]:
    results_dir = Path(results_dir)
    stock = [_load_json(p) for p in sorted(results_dir.glob("stock-seed*.json"))]
    posctrl = [_load_json(p) for p in sorted(results_dir.glob("posctrl-seed*.json"))]
    zeroed = [_load_json(p) for p in sorted(results_dir.glob("zeroed-seed*.json"))]
    intact = [_load_json(p) for p in sorted(results_dir.glob("intact-seed*.json"))]
    intact_drift_files = sorted(results_dir.glob("intact-drift-seed*.json"))
    intact_drift = _load_json(intact_drift_files[0]) if intact_drift_files else None
    keep = {}
    for p in sorted(results_dir.glob("keep-w*-seed101.json")):
        idx = int(p.stem.split("-")[1][1:])
        keep[idx] = _load_json(p)
    zero = {}
    for p in sorted(results_dir.glob("zero-w*-seed101.json")):
        idx = int(p.stem.split("-")[1][1:])
        zero[idx] = _load_json(p)
    keep_extra: Dict[int, List[Dict[str, Any]]] = {}
    for p in sorted(results_dir.glob("keep-w*-seed10[234].json")):
        idx = int(p.stem.split("-")[1][1:])
        keep_extra.setdefault(idx, []).append(_load_json(p))
    oracle_files = sorted(results_dir.glob("oracle.json"))
    oracle = _load_json(oracle_files[0]) if oracle_files else None
    rejected_ref_files = sorted(results_dir.glob("rejected-ref.json"))
    rejected_ref = _load_json(rejected_ref_files[0]) if rejected_ref_files else None

    def s(d):
        return d["aggregate"]["mean_s"]

    lesion_counts_exact = True
    for d in zeroed:
        if d.get("config", {}).get("lesion_touched") != 252:
            lesion_counts_exact = False
    for d in keep.values():
        if d.get("config", {}).get("lesion_touched") != 224:
            lesion_counts_exact = False
    for d in zero.values():
        if d.get("config", {}).get("lesion_touched") != 28:
            lesion_counts_exact = False

    return {
        "stock": [s(d) for d in stock],
        "posctrl": [s(d) for d in posctrl],
        "zeroed": [s(d) for d in zeroed],
        "intact": [s(d) for d in intact],
        "intact_r101": s(intact[0]) if intact else None,
        "intact_drift": s(intact_drift) if intact_drift else None,
        "s_keep": {w: s(d) for w, d in keep.items()},
        "s_zero": {w: s(d) for w, d in zero.items()},
        "s_keep_extra": {w: [s(d) for d in ds] for w, ds in keep_extra.items()},
        "oracle_mean": s(oracle) if oracle else None,
        "rejected_ref_mean": s(rejected_ref) if rejected_ref else None,
        "lesion_counts_exact": lesion_counts_exact,
    }


def _run_stage1(results_dir: Path, norms_path: Optional[Path]) -> Dict[str, Any]:
    r = load_stage1_results(results_dir)
    sigma = compute_sigma_eval(r["stock"], r["zeroed"], r["intact"])
    h1_val = h1(sigma)
    se4_val = se4(sigma)

    instrument = instrument_gate(
        r["stock"], r["zeroed"], r["intact_r101"], r["intact_drift"], r["oracle_mean"] or 0.0,
        sigma, h1_val, r["lesion_counts_exact"],
    )
    posctrl_gate = positive_control_gate(r["posctrl"], r["stock"], sigma)
    s1a = s1a_gate(r["intact"], r["zeroed"], se4_val)
    s1b = s1b_gate(r["s_keep"], mean(r["zeroed"]), h1_val)
    power = lesion_has_power(s1a["state"], s1b["state"])
    shape = sufficiency_necessity(r["s_keep"], r["s_zero"], mean(r["intact"]), mean(r["zeroed"]))

    norm_share: Dict[int, float] = {}
    if norms_path and Path(norms_path).is_file():
        norms = _load_json(Path(norms_path))
        norm_share = {int(k): v["squared_frobenius_share"] for k, v in norms.get("windows", {}).items()}

    selection = select_stage2_windows(power, r["s_keep"], norm_share, s1b["separated_windows"])

    gates = {
        "sigma_eval": sigma, "h1": h1_val, "se4": se4_val,
        "instrument": instrument, "positive_control": posctrl_gate,
        "s1a": s1a, "s1b": s1b, "lesion_has_power": power,
        "sufficiency_necessity": shape,
    }
    return gates, selection


def cmd_stage1(args: argparse.Namespace) -> int:
    gates, selection = _run_stage1(Path(args.results_dir), Path(args.norms) if args.norms else None)
    if args.check:
        existing_gates = _load_json(Path(args.gates))
        existing_selection = _load_json(Path(args.selection))
        # Normalize the FRESHLY recomputed dicts through the same JSON round-trip the
        # on-disk files already went through (int keys -- sufficiency_necessity's window
        # indices -- become strings once serialized to JSON; comparing an in-memory
        # int-keyed dict against a disk-loaded str-keyed one would report a MISMATCH for
        # every re-check, a false positive that has nothing to do with the arithmetic).
        normalized_gates = json.loads(json.dumps(gates))
        normalized_selection = json.loads(json.dumps(selection))
        if existing_gates != normalized_gates or existing_selection != normalized_selection:
            print("[teacher_gates] stage1 --check: MISMATCH", file=sys.stderr)
            return 1
        print("stage1 --check: OK")
        return 0
    Path(args.gates).write_text(json.dumps(gates, indent=2), encoding="utf-8")
    Path(args.selection).write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"wrote {args.gates} and {args.selection}")
    return 0


def load_stage2_results(results_dir: Path, selection: Dict[str, Any]) -> Dict[str, Any]:
    results_dir = Path(results_dir)

    def s(d):
        return d["aggregate"]["mean_s"]

    def load_arm(prefix: str) -> List[float]:
        return [s(_load_json(p)) for p in sorted(results_dir.glob(f"{prefix}-seed*.json"))]

    stock = load_arm("stock2")
    full = load_arm("full")
    ctrl_idx = selection["control"]
    ctrl = load_arm(f"win{ctrl_idx}")
    candidates = {idx: load_arm(f"win{idx}") for idx in selection["candidates"]}
    return {"stock": stock, "full": full, "ctrl": ctrl, "candidates": candidates}


def _run_stage2(results_dir: Path, selection: Dict[str, Any]) -> Dict[str, Any]:
    r = load_stage2_results(results_dir, selection)
    sigma_eval_full_only = compute_sigma_eval(r["stock"], r["full"], r["full"])
    void = void_gate(r["full"], r["stock"], pooled_sd([r["full"]]), sigma_eval_full_only)

    all_arm_scores: Dict[str, Sequence[float]] = {"full": r["full"], "ctrl": r["ctrl"], **{f"c{idx}": v for idx, v in r["candidates"].items()}}
    sigma_train_val = compute_sigma_train(all_arm_scores, sigma_eval_full_only)
    se_pair_val = se_pair(sigma_train_val)
    h_stock_val = h_stock(sigma_train_val, sigma_eval_full_only)

    full_installs = installs_gate(r["full"], r["stock"], h_stock_val)
    ctrl_installs = installs_gate(r["ctrl"], r["stock"], h_stock_val)
    window_installs = {f"c{idx}": installs_gate(v, r["stock"], h_stock_val)["state"] for idx, v in r["candidates"].items()}
    window_installs["ctrl"] = ctrl_installs["state"]

    candidate_better = {f"c{idx}": better_gate(v, r["ctrl"], se_pair_val)["state"] for idx, v in r["candidates"].items()}
    recovery = {f"c{idx}": recovery_fraction(v, r["stock"], r["full"]) for idx, v in r["candidates"].items()}

    verdict = stage2_verdict(void["is_void"], candidate_better, ctrl_installs["state"], full_installs["state"], window_installs)

    return {
        "sigma_eval": sigma_eval_full_only, "sigma_train": sigma_train_val,
        "se_pair": se_pair_val, "h_stock": h_stock_val,
        "void": void, "full_installs": full_installs, "ctrl_installs": ctrl_installs,
        "window_installs": window_installs, "candidate_better": candidate_better,
        "recovery": recovery, "verdict": verdict,
    }


def cmd_stage2(args: argparse.Namespace) -> int:
    selection = _load_json(Path(args.selection))
    gates = _run_stage2(Path(args.results_dir), selection)
    if args.check:
        existing = _load_json(Path(args.gates))
        if existing != gates:
            print("[teacher_gates] stage2 --check: MISMATCH", file=sys.stderr)
            return 1
        print("stage2 --check: OK")
        return 0
    Path(args.gates).write_text(json.dumps(gates, indent=2), encoding="utf-8")
    print(f"wrote {args.gates}")
    return 0


def _git(args: Sequence[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def check_order(commits: Sequence[Tuple[str, str]], results_shas: Sequence[str]) -> Dict[str, Any]:
    """Pure logic: `commits` is (sha, subject) in chronological order (oldest first).

    Asserts the EARLIEST commit whose subject starts with 'prereg(260913-jo2)' precedes the
    LAST commit whose subject starts with 'chore(260913-jo2): user approval', which precedes
    every sha in `results_shas`.

    Deliberately EARLIEST prereg, not latest: a post-approval prereg Correction (PR-18, e.g.
    the VRAM headroom Correction) is ALSO committed with the 'prereg(260913-jo2)' subject
    prefix and is expected to land AFTER the approval commit -- gating on the latest prereg
    commit would make every legitimate post-approval Correction look like a violation. What
    this check actually guards is "a prereg existed and was approved before it was used",
    which only the FIRST prereg commit needs to satisfy."""
    order = {sha: i for i, (sha, _subj) in enumerate(commits)}
    prereg_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("prereg(260913-jo2)")]
    approval_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("chore(260913-jo2): user approval")]
    violations: List[str] = []
    if not prereg_positions:
        violations.append("no prereg(260913-jo2) commit found")
    if not approval_positions:
        violations.append("no approval commit found")
    if prereg_positions and approval_positions and min(prereg_positions) >= min(approval_positions):
        violations.append("no prereg(260913-jo2) commit precedes the approval commit")
    if approval_positions:
        approval_pos = max(approval_positions)
        for sha in results_shas:
            pos = order.get(sha)
            if pos is not None and pos <= approval_pos:
                violations.append(f"results commit {sha} does not follow the approval commit")
    return {"ok": not violations, "violations": violations}


def cmd_order(args: argparse.Namespace) -> int:
    quick_dir = Path(args.quick_dir)
    log = _git(["log", "--reverse", "--format=%H%x1f%s"], cwd=REPO_ROOT)
    commits = []
    for line in log.splitlines():
        if not line.strip():
            continue
        sha, subj = line.split("\x1f", 1)
        commits.append((sha, subj))
    results_dirs = [quick_dir / "results" / "stage1", quick_dir / "results" / "stage2"]
    results_shas: List[str] = []
    for rd in results_dirs:
        rel = rd.relative_to(REPO_ROOT)
        try:
            out = _git(["log", "--format=%H", "--", str(rel)], cwd=REPO_ROOT)
        except subprocess.CalledProcessError:
            continue
        results_shas.extend(s for s in out.splitlines() if s.strip())
    result = check_order(commits, results_shas)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def cmd_parity(args: argparse.Namespace) -> int:
    pin = _load_json(Path(args.pin))
    roots = {}
    for kv in args.root or []:
        name, _, path = kv.partition("=")
        roots[name] = path
    result = check_parity(pin, roots)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        return EXIT_G6_MISMATCH
    return 0


TRAINING_MODULE_FILES = [
    "teacher_style.py", "teacher_corpus.py", "teacher_dpo_run.py", "teacher_style_eval.py",
    "teacher_norms.py", "teacher_gates.py", "local_pipeline.py", "dpo_envelope_run.py",
    "dpo_envelope_pairs.py", "dataset_builder.py", "rlvr_toolcall_baseline.py",
    "rlvr_lesion_stats.py", "eval_harness.py",
]
TEACHER_TWIN_FILES = ["app.py", "data/samples.json"]


def cmd_pin(args: argparse.Namespace) -> int:
    quick_dir = Path(args.quick_dir)
    groups = {
        "training": (_TRAINING_DIR, TRAINING_MODULE_FILES),
        "teacher_twin": (REPO_ROOT / "teacher_twin", TEACHER_TWIN_FILES),
        "quick": (quick_dir, ["jo2-prereg.json", "corpus/pairs-train.json", "corpus/heldout.json"]),
    }
    pin = compute_pin(groups)
    Path(args.out).write_text(json.dumps(pin, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_gates: 260913-jo2 gates + selection")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1")
    p1.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "jo2-prereg.json"))
    p1.add_argument("--results-dir", required=True)
    p1.add_argument("--norms", default=None)
    p1.add_argument("--gates", required=True)
    p1.add_argument("--selection", required=True)
    p1.add_argument("--check", action="store_true")
    p1.set_defaults(func=cmd_stage1)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "jo2-prereg.json"))
    p2.add_argument("--selection", required=True)
    p2.add_argument("--results-dir", required=True)
    p2.add_argument("--gates", required=True)
    p2.add_argument("--check", action="store_true")
    p2.set_defaults(func=cmd_stage2)

    p3 = sub.add_parser("order")
    p3.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p3.set_defaults(func=cmd_order)

    p4 = sub.add_parser("parity")
    p4.add_argument("--pin", required=True)
    p4.add_argument("--root", action="append", help="group=path, repeatable")
    p4.set_defaults(func=cmd_parity)

    p5 = sub.add_parser("pin")
    p5.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p5.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "jo2-instrument-pin.json"))
    p5.set_defaults(func=cmd_pin)

    p6 = sub.add_parser("per-check", help="PR-18 Correction 2: descriptive per-check secondary output (no new gates)")
    p6.add_argument("--stage1-results-dir", default=None)
    p6.add_argument("--stage2-results-dir", default=None)
    p6.add_argument("--selection", default=None, help="required with --stage2-results-dir")
    p6.add_argument("--out", required=True)
    p6.add_argument("--check", action="store_true")
    p6.set_defaults(func=cmd_per_check)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
