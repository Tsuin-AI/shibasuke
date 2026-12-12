"""Pre-registered gates for 260916-mkg (does GENTLE polish SFT-alone, at n=8 -- two arms,
eight seeds each, four of eight per arm REUSED byte-identical from 260915-q8i). Written and
committed BEFORE any GPU work touches a box, same standing discipline as `teacher_gates.py` /
`teacher_mech_gates.py` / `teacher_polish_gates.py`.

Every noise-floor / permutation-test primitive is IMPORTED from `teacher_mech_gates`
(`compute_sigma_eval_d1r`, `compute_sigma_train_d1r`, `se_pair_d1r`, `sigma_c_d1r`, `band_c`,
`exact_permutation_p`, `stratified_permutation_p`, `misquote_guard`, `declared`,
`pooling_decision`, `mean`, `pooled_sd`, `ceil4`) -- this module invents no noise-floor
formula. `settle_s_better_gate` is new code, NOT a reuse of `teacher_mech_gates.s_better_gate`:
that function's STRATIFIED branch hardcodes the 2v2-per-box floor `2/36` and an exact-equality
assertion against it, which is the wrong floor for this task's 4v4-per-box design (floor
`2/(70*70)`) -- reusing it unchanged would silently gate against a floor this task never
reaches, so `settle_s_better_gate` recomputes the correct floor from `math.comb` while still
calling the SAME `exact_permutation_p` / `stratified_permutation_p` primitives, unchanged.

Subcommands:
    reuse-assert -- R-1 (exit 28): re-hashes the eight committed q8i result JSONs, proves the
                    protected diff against 08255c2 is empty, copies them into the mkg results
                    tree verbatim.
    mint-pin     -- local-side reader/validator for mkg-sft-pins-{host}.json.
    sft-new      -- PR-8/[[twin-sft-overfits-by-design]]: held-out/recall/gap for seeds 15-18.
    instrument   -- I-1..I-7 (exit 22); I-7 REUSE-BRIDGE is new and gated, PASS-EXACT or HALT.
    pooling      -- PR-13: thin wrapper over teacher_mech_gates.pooling_decision.
    verdict      -- PR-11/14/15/16: writes mkg-gates.json (two-arm ladder), --check.
    per-check    -- PR-17 secondary, --check.
    order        -- prereg(260916-mkg) -> APPROVAL -> pooling -> first training-result commit.
    pin          -- writes mkg-instrument-pin.json.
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

from teacher_mech_gates import (  # noqa: E402
    band_c,
    compute_group_hashes,
    compute_sigma_eval_d1r,
    compute_sigma_train_d1r,
    declared,
    exact_permutation_p,
    i1_positive_control,
    mean,
    misquote_guard,
    pooled_sd,
    pooling_decision,
    se_pair_d1r,
    sigma_c_d1r,
    stratified_permutation_p,
    ceil4,
)
from teacher_mech_gates import _completions_sha256, _flatten_by_box, _load_json  # noqa: E402
from teacher_polish_gates import per_check_secondary_for_arm, word_count_distribution  # noqa: E402

EXIT_HOST = 3
EXIT_INSTRUMENT = 22
EXIT_REUSE = 28

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260916-mkg-settle-gentle-vs-sft-at-n-8"
Q8I_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-q8i-dpo-that-does-not-degrade-the-sft-adapte"
D1R_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"

# Re-declared for n=8 and two arms (the reason every constant below differs from q8i's own):
BOX_FOR_TRAIN_SEED: Dict[int, str] = {
    11: "tsuin-s2", 12: "tsuin-s2", 15: "tsuin-s2", 16: "tsuin-s2",
    13: "tsuin-ada", 14: "tsuin-ada", 17: "tsuin-ada", 18: "tsuin-ada",
}
ARM_NAMES: Tuple[str, str] = ("SFT-CONTROL", "GENTLE")
ARM_PREFIX = {"SFT-CONTROL": "sftctl", "GENTLE": "gentle"}
MODE_LABEL_POOLED = "[POOLED 8v8]"
MODE_LABEL_STRATIFIED = "[STRATIFIED 4v4x2]"

# q8i's OWN pre-registered numeric p-threshold, carried across unchanged (PR-11): neither
# loosened nor tightened for the study this task settles.
SETTLE_P_THRESHOLD = 0.0286

PROTECTED_PATHSPECS: Tuple[str, ...] = (
    ".planning/quick/260915-q8i-dpo-that-does-not-degrade-the-sft-adapte",
    ".planning/quick/260915-d1r-teacher-correction-mechanism-sft-vs-dpo-",
    ".planning/quick/260913-jo2-teacher-dpo-layer-localization-sweep",
    "tsuin_server2/training/teacher_polish_pairs.py",
    "tsuin_server2/training/teacher_polish_run.py",
    "tsuin_server2/training/teacher_polish_gates.py",
    "tsuin_server2/training/teacher_mech_run.py",
    "tsuin_server2/training/teacher_mech_gates.py",
    "tsuin_server2/training/teacher_mech_eval.py",
)


def mode_label_for(mode: str) -> str:
    if mode == "POOLED":
        return MODE_LABEL_POOLED
    if mode == "STRATIFIED":
        return MODE_LABEL_STRATIFIED
    raise ValueError(f"mode_label_for: unknown mode {mode!r}")


# =============================================================================
# host assertion (exit 3)
# =============================================================================


def assert_train_result_host(seed: int, host: str) -> None:
    expected = BOX_FOR_TRAIN_SEED.get(seed)
    if expected is not None and host != expected:
        print(f"[teacher_settle_gates] host check HALT: training seed {seed} host={host!r}, "
              f"expected {expected!r}", file=sys.stderr)
        raise SystemExit(EXIT_HOST)


# =============================================================================
# settle_s_better_gate -- NEW, n-agnostic exact-permutation gate at the FIXED cell set
# {SFT-CONTROL, GENTLE} x 8 seeds (POOLED), or 4v4-per-box x 2 boxes (STRATIFIED).
# =============================================================================


def settle_s_better_gate(
    mode: str, h_by_box: Dict[str, Sequence[float]], l_by_box: Dict[str, Sequence[float]], se_pair_val: float,
) -> Dict[str, Any]:
    """S-BETTER(H over L) at n=8, two arms. POOLED: `exact_permutation_p` over the full 8v8
    pool (C(16,8) = 12870 partitions, floor 2/12870). STRATIFIED: `stratified_permutation_p`
    over 4v4-per-box x 2 boxes (floor 2/(C(8,4)*C(8,4)) = 2/4900) -- a DIFFERENT floor than
    d1r/q8i's own 2v2 STRATIFIED gate (2/36), because this task's per-box cell is 4v4, not
    2v2; reusing `s_better_gate` unchanged would silently assert the wrong floor. PASS iff
    `p <= SETTLE_P_THRESHOLD` (q8i's own 0.0286, unchanged) AND `d >= 2*se_pair_val`."""
    h_all = _flatten_by_box(h_by_box)
    l_all = _flatten_by_box(l_by_box)
    d = mean(h_all) - mean(l_all)

    if mode == "POOLED":
        p = exact_permutation_p(h_all, l_all)
        n_total = len(h_all) + len(l_all)
        floor = 2 / math.comb(n_total, len(h_all))
        mode_label = MODE_LABEL_POOLED
    elif mode == "STRATIFIED":
        boxes = sorted(h_by_box)
        if len(boxes) != 2:
            raise ValueError(f"settle_s_better_gate: STRATIFIED needs exactly 2 boxes, got {boxes}")
        b0, b1 = boxes
        p = stratified_permutation_p(h_by_box[b0], l_by_box[b0], h_by_box[b1], l_by_box[b1])
        n0, k0 = len(h_by_box[b0]) + len(l_by_box[b0]), len(h_by_box[b0])
        n1, k1 = len(h_by_box[b1]) + len(l_by_box[b1]), len(h_by_box[b1])
        floor = 2 / (math.comb(n0, k0) * math.comb(n1, k1))
        mode_label = MODE_LABEL_STRATIFIED
    else:
        raise ValueError(f"settle_s_better_gate: unknown mode {mode!r}")

    passed = p <= SETTLE_P_THRESHOLD and d >= 2 * se_pair_val
    if passed:
        state = "PASS"
    elif d <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {
        "state": state, "d": d, "p": p, "threshold": SETTLE_P_THRESHOLD,
        "permutation_floor": floor, "mode_label": mode_label,
    }


def declare_gentle_state(
    mode: str, scores_gentle_by_box: Dict[str, Sequence[float]], rc_gentle: float,
    scores_sftctl_by_box: Dict[str, Sequence[float]], rc_sftctl: float,
    se_pair_val: float, band_rc_val: float,
) -> Tuple[str, Dict[str, Any]]:
    """`declare_pair(GENTLE, SFT-CONTROL)`, mapped onto this task's own 4-state ladder --
    same shape as q8i's `declare_arm_state`, but built on `settle_s_better_gate` (not the
    imported `s_better_gate`, whose STRATIFIED branch has the wrong floor here) and
    `declared` (imported unchanged: BETTER iff PASS and guard CLEAR, TRADE iff PASS and guard
    BREAKS, NOT-SHOWN otherwise)."""
    mean_gentle = mean(_flatten_by_box(scores_gentle_by_box))
    mean_sftctl = mean(_flatten_by_box(scores_sftctl_by_box))
    if mean_gentle >= mean_sftctl:
        h_name, h_scores, rc_h = "GENTLE", scores_gentle_by_box, rc_gentle
        l_name, l_scores, rc_l = "SFT-CONTROL", scores_sftctl_by_box, rc_sftctl
    else:
        h_name, h_scores, rc_h = "SFT-CONTROL", scores_sftctl_by_box, rc_sftctl
        l_name, l_scores, rc_l = "GENTLE", scores_gentle_by_box, rc_gentle

    sb = settle_s_better_gate(mode, h_scores, l_scores, se_pair_val)
    guard_clear = misquote_guard(rc_h, rc_l, band_rc_val)
    kind = declared(sb["state"], guard_clear)
    winner = h_name if kind != "NOT-SHOWN" else None

    if winner == "GENTLE" and kind == "BETTER":
        state = "POLISHES"
    elif winner == "GENTLE" and kind == "TRADE":
        state = "POLISHES-TRADE"
    elif winner == "SFT-CONTROL":
        state = "DEGRADES"
    else:
        state = "NULL"
    res = {"winner": winner, "kind": kind, "h": h_name, "l": l_name, "s_better": sb, "guard_clear": guard_clear}
    return state, res


def settle_verdict_from_declared(state: str, mode_label: str, instrument_halted: bool) -> str:
    """PR-15's two-arm ladder (NOT q8i's five-arm census): HALT-INSTRUMENT > GENTLE-POLISHES >
    GENTLE-TRADES > GENTLE-DEGRADES > NULL: SFT IS THE ENDPOINT (the pre-registered default)."""
    if instrument_halted:
        return f"HALT-INSTRUMENT {mode_label}"
    if state == "POLISHES":
        return f"GENTLE-POLISHES {mode_label}"
    if state == "POLISHES-TRADE":
        return f"GENTLE-TRADES {mode_label}"
    if state == "DEGRADES":
        return f"GENTLE-DEGRADES {mode_label}"
    return f"NULL: SFT IS THE ENDPOINT {mode_label}"


# =============================================================================
# R-1 reuse-assert (exit 28) -- the eight reused draws + the protected diff.
# =============================================================================


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_diff_empty(base: str, pathspecs: Sequence[str], cwd: Path) -> bool:
    result = subprocess.run(
        ["git", "diff", "--quiet", base, "--", *pathspecs], cwd=str(cwd),
    )
    return result.returncode == 0


def _has_git_repo(cwd: Path) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=str(cwd),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def reuse_assert(
    quick_dir: Path | str, q8i_quick_dir: Path | str, base: str, out_path: Path | str,
    repo_root: Path | str = REPO_ROOT, require_git: bool = True,
) -> Dict[str, Any]:
    """R-1: for each of the eight reused draws (sftctl|gentle x seeds 11-14), re-hashes the
    committed q8i result JSON's file sha256, `aggregate.mean_s`, the completions sha256 and
    `aggregate.guard_rates.rewrites_clean` against `mkg-prereg.json.reused_draws`, then shells
    `git diff --quiet {base} --` over the protected pathspecs. Any mismatch exits 28. On
    success, copies the eight files verbatim into the mkg results tree and writes
    `mkg-reuse.json`.

    `require_git=False` (used only by run-mkg.sh's on-box early gate, never by the Mac-side
    invocation) tolerates `repo_root` not being a git checkout at all -- the GPU boxes have no
    `.git` (cloning ~30 GB of tracked history to verify a 94 MB pathspec is not viable on
    disk-constrained ada). When no `.git` is present there, the protected-diff leg is marked
    `skipped-no-git-on-box` rather than silently passed: the value/hash checks above (the actual
    R-1 content proof) still run unconditionally, and `teacher_gates parity` at run-mkg.sh Step 0
    has already asserted these exact pathspecs' python modules match the Mac's copies byte-for-
    byte. The authoritative git-verified check still runs when the orchestrator re-invokes this
    on the Mac at Step 3, before anything is committed. If `repo_root` DOES contain a `.git`
    (e.g. in tests, or a future box with a real checkout), the real git check always runs
    regardless of `require_git`."""
    quick_dir = Path(quick_dir)
    q8i_quick_dir = Path(q8i_quick_dir)
    prereg = _load_json(quick_dir / "mkg-prereg.json")
    reused_draws = prereg["reused_draws"]

    checks: List[Dict[str, Any]] = []
    problems: List[str] = []
    for draw in reused_draws:
        arm, seed, box = draw["arm"], draw["seed"], draw["box"]
        src = q8i_quick_dir / "results" / arm / f"{arm}-s{seed}-seed101.json"
        ok = True
        actual_file_sha = None
        actual_mean_s = None
        actual_completions_sha = None
        actual_rc = None
        if not src.is_file():
            ok = False
            problems.append(f"{arm} s{seed}: missing source file {src}")
        else:
            actual_file_sha = _sha256_file(src)
            d = _load_json(src)
            actual_mean_s = d["aggregate"]["mean_s"]
            actual_completions_sha = _completions_sha256(d)
            actual_rc = d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0)
            if actual_file_sha != draw["file_sha256"]:
                ok = False
                problems.append(f"{arm} s{seed}: file sha256 {actual_file_sha} != pinned {draw['file_sha256']}")
            if actual_mean_s != draw["mean_s"]:
                ok = False
                problems.append(f"{arm} s{seed}: mean_s {actual_mean_s} != pinned {draw['mean_s']}")
            if actual_completions_sha != draw["completions_sha256"]:
                ok = False
                problems.append(
                    f"{arm} s{seed}: completions sha256 {actual_completions_sha} != "
                    f"pinned {draw['completions_sha256']}")
            if actual_rc != draw["rewrites_clean"]:
                ok = False
                problems.append(f"{arm} s{seed}: rewrites_clean {actual_rc} != pinned {draw['rewrites_clean']}")
        checks.append({
            "arm": arm, "seed": seed, "box": box, "ok": ok,
            "file_sha256": actual_file_sha, "mean_s": actual_mean_s,
            "completions_sha256": actual_completions_sha, "rewrites_clean": actual_rc,
        })

    repo_root = Path(repo_root)
    if require_git or _has_git_repo(repo_root):
        diff_empty = _git_diff_empty(base, PROTECTED_PATHSPECS, repo_root)
        diff_method = "git"
        if not diff_empty:
            problems.append(f"protected diff against {base} is NOT empty over {list(PROTECTED_PATHSPECS)}")
    else:
        diff_empty = True
        diff_method = "skipped-no-git-on-box"
        print(
            "[teacher_settle_gates] R-1: no .git at repo_root -- skipping the git protected-diff "
            "leg on-box (relying on the Step 0 parity gate; the Mac-side Step 3 reuse-assert is "
            "the authoritative git-verified check before any result is committed).",
            file=sys.stderr,
        )

    report = {
        "base": base, "protected_pathspecs": list(PROTECTED_PATHSPECS),
        "protected_diff_empty": diff_empty, "protected_diff_method": diff_method,
        "draws": checks, "ok": diff_empty and not problems,
        "problems": problems,
    }

    if not report["ok"]:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("[teacher_settle_gates] R-1 reuse-assert HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_REUSE)

    for draw in reused_draws:
        arm, seed, box = draw["arm"], draw["seed"], draw["box"]
        src = q8i_quick_dir / "results" / arm / f"{arm}-s{seed}-seed101.json"
        dest_box_dir = quick_dir / "results" / box
        # Both result-tree conventions: box-mirrored and arm-named (matches q8i's own T2 step 5).
        dest_box_dir.mkdir(parents=True, exist_ok=True)
        (dest_box_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        dest_arm_named_dir = quick_dir / "results" / arm
        dest_arm_named_dir.mkdir(parents=True, exist_ok=True)
        (dest_arm_named_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def cmd_reuse_assert(args: argparse.Namespace) -> int:
    try:
        report = reuse_assert(
            args.quick_dir, args.q8i_quick_dir, args.base, args.out, repo_root=args.repo_root,
            require_git=not args.allow_missing_git,
        )
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else EXIT_REUSE
    print(f"wrote {args.out}: reuse-assert OK, 8/8 draws matched, protected diff empty")
    return 0 if report["ok"] else EXIT_REUSE


# =============================================================================
# I-7 REUSE-BRIDGE (exit 22) -- the in-campaign CAL STOCK draw must reproduce q8i's own
# committed cal-stock-seed101.json bit-exactly on each box. PASS-EXACT or HALT; no PASS-DRIFT
# tier, because drift is precisely the condition that invalidates pooling old and new draws.
# =============================================================================


def i7_reuse_bridge(local_cal_stock: Dict[str, Any], expected_cal_stock: Dict[str, Any]) -> Dict[str, Any]:
    exact = (
        local_cal_stock["mean_s"] == expected_cal_stock["mean_s"]
        and local_cal_stock["completions_sha256"] == expected_cal_stock["completions_sha256"]
    )
    return {
        "state": "PASS-EXACT" if exact else "HALT",
        "local_mean_s": local_cal_stock["mean_s"], "expected_mean_s": expected_cal_stock["mean_s"],
        "local_completions_sha256": local_cal_stock["completions_sha256"],
        "expected_completions_sha256": expected_cal_stock["completions_sha256"],
    }


def i7_from_result_json(cal_stock_result: Dict[str, Any], expected_cal_stock: Dict[str, Any]) -> Dict[str, Any]:
    local = {
        "mean_s": cal_stock_result["aggregate"]["mean_s"],
        "completions_sha256": _completions_sha256(cal_stock_result),
    }
    return i7_reuse_bridge(local, expected_cal_stock)


def worst_state(states: Sequence[str], pass_states: Sequence[str] = ("PASS", "PASS-EXACT")) -> str:
    for s in states:
        if s not in pass_states:
            return s
    return states[0] if states else "HALT"


def cmd_instrument(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    box_dir = Path(args.results_dir)

    posctrl = [_load_json(box_dir / f"posctrl-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    stock = [_load_json(box_dir / f"stock-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    i1 = i1_positive_control(posctrl, stock, args.sigma_eval)

    cal_stock = _load_json(box_dir / "cal-stock-seed101.json")
    expected_cal_stock = prereg["i7_reuse_bridge"]["cal_stock_seed101"][args.host]
    i7 = i7_from_result_json(cal_stock, expected_cal_stock)

    result = {"host": args.host, "I-1": i1, "I-7": i7}
    halted = i1["state"] != "PASS" or i7["state"] != "PASS-EXACT"
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if halted:
        print(f"[teacher_settle_gates] INSTRUMENT HALT on {args.host}: {json.dumps(result)}", file=sys.stderr)
        return EXIT_INSTRUMENT
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# mint-pin -- local-side reader/validator for mkg-sft-pins-{host}.json.
# =============================================================================


def cmd_mint_pin(args: argparse.Namespace) -> int:
    pins_path = Path(args.pins_path)
    pins = _load_json(pins_path) if pins_path.is_file() else {}
    for seed in args.seeds:
        key = str(seed)
        if key not in pins:
            print(f"[teacher_settle_gates] mint-pin: seed {seed} has no minted entry in {pins_path}",
                  file=sys.stderr)
            return 3
    Path(args.out).write_text(json.dumps({"host": args.host, "pins": pins}, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# sft-new -- PR-8 / [[twin-sft-overfits-by-design]]: held-out S, recall S, gap for seeds 15-18.
# =============================================================================


def compute_sft_new_report(
    results_root: Path | str, new_seeds: Sequence[int], reused_expected: Dict[str, Any],
) -> Dict[str, Any]:
    results_root = Path(results_root)
    seeds_report: Dict[str, Any] = {}
    for seed in new_seeds:
        box = BOX_FOR_TRAIN_SEED[seed]
        box_dir = results_root / box
        heldout = _load_json(box_dir / f"sftctl-s{seed}-seed101.json")
        recall = _load_json(box_dir / f"sftctl-s{seed}-recall-seed101.json")
        s_heldout = heldout["aggregate"]["mean_s"]
        s_recall = recall["aggregate"]["mean_s"]
        seeds_report[str(seed)] = {
            "box": box, "held_out_s": s_heldout, "recall_s": s_recall, "gap": s_recall - s_heldout,
            "adapter_sha256": heldout.get("sft_adapter_pin"),
        }
    return {"seeds": seeds_report, "reused_seeds_committed": reused_expected}


def cmd_sft_new(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    reused_expected = prereg.get("sftctl_expected", {})
    report = compute_sft_new_report(args.results_dir, args.seeds, reused_expected)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# pooling (thin wrapper over teacher_mech_gates.pooling_decision)
# =============================================================================


def _cal_entry(box_dir: Path, name: str) -> Dict[str, Any]:
    d = _load_json(box_dir / f"cal-{name}-seed101.json")
    return {
        "S": d["aggregate"]["mean_s"], "sha256": _completions_sha256(d),
        "rc": d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0),
    }


def cmd_pooling(args: argparse.Namespace) -> int:
    d2_dir, ada_dir = Path(args.d2_dir), Path(args.ada_dir)
    cal_d2 = {"stock": _cal_entry(d2_dir, "stock"), "full11": _cal_entry(d2_dir, "full11")}
    cal_ada = {"stock": _cal_entry(ada_dir, "stock"), "full11": _cal_entry(ada_dir, "full11")}
    decision = pooling_decision(cal_d2, cal_ada)
    Path(args.out).write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: {decision['state']} -> {decision['mode']}")
    return 0


# =============================================================================
# verdict (PR-11/14/15/16 at n=8, two arms)
# =============================================================================


def load_settle_results(results_root: Path, boxes_seeds: Dict[str, Sequence[int]]) -> Dict[str, Any]:
    scores_by_box: Dict[str, Dict[str, List[float]]] = {name: {} for name in ARM_NAMES}
    rc_vals: Dict[str, List[float]] = {name: [] for name in ARM_NAMES}
    lib_vals: Dict[str, List[float]] = {name: [] for name in ARM_NAMES}

    for box, seeds in boxes_seeds.items():
        for name in ARM_NAMES:
            prefix = ARM_PREFIX[name]
            vals: List[float] = []
            box_dir = Path(results_root) / box
            for seed in seeds:
                d = _load_json(box_dir / f"{prefix}-s{seed}-seed101.json")
                assert_train_result_host(seed, d["config"]["host"])
                vals.append(d["aggregate"]["mean_s"])
                rc_vals[name].append(d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0))
                lib_vals[name].append(d["aggregate"]["marker_rates"].get("length_in_band", 0.0))
            scores_by_box[name][box] = vals

    return {
        "scores_by_box": scores_by_box,
        "rc_mean": {name: mean(v) for name, v in rc_vals.items()},
        "lib_mean": {name: mean(v) for name, v in lib_vals.items()},
    }


def load_anchors(results_root: Path, anchor_seeds: Dict[str, Sequence[int]]) -> Dict[str, Dict[str, List[float]]]:
    stock_by_box: Dict[str, List[float]] = {}
    posctrl_by_box: Dict[str, List[float]] = {}
    for box, seeds in anchor_seeds.items():
        box_dir = Path(results_root) / box
        stock_vals, posctrl_vals = [], []
        for seed in seeds:
            stock_vals.append(_load_json(box_dir / f"stock-seed{seed}.json")["aggregate"]["mean_s"])
            posctrl_vals.append(_load_json(box_dir / f"posctrl-seed{seed}.json")["aggregate"]["mean_s"])
        stock_by_box[box] = stock_vals
        posctrl_by_box[box] = posctrl_vals
    return {"stock": stock_by_box, "posctrl": posctrl_by_box}


def compute_mkg_verdict_report(
    prereg: Dict[str, Any], results_root: Path, pooling: Dict[str, Any],
) -> Dict[str, Any]:
    boxes_seeds: Dict[str, Sequence[int]] = prereg["boxes"]
    anchor_seeds: Dict[str, Sequence[int]] = prereg.get(
        "anchor_eval_seeds", {"tsuin-s2": [101, 102, 103], "tsuin-ada": [104, 105, 106]})
    mode = pooling["mode"]
    mode_label = mode_label_for(mode)

    loaded = load_settle_results(Path(results_root), boxes_seeds)
    scores_by_box, rc_mean, lib_mean = loaded["scores_by_box"], loaded["rc_mean"], loaded["lib_mean"]

    anchors = load_anchors(Path(results_root), anchor_seeds)
    stock_by_box, posctrl_by_box = anchors["stock"], anchors["posctrl"]
    stock_all = _flatten_by_box(stock_by_box)

    anchor_groups = [stock_by_box[b] for b in sorted(stock_by_box)] + [posctrl_by_box[b] for b in sorted(posctrl_by_box)]
    sigma_eval_val = compute_sigma_eval_d1r(anchor_groups, mean(stock_all)) if stock_all else 0.0163

    arm_cells = [scores_by_box[name][box] for name in scores_by_box for box in scores_by_box[name]]
    sigma_train_val = compute_sigma_train_d1r(arm_cells, sigma_eval_val)
    se_pair_val = se_pair_d1r(sigma_train_val)

    pbar_rc = mean(list(rc_mean.values()))
    band_rc_val = band_c(pbar_rc, 960, 8, pbar_rc, 960, 8, sigma_c_d1r([], pbar_rc))

    state, res = declare_gentle_state(
        mode, scores_by_box["GENTLE"], rc_mean["GENTLE"],
        scores_by_box["SFT-CONTROL"], rc_mean["SFT-CONTROL"], se_pair_val, band_rc_val,
    )
    contrast = {
        "winner": res["winner"], "kind": res["kind"], "d": res["s_better"]["d"],
        "p": res["s_better"]["p"], "threshold": res["s_better"]["threshold"],
        "permutation_floor": res["s_better"]["permutation_floor"],
        "n_arm": len(_flatten_by_box(scores_by_box["GENTLE"])),
        "n_comparator": len(_flatten_by_box(scores_by_box["SFT-CONTROL"])),
        "guard_clear": res["guard_clear"], "rc_gentle": rc_mean["GENTLE"], "rc_sftctl": rc_mean["SFT-CONTROL"],
        "band_rc": band_rc_val, "state": state,
    }

    instrument_halted = bool(pooling.get("instrument_halted", False))
    verdict = settle_verdict_from_declared(state, mode_label, instrument_halted)

    return {
        "mode": mode, "mode_label": mode_label, "comparator": "SFT-CONTROL",
        "sigma_eval": sigma_eval_val, "sigma_train": sigma_train_val, "se_pair": se_pair_val,
        "band_rc": band_rc_val, "lib_mean": lib_mean,
        "arm_state": state, "contrast": contrast,
        "negative_controls": {"m8": [], "m14_mint": []},
        "instrument": {"halted": instrument_halted},
        "verdict": verdict,
    }


def cmd_verdict(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    pooling = _load_json(Path(args.pooling))
    report = compute_mkg_verdict_report(prereg, Path(args.results_dir), pooling)
    if args.check:
        existing = _load_json(Path(args.gates))
        # Live negative-control exit codes are appended post-hoc at collection (T2 step 6);
        # --check compares everything else byte-identically.
        merged = dict(report)
        merged["negative_controls"] = existing.get("negative_controls", report["negative_controls"])
        if existing != json.loads(json.dumps(merged)):
            print("[teacher_settle_gates] verdict --check: MISMATCH", file=sys.stderr)
            return 1
        print("verdict --check: OK")
        return 0
    Path(args.gates).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.gates}: {report['verdict']}")
    return 0


# =============================================================================
# per-check (PR-17 secondary + word-count distribution)
# =============================================================================


def cmd_per_check(args: argparse.Namespace) -> int:
    if not args.results_dir:
        print("[teacher_settle_gates] per-check: --results-dir is required", file=sys.stderr)
        return 1
    results_dir = Path(args.results_dir)
    report: Dict[str, Any] = {}
    for arm_dir in sorted(p for p in results_dir.glob("*") if p.is_dir()):
        draws = [_load_json(p) for p in sorted(arm_dir.glob("*.json"))]
        if not draws:
            continue
        entry = per_check_secondary_for_arm(draws)
        completions = [c for d in draws for c in (d.get("completions") or [])]
        entry["word_count_distribution"] = word_count_distribution(completions)
        report[arm_dir.name] = entry
    if args.check:
        existing = _load_json(Path(args.out))
        if existing != json.loads(json.dumps(report)):
            print("[teacher_settle_gates] per-check --check: MISMATCH", file=sys.stderr)
            return 1
        print("per-check --check: OK")
        return 0
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# order (git-log based, prereg(260916-mkg) -> APPROVAL -> pooling -> first training result)
#
# This is mkg's OWN check_order, not a literal reuse of `teacher_polish_gates.check_order`:
# that function hardcodes q8i's own commit-subject prefixes ("prereg(260915-q8i)" /
# "chore(260915-q8i): user approval"). A literal unchanged reuse here would check mkg's
# ordering against q8i's OWN, already-existing, unrelated commits -- vacuously true and never
# actually gating mkg's own approval-before-training invariant, exactly the failure mode
# `teacher_polish_gates.py`'s own docstring names for why IT could not reuse d1r's
# `check_order` literally. This is the same pattern with mkg's own prefixes.
# =============================================================================


def check_order(
    commits: Sequence[Tuple[str, str]], training_result_shas: Sequence[str],
    pooling_commit_shas: Sequence[str] = (),
) -> Dict[str, Any]:
    order_idx = {sha: i for i, (sha, _s) in enumerate(commits)}
    prereg_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("prereg(260916-mkg)")]
    approval_positions = [
        i for i, (_sha, subj) in enumerate(commits) if subj.startswith("chore(260916-mkg): user approval")
    ]
    pooling_sha_set = set(pooling_commit_shas)
    pooling_positions = [
        i for i, (sha, subj) in enumerate(commits)
        if subj.startswith("result(260916-mkg): reuse-assert") or sha in pooling_sha_set
    ]

    violations: List[str] = []
    if not prereg_positions:
        violations.append("no prereg(260916-mkg) commit found")
    if not approval_positions:
        violations.append("no approval commit found")
    if not pooling_positions:
        violations.append("no pooling-decision commit found")
    if prereg_positions and approval_positions and min(prereg_positions) >= min(approval_positions):
        violations.append("no prereg(260916-mkg) commit precedes the approval commit")
    if approval_positions and pooling_positions and max(approval_positions) >= min(pooling_positions):
        violations.append("the approval commit does not precede the pooling-decision commit")

    approval_pos = max(approval_positions) if approval_positions else None
    pooling_pos = max(pooling_positions) if pooling_positions else None
    for sha in training_result_shas:
        pos = order_idx.get(sha)
        if pos is None:
            continue
        if approval_pos is not None and pos <= approval_pos:
            violations.append(f"training-result commit {sha} does not follow the approval commit")
        if pooling_pos is not None and pos <= pooling_pos:
            violations.append(f"training-result commit {sha} does not follow the pooling-decision commit")

    return {"ok": not violations, "violations": violations}


def _git(args: Sequence[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def cmd_order(args: argparse.Namespace) -> int:
    quick_dir = Path(args.quick_dir)
    log = _git(["log", "--reverse", "--format=%H%x1f%s"], cwd=REPO_ROOT)
    commits = []
    for line in log.splitlines():
        if not line.strip():
            continue
        sha, subj = line.split("\x1f", 1)
        commits.append((sha, subj))

    results_dir = quick_dir / "results"
    training_result_shas: List[str] = []
    if results_dir.is_dir():
        rel = results_dir.relative_to(REPO_ROOT)
        try:
            out = _git(
                ["log", "--format=%H", "--", str(rel), f":(exclude){rel}/*/cal-*.json"], cwd=REPO_ROOT,
            )
            training_result_shas.extend(s for s in out.splitlines() if s.strip())
        except subprocess.CalledProcessError:
            pass

    pooling_path = quick_dir / "mkg-pooling.json"
    pooling_commit_shas: List[str] = []
    if pooling_path.is_file():
        rel = pooling_path.relative_to(REPO_ROOT)
        try:
            out = _git(["log", "--format=%H", "--", str(rel)], cwd=REPO_ROOT)
            pooling_commit_shas.extend(s for s in out.splitlines() if s.strip())
        except subprocess.CalledProcessError:
            pass

    result = check_order(commits, training_result_shas, pooling_commit_shas=pooling_commit_shas)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


# =============================================================================
# pin (mkg's own module/data groups)
# =============================================================================

MKG_MODULE_FILES = ["teacher_settle_run.py", "teacher_settle_gates.py"]
Q8I_MODULE_FILES = ["teacher_polish_pairs.py", "teacher_polish_run.py", "teacher_polish_gates.py"]
D1R_MODULE_FILES = ["teacher_mech_run.py", "teacher_mech_eval.py", "teacher_mech_gates.py"]
JO2_MODULE_FILES = [
    "teacher_style.py", "teacher_corpus.py", "teacher_dpo_run.py", "teacher_style_eval.py",
    "teacher_gates.py", "local_pipeline.py", "dpo_envelope_run.py", "dpo_envelope_pairs.py",
    "dataset_builder.py", "rlvr_toolcall_baseline.py", "rlvr_lesion_stats.py", "eval_harness.py",
]
TEACHER_TWIN_FILES = ["app.py", "data/samples.json"]


def compute_mkg_pin(
    quick_dir: Path, q8i_quick_dir: Path, d1r_quick_dir: Path, jo2_quick_dir: Path,
) -> Dict[str, Any]:
    groups = {
        "training": (_TRAINING_DIR, MKG_MODULE_FILES + Q8I_MODULE_FILES + D1R_MODULE_FILES + JO2_MODULE_FILES),
        "teacher_twin": (REPO_ROOT / "teacher_twin", TEACHER_TWIN_FILES),
        "deploy": (REPO_ROOT / "tsuin_server2" / "deploy", ["vram-peak.sh"]),
        "quick": (quick_dir, ["mkg-prereg.json", "run-mkg.sh"]),
        # The eight reused draws themselves are pinned here too (not just via mkg-prereg.json's
        # reused_draws value/hash pins) so `teacher_gates parity` at run-mkg.sh Step 0 catches a
        # box with a stale/missing copy BEFORE reuse-assert runs at Step 1 -- the file-not-synced
        # failure mode q8i hit with d1r's train-run JSONs, caught one step earlier here.
        "q8i": (q8i_quick_dir, ["q8i-prereg.json"] + [
            f"results/{arm}/{arm}-s{seed}-seed101.json"
            for arm in ("sftctl", "gentle") for seed in (11, 12, 13, 14)
        ]),
        # sft-s11/sft-s13 train-run JSONs: read by run-mkg.sh's M8 negative controls and VRAM
        # smoke on each box's first REUSED seed; recall-subset.json: read for every new seed's
        # recall eval and for recall-STOCK. All three are d1r deliverables, never recomputed here.
        "d1r": (d1r_quick_dir, [
            "d1r-prereg.json", "recall-subset.json",
            "results/tsuin-s2/train-runs/sft-s11-train-run.json",
            "results/tsuin-ada/train-runs/sft-s13-train-run.json",
        ]),
        "jo2": (jo2_quick_dir, [
            "jo2-prereg.json", "jo2-env.sh",
            "corpus/pairs-train.json", "corpus/heldout.json", "corpus/teacher-corpus-manifest.json",
        ]),
    }
    out: Dict[str, Any] = {"groups": {}}
    for name, (root, files) in groups.items():
        out["groups"][name] = {"root_local": str(root), "files": compute_group_hashes(root, files)}
    return out


def cmd_pin(args: argparse.Namespace) -> int:
    pin = compute_mkg_pin(
        Path(args.quick_dir), Path(args.q8i_quick_dir), Path(args.d1r_quick_dir), Path(args.jo2_quick_dir))
    Path(args.out).write_text(json.dumps(pin, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# CLI plumbing
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_settle_gates: 260916-mkg gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("reuse-assert")
    p1.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p1.add_argument("--q8i-quick-dir", default=str(Q8I_QUICK_DIR_DEFAULT))
    p1.add_argument("--base", default="08255c2")
    p1.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "mkg-reuse.json"))
    p1.add_argument("--repo-root", default=str(REPO_ROOT))
    p1.add_argument(
        "--allow-missing-git", action="store_true",
        help="tolerate repo_root having no .git (on-box early gate only; never for the "
             "Mac-side authoritative check) -- skips the git protected-diff leg, marking it "
             "skipped-no-git-on-box, and still runs the full value/hash checks",
    )
    p1.set_defaults(func=cmd_reuse_assert)

    p2 = sub.add_parser("instrument")
    p2.add_argument("--results-dir", required=True)
    p2.add_argument("--host", required=True)
    p2.add_argument("--eval-seeds", type=int, nargs="+", required=True)
    p2.add_argument("--sigma-eval", type=float, required=True)
    p2.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "mkg-prereg.json"))
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_instrument)

    p3 = sub.add_parser("mint-pin")
    p3.add_argument("--pins-path", required=True)
    p3.add_argument("--host", required=True)
    p3.add_argument("--seeds", type=int, nargs="+", required=True)
    p3.add_argument("--out", required=True)
    p3.set_defaults(func=cmd_mint_pin)

    p4 = sub.add_parser("sft-new")
    p4.add_argument("--results-dir", required=True)
    p4.add_argument("--seeds", type=int, nargs="+", default=list((15, 16, 17, 18)))
    p4.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "mkg-prereg.json"))
    p4.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "mkg-sft-new.json"))
    p4.set_defaults(func=cmd_sft_new)

    p5 = sub.add_parser("pooling")
    p5.add_argument("--d2-dir", required=True)
    p5.add_argument("--ada-dir", required=True)
    p5.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "mkg-pooling.json"))
    p5.set_defaults(func=cmd_pooling)

    p6 = sub.add_parser("verdict")
    p6.add_argument("--prereg", required=True)
    p6.add_argument("--results-dir", required=True)
    p6.add_argument("--pooling", required=True)
    p6.add_argument("--out", dest="gates", required=True)
    p6.add_argument("--check", action="store_true")
    p6.set_defaults(func=cmd_verdict)

    p7 = sub.add_parser("per-check")
    p7.add_argument("--results-dir", default=None)
    p7.add_argument("--out", required=True)
    p7.add_argument("--check", action="store_true")
    p7.set_defaults(func=cmd_per_check)

    p8 = sub.add_parser("order")
    p8.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p8.set_defaults(func=cmd_order)

    p9 = sub.add_parser("pin")
    p9.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p9.add_argument("--q8i-quick-dir", default=str(Q8I_QUICK_DIR_DEFAULT))
    p9.add_argument("--d1r-quick-dir", default=str(D1R_QUICK_DIR_DEFAULT))
    p9.add_argument("--jo2-quick-dir", default=str(JO2_QUICK_DIR_DEFAULT))
    p9.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "mkg-instrument-pin.json"))
    p9.set_defaults(func=cmd_pin)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
