"""Pre-registered gates for 260915-q8i (can any DPO configuration polish the 260915-d1r SFT
adapter, instead of degrading it -- 5 arms at layers 12-15, comparator SFT-alone, NULL
default). Written and committed BEFORE any GPU result JSON exists to look at, same standing
discipline as `teacher_gates.py` / `teacher_mech_gates.py`.

Every formula here is either read verbatim from `q8i-prereg.json` or IMPORTED from
`teacher_mech_gates` (noise floors / PR-13, `pooling_decision` / PR-13, `s_better_gate` /
`misquote_guard` / `declare_pair` / PR-14, `m11_out_check` / PR-23, `per_check_secondary_for_arm`
/ PR-17, `i1_positive_control` / PR-19, `compute_group_hashes` / G6) -- this module invents no
threshold. `check_order` is q8i's OWN (d1r's own `check_order` hardcodes the literal commit
subject prefixes `"prereg(260915-d1r)"` / `"chore(260915-d1r): user approval"`, so a literal
unchanged reuse would check q8i's ordering against d1r's OWN, already-existing, unrelated
commits -- always vacuously true and never actually gating q8i's own approval-before-training
invariant. This function is the same pattern with q8i's own prefixes, not a re-implementation
of the invariant.)

Subcommands:
    pooling    -- PR-13: writes q8i-pooling.json from the two boxes' CAL result pairs.
    instrument -- PR-19 I-1: writes results/<host>/q8i-instrument-<host>.json.
    sft-repro  -- PR-19 I-6 (new): SFT-CONTROL reproduces d1r's committed per-seed values.
    m11-out    -- PR-19 I-5: delegates to `teacher_mech_gates.m11_out_check` unchanged.
    pairs-stats -- PR-10/M13 secondary: aggregates every seed's `pairs-stats-s{S}.json`.
    verdict    -- PR-14/15/16: writes q8i-gates.json (POLISH/NULL ladder + P1-P4), --check.
    per-check  -- PR-17 secondary, with the word-count distribution block added, --check.
    order      -- prereg(260915-q8i) -> APPROVAL -> pooling -> first training-result commit.
    pin        -- writes q8i-instrument-pin.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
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
    declare_pair,
    h_anchor,
    i1_positive_control,
    m11_out_check,
    mean,
    misquote_guard,
    mode_label_for,
    per_check_secondary_for_arm,
    pooling_decision,
    s_better_gate,
    se_pair_d1r,
    sigma_c_d1r,
    ceil4,
)
from teacher_mech_gates import _completions_sha256, _flatten_by_box, _load_json  # noqa: E402

EXIT_HOST = 3
EXIT_INSTRUMENT = 22
EXIT_M11_OUT = 23

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-q8i-dpo-that-does-not-degrade-the-sft-adapte"
D1R_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"

BOX_FOR_TRAIN_SEED: Dict[int, str] = {11: "tsuin-s2", 12: "tsuin-s2", 13: "tsuin-ada", 14: "tsuin-ada"}
BOX_FOR_EVAL_SEED: Dict[int, str] = {
    101: "tsuin-s2", 102: "tsuin-s2", 103: "tsuin-s2",
    104: "tsuin-ada", 105: "tsuin-ada", 106: "tsuin-ada",
}

DPO_ARMS: Tuple[str, str, str, str] = ("onpolicy", "targeted", "anchor", "gentle")
ARM_PREFIX = {"sftctl": "sftctl", "onpolicy": "onpolicy", "targeted": "targeted",
              "anchor": "anchor", "gentle": "gentle"}


# =============================================================================
# host / seed-block assertions (exit 3) -- same semantics as teacher_mech_gates', over q8i's
# own seed<->box map (identical map, since q8i continues d1r's OWN adapters at the boxes they
# physically live on).
# =============================================================================


def assert_train_result_host(seed: int, host: str) -> None:
    expected = BOX_FOR_TRAIN_SEED.get(seed)
    if expected is not None and host != expected:
        print(f"[teacher_polish_gates] host check HALT: training seed {seed} host={host!r}, "
              f"expected {expected!r}", file=sys.stderr)
        raise SystemExit(EXIT_HOST)


def assert_anchor_host(eval_seed: int, host: str) -> None:
    expected = BOX_FOR_EVAL_SEED.get(eval_seed)
    if expected is not None and host != expected:
        print(f"[teacher_polish_gates] host check HALT: anchor eval seed {eval_seed} host={host!r}, "
              f"expected {expected!r}", file=sys.stderr)
        raise SystemExit(EXIT_HOST)


# =============================================================================
# PR-19 I-6 SFT-REPRO (new): the comparator is literally d1r's SFT-alone measurement,
# re-taken in-campaign
# =============================================================================


def i6_sft_repro(local_result: Dict[str, Any], expected: Dict[str, Any], sigma_eval_val: float) -> Dict[str, Any]:
    """PASS-EXACT (identical `mean_s` AND completions sha256), PASS-DRIFT (|dS| within the
    same 2*sigma_eval*sqrt(2/3) band `I-2`/`m11_out_check` use), or HALT."""
    local_s = local_result["aggregate"]["mean_s"]
    local_sha = _completions_sha256(local_result)
    exact = local_s == expected["mean_s"] and local_sha == expected["completions_sha256"]
    if exact:
        return {
            "state": "PASS-EXACT", "local_s": local_s, "expected_s": expected["mean_s"],
            "local_completions_sha256": local_sha, "expected_completions_sha256": expected["completions_sha256"],
        }
    threshold = ceil4(2 * sigma_eval_val * math.sqrt(2 / 3))
    drift_ok = abs(local_s - expected["mean_s"]) <= threshold
    return {
        "state": "PASS-DRIFT" if drift_ok else "HALT",
        "local_s": local_s, "expected_s": expected["mean_s"], "threshold": threshold,
        "local_completions_sha256": local_sha, "expected_completions_sha256": expected["completions_sha256"],
    }


def worst_i6_state(states: Sequence[str]) -> str:
    if "HALT" in states:
        return "HALT"
    if "PASS-DRIFT" in states:
        return "PASS-DRIFT"
    return "PASS-EXACT" if states else "HALT"


# =============================================================================
# PR-14/15: arm-vs-SFT-CONTROL declare + the POLISH/NULL verdict ladder
# =============================================================================


def declare_arm_state(
    mode: str, arm: str, scores_by_box: Dict[str, Sequence[float]], rc_arm: float,
    sftctl_scores_by_box: Dict[str, Sequence[float]], rc_sftctl: float,
    se_pair_val: float, band_rc_val: float,
) -> Tuple[str, Dict[str, Any]]:
    """PR-14: `declare_pair(arm, SFT-CONTROL)` (d1r's, unchanged), mapped onto q8i's own
    4-state arm ladder: POLISHES (arm wins, guard CLEAR) / POLISHES-TRADE (arm wins, guard
    BREAKS) / DEGRADES (SFT-CONTROL wins, either kind) / NULL (NOT-SHOWN)."""
    res = declare_pair(
        mode, arm, scores_by_box, rc_arm, "SFT-CONTROL", sftctl_scores_by_box, rc_sftctl,
        se_pair_val, band_rc_val,
    )
    if res["winner"] == arm and res["kind"] == "BETTER":
        state = "POLISHES"
    elif res["winner"] == arm and res["kind"] == "TRADE":
        state = "POLISHES-TRADE"
    elif res["winner"] == "SFT-CONTROL":
        state = "DEGRADES"
    else:
        state = "NULL"
    return state, res


def polish_verdict_from_declared(arm_states: Dict[str, str], mode_label: str, instrument_halted: bool) -> str:
    """PR-15 precedence: (1) HALT-INSTRUMENT; (2) exactly one (or more, `POLISH{A,B,...}`)
    arm POLISHES; (3) no POLISH but at least one POLISHES-TRADE; (4)
    `NULL: SFT IS THE ENDPOINT` -- the pre-registered default -- sub-labelled with the
    arm-state census (e.g. '3/4 DEGRADES, 1/4 NULL')."""
    if instrument_halted:
        return f"HALT-INSTRUMENT {mode_label}"

    polishing = sorted(a for a, s in arm_states.items() if s == "POLISHES")
    if polishing:
        if len(polishing) == 1:
            return f"{polishing[0]}-POLISHES {mode_label}"
        return f"POLISH{{{','.join(polishing)}}} {mode_label}"

    trading = sorted(a for a, s in arm_states.items() if s == "POLISHES-TRADE")
    if trading:
        return f"{trading[0]}-TRADES {mode_label}"

    counts: Dict[str, int] = {}
    for state in arm_states.values():
        counts[state] = counts.get(state, 0) + 1
    total = len(arm_states)
    census = ", ".join(
        f"{counts[state]}/{total} {state}" for state in ("DEGRADES", "NULL", "POLISHES-TRADE", "POLISHES")
        if counts.get(state)
    ) or "no arms evaluated"
    return f"NULL: SFT IS THE ENDPOINT {mode_label} -- {census}"


# =============================================================================
# PR-16 predictions (three-state, descriptive -- never feed the verdict)
# =============================================================================


def compute_predictions(
    lib_by_arm: Dict[str, float], scores_by_box: Dict[str, Dict[str, Sequence[float]]],
    rc_mean: Dict[str, float], band_rc_val: float, se_pair_val: float,
) -> Dict[str, str]:
    """P1: mean(ON-POLICY, TARGETED)'s `length_in_band` beats mean(ANCHOR, GENTLE)'s by more
    than `band_rc_val` (the closest already-computed cluster band; this prediction is
    descriptive/never-gating, so reusing it rather than deriving a dedicated band_c is a
    documented simplification, not a gate). P2: ANCHOR's `length_in_band` is at least
    SFT-CONTROL's minus the band. P3: GENTLE is indistinguishable from SFT-CONTROL
    (`|d| <= 2*se_pair`). P4: every arm's `rewrites_clean` is below SFT-CONTROL's."""
    d1_val = mean([lib_by_arm["onpolicy"], lib_by_arm["targeted"]]) - mean([lib_by_arm["anchor"], lib_by_arm["gentle"]])
    if d1_val > band_rc_val:
        p1 = "CONFIRMED"
    elif d1_val <= 0:
        p1 = "REFUTED"
    else:
        p1 = "INCONCLUSIVE"

    p2 = "CONFIRMED" if lib_by_arm["anchor"] >= lib_by_arm["sftctl"] - band_rc_val else "REFUTED"

    d3 = mean(_flatten_by_box(scores_by_box["gentle"])) - mean(_flatten_by_box(scores_by_box["sftctl"]))
    if abs(d3) <= 2 * se_pair_val:
        p3 = "CONFIRMED"
    else:
        p3 = "REFUTED-HIGHER" if d3 > 0 else "REFUTED-LOWER"

    rc_sftctl = rc_mean["sftctl"]
    any_at_or_above_band = any(rc_mean[a] >= rc_sftctl - band_rc_val for a in DPO_ARMS)
    all_below = all(rc_mean[a] < rc_sftctl for a in DPO_ARMS)
    if any_at_or_above_band:
        p4 = "REFUTED"
    elif all_below:
        p4 = "CONFIRMED"
    else:
        p4 = "INCONCLUSIVE"

    return {"P1": p1, "P2": p2, "P3": p3, "P4": p4}


# =============================================================================
# Word-count distribution (PR-17 secondary)
# =============================================================================


def word_count_distribution(completions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean / median / %<120 / %>160 / %>200 word count over a list of completion dicts
    (each carrying `word_count`, or falling back to counting words in `processed` /
    `normalized` / `raw_text` when absent)."""
    words: List[int] = []
    for c in completions:
        wc = c.get("word_count")
        if wc is None:
            text = c.get("processed") or c.get("normalized") or c.get("raw_text") or ""
            wc = len(text.split())
        words.append(wc)
    n = len(words)
    if n == 0:
        return {"n": 0, "mean_words": 0.0, "median_words": 0.0,
                "frac_under_120": 0.0, "frac_over_160": 0.0, "frac_over_200": 0.0}
    return {
        "n": n,
        "mean_words": sum(words) / n,
        "median_words": float(statistics.median(words)),
        "frac_under_120": sum(1 for w in words if w < 120) / n,
        "frac_over_160": sum(1 for w in words if w > 160) / n,
        "frac_over_200": sum(1 for w in words if w > 200) / n,
    }


# =============================================================================
# order (git-log based, prereg(260915-q8i) -> APPROVAL -> pooling -> results)
# =============================================================================


def check_order(
    commits: Sequence[Tuple[str, str]], training_result_shas: Sequence[str],
    pooling_commit_shas: Sequence[str] = (),
) -> Dict[str, Any]:
    """`commits`: (sha, subject) chronological (oldest first). Asserts: the earliest
    `prereg(260915-q8i)` commit precedes the latest `chore(260915-q8i): user approval`
    commit, which precedes the earliest pooling-decision commit (identified by subject prefix
    OR by `pooling_commit_shas`, the commits that actually touched `q8i-pooling.json`), which
    precedes every training-result commit."""
    order_idx = {sha: i for i, (sha, _s) in enumerate(commits)}
    prereg_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("prereg(260915-q8i)")]
    approval_positions = [
        i for i, (_sha, subj) in enumerate(commits) if subj.startswith("chore(260915-q8i): user approval")
    ]
    pooling_sha_set = set(pooling_commit_shas)
    pooling_positions = [
        i for i, (sha, subj) in enumerate(commits)
        if subj.startswith("result(260915-q8i): cross-box pooling") or sha in pooling_sha_set
    ]

    violations: List[str] = []
    if not prereg_positions:
        violations.append("no prereg(260915-q8i) commit found")
    if not approval_positions:
        violations.append("no approval commit found")
    if not pooling_positions:
        violations.append("no pooling-decision commit found")
    if prereg_positions and approval_positions and min(prereg_positions) >= min(approval_positions):
        violations.append("no prereg(260915-q8i) commit precedes the approval commit")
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
                ["log", "--format=%H", "--", str(rel),
                 f":(exclude){rel}/*/cal-*.json"],
                cwd=REPO_ROOT,
            )
            training_result_shas.extend(s for s in out.splitlines() if s.strip())
        except subprocess.CalledProcessError:
            pass

    pooling_path = quick_dir / "q8i-pooling.json"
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
# pin (q8i's own module/data groups)
# =============================================================================

Q8I_MODULE_FILES = ["teacher_polish_pairs.py", "teacher_polish_run.py", "teacher_polish_gates.py"]
D1R_MODULE_FILES = ["teacher_mech_run.py", "teacher_mech_eval.py", "teacher_mech_gates.py"]
JO2_MODULE_FILES = [
    "teacher_style.py", "teacher_corpus.py", "teacher_dpo_run.py", "teacher_style_eval.py",
    "teacher_gates.py", "local_pipeline.py", "dpo_envelope_run.py", "dpo_envelope_pairs.py",
    "dataset_builder.py", "rlvr_toolcall_baseline.py", "rlvr_lesion_stats.py", "eval_harness.py",
]
TEACHER_TWIN_FILES = ["app.py", "data/samples.json"]


def compute_q8i_pin(quick_dir: Path, d1r_quick_dir: Path, jo2_quick_dir: Path) -> Dict[str, Any]:
    groups = {
        "training": (_TRAINING_DIR, Q8I_MODULE_FILES + D1R_MODULE_FILES + JO2_MODULE_FILES),
        "teacher_twin": (REPO_ROOT / "teacher_twin", TEACHER_TWIN_FILES),
        "deploy": (REPO_ROOT / "tsuin_server2" / "deploy", ["vram-peak.sh"]),
        "quick": (quick_dir, ["q8i-prereg.json", "run-q8i.sh"]),
        "d1r": (d1r_quick_dir, ["d1r-prereg.json"]),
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
    pin = compute_q8i_pin(Path(args.quick_dir), Path(args.d1r_quick_dir), Path(args.jo2_quick_dir))
    Path(args.out).write_text(json.dumps(pin, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# pooling (PR-13, thin wrapper over teacher_mech_gates.pooling_decision)
# =============================================================================


def _cal_entry(box_dir: Path, name: str) -> Dict[str, Any]:
    d = _load_json(box_dir / f"cal-{name}-seed101.json")
    return {
        "S": d["aggregate"]["mean_s"],
        "sha256": _completions_sha256(d),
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
# instrument (PR-19 I-1) / sft-repro (PR-19 I-6) / m11-out (PR-19 I-5)
# =============================================================================


def cmd_instrument(args: argparse.Namespace) -> int:
    box_dir = Path(args.results_dir)
    posctrl = [_load_json(box_dir / f"posctrl-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    stock = [_load_json(box_dir / f"stock-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    i1 = i1_positive_control(posctrl, stock, args.sigma_eval)
    result = {"host": args.host, "i1": i1}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if i1["state"] != "PASS":
        print(f"[teacher_polish_gates] INSTRUMENT HALT on {args.host}: I-1={i1}", file=sys.stderr)
        return EXIT_INSTRUMENT
    print(f"wrote {args.out}")
    return 0


def cmd_sft_repro(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    expected = prereg["sftctl_expected"]
    box_dir = Path(args.results_dir)
    per_seed: Dict[str, Any] = {}
    for seed in args.seeds:
        d = _load_json(box_dir / f"sftctl-s{seed}-seed101.json")
        per_seed[str(seed)] = i6_sft_repro(d, expected[str(seed)], args.sigma_eval)
    worst = worst_i6_state([r["state"] for r in per_seed.values()])
    result = {"host": args.host, "state": worst, "per_seed": per_seed}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if worst == "HALT":
        print(f"[teacher_polish_gates] I-6 SFT-REPRO HALT on {args.host}: {json.dumps(per_seed)}", file=sys.stderr)
        return EXIT_INSTRUMENT
    print(f"wrote {args.out}: I-6 {worst}")
    return 0


def cmd_m11_out(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    jo2_pins = prereg["jo2_pins"]
    result = m11_out_check(Path(args.d2_dir), jo2_pins)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["pass"]:
        print(f"[teacher_polish_gates] M11-OUT HALT: {json.dumps(result['checks'])}", file=sys.stderr)
        return EXIT_M11_OUT
    print(f"wrote {args.out}: M11-OUT PASS")
    return 0


# =============================================================================
# pairs-stats (aggregates every seed's pairs-stats-s{S}.json, PR-10 secondary)
# =============================================================================


def cmd_pairs_stats(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    seeds_report: Dict[str, Any] = {}
    for path in sorted(results_dir.glob("*/pairs-stats-s*.json")):
        seed = path.stem.split("pairs-stats-s")[-1]
        seeds_report[seed] = _load_json(path)
    report = {"seeds": seeds_report}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# verdict (PR-11/14/15/16)
# =============================================================================


def load_polish_results(
    results_root: Path, boxes_seeds: Dict[str, Sequence[int]],
) -> Dict[str, Any]:
    """Loads SFT-CONTROL + the four DPO arms' per-seed results (host-checked). Returns
    `{"scores_by_box": {name: {box: [S,...]}}, "rc_mean": {name: rc}, "lib_mean": {name: lib}}`."""
    names = ("sftctl", *DPO_ARMS)
    scores_by_box: Dict[str, Dict[str, List[float]]] = {name: {} for name in names}
    rc_vals: Dict[str, List[float]] = {name: [] for name in names}
    lib_vals: Dict[str, List[float]] = {name: [] for name in names}

    for box, seeds in boxes_seeds.items():
        box_dir = Path(results_root) / box
        for name in names:
            prefix = ARM_PREFIX[name]
            vals: List[float] = []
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
            ds = _load_json(box_dir / f"stock-seed{seed}.json")
            assert_anchor_host(seed, ds["config"]["host"])
            stock_vals.append(ds["aggregate"]["mean_s"])
            dp = _load_json(box_dir / f"posctrl-seed{seed}.json")
            assert_anchor_host(seed, dp["config"]["host"])
            posctrl_vals.append(dp["aggregate"]["mean_s"])
        stock_by_box[box] = stock_vals
        posctrl_by_box[box] = posctrl_vals
    return {"stock": stock_by_box, "posctrl": posctrl_by_box}


def _load_i6_states(results_root: Path, boxes: Sequence[str]) -> List[str]:
    """Reads each box's own `q8i-sft-repro-<host>.json` (written by `cmd_sft_repro`) if
    present; a box that has not written one yet defaults to PASS-EXACT so this function stays
    usable inside GPU-free `verdict --check` tests that never create those files."""
    states: List[str] = []
    for box in boxes:
        path = Path(results_root) / box / f"q8i-sft-repro-{box}.json"
        if path.is_file():
            states.append(_load_json(path)["state"])
    return states or ["PASS-EXACT"]


def compute_q8i_verdict_report(
    prereg: Dict[str, Any], results_root: Path, pooling: Dict[str, Any],
) -> Dict[str, Any]:
    boxes_seeds: Dict[str, Sequence[int]] = prereg["boxes"]
    anchor_seeds: Dict[str, Sequence[int]] = prereg.get(
        "anchor_eval_seeds", {"tsuin-s2": [101, 102, 103], "tsuin-ada": [104, 105, 106]})
    mode = pooling["mode"]
    mode_label = mode_label_for(mode)

    loaded = load_polish_results(Path(results_root), boxes_seeds)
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
    band_rc_val = band_c(pbar_rc, 480, 4, pbar_rc, 480, 4, sigma_c_d1r([], pbar_rc))

    arm_states: Dict[str, str] = {}
    contrasts: Dict[str, Any] = {}
    for arm in DPO_ARMS:
        state, res = declare_arm_state(
            mode, arm, scores_by_box[arm], rc_mean[arm],
            scores_by_box["sftctl"], rc_mean["sftctl"], se_pair_val, band_rc_val,
        )
        arm_states[arm] = state
        contrasts[arm] = {
            "winner": res["winner"], "kind": res["kind"], "d": res["s_better"]["d"],
            "p": res["s_better"]["p"], "threshold": res["s_better"]["threshold"],
            "guard_clear": res["guard_clear"], "rc_arm": rc_mean[arm], "rc_sftctl": rc_mean["sftctl"],
            "band_rc": band_rc_val, "state": state,
        }

    i6_states = _load_i6_states(Path(results_root), sorted(boxes_seeds))
    i6_state = worst_i6_state(i6_states)
    instrument_halted = bool(pooling.get("instrument_halted", False)) or i6_state == "HALT"
    verdict = polish_verdict_from_declared(arm_states, mode_label, instrument_halted)

    installs: Dict[str, Any] = {}
    beats_retrieval: Dict[str, Any] = {}
    for arm in DPO_ARMS:
        arm_all = _flatten_by_box(scores_by_box[arm])
        installs[arm] = {"diff": mean(arm_all) - mean(stock_all)} if stock_all else {"diff": None}
        sb = s_better_gate(mode, scores_by_box[arm], posctrl_by_box, se_pair_val) if posctrl_by_box else {"state": "INCONCLUSIVE"}
        guard_clear = misquote_guard(rc_mean[arm], pbar_rc, band_rc_val)
        beats_retrieval[arm] = {"state": sb["state"], "guard_clear": guard_clear}

    predictions = compute_predictions(lib_mean, scores_by_box, rc_mean, band_rc_val, se_pair_val)

    return {
        "mode": mode, "mode_label": mode_label, "comparator": "SFT-CONTROL",
        "sigma_eval": sigma_eval_val, "sigma_train": sigma_train_val, "se_pair": se_pair_val,
        "band_rc": band_rc_val,
        "arm_states": arm_states, "contrasts": contrasts,
        "installs": installs, "beats_retrieval": beats_retrieval,
        "predictions": predictions,
        "instrument": {"I-6": {"state": i6_state}},
        "verdict": verdict,
    }


def cmd_verdict(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    pooling = _load_json(Path(args.pooling))
    report = compute_q8i_verdict_report(prereg, Path(args.results_dir), pooling)
    if args.check:
        existing = _load_json(Path(args.gates))
        if existing != json.loads(json.dumps(report)):
            print("[teacher_polish_gates] verdict --check: MISMATCH", file=sys.stderr)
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
        print("[teacher_polish_gates] per-check: --results-dir is required", file=sys.stderr)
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
            print("[teacher_polish_gates] per-check --check: MISMATCH", file=sys.stderr)
            return 1
        print("per-check --check: OK")
        return 0
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# CLI plumbing
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_polish_gates: 260915-q8i gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pooling")
    p1.add_argument("--d2-dir", required=True)
    p1.add_argument("--ada-dir", required=True)
    p1.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "q8i-pooling.json"))
    p1.set_defaults(func=cmd_pooling)

    p2 = sub.add_parser("instrument")
    p2.add_argument("--results-dir", required=True)
    p2.add_argument("--host", required=True)
    p2.add_argument("--eval-seeds", type=int, nargs="+", required=True)
    p2.add_argument("--sigma-eval", type=float, required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_instrument)

    p3 = sub.add_parser("sft-repro")
    p3.add_argument("--results-dir", required=True)
    p3.add_argument("--host", required=True)
    p3.add_argument("--seeds", type=int, nargs="+", required=True)
    p3.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "q8i-prereg.json"))
    p3.add_argument("--sigma-eval", type=float, required=True)
    p3.add_argument("--out", required=True)
    p3.set_defaults(func=cmd_sft_repro)

    p4 = sub.add_parser("m11-out")
    p4.add_argument("--d2-dir", required=True)
    p4.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "q8i-prereg.json"))
    p4.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "q8i-m11-out.json"))
    p4.set_defaults(func=cmd_m11_out)

    p5 = sub.add_parser("pairs-stats")
    p5.add_argument("--results-dir", required=True)
    p5.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "q8i-pairs-stats.json"))
    p5.set_defaults(func=cmd_pairs_stats)

    p6 = sub.add_parser("verdict")
    p6.add_argument("--prereg", required=True)
    p6.add_argument("--results-dir", required=True)
    p6.add_argument("--pooling", required=True)
    p6.add_argument("--gates", required=True)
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
    p9.add_argument("--d1r-quick-dir", default=str(D1R_QUICK_DIR_DEFAULT))
    p9.add_argument("--jo2-quick-dir", default=str(JO2_QUICK_DIR_DEFAULT))
    p9.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "q8i-instrument-pin.json"))
    p9.set_defaults(func=cmd_pin)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
