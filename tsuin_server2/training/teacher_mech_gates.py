"""Pre-registered gates for 260915-d1r (teacher correction mechanism: SFT vs DPO vs
SFT->DPO at layers 12-15, date-pinned, two-box). Written and committed BEFORE any GPU result
JSON exists to look at (this project's standing discipline, same as `teacher_gates.py`).

Every formula here transcribes `d1r-prereg.json` (noise_floors / PR-11, INSTRUMENT / PR-12,
calibration+pooling / PR-13, contrasts / PR-14, verdict / PR-15, predictions / PR-16) -- this
module does not invent a threshold. `exact_permutation_p` / `pooled_sd` / `ceil4` /
`binomial_floor` are reused from `rlvr_lesion_stats` / `teacher_gates`, never reimplemented
(per the plan's key_links); the STRATIFIED 2v2x2 permutation is new code modelled on
260830-wo2's explicit cross-box gate.

Subcommands:
    recall-subset -- writes recall-subset.json (PR-17) from pairs-train.json alone.
    date-split    -- PR-24 (descriptive 14-vs-15-Sep delta) + PR-23 M11-OUT (the real halt
                     condition): writes d1r-date-split.json (with an "m11_out" block), exits
                     23 iff S2's 14-Sep draws do not reproduce jo2's committed stock-seed101 /
                     full-seed11 bit-exactly -- never merely because the PR-24 delta is
                     MATERIAL. With --append-finding, appends the caveat section to a jo2
                     FINDING-stage2.md (refuses if already present -- the section is
                     append-only).
    pooling       -- PR-13: writes d1r-pooling.json from the two boxes' CAL result pairs.
    instrument    -- PR-12: writes results/<host>/d1r-instrument-<host>.json.
    verdict       -- PR-11/14/15/16: writes d1r-gates.json (mechanism line, predictions,
                     contrasts), with --check re-deriving and diffing.
    per-check     -- descriptive per-check secondary (mirrors teacher_gates.py's own).
    order         -- prereg -> APPROVAL -> date-split/pooling -> first training-result commit.
    pin           -- writes d1r-instrument-pin.json (teacher_gates.py's own `compute_pin`,
                     grouped the same way, plus the d1r quick-dir files).
"""
from __future__ import annotations

import argparse
import itertools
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

from rlvr_lesion_stats import exact_permutation_p  # noqa: E402
from teacher_gates import (  # noqa: E402
    binomial_floor,
    ceil4,
    compute_group_hashes,
    mean,
    pooled_sd,
    sample_var,
    sha256_file,
)

EXIT_HOST = 3
EXIT_INSTRUMENT = 22
EXIT_DATE_SPLIT = 23

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"

JO2_SIGMA_EVAL_FLOOR = 0.0163
JO2_SIGMA_TRAIN_FLOOR = 0.0202
DATE_SPLIT_TOL = 0.0462  # ceil4(2 * sqrt(2) * 0.0163)
POOLED_P_FLOOR = 0.0286  # 2/70 -- exact_permutation_p's own floor at n=4v4
# The EXACT fraction (not the rounded "0.0556" the prose/PREREG use for display) -- gating
# with `p == STRATIFIED_P_FLOOR` against a display-rounded constant would spuriously fail on
# the actual computed ratio 2/36 = 0.055555... != 0.0556.
STRATIFIED_P_FLOOR = 2 / 36
_FLOAT_EPS = 1e-9
DATE_SPLIT_HEADING = "## Post-hoc caveat: date-stamp split"

BOX_FOR_TRAIN_SEED: Dict[int, str] = {11: "tsuin-s2", 12: "tsuin-s2", 13: "tsuin-ada", 14: "tsuin-ada"}
BOX_FOR_EVAL_SEED: Dict[int, str] = {
    101: "tsuin-s2", 102: "tsuin-s2", 103: "tsuin-s2",
    104: "tsuin-ada", 105: "tsuin-ada", 106: "tsuin-ada",
}

ARM_NAMES: Tuple[str, str, str] = ("SFT", "DPO", "SFTDPO")


# =============================================================================
# PR-11 noise floors (max(jo2, in-campaign))
# =============================================================================


def compute_sigma_eval_d1r(anchor_groups: Sequence[Sequence[float]], stock_mean: float) -> float:
    """sigma_eval = max(0.0163, df-weighted pooled within-group SD over the 4 anchor groups
    {STOCK, POSCTRL} x {d2, ada}), floored at binomial_floor(S_bar_stock)."""
    pooled = pooled_sd(anchor_groups)
    val = max(JO2_SIGMA_EVAL_FLOOR, pooled)
    floor = binomial_floor(stock_mean)
    return ceil4(max(val, floor))


def compute_sigma_train_d1r(arm_cell_scores: Sequence[Sequence[float]], sigma_eval_val: float) -> float:
    """sigma_train = max(0.0202, df-weighted pooled within-cell SD of per-seed S over SFT,
    DPO and SFT->DPO), floored at sigma_eval."""
    pooled = pooled_sd(arm_cell_scores)
    val = max(JO2_SIGMA_TRAIN_FLOOR, pooled)
    return ceil4(max(val, sigma_eval_val))


def se_pair_d1r(sigma_train_val: float) -> float:
    return ceil4(sigma_train_val * math.sqrt(1 / 2))


def h_anchor(sigma_train_val: float, sigma_eval_val: float) -> float:
    return ceil4(2 * math.sqrt(sigma_train_val ** 2 / 4 + sigma_eval_val ** 2 / 6))


def sigma_c_d1r(cell_rate_lists: Sequence[Sequence[float]], pbar: float) -> float:
    """Per-check sigma_c: pooled within-cell SD of per-draw rates over every cell with >= 2
    draws, floored at sqrt(pbar(1-pbar)/120)."""
    cells = [c for c in cell_rate_lists if len(c) >= 2]
    pooled = pooled_sd(cells) if cells else 0.0
    floor = math.sqrt(pbar * (1 - pbar) / 120)
    return ceil4(max(pooled, floor))


def band_c(pA: float, nA: int, kA: int, pB: float, nB: int, kB: int, sigma_c_val: float) -> float:
    """band_c(A,B) = max(2*sqrt(pA(1-pA)/nA + pB(1-pB)/nB), 2*sigma_c*sqrt(1/kA + 1/kB))."""
    term_proportion = 2 * math.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
    term_cluster = 2 * sigma_c_val * math.sqrt(1 / kA + 1 / kB)
    return ceil4(max(term_proportion, term_cluster))


# =============================================================================
# PR-12 INSTRUMENT
# =============================================================================


def i1_positive_control(posctrl: Sequence[float], stock: Sequence[float], sigma_eval_val: float) -> Dict[str, Any]:
    """I-1: mean(POSCTRL) - mean(STOCK) >= 2*sigma_eval*sqrt(2/6) -> PASS; <= 0 -> FAIL;
    else INCONCLUSIVE."""
    diff = mean(posctrl) - mean(stock)
    threshold = 2 * sigma_eval_val * math.sqrt(2 / 6)
    if diff >= threshold:
        state = "PASS"
    elif diff <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "diff": diff, "threshold": threshold}


def i1_per_box(
    posctrl_by_box: Dict[str, Sequence[float]], stock_by_box: Dict[str, Sequence[float]], sigma_eval_val: float,
) -> Dict[str, Any]:
    """I-1 is computed PER BOX in STRATIFIED mode -- both boxes must PASS."""
    per_box = {
        box: i1_positive_control(posctrl_by_box[box], stock_by_box[box], sigma_eval_val)
        for box in posctrl_by_box
    }
    overall = "PASS" if per_box and all(v["state"] == "PASS" for v in per_box.values()) else "FAIL"
    return {"per_box": per_box, "overall": overall}


def i2_exact_reproduction(
    d2_stock: Sequence[Dict[str, Any]], d2_posctrl: Sequence[Dict[str, Any]],
    jo2_pin: Dict[str, Any], sigma_eval_val: float,
) -> Dict[str, Any]:
    """I-2: S2's STOCK/POSCTRL draws at eval seeds 101-103 under the 14-Sep pin, checked
    against jo2's committed draws. `d2_stock`/`d2_posctrl`: 3 dicts each, {"S", "sha256"}, in
    seed order (101,102,103). `jo2_pin`: {"stock_S":[...], "stock_sha256":[...],
    "posctrl_S":[...], "posctrl_sha256":[...], "stock_mean":0.3325, "posctrl_mean":0.7183}."""
    exact = all(
        d2_stock[i]["S"] == jo2_pin["stock_S"][i] and d2_stock[i]["sha256"] == jo2_pin["stock_sha256"][i]
        for i in range(len(d2_stock))
    ) and all(
        d2_posctrl[i]["S"] == jo2_pin["posctrl_S"][i] and d2_posctrl[i]["sha256"] == jo2_pin["posctrl_sha256"][i]
        for i in range(len(d2_posctrl))
    )
    if exact:
        return {"state": "PASS-EXACT"}
    threshold = ceil4(2 * sigma_eval_val * math.sqrt(2 / 3))  # 0.0267 at sigma_eval=0.0163
    mean_stock = mean([d["S"] for d in d2_stock])
    mean_posctrl = mean([d["S"] for d in d2_posctrl])
    drift_ok = (
        abs(mean_stock - jo2_pin["stock_mean"]) <= threshold
        and abs(mean_posctrl - jo2_pin["posctrl_mean"]) <= threshold
    )
    return {
        "state": "PASS-DRIFT" if drift_ok else "HALT",
        "threshold": threshold, "mean_stock": mean_stock, "mean_posctrl": mean_posctrl,
    }


def instrument_gate(i1: Dict[str, Any], i2: Dict[str, Any], i3_pass: bool, i4_pass: bool, i5_pass: bool) -> Dict[str, Any]:
    checks = {
        "I-1": i1["overall"] == "PASS",
        "I-2": i2["state"] in ("PASS-EXACT", "PASS-DRIFT"),
        "I-3": bool(i3_pass),
        "I-4": bool(i4_pass),
        "I-5": bool(i5_pass),
    }
    return {"pass": all(checks.values()), "checks": checks, "i1": i1, "i2": i2}


# =============================================================================
# PR-13 cross-box calibration + pooling
# =============================================================================


def pooling_decision(cal_d2: Dict[str, Dict[str, Any]], cal_ada: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """cal_d2/cal_ada: {"stock": {"S":.., "sha256":.., "rc":..}, "full11": {...}} (eval seed
    101, pinned 14 Sep). PASS-EXACT (identical completion-text sha256) or PASS-TOLERANCE
    (|dS| <= 0.0462 AND |drc| <= the two-draw rc band) -> POOLED; else FAIL -> STRATIFIED."""
    keys = ("stock", "full11")
    exact = all(cal_d2[k]["sha256"] == cal_ada[k]["sha256"] for k in keys)
    tol_s = ceil4(2 * math.sqrt(2) * JO2_SIGMA_EVAL_FLOOR)  # 0.0462

    details: Dict[str, Any] = {}
    tolerance_ok = True
    for k in keys:
        d_s = abs(cal_d2[k]["S"] - cal_ada[k]["S"])
        pbar = (cal_d2[k]["rc"] + cal_ada[k]["rc"]) / 2
        rc_band = 2 * math.sqrt(2 * pbar * (1 - pbar) / 120)
        d_rc = abs(cal_d2[k]["rc"] - cal_ada[k]["rc"])
        ok = d_s <= tol_s + _FLOAT_EPS and d_rc <= rc_band + _FLOAT_EPS
        details[k] = {"dS": d_s, "tol_s": tol_s, "d_rc": d_rc, "rc_band": rc_band, "ok": ok}
        if not ok:
            tolerance_ok = False

    if exact:
        state = "PASS-EXACT"
    elif tolerance_ok:
        state = "PASS-TOLERANCE"
    else:
        state = "FAIL"
    mode = "POOLED" if state in ("PASS-EXACT", "PASS-TOLERANCE") else "STRATIFIED"
    return {"state": state, "mode": mode, "tol_s": tol_s, "details": details}


# =============================================================================
# PR-14 contrasts: S-BETTER (POOLED exact permutation / STRATIFIED 2v2x2)
# =============================================================================


def stratified_permutation_p(
    a_d2: Sequence[float], b_d2: Sequence[float], a_ada: Sequence[float], b_ada: Sequence[float],
) -> float:
    """STRATIFIED S-BETTER: labels permuted WITHIN each box only (2v2 per box, C(4,2)^2 = 36
    arrangements). Statistic = sum of within-box mean differences (A - B), two-sided. Floor
    2/36 = 0.0556 -- reached only by complete within-box separation on BOTH boxes."""
    observed = (mean(a_d2) - mean(b_d2)) + (mean(a_ada) - mean(b_ada))
    pooled_d2 = list(a_d2) + list(b_d2)
    pooled_ada = list(a_ada) + list(b_ada)
    n_a_d2, n_a_ada = len(a_d2), len(a_ada)

    total = 0
    count = 0
    for combo_d2 in itertools.combinations(range(len(pooled_d2)), n_a_d2):
        set_d2 = set(combo_d2)
        ga_d2 = [pooled_d2[i] for i in combo_d2]
        gb_d2 = [pooled_d2[i] for i in range(len(pooled_d2)) if i not in set_d2]
        d2_diff = mean(ga_d2) - mean(gb_d2)
        for combo_ada in itertools.combinations(range(len(pooled_ada)), n_a_ada):
            set_ada = set(combo_ada)
            ga_ada = [pooled_ada[i] for i in combo_ada]
            gb_ada = [pooled_ada[i] for i in range(len(pooled_ada)) if i not in set_ada]
            stat = d2_diff + (mean(ga_ada) - mean(gb_ada))
            total += 1
            if abs(stat) >= abs(observed) - 1e-9:
                count += 1
    return count / total


def _flatten_by_box(by_box: Dict[str, Sequence[float]]) -> List[float]:
    out: List[float] = []
    for box in sorted(by_box):
        out.extend(by_box[box])
    return out


def s_better_gate(mode: str, h_by_box: Dict[str, Sequence[float]], l_by_box: Dict[str, Sequence[float]], se_pair_val: float) -> Dict[str, Any]:
    """S-BETTER(H over L), three-state, in the pre-registered pooling mode."""
    h_all = _flatten_by_box(h_by_box)
    l_all = _flatten_by_box(l_by_box)
    d = mean(h_all) - mean(l_all)

    if mode == "POOLED":
        p = exact_permutation_p(h_all, l_all)
        threshold = POOLED_P_FLOOR
        passed = p <= threshold and d >= 2 * se_pair_val
        mode_label = "[POOLED 4v4]"
    elif mode == "STRATIFIED":
        boxes = sorted(h_by_box)
        if len(boxes) != 2:
            raise ValueError(f"s_better_gate: STRATIFIED needs exactly 2 boxes, got {boxes}")
        b0, b1 = boxes
        p = stratified_permutation_p(h_by_box[b0], l_by_box[b0], h_by_box[b1], l_by_box[b1])
        threshold = STRATIFIED_P_FLOOR
        passed = abs(p - threshold) < _FLOAT_EPS and d >= 2 * se_pair_val
        mode_label = "[STRATIFIED 2v2x2 -- lower power]"
    else:
        raise ValueError(f"s_better_gate: unknown mode {mode!r}")

    if passed:
        state = "PASS"
    elif d <= 0:
        state = "FAIL"
    else:
        state = "INCONCLUSIVE"
    return {"state": state, "d": d, "p": p, "threshold": threshold, "mode_label": mode_label}


def misquote_guard(rc_h: float, rc_l: float, band_rc_val: float) -> bool:
    """CLEAR (True) if rc_H - rc_L >= -band_rc(H,L); BREAKS (False) otherwise."""
    return (rc_h - rc_l) >= -band_rc_val


def declared(s_better_state: str, guard_clear: bool) -> str:
    """DECLARED(H over L): BETTER iff S-BETTER PASS and guard CLEAR; TRADE iff S-BETTER PASS
    and guard BREAKS; NOT-SHOWN otherwise."""
    if s_better_state != "PASS":
        return "NOT-SHOWN"
    return "BETTER" if guard_clear else "TRADE"


def declare_pair(
    mode: str, arm_a: str, scores_a_by_box: Dict[str, Sequence[float]], rc_a: float,
    arm_b: str, scores_b_by_box: Dict[str, Sequence[float]], rc_b: float, se_pair_val: float, band_rc_val: float,
) -> Dict[str, Any]:
    """H = the higher-mean arm of the pair (PR-14). Returns
    {"winner": arm-name-or-None, "kind": "BETTER"|"TRADE"|"NOT-SHOWN", "s_better": {...}}."""
    mean_a = mean(_flatten_by_box(scores_a_by_box))
    mean_b = mean(_flatten_by_box(scores_b_by_box))
    if mean_a >= mean_b:
        h_name, h_scores, rc_h = arm_a, scores_a_by_box, rc_a
        l_name, l_scores, rc_l = arm_b, scores_b_by_box, rc_b
    else:
        h_name, h_scores, rc_h = arm_b, scores_b_by_box, rc_b
        l_name, l_scores, rc_l = arm_a, scores_a_by_box, rc_a

    sb = s_better_gate(mode, h_scores, l_scores, se_pair_val)
    guard_clear = misquote_guard(rc_h, rc_l, band_rc_val)
    kind = declared(sb["state"], guard_clear)
    winner = h_name if kind != "NOT-SHOWN" else None
    return {"winner": winner, "kind": kind, "h": h_name, "l": l_name, "s_better": sb, "guard_clear": guard_clear}


# =============================================================================
# PR-15 verdict ladder
# =============================================================================


def mechanism_verdict_from_declared(
    declared_pairs: Dict[frozenset, Tuple[Optional[str], str]], mode_label: str, instrument_halted: bool,
) -> str:
    """`declared_pairs`: {frozenset({A,B}): (winner_or_None, "BETTER"|"TRADE"|"NOT-SHOWN")} for
    each of the 3 pairs among SFT/DPO/SFTDPO. PR-15's precedence, mode-labelled."""
    if instrument_halted:
        return f"HALT-INSTRUMENT {mode_label}"

    def outcome(a: str, b: str) -> Tuple[Optional[str], str]:
        return declared_pairs[frozenset((a, b))]

    def strictly_better(x: str, y: str) -> bool:
        winner, kind = outcome(x, y)
        return winner == x and kind == "BETTER"

    def beats(x: str, y: str) -> bool:
        winner, kind = outcome(x, y)
        return winner == x and kind in ("BETTER", "TRADE")

    def is_trade(x: str, y: str) -> bool:
        winner, kind = outcome(x, y)
        return winner == x and kind == "TRADE"

    for x in ARM_NAMES:
        others = [o for o in ARM_NAMES if o != x]
        if all(strictly_better(x, o) for o in others):
            return f"{x}-BEST {mode_label}"

    for x in ARM_NAMES:
        others = [o for o in ARM_NAMES if o != x]
        if all(beats(x, o) for o in others) and any(is_trade(x, o) for o in others):
            return f"{x}-TRADES {mode_label}"

    for i, x in enumerate(ARM_NAMES):
        for y in ARM_NAMES[i + 1:]:
            z = next(o for o in ARM_NAMES if o not in (x, y))
            if strictly_better(x, z) and strictly_better(y, z) and outcome(x, y)[1] == "NOT-SHOWN":
                return f"TOP-TIE{{{x},{y}}} {mode_label}"

    return f"UNRESOLVED {mode_label}"


def mode_label_for(mode: str) -> str:
    if mode == "POOLED":
        return "[POOLED 4v4]"
    if mode == "STRATIFIED":
        return "[STRATIFIED 2v2x2 -- lower power]"
    raise ValueError(f"mode_label_for: unknown mode {mode!r}")


# =============================================================================
# PR-16 predictions (three-state, descriptive -- never feed the verdict)
# =============================================================================


def prediction_p1(ns_sft: float, ns_dpo: float, band_ns: float) -> str:
    """P1 -- SFT installs numbered_steps, DPO does not."""
    d = ns_sft - ns_dpo
    if d > band_ns:
        return "CONFIRMED"
    if d <= 0:
        return "REFUTED"
    return "INCONCLUSIVE"


def prediction_p2(rc_sft: float, rc_dpo: float, band_rc_val: float) -> str:
    """P2 -- DPO misquotes more than SFT."""
    d = rc_sft - rc_dpo
    if d > band_rc_val:
        return "CONFIRMED"
    if d <= 0:
        return "REFUTED"
    return "INCONCLUSIVE"


def prediction_p3(s_sftdpo: float, s_sft: float, sft_over_sftdpo_pass: bool) -> str:
    """P3 -- SFT->DPO >= SFT on S."""
    if sft_over_sftdpo_pass:
        return "REFUTED"
    if s_sftdpo - s_sft >= 0:
        return "CONFIRMED"
    return "INCONCLUSIVE"


# =============================================================================
# host / seed-block assertions (exit 3)
# =============================================================================


def assert_train_result_host(seed: int, host: str) -> None:
    expected = BOX_FOR_TRAIN_SEED.get(seed)
    if expected is not None and host != expected:
        print(
            f"[teacher_mech_gates] host check HALT: training seed {seed} host={host!r}, "
            f"expected {expected!r}", file=sys.stderr,
        )
        raise SystemExit(EXIT_HOST)


def assert_anchor_host(eval_seed: int, host: str) -> None:
    expected = BOX_FOR_EVAL_SEED.get(eval_seed)
    if expected is not None and host != expected:
        print(
            f"[teacher_mech_gates] host check HALT: anchor eval seed {eval_seed} host={host!r}, "
            f"expected {expected!r}", file=sys.stderr,
        )
        raise SystemExit(EXIT_HOST)


# =============================================================================
# PR-24 jo2 date-split measurement
# =============================================================================


def classify_date_split_delta(delta_s: float) -> str:
    """|delta_S| <= 0.0462 -> WITHIN-RESAMPLING (indistinguishable from redrawing the same
    model); otherwise MATERIAL."""
    return "WITHIN-RESAMPLING" if abs(delta_s) <= DATE_SPLIT_TOL else "MATERIAL"


def date_split_per_check_flag(delta: float, pbar: float, n: int = 120) -> bool:
    band = 2 * math.sqrt(2 * pbar * (1 - pbar) / n)
    return abs(delta) > band


def append_date_split_caveat(finding_path: Path, section_markdown: str) -> None:
    """PR-24: append-only. Refuses if `DATE_SPLIT_HEADING` is already present. Never rewrites
    an existing line -- the new text is the old text (trailing-newline-normalized) plus the
    new section, so the original content is always a prefix of the result."""
    finding_path = Path(finding_path)
    text = finding_path.read_text(encoding="utf-8")
    if DATE_SPLIT_HEADING in text:
        raise RuntimeError(
            f"{finding_path} already contains {DATE_SPLIT_HEADING!r} -- refusing to append twice"
        )
    new_text = text.rstrip("\n") + "\n\n" + section_markdown.rstrip("\n") + "\n"
    finding_path.write_text(new_text, encoding="utf-8")


def render_date_split_section(report: Dict[str, Any], measured_utc_date: str) -> str:
    lines = [f"{DATE_SPLIT_HEADING} (measured {measured_utc_date} by 260915-d1r)", ""]
    lines.append("| arm | S@14 | S@15 | delta_S | delta/sigma_eval | classification |")
    lines.append("|---|---|---|---|---|---|")
    for arm, row in report.get("arms", {}).items():
        lines.append(
            f"| {arm} | {row['s_14']:.4f} | {row['s_15']:.4f} | {row['delta_s']:+.4f} | "
            f"{row['delta_over_sigma']:.2f} | {row['classification']} |"
        )
    lines.append("")
    lines.append("Per-arm jo2 date table (eval `date_line` / train render date):")
    lines.append("")
    lines.append("| arm | eval date_line | train render date |")
    lines.append("|---|---|---|")
    for arm, row in report.get("jo2_date_table", {}).items():
        lines.append(f"| {arm} | {row.get('eval_date_line')} | {row.get('train_render_date')} |")
    return "\n".join(lines) + "\n"


# =============================================================================
# PR-17 recall subset (from pairs-train.json alone)
# =============================================================================


def build_recall_subset(pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """PR-17: the lowest-sorted-id pair of each of the 24 train topics, in heldout.json's
    record shape, built from pairs-train.json ALONE -- byte-deterministic (sorted by string
    id, one winner per topic_id)."""
    from teacher_style_eval import extract_essay_from_user_turn

    by_topic: Dict[str, Dict[str, Any]] = {}
    for row in sorted(pairs, key=lambda p: p["id"]):
        topic = row["topic_id"]
        if topic not in by_topic:
            by_topic[topic] = row

    out: List[Dict[str, Any]] = []
    for topic in sorted(by_topic):
        row = by_topic[topic]
        messages = row["messages"]
        out.append({
            "id": row["id"],
            "topic_id": topic,
            "student": row["student"],
            "submission": extract_essay_from_user_turn(messages[1]["content"]),
            "eval_messages": messages[0:2],
            "has_valid_chosen": True,
            "chosen": messages[3]["content"],
            "rejected": messages[2]["content"],
        })
    return out


# =============================================================================
# order (git-log based, prereg -> APPROVAL -> date-split/pooling -> results)
# =============================================================================


def check_order(
    commits: Sequence[Tuple[str, str]], training_result_shas: Sequence[str],
    pooling_commit_shas: Sequence[str] = (),
) -> Dict[str, Any]:
    """`commits`: (sha, subject) chronological (oldest first). Asserts: the earliest
    'prereg(260915-d1r)' commit precedes the latest 'chore(260915-d1r): user approval'
    commit, which precedes the earliest pooling-decision commit, which precedes every
    training-result commit.

    The pooling-decision commit is identified two ways, unioned: (1) a subject starting
    with the plan's own prescribed wording, 'result(260915-d1r): jo2 date-stamp split', and
    (2) any sha in `pooling_commit_shas` -- the commits that actually touched
    d1r-pooling.json (`cmd_order` derives this from `git log -- d1r-pooling.json`). (2) is
    load-bearing: the real T2 execution committed the pooling decision as "result(260915-d1r):
    pooling PASS-EXACT -> POOLED 4v4; date split WITHIN-RESAMPLING -- committed BEFORE any
    training result" (7ae178a) -- a wording that satisfies the plan's own ordering
    requirement in substance (the pooling decision was committed before any training
    result) but does not match the exact prefix string, which would otherwise make this
    check spuriously report "no pooling-decision commit found" despite the invariant it
    exists to verify actually holding."""
    order_idx = {sha: i for i, (sha, _s) in enumerate(commits)}
    prereg_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("prereg(260915-d1r)")]
    approval_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("chore(260915-d1r): user approval")]
    pooling_sha_set = set(pooling_commit_shas)
    pooling_positions = [
        i for i, (sha, subj) in enumerate(commits)
        if subj.startswith("result(260915-d1r): jo2 date-stamp split") or sha in pooling_sha_set
    ]

    violations: List[str] = []
    if not prereg_positions:
        violations.append("no prereg(260915-d1r) commit found")
    if not approval_positions:
        violations.append("no approval commit found")
    if not pooling_positions:
        violations.append("no pooling-decision commit found")
    if prereg_positions and approval_positions and min(prereg_positions) >= min(approval_positions):
        violations.append("no prereg(260915-d1r) commit precedes the approval commit")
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
        # PR-20 Step 3.4 deliberately co-commits the CAL/date-split result JSONs (which are
        # PRE-training measurements) in the SAME commit as the pooling decision itself --
        # excluding them here keeps that one commit from being misread as "a training-result
        # commit that doesn't follow the pooling-decision commit" (it IS the pooling-decision
        # commit). `:(exclude)` pathspecs make `git log` skip any commit whose only changes
        # under `results/` are cal-*.json / datesplit-*.json.
        try:
            out = _git(
                ["log", "--format=%H", "--", str(rel),
                 f":(exclude){rel}/*/cal-*.json", f":(exclude){rel}/*/datesplit-*.json"],
                cwd=REPO_ROOT,
            )
            training_result_shas.extend(s for s in out.splitlines() if s.strip())
        except subprocess.CalledProcessError:
            pass
    pooling_path = quick_dir / "d1r-pooling.json"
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
# per-check secondary (thin wrapper over teacher_gates.py's own machinery)
# =============================================================================


def per_check_secondary_for_arm(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from teacher_gates import per_check_secondary_for_arm as _pcs

    return _pcs(draws)


# =============================================================================
# pin (thin wrapper: teacher_gates.compute_pin, plus the d1r quick-dir files)
# =============================================================================


D1R_MODULE_FILES = [
    "teacher_style.py", "teacher_corpus.py", "teacher_dpo_run.py", "teacher_style_eval.py",
    "teacher_gates.py", "local_pipeline.py", "dpo_envelope_run.py", "dpo_envelope_pairs.py",
    "dataset_builder.py", "rlvr_toolcall_baseline.py", "rlvr_lesion_stats.py", "eval_harness.py",
    "teacher_mech_run.py", "teacher_mech_eval.py", "teacher_mech_gates.py",
]
TEACHER_TWIN_FILES = ["app.py", "data/samples.json"]


def compute_d1r_pin(quick_dir: Path, jo2_quick_dir: Path) -> Dict[str, Any]:
    groups = {
        "training": (_TRAINING_DIR, D1R_MODULE_FILES),
        "teacher_twin": (REPO_ROOT / "teacher_twin", TEACHER_TWIN_FILES),
        "quick": (quick_dir, ["d1r-prereg.json", "recall-subset.json", "run-d1r.sh"]),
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
    pin = compute_d1r_pin(Path(args.quick_dir), Path(args.jo2_quick_dir))
    Path(args.out).write_text(json.dumps(pin, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# result-JSON loading (naming convention: results/<host>/<arm>-s<seed>-seed101.json for
# trained arms, results/<host>/{stock,posctrl}-seed<eval_seed>.json for anchors,
# results/<host>/cal-{stock,full11}-seed101.json for calibration,
# results/<host>/datesplit-{stock,full11}-seed101-{14,15}sep.json for the date split)
# =============================================================================

ARM_PREFIX = {"SFT": "sft", "DPO": "dpo", "SFTDPO": "sftdpo"}


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _completions_sha256(result: Dict[str, Any]) -> str:
    """sha256 over every completion's raw_text, sorted by (essay_id, sample_index) --
    "the sha256 of jo2's committed completion text" the plan repeatedly refers to."""
    import hashlib

    completions = sorted(
        result.get("completions", []), key=lambda c: (c.get("essay_id"), c.get("sample_index"))
    )
    hasher = hashlib.sha256()
    for c in completions:
        hasher.update((c.get("raw_text") or "").encode("utf-8"))
    return hasher.hexdigest()


def load_mechanism_results(results_root: Path, boxes_seeds: Dict[str, Sequence[int]]) -> Dict[str, Any]:
    """Loads every trained arm's per-seed results (host-checked, PR-18) into
    {"scores_by_box": {arm: {box: [S,...]}}, "rc_mean": {arm: rc}, "ns_mean": {arm: ns}}."""
    scores_by_box: Dict[str, Dict[str, List[float]]] = {arm: {} for arm in ARM_NAMES}
    rc_vals: Dict[str, List[float]] = {arm: [] for arm in ARM_NAMES}
    ns_vals: Dict[str, List[float]] = {arm: [] for arm in ARM_NAMES}

    for box, seeds in boxes_seeds.items():
        box_dir = Path(results_root) / box
        for arm, prefix in ARM_PREFIX.items():
            vals: List[float] = []
            for seed in seeds:
                d = _load_json(box_dir / f"{prefix}-s{seed}-seed101.json")
                assert_train_result_host(seed, d["config"]["host"])
                vals.append(d["aggregate"]["mean_s"])
                rc_vals[arm].append(d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0))
                ns_vals[arm].append(d["aggregate"]["marker_rates"].get("numbered_steps", 0.0))
            scores_by_box[arm][box] = vals

    return {
        "scores_by_box": scores_by_box,
        "rc_mean": {arm: mean(v) for arm, v in rc_vals.items()},
        "ns_mean": {arm: mean(v) for arm, v in ns_vals.items()},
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


# =============================================================================
# date-split (PR-24)
# =============================================================================


def compute_date_split_report(d2_dir: Path) -> Dict[str, Any]:
    d2_dir = Path(d2_dir)
    arms: Dict[str, Any] = {}
    for arm, prefix in (("STOCK", "datesplit-stock"), ("FULL-s11", "datesplit-full11")):
        d14 = _load_json(d2_dir / f"{prefix}-seed101-14sep.json")
        d15 = _load_json(d2_dir / f"{prefix}-seed101-15sep.json")
        s14, s15 = d14["aggregate"]["mean_s"], d15["aggregate"]["mean_s"]
        delta = s15 - s14
        arms[arm] = {
            "s_14": s14, "s_15": s15, "delta_s": delta,
            "delta_over_sigma": abs(delta) / JO2_SIGMA_EVAL_FLOOR,
            "classification": classify_date_split_delta(delta),
        }
    return {"arms": arms}


def build_jo2_date_table(jo2_pins: Dict[str, Any]) -> Dict[str, Dict[str, Optional[str]]]:
    """PR-24: 'the per-arm jo2 date table, read from every jo2 result JSON's
    config.date_line and every train-run's rendered_first_prompt' -- sourced from the
    already-committed, pre-registered `data.jo2_pins` block (never re-reads jo2 files at
    runtime, keeping this GPU-free and consistent with 'the JSON is authoritative').
    Groups the four window seeds by their actual pinned train-render date (s11/s12 at
    14-Sep, s13/s14 at 15-Sep, per `win3_train_render_date_by_seed`) rather than assuming
    a fixed split, since that grouping IS the confound this measurement exists to
    document. STOCK has no train render (it is never trained). FULL s11-s14's train
    render date is not separately pinned in `jo2_pins`; every jo2 FULL train-run
    (`stage1/train-runs/full-s11`, `stage2/train-runs/full-s{12,13,14}`) was independently
    confirmed (by direct file read, ahead of this fix) to render 14 September 2026, the
    same as `full_seed11_stage2`'s own pinned eval `date_line`, so that pin is reused
    here."""
    eval_line = jo2_pins.get("full_seed11_stage2", {}).get("date_line", "Today Date: 14 September 2026")
    win_dates = jo2_pins.get("win3_train_render_date_by_seed", {})
    by_date: Dict[str, List[str]] = {}
    for seed, date_line in win_dates.items():
        by_date.setdefault(date_line, []).append(seed)
    table: Dict[str, Dict[str, Optional[str]]] = {
        "STOCK": {"eval_date_line": eval_line, "train_render_date": None},
        "FULL s11-s14": {"eval_date_line": eval_line, "train_render_date": eval_line},
    }
    for date_line, seeds in sorted(by_date.items()):
        label = f"window s{'-s'.join(sorted(seeds, key=int))}"
        table[label] = {"eval_date_line": eval_line, "train_render_date": date_line}
    return table


def m11_out_check(d2_dir: Path, jo2_pins: Dict[str, Any]) -> Dict[str, Any]:
    """PR-23 M11-OUT: S2's pinned-14-Sep date-split draws must reproduce jo2's already
    committed `stock-seed101` (0.3274) and `full-seed11` (0.6179) draws bit-exactly -- same
    `aggregate.mean_s` AND the same `_completions_sha256` -- or this HALTs (exit 23) before
    any smoke or training. This is the actual output-level proof that the date pin renders
    identically to jo2's own 14 September 2026 renders.

    This is deliberately independent of PR-24's WITHIN-RESAMPLING/MATERIAL classification
    (`classify_date_split_delta`), which compares S2's OWN 14-Sep vs 15-Sep draws and is a
    descriptive measurement, never a halt condition on its own -- a real jo2 date effect
    would legitimately produce a MATERIAL 14-vs-15 delta while M11-OUT (14-Sep reproduces
    jo2) still PASSes.
    """
    d2_dir = Path(d2_dir)
    entries = (
        ("stock", "datesplit-stock-seed101-14sep.json", jo2_pins["stock_seed101_103"]["101"]),
        ("full11", "datesplit-full11-seed101-14sep.json", jo2_pins["full_seed11_stage2"]),
    )
    checks: Dict[str, Any] = {}
    all_pass = True
    for name, fname, pin in entries:
        d = _load_json(d2_dir / fname)
        local_s = d["aggregate"]["mean_s"]
        local_sha = _completions_sha256(d)
        pinned_s = pin["S"]
        pinned_sha = pin["completions_sha256"]
        s_match = local_s == pinned_s
        sha_match = local_sha == pinned_sha
        ok = s_match and sha_match
        all_pass = all_pass and ok
        checks[name] = {
            "local_s": local_s, "pinned_s": pinned_s, "s_match": s_match,
            "local_completions_sha256": local_sha, "pinned_completions_sha256": pinned_sha,
            "sha_match": sha_match, "pass": ok,
        }
    return {"pass": all_pass, "checks": checks}


def cmd_date_split(args: argparse.Namespace) -> int:
    report = compute_date_split_report(Path(args.d2_dir))
    prereg = _load_json(Path(args.prereg))
    jo2_pins = prereg["data"]["jo2_pins"]
    report["jo2_date_table"] = build_jo2_date_table(jo2_pins)
    m11 = m11_out_check(Path(args.d2_dir), jo2_pins)
    report["m11_out"] = m11
    if not m11["pass"]:
        print(
            f"[teacher_mech_gates] date-split HALT (M11-OUT): S2's 14-Sep draws do not "
            f"reproduce jo2 bit-exactly: {json.dumps(m11['checks'])}", file=sys.stderr,
        )
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return EXIT_DATE_SPLIT
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: M11-OUT PASS")
    if args.append_finding:
        section = render_date_split_section(report, args.measured_utc_date or "UNKNOWN")
        append_date_split_caveat(Path(args.append_finding), section)
        print(f"appended caveat to {args.append_finding}")
    return 0


# =============================================================================
# pooling (PR-13)
# =============================================================================


def _cal_entry(box_dir: Path, name: str) -> Dict[str, Any]:
    d = _load_json(box_dir / f"cal-{name}-seed101.json")
    return {
        "S": d["aggregate"]["mean_s"],
        "sha256": _completions_sha256(d),
        "rc": d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0),
    }


def cmd_pooling(args: argparse.Namespace) -> int:
    d2_dir = Path(args.d2_dir)
    ada_dir = Path(args.ada_dir)
    cal_d2 = {"stock": _cal_entry(d2_dir, "stock"), "full11": _cal_entry(d2_dir, "full11")}
    cal_ada = {"stock": _cal_entry(ada_dir, "stock"), "full11": _cal_entry(ada_dir, "full11")}
    decision = pooling_decision(cal_d2, cal_ada)
    Path(args.out).write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"wrote {args.out}: {decision['state']} -> {decision['mode']}")
    return 0


# =============================================================================
# instrument (PR-12)
# =============================================================================


def cmd_instrument(args: argparse.Namespace) -> int:
    box_dir = Path(args.results_dir)
    posctrl = [_load_json(box_dir / f"posctrl-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    stock = [_load_json(box_dir / f"stock-seed{s}.json")["aggregate"]["mean_s"] for s in args.eval_seeds]
    i1 = i1_positive_control(posctrl, stock, args.sigma_eval)
    result = {"host": args.host, "i1": i1}
    if not (i1["state"] == "PASS"):
        print(f"[teacher_mech_gates] INSTRUMENT HALT on {args.host}: I-1={i1}", file=sys.stderr)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return EXIT_INSTRUMENT
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# verdict (PR-11/14/15/16)
# =============================================================================


def compute_verdict_report(prereg: Dict[str, Any], results_root: Path, pooling: Dict[str, Any]) -> Dict[str, Any]:
    boxes_seeds: Dict[str, Sequence[int]] = prereg["boxes"]
    anchor_seeds: Dict[str, Sequence[int]] = prereg["anchor_eval_seeds"]
    mode = pooling["mode"]
    mode_label = mode_label_for(mode)

    loaded = load_mechanism_results(Path(results_root), boxes_seeds)
    scores_by_box, rc_mean, ns_mean = loaded["scores_by_box"], loaded["rc_mean"], loaded["ns_mean"]

    anchors = load_anchors(Path(results_root), anchor_seeds)
    stock_by_box, posctrl_by_box = anchors["stock"], anchors["posctrl"]
    stock_all = _flatten_by_box(stock_by_box)

    anchor_groups = [stock_by_box[b] for b in sorted(stock_by_box)] + [posctrl_by_box[b] for b in sorted(posctrl_by_box)]
    sigma_eval_val = compute_sigma_eval_d1r(anchor_groups, mean(stock_all))

    arm_cells = [scores_by_box[arm][box] for arm in ARM_NAMES for box in scores_by_box[arm]]
    sigma_train_val = compute_sigma_train_d1r(arm_cells, sigma_eval_val)
    se_pair_val = se_pair_d1r(sigma_train_val)
    h_anchor_val = h_anchor(sigma_train_val, sigma_eval_val)

    pbar_rc = mean(list(rc_mean.values()) + [0.0])
    band_rc_val = band_c(pbar_rc, 480, 4, pbar_rc, 480, 4, sigma_c_d1r([], pbar_rc))
    pbar_ns = mean(list(ns_mean.values()) + [0.0])
    band_ns_val = band_c(pbar_ns, 480, 4, pbar_ns, 480, 4, sigma_c_d1r([], pbar_ns))

    declared_pairs: Dict[frozenset, Tuple[Optional[str], str]] = {}
    contrasts: Dict[str, Any] = {}
    for a, b in itertools.combinations(ARM_NAMES, 2):
        res = declare_pair(mode, a, scores_by_box[a], rc_mean[a], b, scores_by_box[b], rc_mean[b], se_pair_val, band_rc_val)
        declared_pairs[frozenset((a, b))] = (res["winner"], res["kind"])
        contrasts[f"{a}_vs_{b}"] = {
            "winner": res["winner"], "kind": res["kind"],
            "d": res["s_better"]["d"], "p": res["s_better"]["p"], "guard_clear": res["guard_clear"],
        }

    instrument_halted = bool(pooling.get("instrument_halted", False))
    mechanism_line = mechanism_verdict_from_declared(declared_pairs, mode_label, instrument_halted)

    installs: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        arm_all = _flatten_by_box(scores_by_box[arm])
        diff = mean(arm_all) - mean(stock_all)
        all_exceed = bool(arm_all) and all(s > max(stock_all) for s in arm_all)
        if diff >= h_anchor_val and all_exceed:
            state = "PASS"
        elif diff <= 0:
            state = "FAIL"
        else:
            state = "INCONCLUSIVE"
        installs[arm] = {"state": state, "diff": diff, "threshold": h_anchor_val}

    beats_retrieval: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        sb = s_better_gate(mode, scores_by_box[arm], posctrl_by_box, se_pair_val)
        guard_clear = misquote_guard(rc_mean[arm], pbar_rc, band_rc_val)
        beats_retrieval[arm] = {"state": sb["state"], "guard_clear": guard_clear}

    sft_over_sftdpo = contrasts["SFT_vs_SFTDPO"]["winner"] == "SFT" and contrasts["SFT_vs_SFTDPO"]["kind"] in ("BETTER", "TRADE")
    predictions = {
        "P1": prediction_p1(ns_mean.get("SFT", 0.0), ns_mean.get("DPO", 0.0), band_ns_val),
        "P2": prediction_p2(rc_mean.get("SFT", 0.0), rc_mean.get("DPO", 0.0), band_rc_val),
        "P3": prediction_p3(
            mean(_flatten_by_box(scores_by_box["SFTDPO"])), mean(_flatten_by_box(scores_by_box["SFT"])), sft_over_sftdpo,
        ),
    }

    return {
        "mode": mode, "mode_label": mode_label,
        "sigma_eval": sigma_eval_val, "sigma_train": sigma_train_val, "se_pair": se_pair_val,
        "h_anchor": h_anchor_val, "band_rc": band_rc_val, "band_ns": band_ns_val,
        "contrasts": contrasts, "installs": installs, "beats_retrieval": beats_retrieval,
        "predictions": predictions, "verdict": mechanism_line,
    }


def cmd_verdict(args: argparse.Namespace) -> int:
    prereg = _load_json(Path(args.prereg))
    pooling = _load_json(Path(args.pooling))
    report = compute_verdict_report(prereg, Path(args.results_dir), pooling)
    if args.check:
        existing = _load_json(Path(args.gates))
        if existing != json.loads(json.dumps(report)):
            print("[teacher_mech_gates] verdict --check: MISMATCH", file=sys.stderr)
            return 1
        print("verdict --check: OK")
        return 0
    Path(args.gates).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.gates}: {report['verdict']}")
    return 0


# =============================================================================
# CLI plumbing for the remaining subcommands (recall-subset already above)
# =============================================================================


def cmd_recall_subset(args: argparse.Namespace) -> int:
    pairs_data = _load_json(Path(args.pairs))
    subset = build_recall_subset(pairs_data["pairs"])
    Path(args.out).write_text(json.dumps(subset, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(subset)} records)")
    return 0


def cmd_per_check(args: argparse.Namespace) -> int:
    if not args.results_dir:
        print("[teacher_mech_gates] per-check: --results-dir is required", file=sys.stderr)
        return 1
    results_dir = Path(args.results_dir)
    report: Dict[str, Any] = {}
    for arm_dir in sorted(p for p in results_dir.glob("*") if p.is_dir()):
        draws = [_load_json(p) for p in sorted(arm_dir.glob("*.json"))]
        if draws:
            report[arm_dir.name] = per_check_secondary_for_arm(draws)
    if args.check:
        existing = _load_json(Path(args.out))
        if existing != json.loads(json.dumps(report)):
            print("[teacher_mech_gates] per-check --check: MISMATCH", file=sys.stderr)
            return 1
        print("per-check --check: OK")
        return 0
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_mech_gates: 260915-d1r gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("recall-subset")
    p1.add_argument("--pairs", required=True)
    p1.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "recall-subset.json"))
    p1.set_defaults(func=cmd_recall_subset)

    p2 = sub.add_parser("order")
    p2.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p2.set_defaults(func=cmd_order)

    p3 = sub.add_parser("pin")
    p3.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p3.add_argument("--jo2-quick-dir", default=str(JO2_QUICK_DIR_DEFAULT))
    p3.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "d1r-instrument-pin.json"))
    p3.set_defaults(func=cmd_pin)

    p4 = sub.add_parser("per-check")
    p4.add_argument("--results-dir", default=None)
    p4.add_argument("--out", required=True)
    p4.add_argument("--check", action="store_true")
    p4.set_defaults(func=cmd_per_check)

    p5 = sub.add_parser("date-split")
    p5.add_argument("--d2-dir", required=True)
    p5.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "d1r-prereg.json"))
    p5.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "d1r-date-split.json"))
    p5.add_argument("--append-finding", default=None)
    p5.add_argument("--measured-utc-date", default=None)
    p5.set_defaults(func=cmd_date_split)

    p6 = sub.add_parser("pooling")
    p6.add_argument("--d2-dir", required=True)
    p6.add_argument("--ada-dir", required=True)
    p6.add_argument("--out", default=str(QUICK_DIR_DEFAULT / "d1r-pooling.json"))
    p6.set_defaults(func=cmd_pooling)

    p7 = sub.add_parser("instrument")
    p7.add_argument("--results-dir", required=True)
    p7.add_argument("--host", required=True)
    p7.add_argument("--eval-seeds", type=int, nargs="+", required=True)
    p7.add_argument("--sigma-eval", type=float, required=True)
    p7.add_argument("--out", required=True)
    p7.set_defaults(func=cmd_instrument)

    p8 = sub.add_parser("verdict")
    p8.add_argument("--prereg", required=True)
    p8.add_argument("--results-dir", required=True)
    p8.add_argument("--pooling", required=True)
    p8.add_argument("--gates", required=True)
    p8.add_argument("--check", action="store_true")
    p8.set_defaults(func=cmd_verdict)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
