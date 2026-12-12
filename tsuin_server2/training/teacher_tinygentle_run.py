"""260918-rk8 driver: GENTLE DPO (mkg's settled recipe) on 260917-njk's SFT adapters at
n in {16, 64}. See `260918-rk8-PREREG.md` for the pre-registration.

This module adds no training loop. Every GENTLE cell runs through
`teacher_polish_run._run_arm` UNCHANGED (M9 chain_check, M8 wire_m8, the q8i step-1 gate, M12
movement, M16 recipe-exact), exactly as q8i and mkg ran it. What rk8 adds, in entry-point order:

    rk8_approval_gate     G8, exit 5   -- structurally njk_approval_gate over rk8's own files.
    recipe_assert         exit 39      -- build_q8i_dpo_kwargs on the loaded prereg must equal
                                          expected_realised_dpo_kwargs, GPU-free, BEFORE any
                                          model load; a missing dpo_recipe block is caught and
                                          NAMED (njk's Correction 2 was a raw KeyError).
    option_gate           exit 39      -- gentle-x64 only if exposure_matched_option adopted it
                                          at approval, and only at an adopted rung.
    out-dir guard         exit 40      -- nothing is ever written under ~/out/njk.
    g0 (model-block aware) exit 2
    assert_sft_pin_nc     exit 3       -- per-(n, s) SFT adapter pin, before any model load.
    subset_sha_gate       exit 30      -- reused from teacher_fewshot_run.
    pairs_chain           exit 44      -- subset file sha == subset pin == SFT train-run's own
                                          config.pairs_sha256 == prereg sft_train_runs pin.
    M17                   exit 31      -- realised optimizer steps == ceil(n/4) (primary) or 64
                                          (gentle-x64); skipped only for a control run.
    trained_gate          exit 41      -- PS-8: GENTLE-DID-NOT-TRAIN is an instrument HALT.

    # A measured primary cell (run-rk8.sh Step 4):
    python -m training.teacher_tinygentle_run --arm gentle --rung 16 --seed 21 \\
        --quick-dir ~/rlvr-scratch/quick/260918-rk8-... --corpus <jo2 corpus> \\
        --init-adapter ~/out/njk/sft-n16-s21/adapter \\
        --sft-train-run ~/out/njk/sft-n16-s21/sft-n16-s21-train-run.json \\
        --out-dir ~/out/rk8/gentle-n16-s21 --run-name gentle-n16-s21
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from teacher_polish_run import build_q8i_dpo_kwargs  # noqa: E402
from teacher_fewshot_run import (  # noqa: E402
    expected_gentle_steps,
    subset_sha_gate,
    write_subset,
)

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260918-rk8-gentle-dpo-on-njk-sft-adapters-at-n-16-a"
JO2_CORPUS_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep" / "corpus"
APPROVAL_NAME = "260918-rk8-APPROVAL.json"
PREREG_NAME = "rk8-prereg.json"

EXIT_G0 = 2
EXIT_PIN = 3
EXIT_G8 = 5
EXIT_SUBSET = 30
EXIT_M17 = 31
EXIT_RECIPE = 39
EXIT_NJK_TREE = 40
EXIT_NOT_TRAINED = 41
EXIT_PAIRS_CHAIN = 44

LN2 = math.log(2)
ARMS = ("gentle", "gentle-x64")
X64_STEPS = 64
CONTROL_PREFIXES = ("ctl-", "smoke-")
NJK_OUT_DEFAULT = Path.home() / "out" / "njk"


def _log(msg: str) -> None:
    print(f"[teacher_tinygentle_run] {msg}", file=sys.stderr, flush=True)


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# =============================================================================
# G8 -- structurally njk_approval_gate, over 260918-rk8-APPROVAL.json / rk8-prereg.json
# =============================================================================


def rk8_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / APPROVAL_NAME
    if not approval_path.is_file():
        _log(f"G8 HALT: {approval_path} is missing -- refusing to run without the user's "
             "relayed approval.")
        raise SystemExit(EXIT_G8)
    approval = _load_json(approval_path)
    if not str(approval.get("approval_text") or "").strip():
        _log(f"G8 HALT: {approval_path} carries no approval_text.")
        raise SystemExit(EXIT_G8)
    prereg_path = quick_dir / PREREG_NAME
    if not prereg_path.is_file():
        _log(f"G8 HALT: {prereg_path} is missing.")
        raise SystemExit(EXIT_G8)
    actual_sha = _sha256_file(prereg_path)
    recorded_sha = approval.get("prereg_json_sha256")
    corrections = approval.get("corrections") or []
    corrected_shas = {c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)}
    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        _log(f"G8 HALT: {PREREG_NAME} on disk hashes to {actual_sha!r}, which matches neither the "
             f"approval ({recorded_sha!r}) nor any corrections[] entry "
             f"({sorted(s for s in corrected_shas if s)}).")
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        _log(f"G8: running under prereg Correction #{matching.get('id')} ({matching.get('title')!r}), "
             f"approved via: {matching.get('user_choice_verbatim')!r}")
    return approval


# =============================================================================
# recipe-assert (exit 39) -- GPU-free, before any model load
# =============================================================================


def realised_gentle_kwargs(prereg: Dict[str, Any], seed: int, out_dir: Path | str,
                           max_steps: Optional[int] = None) -> Dict[str, Any]:
    """The kwargs `_run_arm` will hand to DPOConfig for this cell (bf16=True,
    use_reentrant=False, exactly the call recorded in expected_realised_dpo_kwargs.call).
    A missing prereg block is caught and NAMED, never a raw KeyError traceback."""
    try:
        return build_q8i_dpo_kwargs(prereg, "gentle", seed, out_dir, True, False, max_steps)
    except KeyError as exc:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): the prereg lacks block/key {exc.args[0]!r} "
             "that teacher_polish_run.build_q8i_dpo_kwargs reads (njk Correction 2's failure "
             "mode: a prereg without a top-level dpo_recipe cannot resolve the GENTLE recipe).")
        raise SystemExit(EXIT_RECIPE)


def recipe_assert(prereg: Dict[str, Any], seed: int = 21) -> Dict[str, Any]:
    """Resolves the GENTLE recipe from `prereg` through the REAL builder and requires it to
    equal `expected_realised_dpo_kwargs.kwargs` with the per-cell keys replaced by "per-cell".
    Exit 39 on any difference or missing block."""
    import tempfile

    expected_block = prereg.get("expected_realised_dpo_kwargs")
    if not isinstance(expected_block, dict) or "kwargs" not in expected_block:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): prereg lacks expected_realised_dpo_kwargs.kwargs")
        raise SystemExit(EXIT_RECIPE)
    per_cell = set(expected_block.get("per_cell_keys") or ())
    with tempfile.TemporaryDirectory(prefix="rk8-recipe-") as scratch:
        kw = realised_gentle_kwargs(prereg, seed, scratch)
    realised = {k: ("per-cell" if k in per_cell else v) for k, v in kw.items()}
    if realised != expected_block["kwargs"]:
        diff = sorted(k for k in set(realised) | set(expected_block["kwargs"])
                      if realised.get(k) != expected_block["kwargs"].get(k))
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): realised GENTLE kwargs differ from "
             f"expected_realised_dpo_kwargs at {diff}: realised={ {k: realised.get(k) for k in diff} } "
             f"expected={ {k: expected_block['kwargs'].get(k) for k in diff} }")
        raise SystemExit(EXIT_RECIPE)
    if kw.get("seed") != seed or kw.get("data_seed") != seed:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): seed/data_seed != subset seed {seed}")
        raise SystemExit(EXIT_RECIPE)
    return kw


# =============================================================================
# option gate (exit 39)
# =============================================================================


def adopted_option(prereg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    opt = prereg.get("exposure_matched_option") or {}
    if not opt.get("adopted"):
        return None
    variant = opt.get("adopted_variant")
    if variant not in ("B", "C") or variant not in opt:
        _log(f"OPTION HALT (exit {EXIT_RECIPE}): adopted=true but adopted_variant={variant!r}")
        raise SystemExit(EXIT_RECIPE)
    return {"variant": variant, **opt[variant]}


def option_gate(prereg: Dict[str, Any], arm: str, rung: Optional[int]) -> Optional[int]:
    """Returns the max_steps the arm runs at: None for primary GENTLE, 64 for gentle-x64.
    gentle-x64 is refused (exit 39) unless the user adopted an option at approval that names
    this rung."""
    if arm == "gentle":
        return None
    if arm != "gentle-x64":
        _log(f"OPTION HALT (exit {EXIT_RECIPE}): unknown arm {arm!r}")
        raise SystemExit(EXIT_RECIPE)
    opt = adopted_option(prereg)
    if opt is None:
        _log(f"OPTION HALT (exit {EXIT_RECIPE}): gentle-x64 requested but "
             "exposure_matched_option.adopted is false -- an option may only be added at approval.")
        raise SystemExit(EXIT_RECIPE)
    if rung not in opt.get("rungs", []):
        _log(f"OPTION HALT (exit {EXIT_RECIPE}): gentle-x64 at n={rung} is outside the adopted "
             f"variant {opt['variant']}'s rungs {opt.get('rungs')}.")
        raise SystemExit(EXIT_RECIPE)
    steps = int(opt.get("max_steps", 0))
    if steps != X64_STEPS or prereg.get("step_schedule", {}).get("gentle_x64_option") != X64_STEPS:
        _log(f"OPTION HALT (exit {EXIT_RECIPE}): adopted max_steps {steps} != {X64_STEPS}")
        raise SystemExit(EXIT_RECIPE)
    return X64_STEPS


# =============================================================================
# out-dir guard (exit 40)
# =============================================================================


def _is_under(path: Path | str, root: Path | str) -> bool:
    p = Path(os.path.realpath(os.path.expanduser(str(path))))
    r = Path(os.path.realpath(os.path.expanduser(str(root))))
    return p == r or r in p.parents


def assert_not_under_njk(paths: Sequence[Path | str], njk_out: Path | str = NJK_OUT_DEFAULT) -> None:
    bad = [str(p) for p in paths if p is not None and _is_under(p, njk_out)]
    if bad:
        _log(f"NJK-TREE HALT (exit {EXIT_NJK_TREE}): {bad} resolve under the READ-ONLY {njk_out}; "
             "every rk8 output goes to ~/out/rk8.")
        raise SystemExit(EXIT_NJK_TREE)


# =============================================================================
# G0, model-block aware
# =============================================================================


def g0_rk8(prereg: Dict[str, Any]) -> Dict[str, Any]:
    """rk8-prereg.json carries mkg's `model` block (njk's lacked one, so njk injected it). A
    prereg without `model.base_model` is a contract failure (39), not something to patch."""
    base = (prereg.get("model") or {}).get("base_model")
    if not base:
        _log(f"G0 HALT (exit {EXIT_RECIPE}): prereg lacks model.base_model")
        raise SystemExit(EXIT_RECIPE)
    from teacher_dpo_run import g0_env_check

    return g0_env_check(prereg)


# =============================================================================
# SFT pin (exit 3) and pairs chain (exit 44)
# =============================================================================


def assert_sft_pin_nc(adapter_dir: Path | str, n: int, seed: int, prereg: Dict[str, Any]) -> str:
    """The on-box adapter_model.safetensors sha256 must equal sft_adapter_pins[n][seed] --
    resolved by (n, s), because njk trains one adapter per rung per seed."""
    path = Path(adapter_dir) / "adapter_model.safetensors"
    pin = (prereg.get("sft_adapter_pins") or {}).get(str(n), {}).get(str(seed))
    if pin is None:
        _log(f"SFT-PIN HALT (exit {EXIT_PIN}): no pin for n={n} seed={seed}")
        raise SystemExit(EXIT_PIN)
    if not path.is_file():
        _log(f"SFT-PIN HALT (exit {EXIT_PIN}): {path} does not exist")
        raise SystemExit(EXIT_PIN)
    actual = _sha256_file(path)
    if actual != pin.get("adapter_sha256"):
        _log(f"SFT-PIN HALT (exit {EXIT_PIN}): sft-n{n}-s{seed} adapter sha256 {actual!r} != "
             f"pinned {pin.get('adapter_sha256')!r}")
        raise SystemExit(EXIT_PIN)
    return actual


def pairs_chain(subset_path: Path | str, sft_train_run_path: Path | str, n: int, seed: int,
                prereg: Dict[str, Any]) -> Dict[str, str]:
    """D-04: the DPO pairs for (n, s) are exactly the pairs SFT(n, s) trained on. The regenerated
    subset file's sha must equal the prereg subset pin, the SFT train-run's own
    config.pairs_sha256, and the prereg's sft_train_runs pin; the train-run file itself must
    re-hash to its pin and name the pinned adapter."""
    problems: List[str] = []
    subset_sha = _sha256_file(subset_path)
    sub_pin = (prereg.get("subsets") or {}).get(str(n), {}).get(str(seed), {}).get("pairs_file_sha256")
    tr_pin = (prereg.get("sft_train_runs") or {}).get(str(n), {}).get(str(seed)) or {}
    trp = Path(sft_train_run_path)
    if not trp.is_file():
        problems.append(f"SFT train-run {trp} does not exist")
        train_run: Dict[str, Any] = {}
        tr_file_sha = None
    else:
        tr_file_sha = _sha256_file(trp)
        train_run = _load_json(trp)
    tr_pairs = (train_run.get("config") or {}).get("pairs_sha256")
    if subset_sha != sub_pin:
        problems.append(f"subset file sha {subset_sha} != prereg subsets pin {sub_pin}")
    if tr_pairs != subset_sha:
        problems.append(f"SFT train-run config.pairs_sha256 {tr_pairs} != subset file sha {subset_sha}")
    if tr_pin.get("pairs_sha256") != subset_sha:
        problems.append(f"prereg sft_train_runs pairs_sha256 {tr_pin.get('pairs_sha256')} != {subset_sha}")
    if tr_file_sha is not None and tr_file_sha != tr_pin.get("file_sha256"):
        problems.append(f"SFT train-run file sha {tr_file_sha} != pinned {tr_pin.get('file_sha256')}")
    adapter_pin = (prereg.get("sft_adapter_pins") or {}).get(str(n), {}).get(str(seed), {}).get("adapter_sha256")
    if train_run and train_run.get("adapter_sha256") != adapter_pin:
        problems.append(f"SFT train-run adapter_sha256 {train_run.get('adapter_sha256')} != adapter pin {adapter_pin}")
    if problems:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}) n={n} seed={seed}: " + "; ".join(problems))
        raise SystemExit(EXIT_PAIRS_CHAIN)
    return {"subset_file_sha256": subset_sha, "sft_train_run_sha256": tr_file_sha or ""}


# =============================================================================
# M17 + TRAINED gate (PS-8, exit 41)
# =============================================================================


def realised_steps(run_json: Dict[str, Any]) -> Optional[int]:
    history = run_json.get("log_history") or []
    if not history:
        return None
    step = history[-1].get("step")
    return int(step) if step is not None else None


def assert_steps(run_json: Dict[str, Any], expected: int) -> None:
    got = realised_steps(run_json)
    if got != expected:
        _log(f"M17-STEPS HALT (exit {EXIT_M17}): realised {got} optimizer steps, expected {expected}")
        raise SystemExit(EXIT_M17)


def _train_rows(history: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per-step DPO log rows (they carry loss AND rewards/margins); the final summary row
    (train_loss, train_runtime) is excluded."""
    return [e for e in history if "loss" in e and "rewards/margins" in e and "step" in e]


def trained_gate(run_json: Dict[str, Any], kind: str, expected_steps: Optional[int],
                 prereg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """PS-8. `kind` is "primary" / "x64" (full gate) or "smoke" (step-1 ln2, step-2 loss below
    0.5*ln2 with margins > 0, M12 moved; M17 not asserted). Returns the report; the caller
    exits 41 when report["pass"] is False. Never raises on missing telemetry: a missing key is a
    named failure."""
    tg = (prereg or {}).get("trained_gate") or {}
    s1 = tg.get("step1") or {}
    fin = tg.get("final_step") or {}
    loss_tol = s1.get("abs_loss_minus_ln2_max", 1e-3)
    margin_tol = s1.get("abs_margins_max", 0.01)
    loss_max = fin.get("loss_max", 0.5 * LN2)
    margins_gt = fin.get("margins_gt", 0.0)
    acc_gt = fin.get("accuracies_gt", 0.5)

    history = run_json.get("log_history") or []
    rows = _train_rows(history)
    failures: List[str] = []

    step1 = next((r for r in rows if r.get("step") == 1), None)
    if step1 is None:
        failures.append("no step-1 log row with loss and rewards/margins")
    else:
        if abs(step1["loss"] - LN2) > loss_tol:
            failures.append(f"step-1 loss {step1['loss']} not within {loss_tol} of ln2")
        if abs(step1["rewards/margins"]) > margin_tol:
            failures.append(f"step-1 rewards/margins {step1['rewards/margins']} outside +/-{margin_tol}")

    final = rows[-1] if rows else None
    if kind == "smoke":
        step2 = next((r for r in rows if r.get("step") == 2), None)
        if step2 is None:
            failures.append("smoke: no step-2 log row")
        else:
            if not step2["loss"] < 0.5 * LN2:
                failures.append(f"smoke: step-2 loss {step2['loss']} not below 0.5*ln2")
            if not step2["rewards/margins"] > 0:
                failures.append(f"smoke: step-2 rewards/margins {step2['rewards/margins']} not > 0")
    else:
        if final is None or final is step1 and len(rows) < 2:
            failures.append("no final-step log row beyond step 1")
        else:
            if not final["loss"] <= loss_max:
                failures.append(f"final-step loss {final['loss']} > {loss_max}")
            if not final["rewards/margins"] > margins_gt:
                failures.append(f"final-step rewards/margins {final['rewards/margins']} not > {margins_gt}")
            acc = final.get("rewards/accuracies")
            if acc is None or not acc > acc_gt:
                failures.append(f"final-step rewards/accuracies {acc} not > {acc_gt}")
        got = realised_steps(run_json)
        if expected_steps is None or got != expected_steps:
            failures.append(f"realised steps {got} != expected {expected_steps}")

    movement = run_json.get("movement") or {}
    if not (movement.get("max_abs_delta") or 0.0) > 0.0:
        failures.append(f"M12 max_abs_delta {movement.get('max_abs_delta')} not > 0")

    summary = next((e for e in reversed(history) if "train_loss" in e), {})
    beta = ((run_json.get("recipe") or {}).get("realised") or {}).get("beta")
    ref = (prereg or {}).get("telemetry_reference") or {}
    denom = ref.get("exposure_ratio_denominator")
    fm = final.get("rewards/margins") if final else None
    telemetry = {
        "step1_row": step1,
        "final_step": final.get("step") if final else None,
        "final_loss": final.get("loss") if final else None,
        "final_margins": fm,
        "final_margins_over_beta": (fm / beta) if (fm is not None and beta) else None,
        "final_accuracies": final.get("rewards/accuracies") if final else None,
        "train_loss": summary.get("train_loss"),
        "train_runtime": summary.get("train_runtime"),
        "realised_steps": realised_steps(run_json),
        "sum_logged_lr": sum(r.get("learning_rate", 0.0) for r in rows),
        "movement_max_abs_delta": movement.get("max_abs_delta"),
        "movement_mean_abs_delta": movement.get("mean_abs_delta"),
        "cuda_peak": run_json.get("vram"),
        "exposure_ratio": (fm / denom) if (fm is not None and denom) else None,
        "exposure_ratio_note": "final margins / q8i gentle-s11 step-64 margins (descriptive only)",
    }
    return {"kind": kind, "expected_steps": expected_steps, "pass": not failures,
            "failures": failures, "telemetry": telemetry}


# =============================================================================
# run-name discipline
# =============================================================================


def is_control_run(run_name: str) -> bool:
    return run_name.startswith(CONTROL_PREFIXES)


def measured_run_name(arm: str, n: int, seed: int) -> str:
    return f"{'gentle' if arm == 'gentle' else 'x64'}-n{n}-s{seed}"


def check_run_name(args: argparse.Namespace) -> str:
    """Returns the gate kind: "primary", "x64" or "smoke"/"control". A measured run-name must be
    exactly gentle-n{n}-s{s} / x64-n{n}-s{s} and refuses every debug switch."""
    if is_control_run(args.run_name):
        if args.smoke_max_steps is None:
            raise SystemExit(f"control run {args.run_name!r} requires --smoke-max-steps")
        return "smoke"
    want = measured_run_name(args.arm, args.rung, args.seed)
    if args.run_name != want:
        raise SystemExit(f"measured run-name must be {want!r}, got {args.run_name!r} "
                         f"(control runs start with {CONTROL_PREFIXES})")
    if args.smoke_max_steps is not None or args.m8_negative_control is not None:
        raise SystemExit("--smoke-max-steps / --m8-negative-control are control-only; "
                         f"refused for measured run {args.run_name!r}")
    return "primary" if args.arm == "gentle" else "x64"


# =============================================================================
# main
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="260918-rk8 GENTLE runner")
    ap.add_argument("--probe", action="store_true",
                    help="G8 + recipe-assert only, then exit 0 (run-rk8.sh Step 0)")
    ap.add_argument("--arm", default="gentle", choices=ARMS)
    ap.add_argument("--layers", default="12-15")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--rung", type=int, default=None)
    ap.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--sft-train-run", default=None)
    ap.add_argument("--njk-out", default=str(NJK_OUT_DEFAULT), help="the READ-ONLY njk output root")
    ap.add_argument("--smoke-max-steps", type=int, default=None, help="control runs only")
    ap.add_argument("--m8-negative-control", default=None,
                    choices=("perturb-ref", "perturb-ref-after-check"), help="control runs only")
    ap.add_argument("--host", default=None)
    return ap


def rk8_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(list(sys.argv[1:]) if argv is None else list(argv))

    quick_dir = Path(args.quick_dir)
    approval = rk8_approval_gate(quick_dir)
    prereg = _load_json(quick_dir / PREREG_NAME)
    recipe_assert(prereg)
    if args.probe:
        print("[teacher_tinygentle_run] probe OK: G8 approval + recipe-assert", flush=True)
        return 0

    missing = [f for f, v in (("--seed", args.seed), ("--rung", args.rung), ("--out-dir", args.out_dir),
                              ("--run-name", args.run_name), ("--init-adapter", args.init_adapter),
                              ("--sft-train-run", args.sft_train_run)) if v is None]
    if missing:
        ap.error(f"required for a training run: {', '.join(missing)}")

    arm_max_steps = option_gate(prereg, args.arm, args.rung)
    kind = check_run_name(args)
    assert_not_under_njk([args.out_dir], args.njk_out)
    g0_rk8(prereg)

    host = args.host or socket.gethostname()
    n, seed = args.rung, args.seed
    assert_sft_pin_nc(args.init_adapter, n, seed, prereg)

    out_dir = Path(args.out_dir)
    scratch_dir = out_dir / "_rk8_scratch"
    subset_path = scratch_dir / f"subset-n{n}-s{seed}.json"
    subset = write_subset(n, seed, Path(args.corpus) / "pairs-train.json", subset_path)
    subset_sha_gate(subset_path, n, seed, prereg)
    chain = pairs_chain(subset_path, args.sft_train_run, n, seed, prereg)
    rows = subset["pairs"]
    if len(rows) != n:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}): subset carries {len(rows)} pairs, expected {n}")
        raise SystemExit(EXIT_PAIRS_CHAIN)

    max_steps = args.smoke_max_steps if kind == "smoke" else arm_max_steps
    expected = None if kind == "smoke" else (X64_STEPS if kind == "x64" else expected_gentle_steps(n))

    import dpo_envelope_run as _der
    import local_pipeline as _lp
    from dpo_envelope_run import _parse_layers
    from teacher_dpo_run import resolve_rank, template_gate
    from teacher_mech_eval import assert_pinned_render, current_now_calls, install_date_pin
    from teacher_polish_run import _run_arm

    layers = _parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)
    pin_date = prereg["date_pin"]["pinned_date"]

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    _log(f"arm={args.arm} kind={kind} n={n} seed={seed} max_steps={max_steps} expected_steps={expected} "
         f"layers={args.layers} rank={rank} device={device} bf16={bf16_flag} host={host}")
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "campaign": "260918-rk8", "arm": args.arm, "kind": kind, "rung": n, "layers": layers,
            "layers_arg": args.layers, "rank": rank, "alpha": 2 * rank, "seed": seed, "data_seed": seed,
            "device": device, "bf16": bf16_flag, "host": host,
            "pairs_sha256": _der._sha256_of(str(subset_path)), "max_steps": max_steps,
            "expected_optimizer_steps": expected,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "init_adapter": str(args.init_adapter), "sft_train_run": str(args.sft_train_run),
            "pairs_chain": chain,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "rendered_first_prompt": rendered_first_prompt,
    }
    arm_args = SimpleNamespace(
        arm="gentle", seed=seed, init_adapter=str(args.init_adapter),
        sft_train_run=str(args.sft_train_run), max_steps=max_steps,
        m8_negative_control=args.m8_negative_control,
    )
    out_json_path = out_dir / f"{args.run_name}-train-run.json"
    try:
        _run_arm(arm_args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                 out_dir / "adapter", bf16_flag, device, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
        _log(f"wrote {out_json_path}")

    if kind != "smoke":
        assert_steps(run_json, expected)
    report = trained_gate(run_json, kind, expected, prereg)
    (out_dir / "trained-gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["pass"]:
        _log(f"GENTLE-DID-NOT-TRAIN HALT (exit {EXIT_NOT_TRAINED}): {report['failures']}")
        return EXIT_NOT_TRAINED
    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    _log("mechanism observables OK; TRAINED gate PASS.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    return rk8_main(argv)


if __name__ == "__main__":
    sys.exit(main())
