"""260919-cfq driver: GENTLE / GENTLE-X64 vs SFT at n=64 with 8 seeds (21-24 reused by hash,
25-28 new, each on a freshly minted SFT adapter). See `260919-cfq-PREREG.md`.

This module adds no training loop. A new SFT cell runs through `teacher_mech_run._run_sft_stage`
UNCHANGED (njk's `sft_recipe`); every arm cell runs through `teacher_polish_run._run_arm`
UNCHANGED (M9 chain_check, M8 wire_m8, the q8i step-1 gate, M12 movement), exactly as rk8 ran
it. What cfq adds, in entry-point order:

    cfq_approval_gate     G8, exit 5    -- APPROVAL.json quotes the user; the prereg JSON / MD /
                                           CONTEXT sha256 match it (or a corrections[] entry),
                                           and design_options.adopted == option_chosen.
    sft_recipe_assert     exit 39       -- sft_kwargs_from_prereg == expected_realised_sft_kwargs,
                                           GPU-free, BEFORE any model load; a missing sft_recipe
                                           block is caught and NAMED.
    dpo_recipe_assert     exit 39       -- gentle via teacher_tinygentle_run.recipe_assert; x64
                                           against expected_realised_dpo_kwargs_x64.
    arm_gate              exit 39       -- the arm must be in the ADOPTED arm plan.
    readonly guard        exit 40       -- nothing is ever written under ~/out/njk or ~/out/rk8.
    host/seed-block       exit 3        -- the seed must be in the ADOPTED new-seed map for host.
    g0                    exit 2 / 39
    minted-pin resolve    exit 3        -- assert_resolved_sft_pin(adapter, seed, {}, pins): the
                                           EMPTY prereg forces the minted file.
    subset_sha_gate       exit 30
    pairs chain           exit 44       -- subset sha == prereg pin == SFT train-run
                                           config.pairs_sha256; train-run adapter_sha256 == pin.
    M4 / M17              exit 13 / 31
    SFT-TRAINED / TRAINED exit 41       -- both records written with the gates' serializer
                                           (trailing newline; rk8 anomaly 1) + interpreter.

    # run-cfq.sh Step 4 (per new seed, seed-major):
    python -m training.teacher_cfq_run --stage sft --seed 25 --out-dir ~/out/cfq/sft-n64-s25 \\
        --run-name sft-n64-s25
    python -m training.teacher_cfq_run --mint --seed 25 --init-adapter ~/out/cfq/sft-n64-s25/adapter \\
        --sft-train-run ~/out/cfq/sft-n64-s25/sft-n64-s25-train-run.json
    python -m training.teacher_cfq_run --arm gentle-x64 --seed 25 \\
        --init-adapter ~/out/cfq/sft-n64-s25/adapter \\
        --sft-train-run ~/out/cfq/sft-n64-s25/sft-n64-s25-train-run.json \\
        --out-dir ~/out/cfq/x64-n64-s25 --run-name x64-n64-s25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_tinygentle_run as tgr  # noqa: E402  (read-only import)
from teacher_tinygentle_gates import _dumps as gates_dumps  # noqa: E402  (the gates' serializer)
from teacher_fewshot_run import subset_sha_gate, write_subset  # noqa: E402
from teacher_mech_run import sft_kwargs_from_prereg  # noqa: E402
from teacher_settle_run import assert_resolved_sft_pin, mint_sft_pin  # noqa: E402

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260919-cfq-gentle-vs-sft-at-n-64-with-8-seeds"
JO2_CORPUS_DIR_DEFAULT = tgr.JO2_CORPUS_DIR_DEFAULT
APPROVAL_NAME = "260919-cfq-APPROVAL.json"
PREREG_NAME = "cfq-prereg.json"
PREREG_MD_NAME = "260919-cfq-PREREG.md"
CONTEXT_MD_NAME = "260919-cfq-CONTEXT.md"
CAMPAIGN = "260919-cfq"

EXIT_G0 = 2
EXIT_PIN = 3
EXIT_G8 = 5
EXIT_M4 = 13
EXIT_SUBSET = 30
EXIT_M17 = 31
EXIT_RECIPE = 39
EXIT_READONLY_TREE = 40
EXIT_NOT_TRAINED = 41
EXIT_PAIRS_CHAIN = 44

RUNG = 64
LN2 = math.log(2)
ARMS = ("gentle", "gentle-x64")
ARM_PLAN_ARMS = {"XG": ("gentle-x64", "gentle"), "X": ("gentle-x64",), "G": ("gentle",)}
CONTROL_PREFIXES = ("ctl-", "smoke-")
OUT_ROOT_DEFAULT = Path.home() / "out" / "cfq"
READONLY_ROOTS_DEFAULT = (Path.home() / "out" / "njk", Path.home() / "out" / "rk8")
SFT_TRAINED_WINDOW = 8
SFT_TRAINED_MAX_RATIO = 0.9


def _log(msg: str) -> None:
    print(f"[teacher_cfq_run] {msg}", file=sys.stderr, flush=True)


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmean(xs: Sequence[float]) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs)


# =============================================================================
# Records: the gates' serializer + the interpreter (D-13; rk8 anomalies 1 and 2)
# =============================================================================


def interpreter_block() -> Dict[str, str]:
    """What every cfq record states about the interpreter that produced it. Only the version is
    recorded (the box venv and the Mac .venv310 are both 3.12.13 at different paths); a --check
    under a different version exits 45, named."""
    return {"python_version": platform.python_version(), "implementation": platform.python_implementation()}


def with_interpreter(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(data)
    out["interpreter"] = interpreter_block()
    return out


def write_record(path: Path | str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Writes `data` + the interpreter block with teacher_tinygentle_gates._dumps (indent 2,
    ensure_ascii False, trailing newline) -- byte-identical to what `teacher_cfq_gates ... --check`
    recomputes."""
    rec = with_interpreter(data)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(gates_dumps(rec), encoding="utf-8")
    return rec


# =============================================================================
# G8 (exit 5)
# =============================================================================


def cfq_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / APPROVAL_NAME
    if not approval_path.is_file():
        _log(f"G8 HALT: {approval_path} is missing -- refusing to run without the user's relayed approval.")
        raise SystemExit(EXIT_G8)
    approval = _load_json(approval_path)
    if not str(approval.get("approval_text") or "").strip():
        _log(f"G8 HALT: {approval_path} carries no approval_text.")
        raise SystemExit(EXIT_G8)
    corrections = [c for c in (approval.get("corrections") or []) if isinstance(c, dict)]
    checks = ((PREREG_NAME, "prereg_json_sha256", "corrected_prereg_json_sha256"),
              (PREREG_MD_NAME, "prereg_md_sha256", "corrected_prereg_md_sha256"),
              (CONTEXT_MD_NAME, "context_md_sha256", "corrected_context_md_sha256"))
    for name, key, ckey in checks:
        path = quick_dir / name
        if not path.is_file():
            _log(f"G8 HALT: {path} is missing.")
            raise SystemExit(EXIT_G8)
        actual = _sha256_file(path)
        allowed = {approval.get(key)} | {c.get(ckey) for c in corrections if c.get(ckey)}
        if actual not in allowed:
            _log(f"G8 HALT: {name} on disk hashes to {actual!r}, which matches neither the approval "
                 f"({approval.get(key)!r}) nor any corrections[] entry.")
            raise SystemExit(EXIT_G8)
    prereg = _load_json(quick_dir / PREREG_NAME)
    chosen = approval.get("option_chosen") or {}
    adopted = (prereg.get("design_options") or {}).get("adopted") or {}
    if (adopted.get("arm_plan"), adopted.get("inference")) != (chosen.get("arm_plan"), chosen.get("inference")) \
            or not chosen.get("arm_plan") or not chosen.get("inference"):
        _log(f"G8 HALT: design_options.adopted ({adopted.get('arm_plan')!r}, {adopted.get('inference')!r}) != "
             f"APPROVAL option_chosen ({chosen.get('arm_plan')!r}, {chosen.get('inference')!r}).")
        raise SystemExit(EXIT_G8)
    return approval


def adopted(prereg: Dict[str, Any]) -> Dict[str, Any]:
    ad = (prereg.get("design_options") or {}).get("adopted")
    if not isinstance(ad, dict) or ad.get("arm_plan") not in ARM_PLAN_ARMS or not ad.get("inference"):
        _log(f"ADOPTED HALT (exit {EXIT_RECIPE}): design_options.adopted is {ad!r}")
        raise SystemExit(EXIT_RECIPE)
    return ad


# =============================================================================
# recipe asserts (exit 39) -- GPU-free, before any model load
# =============================================================================


def _mask(kw: Dict[str, Any], per_cell: Sequence[str]) -> Dict[str, Any]:
    return {k: ("per-cell" if k in set(per_cell) else v) for k, v in kw.items()}


def sft_recipe_assert(prereg: Dict[str, Any], seed: int = 25) -> Dict[str, Any]:
    """sft_kwargs_from_prereg(prereg, seed, <scratch>, True, False, None) with the per-cell keys
    masked must equal expected_realised_sft_kwargs.kwargs. A missing block is NAMED (exit 39)."""
    exp = prereg.get("expected_realised_sft_kwargs")
    if not isinstance(exp, dict) or "kwargs" not in exp:
        _log(f"SFT-RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): prereg lacks expected_realised_sft_kwargs.kwargs")
        raise SystemExit(EXIT_RECIPE)
    try:
        with tempfile.TemporaryDirectory(prefix="cfq-sft-recipe-") as scratch:
            kw = sft_kwargs_from_prereg(prereg, seed, scratch, True, False, None)
    except KeyError as exc:
        _log(f"SFT-RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): the prereg lacks block/key {exc.args[0]!r} that "
             "teacher_mech_run.sft_kwargs_from_prereg reads (a prereg without a top-level sft_recipe cannot "
             "resolve njk's SFT recipe).")
        raise SystemExit(EXIT_RECIPE)
    realised = _mask(kw, exp.get("per_cell_keys") or ())
    if realised != exp["kwargs"]:
        diff = sorted(k for k in set(realised) | set(exp["kwargs"]) if realised.get(k) != exp["kwargs"].get(k))
        _log(f"SFT-RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): realised SFT kwargs differ at {diff}: "
             f"realised={ {k: realised.get(k) for k in diff} } expected={ {k: exp['kwargs'].get(k) for k in diff} }")
        raise SystemExit(EXIT_RECIPE)
    if kw.get("seed") != seed or kw.get("data_seed") != seed:
        _log(f"SFT-RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): seed/data_seed != subset seed {seed}")
        raise SystemExit(EXIT_RECIPE)
    return kw


def dpo_recipe_assert(prereg: Dict[str, Any], arm: str, seed: int = 25) -> Dict[str, Any]:
    """gentle: teacher_tinygentle_run.recipe_assert (vs expected_realised_dpo_kwargs). gentle-x64:
    realised_gentle_kwargs(..., max_steps=64) vs expected_realised_dpo_kwargs_x64. Exit 39."""
    if arm == "gentle":
        return tgr.recipe_assert(prereg, seed)
    if arm != "gentle-x64":
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): unknown arm {arm!r}")
        raise SystemExit(EXIT_RECIPE)
    exp = prereg.get("expected_realised_dpo_kwargs_x64")
    if not isinstance(exp, dict) or "kwargs" not in exp:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): prereg lacks expected_realised_dpo_kwargs_x64.kwargs")
        raise SystemExit(EXIT_RECIPE)
    steps = (prereg.get("step_schedule") or {}).get("x64")
    if steps != 64:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): step_schedule.x64 = {steps!r}, expected 64")
        raise SystemExit(EXIT_RECIPE)
    with tempfile.TemporaryDirectory(prefix="cfq-x64-recipe-") as scratch:
        kw = tgr.realised_gentle_kwargs(prereg, seed, scratch, max_steps=steps)
    realised = _mask(kw, exp.get("per_cell_keys") or ())
    if realised != exp["kwargs"]:
        diff = sorted(k for k in set(realised) | set(exp["kwargs"]) if realised.get(k) != exp["kwargs"].get(k))
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): realised X64 kwargs differ from "
             f"expected_realised_dpo_kwargs_x64 at {diff}")
        raise SystemExit(EXIT_RECIPE)
    if kw.get("seed") != seed or kw.get("data_seed") != seed:
        _log(f"RECIPE-ASSERT HALT (exit {EXIT_RECIPE}): seed/data_seed != subset seed {seed}")
        raise SystemExit(EXIT_RECIPE)
    return kw


def arm_gate(prereg: Dict[str, Any], arm: str) -> Optional[int]:
    """The arm must be in the ADOPTED arm plan (exit 39). Returns the arm's max_steps: None for
    gentle (1 epoch = 16 steps at n=64), 64 for gentle-x64."""
    plan = adopted(prereg)["arm_plan"]
    if arm not in ARM_PLAN_ARMS[plan]:
        _log(f"ARM HALT (exit {EXIT_RECIPE}): arm {arm!r} is not in the adopted arm plan {plan} "
             f"({ARM_PLAN_ARMS[plan]}); an arm may only be added at approval.")
        raise SystemExit(EXIT_RECIPE)
    return 64 if arm == "gentle-x64" else None


def expected_arm_steps(prereg: Dict[str, Any], arm: str) -> int:
    ss = prereg["step_schedule"]
    return int(ss["x64"] if arm == "gentle-x64" else ss["gentle"])


# =============================================================================
# guards: read-only trees (40), host/seed-block (3)
# =============================================================================


def _is_under(path: Path | str, root: Path | str) -> bool:
    p = Path(os.path.realpath(os.path.expanduser(str(path))))
    r = Path(os.path.realpath(os.path.expanduser(str(root))))
    return p == r or r in p.parents


def assert_not_readonly(paths: Sequence[Optional[Path | str]],
                        roots: Sequence[Path | str] = READONLY_ROOTS_DEFAULT) -> None:
    bad = [str(p) for p in paths if p is not None and any(_is_under(p, r) for r in roots)]
    if bad:
        _log(f"READ-ONLY-TREE HALT (exit {EXIT_READONLY_TREE}): {bad} resolve under a READ-ONLY root "
             f"{[str(r) for r in roots]}; every cfq output goes to ~/out/cfq.")
        raise SystemExit(EXIT_READONLY_TREE)


def new_seeds_for(prereg: Dict[str, Any], host: str) -> List[int]:
    return [int(s) for s in (adopted(prereg).get("seed_map") or {}).get("new", {}).get(host, [])]


def assert_seed_block(prereg: Dict[str, Any], host: str, seed: int) -> None:
    seeds = new_seeds_for(prereg, host)
    if int(seed) not in seeds:
        _log(f"SEED-BLOCK HALT (exit {EXIT_PIN}): seed {seed} is not in the adopted new-seed map for "
             f"{host} ({seeds}).")
        raise SystemExit(EXIT_PIN)


def default_pins_path(host: str, out_root: Path | str = OUT_ROOT_DEFAULT) -> Path:
    return Path(out_root) / "pins" / f"cfq-sft-pins-n{RUNG}-{host}.json"


# =============================================================================
# minted pin (3) and the new-seed pairs chain (44)
# =============================================================================


def resolve_minted_pin(adapter_dir: Path | str, seed: int, pins_path: Path | str) -> str:
    """The EMPTY prereg argument forces teacher_settle_run.resolve_sft_pin to the minted file,
    whatever any prereg carries (exit 3 when unminted or when the adapter moved)."""
    return assert_resolved_sft_pin(adapter_dir, seed, {}, pins_path)


def pairs_chain(subset_path: Path | str, sft_train_run_path: Path | str, seed: int, prereg: Dict[str, Any],
                minted_sha: str) -> Dict[str, str]:
    """D-04: subset file sha == prereg subsets pin == the SFT train-run's own config.pairs_sha256,
    and the train-run's adapter_sha256 == the minted pin (== the init adapter). Exit 44."""
    problems: List[str] = []
    subset_sha = _sha256_file(subset_path)
    pin = (prereg.get("subsets") or {}).get(str(RUNG), {}).get(str(seed), {}).get("pairs_file_sha256")
    trp = Path(sft_train_run_path)
    train_run: Dict[str, Any] = _load_json(trp) if trp.is_file() else {}
    if not trp.is_file():
        problems.append(f"SFT train-run {trp} does not exist")
    tr_pairs = (train_run.get("config") or {}).get("pairs_sha256")
    if subset_sha != pin:
        problems.append(f"subset file sha {subset_sha} != prereg subsets pin {pin}")
    if tr_pairs != subset_sha:
        problems.append(f"SFT train-run config.pairs_sha256 {tr_pairs} != subset file sha {subset_sha}")
    if train_run and train_run.get("adapter_sha256") != minted_sha:
        problems.append(f"SFT train-run adapter_sha256 {train_run.get('adapter_sha256')} != minted pin {minted_sha}")
    if problems:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}) seed={seed}: " + "; ".join(problems))
        raise SystemExit(EXIT_PAIRS_CHAIN)
    return {"subset_file_sha256": subset_sha, "sft_train_run_sha256": _sha256_file(trp), "minted_sha256": minted_sha}


# =============================================================================
# SFT-TRAINED (PS-15) and DPO TRAINED (rk8 PS-8 verbatim) records
# =============================================================================


def sft_trained_report(train_run: Dict[str, Any], kind: str, prereg: Dict[str, Any]) -> Dict[str, Any]:
    """kind "measured": M4 (`_diff_failures` == [], exit 13), M17 (realised steps == 48, exit 31),
    loss rule mean(last 8 logged losses) <= 0.9 * mean(first 8) (exit 41). kind "smoke": M4 only.
    The first failing rule in that order names the exit. Mirrors cfq_prereg_check.sft_trained."""
    expected = int(prereg["step_schedule"]["sft"])
    rows = [r for r in train_run.get("log_history", []) if "loss" in r]
    realised = max((r.get("step", 0) for r in rows), default=0)
    failures: List[Dict[str, Any]] = []
    diff = train_run.get("_diff_failures", ["missing"])
    if diff != []:
        failures.append({"rule": "M4", "exit": EXIT_M4, "msg": f"_diff_failures = {diff!r}"})
    ratio = first = last = None
    if kind != "smoke":
        if realised != expected:
            failures.append({"rule": "M17", "exit": EXIT_M17, "msg": f"realised steps {realised} != {expected}"})
        w = SFT_TRAINED_WINDOW
        if len(rows) < 2 * w:
            failures.append({"rule": "loss", "exit": EXIT_NOT_TRAINED, "msg": f"only {len(rows)} logged losses"})
        else:
            first = _fmean([r["loss"] for r in rows[:w]])
            last = _fmean([r["loss"] for r in rows[-w:]])
            ratio = last / first
            if not ratio <= SFT_TRAINED_MAX_RATIO:
                failures.append({"rule": "loss", "exit": EXIT_NOT_TRAINED,
                                 "msg": f"mean(last {w}) / mean(first {w}) = {ratio} > {SFT_TRAINED_MAX_RATIO}"})
    summary = next((e for e in reversed(train_run.get("log_history") or []) if "train_runtime" in e), {})
    return {
        "campaign": CAMPAIGN, "gate": "SFT-TRAINED", "kind": kind, "expected_steps": None if kind == "smoke" else expected,
        "pass": not failures, "exit_code": failures[0]["exit"] if failures else 0, "failures": failures,
        "telemetry": {"realised_steps": realised, "n_logged_losses": len(rows), "loss_first8_mean": first,
                      "loss_last8_mean": last, "loss_ratio": ratio, "train_runtime": summary.get("train_runtime"),
                      "train_loss": summary.get("train_loss"), "adapter_sha256": train_run.get("adapter_sha256"),
                      "pairs_sha256": (train_run.get("config") or {}).get("pairs_sha256"),
                      "cuda_peak": train_run.get("vram")},
    }


def dpo_trained_report(train_run: Dict[str, Any], kind: str, prereg: Dict[str, Any]) -> Dict[str, Any]:
    """rk8's PS-8 TRAINED gate verbatim (teacher_tinygentle_run.trained_gate, unchanged). kind
    "primary" (GENTLE, 16 steps), "x64" (64 steps) or "smoke" (M17 not asserted)."""
    if kind == "smoke":
        expected = None
    elif kind == "x64":
        expected = int(prereg["step_schedule"]["x64"])
    elif kind == "primary":
        expected = int(prereg["step_schedule"]["gentle"])
    else:
        raise ValueError(f"unknown DPO TRAINED kind {kind!r}")
    return tgr.trained_gate(train_run, kind, expected, prereg)


# =============================================================================
# main
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="260919-cfq runner (SFT stage, mint, GENTLE / GENTLE-X64 arms)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="G8 + recipe asserts only, then exit 0 (Step 0)")
    mode.add_argument("--stage", default=None, choices=("sft",))
    mode.add_argument("--mint", action="store_true")
    mode.add_argument("--arm", default=None, choices=ARMS)
    ap.add_argument("--layers", default="12-15")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--sft-train-run", default=None)
    ap.add_argument("--pins-path", default=None, help="measured runs: the default ~/out/cfq/pins file only")
    ap.add_argument("--readonly-root", action="append", default=None,
                    help="READ-ONLY roots (default ~/out/njk and ~/out/rk8)")
    ap.add_argument("--smoke-max-steps", type=int, default=None, help="control runs only")
    ap.add_argument("--m8-negative-control", default=None, choices=("perturb-ref", "perturb-ref-after-check"),
                    help="control runs only")
    ap.add_argument("--control-prereg", default=None,
                    help="control runs only: a scratch prereg (e.g. a swapped subset pin) used AFTER G8")
    ap.add_argument("--host", default=None)
    return ap


def _kind(args: argparse.Namespace) -> str:
    """"smoke" for a control run (ctl-/smoke- prefix, requires --smoke-max-steps); otherwise the
    run-name must be the measured name and every control-only switch is refused."""
    name = args.run_name
    if name.startswith(CONTROL_PREFIXES):
        if args.smoke_max_steps is None:
            raise SystemExit(f"control run {name!r} requires --smoke-max-steps")
        return "smoke"
    if args.stage == "sft":
        want = f"sft-n{RUNG}-s{args.seed}"
        if name != want:
            raise SystemExit(f"measured SFT run-name must be {want!r}, got {name!r}")
        if args.smoke_max_steps is not None or args.m8_negative_control or args.control_prereg:
            raise SystemExit(f"control-only switches refused for measured run {name!r}")
        return "measured"
    ns = SimpleNamespace(arm=args.arm, rung=RUNG, seed=args.seed, run_name=name,
                         smoke_max_steps=args.smoke_max_steps, m8_negative_control=args.m8_negative_control)
    kind = tgr.check_run_name(ns)
    if args.control_prereg:
        raise SystemExit(f"--control-prereg is control-only; refused for measured run {name!r}")
    return kind


def _require(args: argparse.Namespace, ap: argparse.ArgumentParser, names: Sequence[str]) -> None:
    missing = [n for n in names if getattr(args, n.lstrip("-").replace("-", "_")) is None]
    if missing:
        ap.error(f"required here: {', '.join(missing)}")


def _roots(args: argparse.Namespace) -> Sequence[Path | str]:
    return args.readonly_root or READONLY_ROOTS_DEFAULT


def _run_sft(args, prereg, approval, host, kind) -> int:
    from dpo_envelope_run import _parse_layers
    from teacher_dpo_run import resolve_rank, template_gate
    from teacher_mech_eval import assert_pinned_render, current_now_calls, install_date_pin
    from teacher_mech_run import _run_sft_stage

    out_dir = Path(args.out_dir)
    scratch_dir = out_dir / "_cfq_scratch"
    subset_path = scratch_dir / f"subset-n{RUNG}-s{args.seed}.json"
    subset = write_subset(RUNG, args.seed, Path(args.corpus) / "pairs-train.json", subset_path)
    subset_sha_gate(subset_path, RUNG, args.seed, prereg)
    rows = subset["pairs"]
    if len(rows) != RUNG:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}): subset carries {len(rows)} pairs, expected {RUNG}")
        raise SystemExit(EXIT_PAIRS_CHAIN)

    import dpo_envelope_run as _der
    import local_pipeline as _lp

    layers = _parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)
    pin_date = prereg["date_pin"]["pinned_date"]
    max_steps = args.smoke_max_steps if kind == "smoke" else None

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)
    adapter_out = out_dir / "adapter"
    init_dir = out_dir / "init"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"
    pairs_sha256 = _der._sha256_of(str(subset_path))
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    _log(f"stage=sft kind={kind} n={RUNG} seed={args.seed} max_steps={max_steps} layers={args.layers} "
         f"rank={rank} device={device} bf16={bf16_flag} host={host} pin={pin_date}")
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "campaign": CAMPAIGN, "stage": "sft", "kind": kind, "rung": RUNG, "layers": layers,
            "layers_arg": args.layers, "rank": rank, "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "device": device, "bf16": bf16_flag, "host": host, "pairs_sha256": pairs_sha256,
            "max_steps": max_steps, "expected_optimizer_steps": None if kind == "smoke" else int(prereg["step_schedule"]["sft"]),
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "control_prereg": args.control_prereg,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "rendered_first_prompt": rendered_first_prompt,
    }
    sft_args = SimpleNamespace(seed=args.seed, layers=args.layers, max_steps=max_steps)
    try:
        _run_sft_stage(sft_args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                       adapter_out, init_dir, bf16_flag, device, pin_date, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        write_record(out_json_path, run_json)
        _log(f"wrote {out_json_path}")

    report = sft_trained_report(_load_json(out_json_path), kind, prereg)
    write_record(out_dir / "sft-trained-gate.json", report)
    if not report["pass"]:
        _log(f"SFT-TRAINED HALT (exit {report['exit_code']}): {report['failures']}")
        return int(report["exit_code"])
    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    _log(f"SFT-TRAINED PASS ({kind}); loss ratio {report['telemetry']['loss_ratio']}")
    return 0


def _run_mint(args, prereg, host) -> int:
    adapter = Path(args.init_adapter)
    trp = Path(args.sft_train_run)
    actual = _sha256_file(adapter / "adapter_model.safetensors")
    train_run = _load_json(trp) if trp.is_file() else {}
    if train_run.get("adapter_sha256") != actual:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}): {adapter} hashes to {actual} but the SFT train-run "
             f"{trp} records adapter_sha256 {train_run.get('adapter_sha256')!r}")
        raise SystemExit(EXIT_PAIRS_CHAIN)
    gate_path = trp.parent / "sft-trained-gate.json"
    gate = _load_json(gate_path) if gate_path.is_file() else {}
    if gate.get("pass") is not True:
        _log(f"MINT HALT (exit {EXIT_NOT_TRAINED}): {gate_path} missing or not PASS -- only an SFT cell that "
             "passed SFT-TRAINED is minted.")
        raise SystemExit(EXIT_NOT_TRAINED)
    entry = mint_sft_pin(adapter, args.seed, host, args.pins_path)
    print(f"[teacher_cfq_run] minted seed {args.seed} on {host}: {entry['adapter_sha256']} -> {args.pins_path}",
          flush=True)
    return 0


def _run_arm_cell(args, prereg, approval, host, kind, arm_max_steps) -> int:
    from dpo_envelope_run import _parse_layers
    from teacher_dpo_run import resolve_rank, template_gate
    from teacher_mech_eval import assert_pinned_render, current_now_calls, install_date_pin
    from teacher_polish_run import _run_arm

    seed = args.seed
    minted = resolve_minted_pin(args.init_adapter, seed, args.pins_path)
    out_dir = Path(args.out_dir)
    scratch_dir = out_dir / "_cfq_scratch"
    subset_path = scratch_dir / f"subset-n{RUNG}-s{seed}.json"
    subset = write_subset(RUNG, seed, Path(args.corpus) / "pairs-train.json", subset_path)
    subset_sha_gate(subset_path, RUNG, seed, prereg)
    chain = pairs_chain(subset_path, args.sft_train_run, seed, prereg, minted)
    rows = subset["pairs"]
    if len(rows) != RUNG:
        _log(f"PAIRS-CHAIN HALT (exit {EXIT_PAIRS_CHAIN}): subset carries {len(rows)} pairs, expected {RUNG}")
        raise SystemExit(EXIT_PAIRS_CHAIN)

    import dpo_envelope_run as _der
    import local_pipeline as _lp

    max_steps = args.smoke_max_steps if kind == "smoke" else arm_max_steps
    expected = None if kind == "smoke" else expected_arm_steps(prereg, args.arm)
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
    _log(f"arm={args.arm} kind={kind} n={RUNG} seed={seed} max_steps={max_steps} expected_steps={expected} "
         f"layers={args.layers} rank={rank} device={device} bf16={bf16_flag} host={host}")
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "campaign": CAMPAIGN, "arm": args.arm, "kind": kind, "rung": RUNG, "layers": layers,
            "layers_arg": args.layers, "rank": rank, "alpha": 2 * rank, "seed": seed, "data_seed": seed,
            "device": device, "bf16": bf16_flag, "host": host,
            "pairs_sha256": _der._sha256_of(str(subset_path)), "max_steps": max_steps,
            "expected_optimizer_steps": expected,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "init_adapter": str(args.init_adapter), "sft_train_run": str(args.sft_train_run),
            "pins_path": str(args.pins_path), "minted_sft_sha256": minted, "pairs_chain": chain,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "rendered_first_prompt": rendered_first_prompt,
    }
    arm_args = SimpleNamespace(arm="gentle", seed=seed, init_adapter=str(args.init_adapter),
                               sft_train_run=str(args.sft_train_run), max_steps=max_steps,
                               m8_negative_control=args.m8_negative_control)
    out_json_path = out_dir / f"{args.run_name}-train-run.json"
    try:
        _run_arm(arm_args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                 out_dir / "adapter", bf16_flag, device, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        write_record(out_json_path, run_json)
        _log(f"wrote {out_json_path}")

    run_back = _load_json(out_json_path)
    if kind != "smoke":
        tgr.assert_steps(run_back, expected)
    gate_kind = "smoke" if kind == "smoke" else ("x64" if args.arm == "gentle-x64" else "primary")
    report = dpo_trained_report(run_back, gate_kind, prereg)
    write_record(out_dir / "trained-gate.json", report)
    if not report["pass"]:
        _log(f"DPO-DID-NOT-TRAIN HALT (exit {EXIT_NOT_TRAINED}): {report['failures']}")
        return EXIT_NOT_TRAINED
    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    _log("mechanism observables OK; TRAINED gate PASS.")
    return 0


def cfq_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(list(sys.argv[1:]) if argv is None else list(argv))

    quick_dir = Path(args.quick_dir)
    approval = cfq_approval_gate(quick_dir)
    prereg = _load_json(quick_dir / PREREG_NAME)
    adopted(prereg)
    sft_recipe_assert(prereg)
    for arm in ARM_PLAN_ARMS[adopted(prereg)["arm_plan"]]:
        dpo_recipe_assert(prereg, arm)
    if args.probe:
        print("[teacher_cfq_run] probe OK: G8 approval (+ adopted == approved) + recipe asserts "
              f"(sft, {', '.join(ARM_PLAN_ARMS[adopted(prereg)['arm_plan']])})", flush=True)
        return 0

    host = args.host or socket.gethostname()
    if args.seed is None:
        ap.error("--seed is required")
    if args.pins_path is None:
        args.pins_path = str(default_pins_path(host))

    if args.mint:
        _require(args, ap, ("--init-adapter", "--sft-train-run"))
        assert_not_readonly([args.pins_path], _roots(args))
        assert_seed_block(prereg, host, args.seed)
        return _run_mint(args, prereg, host)

    if args.stage is None and args.arm is None:
        ap.error("one of --probe / --stage sft / --mint / --arm is required")
    _require(args, ap, ("--out-dir", "--run-name"))
    kind = _kind(args)
    if args.control_prereg:
        prereg = _load_json(args.control_prereg)
        _log(f"CONTROL run {args.run_name!r}: using the scratch prereg {args.control_prereg} after G8")

    if args.stage == "sft":
        sft_recipe_assert(prereg, args.seed)
        assert_not_readonly([args.out_dir], _roots(args))
        assert_seed_block(prereg, host, args.seed)
        tgr.g0_rk8(prereg)
        return _run_sft(args, prereg, approval, host, kind)

    arm_max_steps = arm_gate(prereg, args.arm)
    dpo_recipe_assert(prereg, args.arm, args.seed)
    _require(args, ap, ("--init-adapter", "--sft-train-run"))
    assert_not_readonly([args.out_dir, args.pins_path], _roots(args))
    if kind != "smoke" and Path(os.path.expanduser(args.pins_path)).resolve() != default_pins_path(host).resolve():
        _log(f"PIN HALT (exit {EXIT_PIN}): a measured arm resolves its SFT pin ONLY from "
             f"{default_pins_path(host)}, not {args.pins_path}")
        raise SystemExit(EXIT_PIN)
    assert_seed_block(prereg, host, args.seed)
    tgr.g0_rk8(prereg)
    return _run_arm_cell(args, prereg, approval, host, kind, arm_max_steps)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return cfq_main(argv)


if __name__ == "__main__":
    sys.exit(main())
