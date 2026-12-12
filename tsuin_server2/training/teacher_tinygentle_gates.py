"""Pre-registered gates for 260918-rk8 (GENTLE DPO on njk's SFT adapters at n in {16, 64}).

Written and committed BEFORE any rk8 GPU result exists. Every formula transcribes
`260918-rk8-PREREG.md` / `rk8-prereg.json`; this module invents no threshold.

Reused unchanged (never reimplemented): `teacher_mech_gates.band_c`, `sigma_c_d1r`,
`misquote_guard`, `exact_permutation_p`, `_completions_sha256`; `teacher_fewshot_gates.
se_pair_paired`, `declare_rung` (njk's four CROSS legs), `_scratch_relpath`;
`teacher_fewshot_run.write_subset`, `subset_sha_gate`; and every run-side gate in
`teacher_tinygentle_run`.

Subcommands (PR-15 order; every report subcommand re-verifies itself with --check, exit 42):
    prereg-contract  -- wraps rk8_prereg_check.py (exit 39); --on-box keeps what the box can check.
    recipe-assert    -- exit 39.
    reuse-assert     -- R-1 (exit 28), protected-diff base from rk8-instrument-pin.json (exit 37).
    sft-pin-assert   -- per-(n, s) SFT adapter pins for a box (exit 3).
    pairs-chain      -- subset regen (30) + pairs chain (44) for a box (or all 8 cells locally).
    instrument       -- I-7 + I-8, PASS-EXACT or 22; write-once (43).
    pooling          -- D-18, POOLED iff I-7 and I-8 PASS-EXACT on both boxes (else 22).
    trained          -- PS-8 TRAINED gate over a train-run JSON (41).
    verdict          -- POLISH + CROSS per rung, n*_GENTLE, headline, EXPOSURE-MATCHED if adopted.
    per-check / telemetry / recall / cost -- descriptive secondaries (D-13, D-11).
    manifest         -- write (write-once, 43) / compare (40) a sha256 manifest of ~/out/njk.
    inventory        -- exit 38, naming every missing output (option cells included if adopted).
    ledger           -- cumulative GPU-h ledger across invocations (exit 32 over the halt).
    controls         -- write-once live-control evidence; 22 if any exit deviated.
    record-control   -- appends one control observation to a controls JSON (rk8-controls-local.json).
    order            -- prereg -> approval -> pooling -> first GENTLE result commit.
    pin / parity     -- rk8-instrument-pin.json over runner + prereg + full import closure (exit 3).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from teacher_mech_gates import (  # noqa: E402
    _completions_sha256,
    band_c,
    exact_permutation_p,
    misquote_guard,
    sigma_c_d1r,
)
from teacher_fewshot_gates import _scratch_relpath, declare_rung, se_pair_paired  # noqa: E402

import teacher_tinygentle_run as tgr  # noqa: E402

EXIT_PIN = 3
EXIT_INSTRUMENT = 22
EXIT_REUSE = 28
EXIT_SUBSET = 30
EXIT_BUDGET = 32
EXIT_REUSE_BASE_UNRESOLVED = 37
EXIT_INVENTORY = 38
EXIT_CONTRACT = 39
EXIT_NJK_TREE = 40
EXIT_NOT_TRAINED = 41
EXIT_CHECK = 42
EXIT_WRITE_ONCE = 43
EXIT_PAIRS_CHAIN = 44

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = tgr.QUICK_DIR_DEFAULT
NJK_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260917-njk-few-shot-retrieval-vs-training-at-tiny-c"
MKG_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260916-mkg-settle-gentle-vs-sft-at-n-8"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"
PREREG_DEFAULT = QUICK_DIR_DEFAULT / "rk8-prereg.json"
PIN_NAME = "rk8-instrument-pin.json"

RUNGS: Tuple[int, int] = (16, 64)
SEEDS: Tuple[int, ...] = (21, 22, 23, 24)
EVAL_SEED = 101
HELDOUT_N = 120
P_THRESHOLD = 0.0286
ARM_SFT = "SFT"
ARM_CEIL = "RETRIEVAL-CEILING"
ARM_GENTLE = "GENTLE"
ARM_X64 = "GENTLE-X64"
CELL_PREFIX = {ARM_GENTLE: "gentle", ARM_X64: "x64"}
CROSS_STATE = {"TRAINS-BETTER": "CROSSES", "TRAINS-TRADES": "CROSS-TRADES", "NOT-SHOWN": "NOT-SHOWN"}
SAME_PATH_EXEMPT_KEYS = frozenset({"name", "adapter"})


class GateHalt(Exception):
    def __init__(self, code: int, msg: str) -> None:
        super().__init__(msg)
        self.code = code
        self.msg = msg


def _log(msg: str) -> None:
    print(f"[teacher_tinygentle_gates] {msg}", file=sys.stderr, flush=True)


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path | str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_dumps(data), encoding="utf-8")


def write_once(path: Path | str, data: Any) -> bool:
    """Writes `data` unless `path` already exists. Identical existing content is an idempotent
    no-op (a resume after a crash between write and marker); DIFFERENT existing content is a
    write-once violation (exit 43) -- an instrument record is never overwritten."""
    path = Path(path)
    text = _dumps(data)
    if path.is_file():
        if path.read_text(encoding="utf-8") == text:
            return False
        raise GateHalt(EXIT_WRITE_ONCE, f"WRITE-ONCE VIOLATION: {path} exists with different content")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def report_or_check(out: Path | str, report: Any, check: bool, label: str) -> int:
    """Writes `report`, or (--check) recomputes and byte-compares against the committed file:
    exit 42 on any difference, including a missing file."""
    out = Path(out)
    text = _dumps(report)
    if check:
        if not out.is_file():
            _log(f"{label} --check: {out} does not exist (exit {EXIT_CHECK})")
            return EXIT_CHECK
        if out.read_text(encoding="utf-8") != text:
            _log(f"{label} --check MISMATCH: recomputed report differs from {out} (exit {EXIT_CHECK})")
            return EXIT_CHECK
        print(f"{label} --check OK: {out}")
        return 0
    _write(out, report)
    print(f"wrote {out}")
    return 0


def _run_gate(fn, *a, **kw) -> int:
    try:
        rc = fn(*a, **kw)
        return 0 if rc is None else int(rc)
    except GateHalt as h:
        _log(f"HALT (exit {h.code}): {h.msg}")
        return h.code
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        return code


def _box_of(prereg: Dict[str, Any], seed: int) -> str:
    for host, seeds in prereg["boxes"].items():
        if host == "values_read_from":
            continue
        if int(seed) in [int(s) for s in seeds]:
            return host
    raise GateHalt(EXIT_INSTRUMENT, f"seed {seed} belongs to no box in prereg.boxes")


def _box_seeds(prereg: Dict[str, Any], host: str) -> List[int]:
    seeds = prereg["boxes"].get(host)
    if not isinstance(seeds, list):
        raise GateHalt(EXIT_PIN, f"host {host!r} is not a box in prereg.boxes")
    return [int(s) for s in seeds]


# =============================================================================
# prereg-contract (exit 39) -- wraps the committed rk8_prereg_check.py
# =============================================================================


def _load_checker(quick_dir: Path):
    path = Path(quick_dir) / "rk8_prereg_check.py"
    if not path.is_file():
        raise GateHalt(EXIT_CONTRACT, f"{path} is missing")
    spec = importlib.util.spec_from_file_location("rk8_prereg_check", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _shape_checks(prereg: Dict[str, Any]) -> None:
    problems: List[str] = []
    for n in RUNGS:
        for s in SEEDS:
            sub = prereg.get("subsets", {}).get(str(n), {}).get(str(s), {})
            if not (sub.get("ids_sha256") and sub.get("pairs_file_sha256")):
                problems.append(f"subsets[{n}][{s}] lacks ids/pairs sha")
            pin = prereg.get("sft_adapter_pins", {}).get(str(n), {}).get(str(s), {})
            if not pin.get("adapter_sha256"):
                problems.append(f"sft_adapter_pins[{n}][{s}] lacks adapter_sha256")
            tr = prereg.get("sft_train_runs", {}).get(str(n), {}).get(str(s), {})
            for k in ("file_sha256", "pairs_sha256", "adapter_sha256", "on_box_relpath", "on_box_adapter_dir"):
                if not tr.get(k):
                    problems.append(f"sft_train_runs[{n}][{s}] lacks {k}")
    if len(prereg.get("reused_draws", [])) != 24:
        problems.append("reused_draws must carry 24 entries")
    if len(prereg.get("recall_subsets", [])) != 8:
        problems.append("recall_subsets must carry 8 entries")
    if problems:
        raise GateHalt(EXIT_CONTRACT, "shape: " + "; ".join(problems))


def prereg_contract(prereg_path: Path | str, on_box: bool = False, approved_option: Optional[str] = None) -> List[str]:
    prereg_path = Path(prereg_path)
    quick_dir = prereg_path.parent
    mod = _load_checker(quick_dir)
    if approved_option is None and (quick_dir / tgr.APPROVAL_NAME).is_file():
        approved_option = _load_json(quick_dir / tgr.APPROVAL_NAME).get("option_chosen")
    try:
        prereg = _load_json(prereg_path)
        ran = []
        if on_box:
            for name, fn in (("b", lambda: mod.check_b(prereg)), ("c", lambda: mod.check_c(prereg)),
                             ("d", lambda: mod.check_d(prereg)), ("j", lambda: mod.check_j(prereg)),
                             ("k", lambda: mod.check_k(prereg, approved_option)), ("l", lambda: mod.check_l(prereg))):
                fn()
                ran.append(name)
            _shape_checks(prereg)
            ran.append("shape")
        else:
            mkg = _load_json(mod.MKG / "mkg-prereg.json")
            njk = _load_json(mod.NJK / "njk-prereg.json")
            xfinal = _load_json(mod.NJK / "njk-crossover-final.json")
            ladder = _load_json(mod.NJK / "njk-ladder.json")
            mod.check_a(prereg, mkg); ran.append("a")
            mod.check_b(prereg); ran.append("b")
            mod.check_c(prereg); ran.append("c")
            mod.check_d(prereg); ran.append("d")
            mod.check_e(prereg, njk); ran.append("e")
            mod.check_f(prereg); ran.append("f")
            mod.check_g(prereg); ran.append("g")
            mod.check_h(prereg, xfinal); ran.append("h")
            mod.check_i(prereg, ladder, xfinal); ran.append("i")
            mod.check_j(prereg); ran.append("j")
            mod.check_k(prereg, approved_option); ran.append("k")
            mod.check_l(prereg); ran.append("l")
            _shape_checks(prereg)
            ran.append("shape")
    except GateHalt:
        raise
    except (mod.ContractError, KeyError, FileNotFoundError, TypeError, ValueError, SystemExit) as exc:
        raise GateHalt(EXIT_CONTRACT, f"prereg contract failed: {exc!r}")
    return ran


def cmd_prereg_contract(args: argparse.Namespace) -> int:
    def _go():
        ran = prereg_contract(args.prereg, args.on_box, args.approved_option)
        print(f"rk8 prereg contract OK ({'on-box' if args.on_box else 'full'}; checks {','.join(ran)})")
    return _run_gate(_go)


def cmd_recipe_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        kw = tgr.recipe_assert(prereg)
        print(f"recipe-assert OK: beta={kw['beta']} lr={kw['learning_rate']} epochs={kw.get('num_train_epochs')} "
              f"batch={kw['per_device_train_batch_size']}x{kw['gradient_accumulation_steps']}")
    return _run_gate(_go)


# =============================================================================
# R-1 reuse-assert (exit 28 / 37)
# =============================================================================


def resolve_reuse_base(pin_path: Path | str) -> str:
    pin_path = Path(pin_path)
    if not pin_path.is_file():
        raise GateHalt(EXIT_REUSE_BASE_UNRESOLVED,
                       f"{pin_path} does not exist -- cannot resolve protected_diff_base (never falls back to HEAD)")
    base = _load_json(pin_path).get("protected_diff_base")
    if not base:
        raise GateHalt(EXIT_REUSE_BASE_UNRESOLVED,
                       f"{pin_path} has no protected_diff_base (never falls back to HEAD)")
    return base


def _check_draw_file(path: Path, d: Dict[str, Any], problems: List[str]) -> Dict[str, Any]:
    if not path.is_file():
        problems.append(f"missing {path}")
        return {"path": str(path), "ok": False}
    ok = True
    fsha = _sha256_file(path)
    j = _load_json(path)
    agg = j.get("aggregate", {})
    got = {"file_sha256": fsha, "completions_sha256": _completions_sha256(j), "mean_s": agg.get("mean_s"),
           "rewrites_clean": (agg.get("guard_rates") or {}).get("rewrites_clean"), "aggregate_n": agg.get("n")}
    for k, v in got.items():
        if v != d.get(k):
            ok = False
            problems.append(f"{path}: {k} {v!r} != pinned {d.get(k)!r}")
    return {"path": str(path), "ok": ok, **got}


def reuse_assert(prereg: Dict[str, Any], pin_path: Path | str, on_box: bool = False, host: Optional[str] = None,
                 njk_out: Optional[Path | str] = None, njk_quick_dir: Optional[Path | str] = None,
                 repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    base = resolve_reuse_base(pin_path)
    repo_root = Path(repo_root)
    problems: List[str] = []
    checks: List[Dict[str, Any]] = []

    def _loc(entry: Dict[str, Any]) -> Path:
        if on_box:
            return Path(njk_out).expanduser() / entry["on_box_relpath"]
        return repo_root / entry["committed_path"]

    def _mine(entry_box: str) -> bool:
        return (not on_box) or entry_box == host

    for d in prereg["reused_draws"]:
        if _mine(d["box"]):
            checks.append({"kind": "draw", "role": d["role"], "arm": d["arm"], "n": d["n"], "seed": d["seed"],
                           **_check_draw_file(_loc(d), d, problems)})
    for r in prereg["recall_subsets"]:
        if _mine(r["box"]):
            p = _loc(r)
            ok = p.is_file() and _sha256_file(p) == r["file_sha256"]
            if not ok:
                problems.append(f"recall subset {p} missing or sha != pin")
            checks.append({"kind": "recall_subset", "n": r["n"], "seed": r["seed"], "path": str(p), "ok": ok})
    for n in RUNGS:
        for s in SEEDS:
            t = prereg["sft_train_runs"][str(n)][str(s)]
            if not _mine(t["box"]):
                continue
            p = _loc(t)
            ok = p.is_file() and _sha256_file(p) == t["file_sha256"]
            if not ok:
                problems.append(f"SFT train-run {p} missing or sha != pin")
            checks.append({"kind": "train_run", "n": n, "seed": s, "path": str(p), "ok": ok})
    for key, meta in prereg["sft_adapter_pin_files"].items():
        pin_host = key.split("-", 1)[1]
        if on_box and pin_host != host:
            continue
        p = (Path(njk_quick_dir).expanduser() / Path(meta["path"]).name) if on_box else repo_root / meta["path"]
        ok = p.is_file() and _sha256_file(p) == meta["file_sha256"]
        if not ok:
            problems.append(f"pin file {p} missing or sha != pin")
        checks.append({"kind": "pin_file", "key": key, "path": str(p), "ok": ok})

    if on_box:
        diff_empty, diff_method = True, "skipped-no-git-on-box (base resolved from the pin)"
    else:
        rel = [str(Path(p).relative_to(repo_root)) for p in (NJK_QUICK_DIR_DEFAULT, MKG_QUICK_DIR_DEFAULT)]
        rc = subprocess.run(["git", "diff", "--quiet", base, "--", *rel], cwd=str(repo_root)).returncode
        diff_empty, diff_method = rc == 0, "git"
        if not diff_empty:
            problems.append(f"protected diff vs {base} over {rel} is NOT empty")
    return {"base": base, "on_box": on_box, "host": host, "protected_diff_empty": diff_empty,
            "protected_diff_method": diff_method, "n_checked": len(checks), "checks": checks,
            "ok": not problems, "problems": problems}


def cmd_reuse_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        pin = args.pin or (Path(args.prereg).parent / PIN_NAME)
        report = reuse_assert(prereg, pin, args.on_box, args.host, args.njk_out, args.njk_quick_dir, args.repo_root)
        if args.out:
            _write(args.out, report)
        if not report["ok"]:
            raise GateHalt(EXIT_REUSE, "R-1: " + "; ".join(report["problems"]))
        print(f"reuse-assert OK: {report['n_checked']} items, base {report['base']}, {report['protected_diff_method']}")
    return _run_gate(_go)


# =============================================================================
# sft-pin-assert (3) / pairs-chain (30 / 44)
# =============================================================================


def _cells_for(prereg: Dict[str, Any], host: Optional[str]) -> List[Tuple[int, int]]:
    seeds = _box_seeds(prereg, host) if host else list(SEEDS)
    return [(n, s) for n in RUNGS for s in seeds]


def cmd_sft_pin_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        for n, s in _cells_for(prereg, args.host):
            adir = Path(args.njk_out).expanduser() / prereg["sft_train_runs"][str(n)][str(s)]["on_box_adapter_dir"]
            tgr.assert_sft_pin_nc(adir, n, s, prereg)
        print(f"sft-pin-assert OK on {args.host}: {len(_cells_for(prereg, args.host))} cells")
    return _run_gate(_go)


def cmd_pairs_chain(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        scratch = Path(args.scratch_dir)
        cells = _cells_for(prereg, None if args.local else args.host)
        for n, s in cells:
            sub = scratch / f"subset-n{n}-s{s}.json"
            tgr.write_subset(n, s, Path(args.corpus) / "pairs-train.json", sub)
            tgr.subset_sha_gate(sub, n, s, prereg)
            t = prereg["sft_train_runs"][str(n)][str(s)]
            trp = (Path(args.repo_root) / t["committed_path"]) if args.local else Path(args.njk_out).expanduser() / t["on_box_relpath"]
            tgr.pairs_chain(sub, trp, n, s, prereg)
        print(f"pairs-chain OK: {len(cells)} cells ({'local' if args.local else args.host})")
    return _run_gate(_go)


# =============================================================================
# instrument (I-7 / I-8) and pooling (D-18)
# =============================================================================


def _bridge_state(path: Path, expected: Dict[str, Any]) -> Dict[str, Any]:
    if not path.is_file():
        return {"state": "HALT", "reason": f"{path} not found", "path": str(path)}
    j = _load_json(path)
    agg = j.get("aggregate") or {}
    if "mean_s" not in agg:
        return {"state": "HALT", "reason": f"{path} lacks aggregate.mean_s", "path": str(path)}
    local = {"mean_s": agg["mean_s"], "completions_sha256": _completions_sha256(j)}
    exact = local["mean_s"] == expected.get("mean_s") and local["completions_sha256"] == expected.get("completions_sha256")
    return {"state": "PASS-EXACT" if exact else "HALT", "local": local,
            "expected": {"mean_s": expected.get("mean_s"), "completions_sha256": expected.get("completions_sha256")},
            "path": str(path), "file_sha256": _sha256_file(path)}


def instrument_report(prereg: Dict[str, Any], bridge_dir: Path | str, host: str, stage: str = "all") -> Dict[str, Any]:
    bridge_dir = Path(bridge_dir)
    cal = prereg.get("cal_stock_expected")
    if not cal:
        raise GateHalt(EXIT_INSTRUMENT, "prereg lacks cal_stock_expected")
    report: Dict[str, Any] = {"host": host, "stage": stage,
                              "I-7": _bridge_state(bridge_dir / f"{cal['on_box_run_name']}.json", cal)}
    if stage == "all":
        i8 = (prereg.get("i8_adapter_bridge_expected") or {}).get(host)
        if not i8:
            raise GateHalt(EXIT_INSTRUMENT, f"prereg lacks i8_adapter_bridge_expected[{host}]")
        st = _bridge_state(bridge_dir / f"{i8['run_name']}.json", i8)
        st["cell"] = i8["cell"]
        report["I-8"] = st
    states = [report["I-7"]["state"]] + ([report["I-8"]["state"]] if "I-8" in report else [])
    report["state"] = "PASS-EXACT" if all(s == "PASS-EXACT" for s in states) else "HALT"
    return report


def cmd_instrument(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        report = instrument_report(prereg, args.bridge_dir, args.host, args.stage)
        write_once(args.out, report)
        if report["state"] != "PASS-EXACT":
            raise GateHalt(EXIT_INSTRUMENT, f"bridge not PASS-EXACT on {args.host}: see {args.out}")
        print(f"instrument ({args.stage}) PASS-EXACT on {args.host}: {args.out}")
    return _run_gate(_go)


def pooling_decision_rk8(d2: Dict[str, Any], ada: Dict[str, Any]) -> Dict[str, Any]:
    legs = {}
    for host, rep in (("tsuin-s2", d2), ("tsuin-ada", ada)):
        for b in ("I-7", "I-8"):
            legs[f"{host}:{b}"] = (rep.get(b) or {}).get("state", "MISSING")
    pooled = all(v == "PASS-EXACT" for v in legs.values())
    return {"rule": "POOLED iff I-7 AND I-8 are PASS-EXACT on BOTH boxes (D-18); no STRATIFIED tier",
            "legs": legs, "state": "POOLED" if pooled else "HALT-INSTRUMENT",
            "verdict_licensed": pooled}


def cmd_pooling(args: argparse.Namespace) -> int:
    def _go():
        for p in (args.d2, args.ada):
            if not Path(p).is_file():
                raise GateHalt(EXIT_INSTRUMENT, f"pooling input {p} missing (never defaulted)")
        decision = pooling_decision_rk8(_load_json(args.d2), _load_json(args.ada))
        rc = report_or_check(args.out, decision, args.check, "pooling")
        if rc:
            return rc
        if decision["state"] != "POOLED":
            raise GateHalt(EXIT_INSTRUMENT, f"HALT-INSTRUMENT: {decision['legs']}")
        return 0
    return _run_gate(_go)


# =============================================================================
# trained (PS-8, exit 41)
# =============================================================================


def trained_for(train_run: Dict[str, Any], kind: str, n: int, prereg: Dict[str, Any]) -> Dict[str, Any]:
    expected = None if kind == "smoke" else (tgr.X64_STEPS if kind == "x64" else tgr.expected_gentle_steps(n))
    return tgr.trained_gate(train_run, kind, expected, prereg)


def cmd_trained(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        report = trained_for(_load_json(args.train_run), args.kind, args.n, prereg)
        rc = report_or_check(args.out, report, args.check, "trained")
        if rc:
            return rc
        if not report["pass"]:
            raise GateHalt(EXIT_NOT_TRAINED, f"GENTLE-DID-NOT-TRAIN: {report['failures']}")
        return 0
    return _run_gate(_go)


# =============================================================================
# verdict (PS-9 .. PS-11, PS-OPT)
# =============================================================================


def draw_record(path: Path | str, expect_n: Optional[int] = HELDOUT_N) -> Dict[str, Any]:
    """Loads one scored draw. A missing file, a missing rewrites_clean / aggregate.n, or (for a
    held-out draw) aggregate.n != 120 is an INSTRUMENT HALT (22) -- never a default."""
    path = Path(path)
    if not path.is_file():
        raise GateHalt(EXIT_INSTRUMENT, f"missing draw {path}")
    j = _load_json(path)
    agg = j.get("aggregate") or {}
    rc = (agg.get("guard_rates") or {}).get("rewrites_clean")
    if rc is None:
        raise GateHalt(EXIT_INSTRUMENT, f"{path} has no aggregate.guard_rates.rewrites_clean (never defaulted)")
    if "n" not in agg:
        raise GateHalt(EXIT_INSTRUMENT, f"{path} has no aggregate.n (never defaulted)")
    if "mean_s" not in agg:
        raise GateHalt(EXIT_INSTRUMENT, f"{path} has no aggregate.mean_s")
    if expect_n is not None and agg["n"] != expect_n:
        raise GateHalt(EXIT_INSTRUMENT, f"{path} aggregate.n {agg['n']} != {expect_n}")
    return {"path": str(path), "s": agg["mean_s"], "rc": rc, "n": agg["n"], "aggregate": agg,
            "heldout_sha256": j.get("heldout_sha256"), "config": j.get("config") or {},
            "date_pin": j.get("date_pin"), "completions": j.get("completions") or []}


def cell_dir(results_dir: Path | str, prereg: Dict[str, Any], arm: str, n: int, s: int) -> Path:
    name = f"{CELL_PREFIX[arm]}-n{n}-s{s}"
    return Path(results_dir) / _box_of(prereg, s) / name


def new_draw_path(results_dir: Path | str, prereg: Dict[str, Any], arm: str, n: int, s: int, role: str = "heldout") -> Path:
    name = f"{CELL_PREFIX[arm]}-n{n}-s{s}"
    return cell_dir(results_dir, prereg, arm, n, s) / f"{name}-{role}-seed{EVAL_SEED}.json"


def _reused(prereg: Dict[str, Any], role: str, arm: str, n: int, s: int) -> Dict[str, Any]:
    for d in prereg["reused_draws"]:
        if d["role"] == role and d["arm"] == arm and d["n"] == n and d["seed"] == s:
            return d
    raise GateHalt(EXIT_INSTRUMENT, f"prereg has no reused draw role={role} arm={arm} n={n} s={s}")


def reused_draw(prereg: Dict[str, Any], role: str, arm: str, n: int, s: int, repo_root: Path | str,
                expect_n: Optional[int] = HELDOUT_N) -> Dict[str, Any]:
    d = _reused(prereg, role, arm, n, s)
    path = Path(repo_root) / d["committed_path"]
    if not path.is_file() or _sha256_file(path) != d["file_sha256"]:
        raise GateHalt(EXIT_REUSE, f"reused draw {path} missing or sha != pin")
    return draw_record(path, expect_n)


def assert_same_path(gentle: Dict[str, Any], sft: Dict[str, Any], label: str) -> None:
    """PS-2: the GENTLE held-out draw ran the identical teacher_mech_eval model-configs path as
    njk's SFT draw -- equal heldout/template sha, equal config except adapter path/name. The
    same check proves no retrieval content entered the prompt."""
    problems: List[str] = []
    if gentle["heldout_sha256"] != sft["heldout_sha256"]:
        problems.append("heldout_sha256 differs")
    gc, sc = gentle["config"], sft["config"]
    if set(gc) != set(sc):
        problems.append(f"config keys differ: {sorted(set(gc) ^ set(sc))}")
    for k in sorted(set(gc) & set(sc)):
        if k in SAME_PATH_EXEMPT_KEYS:
            continue
        if gc[k] != sc[k]:
            problems.append(f"config[{k!r}] {gc[k]!r} != SFT {sc[k]!r}")
    if not gc.get("adapter"):
        problems.append("GENTLE draw carries no adapter (not an adapter draw)")
    if problems:
        raise GateHalt(EXIT_INSTRUMENT, f"PS-2 same-path HALT {label}: " + "; ".join(problems))


def pooled_rc(draws: Sequence[Dict[str, Any]]) -> float:
    total = sum(d["n"] for d in draws)
    return sum(d["rc"] * d["n"] for d in draws) / total


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def band_for(h: Sequence[Dict[str, Any]], l: Sequence[Dict[str, Any]], sigma_c: float) -> Dict[str, Any]:
    """The literal PS-9 call: band_c(rc_H, N_H, k_H, rc_L, N_L, k_L, sigma_c), N = SUM of
    aggregate.n (completions), k = number of draws."""
    rc_h, rc_l = pooled_rc(h), pooled_rc(l)
    n_h, n_l = sum(d["n"] for d in h), sum(d["n"] for d in l)
    k_h, k_l = len(h), len(l)
    return {"rc_H": rc_h, "N_H": n_h, "k_H": k_h, "rc_L": rc_l, "N_L": n_l, "k_L": k_l,
            "band": band_c(rc_h, n_h, k_h, rc_l, n_l, k_l, sigma_c)}


def polish_rung(n: int, arm_draws: Sequence[Dict[str, Any]], sft_draws: Sequence[Dict[str, Any]],
                sigma_c: float, arm_label: str = ARM_GENTLE) -> Dict[str, Any]:
    g = [d["s"] for d in arm_draws]
    f = [d["s"] for d in sft_draws]
    deltas = [a - b for a, b in zip(g, f)]
    se = se_pair_paired(deltas)
    arm_higher = _mean(g) > _mean(f)
    h_draws, l_draws = (arm_draws, sft_draws) if arm_higher else (sft_draws, arm_draws)
    hs, ls = [d["s"] for d in h_draws], [d["s"] for d in l_draws]
    p = exact_permutation_p(hs, ls)
    d_hl = _mean(hs) - _mean(ls)
    s_better = p <= P_THRESHOLD and d_hl >= 2 * se
    band = band_for(h_draws, l_draws, sigma_c)
    guard_clear = misquote_guard(band["rc_H"], band["rc_L"], band["band"])
    if s_better and arm_higher:
        state = "POLISHES" if guard_clear else "TRADES"
    elif s_better and not arm_higher:
        state = "DEGRADES"
    else:
        state = "NULL"
    return {"n": n, "arm": arm_label, "H": arm_label if arm_higher else ARM_SFT, "state": state,
            "p": p, "d_H_minus_L": d_hl, "d_arm_minus_sft": _mean(g) - _mean(f),
            "se_pair_paired": se, "two_se": 2 * se, "s_better_pass": s_better,
            "guard_clear": guard_clear, "band_call": band, "arm_scores": g, "sft_scores": f,
            "mean_arm": _mean(g), "mean_sft": _mean(f)}


def cross_rung(n: int, arm_draws: Sequence[Dict[str, Any]], ceil_draws: Sequence[Dict[str, Any]],
               s_ceil_star: float, sigma_c: float, arm_label: str = ARM_GENTLE) -> Dict[str, Any]:
    """njk's four CROSS legs, called through `teacher_fewshot_gates.declare_rung` unchanged, with
    S_CEIL* passed in FIXED (never recomputed from this campaign's CEIL means)."""
    band = band_for(arm_draws, ceil_draws, sigma_c)
    res = declare_rung(n, [d["s"] for d in arm_draws], [d["s"] for d in ceil_draws], s_ceil_star,
                       band["rc_H"], band["rc_L"], band["band"])
    res = dict(res)
    res["njk_state"] = res.pop("state")
    res["state"] = CROSS_STATE[res["njk_state"]]
    res["arm"] = arm_label
    res["mean_arm"] = res.pop("mean_sft")
    res["mean_ceiling"] = _mean([d["s"] for d in ceil_draws])
    res["band_call"] = band
    res["band_rc"] = band["band"]
    res["rc_arm"], res["rc_ceil"] = band["rc_H"], band["rc_L"]
    return res


def n_star_and_headline(cross16: str, cross64: str) -> Dict[str, Any]:
    d16, d64 = cross16 == "CROSSES", cross64 == "CROSSES"
    if d16 and d64:
        n_star, headline = 16, "EARLIER-CROSSOVER"
    elif d64:
        n_star, headline = 64, "SAME-CROSSOVER"
    elif d16:
        n_star, headline = "NON-MONOTONE", "NON-MONOTONE"
    else:
        n_star, headline = "NO-CROSS-IN-{16,64}", "NO-CROSS-IN-{16,64}"
    return {"n_star_gentle": n_star, "headline": headline}


def s_ceil_star_checked(prereg: Dict[str, Any], njk_crossover_final: Path | str) -> float:
    val = (prereg.get("s_ceil_star") or {}).get("value")
    if val is None or not (prereg.get("s_ceil_star") or {}).get("fixed"):
        raise GateHalt(EXIT_INSTRUMENT, "prereg s_ceil_star.value missing or not fixed")
    p = Path(njk_crossover_final)
    if not p.is_file():
        raise GateHalt(EXIT_INSTRUMENT, f"{p} missing: S_CEIL* cannot be cross-checked (never defaulted)")
    xf = _load_json(p)
    vals = {r.get("s_ceil_star") for r in xf.get("declared_rungs", {}).values()}
    if vals != {val}:
        raise GateHalt(EXIT_INSTRUMENT, f"S_CEIL* {val!r} != njk-crossover-final declared_rungs {sorted(vals)}")
    return val


def load_arm(results_dir: Path | str, prereg: Dict[str, Any], arm: str, n: int, repo_root: Path | str) -> List[Dict[str, Any]]:
    if arm in (ARM_SFT, ARM_CEIL):
        return [reused_draw(prereg, "heldout", arm, n, s, repo_root) for s in SEEDS]
    return [draw_record(new_draw_path(results_dir, prereg, arm, n, s)) for s in SEEDS]


def option_rungs(prereg: Dict[str, Any]) -> List[int]:
    opt = tgr.adopted_option(prereg)
    return [int(r) for r in opt["rungs"]] if opt else []


def matrix_readings(n: int, primary_polish: str, x64_polish: str, primary_cross: str, x64_cross: str) -> List[str]:
    out: List[str] = []
    if primary_polish == "POLISHES":
        out.append(f"primary POLISHES@{n} -> X64 is descriptive")
    if x64_polish in ("DEGRADES", "TRADES"):
        out.append(f"X64 {x64_polish}@{n} -> more exposure at {n} hurts; keep 1 epoch")
    if primary_polish == "NULL" and x64_polish == "POLISHES":
        out.append(f"primary NULL@{n} + X64 POLISHES@{n} -> EXPOSURE-LIMITED: licenses a follow-up prereg "
                   "for a fixed-step recipe, not direct shipping")
    if primary_polish == "NULL" and x64_polish == "NULL":
        out.append(f"primary NULL@{n} + X64 NULL -> NOT EXPOSURE-LIMITED at the settled exposure (power-qualified)")
    if x64_cross == "CROSSES" and primary_cross != "CROSSES":
        out.append(f"X64 CROSSES@{n} while the primary does not -> EARLIER-CROSSOVER-UNDER-FIXED-STEPS: "
                   "follow-up prereg only")
    return out


def compute_verdict(prereg: Dict[str, Any], results_dir: Path | str, pooling: Dict[str, Any],
                    repo_root: Path | str = REPO_ROOT,
                    njk_crossover_final: Optional[Path | str] = None) -> Dict[str, Any]:
    if pooling.get("state") != "POOLED":
        raise GateHalt(EXIT_INSTRUMENT, f"pooling state {pooling.get('state')!r}: HALT-INSTRUMENT, no verdict (D-18)")
    s_ceil_star = s_ceil_star_checked(
        prereg, njk_crossover_final or (Path(repo_root) / ".planning" / "quick" / NJK_QUICK_DIR_DEFAULT.name / "njk-crossover-final.json"))

    cells: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for n in RUNGS:
        for arm in (ARM_GENTLE, ARM_SFT, ARM_CEIL):
            cells[(arm, n)] = load_arm(results_dir, prereg, arm, n, repo_root)
        for i, s in enumerate(SEEDS):
            assert_same_path(cells[(ARM_GENTLE, n)][i], cells[(ARM_SFT, n)][i], f"GENTLE n={n} s={s}")

    primary_keys = [(a, n) for n in RUNGS for a in (ARM_GENTLE, ARM_SFT, ARM_CEIL)]
    rc_lists = [[d["rc"] for d in cells[k]] for k in primary_keys]
    all_rc = [r for lst in rc_lists for r in lst]
    pbar = sum(all_rc) / len(all_rc)
    sigma_c = sigma_c_d1r(rc_lists, pbar)

    rungs: Dict[str, Any] = {}
    for n in RUNGS:
        rungs[str(n)] = {
            "polish": polish_rung(n, cells[(ARM_GENTLE, n)], cells[(ARM_SFT, n)], sigma_c),
            "cross": cross_rung(n, cells[(ARM_GENTLE, n)], cells[(ARM_CEIL, n)], s_ceil_star, sigma_c),
        }
    ns = n_star_and_headline(rungs["16"]["cross"]["state"], rungs["64"]["cross"]["state"])
    lic = prereg.get("outcome_licenses") or {}
    licenses = [f"{ns['headline']}: {lic.get(ns['headline'])}"]
    p64 = rungs["64"]["polish"]["state"]
    if p64 == "POLISHES":
        licenses.append(f"POLISHES@64: {lic.get('POLISHES@64')}")
    elif p64 == "NULL":
        licenses.append(f"NULL@64: {lic.get('NULL@64')}")
    else:
        licenses.append(f"{p64}@64: {lic.get('DEGRADES@64 or TRADES@64')}")
    if rungs["16"]["polish"]["state"] == "POLISHES" and rungs["16"]["cross"]["state"] != "CROSSES":
        licenses.append(f"POLISHES@16 without CROSSES@16: {lic.get('POLISHES@16 without CROSSES@16')}")
    if rungs["16"]["polish"]["state"] == "NULL" or rungs["16"]["cross"]["state"] == "NOT-SHOWN":
        licenses.append(f"any NULL at 16: {lic.get('any NULL at 16')}")

    report: Dict[str, Any] = {
        "campaign": "260918-rk8",
        "pooling": pooling.get("state"),
        "s_ceil_star": s_ceil_star,
        "s_ceil_star_source": "rk8-prereg.json s_ceil_star.value, cross-checked against njk-crossover-final.json (never recomputed)",
        "sigma_c_cell_set": [f"{a}|{n}" for a, n in primary_keys],
        "cell_rewrites_clean": {f"{a}|{n}": [d["rc"] for d in cells[(a, n)]] for a, n in primary_keys},
        "pbar": pbar,
        "sigma_c": sigma_c,
        "rungs": rungs,
        **ns,
        "licenses_pre_registered": licenses,
    }

    orungs = option_rungs(prereg)
    if orungs:
        section: Dict[str, Any] = {"variant": tgr.adopted_option(prereg)["variant"], "sigma_c_used": sigma_c,
                                   "sigma_c_note": "the PRIMARY sigma_c; option cells never enter the sigma_c set",
                                   "never_alters_a_primary_verdict": True, "rungs": {}}
        for n in orungs:
            x = [draw_record(new_draw_path(results_dir, prereg, ARM_X64, n, s)) for s in SEEDS]
            for i, s in enumerate(SEEDS):
                assert_same_path(x[i], cells[(ARM_SFT, n)][i], f"GENTLE-X64 n={n} s={s}")
            pol = polish_rung(n, x, cells[(ARM_SFT, n)], sigma_c, ARM_X64)
            crs = cross_rung(n, x, cells[(ARM_CEIL, n)], s_ceil_star, sigma_c, ARM_X64)
            section["rungs"][str(n)] = {
                "polish": pol, "cross": crs,
                "matrix_readings": matrix_readings(n, rungs[str(n)]["polish"]["state"], pol["state"],
                                                   rungs[str(n)]["cross"]["state"], crs["state"]),
            }
        report["exposure_matched"] = section
    return report


def cmd_verdict(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        if not Path(args.pooling).is_file():
            raise GateHalt(EXIT_INSTRUMENT, f"{args.pooling} missing")
        report = compute_verdict(prereg, args.results_dir, _load_json(args.pooling), args.repo_root,
                                 args.njk_crossover_final)
        return report_or_check(args.out, report, args.check, "verdict")
    return _run_gate(_go)


# =============================================================================
# per-check / telemetry / recall / cost (descriptive; D-13, D-11)
# =============================================================================


def _quantiles(xs: Sequence[float]) -> Dict[str, Any]:
    xs = sorted(xs)
    if not xs:
        return {}
    def q(f):
        return xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
    return {"min": xs[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": xs[-1], "n": len(xs)}


def _arms_for(prereg: Dict[str, Any]) -> List[Tuple[str, List[int]]]:
    arms = [(ARM_GENTLE, list(RUNGS)), (ARM_SFT, list(RUNGS)), (ARM_CEIL, list(RUNGS))]
    if option_rungs(prereg):
        arms.append((ARM_X64, option_rungs(prereg)))
    return arms


def _summ_draws(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    keys_m = sorted({k for d in draws for k in (d["aggregate"].get("marker_rates") or {})})
    keys_g = sorted({k for d in draws for k in (d["aggregate"].get("guard_rates") or {})})
    words = [c.get("words") for d in draws for c in d["completions"] if c.get("words") is not None]
    return {
        "mean_s": _mean([d["s"] for d in draws]),
        "marker_rates": {k: _mean([d["aggregate"]["marker_rates"][k] for d in draws]) for k in keys_m},
        "guard_rates": {k: _mean([d["aggregate"]["guard_rates"][k] for d in draws]) for k in keys_g},
        "mean_words": _mean([d["aggregate"].get("mean_words", 0.0) for d in draws]),
        "word_count_distribution": _quantiles(words),
        "n_draws": len(draws),
    }


def compute_per_check(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arms": {}}
    for arm, rungs in _arms_for(prereg):
        out["arms"][arm] = {}
        for n in rungs:
            draws = load_arm(results_dir, prereg, arm, n, repo_root)
            per_box: Dict[str, Any] = {}
            for host in ("tsuin-s2", "tsuin-ada"):
                sel = [d for s, d in zip(SEEDS, draws) if _box_of(prereg, s) == host]
                per_box[host] = _summ_draws(sel)
            out["arms"][arm][str(n)] = {"pooled": _summ_draws(draws), "per_box": per_box}
    return out


def _cell_names(prereg: Dict[str, Any]) -> List[Tuple[str, int, int, str]]:
    cells = [(ARM_GENTLE, n, s, "primary") for n in RUNGS for s in SEEDS]
    cells += [(ARM_X64, n, s, "x64") for n in option_rungs(prereg) for s in SEEDS]
    return cells


def compute_telemetry(prereg: Dict[str, Any], results_dir: Path | str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cells": {}, "reference": prereg.get("telemetry_reference", {}).get("source")}
    for arm, n, s, kind in _cell_names(prereg):
        cdir = cell_dir(results_dir, prereg, arm, n, s)
        name = cdir.name
        trp = cdir / f"{name}-train-run.json"
        if not trp.is_file():
            raise GateHalt(EXIT_INSTRUMENT, f"missing train-run {trp}")
        rep = trained_for(_load_json(trp), kind, n, prereg)
        out["cells"][name] = {"arm": arm, "n": n, "seed": s, "box": _box_of(prereg, s), "kind": kind,
                              "trained_pass": rep["pass"], "failures": rep["failures"], **rep["telemetry"]}
    return out


def compute_recall(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    subsets = {(r["n"], r["seed"]): r for r in prereg["recall_subsets"]}
    out: Dict[str, Any] = {"cells": {}, "pooled": {}}
    for arm, rungs in ((ARM_GENTLE, list(RUNGS)), (ARM_X64, option_rungs(prereg))):
        for n in rungs:
            gaps_arm, gaps_sft = [], []
            for s in SEEDS:
                sub = subsets[(n, s)]
                expect = 2 * sub["records"]
                rec = draw_record(new_draw_path(results_dir, prereg, arm, n, s, "recall"), expect)
                if rec["heldout_sha256"] != sub["file_sha256"]:
                    raise GateHalt(EXIT_INSTRUMENT, f"{rec['path']} did not run on njk's recall subset n={n} s={s}")
                held = draw_record(new_draw_path(results_dir, prereg, arm, n, s, "heldout"))
                sft_rec = reused_draw(prereg, "recall", ARM_SFT, n, s, repo_root, expect)
                sft_held = reused_draw(prereg, "heldout", ARM_SFT, n, s, repo_root)
                g_arm, g_sft = rec["s"] - held["s"], sft_rec["s"] - sft_held["s"]
                gaps_arm.append(g_arm)
                gaps_sft.append(g_sft)
                out["cells"][f"{CELL_PREFIX[arm]}-n{n}-s{s}"] = {
                    "recall_s": rec["s"], "heldout_s": held["s"], "gap": g_arm,
                    "sft_recall_s": sft_rec["s"], "sft_heldout_s": sft_held["s"], "sft_gap": g_sft}
            out["pooled"][f"{arm}|{n}"] = {"mean_gap": _mean(gaps_arm), "sft_mean_gap": _mean(gaps_sft)}
    return out


def compute_cost(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    sb = prereg["serving_budget"]
    new_tok = sb["max_new_tokens"]
    tokens = {
        ARM_GENTLE: {"k": 0, "median_prompt_tokens": sb["k0_median_prompt_tokens"], "max_prompt_tokens": sb["k0_max_prompt_tokens"]},
        ARM_X64: {"k": 0, "median_prompt_tokens": sb["k0_median_prompt_tokens"], "max_prompt_tokens": sb["k0_max_prompt_tokens"]},
        ARM_SFT: {"k": 0, "median_prompt_tokens": sb["k0_median_prompt_tokens"], "max_prompt_tokens": sb["k0_max_prompt_tokens"]},
        ARM_CEIL: {"k": 1, "median_prompt_tokens": sb["ceil_k1_median_max"][0], "max_prompt_tokens": sb["ceil_k1_median_max"][1],
                   "as_run_median_max": sb["ceil_k1_as_run_median_max"]},
    }
    for t in tokens.values():
        total = t["max_prompt_tokens"] + new_tok
        t["max_total_tokens"] = total
        t["L4"] = "PASS" if total <= sb["L4_budget"] else "FAIL"
        t["T4"] = "PASS" if total <= sb["T4_budget"] else "FAIL"
    arms: Dict[str, Any] = {}
    for arm, rungs in _arms_for(prereg):
        arms[arm] = {str(n): {"mean_s": _mean([d["s"] for d in load_arm(results_dir, prereg, arm, n, repo_root)]),
                              **tokens[arm]} for n in rungs}
    ledgers: Dict[str, Any] = {}
    for host in ("tsuin-s2", "tsuin-ada"):
        p = Path(results_dir) / host / f"gpu-ledger-{host}.json"
        if not p.is_file():
            raise GateHalt(EXIT_INSTRUMENT, f"missing ledger {p} (never defaulted)")
        ledgers[host] = _load_json(p).get("cumulative_gpu_h")
    runtimes: Dict[str, Any] = {}
    for arm, n, s, kind in _cell_names(prereg):
        cdir = cell_dir(results_dir, prereg, arm, n, s)
        trp = cdir / f"{cdir.name}-train-run.json"
        hist = _load_json(trp).get("log_history") or [] if trp.is_file() else []
        summ = next((e for e in reversed(hist) if "train_runtime" in e), {})
        runtimes[cdir.name] = summ.get("train_runtime")
    budget = prereg["budget"]
    active = budget.get("active_option", "A")
    return {"arms": arms, "tokens_note": "prompt tokens per arm beside S (D-11); GENTLE/X64/SFT serve with the k=0 prompt",
            "gpu_h_per_box": ledgers, "gpu_h_total": sum(v for v in ledgers.values() if v is not None),
            "estimate_gpu_h": budget["estimate_gpu_h"].get(active), "active_option": active,
            "per_box_halt_gpu_h": budget["per_box_halt_gpu_h"].get(active),
            "quoted_to_user_gpu_h": budget.get("quoted_to_user_gpu_h"), "train_runtime_s": runtimes}


def _secondary_cmd(fn):
    def _cmd(args: argparse.Namespace) -> int:
        def _go():
            prereg = _load_json(args.prereg)
            if fn is compute_telemetry:
                report = fn(prereg, args.results_dir)
            else:
                report = fn(prereg, args.results_dir, args.repo_root)
            return report_or_check(args.out, report, args.check, fn.__name__.replace("compute_", ""))
        return _run_gate(_go)
    return _cmd


# =============================================================================
# manifest (write-once 43 / compare 40)
# =============================================================================


def compute_manifest(root: Path | str) -> Dict[str, Any]:
    root = Path(root).expanduser()
    if not root.is_dir():
        raise GateHalt(EXIT_NJK_TREE, f"manifest root {root} is not a directory")
    files: Dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            files[str(p.relative_to(root))] = _sha256_file(p)
    return {"root": str(root), "n_files": len(files), "files": dict(sorted(files.items()))}


def compare_manifests(pre: Dict[str, Any], post: Dict[str, Any]) -> Dict[str, Any]:
    a, b = pre.get("files", {}), post.get("files", {})
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
    return {"unchanged": not (added or removed or changed), "added": added, "removed": removed, "changed": changed}


def cmd_manifest(args: argparse.Namespace) -> int:
    def _go():
        if args.action == "write":
            t0 = time.time()
            m = compute_manifest(args.root)
            write_once(args.out, m)
            print(f"manifest written: {args.out} ({m['n_files']} files, {time.time() - t0:.1f}s)")
            return 0
        res = compare_manifests(_load_json(args.pre), _load_json(args.post))
        if args.out:
            _write(args.out, res)
        if not res["unchanged"]:
            raise GateHalt(EXIT_NJK_TREE, f"NJK-TREE-CHANGED: {res}")
        print("manifest compare OK: njk tree byte-unchanged")
        return 0
    return _run_gate(_go)


# =============================================================================
# inventory (exit 38)
# =============================================================================


def required_outputs(prereg: Dict[str, Any], host: str) -> List[str]:
    seeds = _box_seeds(prereg, host)
    i8 = prereg["i8_adapter_bridge_expected"][host]["run_name"]
    cal = prereg["cal_stock_expected"]["on_box_run_name"]
    out = [
        f"bridge/{cal}.json", f"bridge/{cal}.DONE", f"bridge/{i8}.json", f"bridge/{i8}.DONE",
        f"bridge/rk8-i7-precheck-{host}.json", f"bridge/rk8-instrument-{host}.json",
        f"controls/rk8-controls-{host}.json", f"controls-{host}.DONE",
        f"njk-manifest-pre-{host}.json", f"njk-manifest-post-{host}.json",
        f"gpu-ledger-{host}.json", f"backend-{host}.json",
    ]
    cells = [("gentle", n, s) for n in RUNGS for s in seeds]
    cells += [("x64", n, s) for n in option_rungs(prereg) for s in seeds]
    for pre, n, s in cells:
        c = f"{pre}-n{n}-s{s}"
        out += [f"{c}/{c}.TRAINED", f"{c}/{c}-train-run.json", f"{c}/trained-gate.json",
                f"{c}/adapter/adapter_model.safetensors",
                f"{c}/{c}-heldout-seed{EVAL_SEED}.json", f"{c}/{c}-heldout.DONE",
                f"{c}/{c}-recall-seed{EVAL_SEED}.json", f"{c}/{c}-recall.DONE"]
    return out


def cmd_inventory(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        req = required_outputs(prereg, args.host)
        root = Path(args.out_dir).expanduser()
        missing = [r for r in req if not (root / r).is_file()]
        res = {"host": args.host, "checked": len(req), "missing": missing}
        _write(args.out, res)
        if missing:
            for r in missing:
                _log(f"  missing: {r}")
            raise GateHalt(EXIT_INVENTORY, f"INVENTORY on {args.host}: {len(missing)} of {len(req)} outputs missing")
        print(f"inventory OK on {args.host}: {len(req)}/{len(req)}")
        return 0
    return _run_gate(_go)


# =============================================================================
# ledger (cumulative across invocations, exit 32)
# =============================================================================


def ledger_update(ledger_path: Path | str, host: str, session_start: int, now: int, cap: float, step: str) -> Dict[str, Any]:
    """Each runner invocation is one session keyed by its start epoch; cumulative = sum over
    sessions of (last check - start). A relaunch adds a session and never resets the total."""
    p = Path(ledger_path)
    led = _load_json(p) if p.is_file() else {"host": host, "sessions": {}}
    sessions = led.setdefault("sessions", {})
    key = str(int(session_start))
    sessions[key] = {"start": int(session_start), "last": int(now), "last_step": step}
    cum = sum(max(0, v["last"] - v["start"]) for v in sessions.values()) / 3600.0
    led.update({"host": host, "cumulative_gpu_h": cum, "cap_gpu_h": cap, "checked_at": step})
    _write(p, led)
    if cum > cap:
        raise GateHalt(EXIT_BUDGET, f"BUDGET HALT on {host}: cumulative {cum:.3f} GPU-h > {cap} at step {step!r}")
    return led


def active_cap(prereg: Dict[str, Any]) -> float:
    opt = prereg.get("exposure_matched_option") or {}
    if opt.get("adopted"):
        return float(opt["active_per_box_halt_gpu_h"])
    return float(prereg["budget"]["per_box_halt_gpu_h"]["A"])


def cmd_ledger(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        cap = args.cap if args.cap is not None else active_cap(prereg)
        led = ledger_update(args.ledger, args.host, args.session_start, args.now or int(time.time()), cap, args.step)
        print(f"ledger {args.host}: {led['cumulative_gpu_h']:.3f} / {cap} GPU-h at {args.step}")
        return 0
    return _run_gate(_go)


# =============================================================================
# controls evidence (write-once; 22 on any deviation) + record-control
# =============================================================================


def cmd_controls(args: argparse.Namespace) -> int:
    def _go():
        prog = _load_json(args.progress)
        runs = prog.get("runs", [])
        all_expected = bool(runs) and all(r["expected"] == r["actual"] and r.get("ok", True) for r in runs)
        names = [r["control"] for r in runs]
        if args.require:
            missing = [c for c in args.require.split(",") if c not in names]
            if missing:
                all_expected = False
        ev = {"host": args.host, "runs": runs, "all_expected": all_expected,
              "instrument_pin_sha256": _sha256_file(args.pin) if args.pin and Path(args.pin).is_file() else None}
        write_once(args.out, ev)
        if not all_expected:
            raise GateHalt(EXIT_INSTRUMENT, f"live controls deviated on {args.host}: {runs}")
        print(f"controls OK on {args.host}: {len(runs)} runs, all_expected")
        return 0
    return _run_gate(_go)


def cmd_record_control(args: argparse.Namespace) -> int:
    p = Path(args.file)
    data = _load_json(p) if p.is_file() else {"controls": []}
    data["controls"].append({"scope": args.scope, "control": args.name, "expected": args.expected,
                             "actual": args.actual, "match": args.expected == args.actual,
                             **({"note": args.note} if args.note else {})})
    data["all_expected"] = all(c["match"] for c in data["controls"])
    _write(p, data)
    print(f"recorded {args.scope}:{args.name} expected={args.expected} actual={args.actual}")
    return 0 if args.expected == args.actual else 1


# =============================================================================
# order
# =============================================================================


def _git(args: Sequence[str], cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def check_order_rk8(commits: Sequence[Tuple[str, str, Sequence[str]]], quick_rel: str) -> Dict[str, Any]:
    """`commits` oldest-first as (sha, subject, added_paths). Pooling (the first commit adding
    rk8-pooling.json) must precede the first commit adding any GENTLE/X64 result file."""
    pooling_rel = f"{quick_rel}/rk8-pooling.json"
    idx_prereg = next((i for i, c in enumerate(commits) if c[1].startswith("prereg(260918-rk8)")), None)
    idx_appr = next((i for i, c in enumerate(commits) if c[1].startswith("approval(260918-rk8)")), None)
    idx_pool = next((i for i, c in enumerate(commits) if pooling_rel in c[2]), None)
    import re as _re
    pat = _re.compile(_re.escape(quick_rel) + r"/results/.*/(gentle|x64)-n\d+-s\d+/")
    idx_res = next((i for i, c in enumerate(commits) if any(pat.search(p) for p in c[2])), None)
    v: List[str] = []
    if idx_prereg is None:
        v.append("no prereg(260918-rk8) commit")
    if idx_appr is None:
        v.append("no approval(260918-rk8) commit")
    if idx_pool is None:
        v.append("no commit adds rk8-pooling.json")
    if idx_prereg is not None and idx_appr is not None and idx_prereg >= idx_appr:
        v.append("prereg does not precede approval")
    if idx_appr is not None and idx_pool is not None and idx_appr >= idx_pool:
        v.append("approval does not precede pooling")
    if idx_pool is not None and idx_res is not None and idx_pool >= idx_res:
        v.append("pooling does not precede the first GENTLE result commit")
    return {"ok": not v, "violations": v, "prereg_idx": idx_prereg, "approval_idx": idx_appr,
            "pooling_idx": idx_pool, "first_result_idx": idx_res}


def cmd_order(args: argparse.Namespace) -> int:
    quick = Path(args.quick_dir).resolve()
    rel = str(quick.relative_to(REPO_ROOT))
    log = _git(["log", "--reverse", "--format=%H%x09%s", "--", rel])
    commits = []
    for line in log.splitlines():
        sha, subj = line.split("\t", 1)
        added = _git(["show", "--name-only", "--diff-filter=A", "--format=", sha]).split()
        commits.append((sha, subj, added))
    res = check_order_rk8(commits, rel)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


# =============================================================================
# pin (import closure) / parity (exit 3)
# =============================================================================


def _module_file(name: str, search: Sequence[Path]) -> Optional[Path]:
    parts = name.split(".")
    for base in search:
        cand = base.joinpath(*parts)
        for p in (cand.with_suffix(".py"), cand / "__init__.py"):
            if p.is_file():
                return p
    return None


def import_closure(entries: Iterable[Path], tsuin_root: Path = REPO_ROOT / "tsuin_server2") -> Set[Path]:
    """Static import closure (every `import X` / `from X import ...`, including function-level
    imports) restricted to files inside tsuin_server2/, resolved the way the runtime resolves
    them (PYTHONPATH = training/ then tsuin_server2/)."""
    search = [tsuin_root / "training", tsuin_root]
    seen: Set[Path] = set()
    stack = [Path(e).resolve() for e in entries]
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        names: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.append(node.module)
                names += [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            mf = _module_file(name, search)
            if mf is not None and tsuin_root.resolve() in mf.resolve().parents:
                stack.append(mf.resolve())
    return seen


def pin_file_list(quick_dir: Path = QUICK_DIR_DEFAULT) -> List[Path]:
    quick_dir = Path(quick_dir)
    entries = [_TRAINING_DIR / "teacher_tinygentle_run.py", _TRAINING_DIR / "teacher_tinygentle_gates.py",
               quick_dir / "rk8_prereg_check.py"]
    closure = import_closure(entries)
    files = set(closure)
    files |= {quick_dir / "run-rk8.sh", quick_dir / "rk8-prereg.json", quick_dir / "260918-rk8-PREREG.md",
              quick_dir / "260918-rk8-CONTEXT.md", quick_dir / tgr.APPROVAL_NAME,
              quick_dir / "rk8_prereg_check.py",
              JO2_QUICK_DIR_DEFAULT / "jo2-env.sh",
              REPO_ROOT / "teacher_twin" / "app.py", REPO_ROOT / "teacher_twin" / "data" / "samples.json"}
    return sorted((Path(p).resolve() for p in files), key=lambda p: str(p))


def compute_pin(quick_dir: Path = QUICK_DIR_DEFAULT, base: Optional[str] = None) -> Dict[str, Any]:
    files = pin_file_list(quick_dir)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise GateHalt(EXIT_PIN, f"pin: files missing {missing}")
    root = REPO_ROOT.resolve()
    hashes = {str(p.relative_to(root)): _sha256_file(p) for p in files}
    return {
        "campaign": "260918-rk8",
        "protected_diff_base": base,
        "protected_diff_base_rule": "Task 1's prereg commit (b2227a7...): R-1 asserts an empty git diff from it over the njk and mkg quick dirs",
        "closure_entries": ["tsuin_server2/training/teacher_tinygentle_run.py",
                            "tsuin_server2/training/teacher_tinygentle_gates.py",
                            str((Path(quick_dir) / "rk8_prereg_check.py").resolve().relative_to(root))],
        "closure_rule": "static import closure within tsuin_server2/ + files loaded by path (teacher_twin/app.py, data/samples.json via teacher_style; rk8_prereg_check.py via the gates; jo2-env.sh via run-rk8.sh)",
        "n_files": len(hashes),
        "file_hashes": hashes,
    }


def cmd_pin(args: argparse.Namespace) -> int:
    def _go():
        base = args.base or _git(["rev-parse", "--verify", f"{args.base_ref}^{{commit}}"]).strip()
        pin = compute_pin(Path(args.quick_dir), base)
        _write(args.out, pin)
        print(f"wrote {args.out}: {pin['n_files']} files, protected_diff_base {base}")
        return 0
    return _run_gate(_go)


def parity(pin: Dict[str, Any], scratch_root: Path | str) -> Dict[str, Any]:
    scratch_root = Path(scratch_root).expanduser()
    mismatches: List[str] = []
    for rel, expected in pin.get("file_hashes", {}).items():
        path = scratch_root / _scratch_relpath(rel)
        if not path.is_file():
            mismatches.append(f"{rel}: missing at {path}")
            continue
        actual = _sha256_file(path)
        if actual != expected:
            mismatches.append(f"{rel}: pinned={expected} on-box={actual}")
    if not pin.get("file_hashes"):
        mismatches.append("pin carries no file_hashes (a parity check over zero files is vacuous)")
    return {"ok": not mismatches, "checked": len(pin.get("file_hashes", {})), "mismatches": mismatches}


def cmd_parity(args: argparse.Namespace) -> int:
    res = parity(_load_json(args.pin), args.scratch_root)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else EXIT_PIN


# =============================================================================
# CLI
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_tinygentle_gates: 260918-rk8 pre-registered gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _p(name, fn, prereg=True):
        p = sub.add_parser(name)
        if prereg:
            p.add_argument("--prereg", default=str(PREREG_DEFAULT))
        p.set_defaults(func=fn)
        return p

    p = _p("prereg-contract", cmd_prereg_contract)
    p.add_argument("--on-box", action="store_true")
    p.add_argument("--approved-option", choices=("A", "B", "C"), default=None)

    _p("recipe-assert", cmd_recipe_assert)

    p = _p("reuse-assert", cmd_reuse_assert)
    p.add_argument("--pin", default=None)
    p.add_argument("--on-box", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--njk-out", default="~/out/njk")
    p.add_argument("--njk-quick-dir", default=None)
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--out", default=None)

    p = _p("sft-pin-assert", cmd_sft_pin_assert)
    p.add_argument("--host", required=True)
    p.add_argument("--njk-out", default="~/out/njk")

    p = _p("pairs-chain", cmd_pairs_chain)
    p.add_argument("--host", default=None)
    p.add_argument("--local", action="store_true", help="all 8 cells against the committed train-runs")
    p.add_argument("--njk-out", default="~/out/njk")
    p.add_argument("--corpus", default=str(tgr.JO2_CORPUS_DIR_DEFAULT))
    p.add_argument("--scratch-dir", required=True)
    p.add_argument("--repo-root", default=str(REPO_ROOT))

    p = _p("instrument", cmd_instrument)
    p.add_argument("--bridge-dir", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--stage", choices=("i7", "all"), default="all")
    p.add_argument("--out", required=True)

    p = _p("pooling", cmd_pooling, prereg=False)
    p.add_argument("--d2", required=True)
    p.add_argument("--ada", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    p = _p("trained", cmd_trained)
    p.add_argument("--train-run", required=True)
    p.add_argument("--kind", choices=("primary", "x64", "smoke"), required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    p = _p("verdict", cmd_verdict)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--pooling", required=True)
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--njk-crossover-final", default=str(NJK_QUICK_DIR_DEFAULT / "njk-crossover-final.json"))
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    for name, fn in (("per-check", compute_per_check), ("telemetry", compute_telemetry),
                     ("recall", compute_recall), ("cost", compute_cost)):
        p = _p(name, _secondary_cmd(fn))
        p.add_argument("--results-dir", required=True)
        p.add_argument("--repo-root", default=str(REPO_ROOT))
        p.add_argument("--out", required=True)
        p.add_argument("--check", action="store_true")

    p = _p("manifest", cmd_manifest, prereg=False)
    p.add_argument("action", choices=("write", "compare"))
    p.add_argument("--root", default="~/out/njk")
    p.add_argument("--out", default=None)
    p.add_argument("--pre", default=None)
    p.add_argument("--post", default=None)

    p = _p("inventory", cmd_inventory)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--out", required=True)

    p = _p("ledger", cmd_ledger)
    p.add_argument("--ledger", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--session-start", type=int, required=True)
    p.add_argument("--now", type=int, default=None)
    p.add_argument("--cap", type=float, default=None)
    p.add_argument("--step", required=True)

    p = _p("controls", cmd_controls, prereg=False)
    p.add_argument("--progress", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--require", default=None, help="comma-separated control names that must be present")
    p.add_argument("--pin", default=None)
    p.add_argument("--out", required=True)

    p = _p("record-control", cmd_record_control, prereg=False)
    p.add_argument("--file", required=True)
    p.add_argument("--scope", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--actual", type=int, required=True)
    p.add_argument("--note", default=None)

    p = _p("order", cmd_order, prereg=False)
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))

    p = _p("pin", cmd_pin, prereg=False)
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--base", default=None)
    p.add_argument("--base-ref", default="b2227a7")
    p.add_argument("--out", required=True)

    p = _p("parity", cmd_parity, prereg=False)
    p.add_argument("--pin", required=True)
    p.add_argument("--scratch-root", required=True)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
