"""Pre-registered gates for 260919-cfq (GENTLE / GENTLE-X64 vs SFT at n=64 with 8 seeds).

Written and committed BEFORE any cfq GPU result exists. Every formula transcribes
`260919-cfq-PREREG.md` / `cfq-prereg.json`; this module invents no threshold. Only the ADOPTED
arm plan (XG) and inference variant (REPLICATE) are implemented: no other rule can be computed
after data (D-06, T-cfq-02).

Reused unchanged (never reimplemented): `teacher_mech_gates.band_c`, `sigma_c_d1r`,
`misquote_guard`, `ceil4`, `_completions_sha256`; `rlvr_lesion_stats.exact_permutation_p`;
`teacher_tinygentle_gates.draw_record`, `assert_same_path`, `write_once`, `compute_manifest`,
`compare_manifests`, `import_closure`, `ledger_update`, `parity`, `instrument_report`, `_dumps`;
`teacher_fewshot_run.write_subset` / `subset_sha_gate`; every run-side gate in `teacher_cfq_run`.
rk8's SEEDS / RUNGS / se_pair_paired are NOT reused (se_pair_paired divides by 2, correct only
at 4 seeds).

New here: `se_pair_paired_k` (divides by sqrt(k)), a direction-aware one-sided exact 4v4
enumeration for the REPLICATE fresh leg, `math.fsum` in every new mean, an interpreter record in
every gate-written JSON and a named exit 45 when --check runs under another Python version.

Subcommands (every report subcommand re-verifies itself with --check: exit 42, or 45 when the
recorded interpreter differs from the running one):
    prereg-contract, recipe-assert, sft-recipe-assert        -- exit 39
    reuse-assert      -- R-1 (28), protected-diff base from cfq-instrument-pin.json (37)
    subset-assert, recall-subset-assert                      -- exit 30
    pin-chain         -- minted pin (3) + pairs chain (44)
    instrument        -- I-7 / I-8, PASS-EXACT or 22, write-once 43
    pooling           -- D-11
    trained, sft-trained                                     -- exit 41 (13 / 31 for SFT M4 / M17)
    verdict           -- POLISH at n=64, XG + REPLICATE only
    per-check / telemetry / recall / cost                    -- descriptive (D-17), tokens per arm
    manifest          -- write-once (43) / compare (40) over ~/out/njk AND ~/out/rk8
    inventory (38), ledger (32), controls / record-control, interpreter, order, pin / parity (3)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from teacher_mech_gates import (  # noqa: E402
    _completions_sha256,
    band_c,
    ceil4,
    misquote_guard,
    sigma_c_d1r,
)
from rlvr_lesion_stats import exact_permutation_p  # noqa: E402
import teacher_tinygentle_gates as tgg  # noqa: E402  (generic helpers, read-only)
from teacher_tinygentle_gates import GateHalt, _dumps, _run_gate  # noqa: E402
import teacher_cfq_run as cr  # noqa: E402

EXIT_PIN = 3
EXIT_INSTRUMENT = 22
EXIT_REUSE = 28
EXIT_SUBSET = 30
EXIT_BUDGET = 32
EXIT_REUSE_BASE_UNRESOLVED = 37
EXIT_INVENTORY = 38
EXIT_CONTRACT = 39
EXIT_READONLY_TREE = 40
EXIT_NOT_TRAINED = 41
EXIT_CHECK = 42
EXIT_WRITE_ONCE = 43
EXIT_PAIRS_CHAIN = 44
EXIT_INTERPRETER = 45

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = cr.QUICK_DIR_DEFAULT
QUICK_ROOT = REPO_ROOT / ".planning" / "quick"
NJK_QUICK_DIR = QUICK_ROOT / "260917-njk-few-shot-retrieval-vs-training-at-tiny-c"
RK8_QUICK_DIR = QUICK_ROOT / "260918-rk8-gentle-dpo-on-njk-sft-adapters-at-n-16-a"
MKG_QUICK_DIR = QUICK_ROOT / "260916-mkg-settle-gentle-vs-sft-at-n-8"
JO2_QUICK_DIR = QUICK_ROOT / "260913-jo2-teacher-dpo-layer-localization-sweep"
PREREG_DEFAULT = QUICK_DIR_DEFAULT / cr.PREREG_NAME
PIN_NAME = "cfq-instrument-pin.json"
CHECKER_NAME = "cfq_prereg_check.py"

RUNG = 64
EVAL_SEED = 101
HELDOUT_N = 120
HOSTS = ("tsuin-s2", "tsuin-ada")
ARM_SFT, ARM_GENTLE, ARM_X64 = "SFT", "GENTLE", "X64"
CELL_PREFIX = {ARM_SFT: "sft", ARM_GENTLE: "gentle", ARM_X64: "x64"}
PLAN_ARMS = {"XG": {"primary": ARM_X64, "secondary": ARM_GENTLE}}
SAME_PATH_REFERENCE_SEED = {"tsuin-s2": 21, "tsuin-ada": 23}

# The only inference variant and arm plan with an implementation (D-06: T2 implements only the
# adopted variant, so no other rule can be computed after data).
IMPLEMENTED_INFERENCE = ("REPLICATE",)
IMPLEMENTED_ARM_PLANS = ("XG",)

# Read-only modules the protected diff covers (D-14), besides the njk / rk8 / mkg quick dirs.
PROTECTED_MODULES = (
    "tsuin_server2/training/teacher_tinygentle_run.py", "tsuin_server2/training/teacher_tinygentle_gates.py",
    "tsuin_server2/training/teacher_fewshot_run.py", "tsuin_server2/training/teacher_fewshot_gates.py",
    "tsuin_server2/training/teacher_polish_run.py", "tsuin_server2/training/teacher_polish_gates.py",
    "tsuin_server2/training/teacher_settle_run.py", "tsuin_server2/training/teacher_settle_gates.py",
    "tsuin_server2/training/teacher_mech_run.py", "tsuin_server2/training/teacher_mech_gates.py",
    "tsuin_server2/training/teacher_mech_eval.py", "tsuin_server2/training/rlvr_lesion_stats.py",
)


def _log(msg: str) -> None:
    print(f"[teacher_cfq_gates] {msg}", file=sys.stderr, flush=True)


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmean(xs: Sequence[float]) -> float:
    xs = list(xs)
    if not xs:
        raise GateHalt(EXIT_INSTRUMENT, "mean of an empty list (a missing input is never defaulted)")
    return math.fsum(xs) / len(xs)


def _write(path: Path | str, data: Dict[str, Any]) -> None:
    cr.write_record(path, data)


# =============================================================================
# interpreter guard (45) + report/--check (42)
# =============================================================================


def interpreter_precheck(out: Path | str) -> None:
    """--check first compares the interpreter recorded in the committed report with the running
    one: a different Python version is exit 45 (named), never a confusing 42 (rk8 anomaly 2)."""
    out = Path(out)
    if not out.is_file():
        return
    try:
        rec = (_load_json(out).get("interpreter") or {})
    except (ValueError, AttributeError):
        return
    running = platform.python_version()
    if rec.get("python_version") != running:
        raise GateHalt(EXIT_INTERPRETER,
                       f"INTERPRETER-MISMATCH: {out} was written under Python {rec.get('python_version')!r} "
                       f"but --check is running under {running} ({sys.executable}); every cfq report is produced "
                       "and checked under the pinned interpreter (cfq-prereg.json interpreter_pin)")


def report_or_check(out: Path | str, report: Dict[str, Any], check: bool, label: str) -> int:
    out = Path(out)
    text = _dumps(cr.with_interpreter(report))
    if check:
        interpreter_precheck(out)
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


def write_once(path: Path | str, data: Dict[str, Any]) -> bool:
    return tgg.write_once(path, cr.with_interpreter(data))


def _adopted(prereg: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return cr.adopted(prereg)
    except SystemExit:
        raise GateHalt(EXIT_CONTRACT, "design_options.adopted is missing or malformed")


def _new_seeds(prereg: Dict[str, Any], host: Optional[str] = None) -> List[int]:
    new = _adopted(prereg)["seed_map"]["new"]
    hosts = [host] if host else list(HOSTS)
    return [int(s) for h in hosts for s in new.get(h, [])]


def _reused_seeds(prereg: Dict[str, Any], host: Optional[str] = None) -> List[int]:
    re_ = _adopted(prereg)["seed_map"]["reused"]
    hosts = [host] if host else list(HOSTS)
    return [int(s) for h in hosts for s in re_.get(h, [])]


def _box_of(prereg: Dict[str, Any], seed: int) -> str:
    sm = _adopted(prereg)["seed_map"]
    for role in ("reused", "new"):
        for host, seeds in sm[role].items():
            if int(seed) in [int(s) for s in seeds]:
                return host
    raise GateHalt(EXIT_INSTRUMENT, f"seed {seed} belongs to no box in the adopted seed map")


# =============================================================================
# prereg-contract (39)
# =============================================================================


def _load_checker(quick_dir: Path):
    path = Path(quick_dir) / CHECKER_NAME
    if not path.is_file():
        raise GateHalt(EXIT_CONTRACT, f"{path} is missing")
    spec = importlib.util.spec_from_file_location("cfq_prereg_check", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _approved_option(quick_dir: Path) -> Optional[str]:
    p = Path(quick_dir) / cr.APPROVAL_NAME
    if not p.is_file():
        return None
    o = _load_json(p).get("option_chosen") or {}
    return f"{o.get('arm_plan')},{o.get('inference')}" if o.get("arm_plan") else None


def on_box_contract(prereg: Dict[str, Any], mod, quick_dir: Path) -> List[str]:
    """The checks a box can make without the Mac-only committed trees (those are pinned by sha
    and re-hashed by reuse-assert): interpreter, both recipes through the real builders, rank /
    date / model, corpus sha + every subset pin regenerated through write_subset, every recall
    subset pin, the step schedule, no top-level sft_adapter_pins, the adopted block. Paths are
    resolved from the prereg's own quick dir (the box mirrors quick dirs as siblings under
    ~/rlvr-scratch/quick), never from the checker's repo-relative constants."""
    import tempfile
    from teacher_fewshot_run import ids_sha256, pairs_file_sha256

    ran: List[str] = []
    mod.check_interpreter(prereg)
    ran.append("interpreter")
    for arm in ("gentle", "gentle-x64"):
        cr.dpo_recipe_assert(prereg, arm)
    cr.sft_recipe_assert(prereg)
    ran.append("recipes")
    mod.require(mod.tm.resolve_rank([12, 13, 14, 15], prereg) == 36, "c", "resolve_rank != 36")
    mod.require(bool(prereg.get("model", {}).get("base_model")), "c", "model.base_model missing")
    mod.require(prereg["date_pin"]["pinned_date"] == "14 September 2026", "c", "pinned_date")
    mod.require(prereg["eval_seed"] == EVAL_SEED, "c", "eval_seed")
    mod.require(prereg["negative_controls"]["live_expected_exits_per_box"] == mod.CFQ_LIVE_EXITS_PER_BOX, "c",
                "live_expected_exits_per_box")
    ran.append("c")
    corpus = Path(quick_dir).parent / JO2_QUICK_DIR.name / "corpus"
    cp = prereg["corpus_pin"]
    mod.require(cp["pairs_train"]["file_sha256"] == _sha256_file(corpus / "pairs-train.json"), "d", "pairs-train sha")
    mod.require(cp["heldout"]["file_sha256"] == _sha256_file(corpus / "heldout.json"), "d", "heldout sha")
    rs = {int(r["seed"]): r for r in prereg["recall_subsets"]}
    seeds = sorted(int(s) for s in prereg["subsets"][str(RUNG)])
    mod.require(seeds == list(range(21, 33)), "d", f"subsets['64'] seeds {seeds}")
    with tempfile.TemporaryDirectory(prefix="cfq-onbox-contract-") as scratch:
        for s in seeds:
            sub = Path(scratch) / f"subset-n{RUNG}-s{s}.json"
            data = cr.write_subset(RUNG, s, corpus / "pairs-train.json", sub)
            pin = {"ids_sha256": ids_sha256(data["njk_subset"]["ids"]), "pairs_file_sha256": pairs_file_sha256(sub)}
            mod.require(prereg["subsets"][str(RUNG)][str(s)] == pin, "d", f"seed {s} subset pin")
            h = hashlib.sha256(recall_subset_text(sub).encode("utf-8")).hexdigest()
            mod.require(h == rs[s]["file_sha256"], "e", f"seed {s} recall subset pin")
    ran += ["d", "e"]
    mod.check_h(prereg)
    ran.append("h")
    mod.require("sft_adapter_pins" not in prereg, "f", "top-level sft_adapter_pins present")
    ran.append("f-shape")
    ad = prereg["design_options"]["adopted"]
    mod.require(isinstance(ad, dict), "m", "adopted is null")
    pair = prereg["design_options"]["pairs"][f"{ad['arm_plan']}+{ad['inference']}"]
    for k in ("seed_map", "per_box_halt_gpu_h", "campaign_cap_gpu_h"):
        mod.require(ad[k] == pair[k], "m", f"adopted.{k} != pairs.{k}")
    ran.append("m-adopted")
    for name in (cr.PREREG_MD_NAME, cr.CONTEXT_MD_NAME):
        mod.require((Path(quick_dir) / name).is_file(), "n", f"{name} missing")
    ran.append("n-files")
    return ran


def prereg_contract(prereg_path: Path | str, on_box: bool = False, approved_option: Optional[str] = None) -> List[str]:
    prereg_path = Path(prereg_path)
    quick_dir = prereg_path.parent
    mod = _load_checker(quick_dir)
    if on_box:
        try:
            return on_box_contract(_load_json(prereg_path), mod, quick_dir)
        except mod.InterpreterMismatch as exc:
            raise GateHalt(EXIT_INTERPRETER, str(exc))
        except (mod.ContractError, KeyError, FileNotFoundError, TypeError, ValueError, SystemExit) as exc:
            raise GateHalt(EXIT_CONTRACT, f"on-box prereg contract failed: {exc!r}")
    argv = ["--prereg", str(prereg_path)]
    approved_option = approved_option or _approved_option(quick_dir)
    if approved_option:
        argv += ["--approved-option", approved_option]
    rc = mod.main(argv)
    if rc == mod.EXIT_INTERPRETER:
        raise GateHalt(EXIT_INTERPRETER, "cfq_prereg_check: INTERPRETER-MISMATCH")
    if rc != 0:
        raise GateHalt(EXIT_CONTRACT, f"cfq_prereg_check exited {rc}")
    return ["a..n (full)"]


def cmd_prereg_contract(args: argparse.Namespace) -> int:
    def _go():
        ran = prereg_contract(args.prereg, args.on_box, args.approved_option)
        print(f"cfq prereg contract OK ({'on-box' if args.on_box else 'full'}; {','.join(ran)})")
    return _run_gate(_go)


def cmd_recipe_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        arms = ("gentle", "gentle-x64") if args.arm == "all" else (args.arm,)
        for arm in arms:
            kw = cr.dpo_recipe_assert(prereg, arm)
            print(f"recipe-assert OK ({arm}): beta={kw['beta']} lr={kw['learning_rate']} "
                  f"epochs={kw.get('num_train_epochs')} max_steps={kw.get('max_steps')} "
                  f"batch={kw['per_device_train_batch_size']}x{kw['gradient_accumulation_steps']}")
    return _run_gate(_go)


def cmd_sft_recipe_assert(args: argparse.Namespace) -> int:
    def _go():
        kw = cr.sft_recipe_assert(_load_json(args.prereg))
        print(f"sft-recipe-assert OK: lr={kw['learning_rate']} epochs={kw['num_train_epochs']} "
              f"sched={kw['lr_scheduler_type']} warmup={kw['warmup_ratio']} wd={kw['weight_decay']} "
              f"batch={kw['per_device_train_batch_size']}x{kw['gradient_accumulation_steps']}")
    return _run_gate(_go)


# =============================================================================
# R-1 reuse-assert (28 / 37)
# =============================================================================


def resolve_reuse_base(pin_path: Path | str) -> str:
    pin_path = Path(pin_path)
    if not pin_path.is_file():
        raise GateHalt(EXIT_REUSE_BASE_UNRESOLVED,
                       f"{pin_path} does not exist -- cannot resolve protected_diff_base (never falls back to HEAD)")
    base = _load_json(pin_path).get("protected_diff_base")
    if not base:
        raise GateHalt(EXIT_REUSE_BASE_UNRESOLVED, f"{pin_path} has no protected_diff_base (never falls back to HEAD)")
    return base


def _strip_ro(p: str) -> str:
    return p.replace(" (read-only)", "").strip()


def on_box_path(committed_path: str, out_root: Path | str) -> Path:
    """Maps a committed njk / rk8 results path onto the box: `.../260917-njk-.../results/{host}/X`
    -> `{out_root}/njk/X`, `.../260918-rk8-.../results/{host}/X` -> `{out_root}/rk8/X`."""
    parts = Path(committed_path).parts
    if "results" not in parts:
        raise GateHalt(EXIT_REUSE, f"cannot map {committed_path} onto the box (no results/ segment)")
    i = parts.index("results")
    tree = "njk" if NJK_QUICK_DIR.name in parts else ("rk8" if RK8_QUICK_DIR.name in parts else None)
    if tree is None:
        raise GateHalt(EXIT_REUSE, f"cannot map {committed_path} onto the box (neither njk nor rk8)")
    return Path(out_root).expanduser() / tree / Path(*parts[i + 2:])


def _check_draw(path: Path, d: Dict[str, Any], problems: List[str]) -> Dict[str, Any]:
    if not path.is_file():
        problems.append(f"missing {path}")
        return {"path": str(path), "ok": False}
    j = _load_json(path)
    agg = j.get("aggregate", {})
    got = {"file_sha256": _sha256_file(path), "completions_sha256": _completions_sha256(j), "mean_s": agg.get("mean_s"),
           "rewrites_clean": (agg.get("guard_rates") or {}).get("rewrites_clean"), "aggregate_n": agg.get("n")}
    ok = True
    for k, v in got.items():
        if v != d.get(k):
            ok = False
            problems.append(f"{path}: {k} {v!r} != pinned {d.get(k)!r}")
    return {"path": str(path), "ok": ok}


def _check_sha(kind: str, path: Path, want: str, problems: List[str], **meta) -> Dict[str, Any]:
    ok = path.is_file() and _sha256_file(path) == want
    if not ok:
        problems.append(f"{kind} {path} missing or sha != pin")
    return {"kind": kind, "path": str(path), "ok": ok, **meta}


def protected_pathspecs() -> List[str]:
    return [str(p.relative_to(REPO_ROOT)) for p in (NJK_QUICK_DIR, RK8_QUICK_DIR, MKG_QUICK_DIR)] + list(PROTECTED_MODULES)


def reuse_assert(prereg: Dict[str, Any], pin_path: Path | str, on_box: bool = False, host: Optional[str] = None,
                 out_root: Path | str = "~/out", njk_quick_dir: Optional[Path | str] = None,
                 repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    base = resolve_reuse_base(pin_path)
    repo_root = Path(repo_root)
    problems: List[str] = []
    checks: List[Dict[str, Any]] = []

    def mine(box: str) -> bool:
        return (not on_box) or box == host

    for d in prereg["reused_draws"]:
        if mine(d["box"]):
            p = Path(_strip_ro(d["on_box_relpath"])).expanduser() if on_box else repo_root / d["committed_path"]
            checks.append({"kind": "draw", "role": d["role"], "arm": d["arm"], "seed": d["seed"],
                           **_check_draw(p, d, problems)})
    for r in prereg["recall_subsets"]:
        if int(r["seed"]) in _reused_seeds(prereg) and mine(r["box"]):
            p = Path(_strip_ro(r["on_box_relpath"])).expanduser() if on_box else repo_root / r["committed_path"]
            checks.append(_check_sha("recall_subset", p, r["file_sha256"], problems, seed=r["seed"]))
    for t in prereg["reused_train_runs"]:
        if not mine(t["box"]):
            continue
        p = on_box_path(t["committed_path"], out_root) if on_box else repo_root / t["committed_path"]
        checks.append(_check_sha("train_run", p, t["file_sha256"], problems, arm=t["arm"], seed=t["seed"]))
        if "trained_gate_path" in t:
            g = on_box_path(t["trained_gate_path"], out_root) if on_box else repo_root / t["trained_gate_path"]
            checks.append(_check_sha("trained_gate", g, t["trained_gate_sha256"], problems, arm=t["arm"], seed=t["seed"]))
    for key, meta in prereg["reused_sft_adapter_pins"]["files"].items():
        pin_host = key.split("-", 1)[1]
        if on_box and pin_host != host:
            continue
        p = (Path(njk_quick_dir).expanduser() / Path(meta["path"]).name) if on_box else repo_root / meta["path"]
        checks.append(_check_sha("pin_file", p, meta["file_sha256"], problems, key=key))
    if not on_box:
        rv = prereg["comparator_reference"]["rk8_verdict"]
        checks.append(_check_sha("rk8_verdict", repo_root / rv["path"], rv["file_sha256"], problems))

    if on_box:
        diff_empty, diff_method = True, "skipped-no-git-on-box (base resolved from the pin; the Mac asserts it)"
    else:
        specs = protected_pathspecs()
        rc = subprocess.run(["git", "diff", "--quiet", base, "--", *specs], cwd=str(repo_root)).returncode
        diff_empty, diff_method = rc == 0, "git"
        if not diff_empty:
            problems.append(f"protected diff vs {base} over {specs} is NOT empty")
    return {"base": base, "on_box": on_box, "host": host, "protected_diff_empty": diff_empty,
            "protected_diff_method": diff_method, "protected_pathspecs": protected_pathspecs(),
            "n_checked": len(checks), "checks": checks, "ok": not problems, "problems": problems}


def cmd_reuse_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        pin = args.pin or (Path(args.prereg).parent / PIN_NAME)
        rep = reuse_assert(prereg, pin, args.on_box, args.host, args.out_root, args.njk_quick_dir, args.repo_root)
        if args.out:
            _write(args.out, rep)
        if not rep["ok"]:
            raise GateHalt(EXIT_REUSE, "R-1: " + "; ".join(rep["problems"]))
        print(f"reuse-assert OK: {rep['n_checked']} items, base {rep['base']}, {rep['protected_diff_method']}")
    return _run_gate(_go)


# =============================================================================
# subset-assert / recall-subset-assert (30), pin-chain (3 / 44)
# =============================================================================


def recall_subset_text(subset_path: Path | str) -> str:
    """run-njk.sh step 6c's construction (first min(64, 24) records, build_recall_subset record
    shape, json.dump(..., indent=2) with the default ensure_ascii)."""
    from teacher_style_eval import extract_essay_from_user_turn

    subset = _load_json(subset_path)
    out = []
    for row in subset["pairs"][:min(RUNG, 24)]:
        messages = row["messages"]
        out.append({
            "id": row["id"], "topic_id": row["topic_id"], "student": row["student"],
            "submission": extract_essay_from_user_turn(messages[1]["content"]),
            "eval_messages": messages[0:2], "has_valid_chosen": True,
            "chosen": messages[3]["content"], "rejected": messages[2]["content"],
        })
    return json.dumps(out, indent=2)


def recall_pin(prereg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    for r in prereg["recall_subsets"]:
        if int(r["seed"]) == int(seed):
            return r
    raise GateHalt(EXIT_SUBSET, f"prereg has no recall_subsets pin for seed {seed}")


def subset_assert(prereg: Dict[str, Any], host: str, scratch_dir: Path | str, corpus: Path | str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"host": host, "seeds": {}}
    for s in _new_seeds(prereg, host):
        sub = Path(scratch_dir) / f"subset-n{RUNG}-s{s}.json"
        cr.write_subset(RUNG, s, Path(corpus) / "pairs-train.json", sub)
        try:
            pin = cr.subset_sha_gate(sub, RUNG, s, prereg)
        except SystemExit:
            raise GateHalt(EXIT_SUBSET, f"A-3: subset(64, {s}) != prereg pin")
        h = hashlib.sha256(recall_subset_text(sub).encode("utf-8")).hexdigest()
        if h != recall_pin(prereg, s)["file_sha256"]:
            raise GateHalt(EXIT_SUBSET, f"recall subset for seed {s} hashes to {h} != pin")
        out["seeds"][str(s)] = {**pin, "recall_subset_sha256": h}
    return out


def cmd_subset_assert(args: argparse.Namespace) -> int:
    def _go():
        rep = subset_assert(_load_json(args.prereg), args.host, args.scratch_dir, args.corpus)
        print(f"subset-assert OK on {args.host}: seeds {sorted(rep['seeds'])} (subset + recall pins)")
    return _run_gate(_go)


def cmd_recall_subset_assert(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        pin = recall_pin(prereg, args.seed)["file_sha256"]
        got = _sha256_file(args.file) if Path(args.file).is_file() else None
        if got != pin:
            raise GateHalt(EXIT_SUBSET, f"recall subset {args.file} sha {got} != pin {pin} (seed {args.seed})")
        print(f"recall-subset-assert OK: seed {args.seed} {pin[:16]}...")
    return _run_gate(_go)


def cmd_pin_chain(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        minted = cr.resolve_minted_pin(args.adapter, args.seed, args.pins_path)
        chain = cr.pairs_chain(args.subset, args.sft_train_run, args.seed, prereg, minted)
        print(f"pin-chain OK seed {args.seed}: {json.dumps(chain)}")
    return _run_gate(_go)


# =============================================================================
# instrument (I-7 / I-8) and pooling (D-11)
# =============================================================================


def cmd_instrument(args: argparse.Namespace) -> int:
    def _go():
        prereg = _load_json(args.prereg)
        report = tgg.instrument_report(prereg, args.bridge_dir, args.host, args.stage)
        report["campaign"] = cr.CAMPAIGN
        write_once(args.out, report)
        if report["state"] != "PASS-EXACT":
            raise GateHalt(EXIT_INSTRUMENT, f"bridge not PASS-EXACT on {args.host}: see {args.out}")
        print(f"instrument ({args.stage}) PASS-EXACT on {args.host}: {args.out}")
    return _run_gate(_go)


def pooling_decision(prereg: Dict[str, Any], d2: Dict[str, Any], ada: Dict[str, Any]) -> Dict[str, Any]:
    legs = {}
    for host, rep in (("tsuin-s2", d2), ("tsuin-ada", ada)):
        if rep.get("host") != host:
            raise GateHalt(EXIT_INSTRUMENT, f"pooling input for {host} names host {rep.get('host')!r}")
        for b in ("I-7", "I-8"):
            legs[f"{host}:{b}"] = (rep.get(b) or {}).get("state", "MISSING")
    pooled = all(v == "PASS-EXACT" for v in legs.values())
    return {"campaign": cr.CAMPAIGN, "rule": prereg["pooling_rule"]["rule"], "legs": legs,
            "state": "POOLED" if pooled else "HALT-INSTRUMENT", "verdict_licensed": pooled}


def cmd_pooling(args: argparse.Namespace) -> int:
    def _go():
        if args.check:
            interpreter_precheck(args.out)
        for p in (args.d2, args.ada):
            if not Path(p).is_file():
                raise GateHalt(EXIT_INSTRUMENT, f"pooling input {p} missing (never defaulted)")
        decision = pooling_decision(_load_json(args.prereg), _load_json(args.d2), _load_json(args.ada))
        rc = report_or_check(args.out, decision, args.check, "pooling")
        if rc:
            return rc
        if decision["state"] != "POOLED":
            raise GateHalt(EXIT_INSTRUMENT, f"HALT-INSTRUMENT: {decision['legs']}")
        return 0
    return _run_gate(_go)


# =============================================================================
# trained (41) / sft-trained (13 / 31 / 41)
# =============================================================================


def cmd_trained(args: argparse.Namespace) -> int:
    def _go():
        if args.check:
            interpreter_precheck(args.out)
        report = cr.dpo_trained_report(_load_json(args.train_run), args.kind, _load_json(args.prereg))
        rc = report_or_check(args.out, report, args.check, "trained")
        if rc:
            return rc
        if not report["pass"]:
            raise GateHalt(EXIT_NOT_TRAINED, f"DPO-DID-NOT-TRAIN: {report['failures']}")
        return 0
    return _run_gate(_go)


def cmd_sft_trained(args: argparse.Namespace) -> int:
    def _go():
        if args.check:
            interpreter_precheck(args.out)
        report = cr.sft_trained_report(_load_json(args.train_run), args.kind, _load_json(args.prereg))
        rc = report_or_check(args.out, report, args.check, "sft-trained")
        if rc:
            return rc
        if not report["pass"]:
            raise GateHalt(int(report["exit_code"]), f"SFT-TRAINED FAIL: {report['failures']}")
        return 0
    return _run_gate(_go)


# =============================================================================
# verdict statistics (PS-10, PS-11) -- new cfq functions, math.fsum throughout
# =============================================================================


def se_pair_paired_k(deltas: Sequence[float]) -> float:
    """ceil4(max(stdev(deltas) / sqrt(k), 0.0143)), k = number of paired seeds (PS-10). njk/rk8's
    se_pair_paired divides by 2 and is correct only at k = 4."""
    deltas = list(deltas)
    sd = statistics.stdev(deltas) if len(deltas) >= 2 else 0.0
    return ceil4(max(sd / math.sqrt(len(deltas)), 0.0143))


def one_sided_count(arm: Sequence[float], comp: Sequence[float]) -> Tuple[int, int]:
    """Direction-aware exact permutation count for ARM > COMP: the relabelings whose
    mean(group_a) - mean(group_b) >= observed - 1e-9 (exact_permutation_p's tie tolerance).
    A reversed separation counts every relabeling (p = 1.0): the leg cannot pass the wrong way
    (rk8 anomaly 3)."""
    arm, comp = list(arm), list(comp)
    pooled = arm + comp
    n, na = len(pooled), len(arm)
    observed = fmean(arm) - fmean(comp)
    count = total = 0
    for combo in combinations(range(n), na):
        cs = set(combo)
        ga = [pooled[i] for i in combo]
        gb = [pooled[i] for i in range(n) if i not in cs]
        total += 1
        if fmean(ga) - fmean(gb) >= observed - 1e-9:
            count += 1
    return count, total


def pooled_rc(draws: Sequence[Dict[str, Any]]) -> float:
    return math.fsum(d["rc"] * d["n"] for d in draws) / math.fsum(d["n"] for d in draws)


def band_call(h: Sequence[Dict[str, Any]], l: Sequence[Dict[str, Any]], sigma_c: float) -> Dict[str, Any]:
    """The literal call band_c(rc_H, N_H, k_H, rc_L, N_L, k_L, sigma_c): N = SUM of aggregate.n
    (completions; 960 at 8 draws), k = the number of draws (8)."""
    rc_h, rc_l = pooled_rc(h), pooled_rc(l)
    n_h, n_l = sum(int(d["n"]) for d in h), sum(int(d["n"]) for d in l)
    k_h, k_l = len(h), len(l)
    return {"rc_H": rc_h, "N_H": n_h, "k_H": k_h, "rc_L": rc_l, "N_L": n_l, "k_L": k_l,
            "call": "band_c(rc_H, N_H, k_H, rc_L, N_L, k_L, sigma_c)",
            "band": band_c(rc_h, n_h, k_h, rc_l, n_l, k_l, sigma_c)}


def replicate_sel(new_arm: Sequence[float], new_sft: Sequence[float], max_count: int) -> Dict[str, Any]:
    """REPLICATE's selection-valid leg: the fresh one-sided exact 4v4 p2 over seeds 25-28 in the
    direction rk8 fixed (ARM > SFT) must be <= max_count / 70."""
    count, total = one_sided_count(new_arm, new_sft)
    return {"leg": "REPLICATE fresh one-sided p2 (ARM > SFT, new seeds)", "count": count, "total": total,
            "p2": count / total, "max_count": max_count, "threshold": max_count / total,
            "pass": count <= max_count}


SEL_IMPLEMENTATIONS = {"REPLICATE": replicate_sel}


def evaluate_arm(arm_label: str, old_sft: Sequence[Dict[str, Any]], old_arm: Sequence[Dict[str, Any]],
                 new_sft: Sequence[Dict[str, Any]], new_arm: Sequence[Dict[str, Any]], sigma_c: float,
                 prereg: Dict[str, Any]) -> Dict[str, Any]:
    """PS-11 for one arm under the adopted variant. Draw records carry s (mean_s), rc
    (rewrites_clean) and n (aggregate.n). Seed order is identical across the four lists."""
    inference = _adopted(prereg)["inference"]
    if inference not in SEL_IMPLEMENTATIONS:
        raise GateHalt(EXIT_CONTRACT, f"inference variant {inference!r} has no implementation (only the adopted "
                                      f"variant is implemented: {sorted(SEL_IMPLEMENTATIONS)})")
    floors = prereg["noise_floors"]
    p_thr = floors["p_threshold"]
    S_d = list(old_sft) + list(new_sft)
    A_d = list(old_arm) + list(new_arm)
    S, A = [d["s"] for d in S_d], [d["s"] for d in A_d]
    deltas = [a - s for a, s in zip(A, S)]
    arm_higher = fmean(A) > fmean(S)
    H_d, L_d = (A_d, S_d) if arm_higher else (S_d, A_d)
    H, L = [d["s"] for d in H_d], [d["s"] for d in L_d]
    p = exact_permutation_p(H, L)
    d_hl = fmean([h - l for h, l in zip(H, L)])
    se = se_pair_paired_k(deltas)
    p_leg, d_leg = p <= p_thr, d_hl >= 2 * se
    pooled_pass = p_leg and d_leg
    max_count = round(floors["fresh_4v4_one_sided_replicate_threshold"] * 70)
    sel = SEL_IMPLEMENTATIONS[inference]([d["s"] for d in new_arm], [d["s"] for d in new_sft], max_count)
    band = band_call(H_d, L_d, sigma_c)
    guard_clear = misquote_guard(band["rc_H"], band["rc_L"], band["band"])
    if arm_higher and pooled_pass and sel["pass"]:
        state, sub = ("POLISHES" if guard_clear else "TRADES"), []
    elif (not arm_higher) and pooled_pass:
        state, sub = "DEGRADES", []
    else:
        state = "NULL"
        if arm_higher and pooled_pass and not sel["pass"]:
            sub = ["NOT-REPLICATED"]
        else:
            sub = ([] if d_leg else ["BELOW-BAR"]) + ([] if p_leg else ["NOT-SEPARATED"])
    old_d = [a["s"] - s["s"] for a, s in zip(old_arm, old_sft)]
    new_d = [a["s"] - s["s"] for a, s in zip(new_arm, new_sft)]
    return {
        "arm": arm_label, "inference": inference, "k": len(A), "H": arm_label if arm_higher else ARM_SFT,
        "state": state, "sub_labels": sub,
        "pooled": {"p_two_sided": p, "p_threshold": p_thr, "p_leg": p_leg,
                   "permutation_floor": floors["permutation_floor_8v8_two_sided"],
                   "d_H_minus_L": d_hl, "se_pair_paired_k": se, "two_se": 2 * se, "d_leg": d_leg,
                   "s_better_pooled": pooled_pass},
        "sel": sel,
        "d_side_by_side": {"old_seed_d": fmean(old_d), "new_seed_d": fmean(new_d), "pooled_d": fmean(deltas)},
        "paired_deltas": {"old": old_d, "new": new_d},
        "guard": {"band_call": band, "guard_clear": guard_clear, "rule": "CLEAR iff rc_H - rc_L >= -band"},
        "means": {"arm": fmean(A), "sft": fmean(S)},
    }


def gatekeep(primary: Dict[str, Any], secondary: Dict[str, Any]) -> Dict[str, Any]:
    """XG fixed-sequence gatekeeping (D-05): the secondary's POLISHES/NULL is read only if the
    primary POLISHES; its DEGRADES/TRADES are read regardless (they can only withhold a recipe)."""
    out = dict(secondary)
    out["computed_state"] = secondary["state"]
    if primary["state"] != "POLISHES" and secondary["state"] not in ("DEGRADES", "TRADES"):
        out["state"], out["sub_labels"] = "NOT-TESTED", []
        out["gatekeeping"] = "primary did not POLISH: the secondary's POLISHES/NULL is not read (fixed sequence)"
    else:
        out["gatekeeping"] = ("primary POLISHES: secondary tested at full level" if primary["state"] == "POLISHES"
                              else "DEGRADES/TRADES read regardless of the primary")
    return out


def licenses_for(prereg: Dict[str, Any], primary: Dict[str, Any], secondary: Dict[str, Any]) -> List[Dict[str, str]]:
    """Only license strings that exist verbatim in cfq-prereg.json outcome_licenses (rk8 anomaly 4)."""
    lic = prereg.get("outcome_licenses") or {}
    keys: List[Tuple[str, str]] = []
    ps, ss = primary["state"], secondary["state"]
    if ps == "POLISHES":
        keys.append((ARM_X64, "X64 POLISHES"))
        if ss == "POLISHES":
            keys.append((ARM_GENTLE, "X64 POLISHES + GENTLE POLISHES"))
        elif ss == "NULL":
            keys.append((ARM_GENTLE, "X64 POLISHES + GENTLE NULL"))
    elif ps == "NULL":
        keys.append((ARM_X64, "X64 NULL"))
    else:
        keys.append((ARM_X64, "DEGRADES or TRADES"))
    if ss in ("DEGRADES", "TRADES"):
        keys.append((ARM_GENTLE, "DEGRADES or TRADES"))
    out = []
    for arm, k in keys:
        if k not in lic or not isinstance(lic[k], str):
            raise GateHalt(EXIT_CONTRACT, f"license key {k!r} is not in cfq-prereg.json outcome_licenses")
        out.append({"arm": arm, "key": k, "text": lic[k]})
    return out


# =============================================================================
# verdict loading
# =============================================================================


def new_cell_name(arm: str, seed: int) -> str:
    return f"{CELL_PREFIX[arm]}-n{RUNG}-s{seed}"


def new_draw_path(results_dir: Path | str, prereg: Dict[str, Any], arm: str, seed: int, role: str = "heldout") -> Path:
    c = new_cell_name(arm, seed)
    return Path(results_dir) / _box_of(prereg, seed) / c / f"{c}-{role}-seed{EVAL_SEED}.json"


def _reused_entry(prereg: Dict[str, Any], role: str, arm: str, seed: int) -> Dict[str, Any]:
    for d in prereg["reused_draws"]:
        if d["role"] == role and d["arm"] == arm and int(d["seed"]) == int(seed):
            return d
    raise GateHalt(EXIT_INSTRUMENT, f"prereg has no reused draw role={role} arm={arm} seed={seed}")


def reused_draw(prereg: Dict[str, Any], role: str, arm: str, seed: int, repo_root: Path | str,
                expect_n: Optional[int] = HELDOUT_N) -> Dict[str, Any]:
    d = _reused_entry(prereg, role, arm, seed)
    path = Path(repo_root) / d["committed_path"]
    if not path.is_file() or _sha256_file(path) != d["file_sha256"]:
        raise GateHalt(EXIT_REUSE, f"reused draw {path} missing or sha != pin")
    return tgg.draw_record(path, expect_n)


def new_draw(results_dir: Path | str, prereg: Dict[str, Any], arm: str, seed: int, role: str = "heldout",
             expect_n: Optional[int] = HELDOUT_N) -> Dict[str, Any]:
    rec = tgg.draw_record(new_draw_path(results_dir, prereg, arm, seed, role), expect_n)
    cfg = rec["config"]
    cell = new_cell_name(arm, seed)
    box = _box_of(prereg, seed)
    problems = []
    if cfg.get("host") != box:
        problems.append(f"host {cfg.get('host')!r} != {box}")
    if cfg.get("eval_seed") != EVAL_SEED:
        problems.append(f"eval_seed {cfg.get('eval_seed')!r} != {EVAL_SEED}")
    if not str(cfg.get("adapter") or "").endswith(f"/out/cfq/{cell}/adapter"):
        problems.append(f"adapter {cfg.get('adapter')!r} is not ~/out/cfq/{cell}/adapter")
    if problems:
        raise GateHalt(EXIT_INSTRUMENT, f"{rec['path']}: " + "; ".join(problems))
    return rec


def load_cells(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str) -> Dict[str, Any]:
    reused = _reused_seeds(prereg)
    new = _new_seeds(prereg)
    arms = (ARM_SFT, ARM_X64, ARM_GENTLE)
    old = {a: [reused_draw(prereg, "heldout", a, s, repo_root) for s in reused] for a in arms}
    nw = {a: [new_draw(results_dir, prereg, a, s) for s in new] for a in arms}
    refs = {h: reused_draw(prereg, "heldout", ARM_SFT, s, repo_root) for h, s in SAME_PATH_REFERENCE_SEED.items()}
    for a in arms:
        for seeds, draws in ((reused, old[a]), (new, nw[a])):
            for s, d in zip(seeds, draws):
                if a == ARM_SFT and s in reused:
                    continue
                tgg.assert_same_path(d, refs[_box_of(prereg, s)], f"{a} n=64 s={s}")
    return {"reused_seeds": reused, "new_seeds": new, "old": old, "new": nw}


def compute_verdict(prereg: Dict[str, Any], results_dir: Path | str, pooling: Dict[str, Any],
                    repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    ad = _adopted(prereg)
    if ad["arm_plan"] not in IMPLEMENTED_ARM_PLANS or ad["inference"] not in IMPLEMENTED_INFERENCE:
        raise GateHalt(EXIT_CONTRACT, f"adopted {ad['arm_plan']}+{ad['inference']} has no implementation "
                                      f"(implemented: {IMPLEMENTED_ARM_PLANS} + {IMPLEMENTED_INFERENCE})")
    if pooling.get("state") != "POOLED":
        raise GateHalt(EXIT_INSTRUMENT, f"pooling state {pooling.get('state')!r}: HALT-INSTRUMENT, no verdict (D-11)")
    cells = load_cells(prereg, results_dir, repo_root)
    old, new = cells["old"], cells["new"]
    plan = PLAN_ARMS[ad["arm_plan"]]
    prim, sec = plan["primary"], plan["secondary"]
    sft_rc = [d["rc"] for d in old[ARM_SFT] + new[ARM_SFT]]
    prim_rc = [d["rc"] for d in old[prim] + new[prim]]
    pbar = fmean(sft_rc + prim_rc)
    sigma_c = sigma_c_d1r([sft_rc, prim_rc], pbar)
    primary = evaluate_arm(prim, old[ARM_SFT], old[prim], new[ARM_SFT], new[prim], sigma_c, prereg)
    secondary = gatekeep(primary, evaluate_arm(sec, old[ARM_SFT], old[sec], new[ARM_SFT], new[sec], sigma_c, prereg))
    sb = prereg["serving_budget"]
    tokens = {"k": 0, "median_prompt_tokens": sb["k0_median_prompt_tokens"], "max_prompt_tokens": sb["k0_max_prompt_tokens"],
              "max_total_tokens": sb["k0_max_prompt_tokens"] + sb["max_new_tokens"], "L4": sb["L4"], "T4": sb["T4"]}
    seeds = cells["reused_seeds"] + cells["new_seeds"]
    table = []
    for i, s in enumerate(seeds):
        src = "old" if s in cells["reused_seeds"] else "new"
        j = i if src == "old" else i - len(cells["reused_seeds"])
        row = {"seed": s, "box": _box_of(prereg, s), "role": "reused" if src == "old" else "new"}
        for a in (ARM_SFT, ARM_X64, ARM_GENTLE):
            d = (old if src == "old" else new)[a][j]
            row[a] = {"S": d["s"], "rewrites_clean": d["rc"], "n": d["n"], "prompt_tokens_median_max": [
                tokens["median_prompt_tokens"], tokens["max_prompt_tokens"]]}
        table.append(row)
    return {
        "campaign": cr.CAMPAIGN,
        "adopted": {"arm_plan": ad["arm_plan"], "inference": ad["inference"]},
        "implemented_inference": list(IMPLEMENTED_INFERENCE),
        "pooling": pooling.get("state"),
        "seeds": {"reused": cells["reused_seeds"], "new": cells["new_seeds"]},
        "sigma_c_cell_set": [f"{ARM_SFT}|64", f"{prim}|64"],
        "cell_rewrites_clean": {f"{ARM_SFT}|64": sft_rc, f"{prim}|64": prim_rc},
        "pbar": pbar, "sigma_c": sigma_c,
        "primary": primary, "secondary": secondary,
        "licenses_pre_registered": licenses_for(prereg, primary, secondary),
        "anti_rescue_clause": prereg["anti_rescue_clause"],
        "tokens_per_arm": {a: tokens for a in (ARM_SFT, ARM_X64, ARM_GENTLE)},
        "per_seed_table": table,
    }


def cmd_verdict(args: argparse.Namespace) -> int:
    def _go():
        if args.check:
            interpreter_precheck(args.out)
        if not Path(args.pooling).is_file():
            raise GateHalt(EXIT_INSTRUMENT, f"{args.pooling} missing")
        report = compute_verdict(_load_json(args.prereg), args.results_dir, _load_json(args.pooling), args.repo_root)
        return report_or_check(args.out, report, args.check, "verdict")
    return _run_gate(_go)


# =============================================================================
# per-check / telemetry / recall / cost (descriptive, D-17)
# =============================================================================


def _quantiles(xs: Sequence[float]) -> Dict[str, Any]:
    xs = sorted(xs)
    if not xs:
        return {}

    def q(f):
        return xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]
    return {"min": xs[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": xs[-1], "n": len(xs)}


def _summ(draws: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    keys_m = sorted({k for d in draws for k in (d["aggregate"].get("marker_rates") or {})})
    keys_g = sorted({k for d in draws for k in (d["aggregate"].get("guard_rates") or {})})
    words = [c.get("words") for d in draws for c in d["completions"] if c.get("words") is not None]
    return {"mean_s": fmean([d["s"] for d in draws]),
            "marker_rates": {k: fmean([d["aggregate"]["marker_rates"][k] for d in draws]) for k in keys_m},
            "guard_rates": {k: fmean([d["aggregate"]["guard_rates"][k] for d in draws]) for k in keys_g},
            "mean_words": fmean([d["aggregate"]["mean_words"] for d in draws]),
            "word_count_distribution": _quantiles(words), "n_draws": len(draws)}


def compute_per_check(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    cells = load_cells(prereg, results_dir, repo_root)
    out: Dict[str, Any] = {"campaign": cr.CAMPAIGN, "arms": {}}
    for a in (ARM_SFT, ARM_X64, ARM_GENTLE):
        o, n = cells["old"][a], cells["new"][a]
        out["arms"][a] = {"pooled": _summ(o + n), "reused_seeds": _summ(o), "new_seeds": _summ(n),
                          "per_box": {h: _summ([d for s, d in zip(cells["reused_seeds"] + cells["new_seeds"], o + n)
                                                if _box_of(prereg, s) == h]) for h in HOSTS}}
    so, sn = cells["old"][ARM_SFT], cells["new"][ARM_SFT]
    out["new_vs_reused_sft"] = {"reused_mean_s": fmean([d["s"] for d in so]), "new_mean_s": fmean([d["s"] for d in sn]),
                                "new_minus_reused": fmean([d["s"] for d in sn]) - fmean([d["s"] for d in so]),
                                "note": "mkg's comparability check; descriptive only (PR-19: SFT pooled across njk and cfq)"}
    return out


def compute_telemetry(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    out: Dict[str, Any] = {"campaign": cr.CAMPAIGN, "cells": {}}
    kinds = {ARM_SFT: "measured", ARM_X64: "x64", ARM_GENTLE: "primary"}
    for s in _new_seeds(prereg):
        for a in (ARM_SFT, ARM_X64, ARM_GENTLE):
            c = new_cell_name(a, s)
            trp = Path(results_dir) / _box_of(prereg, s) / c / f"{c}-train-run.json"
            if not trp.is_file():
                raise GateHalt(EXIT_INSTRUMENT, f"missing train-run {trp}")
            tr = _load_json(trp)
            rep = (cr.sft_trained_report(tr, "measured", prereg) if a == ARM_SFT
                   else cr.dpo_trained_report(tr, kinds[a], prereg))
            out["cells"][c] = {"arm": a, "seed": s, "box": _box_of(prereg, s), "gate": "SFT-TRAINED" if a == ARM_SFT else "TRAINED",
                               "pass": rep["pass"], "failures": rep["failures"], "telemetry": rep["telemetry"]}
    return out


def compute_recall(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    out: Dict[str, Any] = {"campaign": cr.CAMPAIGN, "cells": {}, "pooled": {}}
    for a in (ARM_SFT, ARM_X64, ARM_GENTLE):
        gaps_old, gaps_new = [], []
        for s in _reused_seeds(prereg):
            expect = 2 * recall_pin(prereg, s)["records"]
            rec = reused_draw(prereg, "recall", a, s, repo_root, expect)
            held = reused_draw(prereg, "heldout", a, s, repo_root)
            gaps_old.append(rec["s"] - held["s"])
            out["cells"][f"{CELL_PREFIX[a]}-n64-s{s}"] = {"role": "reused", "recall_s": rec["s"], "heldout_s": held["s"],
                                                          "gap": rec["s"] - held["s"]}
        for s in _new_seeds(prereg):
            pin = recall_pin(prereg, s)
            rec = new_draw(results_dir, prereg, a, s, "recall", 2 * pin["records"])
            if rec["heldout_sha256"] != pin["file_sha256"]:
                raise GateHalt(EXIT_INSTRUMENT, f"{rec['path']} did not run on the pinned recall subset of seed {s}")
            held = new_draw(results_dir, prereg, a, s)
            gaps_new.append(rec["s"] - held["s"])
            out["cells"][new_cell_name(a, s)] = {"role": "new", "recall_s": rec["s"], "heldout_s": held["s"],
                                                 "gap": rec["s"] - held["s"]}
        out["pooled"][a] = {"mean_gap_reused": fmean(gaps_old), "mean_gap_new": fmean(gaps_new),
                            "mean_gap_all": fmean(gaps_old + gaps_new)}
    return out


def compute_cost(prereg: Dict[str, Any], results_dir: Path | str, repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    cells = load_cells(prereg, results_dir, repo_root)
    sb = prereg["serving_budget"]
    tok = {"k": 0, "median_prompt_tokens": sb["k0_median_prompt_tokens"], "max_prompt_tokens": sb["k0_max_prompt_tokens"],
           "max_total_tokens": sb["k0_max_prompt_tokens"] + sb["max_new_tokens"]}
    tok["L4"] = "PASS" if tok["max_total_tokens"] <= sb["L4_budget"] else "FAIL"
    tok["T4"] = "PASS" if tok["max_total_tokens"] <= sb["T4_budget"] else "FAIL"
    arms = {a: {"mean_s_pooled": fmean([d["s"] for d in cells["old"][a] + cells["new"][a]]),
                "mean_s_reused": fmean([d["s"] for d in cells["old"][a]]),
                "mean_s_new": fmean([d["s"] for d in cells["new"][a]]), **tok} for a in (ARM_SFT, ARM_X64, ARM_GENTLE)}
    ledgers: Dict[str, Any] = {}
    for h in HOSTS:
        p = Path(results_dir) / h / f"gpu-ledger-{h}.json"
        if not p.is_file():
            raise GateHalt(EXIT_INSTRUMENT, f"missing ledger {p} (never defaulted)")
        ledgers[h] = _load_json(p).get("cumulative_gpu_h")
    runtimes: Dict[str, Any] = {}
    for s in _new_seeds(prereg):
        for a in (ARM_SFT, ARM_X64, ARM_GENTLE):
            c = new_cell_name(a, s)
            trp = Path(results_dir) / _box_of(prereg, s) / c / f"{c}-train-run.json"
            hist = (_load_json(trp).get("log_history") or []) if trp.is_file() else []
            runtimes[c] = next((e for e in reversed(hist) if "train_runtime" in e), {}).get("train_runtime")
    ad = _adopted(prereg)
    pair = prereg["design_options"]["pairs"][f"{ad['arm_plan']}+{ad['inference']}"]
    return {"campaign": cr.CAMPAIGN, "arms": arms,
            "tokens_note": "prompt tokens per arm beside S (D-10): every arm serves with the k=0 prompt, no retrieval",
            "gpu_h_per_box": ledgers, "gpu_h_total": math.fsum(v for v in ledgers.values() if v is not None),
            "estimate_gpu_h": pair["estimate_gpu_h"], "per_box_halt_gpu_h": ad["per_box_halt_gpu_h"],
            "campaign_cap_gpu_h": ad["campaign_cap_gpu_h"], "train_runtime_s": runtimes}


def _secondary_cmd(fn):
    def _cmd(args: argparse.Namespace) -> int:
        def _go():
            if args.check:
                interpreter_precheck(args.out)
            report = fn(_load_json(args.prereg), args.results_dir, args.repo_root)
            return report_or_check(args.out, report, args.check, fn.__name__.replace("compute_", ""))
        return _run_gate(_go)
    return _cmd


# =============================================================================
# manifest (write-once 43 / compare 40), inventory (38), ledger (32)
# =============================================================================


def cmd_manifest(args: argparse.Namespace) -> int:
    def _go():
        if args.action == "write":
            t0 = time.time()
            m = tgg.compute_manifest(args.root)
            write_once(args.out, m)
            print(f"manifest written: {args.out} ({m['n_files']} files, {time.time() - t0:.1f}s)")
            return 0
        res = tgg.compare_manifests(_load_json(args.pre), _load_json(args.post))
        res["pre"], res["post"] = str(args.pre), str(args.post)
        if args.out:
            _write(args.out, res)
        if not res["unchanged"]:
            raise GateHalt(EXIT_READONLY_TREE, f"PROTECTED-TREE-CHANGED: {res}")
        print(f"manifest compare OK: {_load_json(args.pre).get('root')} byte-unchanged")
        return 0
    return _run_gate(_go)


def required_outputs(prereg: Dict[str, Any], host: str) -> List[str]:
    cal = prereg["cal_stock_expected"]["on_box_run_name"]
    i8 = prereg["i8_adapter_bridge_expected"][host]["run_name"]
    out = [f"bridge/{cal}.json", f"bridge/{cal}.DONE", f"bridge/{i8}.json", f"bridge/{i8}.DONE",
           f"bridge/cfq-i7-precheck-{host}.json", f"bridge/cfq-instrument-{host}.json",
           f"controls/cfq-controls-pre-{host}.json", f"controls-pre-{host}.DONE",
           f"controls/cfq-controls-post-{host}.json", f"controls-post-{host}.DONE",
           f"njk-manifest-pre-{host}.json", f"njk-manifest-post-{host}.json",
           f"rk8-manifest-pre-{host}.json", f"rk8-manifest-post-{host}.json",
           f"gpu-ledger-{host}.json", f"backend-{host}.json", f"interpreter-{host}.json",
           f"pins/cfq-sft-pins-n{RUNG}-{host}.json"]
    plan = PLAN_ARMS[_adopted(prereg)["arm_plan"]]
    for s in _new_seeds(prereg, host):
        c = new_cell_name(ARM_SFT, s)
        out += [f"{c}/{c}.TRAINED", f"{c}/{c}.MINTED", f"{c}/{c}-train-run.json", f"{c}/sft-trained-gate.json",
                f"{c}/adapter/adapter_model.safetensors", f"{c}/recall-subset-n{RUNG}-s{s}.json",
                f"{c}/{c}-heldout-seed{EVAL_SEED}.json", f"{c}/{c}-heldout.DONE",
                f"{c}/{c}-recall-seed{EVAL_SEED}.json", f"{c}/{c}-recall.DONE"]
        for a in (plan["primary"], plan["secondary"]):
            c = new_cell_name(a, s)
            out += [f"{c}/{c}.TRAINED", f"{c}/{c}-train-run.json", f"{c}/trained-gate.json",
                    f"{c}/adapter/adapter_model.safetensors",
                    f"{c}/{c}-heldout-seed{EVAL_SEED}.json", f"{c}/{c}-heldout.DONE",
                    f"{c}/{c}-recall-seed{EVAL_SEED}.json", f"{c}/{c}-recall.DONE"]
    return out


def cmd_inventory(args: argparse.Namespace) -> int:
    def _go():
        req = required_outputs(_load_json(args.prereg), args.host)
        root = Path(args.out_dir).expanduser()
        missing = [r for r in req if not (root / r).is_file()]
        _write(args.out, {"campaign": cr.CAMPAIGN, "host": args.host, "checked": len(req), "missing": missing})
        if missing:
            for r in missing:
                _log(f"  missing: {r}")
            raise GateHalt(EXIT_INVENTORY, f"INVENTORY on {args.host}: {len(missing)} of {len(req)} outputs missing: {missing}")
        print(f"inventory OK on {args.host}: {len(req)}/{len(req)}")
        return 0
    return _run_gate(_go)


def adopted_cap(prereg: Dict[str, Any]) -> float:
    return float(_adopted(prereg)["per_box_halt_gpu_h"])


def cmd_ledger(args: argparse.Namespace) -> int:
    def _go():
        cap = args.cap if args.cap is not None else adopted_cap(_load_json(args.prereg))
        led = tgg.ledger_update(args.ledger, args.host, args.session_start, args.now or int(time.time()), cap, args.step)
        print(f"ledger {args.host}: {led['cumulative_gpu_h']:.3f} / {cap} GPU-h at {args.step}")
        return 0
    return _run_gate(_go)


# =============================================================================
# controls evidence, record-control, interpreter record
# =============================================================================


def cmd_controls(args: argparse.Namespace) -> int:
    def _go():
        runs = _load_json(args.progress).get("runs", [])
        all_expected = bool(runs) and all(r["expected"] == r["actual"] for r in runs)
        names = [r["control"] for r in runs]
        missing = [c for c in (args.require.split(",") if args.require else []) if c not in names]
        if missing:
            all_expected = False
        ev = {"campaign": cr.CAMPAIGN, "host": args.host, "label": args.label, "runs": runs, "missing": missing,
              "all_expected": all_expected,
              "instrument_pin_sha256": _sha256_file(args.pin) if args.pin and Path(args.pin).is_file() else None}
        write_once(args.out, ev)
        if not all_expected:
            raise GateHalt(EXIT_INSTRUMENT, f"live controls deviated on {args.host}: {runs} missing={missing}")
        print(f"controls OK on {args.host} ({args.label}): {len(runs)} runs, all_expected")
        return 0
    return _run_gate(_go)


def cmd_record_control(args: argparse.Namespace) -> int:
    p = Path(args.file)
    data = _load_json(p) if p.is_file() else {"campaign": cr.CAMPAIGN, "controls": []}
    data["controls"].append({"scope": args.scope, "control": args.name, "expected": args.expected,
                             "actual": args.actual, "match": args.expected == args.actual,
                             **({"note": args.note} if args.note else {})})
    data["all_expected"] = all(c["match"] for c in data["controls"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_dumps(data), encoding="utf-8")
    print(f"recorded {args.scope}:{args.name} expected={args.expected} actual={args.actual}")
    return 0 if args.expected == args.actual else 1


def cmd_interpreter(args: argparse.Namespace) -> int:
    def _go():
        rec = {"campaign": cr.CAMPAIGN, "host": args.host, "executable": sys.executable}
        pin = (_load_json(args.prereg).get("interpreter_pin") or {}).get("version")
        write_once(args.out, rec)
        if platform.python_version() != pin:
            raise GateHalt(EXIT_INTERPRETER, f"INTERPRETER-MISMATCH on {args.host}: running {platform.python_version()} "
                                             f"!= interpreter_pin.version {pin!r}")
        print(f"interpreter {platform.python_version()} ({sys.executable}) == interpreter_pin.version: {args.out}")
        return 0
    return _run_gate(_go)


# =============================================================================
# order
# =============================================================================


def _git(argv: Sequence[str], cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(["git", *argv], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def check_order(commits: Sequence[Tuple[str, str, Sequence[str]]], quick_rel: str) -> Dict[str, Any]:
    """`commits` oldest-first as (sha, subject, added_paths): prereg -> approval -> the commit
    adding cfq-pooling.json -> the first commit adding any NEW SFT or arm result file."""
    import re

    pooling_rel = f"{quick_rel}/cfq-pooling.json"
    idx_prereg = next((i for i, c in enumerate(commits) if c[1].startswith("prereg(260919-cfq)")), None)
    idx_appr = next((i for i, c in enumerate(commits) if c[1].startswith("approval(260919-cfq)")), None)
    idx_pool = next((i for i, c in enumerate(commits) if pooling_rel in c[2]), None)
    pat = re.compile(re.escape(quick_rel) + r"/results/.*/(sft|gentle|x64)-n64-s\d+/")
    idx_res = next((i for i, c in enumerate(commits) if any(pat.search(p) for p in c[2])), None)
    v: List[str] = []
    if idx_prereg is None:
        v.append("no prereg(260919-cfq) commit")
    if idx_appr is None:
        v.append("no approval(260919-cfq) commit")
    if idx_pool is None:
        v.append("no commit adds cfq-pooling.json")
    if idx_prereg is not None and idx_appr is not None and idx_prereg >= idx_appr:
        v.append("prereg does not precede approval")
    if idx_appr is not None and idx_pool is not None and idx_appr >= idx_pool:
        v.append("approval does not precede pooling")
    if idx_pool is not None and idx_res is not None and idx_pool >= idx_res:
        v.append("pooling does not precede the first new SFT/arm result commit")
    return {"ok": not v, "violations": v, "prereg_idx": idx_prereg, "approval_idx": idx_appr,
            "pooling_idx": idx_pool, "first_result_idx": idx_res}


def cmd_order(args: argparse.Namespace) -> int:
    quick = Path(args.quick_dir).resolve()
    rel = str(quick.relative_to(REPO_ROOT))
    commits = []
    for line in _git(["log", "--reverse", "--format=%H%x09%s", "--", rel]).splitlines():
        sha, subj = line.split("\t", 1)
        commits.append((sha, subj, _git(["show", "--name-only", "--diff-filter=A", "--format=", sha]).split()))
    res = check_order(commits, rel)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


# =============================================================================
# pin (import closure) / parity (3)
# =============================================================================


def pin_file_list(quick_dir: Path = QUICK_DIR_DEFAULT) -> List[Path]:
    quick_dir = Path(quick_dir)
    entries = [_TRAINING_DIR / "teacher_cfq_run.py", _TRAINING_DIR / "teacher_cfq_gates.py", quick_dir / CHECKER_NAME]
    files = set(tgg.import_closure(entries))
    files |= {quick_dir / "run-cfq.sh", quick_dir / cr.PREREG_NAME, quick_dir / cr.PREREG_MD_NAME,
              quick_dir / cr.CONTEXT_MD_NAME, quick_dir / cr.APPROVAL_NAME, quick_dir / CHECKER_NAME,
              JO2_QUICK_DIR / "jo2-env.sh",
              REPO_ROOT / "teacher_twin" / "app.py", REPO_ROOT / "teacher_twin" / "data" / "samples.json"}
    return sorted((Path(p).resolve() for p in files), key=lambda p: str(p))


def compute_pin(quick_dir: Path = QUICK_DIR_DEFAULT, base: Optional[str] = None) -> Dict[str, Any]:
    files = pin_file_list(quick_dir)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise GateHalt(EXIT_PIN, f"pin: files missing {missing}")
    root = REPO_ROOT.resolve()
    prereg = _load_json(Path(quick_dir) / cr.PREREG_NAME)
    return {
        "campaign": cr.CAMPAIGN,
        "protected_diff_base": base,
        "protected_diff_base_rule": "Task 1's prereg commit: R-1 asserts an empty git diff from it over the njk, rk8 "
                                    "and mkg quick dirs AND the read-only modules",
        "protected_pathspecs": protected_pathspecs(),
        "interpreter_pin": prereg["interpreter_pin"],
        "closure_entries": ["tsuin_server2/training/teacher_cfq_run.py", "tsuin_server2/training/teacher_cfq_gates.py",
                            str((Path(quick_dir) / CHECKER_NAME).resolve().relative_to(root))],
        "closure_rule": "static import closure within tsuin_server2/ (teacher_tinygentle_gates.import_closure) + files "
                        "loaded by path (teacher_twin/app.py and data/samples.json via teacher_style; "
                        "cfq_prereg_check.py via the gates; jo2-env.sh via run-cfq.sh; the prereg / approval files)",
        "n_files": len(files),
        "file_hashes": {str(p.relative_to(root)): _sha256_file(p) for p in files},
    }


def cmd_pin(args: argparse.Namespace) -> int:
    def _go():
        base = args.base or _git(["rev-parse", "--verify", f"{args.base_ref}^{{commit}}"]).strip()
        pin = compute_pin(Path(args.quick_dir), base)
        Path(args.out).write_text(_dumps(pin), encoding="utf-8")
        print(f"wrote {args.out}: {pin['n_files']} files, protected_diff_base {base}")
        return 0
    return _run_gate(_go)


def cmd_parity(args: argparse.Namespace) -> int:
    res = tgg.parity(_load_json(args.pin), args.scratch_root)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else EXIT_PIN


# =============================================================================
# CLI
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_cfq_gates: 260919-cfq pre-registered gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _p(name, fn, prereg=True):
        p = sub.add_parser(name)
        if prereg:
            p.add_argument("--prereg", default=str(PREREG_DEFAULT))
        p.set_defaults(func=fn)
        return p

    p = _p("prereg-contract", cmd_prereg_contract)
    p.add_argument("--on-box", action="store_true")
    p.add_argument("--approved-option", default=None, help="ARM,INF (default: APPROVAL.json option_chosen)")

    p = _p("recipe-assert", cmd_recipe_assert)
    p.add_argument("--arm", choices=("gentle", "gentle-x64", "all"), default="all")
    _p("sft-recipe-assert", cmd_sft_recipe_assert)

    p = _p("reuse-assert", cmd_reuse_assert)
    p.add_argument("--pin", default=None)
    p.add_argument("--on-box", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--out-root", default="~/out")
    p.add_argument("--njk-quick-dir", default=None)
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--out", default=None)

    p = _p("subset-assert", cmd_subset_assert)
    p.add_argument("--host", required=True)
    p.add_argument("--scratch-dir", required=True)
    p.add_argument("--corpus", default=str(cr.JO2_CORPUS_DIR_DEFAULT))

    p = _p("recall-subset-assert", cmd_recall_subset_assert)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--file", required=True)

    p = _p("pin-chain", cmd_pin_chain)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--sft-train-run", required=True)
    p.add_argument("--pins-path", required=True)
    p.add_argument("--subset", required=True)

    p = _p("instrument", cmd_instrument)
    p.add_argument("--bridge-dir", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--stage", choices=("i7", "all"), default="all")
    p.add_argument("--out", required=True)

    p = _p("pooling", cmd_pooling)
    p.add_argument("--d2", required=True)
    p.add_argument("--ada", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    p = _p("trained", cmd_trained)
    p.add_argument("--train-run", required=True)
    p.add_argument("--kind", choices=("primary", "x64", "smoke"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    p = _p("sft-trained", cmd_sft_trained)
    p.add_argument("--train-run", required=True)
    p.add_argument("--kind", choices=("measured", "smoke"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")

    p = _p("verdict", cmd_verdict)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--pooling", required=True)
    p.add_argument("--repo-root", default=str(REPO_ROOT))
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
    p.add_argument("--root", default=None)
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
    p.add_argument("--label", required=True)
    p.add_argument("--require", default=None)
    p.add_argument("--pin", default=None)
    p.add_argument("--out", required=True)

    p = _p("record-control", cmd_record_control, prereg=False)
    p.add_argument("--file", required=True)
    p.add_argument("--scope", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--actual", type=int, required=True)
    p.add_argument("--note", default=None)

    p = _p("interpreter", cmd_interpreter)
    p.add_argument("--host", required=True)
    p.add_argument("--out", required=True)

    p = _p("order", cmd_order, prereg=False)
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))

    p = _p("pin", cmd_pin, prereg=False)
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--base", default=None)
    p.add_argument("--base-ref", default="a5e93a6")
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
