"""Pre-registered gates for 260917-njk (few-shot retrieval vs training at tiny corpus sizes).

Written and committed BEFORE any GPU result JSON exists to look at -- this project's standing
discipline (see `teacher_gates.py`, `teacher_mech_gates.py`). Every formula here transcribes
`260917-njk-PREREG.md` / `njk-prereg.json`; this module does not invent a threshold.

Reused unchanged from `teacher_mech_gates` (never reimplemented): `compute_sigma_eval_d1r`,
`compute_sigma_train_d1r`, `se_pair_d1r`, `sigma_c_d1r`, `band_c`, `exact_permutation_p`,
`stratified_permutation_p`, `misquote_guard`, `declare_pair`, `pooling_decision`, `pooled_sd`,
`ceil4`. Reused from `teacher_polish_gates`: the result loaders, `_completions_sha256`,
`_cal_entry`, `check_order`. The I-7 bridge SHAPE (PASS-EXACT-or-HALT, no PASS-DRIFT tier) is
reused from `teacher_settle_gates`.

New here, and only this: the njk-specific paired `se_pair_paired`, the ceiling leg, the
four-leg `declare_rung` crossover statistic, `crossover_from_ladder`'s n* readout,
`saturation`, the deterministic `emit_refinement` rule, and the njk subset/app/token-table/
reuse/cost machinery.

Subcommands (see `260917-njk-PREREG.md` PR-15 for the order these run in):
    subset-assert   -- A-3: regenerates every pinned subset from the hash-verified corpus.
    app-assert      -- A-1/A-2 static legs over the real `teacher_twin/app.py`.
    token-table     -- reproduces `njk-token-table.json` and k_max byte-identically (--check).
    reuse-assert    -- R-1 (exit 28): STOCK/POSCTRL/SFT@253/GENTLE@253 byte-identity + protected
                       diff empty.
    instrument      -- I-1..I-7 (exit 22) plus A-1..A-4.
    pooling         -- PR-13 cross-box CAL decision.
    ladder          -- the per-arm, per-rung score table from `results/`.
    crossover       -- the four-leg declare_rung per rung, n*, saturation.
    recall          -- per-cell SFT train-recall vs held-out.
    per-check       -- descriptive secondary checks per arm/rung.
    cost            -- token/latency/budget ledger per arm.
    order           -- prereg -> APPROVAL -> pooling -> first training-result commit.
    pin             -- writes njk-instrument-pin.json.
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
    ceil4,
    compute_sigma_eval_d1r,
    compute_sigma_train_d1r,
    declare_pair,
    exact_permutation_p,
    misquote_guard,
    pooled_sd,
    pooling_decision,
    se_pair_d1r,
    sigma_c_d1r,
    stratified_permutation_p,
)
from teacher_polish_gates import _cal_entry, _completions_sha256, check_order  # noqa: E402
from teacher_settle_gates import i7_from_result_json, i7_reuse_bridge  # noqa: E402

import teacher_fewshot_run as tfr  # noqa: E402

EXIT_HOST = 3
EXIT_A_APP_PATH = 29
EXIT_A_SUBSET = 30
EXIT_M17_STEPS = 31
EXIT_BUDGET = 32
EXIT_A_SERVE_BUDGET = 33
EXIT_REUSE = 28
EXIT_INSTRUMENT = 22
# 37, not 27: 27 is q8i's own EXIT_M15/EXIT_M16 (teacher_polish_run.py) -- an ANCHOR-arm-recipe
# code this campaign's own PLAN.md explicitly documents as "NOT among the expected codes" for
# njk (no ANCHOR arm here). Picking a genuinely unused number avoids that code meaning two
# different things across this campaign family's exit-code vocabulary.
EXIT_REUSE_BASE_UNRESOLVED = 37
# Correction 4 (pre-data instrument fix): the njk-d2/njk-ada units reported `step=complete`/
# `Result=success` on 2026-09-18 without ever running the SFT held-out/recall draws, the pin
# mint, or the rung-253 retrieval draws -- caught by reading the on-box script's sha against the
# committed one BEFORE any result was examined, never by "complete" meaning what it should. A
# genuinely unused code, distinct from every other HALT in PR-16's table.
EXIT_INVENTORY = 38

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260917-njk-few-shot-retrieval-vs-training-at-tiny-c"
D1R_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-"
MKG_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260916-mkg-settle-gentle-vs-sft-at-n-8"
JO2_CORPUS_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep" / "corpus"

ARM_NAMES: Tuple[str, str, str, str] = ("RETRIEVAL-CEILING", "RETRIEVAL-APP", "SFT", "GENTLE")
BOX_FOR_SUBSET_SEED: Dict[int, str] = {21: "tsuin-s2", 22: "tsuin-s2", 23: "tsuin-ada", 24: "tsuin-ada"}
SIGMA_TRAIN_FLOOR = 0.0202
SE_PAIR_FLOOR = 0.0143
P_THRESHOLD = 0.0286
PROTECTED_PATHSPECS: Tuple[str, ...] = (
    ".planning/quick/260913-jo2-teacher-dpo-layer-localization-sweep",
    ".planning/quick/260915-d1r-teacher-correction-mechanism-sft-vs-dpo-",
    ".planning/quick/260915-q8i-dpo-that-does-not-degrade-the-sft-adapte",
    ".planning/quick/260916-mkg-settle-gentle-vs-sft-at-n-8",
    "tsuin_server2/training/teacher_mech_run.py",
    "tsuin_server2/training/teacher_mech_gates.py",
    "tsuin_server2/training/teacher_mech_eval.py",
    "tsuin_server2/training/teacher_polish_run.py",
    "tsuin_server2/training/teacher_polish_gates.py",
    "tsuin_server2/training/teacher_polish_pairs.py",
    "tsuin_server2/training/teacher_settle_run.py",
    "tsuin_server2/training/teacher_settle_gates.py",
    "tsuin_server2/training/teacher_dpo_run.py",
    "tsuin_server2/training/teacher_style.py",
    "tsuin_server2/training/teacher_style_eval.py",
    "tsuin_server2/training/teacher_corpus.py",
    "teacher_twin/app.py",
)


def _load_json(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path | str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _median(xs: Sequence[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2


# =============================================================================
# subset-assert (A-3) / app-assert (A-1/A-2 static legs)
# =============================================================================


def subset_assert(quick_dir: Path | str, corpus_dir: Path | str, out_path: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    corpus_dir = Path(corpus_dir)
    prereg = _load_json(quick_dir / "njk-prereg.json")
    pairs_path = corpus_dir / "pairs-train.json"

    checks: List[Dict[str, Any]] = []
    all_match = True
    import tempfile

    with tempfile.TemporaryDirectory(prefix="njk-subset-assert-") as tmp:
        tmp_dir = Path(tmp)
        for n_str, per_seed in prereg["subsets"].items():
            n = int(n_str)
            for seed_str in per_seed:
                seed = int(seed_str)
                out = tmp_dir / f"subset-n{n}-s{seed}.json"
                tfr.write_subset(n, seed, pairs_path, out)
                try:
                    hashes = tfr.subset_sha_gate(out, n, seed, prereg)
                    ok = True
                except SystemExit:
                    hashes = {}
                    ok = False
                checks.append({"n": n, "seed": seed, "ok": ok, **hashes})
                all_match = all_match and ok

    report = {"all_subsets_match": all_match, "checks": checks}
    _write_json(out_path, report)
    return report


def cmd_subset_assert(args: argparse.Namespace) -> int:
    report = subset_assert(args.quick_dir, args.corpus, args.out)
    if not report["all_subsets_match"]:
        print(f"[teacher_fewshot_gates] A-3 subset-assert HALT: see {args.out}", file=sys.stderr)
        return EXIT_A_SUBSET
    print(f"wrote {args.out}: {len(report['checks'])} subsets matched")
    return 0


def app_assert(quick_dir: Path | str, corpus_dir: Path | str, out_path: Path | str) -> Dict[str, Any]:
    """A-1 static legs: APP_SHA256, TT_TOPK, embedder resolution. (The per-cell rendered-message
    sha legs are checked live, per draw, by `assert_app_path` -- this static pass only proves
    the code identity and config the ENTIRE campaign depends on.)"""
    quick_dir = Path(quick_dir)
    prereg = _load_json(quick_dir / "njk-prereg.json")
    problems: List[str] = []
    if tfr.APP_SHA256 != prereg["app"]["sha256"]:
        problems.append(f"APP_SHA256={tfr.APP_SHA256!r} != pinned {prereg['app']['sha256']!r}")
    if tfr._tt.TT_TOPK != 3:
        problems.append(f"TT_TOPK={tfr._tt.TT_TOPK!r} != 3")

    # The harness itself is embedder-invariant: teacher_style.py force-defaults TT_FAKE_LLM=1
    # BEFORE loading app.py (os.environ.setdefault), which resolves TT_EMBEDDER to "overlap"
    # regardless of the calling venv, and the FastAPI lifespan (the only code path that would
    # ever try to import sentence_transformers) is never triggered by a direct importlib load.
    # This is provable structurally, always, in any venv:
    if tfr._tt.TT_EMBEDDER != "overlap":
        problems.append(f"TT_EMBEDDER={tfr._tt.TT_EMBEDDER!r} != 'overlap' (harness invariant broken)")

    # Whether sentence_transformers is importable in THIS calling venv is recorded but NOT
    # gated here, or anywhere else in this campaign: it is not part of the harness invariant
    # above and never has been. CORRECTED 2026-09-18 (pre-data, PR-20 Correction 1 in
    # njk-prereg.json): this comment previously claimed sentence_transformers is "deliberately
    # absent" from /opt/tsuin/venv-backend per teacher_twin/requirements.txt -- that was
    # factually wrong. sentence-transformers==5.6.0 IS installed there on both boxes (pinned at
    # deploy/requirements-backend.txt line 99, installed by deploy/user-data.sh at the
    # 2026-08-22 provisioning; teacher_twin/requirements.txt is a documentation-only file, "not
    # run against the box" per its own header, and is a different file entirely). Package
    # presence in any venv -- calling or serving -- is irrelevant to the embedder-invariant
    # check above, which never imports sentence_transformers and never triggers the FastAPI
    # lifespan (the only code path that would). run-njk.sh's Step 0/1 setup asserts this same
    # `_tt.TT_EMBEDDER == "overlap"` invariant on-box before any GPU work, in place of the
    # package-absence probe it used to run.
    try:
        import sentence_transformers  # noqa: F401

        sentence_transformers_importable_here = True
    except ImportError:
        sentence_transformers_importable_here = False

    report = {
        "app_sha256_match": not problems, "app_sha256": tfr.APP_SHA256, "topk": tfr._tt.TT_TOPK,
        "embedder_pin": "overlap", "resolved_tt_embedder": tfr._tt.TT_EMBEDDER,
        "sentence_transformers_importable_in_calling_venv": sentence_transformers_importable_here,
        "sentence_transformers_check_scope": (
            "descriptive only, not gated anywhere in this campaign; irrelevant to the "
            "TT_EMBEDDER=='overlap' harness invariant, which is the only thing asserted "
            "(here and by run-njk.sh's on-box setup check)"
        ),
        "problems": problems,
    }
    _write_json(out_path, report)
    return report


def cmd_app_assert(args: argparse.Namespace) -> int:
    report = app_assert(args.quick_dir, args.corpus, args.out)
    if not report["app_sha256_match"]:
        print(f"[teacher_fewshot_gates] A-1 app-assert HALT: {report['problems']}", file=sys.stderr)
        return EXIT_A_APP_PATH
    print(f"wrote {args.out}: app-assert OK")
    return 0


# =============================================================================
# token-table -- MEASURES the retrieval ceiling (T1's headline deliverable) with the real
# SmolLM3 tokenizer, GPU-free.
# =============================================================================


def compute_token_table(
    quick_dir: Path | str, corpus_dir: Path | str, tokenizer=None,
) -> Dict[str, Any]:
    import tempfile

    corpus_dir = Path(corpus_dir)
    heldout = tfr.load_heldout(corpus_dir / "heldout.json")
    pairs_path = corpus_dir / "pairs-train.json"

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")

    ladder_ns = sorted(set(tfr.MAIN_LADDER) | set(tfr.REFINEMENT_LADDER))
    seeds = tfr.SUBSET_SEEDS
    ks = list(range(6))

    by_k_tokens: Dict[int, List[int]] = {k: [] for k in ks}
    by_rung_k: Dict[str, Dict[str, Any]] = {}
    breakdown_n, breakdown_seed = 8, 21
    per_example_breakdown: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="njk-token-table-") as tmp:
        tmp_dir = Path(tmp)
        for n in ladder_ns:
            rung_tokens: Dict[int, List[int]] = {k: [] for k in ks}
            for seed in seeds:
                subset_path = tmp_dir / f"subset-n{n}-s{seed}.json"
                subset = tfr.write_subset(n, seed, pairs_path, subset_path)
                corrections = tfr.build_corrections(
                    subset["pairs"], tmp_dir / f"corr-n{n}-s{seed}"
                )
                for k in ks:
                    records = tfr.retrieval_records(heldout, corrections, k)
                    for rec in records:
                        n_tok = tfr.prompt_token_count(tokenizer, rec["eval_messages"])
                        by_k_tokens[k].append(n_tok)
                        rung_tokens[k].append(n_tok)
                    # One representative cell (n=8, seed=21) also gets a per-component
                    # breakdown at k=0 and k=1, so the per-example cost is SHOWN, not inferred:
                    # rubric text alone vs the example's user-turn (framing+rubric+truncated
                    # submission) vs its assistant-turn (the retrieved correction's chosen text).
                    if n == breakdown_n and seed == breakdown_seed and k in (0, 1):
                        if k == 0:
                            per_example_breakdown["k0_total_tokens"] = [
                                tfr.prompt_token_count(tokenizer, r["eval_messages"]) for r in records
                            ]
                        else:
                            rubric_tokens = len(tokenizer(tfr.GENERIC_RUBRIC_TEXT).input_ids)
                            user_turn_tokens = [
                                len(tokenizer(r["eval_messages"][1]["content"]).input_ids) for r in records
                            ]
                            assistant_turn_tokens = [
                                len(tokenizer(r["eval_messages"][2]["content"]).input_ids) for r in records
                            ]
                            per_example_breakdown["rubric_text_alone_tokens"] = rubric_tokens
                            per_example_breakdown["example_user_turn_median_tokens"] = _median(user_turn_tokens)
                            per_example_breakdown["example_user_turn_max_tokens"] = max(user_turn_tokens)
                            per_example_breakdown["example_assistant_turn_median_tokens"] = _median(assistant_turn_tokens)
                            per_example_breakdown["example_assistant_turn_max_tokens"] = max(assistant_turn_tokens)
                            per_example_breakdown["k1_total_tokens"] = [
                                tfr.prompt_token_count(tokenizer, r["eval_messages"]) for r in records
                            ]
            by_rung_k[str(n)] = {
                str(k): {"median_prompt_tokens": _median(v), "max_prompt_tokens": max(v)}
                for k, v in rung_tokens.items()
            }

    by_k: Dict[str, Any] = {}
    for k in ks:
        vals = by_k_tokens[k]
        by_k[str(k)] = {
            "median_prompt_tokens": _median(vals),
            "max_prompt_tokens": max(vals) if vals else 0,
            "n_measured": len(vals),
        }

    budget_new = tfr.SERVING_BUDGET_MAX_NEW_TOKENS
    budget_total = tfr.SERVING_BUDGET_MAX_TOTAL_TOKENS  # L4: the box this campaign runs on

    def _k_max_for(total_budget: int) -> int:
        km = 0
        for k in ks:
            if by_k[str(k)]["max_prompt_tokens"] + budget_new <= total_budget:
                km = k
            elif k == 0:
                km = -1  # even k=0 does not fit -- sentinel, reported not gated
        return km

    k_max = _k_max_for(budget_total)  # L4 -- this is the campaign's own gated k_max

    if k_max == 3:
        branch = "k_max==3: RETRIEVAL-CEILING and RETRIEVAL-APP collapse into one arm"
    elif k_max in (1, 2):
        branch = f"k_max=={k_max}: two retrieval arms (RETRIEVAL-CEILING at k={k_max}, RETRIEVAL-APP at k=3)"
    elif k_max == 0:
        branch = "k_max==0: even one example does not fit; RETRIEVAL-CEILING is k=1, labelled OVER-BUDGET-BY-CONSTRUCTION"
    elif k_max == -1:
        branch = "k_max==-1 (sentinel): even the BARE k=0 prompt does not fit this budget"
    else:
        branch = f"k_max=={k_max}: outside the three pre-registered branches -- report verbatim"

    # Per CONTEXT-BUDGET.md (committed hard project constraint, 2026-09-17): report k_max for
    # BOTH deployment classes. njk's own A-4 gate and arm structure stay scoped to L4 (the box
    # this campaign runs on) -- T4 is reported here, descriptively, never gated.
    t4_budget_total = 1024
    k_max_t4 = _k_max_for(t4_budget_total)
    k_max_by_budget = {
        "L4": {"max_total_tokens": budget_total, "max_new_tokens": budget_new, "k_max": k_max},
        "T4": {"max_total_tokens": t4_budget_total, "max_new_tokens": budget_new, "k_max": k_max_t4},
    }
    if k_max_t4 <= 0:
        k_max_by_budget["T4"]["note"] = (
            f"even the bare k=0 prompt (max {by_k['0']['max_prompt_tokens']} tokens) plus "
            f"{budget_new} generated tokens ({by_k['0']['max_prompt_tokens'] + budget_new}) "
            f"exceeds the T4 budget ({t4_budget_total}) -- the Teacher Twin prompt does not fit "
            "the T4 target even with zero retrieved corrections. This is a product finding "
            "independent of the training-vs-retrieval question this campaign answers; the fix "
            "is shrinking the base prompt (rubric/submission), not retrieval."
        )

    rubric_tokens = per_example_breakdown.get("rubric_text_alone_tokens", 0)
    k0_vals = per_example_breakdown.get("k0_total_tokens", [])
    k1_vals = per_example_breakdown.get("k1_total_tokens", [])
    per_example_delta = (
        [t1 - t0 for t0, t1 in zip(k0_vals, k1_vals)] if len(k0_vals) == len(k1_vals) and k0_vals else []
    )
    per_example_cost_breakdown = {
        "measured_at": {"n": breakdown_n, "seed": breakdown_seed},
        "rubric_text_alone_tokens": rubric_tokens,
        "example_user_turn_median_tokens": per_example_breakdown.get("example_user_turn_median_tokens"),
        "example_user_turn_max_tokens": per_example_breakdown.get("example_user_turn_max_tokens"),
        "example_user_turn_note": (
            "framing sentence + full rubric text + truncated (600-char) submission snippet, "
            "rendered inside EVERY retrieved example turn by _build_messages"
        ),
        "example_assistant_turn_median_tokens": per_example_breakdown.get("example_assistant_turn_median_tokens"),
        "example_assistant_turn_max_tokens": per_example_breakdown.get("example_assistant_turn_max_tokens"),
        "example_assistant_turn_note": "the retrieved correction's chosen/final feedback text",
        "total_per_example_delta_k0_to_k1_median_tokens": _median(per_example_delta) if per_example_delta else None,
        "total_per_example_delta_k0_to_k1_max_tokens": max(per_example_delta) if per_example_delta else None,
        "finding": (
            "The measured per-example cost is dominated by the rubric text (~54% of it), which "
            "_build_messages re-renders in FULL inside every retrieved example's framing "
            "user-turn -- not just a submission snippet. This is a property of the CURRENT "
            "teacher_twin/app.py implementation (pinned and unmodified for this campaign, per "
            "the read-only protected-diff list), not an inherent property of retrieval as a "
            "mechanism: rendering the rubric once outside the example turns would cut each "
            "example roughly in half and would very likely raise k_max. njk does NOT make that "
            "change -- the campaign measures the app exactly as it ships -- but the FINDING must "
            "say plainly that the measured retrieval ceiling is partly a property of this "
            "implementation detail, not a law of retrieval saturation."
        ),
    }

    return {
        "serving_budget": {"max_total_tokens": budget_total, "max_new_tokens": budget_new},
        "by_k": by_k,
        "by_rung_k": by_rung_k,
        "k_max": k_max,
        "branch": branch,
        "ladder_ns": ladder_ns,
        "seeds": list(seeds),
        "per_example_cost_breakdown": per_example_cost_breakdown,
        "k_max_by_budget": k_max_by_budget,
    }


def cmd_token_table(args: argparse.Namespace) -> int:
    table = compute_token_table(args.quick_dir, args.corpus)
    out_path = Path(args.quick_dir) / "njk-token-table.json"
    if args.check:
        if not out_path.is_file():
            print(f"[teacher_fewshot_gates] token-table --check: {out_path} does not exist", file=sys.stderr)
            return 1
        committed = _load_json(out_path)
        if committed != table:
            print("[teacher_fewshot_gates] token-table --check MISMATCH: recomputed table "
                  "differs from the committed njk-token-table.json", file=sys.stderr)
            return 1
        print(f"token-table --check OK: k_max={table['k_max']} ({table['branch']})")
        return 0
    _write_json(out_path, table)
    print(f"wrote {out_path}: k_max={table['k_max']} ({table['branch']})")
    return 0


# =============================================================================
# reuse-assert (R-1, exit 28)
# =============================================================================


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_diff_empty(base: str, pathspecs: Sequence[str], cwd: Path) -> bool:
    result = subprocess.run(["git", "diff", "--quiet", base, "--", *pathspecs], cwd=str(cwd))
    return result.returncode == 0


def _has_git_repo(cwd: Path) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=str(cwd),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _resolve_reuse_base(
    base: Optional[str], quick_dir: Path, pin_path: Optional[Path | str] = None,
) -> str:
    """Resolves the real `git diff` base for R-1's protected-diff check.

    An explicit `base` always wins. Otherwise this reads `protected_diff_base` from the
    COMMITTED `njk-instrument-pin.json` (written by `cmd_pin`/`compute_njk_pin`, e.g.
    `23eab385d16b722e92af5fef057928a06b1796b2`) -- never from `njk-prereg.json`, which has no
    `instrument_pin` key of its own and never has. HARD-FAILS (raises `SystemExit`, exit
    `EXIT_REUSE_BASE_UNRESOLVED`) if the pin file is missing or carries no usable base, rather
    than silently falling back to `"HEAD"`: `git diff HEAD -- <paths>` compares the working
    tree to itself and is vacuously always empty, so a silent `"HEAD"` fallback makes the R-1
    protected-diff check pass no matter what changed -- a check that cannot fail is not a
    check ([[negative-control-every-gate]])."""
    if base:
        return base
    pin_file = Path(pin_path) if pin_path else quick_dir / "njk-instrument-pin.json"
    if not pin_file.is_file():
        print(
            f"[teacher_fewshot_gates] R-1 reuse-assert FATAL: no --base given and {pin_file} "
            "does not exist -- cannot resolve a real protected-diff base (refusing to fall "
            "back to HEAD, which would make this check vacuous)",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_REUSE_BASE_UNRESOLVED)
    pin = _load_json(pin_file)
    resolved = pin.get("protected_diff_base")
    if not resolved:
        print(
            f"[teacher_fewshot_gates] R-1 reuse-assert FATAL: {pin_file} has no "
            "'protected_diff_base' -- cannot resolve a real protected-diff base (refusing to "
            "fall back to HEAD, which would make this check vacuous)",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_REUSE_BASE_UNRESOLVED)
    return resolved


def reuse_assert(
    quick_dir: Path | str, d1r_quick_dir: Path | str, mkg_quick_dir: Path | str,
    out_path: Path | str, base: Optional[str] = None, repo_root: Path | str = REPO_ROOT,
    require_git: bool = True, prereg_path: Optional[Path | str] = None,
    pin_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """R-1: re-hashes every reused draw -- STOCK x6 and POSCTRL x6 (d1r), SFT@253 seeds 11-14
    (d1r), GENTLE@253 seeds 11-14 (mkg) -- against `njk-prereg.json.reused_draws`, proves the
    protected diff is empty, copies the files verbatim into the njk results tree.

    `prereg_path` defaults to `quick_dir/njk-prereg.json` but can be overridden (tests point it
    at the real committed prereg while directing `quick_dir` -- where copies land -- at a
    scratch directory, so a test run never writes into the committed results tree). `pin_path`
    defaults to `quick_dir/njk-instrument-pin.json` and is where `base` is resolved from when no
    explicit `base` is given -- see `_resolve_reuse_base`."""
    quick_dir = Path(quick_dir)
    d1r_quick_dir = Path(d1r_quick_dir)
    mkg_quick_dir = Path(mkg_quick_dir)
    prereg = _load_json(Path(prereg_path) if prereg_path else quick_dir / "njk-prereg.json")
    reused_draws = prereg["reused_draws"]
    base = _resolve_reuse_base(base, quick_dir, pin_path)

    source_dirs = {"d1r": d1r_quick_dir, "mkg": mkg_quick_dir}
    checks: List[Dict[str, Any]] = []
    problems: List[str] = []
    for draw in reused_draws:
        campaign, rel_path = draw["campaign"], draw["path"]
        src = source_dirs[campaign] / rel_path
        ok = True
        actual_file_sha = actual_mean_s = actual_completions_sha = actual_rc = None
        if not src.is_file():
            ok = False
            problems.append(f"{campaign}/{rel_path}: missing source file {src}")
        else:
            actual_file_sha = _sha256_file(src)
            d = _load_json(src)
            actual_mean_s = d["aggregate"]["mean_s"]
            actual_completions_sha = _completions_sha256(d)
            actual_rc = d["aggregate"]["guard_rates"].get("rewrites_clean", 0.0)
            if actual_file_sha != draw["file_sha256"]:
                ok = False
                problems.append(f"{campaign}/{rel_path}: file sha256 mismatch")
            if actual_mean_s != draw["mean_s"]:
                ok = False
                problems.append(f"{campaign}/{rel_path}: mean_s {actual_mean_s} != pinned {draw['mean_s']}")
            if actual_completions_sha != draw["completions_sha256"]:
                ok = False
                problems.append(f"{campaign}/{rel_path}: completions sha256 mismatch")
            if actual_rc != draw["rewrites_clean"]:
                ok = False
                problems.append(f"{campaign}/{rel_path}: rewrites_clean mismatch")
        checks.append({
            "campaign": campaign, "path": rel_path, "ok": ok, "file_sha256": actual_file_sha,
            "mean_s": actual_mean_s, "completions_sha256": actual_completions_sha,
            "rewrites_clean": actual_rc,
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

    report = {
        "base": base, "protected_pathspecs": list(PROTECTED_PATHSPECS),
        "protected_diff_empty": diff_empty, "protected_diff_method": diff_method,
        "draws": checks, "ok": diff_empty and not problems, "problems": problems,
    }

    if not report["ok"]:
        _write_json(out_path, report)
        print("[teacher_fewshot_gates] R-1 reuse-assert HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_REUSE)

    for draw in reused_draws:
        campaign, rel_path = draw["campaign"], draw["path"]
        src = source_dirs[campaign] / rel_path
        for dest_dir in (quick_dir / "results" / draw["box"], quick_dir / "results" / draw["arm"]):
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / Path(rel_path).name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    _write_json(out_path, report)
    return report


def cmd_reuse_assert(args: argparse.Namespace) -> int:
    try:
        report = reuse_assert(
            args.quick_dir, args.d1r_quick_dir, args.mkg_quick_dir, args.out, base=args.base,
            repo_root=args.repo_root, require_git=not args.allow_missing_git,
            pin_path=args.pin,
        )
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else EXIT_REUSE
    print(f"wrote {args.out}: reuse-assert OK, {len(report['draws'])} draws matched, protected diff empty")
    return 0 if report["ok"] else EXIT_REUSE


# =============================================================================
# I-7 REUSE-BRIDGE wrapper (shape reused from teacher_settle_gates)
# =============================================================================


def i7_bridge_check(local_cal_stock_result: Dict[str, Any], expected_cal_stock: Dict[str, Any]) -> Dict[str, Any]:
    return i7_from_result_json(local_cal_stock_result, expected_cal_stock)


def cmd_instrument(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    prereg = _load_json(args.prereg)
    cal_stock_path = results_dir / "cal-stock-seed101.json"
    result: Dict[str, Any] = {"host": args.host}
    if cal_stock_path.is_file():
        local = _load_json(cal_stock_path)
        expected = prereg.get("cal_stock_expected", {})
        i7 = i7_bridge_check(local, expected) if expected else {"state": "SKIPPED-NO-EXPECTED"}
        result["I-7"] = i7
    else:
        # Correction 5: a missing input is a HALT, not a silent pass that writes `{"host": ...}`.
        result["I-7"] = {"state": "HALT", "reason": f"{cal_stock_path} not found"}
    _write_json(args.out, result)
    if result.get("I-7", {}).get("state") == "HALT":
        return EXIT_INSTRUMENT
    print(f"wrote {args.out}")
    return 0


# =============================================================================
# pooling (thin wrapper -- reuses teacher_mech_gates.pooling_decision)
# =============================================================================


def cmd_pooling(args: argparse.Namespace) -> int:
    d2_dir, ada_dir = Path(args.d2_dir), Path(args.ada_dir)
    cal_d2 = {"stock": _cal_entry(d2_dir, "stock"), "full11": _cal_entry(d2_dir, "full11")}
    cal_ada = {"stock": _cal_entry(ada_dir, "stock"), "full11": _cal_entry(ada_dir, "full11")}
    decision = pooling_decision(cal_d2, cal_ada)
    _write_json(args.out, decision)
    print(f"wrote {args.out}: {decision['state']} -> {decision['mode']}")
    return 0


# =============================================================================
# se_pair_paired / declare_rung / crossover_from_ladder / saturation / emit_refinement
# =============================================================================


def sigma_cell(cell_scores: Sequence[Sequence[float]], sigma_eval_val: float) -> float:
    """Pooled within-cell SD over every executed (arm, rung) cell of 4 seeds, floored at
    0.0202 (the campaign-family floor) and at sigma_eval. The cell set is FIXED before data --
    every executed cell, no run-time choice."""
    pooled = pooled_sd(cell_scores) if cell_scores else 0.0
    return ceil4(max(pooled, SIGMA_TRAIN_FLOOR, sigma_eval_val))


def se_pair_paired(paired_deltas: Sequence[float]) -> float:
    """The paired SE of the matched (arm - comparator) differences across the 4 seeds, floored
    at the jo2/d1r historical floor (0.0143) so this campaign's bar can never be weaker than any
    prior campaign's ([[paired-sem-is-the-yardstick]])."""
    import statistics

    if len(paired_deltas) < 2:
        sd = 0.0
    else:
        sd = statistics.stdev(paired_deltas)
    return ceil4(max(sd / 2, SE_PAIR_FLOOR))


def declare_rung(
    n: int, sft_scores: Sequence[float], ceiling_scores: Sequence[float],
    s_ceil_star: float, rc_sft: float, rc_ceil: float, band_rc_val: float,
) -> Dict[str, Any]:
    """The crossover statistic, fixed before data. TRAINS-BETTER(n) is DECLARED iff all four
    legs pass:
      1. p-leg: exact 4v4 permutation, p <= 0.0286 (the 4v4 floor -- complete separation).
      2. paired d-leg: d(n) = mean(SFT) - mean(CEILING) >= 2 * se_pair_paired(n).
      3. ceiling leg: mean(SFT) >= S_CEIL* + 2 * se_pair_paired(n), where S_CEIL* is the LARGEST
         RETRIEVAL-CEILING rung mean the campaign measured (retrieval cannot grow, so the honest
         bar is the best it ever managed, not the local comparator).
      4. guard (co-primary): rc_SFT - rc_CEIL >= -band_rc(n). Legs 1-3 passing with the guard
         BROKEN is TRAINS-TRADES, explicitly NOT a crossover.
    """
    sft_scores = list(sft_scores)
    ceiling_scores = list(ceiling_scores)
    p = exact_permutation_p(sft_scores, ceiling_scores)
    paired_deltas = [s - c for s, c in zip(sft_scores, ceiling_scores)] if len(sft_scores) == len(ceiling_scores) else []
    se_pair = se_pair_paired(paired_deltas) if paired_deltas else SE_PAIR_FLOOR
    d = (sum(sft_scores) / len(sft_scores) if sft_scores else 0.0) - (
        sum(ceiling_scores) / len(ceiling_scores) if ceiling_scores else 0.0)
    mean_sft = sum(sft_scores) / len(sft_scores) if sft_scores else 0.0

    leg_p = p <= P_THRESHOLD
    leg_paired_d = d >= 2 * se_pair
    leg_ceiling = mean_sft >= s_ceil_star + 2 * se_pair
    guard_clear = misquote_guard(rc_sft, rc_ceil, band_rc_val)

    legs = {"p": leg_p, "paired_d": leg_paired_d, "ceiling": leg_ceiling, "guard": guard_clear}
    if leg_p and leg_paired_d and leg_ceiling:
        state = "TRAINS-BETTER" if guard_clear else "TRAINS-TRADES"
    else:
        state = "NOT-SHOWN"

    return {
        "n": n, "legs": legs, "p": p, "d": d, "se_pair_paired": se_pair, "guard_clear": guard_clear,
        "mean_sft": mean_sft, "s_ceil_star": s_ceil_star, "state": state,
        "n_arm": len(sft_scores), "n_comparator": len(ceiling_scores),
        "permutation_floor": 2 / math.comb(8, 4),
    }


def crossover_from_ladder(ladder: Dict[str, Any]) -> Dict[str, Any]:
    """n* = the smallest executed rung that DECLARES (TRAINS-BETTER) and from which every larger
    executed rung also DECLARES. A rung that declares while a larger one does not is
    NON-MONOTONE. NO-CROSSOVER if no rung ever declares."""
    rungs = ladder["rungs"]
    executed_ns = sorted(int(n) for n in rungs)
    declares = {n: rungs[str(n)]["state"] == "TRAINS-BETTER" for n in executed_ns}

    # Non-monotone check FIRST: any rung a that declares while a STRICTLY LARGER rung b does
    # not declare breaks monotonicity, regardless of what happens at any rung beyond b (a rung
    # past b that redeclares does not retroactively make the a->b dip disappear -- reporting a
    # clean CROSSOVER at that later rung would misrepresent a curve that already dipped).
    non_monotone_pair = None
    for i, a in enumerate(executed_ns):
        if not declares[a]:
            continue
        for b in executed_ns[i + 1:]:
            if not declares[b]:
                non_monotone_pair = (a, b)
                break
        if non_monotone_pair:
            break

    n_star = None
    if non_monotone_pair is None:
        for n in executed_ns:
            if declares[n]:
                n_star = n
                break

    if non_monotone_pair is not None:
        verdict = "NON-MONOTONE"
    elif n_star is not None:
        verdict = "CROSSOVER"
    else:
        verdict = "NO-CROSSOVER"

    ceiling_means = [rungs[str(n)].get("mean_ceiling") for n in executed_ns if rungs[str(n)].get("mean_ceiling") is not None]
    s_ceil_star = max(ceiling_means) if ceiling_means else None
    sat = saturation(ceiling_means) if ceiling_means else "RETRIEVAL-FLAT"

    if verdict == "CROSSOVER":
        headline = f"CROSSOVER AT n={n_star}"
    elif verdict == "NON-MONOTONE":
        a, b = non_monotone_pair
        headline = f"NON-MONOTONE (declares at {a}, not at {b})"
    else:
        headline = "NO CROSSOVER BY n=253"

    return {
        "verdict": verdict, "n_star": n_star, "headline": headline, "rungs": rungs,
        "S_CEIL_star": s_ceil_star, "saturation": sat,
    }


def saturation(ceiling_means: Sequence[float], se_pair_val: float = SE_PAIR_FLOOR) -> str:
    """RETRIEVAL-FLAT iff max(S_CEIL) - min(S_CEIL) <= 2*se_pair over the executed rungs; else
    RETRIEVAL-RISES."""
    if not ceiling_means or len(ceiling_means) < 2:
        return "RETRIEVAL-FLAT"
    spread = max(ceiling_means) - min(ceiling_means)
    return "RETRIEVAL-FLAT" if spread <= 2 * se_pair_val else "RETRIEVAL-RISES"


def emit_refinement(ladder: Dict[str, Any]) -> Optional[int]:
    """The refinement rule, deterministic and pre-registered. Fires at most once, and only if
    (a) adjacent executed rungs a<b exist with TRAINS-BETTER not declared at a, declared at b,
    and b/a >= 4; or (b) no rung declares AND d(64) >= 0. Ties in the log2-nearest candidate
    resolve to the SMALLER rung."""
    rungs = ladder["rungs"]
    executed_ns = sorted(int(n) for n in rungs)
    declares = {n: rungs[str(n)]["state"] == "TRAINS-BETTER" for n in executed_ns}
    candidates = (2, 4, 16, 32, 128)

    def nearest(a: int, b: int) -> int:
        gm = math.sqrt(a * b)
        best = None
        best_dist = None
        for c in candidates:
            if not (a < c < b):
                continue
            dist = abs(math.log2(c) - math.log2(gm))
            if best is None or dist < best_dist - 1e-12 or (abs(dist - best_dist) <= 1e-12 and c < best):
                best = c
                best_dist = dist
        return best

    for a, b in zip(executed_ns, executed_ns[1:]):
        if not declares[a] and declares[b] and b / a >= 4:
            return nearest(a, b)

    if not any(declares.values()) and "64" in rungs:
        d64 = rungs["64"].get("d", -1.0)
        if d64 is not None and d64 >= 0 and 253 in executed_ns:
            return nearest(64, 253)

    return None


# =============================================================================
# ladder / recall / per-check / cost -- assembled from `results/{retceil,retapp,sft,gentle}/`
# =============================================================================


def _mean_s(path: Path) -> Optional[float]:
    if not path.is_file():
        return None
    return _load_json(path)["aggregate"]["mean_s"]


def _arm_draws(arm_path: Path, n: int) -> List[Path]:
    """One rung's scored draws for one arm. Correction 5: excludes `*-recall-*` files -- a recall
    draw (`sft-n8-s21-recall-seed101.json`) matches the bare `*-n{n}-s*-seed*.json` glob and would
    otherwise be averaged into the held-out SFT score."""
    if not arm_path.is_dir():
        return []
    return [f for f in sorted(arm_path.glob(f"*-n{n}-s*-seed*.json")) if "-recall-" not in f.name]


def cmd_ladder(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    rungs: Dict[str, Any] = {}
    for n in sorted(set(tfr.MAIN_LADDER) | set(tfr.REFINEMENT_LADDER)):
        cell: Dict[str, Any] = {"n": n, "arms": {}}
        for arm_dir, arm_name in (
            ("retceil", "RETRIEVAL-CEILING"), ("retapp", "RETRIEVAL-APP"),
            ("sft", "SFT"), ("gentle", "GENTLE"),
        ):
            scores = []
            for f in _arm_draws(results_dir / arm_dir, n):
                s = _mean_s(f)
                if s is not None:
                    scores.append(s)
            if scores:
                cell["arms"][arm_name] = {"scores": scores, "mean": sum(scores) / len(scores)}
        if cell["arms"].get("RETRIEVAL-CEILING"):
            cell["mean_ceiling"] = cell["arms"]["RETRIEVAL-CEILING"]["mean"]
        if cell["arms"]:
            rungs[str(n)] = cell
    ladder = {"rungs": rungs}
    out_path = args.out
    if args.check:
        committed = _load_json(out_path)
        if committed != ladder:
            print("[teacher_fewshot_gates] ladder --check MISMATCH", file=sys.stderr)
            return 1
        print("ladder --check OK")
        return 0
    _write_json(out_path, ladder)
    print(f"wrote {out_path}: {len(rungs)} rungs")
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    cells = []
    for f in sorted(results_dir.glob("**/*recall*.json")):
        d = _load_json(f)
        cells.append({"path": str(f), "mean_s": d.get("aggregate", {}).get("mean_s")})
    _write_json(args.out, {"cells": cells})
    print(f"wrote {args.out}: {len(cells)} recall cells")
    return 0


def cmd_per_check(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    report: Dict[str, Any] = {"arms": {}}
    for arm_dir in ("retceil", "retapp", "sft", "gentle"):
        arm_path = results_dir / arm_dir
        if not arm_path.is_dir():
            continue
        marker_rates: Dict[str, List[float]] = {}
        for f in sorted(arm_path.glob("*.json")):
            d = _load_json(f)
            for key, val in d.get("aggregate", {}).get("marker_rates", {}).items():
                marker_rates.setdefault(key, []).append(val)
        report["arms"][arm_dir] = {k: (sum(v) / len(v) if v else None) for k, v in marker_rates.items()}
    out_path = args.out
    if args.check:
        committed = _load_json(out_path)
        if committed != report:
            print("[teacher_fewshot_gates] per-check --check MISMATCH", file=sys.stderr)
            return 1
        print("per-check --check OK")
        return 0
    _write_json(out_path, report)
    print(f"wrote {out_path}")
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    token_table = _load_json(args.token_table)
    report: Dict[str, Any] = {"arms": {}}
    for arm_dir, arm_name in (
        ("retceil", "RETRIEVAL-CEILING"), ("retapp", "RETRIEVAL-APP"), ("sft", "SFT"), ("gentle", "GENTLE"),
    ):
        arm_path = results_dir / arm_dir
        prompt_tokens: List[int] = []
        wall_seconds: List[float] = []
        if arm_path.is_dir():
            for f in sorted(arm_path.glob("*.json")):
                d = _load_json(f)
                njk = d.get("njk", {})
                if "prompt_tokens_max" in njk:
                    prompt_tokens.append(njk["prompt_tokens_max"])
                if "wall_seconds" in njk:
                    wall_seconds.append(njk["wall_seconds"])
        max_tok = max(prompt_tokens) if prompt_tokens else None
        budget = "PASS" if arm_name != "RETRIEVAL-APP" else "PRICED"
        if max_tok is not None and arm_name in ("RETRIEVAL-CEILING", "SFT", "GENTLE"):
            budget = "PASS" if max_tok + tfr.SERVING_BUDGET_MAX_NEW_TOKENS <= tfr.SERVING_BUDGET_MAX_TOTAL_TOKENS else "FAIL"
        report["arms"][arm_name] = {
            "median_prompt_tokens": _median(prompt_tokens) if prompt_tokens else None,
            "max_prompt_tokens": max_tok,
            "serving_budget": budget,
            "median_wall_seconds": _median(wall_seconds) if wall_seconds else None,
        }
    out_path = args.out
    if args.check:
        committed = _load_json(out_path)
        if committed != report:
            print("[teacher_fewshot_gates] cost --check MISMATCH", file=sys.stderr)
            return 1
        print("cost --check OK")
        return 0
    _write_json(out_path, report)
    print(f"wrote {out_path}")
    return 0


def crossover_from_results(results_dir: Path) -> Dict[str, Any]:
    """PR-10 crossover over every executed rung, computed from the scored draws themselves.

    Correction 5: the guard leg now runs on MEASURED `guard_rates.rewrites_clean` per draw. The
    previous body read `cell["arms"][...].get("rewrites_clean", 1.0)` from a ladder that never
    stored it, so rc_SFT = rc_CEIL = 1.0 on every rung and the co-primary guard could not fail.
    A scored draw without `rewrites_clean` is now an INSTRUMENT HALT (exit 22), never a default.

    band_rc(n) = band_c(rc_SFT, N_SFT, k_SFT, rc_CEIL, N_CEIL, k_CEIL, sigma_c), the d1r/q8i/mkg
    formula: N = total completions over the cell's draws, k = number of draws, sigma_c = pooled
    within-cell SD of per-draw rc over every SFT/CEILING cell (floored at sqrt(pbar(1-pbar)/120)),
    pbar = mean per-draw rc over those cells."""
    cells: Dict[Tuple[str, int], List[Dict[str, float]]] = {}
    for n in tfr.ALL_RUNGS:
        for arm_dir, arm_name in (("retceil", "RETRIEVAL-CEILING"), ("sft", "SFT")):
            draws = []
            for f in _arm_draws(results_dir / arm_dir, n):
                agg = _load_json(f)["aggregate"]
                rc = agg.get("guard_rates", {}).get("rewrites_clean")
                if rc is None or "n" not in agg:
                    raise SystemExit(
                        f"[teacher_fewshot_gates] INSTRUMENT HALT: {f} has no measured "
                        "guard_rates.rewrites_clean / aggregate.n -- the co-primary guard "
                        "cannot be computed and is never defaulted")
                draws.append({"s": agg["mean_s"], "rc": rc, "n": agg["n"]})
            if draws:
                cells[(arm_name, n)] = draws

    paired_ns = sorted(n for n in tfr.ALL_RUNGS if ("SFT", n) in cells and ("RETRIEVAL-CEILING", n) in cells)
    rc_lists = [[d["rc"] for d in cells[(arm, n)]] for n in paired_ns for arm in ("RETRIEVAL-CEILING", "SFT")]
    all_rc = [r for lst in rc_lists for r in lst]
    pbar = sum(all_rc) / len(all_rc) if all_rc else 0.0
    sigma_c = sigma_c_d1r(rc_lists, pbar)

    ceil_means = [sum(d["s"] for d in cells[("RETRIEVAL-CEILING", n)]) / len(cells[("RETRIEVAL-CEILING", n)])
                  for n in tfr.ALL_RUNGS if ("RETRIEVAL-CEILING", n) in cells]
    s_ceil_star = max(ceil_means) if ceil_means else 0.0

    declared: Dict[str, Any] = {}
    for n in paired_ns:
        sft, ceil = cells[("SFT", n)], cells[("RETRIEVAL-CEILING", n)]
        rc_sft = sum(d["rc"] for d in sft) / len(sft)
        rc_ceil = sum(d["rc"] for d in ceil) / len(ceil)
        band_rc = band_c(rc_sft, sum(d["n"] for d in sft), len(sft),
                         rc_ceil, sum(d["n"] for d in ceil), len(ceil), sigma_c)
        result = declare_rung(n, [d["s"] for d in sft], [d["s"] for d in ceil], s_ceil_star,
                              rc_sft, rc_ceil, band_rc)
        result.update({"rc_sft": rc_sft, "rc_ceil": rc_ceil, "band_rc": band_rc,
                       "mean_ceiling": sum(d["s"] for d in ceil) / len(ceil)})
        declared[str(n)] = result

    return {
        "cell_rewrites_clean": {f"{arm}|{n}": [d["rc"] for d in cells[(arm, n)]]
                                for n in paired_ns for arm in ("RETRIEVAL-CEILING", "SFT")},
        "sigma_c": sigma_c,
        "pbar": pbar,
        "declared_rungs": declared,
        "crossover": crossover_from_ladder({"rungs": declared}),
        "refinement": emit_refinement({"rungs": {k: v for k, v in declared.items() if int(k) in tfr.MAIN_LADDER}}),
    }


def cmd_crossover(args: argparse.Namespace) -> int:
    try:
        report = crossover_from_results(Path(args.results_dir))
    except SystemExit as e:
        print(e.code, file=sys.stderr)
        return EXIT_INSTRUMENT
    out_path = args.out
    if args.check:
        if not Path(out_path).is_file():
            print(f"[teacher_fewshot_gates] crossover --check: {out_path} missing", file=sys.stderr)
            return 1
        if _load_json(out_path) != json.loads(json.dumps(report)):
            print("[teacher_fewshot_gates] crossover --check MISMATCH", file=sys.stderr)
            return 1
        print(f"crossover --check OK: {report['crossover']['verdict']}")
        return 0
    _write_json(out_path, report)
    print(f"wrote {out_path}: {report['crossover']['verdict']} ({report['crossover']['headline']}); "
          f"refinement={report['refinement']}")
    return 0


def refine_assert(crossover_path: Path, n: int, out_dir: Optional[Path]) -> None:
    """PR-11: `run-njk.sh --refine N` runs only the rung the pre-registered rule EMITTED, and the
    refinement fires at most once. HALTs (exit 30) if N differs from the committed crossover
    report's `refinement`, is not in the refinement set, or this box already holds SFT/CEILING
    output for any OTHER refinement rung."""
    emitted = _load_json(crossover_path).get("refinement")
    if emitted is None or int(emitted) != n or n not in tfr.REFINEMENT_LADDER:
        raise SystemExit(EXIT_A_SUBSET)
    if out_dir is not None:
        for other in tfr.REFINEMENT_LADDER:
            if other == n:
                continue
            if list(out_dir.glob(f"sft-n{other}-s*")) or list((out_dir / "results" / "retceil").glob(f"retceil-n{other}-s*")):
                raise SystemExit(EXIT_A_SUBSET)


def cmd_refine_assert(args: argparse.Namespace) -> int:
    try:
        refine_assert(Path(args.crossover), args.n, Path(args.out_dir) if args.out_dir else None)
    except SystemExit as e:
        print(f"[teacher_fewshot_gates] REFINE HALT: --refine {args.n} is not the single rung the "
              f"pre-registered rule emitted in {args.crossover} (or another refinement rung already "
              "ran on this box)", file=sys.stderr)
        return int(e.code)
    print(f"[teacher_fewshot_gates] refine-assert OK: n={args.n} is the emitted refinement rung")
    return 0


class ArgsNamespace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# =============================================================================
# order / pin
# =============================================================================


def _git(args: Sequence[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout


def cmd_order(args: argparse.Namespace) -> int:
    quick_dir = Path(args.quick_dir)
    log = _git(["log", "--reverse", "--format=%H\t%s"], REPO_ROOT)
    commits = []
    for line in log.splitlines():
        if "\t" in line:
            sha, subj = line.split("\t", 1)
            commits.append((sha, subj))
    pooling_log = _git(["log", "--format=%H", "--", str(quick_dir / "njk-pooling.json")], REPO_ROOT)
    pooling_shas = [s for s in pooling_log.splitlines() if s]

    order_idx = {sha: i for i, (sha, _s) in enumerate(commits)}
    prereg_positions = [i for i, (_sha, subj) in enumerate(commits) if subj.startswith("prereg(260917-njk)")]
    approval_positions = [
        i for i, (_sha, subj) in enumerate(commits) if subj.startswith("chore(260917-njk): user approval")
    ]
    pooling_set = set(pooling_shas)
    pooling_positions = [
        i for i, (sha, subj) in enumerate(commits)
        if subj.startswith("result(260917-njk): reuse") or sha in pooling_set
    ]
    training_positions = [
        i for i, (_sha, subj) in enumerate(commits)
        if subj.startswith("result(260917-njk)") and i not in pooling_positions
    ]

    violations: List[str] = []
    if not prereg_positions:
        violations.append("no prereg(260917-njk) commit found")
    if not approval_positions:
        violations.append("no approval commit found")
    if not pooling_positions:
        violations.append("no pooling/reuse-decision commit found")
    if prereg_positions and approval_positions and min(prereg_positions) >= min(approval_positions):
        violations.append("no prereg(260917-njk) commit precedes the approval commit")
    if approval_positions and pooling_positions and max(approval_positions) >= min(pooling_positions):
        violations.append("the approval commit does not precede the pooling-decision commit")
    if pooling_positions and training_positions and max(pooling_positions) >= min(training_positions):
        violations.append("the pooling-decision commit does not precede every training-result commit")

    report = {"ok": not violations, "violations": violations}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def compute_njk_pin(quick_dir: Path, d1r_quick_dir: Path, mkg_quick_dir: Path) -> Dict[str, Any]:
    head = _git(["rev-parse", "HEAD"], REPO_ROOT).strip()
    protected_diff_base = _git(["rev-parse", "HEAD"], REPO_ROOT).strip()
    files_to_hash: List[Path] = [
        _TRAINING_DIR / "teacher_fewshot_run.py",
        _TRAINING_DIR / "teacher_fewshot_gates.py",
        quick_dir / "njk-prereg.json",
        quick_dir / "260917-njk-PREREG.md",
        # Correction 5: the runner itself (Correction 4's stale on-box script was caught by hand,
        # not by parity) and the committed crossover report `--refine` asserts against.
        quick_dir / "run-njk.sh",
        quick_dir / "njk-crossover.json",
    ]
    hashes = {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in files_to_hash if p.is_file()}
    return {
        "protected_diff_base": protected_diff_base, "head_at_pin_time": head,
        "file_hashes": hashes,
    }


def cmd_pin(args: argparse.Namespace) -> int:
    pin = compute_njk_pin(Path(args.quick_dir), Path(args.d1r_quick_dir), Path(args.mkg_quick_dir))
    _write_json(args.out, pin)
    print(f"wrote {args.out}")
    return 0


def _scratch_relpath(rel: str) -> str:
    """Maps a repo-relative path (as stored in njk-instrument-pin.json's `file_hashes`,
    e.g. `tsuin_server2/training/teacher_fewshot_run.py` or
    `.planning/quick/260917-njk.../njk-prereg.json`) onto its layout under a box's
    `~/rlvr-scratch` scratch root, which mirrors the repo WITHOUT the `tsuin_server2/`
    prefix and with quick dirs at `quick/` rather than `.planning/quick/`."""
    if rel.startswith("tsuin_server2/"):
        return rel[len("tsuin_server2/"):]
    if rel.startswith(".planning/quick/"):
        return "quick/" + rel[len(".planning/quick/"):]
    return rel


def cmd_njk_parity(args: argparse.Namespace) -> int:
    """`teacher_gates parity` (jo2-era) reads `pin["groups"]`; njk-instrument-pin.json
    (written by `cmd_pin` above) has a flat top-level `file_hashes` dict instead, so
    `teacher_gates parity --pin njk-instrument-pin.json` silently no-ops (`pin.get("groups",
    {})` is empty -> zero files ever checked -> always reports ok:true). This subcommand is
    the real, teeth-having check for njk's own pin format: every path in `file_hashes` is
    re-hashed under `--scratch-root` (mapped via `_scratch_relpath`) and diffed against the
    pinned sha256."""
    pin = json.loads(Path(args.pin).read_text(encoding="utf-8"))
    scratch_root = Path(args.scratch_root)
    mismatches: List[str] = []
    for rel, expected in pin.get("file_hashes", {}).items():
        path = scratch_root / _scratch_relpath(rel)
        if not path.is_file():
            mismatches.append(f"{rel}: missing at {path}")
            continue
        actual = _sha256_file(path)
        if actual != expected:
            mismatches.append(f"{rel}: pinned={expected} on-box={actual}")
    result = {"ok": not mismatches, "mismatches": mismatches}
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else EXIT_HOST


# =============================================================================
# Correction 4: end-of-run inventory assertion (EXIT_INVENTORY, 38) -- "complete" means every
# output PR-15 requires for this box actually exists, not that run-njk.sh reached its last line.
# =============================================================================


def required_outputs(
    prereg: Dict[str, Any], host: str, subset_seeds: Sequence[int], first_seed: int,
    refine_n: Optional[int] = None,
) -> List[str]:
    """Every per-box output run-njk.sh's steps 2-9b are supposed to have produced under this
    box's own `~/out/njk/`, enumerated from the prereg's own ladder/subsets/eval_seed_convention
    -- never a retyped rung/seed list. `subset_seeds` is this box's own pair (21/22 for tsuin-s2,
    23/24 for tsuin-ada); `first_seed` is the rung-253 anchor draws' subset seed (the box's own
    FIRST_SEED -- rung 253 pairing degenerates, so one subset seed suffices, per
    `eval_seed_convention.rung_253_note`)."""
    results = f"results/{host}"
    out: List[str] = [
        f"{results}/cal-stock-seed101.DONE",
        f"{results}/stock-drift-seed101.DONE",
        f"{results}/cal-full11-seed101.DONE",
        f"negcontrols-{host}.DONE",
        f"smoke-{host}.TRAINED",
        f"{results}/njk-instrument-{host}.json",
    ]
    # Correction 5: a refinement rung adds RETRIEVAL-CEILING + SFT cells only (PR-11: no APP).
    for n in (1, 8, 64) + ((refine_n,) if refine_n else ()):
        for s in subset_seeds:
            out.append(f"results/retceil/retceil-n{n}-s{s}-seed101.DONE")
            if n == 8:
                out.append(f"results/retapp/retapp-n{n}-s{s}-seed101.DONE")
            sft = f"sft-n{n}-s{s}"
            out += [
                f"{sft}/{sft}.TRAINED",
                f"{sft}/{sft}.MINTED",
                f"{sft}/{sft}-heldout.DONE",
                f"{sft}/{sft}-recall.DONE",
            ]
    for es in prereg["eval_seed_convention"]["rung_253_anchor"][host]:
        out.append(f"results/retceil/retceil-n253-s{first_seed}-seed{es}.DONE")
        out.append(f"results/retapp/retapp-n253-s{first_seed}-seed{es}.DONE")
    return out


def cmd_inventory(args: argparse.Namespace) -> int:
    prereg = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
    subset_seeds = [int(s) for s in args.subset_seeds.split()]
    required = required_outputs(prereg, args.host, subset_seeds, args.first_seed, getattr(args, "refine_n", None))
    out_dir = Path(args.out_dir)
    missing = [rel for rel in required if not (out_dir / rel).is_file()]
    result = {"host": args.host, "checked": len(required), "missing": missing}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if missing:
        print(f"[teacher_fewshot_gates] INVENTORY HALT on {args.host}: {len(missing)} of "
              f"{len(required)} required outputs missing -- 'complete' must mean the "
              "measurement exists, not that run-njk.sh reached its last line:", file=sys.stderr)
        for rel in missing:
            print(f"  - {rel}", file=sys.stderr)
        return EXIT_INVENTORY
    print(f"[teacher_fewshot_gates] inventory OK on {args.host}: {len(required)}/{len(required)} "
          "required outputs present")
    return 0


# =============================================================================
# CLI
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_fewshot_gates: 260917-njk pre-registered gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("subset-assert")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_subset_assert)

    p = sub.add_parser("app-assert")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_app_assert)

    p = sub.add_parser("token-table")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_token_table)

    p = sub.add_parser("reuse-assert")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--d1r-quick-dir", default=str(D1R_QUICK_DIR_DEFAULT))
    p.add_argument("--mkg-quick-dir", default=str(MKG_QUICK_DIR_DEFAULT))
    p.add_argument("--base", default=None)
    p.add_argument("--pin", default=None, help=(
        "path to njk-instrument-pin.json to resolve --base from when --base is not given "
        "(defaults to <quick-dir>/njk-instrument-pin.json); HARD-FAILS (exit 37) if this "
        "cannot be resolved to a real commit -- never silently falls back to HEAD"
    ))
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--allow-missing-git", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_reuse_assert)

    p = sub.add_parser("instrument")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--prereg", required=True)
    p.add_argument("--host", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_instrument)

    p = sub.add_parser("pooling")
    p.add_argument("--d2-dir", required=True)
    p.add_argument("--ada-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_pooling)

    p = sub.add_parser("ladder")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_ladder)

    p = sub.add_parser("crossover")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--prereg", default=None)
    p.add_argument("--pooling", default=None)
    p.add_argument("--ladder", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_crossover)

    p = sub.add_parser("recall")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_recall)

    p = sub.add_parser("per-check")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_per_check)

    p = sub.add_parser("cost")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--token-table", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_cost)

    p = sub.add_parser("order")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.set_defaults(func=cmd_order)

    p = sub.add_parser("pin")
    p.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    p.add_argument("--d1r-quick-dir", default=str(D1R_QUICK_DIR_DEFAULT))
    p.add_argument("--mkg-quick-dir", default=str(MKG_QUICK_DIR_DEFAULT))
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_pin)

    p = sub.add_parser("parity")
    p.add_argument("--pin", required=True)
    p.add_argument("--scratch-root", required=True)
    p.set_defaults(func=cmd_njk_parity)

    p = sub.add_parser("inventory")
    p.add_argument("--out-dir", required=True, help="this box's ~/out/njk")
    p.add_argument("--prereg", default=str(QUICK_DIR_DEFAULT / "njk-prereg.json"))
    p.add_argument("--host", required=True)
    p.add_argument("--subset-seeds", required=True, help="space-separated, e.g. '21 22'")
    p.add_argument("--first-seed", type=int, required=True)
    p.add_argument("--refine-n", type=int, default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_inventory)

    p = sub.add_parser("refine-assert")
    p.add_argument("--crossover", required=True, help="the COMMITTED njk-crossover.json")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--out-dir", default=None, help="this box's ~/out/njk (at-most-once check)")
    p.set_defaults(func=cmd_refine_assert)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
