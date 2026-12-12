"""260917-njk driver: few-shot retrieval vs training at tiny corpus sizes.

Answers the product question the app actually faces (1-20 corrections, not 253): does SFT (and
SFT->GENTLE) at a given corpus size n beat retrieval's SATURATION CEILING -- the largest k of
the app's own retrieval path that fits the serving budget -- or does the app's existing
retrieval mechanism already win there? See `260917-njk-PREREG.md` for the full pre-registration.

This module is GPU-free by construction for everything except the SFT/GENTLE training stages
(`--stage sft` / `--arm gentle`), which are thin wrappers around `teacher_mech_run`'s and
`teacher_polish_run`'s own unmodified training code -- nothing here re-implements a training
loop. What this module adds, and only this:

  - `njk_approval_gate` -- structurally identical to `mkg_approval_gate`, over
    `260917-njk-APPROVAL.json` / `njk-prereg.json`.
  - `subset_ids` / `write_subset` -- the pinned, nested subset sampler (CD: subset(n,s) is a
    prefix of subset(m,s) for n<m, matching how a teacher's corrections actually accumulate).
  - `subset_sha_gate` -- A-3 (exit 30): the regenerated subset must match the pinned hashes.
  - `build_corrections` -- materialises the app's OWN corrections file, through the app's OWN
    `api_approve` handler (`teacher_twin/app.py`, loaded via `teacher_style._tt`).
  - `retrieval_records` -- builds the retrieval arms' prompts by calling the app's OWN
    `_retrieve_topk` / `_style_notes` / `_scrub_notes` / `_build_messages`, in `api_draft`'s own
    order. Nothing about retrieval is reimplemented.
  - A-1 APP-PATH / A-2 MECHANISM-RAN / A-4 SERVE-BUDGET (all exit 29/29/33) -- proving the app's
    real code ran, not just that its outputs look plausible.
  - M17-STEPS (exit 31) -- the recorded optimizer-step count of an SFT/GENTLE run equals the
    exposure the step schedule implies.
  - `njk_main()` for `--stage sft` -- a thin mirror of `teacher_mech_run.main()`'s SFT branch,
    swapping in njk's own approval gate and subset gate; `teacher_mech_run.py` is never edited.
  - `--arm gentle` -- `_run_arm` from `teacher_polish_run` unchanged, wired the same way
    `teacher_settle_run.py` (mkg) already wires it, over njk's own approval/pins.

    # GPU-free entry points (used by T1's own verify block and by run-njk.sh's Step 1):
    ./.venv310/bin/python -m training.teacher_fewshot_gates token-table --quick-dir <njk dir> \\
        --corpus <jo2 corpus dir> --check

    # Training entry points (T2 only -- never invoked by T1):
    ./.venv310/bin/python -m training.teacher_fewshot_run --stage sft --layers 12-15 --seed 21 \\
        --rung 8 --quick-dir <njk dir> --out-dir ~/out/njk/sft-n8-s21 --run-name sft-n8-s21
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from teacher_mech_run import (  # noqa: E402
    EXIT_G8,
    _der,
    _lp,
    assert_pinned_render,
    assert_sft_targets_score_1,
    build_sft_examples,
    current_now_calls,
    g0_env_check,
    install_date_pin,
    load_prereg,
    resolve_rank,
    template_gate,
    _run_sft_stage,
)
from teacher_polish_run import (  # noqa: E402
    _run_arm,
    assert_recipe_exact,
    build_q8i_dpo_kwargs,
)
from teacher_settle_run import (  # noqa: E402
    default_pins_path,
    mint_sft_pin,
    resolve_sft_pin,
)
from dpo_envelope_run import _parse_layers  # noqa: E402

import teacher_style as ts  # noqa: E402
import teacher_corpus as tc  # noqa: E402
from teacher_style_eval import (  # noqa: E402
    extract_essay_from_user_turn,
    load_heldout,
    run_config,
    sha256_file,
)

_tt = ts._tt
APP_SHA256 = ts.APP_SHA256
GENERIC_RUBRIC_TEXT = ts.GENERIC_RUBRIC_TEXT

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260917-njk-few-shot-retrieval-vs-training-at-tiny-c"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"
JO2_CORPUS_DIR_DEFAULT = JO2_QUICK_DIR_DEFAULT / "corpus"

# Mechanism exit codes reused verbatim (see PR-16): G0(2), corpus/pin/host(3), VRAM(4), G8(5),
# M1(10), M2(11), M4(13), M8(18), M9(19), M10(20), M11(23), M12(13), M14-MINT(3), M16(27),
# R-1(28) (in teacher_fewshot_gates.py). NEW here:
EXIT_A_APP_PATH = 29        # A-1 / A-2
EXIT_A_SUBSET = 30          # A-3
EXIT_M17_STEPS = 31         # M17-STEPS
EXIT_BUDGET = 32            # box GPU-minute ledger halt (run-njk.sh only)
EXIT_A_SERVE_BUDGET = 33    # A-4

MAIN_LADDER: Tuple[int, ...] = (1, 8, 64, 253)
REFINEMENT_LADDER: Tuple[int, ...] = (2, 4, 16, 32, 128)
ALL_RUNGS: Tuple[int, ...] = tuple(sorted(set(MAIN_LADDER) | set(REFINEMENT_LADDER)))
SUBSET_SEEDS: Tuple[int, ...] = (21, 22, 23, 24)
BOX_FOR_SUBSET_SEED: Dict[int, str] = {21: "tsuin-s2", 22: "tsuin-s2", 23: "tsuin-ada", 24: "tsuin-ada"}
SERVING_BUDGET_MAX_NEW_TOKENS = 350
SERVING_BUDGET_MAX_TOTAL_TOKENS = 2048


def _g0_prereg(prereg: Dict[str, Any]) -> Dict[str, Any]:
    """`g0_env_check` is reused UNCHANGED from `teacher_dpo_run.py` and expects
    `prereg["model"]["base_model"]`. njk's own prereg schema (PR-1..PR-20) carries the model
    identity under `sft_recipe`/`date_pin`/`capacity` instead of a top-level `model` key -- the
    schema was never given one. Rather than edit the already hash-pinned, user-approved
    `njk-prereg.json`, inject the same constant every other campaign's `model.base_model` names
    (`local_pipeline.BASE_MODEL_NAME`, itself `TWIN_BASE_MODEL` or the SmolLM3-3B default -- see
    PR-3) so the reused gate checks the real env var against the real base model."""
    if "model" in prereg:
        return prereg
    merged = dict(prereg)
    merged["model"] = {"base_model": _lp.BASE_MODEL_NAME}
    return merged


# =============================================================================
# njk's own approval gate -- structurally identical to `mkg_approval_gate`, over
# 260917-njk-APPROVAL.json / njk-prereg.json, including the `corrections` escape hatch.
# =============================================================================


def njk_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / "260917-njk-APPROVAL.json"
    if not approval_path.is_file():
        print(f"[teacher_fewshot_run] G8 HALT: {approval_path} is missing -- refusing to run "
              "without the user's relayed approval.", file=sys.stderr)
        raise SystemExit(EXIT_G8)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    prereg_path = quick_dir / "njk-prereg.json"
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    recorded_sha = approval.get("prereg_json_sha256")

    corrections = approval.get("corrections") or []
    corrected_shas = {
        c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)
    }

    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        print(f"[teacher_fewshot_run] G8 HALT: njk-prereg.json on disk hashes to {actual_sha!r}, "
              f"which matches neither the original approval ({recorded_sha!r}) nor any entry "
              f"in APPROVAL.json's corrections array ({sorted(s for s in corrected_shas if s)}).",
              file=sys.stderr)
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        print(f"[teacher_fewshot_run] G8: running under prereg Correction #{matching.get('id')} "
              f"({matching.get('title')!r}), approved via: {matching.get('user_choice_verbatim')!r}",
              flush=True)
    return approval


# =============================================================================
# Pinned subset sampler (nested by construction) + A-3 SUBSET-PIN
# =============================================================================


def subset_ids(all_ids: Sequence[str], n: int, seed: int) -> List[str]:
    """subset(n, s) = the first n ids of sorted(all_ids), permuted by
    `random.Random("njk:" + str(s)).shuffle(...)`. Nested by construction: the permutation is
    fixed per seed regardless of n, so subset(n,s) is always a prefix of subset(m,s) for n<m --
    a teacher's corrections accumulate, they are never re-drawn."""
    ordered = sorted(all_ids)
    rng = random.Random(f"njk:{seed}")
    rng.shuffle(ordered)
    if n > len(ordered):
        raise ValueError(f"subset_ids: n={n} exceeds corpus size {len(ordered)}")
    return ordered[:n]


def ids_sha256(ids: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False).encode("utf-8")).hexdigest()


def pairs_file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_subset(n: int, seed: int, corpus_pairs_path: Path | str, out_path: Path | str) -> Dict[str, Any]:
    """Writes a subset file that copies every top-level key of `corpus_pairs_path`, replacing
    `pairs` with the n selected pair objects in permutation order, plus an `njk_subset` block
    recording n, seed and the selected ids."""
    data = json.loads(Path(corpus_pairs_path).read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in data["pairs"]}
    selected_ids = subset_ids(list(by_id.keys()), n, seed)
    out = dict(data)
    out["pairs"] = [by_id[i] for i in selected_ids]
    out["njk_subset"] = {"n": n, "seed": seed, "ids": selected_ids}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def subset_sha_gate(subset_path: Path | str, n: int, seed: int, prereg: Dict[str, Any]) -> Dict[str, str]:
    """A-3, exit 30: the regenerated subset's id-list hash and whole-file hash must match
    `njk-prereg.json.subsets[n][seed]`, pinned in T1 before any GPU work."""
    pinned = prereg.get("subsets", {}).get(str(n), {}).get(str(seed))
    if pinned is None:
        print(f"[teacher_fewshot_run] A-3 HALT: no pinned subset for n={n} seed={seed} in "
              "njk-prereg.json", file=sys.stderr)
        raise SystemExit(EXIT_A_SUBSET)
    data = json.loads(Path(subset_path).read_text(encoding="utf-8"))
    actual_ids = data["njk_subset"]["ids"]
    actual_ids_sha = ids_sha256(actual_ids)
    actual_file_sha = pairs_file_sha256(subset_path)
    ok = actual_ids_sha == pinned["ids_sha256"] and actual_file_sha == pinned["pairs_file_sha256"]
    if not ok:
        print(f"[teacher_fewshot_run] A-3 HALT: subset(n={n}, seed={seed}) ids_sha256="
              f"{actual_ids_sha!r} file_sha256={actual_file_sha!r} != pinned "
              f"{pinned!r}", file=sys.stderr)
        raise SystemExit(EXIT_A_SUBSET)
    return {"ids_sha256": actual_ids_sha, "pairs_file_sha256": actual_file_sha}


# =============================================================================
# `build_corrections` -- materialises the app's OWN corrections file through the app's OWN
# `api_approve` handler. Nothing about the app's correction-recording path is reimplemented.
# =============================================================================


def build_corrections(subset_pairs: Sequence[Dict[str, Any]], scratch_dir: Path | str) -> List[Dict[str, Any]]:
    """For each pair in subset order (round 1..n): populates `_tt.DRAFTS[did]` with exactly the
    dict `api_draft` would have written for a stock draft on that essay, then calls
    `_tt.api_approve(_tt.ApproveRequest(...))`. The app computes `diff`, `round`, `kept_pct` and
    `edit_distance` itself. `_tt.EMBED_CACHE` and `_tt.DRAFTS` are cleared before and after."""
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    corrections_path = scratch_dir / "corrections.jsonl"
    if corrections_path.exists():
        corrections_path.unlink()
    _tt.CORRECTIONS_PATH = corrections_path
    _tt.DRAFTS.clear()
    _tt.EMBED_CACHE.clear()

    for pair in subset_pairs:
        messages = pair["messages"]
        draft_text = messages[2]["content"]
        submission = extract_essay_from_user_turn(messages[1]["content"])
        student = pair.get("student")
        topic_id = pair.get("topic_id")
        assignment_title = f"Argumentative Essay: {tc.TOPIC_TEXT[topic_id]}"
        did = pair["id"]
        _tt.DRAFTS[did] = {
            "draft": draft_text,
            "base_prompt": None,
            "examples_used": [],
            "sample_id": None,
            "student": student,
            "submission": submission,
            "rubric": GENERIC_RUBRIC_TEXT,
            "assignment_title": assignment_title,
        }
        final_text = messages[3]["content"]
        _tt.api_approve(_tt.ApproveRequest(draft_id=did, final=final_text))

    _tt.DRAFTS.clear()
    _tt.EMBED_CACHE.clear()
    return _tt._read_corrections()


# =============================================================================
# `retrieval_records` -- builds the retrieval arms' prompts through the app's OWN
# `_retrieve_topk` / `_style_notes` / `_scrub_notes` / `_build_messages`, in `api_draft`'s exact
# order. A-2's call counters live here.
# =============================================================================

CALL_COUNTS: Dict[str, int] = {"_retrieve_topk": 0, "_style_notes": 0, "_build_messages": 0}


def reset_call_counts() -> None:
    for key in CALL_COUNTS:
        CALL_COUNTS[key] = 0


def retrieval_records(
    heldout: Sequence[Dict[str, Any]], corrections: Sequence[Dict[str, Any]], k: int,
) -> List[Dict[str, Any]]:
    """Deep-copies every held-out record, replacing `eval_messages` with the app's own
    composition. The notes computation does not depend on the record, so (matching the plan's
    A-2 count contract) it fires ONCE per cell, not once per record; `_retrieve_topk` and
    `_build_messages` fire once per record, exactly as `api_draft` does per request."""
    corrections = list(corrections)
    notes = _tt._scrub_notes(_tt._style_notes(corrections), corrections)
    CALL_COUNTS["_style_notes"] += 1

    out: List[Dict[str, Any]] = []
    for rec in heldout:
        record = copy.deepcopy(rec)
        submission = record["submission"]
        topk = _tt._retrieve_topk(submission, corrections, k)
        CALL_COUNTS["_retrieve_topk"] += 1
        examples = [{"record": r, "similarity": round(sim, 3)} for sim, r in topk]
        student = record.get("student")
        title = f"Argumentative Essay: {tc.TOPIC_TEXT[record['topic_id']]}"
        messages = _tt._build_messages(
            tc.TEACHER_NAME, GENERIC_RUBRIC_TEXT, title, submission, examples,
            len(corrections), notes, student,
        )
        CALL_COUNTS["_build_messages"] += 1
        record["eval_messages"] = messages
        out.append(record)
    return out


def messages_by_heldout_id(records: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    return {r["id"]: r["eval_messages"] for r in records}


def rendered_messages_sha256(records: Sequence[Dict[str, Any]]) -> str:
    payload = messages_by_heldout_id(records)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# =============================================================================
# A-1 APP-PATH / A-2 MECHANISM-RAN / A-4 SERVE-BUDGET (all GPU-free, exit 29/29/33)
# =============================================================================


def assert_app_path(
    prereg: Dict[str, Any], arm: str, n: int, seed: int, records: Sequence[Dict[str, Any]],
) -> None:
    """A-1: APP_SHA256 matches the pin; TT_TOPK==3; the embedder resolves to `overlap`; and this
    cell's rendered-message sha256 matches the pin from T1.

    The embedder check is the harness invariant, not a venv import probe: `teacher_style.py`
    force-defaults `TT_FAKE_LLM=1` BEFORE loading `app.py`, which resolves `TT_EMBEDDER` to
    "overlap" regardless of the calling venv, and the FastAPI lifespan (the only code path that
    would ever try to import sentence_transformers) is never triggered by a direct importlib
    load. That is provable structurally, in any venv, without importing sentence_transformers at
    all -- whether sentence_transformers happens to be pip-installed in the CALLING venv is
    irrelevant to what THIS harness measures. CORRECTED 2026-09-18 (pre-data, PR-20
    Correction 1 in njk-prereg.json): this docstring previously posed a separate "does the box's
    PRODUCTION serving venv also fall back to overlap under TT_FAKE_LLM=0" question and pointed
    to an on-box `import sentence_transformers`-must-fail probe in `run-njk.sh` Step 1 as its
    answer. That probe has been removed: it asserted a false premise (sentence_transformers is
    NOT absent from `/opt/tsuin/venv-backend` -- it is pinned at
    `deploy/requirements-backend.txt` line 99 and installed there on both boxes since the
    2026-08-22 provisioning) and the question itself is moot for njk, which never runs `app.py`
    with `TT_FAKE_LLM=0` or through its FastAPI lifespan. `run-njk.sh` now asserts the same
    `_tt.TT_EMBEDDER == "overlap"` invariant checked here, on-box, before any GPU work."""
    problems: List[str] = []
    if APP_SHA256 != prereg["app"]["sha256"]:
        problems.append(f"APP_SHA256={APP_SHA256!r} != pinned {prereg['app']['sha256']!r}")
    if _tt.TT_TOPK != 3:
        problems.append(f"TT_TOPK={_tt.TT_TOPK!r} != 3")
    if _tt.TT_EMBEDDER != "overlap":
        problems.append(f"TT_EMBEDDER={_tt.TT_EMBEDDER!r} != 'overlap' (harness invariant broken)")
    actual_sha = rendered_messages_sha256(records)
    pinned_sha = prereg.get("retrieval_messages", {}).get(arm, {}).get(str(n), {}).get(str(seed))
    if actual_sha != pinned_sha:
        problems.append(f"rendered-message sha256 {actual_sha!r} != pinned {pinned_sha!r} "
                         f"for arm={arm} n={n} seed={seed}")
    if problems:
        print("[teacher_fewshot_run] A-1 APP-PATH HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_A_APP_PATH)


def assert_mechanism_ran(n_records: int, n_corrections: int) -> None:
    """A-2: `_retrieve_topk` and `_build_messages` must each have fired exactly `n_records`
    times, `_style_notes` exactly once, and `_read_corrections()` must return `n_corrections` --
    the observable that proves the mechanism EXECUTED, not just that its outcome looks right."""
    problems: List[str] = []
    if CALL_COUNTS["_retrieve_topk"] != n_records:
        problems.append(f"_retrieve_topk fired {CALL_COUNTS['_retrieve_topk']} times, expected {n_records}")
    if CALL_COUNTS["_build_messages"] != n_records:
        problems.append(f"_build_messages fired {CALL_COUNTS['_build_messages']} times, expected {n_records}")
    if CALL_COUNTS["_style_notes"] != 1:
        problems.append(f"_style_notes fired {CALL_COUNTS['_style_notes']} times, expected 1")
    actual_n = len(_tt._read_corrections())
    if actual_n != n_corrections:
        problems.append(f"_read_corrections() returned {actual_n} records, expected {n_corrections}")
    if problems:
        print("[teacher_fewshot_run] A-2 MECHANISM-RAN HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_A_APP_PATH)


def prompt_token_count(tokenizer, messages: List[Dict[str, str]]) -> int:
    rendered = tc.render_prompt(tokenizer, messages)
    return len(tokenizer(rendered).input_ids)


def assert_serve_budget(
    tokenizer, records: Sequence[Dict[str, Any]],
    max_new_tokens: int = SERVING_BUDGET_MAX_NEW_TOKENS, max_total_tokens: int = SERVING_BUDGET_MAX_TOTAL_TOKENS,
) -> None:
    """A-4, exit 33: every prompt the CEILING arm actually renders must satisfy
    `prompt_tokens + max_new_tokens <= max_total_tokens`. Scoped to the L4 serving budget this
    campaign runs on (350 / 2048) -- the CEILING arm is defined to fit it by construction; the
    APP arm (k=3) is priced, never gated, because it is the over-budget mechanism being priced."""
    overruns = []
    for rec in records:
        n_tok = prompt_token_count(tokenizer, rec["eval_messages"])
        if n_tok + max_new_tokens > max_total_tokens:
            overruns.append({"id": rec.get("id"), "prompt_tokens": n_tok})
    if overruns:
        print(f"[teacher_fewshot_run] A-4 SERVE-BUDGET HALT: {len(overruns)} prompt(s) exceed "
              f"{max_total_tokens - max_new_tokens} tokens: {overruns[:3]}", file=sys.stderr)
        raise SystemExit(EXIT_A_SERVE_BUDGET)


# =============================================================================
# M17-STEPS: the recorded optimizer-step count must equal the step schedule (PR-19 confound).
# =============================================================================


def expected_sft_steps(n: int, epochs: int = 3) -> int:
    import math

    return math.ceil(n / 4) * epochs


def expected_gentle_steps(n: int, epochs: int = 1) -> int:
    import math

    return math.ceil(n / 4) * epochs


def assert_step_schedule(realised_steps: int, n: int, kind: str) -> None:
    """M17-STEPS, exit 31: SFT must record exactly ceil(n/4)*3 optimizer steps, GENTLE exactly
    ceil(n/4)*1 -- the step schedule is the campaign's single biggest confound (PR-19), so it is
    asserted rather than assumed."""
    if kind == "sft":
        expected = expected_sft_steps(n)
    elif kind == "gentle":
        expected = expected_gentle_steps(n)
    else:
        raise ValueError(f"assert_step_schedule: unknown kind {kind!r}")
    if realised_steps != expected:
        print(f"[teacher_fewshot_run] M17-STEPS HALT: {kind} at n={n} recorded {realised_steps} "
              f"optimizer steps, expected {expected}", file=sys.stderr)
        raise SystemExit(EXIT_M17_STEPS)


# =============================================================================
# run_retrieval_draw: builds the records, runs A-1/A-2/A-4, then calls
# `teacher_style_eval.run_config` UNCHANGED.
# =============================================================================


def run_retrieval_draw(
    model, tokenizer, heldout: Sequence[Dict[str, Any]], corrections: Sequence[Dict[str, Any]],
    k: int, arm: str, n: int, seed: int, prereg: Dict[str, Any], eval_seed: int,
    heldout_sha256: str, enforce_budget: bool = True,
) -> Dict[str, Any]:
    import time

    reset_call_counts()
    records = retrieval_records(heldout, corrections, k)
    assert_mechanism_ran(len(heldout), len(corrections))
    assert_app_path(prereg, arm, n, seed, records)
    if enforce_budget:
        assert_serve_budget(tokenizer, records)

    start = time.time()
    config = {"name": f"{arm}-n{n}-s{seed}-seed{eval_seed}", "eval_seed": eval_seed}
    result = run_config(model, tokenizer, None, records, config, None, None, heldout_sha256)
    wall_seconds = round(time.time() - start, 2)

    token_counts = [prompt_token_count(tokenizer, r["eval_messages"]) for r in records]
    result["njk"] = {
        "arm": arm, "n": n, "seed": seed, "k": k,
        "prompt_tokens_median": sorted(token_counts)[len(token_counts) // 2] if token_counts else 0,
        "prompt_tokens_max": max(token_counts) if token_counts else 0,
        "budget_headroom": SERVING_BUDGET_MAX_TOTAL_TOKENS - SERVING_BUDGET_MAX_NEW_TOKENS - max(token_counts, default=0),
        "wall_seconds": wall_seconds,
    }
    return result


# =============================================================================
# njk_main() for `--stage sft` -- mirrors `teacher_mech_run.main()`'s SFT branch, swapping in
# njk's own approval gate and subset gate. `teacher_mech_run.py` is never edited.
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None, choices=("sft",))
    ap.add_argument("--arm", default=None, choices=("gentle",))
    ap.add_argument("--draw", default=None, choices=("ceiling", "app"),
                     help="GPU-eval-only: a RETRIEVAL-CEILING or RETRIEVAL-APP draw")
    ap.add_argument("--layers", default="12-15")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rung", type=int, default=None, help="corpus size n (required for "
                     "--stage sft / --draw; mutually exclusive with --pairs on --arm gentle)")
    ap.add_argument("--eval-seed", type=int, default=101)
    ap.add_argument("--corpus", default=str(JO2_CORPUS_DIR_DEFAULT))
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init-adapter", default=None, help="required for --arm gentle")
    ap.add_argument("--sft-train-run", default=None, help="required for --arm gentle")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test override")
    ap.add_argument("--delete-init-after", action="store_true")
    ap.add_argument(
        "--m8-negative-control", default=None, choices=("perturb-ref", "perturb-ref-after-check"),
    )
    ap.add_argument(
        "--pairs", default=None,
        help="NEGATIVE-CONTROL-ONLY bypass for --arm gentle, mirroring teacher_settle_run.py's "
             "(mkg) own --pairs interface. When given, skips subset_sha_gate entirely -- there is "
             "no rung/subset of njk's own to validate for a cheap control run against a REUSED "
             "foreign adapter (e.g. d1r's sft-s11/sft-s13). assert_resolved_sft_pin/M14 and M8 "
             "itself (wire_m8, via --m8-negative-control) remain fully active regardless. Refuses "
             "to combine with --rung, and is never valid for --stage sft or --draw, so this path "
             "can never be used for a measured arm.",
    )
    ap.add_argument("--host", default=None, help="overrides socket.gethostname() (tests only)")
    ap.add_argument("--pins-path", default=None)
    ap.add_argument(
        "--mint", action="store_true",
        help="Correction 4 (260917-njk, pre-data instrument fix): mint mode records "
             "--init-adapter's sha256 into the pins file at --pins-path (or the default "
             "mkg-sft-pins-{host}.json under --quick-dir, from teacher_settle_run's "
             "default_pins_path) and exits, without training anything. Reuses "
             "mint_sft_pin UNCHANGED (M14-MINT, T-njk-08) -- the sha is recorded the "
             "instant an adapter is written, before any consumer opens it, even though "
             "njk carries no GENTLE consumer after Correction 2. run-njk.sh always "
             "passes an explicit --pins-path scoped PER RUNG (njk-sft-pins-n{n}-{host}.json) "
             "because njk trains one adapter per (rung, seed) -- three rungs share each "
             "seed -- and mint_sft_pin's pin key is the bare seed, so a single shared pins "
             "file across rungs would collide (the second rung's mint for the same seed "
             "would hit 'already minted with a different sha' and HALT).",
    )
    return ap


def _subset_pairs_for(args: argparse.Namespace, prereg: Dict[str, Any], scratch_dir: Path) -> List[Dict[str, Any]]:
    corpus_pairs_path = Path(args.corpus) / "pairs-train.json"
    subset_path = scratch_dir / f"subset-n{args.rung}-s{args.seed}.json"
    subset = write_subset(args.rung, args.seed, corpus_pairs_path, subset_path)
    subset_sha_gate(subset_path, args.rung, args.seed, prereg)
    return subset["pairs"]


def njk_main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(list(sys.argv[1:]) if argv is None else list(argv))

    # `--pairs` is a negative-control-only bypass (see its help text): refuse it alongside
    # `--rung` unconditionally, and refuse it outright for --stage sft / --draw, so it can never
    # be routed onto a measured arm -- only --arm gentle's own bypass path ever reads it.
    if args.pairs is not None and args.rung is not None:
        ap.error("--pairs and --rung are mutually exclusive: --pairs is a negative-control-only "
                  "bypass for --arm gentle against a reused foreign adapter (no rung/subset of "
                  "its own to validate); a measured arm is always addressed by --rung.")
    if args.pairs is not None and args.arm != "gentle":
        ap.error("--pairs is valid only with --arm gentle (negative-control-only bypass); "
                  "--stage sft and --draw always require --rung.")
    if not args.mint and args.arm != "gentle" and args.rung is None:
        ap.error("--rung is required for --stage sft and --draw")
    if args.mint and args.init_adapter is None:
        ap.error("--init-adapter is required for --mint")

    host = args.host or socket.gethostname()
    quick_dir = Path(args.quick_dir)
    approval = njk_approval_gate(quick_dir)
    prereg = load_prereg(quick_dir / "njk-prereg.json")

    if args.mint:
        # Correction 4: mint the SFT adapter's pin (M14-MINT, mint_sft_pin unchanged import
        # from teacher_settle_run). Never routes through teacher_settle_run.main() -- that
        # entry point hardcodes mkg's own "mkg-prereg.json"/mkg_approval_gate, which do not
        # exist under njk's quick-dir.
        pins_path = Path(args.pins_path) if args.pins_path else default_pins_path(quick_dir, host)
        entry = mint_sft_pin(args.init_adapter, args.seed, host, pins_path)
        print(f"[teacher_fewshot_run] minted seed {args.seed}: {entry}", flush=True)
        return 0

    if args.arm == "gentle":
        return _run_gentle(args, prereg, host, approval)
    if args.draw is not None:
        return _run_draw(args, prereg, host)
    if args.stage == "sft":
        return _run_sft(args, prereg, host, approval)
    ap.error("exactly one of --stage sft, --arm gentle, or --draw is required")
    return 2  # pragma: no cover -- ap.error raises SystemExit(2)


def _run_draw(args: argparse.Namespace, prereg: Dict[str, Any], host: str) -> int:
    """`--draw ceiling|app`: a GPU eval-only retrieval draw (no training). Loads stock SmolLM3
    once, builds the subset's corrections through the app's own `api_approve`, then calls
    `run_retrieval_draw` (A-1/A-2/A-4 + `teacher_style_eval.run_config` unchanged)."""
    g0_env_check(_g0_prereg(prereg))
    scratch_dir = Path(args.out_dir) / "_njk_scratch"
    rows = _subset_pairs_for(args, prereg, scratch_dir)
    corrections = build_corrections(rows, scratch_dir / "corrections")

    arm = "RETRIEVAL-CEILING" if args.draw == "ceiling" else "RETRIEVAL-APP"
    k = prereg["retrieval"]["ceiling_k"] if args.draw == "ceiling" else prereg["retrieval"]["app_topk"]
    # A-4 is enforced on the CEILING arm UNLESS this campaign's own measured branch already
    # declares it OVER-BUDGET-BY-CONSTRUCTION (the k_max==0 branch: even k=1 does not fit, so
    # CEILING is defined at k=1 anyway as the smallest non-empty retrieval mechanism, and the
    # gate would otherwise halt on every single CEILING draw for a condition already named and
    # accepted in the prereg before approval).
    enforce_budget = args.draw == "ceiling" and not prereg["retrieval"].get("over_budget_by_construction", False)

    pin_date = prereg["date_pin"]["pinned_date"]
    from transformers import AutoTokenizer

    install_date_pin(pin_date)
    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    corpus_dir = Path(args.corpus)
    heldout = load_heldout(corpus_dir / "heldout.json")
    heldout_sha = sha256_file(corpus_dir / "heldout.json")

    device = _lp._resolve_device()
    model = _lp._load_base_model(device)
    model.eval()

    result = run_retrieval_draw(
        model, tokenizer, heldout, corrections, k, arm, args.rung, args.seed, prereg,
        args.eval_seed, heldout_sha, enforce_budget=enforce_budget,
    )
    out_path = Path(args.out_dir) / f"{args.run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (Path(args.out_dir) / f"{args.run_name}.DONE").write_text("ok\n", encoding="utf-8")
    print(f"[teacher_fewshot_run] wrote {out_path}: mean_s={result['aggregate']['mean_s']:.4f}", flush=True)
    return 0


def _run_sft(args: argparse.Namespace, prereg: Dict[str, Any], host: str, approval: Dict[str, Any]) -> int:
    g0_env_check(_g0_prereg(prereg))

    out_dir = Path(args.out_dir)
    scratch_dir = out_dir / "_njk_scratch"
    rows = _subset_pairs_for(args, prereg, scratch_dir)
    if not rows:
        raise RuntimeError(f"[teacher_fewshot_run] subset n={args.rung} seed={args.seed} carries zero pairs")

    layers = _parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)
    pin_date = prereg["date_pin"]["pinned_date"]

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)

    adapter_out = out_dir / "adapter"
    init_dir = out_dir / "init"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    pairs_sha256 = _der._sha256_of(str(scratch_dir / f"subset-n{args.rung}-s{args.seed}.json"))
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[teacher_fewshot_run] stage=sft rung={args.rung} layers={args.layers} rank={rank} "
          f"seed={args.seed} device={device} bf16={bf16_flag} pin={pin_date}", flush=True)
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "stage": "sft", "rung": args.rung, "layers": layers, "layers_arg": args.layers,
            "rank": rank, "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "device": device, "bf16": bf16_flag, "host": host, "pairs_sha256": pairs_sha256,
            "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
            "expected_optimizer_steps": expected_sft_steps(args.rung),
        },
        "rendered_first_prompt": rendered_first_prompt,
    }

    try:
        _run_sft_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                        adapter_out, init_dir, bf16_flag, device, pin_date, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
        print(f"[teacher_fewshot_run] wrote {out_json_path}", flush=True)

    diff_failures = run_json.get("_diff_failures") or []
    if diff_failures:
        print("\n[teacher_fewshot_run] M4 HALT:", file=sys.stderr)
        for msg in diff_failures:
            print(f"  - {msg}", file=sys.stderr)
        return 13

    realised_steps = (run_json.get("log_history") or [{}])[-1].get("step") if run_json.get("log_history") else None
    if realised_steps is not None:
        assert_step_schedule(int(realised_steps), args.rung, "sft")

    if args.delete_init_after and init_dir.is_dir():
        import shutil

        shutil.rmtree(init_dir, ignore_errors=True)

    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    print("\n[teacher_fewshot_run] mechanism observables OK.")
    return 0


def _run_gentle(args: argparse.Namespace, prereg: Dict[str, Any], host: str, approval: Dict[str, Any]) -> int:
    missing = [
        name for name, val in (
            ("--init-adapter", args.init_adapter), ("--sft-train-run", args.sft_train_run),
        ) if val is None
    ]
    if missing:
        raise SystemExit(f"the following arguments are required for --arm gentle: {', '.join(missing)}")
    if args.pairs is None and args.rung is None:
        raise SystemExit("--arm gentle requires either --rung (measured arm) or --pairs "
                          "(negative-control-only bypass)")

    g0_env_check(_g0_prereg(prereg))
    pins_path = Path(args.pins_path) if args.pins_path else default_pins_path(prereg_dir_for(args), host)

    from teacher_settle_run import assert_resolved_sft_pin

    # M14/assert_resolved_sft_pin stays fully active regardless of --pairs vs --rung -- this is
    # the one check a negative-control-only bypass must NEVER skip (see --pairs help text).
    assert_resolved_sft_pin(args.init_adapter, args.seed, prereg, pins_path)

    out_dir = Path(args.out_dir)
    scratch_dir = out_dir / "_njk_scratch"
    if args.pairs is not None:
        # Negative-control-only bypass, mirroring teacher_settle_run.py's own --pairs interface:
        # a cheap 8-step control against a REUSED foreign adapter has no rung/subset of njk's own
        # to validate, so subset_sha_gate (and write_subset) are skipped entirely. M8 itself
        # (wire_m8, inside _run_arm below) is untouched and fires exactly as it does for a
        # measured arm.
        pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
        rows = pairs_data["pairs"]
        if not rows:
            raise RuntimeError(f"[teacher_fewshot_run] {args.pairs} carries zero pairs")
        pairs_sha256 = _der._sha256_of(args.pairs)
    else:
        rows = _subset_pairs_for(args, prereg, scratch_dir)
        pairs_sha256 = _der._sha256_of(str(scratch_dir / f"subset-n{args.rung}-s{args.seed}.json"))

    layers = _parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)
    pin_date = prereg["date_pin"]["pinned_date"]

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)

    adapter_out = out_dir / "adapter"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "arm": "gentle", "rung": args.rung, "layers": layers, "layers_arg": args.layers,
            "rank": rank, "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "device": device, "bf16": bf16_flag, "host": host, "pairs_sha256": pairs_sha256,
            "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "expected_optimizer_steps": expected_gentle_steps(args.rung) if args.rung is not None else None,
        },
        "rendered_first_prompt": rendered_first_prompt,
    }

    _run_arm(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir, adapter_out,
             bf16_flag, device, run_json)

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")

    realised_steps = (run_json.get("log_history") or [{}])[-1].get("step") if run_json.get("log_history") else None
    if realised_steps is not None and args.rung is not None:
        # M17-STEPS is a measured-arm-only check (it validates against a rung's own step
        # schedule); a --pairs negative-control run carries no rung, matching
        # teacher_settle_run.py's own omission of this assertion for its --pairs-only interface.
        assert_step_schedule(int(realised_steps), args.rung, "gentle")

    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    print("\n[teacher_fewshot_run] mechanism observables OK.")
    return 0


def prereg_dir_for(args: argparse.Namespace) -> Path:
    return Path(args.quick_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return njk_main(argv)


if __name__ == "__main__":
    sys.exit(main())
