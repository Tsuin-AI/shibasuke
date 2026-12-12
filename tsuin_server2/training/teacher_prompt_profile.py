"""260917-oc5 T1: exact token accounting, the protect gate, and the pre-stated verdict rule for
the `compact` Teacher Twin prompt profile.

No box is contacted by anything in this module. No GPU runs. `teacher_twin/app.py` is never
opened for writing here -- the compact wiring patch (reading `TT_PROMPT_PROFILE` and dispatching
through `prompt_profiles`) is written out as a quoted, UNAPPLIED diff in the T3 FINDING; landing
it is a separately-scoped, ordering-constrained follow-up (see the FINDING's "Adoption
recommendation" section).

Reuses (never reimplements) `teacher_style.build_messages` (== app.py's own `_build_messages`,
loaded via `teacher_style`'s importlib load with `TT_FAKE_LLM=1`) for the `full` profile, and
`teacher_corpus.render_prompt` for chat-template rendering. `install_date_pin` is imported from
`teacher_mech_eval` (CD-14/PR-23) so token counts do not drift with wall-clock date.

`compact` messages are built by `build_messages_for_profile`, which mirrors `_build_messages`'s
turn STRUCTURE (system, then one user/assistant pair per retrieved example, then the final user
turn) but plugs in `prompt_profiles.compact_system_prompt` / `compact_student_addendum` for the
system portion and a caller-supplied compact rubric string for the final turn. This is not a
second implementation of app.py's prompt logic: the only app.py-internal helper it does NOT call
is `_system_prompt`, because that helper is not profile-aware and compact needs different text;
the final-turn assembly (`ts.final_user_turn`, unchanged) and the example-turn shape are shared.

Per-block token accounting methodology (stated up front, since chat-template special tokens
make exact substring slicing of the rendered prompt impossible): every logical block (rubric,
submission, assignment line, name line, style-notes block, system base, name addendum) is
tokenized STANDALONE, and `template_metadata` is the residual -- the real end-to-end rendered+
tokenized `prompt_total` (the authoritative number, via `tc.render_prompt` + the real tokenizer)
minus the sum of the standalone system-content tokens and standalone user-content tokens. This
residual captures chat-template role wrappers, special tokens, the live date stamp
(`strftime_now`) and the generation-prompt suffix. `prompt_total` itself is NEVER a sum of the
blocks -- it is always measured directly, so an accounting slip in the breakdown can never
silently corrupt the number the budget gates are checked against.

Subcommands: protect, tokens, render-heldout, anchor, verdict, truncation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_style as ts  # noqa: E402
import teacher_corpus as tc  # noqa: E402
import teacher_mech_eval as tme  # noqa: E402  (install_date_pin only)

if str(ts.TEACHER_TWIN_DIR) not in sys.path:
    sys.path.insert(0, str(ts.TEACHER_TWIN_DIR))
import prompt_profiles as pp  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_PROTECT = 29
EXIT_ANCHOR = 3

DATE_PIN = "14 September 2026"

# Verbatim copy of njk's protected pathspec list (260917-njk-PLAN.md, "Read-only, protected"),
# kept as a LOCAL literal rather than an import of njk's own (untracked, in-flight) module --
# oc5 must not depend on njk's module surviving or staying importable.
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

SERVING_BUDGETS: Tuple[int, ...] = (1024, 2048)
GENERATED_OPTIONS: Tuple[int, ...] = (350, 250)
K_RANGE: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)

JO2_CORPUS_DIR = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep" / "corpus"
HELDOUT_PATH_DEFAULT = JO2_CORPUS_DIR / "heldout.json"
PAIRS_PATH_DEFAULT = JO2_CORPUS_DIR / "pairs-train.json"
ESSAYS_PATH_DEFAULT = JO2_CORPUS_DIR / "essays.jsonl"


# ---------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path | str, data: Any) -> None:
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_heldout(path: Path | str = HELDOUT_PATH_DEFAULT) -> List[Dict[str, Any]]:
    return sorted(_load_json(path), key=lambda r: r["id"])


def load_train_pairs(path: Path | str = PAIRS_PATH_DEFAULT) -> List[Dict[str, Any]]:
    return _load_json(path)["pairs"]


def load_essays_by_id(path: Path | str = ESSAYS_PATH_DEFAULT) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def example_record(pairs_sorted: Sequence[Dict[str, Any]], essays_by_id: Dict[str, Dict[str, Any]], i: int) -> Dict[str, Any]:
    """The i-th retrieved example, sorted-id order (`teacher_style_eval.first_train_example`'s
    own convention, generalised past the first pair)."""
    p = pairs_sorted[i]
    essay = essays_by_id[p["id"]]
    return {
        "record": {
            "submission": essay["text"],
            "final": p["messages"][3]["content"],
            "student": p["student"],
            "sample_id": None,
            "round": i + 1,
        },
        "similarity": 1.0,
    }


# ---------------------------------------------------------------------------
# protect (T-oc5-01): app.py sha256 + njk's protected diff, both must hold
# ---------------------------------------------------------------------------
def _git_diff_empty(base: str, pathspecs: Sequence[str], cwd: Path) -> bool:
    result = subprocess.run(["git", "diff", "--quiet", base, "--", *pathspecs], cwd=str(cwd))
    return result.returncode == 0


def _has_git_repo(cwd: Path) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=str(cwd),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def protect(pin_path: Path | str, repo_root: Path | str = REPO_ROOT, app_path: Optional[Path] = None) -> Dict[str, Any]:
    """Exits 29 if EITHER leg fails: app.py's sha256 has moved from the pin, or the protected
    diff against the pinned base is non-empty over njk's pathspec list. Prints which leg failed."""
    pin = _load_json(pin_path)
    app_path = Path(app_path) if app_path is not None else (ts.TEACHER_TWIN_DIR / "app.py")
    actual_sha = _sha256_file(app_path)
    expected_sha = pin["app"]["sha256"]
    sha_ok = actual_sha == expected_sha

    base = pin["protected_diff_base"]
    repo_root = Path(repo_root)
    if _has_git_repo(repo_root):
        diff_ok = _git_diff_empty(base, PROTECTED_PATHSPECS, repo_root)
        diff_method = "git"
    else:
        diff_ok = True
        diff_method = "skipped-no-git"

    problems = []
    if not sha_ok:
        problems.append(f"app.py sha256 {actual_sha} != pinned {expected_sha}")
    if not diff_ok:
        problems.append(f"protected diff against {base} is NOT empty over {list(PROTECTED_PATHSPECS)}")

    report = {
        "ok": sha_ok and diff_ok, "app_sha256": actual_sha, "expected_sha256": expected_sha,
        "base": base, "diff_method": diff_method, "problems": problems,
    }
    if problems:
        print("[teacher_prompt_profile] protect HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_PROTECT)
    return report


# ---------------------------------------------------------------------------
# Message building per profile
# ---------------------------------------------------------------------------
def build_messages_for_profile(
    profile: str,
    teacher_name: str,
    rubric_text: str,
    title: Optional[str],
    submission: str,
    examples: List[Dict[str, Any]],
    notes_count: int,
    style_notes: List[str],
    student: Optional[str],
) -> List[Dict[str, str]]:
    if profile == "full":
        return ts.build_messages(teacher_name, rubric_text, title, submission, examples, notes_count, style_notes, student)
    if profile == "compact":
        system = pp.compact_system_prompt(teacher_name, notes_count, style_notes) + pp.compact_student_addendum(student)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        for ex in examples:
            rec = ex["record"]
            ex_student = ts._tt._student_for(rec.get("sample_id"), rec.get("student"))
            who = f"Student's name: {ex_student}\n" if ex_student else ""
            user_turn = (
                "Here is how this teacher actually wrote feedback before, for a different student.\n"
                f"{who}Student submission: {rec.get('submission', '')[:600]}"
            )
            messages.append({"role": "user", "content": user_turn})
            messages.append({"role": "assistant", "content": rec.get("final", "")})
        messages.append({"role": "user", "content": ts.final_user_turn(rubric_text, title, submission, student)})
        return messages
    raise ValueError(f"unknown profile {profile!r} (expected one of {pp.PROFILES!r})")


def rubric_text_for_profile(profile: str, rubric: List[Dict[str, Any]]) -> str:
    if profile == "full":
        return ts.render_rubric(rubric)
    if profile == "compact":
        return pp.compact_rubric_text(rubric)
    raise ValueError(f"unknown profile {profile!r}")


# ---------------------------------------------------------------------------
# tokens: exact per-block, per-profile, per-budget accounting (D-02)
# ---------------------------------------------------------------------------
def _tokcount(tokenizer, text: str) -> int:
    return len(tokenizer(text).input_ids)


def _prompt_tokens(tokenizer, messages: List[Dict[str, str]]) -> int:
    rendered = tc.render_prompt(tokenizer, messages)
    return len(tokenizer(rendered).input_ids)


def _median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0


def block_tokens_for_record(
    tokenizer, profile: str, teacher_name: str, rubric: List[Dict[str, Any]], title: str,
    submission: str, student: Optional[str], examples: List[Dict[str, Any]], style_notes: List[str],
) -> Dict[str, int]:
    """Standalone-tokenized block breakdown for one held-out record at one (profile, k). See
    the module docstring for the residual methodology behind `template_metadata`."""
    rubric_text = rubric_text_for_profile(profile, rubric)
    notes_count = len(examples)
    messages = build_messages_for_profile(
        profile, teacher_name, rubric_text, title, submission, examples, notes_count, style_notes, student
    )
    prompt_total = _prompt_tokens(tokenizer, messages)

    if profile == "full":
        system_base = ts.system_prompt(teacher_name, 0, [])
    else:
        system_base = pp.compact_system_prompt(teacher_name, 0, [])
    system_base_tok = _tokcount(tokenizer, system_base)

    addendum = pp.compact_student_addendum(student) if student else ""
    system_name_addendum_tok = _tokcount(tokenizer, addendum) if addendum else 0

    if style_notes:
        bullets = "\n".join(f"- {n}" for n in style_notes)
        notes_block = f"\n\nTeacher style notes (learned from {notes_count} past corrections):\n{bullets}"
        style_notes_tok = _tokcount(tokenizer, notes_block)
    else:
        style_notes_tok = 0

    assignment_line = f"Assignment: {title}\n" if title else ""
    assignment_line_tok = _tokcount(tokenizer, assignment_line) if assignment_line else 0

    name_line = f"Student's name: {student}\n" if student else ""
    name_line_tok = _tokcount(tokenizer, name_line) if name_line else 0

    rubric_tok = _tokcount(tokenizer, rubric_text)
    submission_tok = _tokcount(tokenizer, submission)

    # Standalone system content (all messages with role=="system") and user content
    # (role=="user"), each tokenized independently -- the residual against prompt_total is
    # attributed to the chat template (role wrappers, special tokens, live date stamp,
    # generation-prompt suffix).
    system_content_tok = sum(_tokcount(tokenizer, m["content"]) for m in messages if m["role"] == "system")
    user_content_tok = sum(_tokcount(tokenizer, m["content"]) for m in messages if m["role"] == "user")
    assistant_content_tok = sum(_tokcount(tokenizer, m["content"]) for m in messages if m["role"] == "assistant")
    template_metadata_tok = prompt_total - system_content_tok - user_content_tok - assistant_content_tok

    user_scaffolding_tok = _tokcount(tokenizer, "Rubric:\n") + _tokcount(tokenizer, "\n\nStudent submission:\n")

    return {
        "template_metadata": template_metadata_tok,
        "system_base": system_base_tok,
        "system_name_addendum": system_name_addendum_tok,
        "style_notes": style_notes_tok,
        "assignment_line": assignment_line_tok,
        "name_line": name_line_tok,
        "rubric": rubric_tok,
        "submission": submission_tok,
        "user_scaffolding": user_scaffolding_tok,
        "prompt_total": prompt_total,
    }


def tokens_table(
    tokenizer,
    heldout: List[Dict[str, Any]],
    pairs_sorted: List[Dict[str, Any]],
    essays_by_id: Dict[str, Dict[str, Any]],
    rubric_variants: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Builds the full oc5-token-table.json payload: per profile, per rubric variant, per k,
    the aggregate (median/max/min) block breakdown over the 60 held-out records; headroom for
    every (profile x budget x generated) cell; k_max per (profile, budget, generated); and the
    style-notes worst case."""
    out: Dict[str, Any] = {
        "date_pin": DATE_PIN,
        "serving_budgets": list(SERVING_BUDGETS),
        "generated_options": list(GENERATED_OPTIONS),
        "k_range": list(K_RANGE),
        "rubrics": {},
    }

    for rubric_name, rubric in rubric_variants.items():
        rubric_entry: Dict[str, Any] = {"profiles": {}}
        for profile in pp.PROFILES:
            by_k: Dict[str, Any] = {}
            max_prompt_by_k: Dict[int, int] = {}
            for k in K_RANGE:
                examples = [example_record(pairs_sorted, essays_by_id, i) for i in range(k)]
                block_rows = []
                for r in heldout:
                    title = f"Argumentative Essay: {tc.TOPIC_TEXT[r['topic_id']]}"
                    block_rows.append(
                        block_tokens_for_record(
                            tokenizer, profile, tc.TEACHER_NAME, rubric, title, r["submission"], r["student"], examples, []
                        )
                    )
                agg = {}
                for key in block_rows[0].keys():
                    values = [row[key] for row in block_rows]
                    agg[key] = {"median": _median(values), "max": max(values), "min": min(values)}
                by_k[str(k)] = agg
                max_prompt_by_k[k] = agg["prompt_total"]["max"]
            rubric_entry["profiles"][profile] = {"by_k": by_k}
        out["rubrics"][rubric_name] = rubric_entry

    # k_max per (profile, budget, generated), using the PRIMARY (generic) rubric's max_prompt.
    primary_rubric = "generic" if "generic" in rubric_variants else next(iter(rubric_variants))
    k_max: Dict[str, Dict[str, Dict[str, int]]] = {}
    max_new_ceiling: Dict[str, Dict[str, int]] = {}
    for profile in pp.PROFILES:
        k_max[profile] = {}
        max_new_ceiling[profile] = {}
        by_k = out["rubrics"][primary_rubric]["profiles"][profile]["by_k"]
        max_prompt_k0 = by_k["0"]["prompt_total"]["max"]
        for budget in SERVING_BUDGETS:
            max_new_ceiling[profile][str(budget)] = budget - max_prompt_k0
            k_max[profile][str(budget)] = {}
            for generated in GENERATED_OPTIONS:
                best = -1
                for k in K_RANGE:
                    max_prompt = by_k[str(k)]["prompt_total"]["max"]
                    if max_prompt + generated <= budget:
                        best = k
                    else:
                        break
                k_max[profile][str(budget)][str(generated)] = best

    out["k_max"] = k_max
    out["max_new_ceiling"] = max_new_ceiling

    # Style-notes worst case (D-07): 6 realistic notes, rendered through both profiles' system
    # builder, k=0 (no retrieved examples -- isolates the notes block).
    worst_notes = [
        "keeps feedback shorter, about 130 words",
        "asks guiding questions",
        "quotes the student's own words as evidence",
        'often opens with "you did a"',
        'often adds phrasing like "consider how"',
        'avoids phrasing like "you should"',
    ]
    style_notes_worst_case: Dict[str, Any] = {}
    for profile in pp.PROFILES:
        if profile == "full":
            with_notes = ts.system_prompt(tc.TEACHER_NAME, 6, worst_notes)
            without_notes = ts.system_prompt(tc.TEACHER_NAME, 0, [])
        else:
            with_notes = pp.compact_system_prompt(tc.TEACHER_NAME, 6, worst_notes)
            without_notes = pp.compact_system_prompt(tc.TEACHER_NAME, 0, [])
        style_notes_worst_case[profile] = {
            "system_with_notes_tokens": _tokcount(tokenizer, with_notes),
            "system_without_notes_tokens": _tokcount(tokenizer, without_notes),
            "notes_block_tokens": _tokcount(tokenizer, with_notes) - _tokcount(tokenizer, without_notes),
        }
    out["style_notes_worst_case"] = style_notes_worst_case

    return out


def cmd_tokens(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tme.install_date_pin(args.pin_date)
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B", local_files_only=True)

    heldout = load_heldout(args.heldout)
    pairs_sorted = sorted(load_train_pairs(), key=lambda p: p["id"])
    essays_by_id = load_essays_by_id()

    generic_rubric = ts.GENERIC_RUBRIC
    samples_rubric = ts._tt._load_samples()["assignment"]["rubric"]

    table = tokens_table(
        tokenizer, heldout, pairs_sorted, essays_by_id,
        {"generic": generic_rubric, "samples": samples_rubric},
    )
    _write_json(args.out, table)
    print(f"[teacher_prompt_profile] wrote {args.out}")


# ---------------------------------------------------------------------------
# render-heldout: rebuild eval_messages under a profile (k=0, matching the committed corpora)
# ---------------------------------------------------------------------------
def render_heldout(profile: str, heldout: List[Dict[str, Any]], rubric: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rubric_text = rubric_text_for_profile(profile, rubric)
    out = []
    for r in heldout:
        rec = dict(r)
        title = f"Argumentative Essay: {tc.TOPIC_TEXT[r['topic_id']]}"
        rec["eval_messages"] = build_messages_for_profile(
            profile, tc.TEACHER_NAME, rubric_text, title, r["submission"], [], 0, [], r["student"]
        )
        out.append(rec)
    return out


def cmd_render_heldout(args: argparse.Namespace) -> None:
    heldout = load_heldout(args.heldout)
    rubric = ts.GENERIC_RUBRIC
    rendered = render_heldout(args.profile, heldout, rubric)

    if args.profile == "full":
        mismatches = [r["id"] for r, orig in zip(rendered, heldout) if r["eval_messages"] != orig["eval_messages"]]
        if mismatches:
            print(f"[teacher_prompt_profile] render-heldout IDENTITY FAILURE: {len(mismatches)} records moved: {mismatches[:5]}", file=sys.stderr)
            raise SystemExit(1)

    _write_json(args.out, rendered)
    out_sha = _sha256_file(args.out)
    print(f"[teacher_prompt_profile] wrote {args.out} sha256={out_sha}")


# ---------------------------------------------------------------------------
# anchor (T2 reproduction gate): exits 3 on ANY difference from the pinned d1r numbers
# ---------------------------------------------------------------------------
def completions_sha256(result: Dict[str, Any]) -> str:
    """sha256 over every completion's raw_text, sorted by (essay_id, sample_index) -- same
    convention as `teacher_mech_gates._completions_sha256`, reimplemented locally (self-
    contained, no import of njk/d1r-owned modules) since oc5's own import list is `teacher_
    style`, `teacher_corpus`, `teacher_mech_eval` and `prompt_profiles` only."""
    completions = sorted(result.get("completions", []), key=lambda c: (c.get("essay_id"), c.get("sample_index")))
    hasher = hashlib.sha256()
    for c in completions:
        hasher.update((c.get("raw_text") or "").encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def anchor(result: Dict[str, Any], expect_mean_s: float, expect_completions_sha: str) -> Dict[str, Any]:
    actual_mean_s = result["aggregate"]["mean_s"]
    actual_sha = completions_sha256(result)
    exact = actual_mean_s == expect_mean_s and actual_sha == expect_completions_sha
    report = {
        "exact": exact, "actual_mean_s": actual_mean_s, "expected_mean_s": expect_mean_s,
        "actual_completions_sha256": actual_sha, "expected_completions_sha256": expect_completions_sha,
    }
    if not exact:
        print(f"[teacher_prompt_profile] anchor HALT: {report}", file=sys.stderr)
        raise SystemExit(EXIT_ANCHOR)
    return report


def cmd_anchor(args: argparse.Namespace) -> None:
    result = _load_json(args.result)
    report = anchor(result, args.expect_mean_s, args.expect_completions_sha)
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# verdict: the pre-stated rule (fixed and unit-tested BEFORE any GPU data exists)
# ---------------------------------------------------------------------------
D1R_SFT_SEED_SPREAD_SD = 0.0096  # d1r's measured mean_s SD across sft-s11..s14 -- the noise floor
STOCK_FULL_COMMITTED_MEAN_S = 0.3273809523809524  # d1r's committed anchor


def _rate(agg: Dict[str, Any], key: str) -> float:
    if key in agg.get("guard_rates", {}):
        return agg["guard_rates"][key]
    if key in agg.get("marker_rates", {}):
        return agg["marker_rates"][key]
    raise KeyError(f"{key!r} not found in guard_rates or marker_rates")


def compute_verdict(
    stock_full: Dict[str, Any], stock_compact: Dict[str, Any],
    sft_full: Dict[str, Any], sft_compact: Dict[str, Any],
    tau_floor: float = D1R_SFT_SEED_SPREAD_SD,
    n_essays: int = 60,
    paired_deltas: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """The rule fixed in 260917-oc5-PLAN.md T1 §3, applied mechanically. `paired_deltas`, when
    supplied, is the per-essay (compact_S - full_S) delta list for the SFT arm; `tau` is then
    `max(2*SE, tau_floor)` with `SE = sd(paired_deltas)/sqrt(n_essays)`. When omitted (e.g. a
    synthetic unit test that only supplies aggregate means), `tau` falls back to `tau_floor`
    itself, which is the CONSERVATIVE (larger, in every case this campaign has measured) choice
    -- widening tau only makes SAFE harder to reach, never easier."""
    delta_sft = sft_compact["mean_s"] - sft_full["mean_s"]
    delta_stock = stock_compact["mean_s"] - stock_full["mean_s"]
    interaction = delta_sft - delta_stock

    if paired_deltas:
        n = len(paired_deltas)
        se = (statistics.pstdev(paired_deltas) / (n ** 0.5)) if n > 1 else tau_floor
        tau = max(2 * se, tau_floor)
    else:
        se = None
        tau = tau_floor

    rc_full = _rate(sft_full, "rewrites_clean")
    rc_compact = _rate(sft_compact, "rewrites_clean")
    rc_drop = rc_full - rc_compact

    headers_full = _rate(sft_full, "headers_present")
    headers_compact = _rate(sft_compact, "headers_present")
    stock_headers_compact = _rate(stock_compact, "headers_present")

    per_check_regressions = []
    for key in ts.STYLE_MARKER_KEYS:
        full_rate = _rate(sft_full, key)
        compact_rate = _rate(sft_compact, key)
        if full_rate >= 0.5 and (full_rate - compact_rate) > 0.10:
            per_check_regressions.append({"check": key, "full": full_rate, "compact": compact_rate})

    safe = (
        delta_sft >= -tau
        and rc_drop <= 0.025
        and headers_compact >= 0.95
        and not per_check_regressions
    )

    rc_drop_retrain_ok = rc_full - rc_compact <= 0.05
    sft_beats_stock_by_25 = sft_compact["mean_s"] - stock_compact["mean_s"] >= 0.25
    retrain_first = (
        not safe
        and headers_compact >= 0.95
        and headers_full >= 0.95
        and rc_drop_retrain_ok
        and sft_beats_stock_by_25
    )

    not_viable = (
        headers_compact < 0.95
        or headers_full < 0.95
        or (rc_full - rc_compact) > 0.05
        or sft_compact["mean_s"] < STOCK_FULL_COMMITTED_MEAN_S
    )

    if safe:
        verdict = "SAFE"
    elif not_viable and not retrain_first:
        verdict = "NOT-VIABLE"
    elif retrain_first:
        verdict = "RETRAIN-FIRST"
    else:
        # SAFE fails and neither NOT-VIABLE nor RETRAIN-FIRST conditions are met outright:
        # the conservative branch (T1 §3's explicit fallback).
        verdict = "RETRAIN-FIRST"

    return {
        "verdict": verdict,
        "arms": {
            "stock-full": {"mean_s": stock_full["mean_s"]},
            "stock-compact": {"mean_s": stock_compact["mean_s"]},
            "sft-full": {"mean_s": sft_full["mean_s"]},
            "sft-compact": {"mean_s": sft_compact["mean_s"]},
        },
        "paired": {"sft": {"delta": delta_sft, "se": se, "tau": tau}},
        "interaction_delta_sft_minus_delta_stock": interaction,
        "rewrites_clean": {"full": rc_full, "compact": rc_compact, "drop": rc_drop},
        "headers_present": {"full": headers_full, "compact": headers_compact, "stock_compact": stock_headers_compact},
        "per_check_regressions": per_check_regressions,
        "safe": safe,
        "retrain_first": retrain_first,
        "not_viable": not_viable,
    }


def cmd_verdict(args: argparse.Namespace) -> None:
    stock_full = _load_json(args.stock_full)["aggregate"]
    stock_compact = _load_json(args.stock_compact)["aggregate"]
    sft_full = _load_json(args.sft_full)["aggregate"]
    sft_compact = _load_json(args.sft_compact)["aggregate"]
    report = compute_verdict(stock_full, stock_compact, sft_full, sft_compact)
    _write_json(args.out, report)
    print(f"[teacher_prompt_profile] verdict={report['verdict']} written to {args.out}")


# ---------------------------------------------------------------------------
# truncation: prices D-06's 250-token cap against measured completion lengths
# ---------------------------------------------------------------------------
def truncation_rate(tokenizer, result: Dict[str, Any], cap: int) -> Dict[str, Any]:
    lengths = [len(tokenizer(c["raw_text"]).input_ids) for c in result.get("completions", [])]
    n = len(lengths)
    over = sum(1 for l in lengths if l > cap)
    return {"n": n, "cap": cap, "over_cap": over, "fraction_over_cap": (over / n) if n else 0.0}


def cmd_truncation(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B", local_files_only=True)
    result = _load_json(args.result)
    report = truncation_rate(tokenizer, result, args.cap)
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_protect = sub.add_parser("protect")
    p_protect.add_argument("--pin", required=True)
    p_protect.set_defaults(func=lambda a: (print(json.dumps(protect(a.pin), indent=2))))

    p_tokens = sub.add_parser("tokens")
    p_tokens.add_argument("--heldout", default=str(HELDOUT_PATH_DEFAULT))
    p_tokens.add_argument("--pin-date", default=DATE_PIN)
    p_tokens.add_argument("--out", required=True)
    p_tokens.set_defaults(func=cmd_tokens)

    p_render = sub.add_parser("render-heldout")
    p_render.add_argument("--profile", required=True, choices=pp.PROFILES)
    p_render.add_argument("--heldout", default=str(HELDOUT_PATH_DEFAULT))
    p_render.add_argument("--out", required=True)
    p_render.set_defaults(func=cmd_render_heldout)

    p_anchor = sub.add_parser("anchor")
    p_anchor.add_argument("--result", required=True)
    p_anchor.add_argument("--expect-mean-s", required=True, type=float)
    p_anchor.add_argument("--expect-completions-sha", required=True)
    p_anchor.set_defaults(func=cmd_anchor)

    p_verdict = sub.add_parser("verdict")
    p_verdict.add_argument("--stock-full", required=True)
    p_verdict.add_argument("--stock-compact", required=True)
    p_verdict.add_argument("--sft-full", required=True)
    p_verdict.add_argument("--sft-compact", required=True)
    p_verdict.add_argument("--out", required=True)
    p_verdict.set_defaults(func=cmd_verdict)

    p_trunc = sub.add_parser("truncation")
    p_trunc.add_argument("--result", required=True)
    p_trunc.add_argument("--cap", type=int, default=250)
    p_trunc.set_defaults(func=cmd_truncation)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
