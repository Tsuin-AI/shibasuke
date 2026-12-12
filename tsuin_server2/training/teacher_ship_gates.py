"""260920-twn: the promotion gate. It REFUSES by default, and that is the design.

A trained adapter is served only when it measurably beats the incumbent on held-out corrections
WITHOUT breaking the misquote guard. Training success is not evidence; a measured, paired,
guard-clear improvement is.

The three things this module refuses to fudge:

* **>= 4 paired draws per arm, always** (D-04). Below 4 the 4v4 exact-permutation floor (0.0286)
  is unreachable, so a "promotion" would rest on the effect-size leg alone; and below 2 draws per
  cell `sigma_c` is not estimable and `band_c` silently sits on its proportion floor -- the
  260919-cfq-GUARD-NOTE failure mode. `m < 4` EXITS (53); it never degrades.

* **The band is recomputed at the REALISED k and N, every time** (D-05). cfq's 0.0165 was at
  N=960 over 8 draws. At the production scale (16 held-out essays x 2 samples = 32 completions
  per draw, 4 draws, N=128) it is roughly 0.04. That is correct, and it is reported beside the
  verdict: a small held-out set buys a permissive guard, and the gate must not pretend otherwise.

* **A first promotion must beat retrieval too** (D-06). Below the floor the product answer is
  retrieval at k=1 (260920-ess), so promoting an adapter that loses to it would be a product
  regression. Once an adapter is active, later candidates are scored against that incumbent only.

Every statistic comes from the campaigns' own functions -- `rlvr_lesion_stats.exact_permutation_p`,
`teacher_cfq_gates.se_pair_paired_k` / `band_call`, `teacher_mech_gates.sigma_c_d1r` /
`band_c` / `misquote_guard` -- and the state machine mirrors `teacher_cfq_gates.evaluate_arm`.
No completed campaign's module is edited (D-09).

Subcommands: draw, bridge, promote, activate. All reports go through ONE serializer (indent 2,
ensure_ascii False, trailing newline -- rk8 anomaly 1) and all support `--check`.
Exits: 22 instrument, 53 too-few-draws, 54 not-promoted, 55 no-triad-record, 56 --check mismatch.

07-06 (D-04): `activate` ALSO requires a passing (or validly overridden) `teacher_triad_gates`
record via `--triad-record` -- this thinking-leg-only verdict recomputation was never the whole
promotion decision on its own, and the two checks are independent: a passing triad record does
not skip the pre-existing `_recompute_verdict` check below (exit 54 can still fire), and a
failing triad record short-circuits BEFORE that check ever runs (exit 55).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_ship_corpus as tsc  # noqa: E402
import teacher_style as ts  # noqa: E402  (read-only)
import teacher_style_eval as tse  # noqa: E402  (read-only)
import teacher_corpus as tc  # noqa: E402  (read-only)
import teacher_cfq_gates as tcg  # noqa: E402  (read-only)
import teacher_mech_gates as tmg  # noqa: E402  (read-only)
import teacher_mech_eval as tme  # noqa: E402  (read-only -- the campaigns' OWN eval entry point)
from rlvr_lesion_stats import exact_permutation_p  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_INSTRUMENT = 22
EXIT_TOO_FEW_DRAWS = 53
EXIT_NOT_PROMOTED = 54
EXIT_NO_TRIAD = 55
EXIT_CHECK = 56

CAMPAIGN = "260920-twn"

D08_HONEST_LIMIT = (
    "These draws are EVAL seeds, not training seeds: they answer 'is THIS adapter better than "
    "THAT one on held-out', which is the promotion question, but they do NOT estimate the "
    "recipe's expected effect. 260919-cfq did that, with 8 independent training seeds."
)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _write(path: Path | str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_dumps(data), encoding="utf-8")


def report_or_check(out: Path | str, report: Dict[str, Any], check: bool, label: str) -> int:
    out = Path(out)
    if check:
        if not out.is_file():
            _log(f"[teacher_ship_gates] {label} --check MISMATCH (exit {EXIT_CHECK}): "
                 f"{out} is missing")
            return EXIT_CHECK
        if out.read_text(encoding="utf-8") != _dumps(report):
            _log(f"[teacher_ship_gates] {label} --check MISMATCH (exit {EXIT_CHECK}): {out}")
            return EXIT_CHECK
        print(f"{label} --check OK: {out}")
        return 0
    _write(out, report)
    print(f"wrote {out}")
    return 0


# ---------------------------------------------------------------------------
# scoring: the campaigns' scorer, the teacher's roster, the campaigns' sha
# ---------------------------------------------------------------------------
def canonical_completions_sha256(scored: Sequence[Dict[str, Any]]) -> str:
    """The campaigns' OWN convention, not a local one: `teacher_mech_gates._completions_sha256`
    -- sha256 over each completion's `raw_text`, CONCATENATED WITH NO SEPARATOR, sorted by
    `(essay_id, sample_index)`.

    260920-twn's first live bridge draw HALTED partly because this module had invented its own
    convention (`sha256("\\n\\x00\\n".join(raw_text))` in insertion order). That sha could never
    have equalled njk's committed `37648a82...` no matter how exactly the generation matched,
    because njk's was produced by the function above. A bridge that cannot pass even on
    identical text is not an instrument assertion; it is a broken comparator. Delegating (never
    reimplementing) is what makes "the same sha as njk" a checkable claim.
    """
    return tmg._completions_sha256({"completions": list(scored)})


def scored_completions(records: Sequence[Dict[str, Any]], raw_completions: Sequence[str],
                       roster: Sequence[str], k_samples: int = 2,
                       tokenizer=None) -> List[Dict[str, Any]]:
    """`teacher_style_eval.score_config_completions` hardcodes jo2's FULL_ROSTER, which would
    make `name_leak_clean` meaningless for a real class. So the production scorer calls
    `normalize_and_score` directly with the TEACHER's own roster (D-09b). Everything else --
    the field names, the cap rule, the ordering -- matches the campaigns' own scorer."""
    scored: List[Dict[str, Any]] = []
    idx = 0
    for record in records:
        for sample_i in range(k_samples):
            raw = raw_completions[idx]
            idx += 1
            s = tse.normalize_and_score(raw, record, list(roster))
            # 260922-qdr DEF-1: this compared a WORD count against a TOKEN budget and read
            # False on every completion ever produced. It now counts TOKENS with the
            # generator's own tokenizer, and is None -- explicitly unavailable -- without one.
            cap_hit = tse.cap_hit_from_tokens(raw, tokenizer)
            scored.append({
                "essay_id": record["id"], "topic_id": record.get("topic_id", record["id"]),
                "sample_index": sample_i, "raw_text": raw, **s,
                "words": s["markers"]["word_count"], "cap_hit": cap_hit,
                "completion_tokens": tse.count_generated_tokens(raw, tokenizer),
            })
    return scored


def score_arm(records: Sequence[Dict[str, Any]], raw_completions: Sequence[str],
              roster: Sequence[str], k_samples: int = 2, tokenizer=None) -> Dict[str, Any]:
    """The aggregate for one arm, scored against the TEACHER's roster and hashed with the
    campaigns' canonical completions sha."""
    scored = scored_completions(records, raw_completions, roster, k_samples, tokenizer=tokenizer)
    agg = tse.aggregate_completions(records, scored)
    agg["completions_sha256"] = canonical_completions_sha256(scored)
    return agg


# ---------------------------------------------------------------------------
# draw: score one arm on the production held-out, THROUGH the campaigns' harness
# ---------------------------------------------------------------------------
def harness_config(arm: str, eval_seed: int) -> Dict[str, Any]:
    """The `teacher_style_eval` config dict for one un-lesioned arm: no `scale`, no `layers`,
    no `posctrl`, so `apply_lesion` returns None and `messages_for_config` takes the
    `record["eval_messages"]` branch -- byte-for-byte njk's and cfq's INTACT/stock shape."""
    return {"name": f"twn-{arm}-seed{eval_seed}", "eval_seed": eval_seed}


def _heldout_for_harness(arm: str, heldout: Sequence[Dict[str, Any]], heldout_path: str,
                         corrections: Sequence[Dict[str, Any]], teacher: Optional[str],
                         work_dir: Path) -> str:
    """Stock / candidate / incumbent are handed njk's OWN heldout FILE unchanged, so the
    result's `heldout_sha256` is comparable to njk's without any re-derivation.

    The `retrieval` arm is the one arm that is deliberately NOT the campaigns' prompt: it is
    the app's own k=1 few-shot render (260920-ess). It still goes through the identical
    generation path -- same batch composition, same seed order, same padding -- by substituting
    `eval_messages` on a COPY of the records and pointing the harness at that copy. The prompt
    differs because it is meant to; nothing else does."""
    if arm != "retrieval":
        return str(heldout_path)
    swapped = []
    for rec in heldout:
        copy = dict(rec)
        copy["eval_messages"] = _retrieval_messages(rec, corrections, teacher)
        swapped.append(copy)
    out = work_dir / "heldout-retrieval.json"
    out.write_text(json.dumps(swapped, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(out)


def run_via_campaign_harness(arm: str, heldout: Sequence[Dict[str, Any]], heldout_path: str,
                             adapter: Optional[str], recipe: Dict[str, Any], eval_seed: int,
                             corrections: Sequence[Dict[str, Any]] = (),
                             teacher: Optional[str] = None) -> Dict[str, Any]:
    """Generate by CALLING the campaigns' own entry point --
    `teacher_mech_eval.main(["--pin-date", ..., "model-configs", ...])` -- exactly as 260917-njk
    and 260919-cfq invoked it, date pin, render counters and all.

    This replaces a parallel re-implementation that had silently drifted from it. The live
    260920-twn bridge draw scored 0.325 where cfq's committed `cal-stock-seed101` scored
    0.3273809523809524 on the same box, same interpreter, same seed and a render this module
    reproduces token-for-token (986 median / 1054 max). The re-implementation differed from
    `teacher_style_eval.run_config` in at least three ways that all touch generation:

      * **batch size**: `run_config` passes `batch_size=min(16, len(prompts))`; the local loop
        took `teacher_corpus.generate_drafts_hf`'s default of 8. Under LEFT padding the batch
        composition sets each batch's pad width AND the order in which the sampler consumes the
        RNG, so 15 batches of 8 cannot produce 8 batches of 16's text.
      * **`set_seed` placement**: the local loop seeded BEFORE the tokenizer and model load;
        `run_config` seeds immediately before `render_prompts` + `generate_drafts_hf`.
      * **model load**: the local loop used `local_pipeline._load_base_model`, the SFT/DPO
        loader; the harness uses `from_pretrained(..., low_cpu_mem_usage=True,
        device_map={"": "cuda"})`.

    The bridge asserts "this eval path IS njk's instrument". That can only be true if it IS the
    same code path, so now it is one.
    """
    if adapter and arm in ("stock", "retrieval"):
        raise SystemExit(_instrument_halt(
            f"arm {arm!r} must not carry an adapter -- it is the un-adapted comparator"))

    config = harness_config(arm, eval_seed)
    with tempfile.TemporaryDirectory(prefix="twn-draw-") as tmp:
        work = Path(tmp)
        configs_path = work / "configs.json"
        configs_path.write_text(json.dumps([config], indent=2), encoding="utf-8")
        hp = _heldout_for_harness(arm, heldout, heldout_path, corrections, teacher, work)
        out_dir = work / "out"
        argv = [
            "--pin-date", recipe["date_pin"]["pinned_date"],
            "model-configs",
            "--configs", str(configs_path),
            "--heldout", hp,
            "--model", recipe["model"]["base_model"],
            "--out-dir", str(out_dir),
        ]
        if adapter:
            argv += ["--adapter", str(adapter)]
        rc = tme.main(argv)
        if rc:
            raise SystemExit(rc)
        return json.loads((out_dir / f"{config['name']}.json").read_text(encoding="utf-8"))


def _instrument_halt(msg: str) -> int:
    _log(f"[teacher_ship_gates] INSTRUMENT HALT (exit {EXIT_INSTRUMENT}): {msg}")
    return EXIT_INSTRUMENT


def load_tokenizer(model_name: str):
    """Module-level so the GPU-free tests can substitute it; the real one is the campaigns'
    own `AutoTokenizer.from_pretrained(recipe.model.base_model)`."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def measure_prompt_tokens(tokenizer, records: Sequence[Dict[str, Any]],
                          k_samples: int) -> List[int]:
    """`render_prompts`'s own shape: ONE render per record, replicated k times -- so the median
    is over the same 120 prompts the harness actually generated from, not over 60."""
    lens: List[int] = []
    for rec in records:
        n = len(tokenizer(tc.render_prompt(tokenizer, rec["eval_messages"]))["input_ids"])
        lens.extend([n] * k_samples)
    return sorted(lens)


def cmd_draw(args: argparse.Namespace) -> int:
    """One scored draw for one arm. Needs a GPU; every other subcommand here is GPU-free."""
    if args.k_samples != tse.K_SAMPLES:
        return _instrument_halt(
            f"--k-samples {args.k_samples} != teacher_style_eval.K_SAMPLES "
            f"{tse.K_SAMPLES}; the campaigns' harness is fixed at {tse.K_SAMPLES} and this "
            f"draw must BE that harness, so a different k is refused rather than faked")

    heldout = tse.load_heldout(args.heldout)
    corrections = tsc.read_corrections(args.corrections) if args.corrections else []
    roster = tsc.roster(corrections) if corrections else tc.FULL_ROSTER
    recipe = tsc.load_recipe(args.recipe)

    result = run_via_campaign_harness(
        args.arm, heldout, args.heldout, args.adapter, recipe, args.eval_seed,
        corrections, args.teacher)

    # Re-score the harness's OWN raw completions against the teacher's roster (D-09b). The
    # text is the harness's; only the roster the guards are measured against is ours. The
    # records are always the ORIGINAL held-out ones -- the retrieval arm substitutes only
    # `eval_messages`, never the submission or student the guards are measured against, and
    # `run_config` emits completions in `render_prompts`' essay-major order over the same
    # id-sorted records.
    records = heldout
    raw = [c["raw_text"] for c in result["completions"]]
    # ONE tokenizer, used both for the prompt-length measurement and for `cap_hit`: the
    # truncation test must count in the SAME tokens the generation was budgeted in.
    tokenizer = load_tokenizer(recipe["model"]["base_model"])
    scored = scored_completions(records, raw, roster, args.k_samples, tokenizer=tokenizer)
    agg = tse.aggregate_completions(records, scored)
    agg["completions_sha256"] = canonical_completions_sha256(scored)

    tok_lens = measure_prompt_tokens(tokenizer, records, args.k_samples)

    budget = recipe["serving_budget"]
    draw = {
        "campaign": CAMPAIGN, "arm": args.arm, "eval_seed": args.eval_seed,
        "n": agg["n"], "mean_s": agg["mean_s"],
        "guard_rates": agg["guard_rates"], "marker_rates": agg["marker_rates"],
        "adapter": args.adapter, "roster": list(roster),
        "adapter_sha256": (tsc._sha256_file(Path(args.adapter) / "adapter_model.safetensors")
                           if args.adapter else None),
        "completions_sha256": agg["completions_sha256"],
        "prompt_tokens": {"median": tok_lens[len(tok_lens) // 2], "max": tok_lens[-1]},
        "serving_verdict": {
            "L4": "PASS" if tok_lens[-1] + 350 <= 2048 else "FAIL",
            "T4": "PASS" if tok_lens[-1] + 350 <= 1024 else "FAIL",
            "measured_k0_total_max": budget["k0_total_max"],
        },
        # --- everything below exists so the NEXT bridge failure costs 0 GPU-h to diagnose ---
        "eval_path": {
            "entry_point": "teacher_mech_eval.main(['--pin-date', ..., 'model-configs', ...])",
            "harness_config": harness_config(args.arm, args.eval_seed),
            "k_samples": args.k_samples,
            "batch_size": "teacher_style_eval.run_config's min(16, len(prompts))",
            "scored_against_roster": "teacher" if corrections else "teacher_corpus.FULL_ROSTER",
            "completions_sha256_convention": "teacher_mech_gates._completions_sha256",
        },
        "config": result.get("config"),
        "date_pin": result.get("date_pin"),
        "heldout_sha256": result.get("heldout_sha256"),
        "harness_aggregate": result.get("aggregate"),
        "completions": scored,
        "aggregate": agg,
    }
    return report_or_check(args.out, draw, args.check, f"draw({args.arm})")


def _retrieval_messages(record, corrections, teacher_name) -> List[Dict[str, str]]:
    tt = ts._tt
    topk = tt._retrieve_topk(record["submission"], corrections, 1)
    examples = [{"record": rec, "similarity": round(sim, 3)} for sim, rec in topk]
    notes = tt._scrub_notes(tt._style_notes(corrections), corrections)
    rubric = tt._render_rubric_text()
    title = tt._load_samples()["assignment"]["title"]
    return ts.build_messages(teacher_name or tt._load_samples()["teacher"]["name"], rubric, title,
                             record["submission"], examples, len(corrections), notes,
                             record.get("student"))


# ---------------------------------------------------------------------------
# bridge: the instrument assertion
# ---------------------------------------------------------------------------
def bridge_expected(cfq_prereg: Path | str = None) -> Dict[str, Any]:
    """njk's committed STOCK value, read (never retyped) through cfq's prereg."""
    cfq = json.loads(Path(cfq_prereg or tsc.CFQ_PREREG_DEFAULT).read_text(encoding="utf-8"))
    return cfq["cal_stock_expected"]


def bridge_report(draw: Dict[str, Any], completions_sha256: str,
                  expected: Dict[str, Any]) -> Dict[str, Any]:
    """PASS-EXACT or HALT 22. This proves the production eval path IS njk's instrument; it only
    reproduces when the corpus is jo2-derived, which is exactly the live-verification case. If
    it is not exact, no number below it means anything."""
    ok_s = draw.get("mean_s") == expected["mean_s"]
    ok_sha = completions_sha256 == expected["completions_sha256"]
    state = "PASS-EXACT" if (ok_s and ok_sha) else "FAIL"
    return {
        "campaign": CAMPAIGN, "gate": "BRIDGE", "state": state,
        "exit": 0 if state == "PASS-EXACT" else EXIT_INSTRUMENT,
        "expected": expected,
        "realised": {"mean_s": draw.get("mean_s"), "completions_sha256": completions_sha256},
        "mean_s_exact": ok_s, "completions_sha256_exact": ok_sha,
        "why": ("the production eval path must be the SAME instrument njk and cfq used; a "
                "non-exact bridge invalidates every number downstream of it"),
    }


def cmd_bridge(args: argparse.Namespace) -> int:
    draw = json.loads(Path(args.draw).read_text(encoding="utf-8"))
    expected = bridge_expected(args.cfq_prereg)
    report = bridge_report(draw, draw.get("completions_sha256", ""), expected)
    rc = report_or_check(args.out, report, args.check, "bridge")
    if rc:
        return rc
    if report["state"] != "PASS-EXACT":
        _log(f"[teacher_ship_gates] BRIDGE HALT (exit {EXIT_INSTRUMENT}): {report['realised']} "
             f"!= {expected}")
        return EXIT_INSTRUMENT
    return 0


# ---------------------------------------------------------------------------
# promote: the decision
# ---------------------------------------------------------------------------
def _cell(draw: Dict[str, Any]) -> Dict[str, Any]:
    rc = (draw.get("guard_rates") or {}).get("rewrites_clean")
    if rc is None or "n" not in draw or "mean_s" not in draw:
        _log(f"[teacher_ship_gates] INSTRUMENT HALT (exit {EXIT_INSTRUMENT}): draw "
             f"{draw.get('arm')}/{draw.get('eval_seed')} has no measured "
             f"guard_rates.rewrites_clean / n / mean_s -- the guard is never defaulted")
        raise SystemExit(EXIT_INSTRUMENT)
    return {"s": float(draw["mean_s"]), "rc": float(rc), "n": int(draw["n"]),
            "seed": draw.get("eval_seed")}


def band_call_k(h: Sequence[Dict[str, Any]], l: Sequence[Dict[str, Any]], sigma_c: float,
                k_override: Optional[int] = None) -> Dict[str, Any]:
    """`teacher_cfq_gates.band_call` when `k_override` is None -- the realised draw count. The
    override exists ONLY so a test can pin that scoring the same draws at the wrong k produces a
    different band, i.e. so D-05 is a checked property rather than a comment."""
    if k_override is None:
        return tcg.band_call(h, l, sigma_c)
    rc_h, rc_l = tcg.pooled_rc(h), tcg.pooled_rc(l)
    n_h, n_l = sum(int(d["n"]) for d in h), sum(int(d["n"]) for d in l)
    return {"rc_H": rc_h, "N_H": n_h, "k_H": k_override, "rc_L": rc_l, "N_L": n_l,
            "k_L": k_override,
            "call": "band_c(rc_H, N_H, k_H, rc_L, N_L, k_L, sigma_c) [k FORCED]",
            "band": tmg.band_c(rc_h, n_h, k_override, rc_l, n_l, k_override, sigma_c),
            "k_override": k_override}


def evaluate_pair(label: str, candidate: Sequence[Dict[str, Any]],
                  comparator: Sequence[Dict[str, Any]], recipe: Dict[str, Any],
                  band_k_override: Optional[int] = None) -> Dict[str, Any]:
    """Mirrors `teacher_cfq_gates.evaluate_arm`'s state machine, with the candidate in the role
    of the arm. PROMOTE requires BOTH legs AND a clear guard; TRADES is S-better with a broken
    guard and never ships (cfq's own rule, verbatim: "DEGRADES or TRADES -> that arm never
    ships")."""
    p_thr = recipe["noise_floors"]["p_threshold"]
    C, K = [d["s"] for d in candidate], [d["s"] for d in comparator]
    deltas = [c - k for c, k in zip(C, K)]
    cand_higher = tcg.fmean(C) > tcg.fmean(K)
    H_d, L_d = (candidate, comparator) if cand_higher else (comparator, candidate)
    H, L = [d["s"] for d in H_d], [d["s"] for d in L_d]

    p = exact_permutation_p(H, L)
    d_hl = tcg.fmean([h - l for h, l in zip(H, L)])
    se = tcg.se_pair_paired_k(deltas)
    p_leg, d_leg = p <= p_thr, d_hl >= 2 * se
    legs = p_leg and d_leg

    rc_lists = [[d["rc"] for d in candidate], [d["rc"] for d in comparator]]
    all_rc = [r for lst in rc_lists for r in lst]
    pbar = math.fsum(d["rc"] * d["n"] for d in list(candidate) + list(comparator)) / math.fsum(
        d["n"] for d in list(candidate) + list(comparator)) if all_rc else 0.0
    sigma_c = tmg.sigma_c_d1r(rc_lists, pbar)
    band = band_call_k(H_d, L_d, sigma_c, band_k_override)
    guard_clear = tmg.misquote_guard(band["rc_H"], band["rc_L"], band["band"])

    if cand_higher and legs:
        state = "PROMOTE" if guard_clear else "TRADES"
        sub: List[str] = []
    elif (not cand_higher) and legs:
        state, sub = "DEGRADES", []
    else:
        state = "NULL"
        sub = ([] if d_leg else ["BELOW-BAR"]) + ([] if p_leg else ["NOT-SEPARATED"])

    return {
        "comparator": label, "k": len(C), "state": state, "sub_labels": sub,
        "H": "candidate" if cand_higher else label,
        "pooled": {"p_two_sided": p, "p_threshold": p_thr, "p_leg": p_leg,
                   "permutation_floor": recipe["noise_floors"]["permutation_floor_4v4_two_sided"],
                   "d_H_minus_L": d_hl, "se_pair_paired_k": se, "two_se": 2 * se,
                   "d_leg": d_leg, "s_better_pooled": legs},
        "means": {"candidate": tcg.fmean(C), "comparator": tcg.fmean(K)},
        "paired_deltas": deltas,
        "per_draw": {
            "eval_seeds": [d["seed"] for d in candidate],
            "candidate_s": C, "comparator_s": K,
            "candidate_rewrites_clean": [d["rc"] for d in candidate],
            "comparator_rewrites_clean": [d["rc"] for d in comparator],
            "candidate_n": [d["n"] for d in candidate], "comparator_n": [d["n"] for d in comparator],
        },
        "guard": {"band_call": band, "sigma_c": sigma_c, "pbar": pbar,
                  "guard_clear": guard_clear, "rule": "CLEAR iff rc_H - rc_L >= -band"},
    }


def _require_draws(name: str, draws, needed: int) -> List[Dict[str, Any]]:
    if not draws or len(draws) < needed:
        _log(f"[teacher_ship_gates] TOO-FEW-DRAWS HALT (exit {EXIT_TOO_FEW_DRAWS}): arm "
             f"{name!r} has {0 if not draws else len(draws)} draws, needs {needed}. Below "
             f"{needed} the 4v4 exact-permutation floor (0.0286) cannot be reached, so a "
             f"'promotion' would rest on the effect-size leg alone; and below 2 draws per cell "
             f"sigma_c is not estimable and the band silently sits on its proportion floor "
             f"(260919-cfq-GUARD-NOTE.md). This never degrades -- it exits.")
        raise SystemExit(EXIT_TOO_FEW_DRAWS)
    return sorted(draws, key=lambda d: d["eval_seed"])


def promote(candidate, incumbent, retrieval, recipe, active_adapter=None,
            corpus_report=None, band_k_override=None) -> Dict[str, Any]:
    needed = int(recipe["ship"]["draws_per_arm"])

    required = ["incumbent"] if active_adapter else ["incumbent", "retrieval"]
    if "retrieval" in required and not retrieval:
        _log(f"[teacher_ship_gates] TOO-FEW-DRAWS HALT (exit {EXIT_TOO_FEW_DRAWS}): there is no "
             f"active adapter, so this is a FIRST promotion and the candidate must clear its "
             f"legs against RETRIEVAL (k=1) as well as the stock incumbent -- below the floor "
             f"retrieval IS the product (260920-ess). No retrieval draws were supplied.")
        raise SystemExit(EXIT_TOO_FEW_DRAWS)

    cand = _require_draws("candidate", candidate, needed)
    arms: Dict[str, List[Dict[str, Any]]] = {"incumbent": _require_draws("incumbent", incumbent, needed)}
    if "retrieval" in required:
        arms["retrieval"] = _require_draws("retrieval", retrieval, needed)
    elif retrieval:
        arms["retrieval"] = _require_draws("retrieval", retrieval, needed)

    cand_cells = [_cell(d) for d in cand]
    cand_seeds = [c["seed"] for c in cand_cells]
    pairs: Dict[str, Any] = {}
    for name, draws in arms.items():
        cells = [_cell(d) for d in draws]
        if [c["seed"] for c in cells] != cand_seeds:
            _log(f"[teacher_ship_gates] TOO-FEW-DRAWS HALT (exit {EXIT_TOO_FEW_DRAWS}): arm "
                 f"{name!r} eval seeds {[c['seed'] for c in cells]} != the candidate's "
                 f"{cand_seeds}. The comparison is PAIRED; unpaired draws are not a statistic.")
            raise SystemExit(EXIT_TOO_FEW_DRAWS)
        pairs[name] = evaluate_pair(name, cand_cells, cells, recipe, band_k_override)

    states = [pairs[name]["state"] for name in required]
    if all(s == "PROMOTE" for s in states):
        verdict = "PROMOTE"
    elif "TRADES" in states:
        verdict = "TRADES"
    elif "DEGRADES" in states:
        verdict = "DEGRADES"
    else:
        verdict = "NULL"

    bands = [pairs[n]["guard"]["band_call"]["band"] for n in pairs]
    honest = [
        D08_HONEST_LIMIT,
        (f"The misquote band is recomputed at the REALISED draw count and N: "
         f"{sorted(set(bands))} here, against 260919-cfq's 0.0165 at N=960 over 8 draws. A "
         f"small held-out set buys a PERMISSIVE guard; this gate does not pretend otherwise."),
        ("A candidate-vs-stock comparison is a positive control (cfq X64 0.9198 vs njk stock "
         "0.3274) and is expected to declare; it is not new evidence for the recipe."),
        ("NULL means keep the incumbent. TRADES and DEGRADES never ship, quoting cfq's own "
         "rule: 'DEGRADES or TRADES -> that arm never ships.'"),
    ]

    return {
        "campaign": CAMPAIGN, "gate": "PROMOTE",
        "verdict": verdict, "promote": verdict == "PROMOTE",
        "required_pairs": required, "draws_per_arm": needed,
        "active_adapter": active_adapter,
        "candidate": {"adapter": cand[0].get("adapter"),
                      "adapter_sha256": cand[0].get("adapter_sha256"),
                      "eval_seeds": cand_seeds,
                      "mean_s": tcg.fmean([c["s"] for c in cand_cells])},
        "pairs": pairs,
        "licensed": (corpus_report or {}).get("licensed"),
        "corpus": {k: (corpus_report or {}).get(k) for k in ("n_train", "n_heldout", "licensed")},
        "band_k_override": band_k_override,
        "honest_limits": honest,
        "recipe_ship": recipe["ship"],
    }


def _load_draws(paths) -> Optional[List[Dict[str, Any]]]:
    if not paths:
        return None
    out = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        out.extend(json.loads(f.read_text(encoding="utf-8")) for f in files)
    return out


def cmd_promote(args: argparse.Namespace) -> int:
    recipe = tsc.load_recipe(args.recipe)
    tsc.assert_recipe_pin(recipe, args.cfq_prereg)
    corpus = json.loads(Path(args.corpus_report).read_text(encoding="utf-8")) \
        if args.corpus_report else None
    report = promote(
        candidate=_load_draws(args.candidate), incumbent=_load_draws(args.incumbent),
        retrieval=_load_draws(args.retrieval), recipe=recipe,
        active_adapter=args.active_adapter, corpus_report=corpus,
        band_k_override=args.band_k_override)
    rc = report_or_check(args.out, report, args.check, "promote")
    if rc:
        return rc
    print(f"[teacher_ship_gates] verdict = {report['verdict']}")
    return 0


# ---------------------------------------------------------------------------
# activate
# ---------------------------------------------------------------------------
def _recompute_verdict(report: Dict[str, Any]) -> str:
    """T-twn-06: re-derive the verdict from the report's OWN per-pair states, so hand-editing
    the top-level `verdict` string is not enough to activate a losing adapter."""
    states = [report["pairs"][name]["state"] for name in report["required_pairs"]]
    if all(s == "PROMOTE" for s in states):
        return "PROMOTE"
    if "TRADES" in states:
        return "TRADES"
    if "DEGRADES" in states:
        return "DEGRADES"
    return "NULL"


def _next_version(adapters_dir: Path) -> str:
    existing = [int(p.name[1:]) for p in adapters_dir.glob("v*")
                if p.is_dir() and p.name[1:].isdigit()]
    return f"v{max(existing) + 1 if existing else 1}"


def cmd_activate(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    adapters_dir = data_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    promotions = data_dir / "promotions.jsonl"

    # D-04: the triad gate runs FIRST, before the thinking-leg-only recompute
    # below -- the two checks are independent and BOTH must pass. Lazy import:
    # teacher_triad_gates imports this module (inside run_thinking_leg), so a
    # top-level import here would be a cycle.
    import teacher_triad_gates as ttg  # noqa: PLC0415,E402

    triad_allowed, triad_verdict, triad_blocking_legs, triad_detail = ttg.require_triad_pass(
        args.triad_record)
    triad_record_sha256 = None
    try:
        triad_doc = json.loads(Path(args.triad_record).read_text(encoding="utf-8"))
        triad_record_sha256 = triad_doc.get("record_sha256") if isinstance(triad_doc, dict) else None
    except (OSError, ValueError):
        pass

    recomputed = _recompute_verdict(report)

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "campaign": CAMPAIGN,
        "verdict": recomputed,
        "verdict_in_report": report.get("verdict"),
        "verdict_recomputed": recomputed,
        "adapter": str(args.adapter),
        "adapter_sha256": tsc._sha256_file(Path(args.adapter) / "adapter_model.safetensors"),
        "candidate": report.get("candidate"),
        "pairs": {k: {"state": v["state"], "pooled": v["pooled"], "guard": v["guard"]}
                  for k, v in report.get("pairs", {}).items()},
        "licensed": report.get("licensed"),
        "honest_limits": report.get("honest_limits"),
        "triad_verdict": triad_verdict,
        "triad_blocking_legs": triad_blocking_legs,
        "triad_record_sha256": triad_record_sha256,
    }

    if not triad_allowed:
        record["activated"] = False
        record["reason"] = (f"triad gate refused: verdict {triad_verdict} blocked by "
                            f"{triad_blocking_legs} -- {triad_detail}")
        with open(promotions, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        _log(f"[teacher_ship_gates] NO TRIAD (exit {EXIT_NO_TRIAD}): {record['reason']}")
        return EXIT_NO_TRIAD

    if recomputed != report.get("verdict"):
        _log(f"[teacher_ship_gates] the report's verdict {report.get('verdict')!r} does not match "
             f"the verdict RECOMPUTED from its own per-pair states ({recomputed!r}); refusing.")

    if recomputed != "PROMOTE":
        record["activated"] = False
        record["reason"] = f"verdict {recomputed} -- NULL keeps the incumbent; TRADES and DEGRADES never ship"
        with open(promotions, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        _log(f"[teacher_ship_gates] NOT PROMOTED (exit {EXIT_NOT_PROMOTED}): {record['reason']}")
        return EXIT_NOT_PROMOTED

    version = _next_version(adapters_dir)
    dest = adapters_dir / version
    shutil.copytree(str(args.adapter), str(dest))
    _write(adapters_dir / "active.json", {
        "path": str(dest.resolve()), "version": version,
        "adapter_sha256": record["adapter_sha256"],
        "promoted_at": record["ts"], "verdict": recomputed,
        "report": str(Path(args.report).resolve()),
    })
    record["activated"] = True
    record["version"] = version
    record["path"] = str(dest.resolve())
    with open(promotions, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[teacher_ship_gates] activated {version} -> {dest}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="260920-twn promotion gates")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("draw")
    p.add_argument("--arm", required=True,
                   choices=("candidate", "stock", "incumbent", "retrieval"))
    p.add_argument("--heldout", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--corrections", default=None)
    p.add_argument("--teacher", default=None)
    p.add_argument("--eval-seed", type=int, required=True)
    p.add_argument("--k-samples", type=int, default=2)
    p.add_argument("--recipe", default=str(tsc.RECIPE_PATH))
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_draw)

    p = sub.add_parser("bridge")
    p.add_argument("--draw", required=True, help="a STOCK draw against jo2's held-out, seed 101")
    p.add_argument("--cfq-prereg", default=str(tsc.CFQ_PREREG_DEFAULT))
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_bridge)

    p = sub.add_parser("promote")
    p.add_argument("--candidate", nargs="+", required=True)
    p.add_argument("--incumbent", nargs="+", required=True)
    p.add_argument("--retrieval", nargs="+", default=None)
    p.add_argument("--active-adapter", default=None)
    p.add_argument("--corpus-report", default=None)
    p.add_argument("--recipe", default=str(tsc.RECIPE_PATH))
    p.add_argument("--cfq-prereg", default=str(tsc.CFQ_PREREG_DEFAULT))
    p.add_argument("--band-k-override", type=int, default=None,
                   help="VALIDATION ONLY: force the band's k, to show it matters")
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=cmd_promote)

    p = sub.add_parser("activate")
    p.add_argument("--report", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--data-dir", required=True, help="TT_DATA_DIR")
    p.add_argument("--triad-record", required=True,
                   help="D-04: the sibling teacher_triad_gates record; activate refuses "
                       "(exit 55) without a passing (or validly overridden) one")
    p.set_defaults(func=cmd_activate)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
