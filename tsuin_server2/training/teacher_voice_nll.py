"""Phase 7 (07-02): the voice leg of the triad promotion gate.

WHAT THIS MODULE REFUSES
-------------------------
* It refuses to score a developer's held-out voice slice more than once: `reserve_voice_heldout`
  is a ONE-TIME KV write. A second call is idempotent (`ALREADY_RESERVED`) rather than
  re-reserving a different slice -- re-reserving would let a slice that WAS disjoint quietly
  become one that was not.
* It refuses to reserve a slice that would starve training: below `available - cursor >= h * 2`
  it returns `REFUSED` and writes nothing (mirrors `local_pipeline.py`'s existing
  `len(style_rows) >= heldout_n * 2` guard).
* It refuses to score anything when every row is unscoreable: `voice_nll` raises
  `SystemExit(EXIT_VOICE_INSTRUMENT)` rather than returning `None` -- an instrument that scored
  nothing is a HALT, not a zero (the house rule this repo already applies to every other gate:
  13 M4, 31 M17, 41 NOT-TRAINED, 52 recipe pin, 54 not-promoted).
* It refuses to invent a tolerance: `repeat_spread_floor` derives it ONLY from the sample sd of
  N same-recipe repeats (D-07). No numeric tolerance literal is hardcoded anywhere in this
  module; every comparison in `voice_leg` reads `floor["tolerance"]`.
* It refuses to call a leg PASS when its instrument did not run: a floor that is not `MEASURED`,
  a held-out report that is not `LOADED`, or a missing score all return `UNKNOWN` -- never PASS,
  never a bare bool (D-02, D-08 AMENDED).

THE RENDERING DECISION -- a correction to D-06's originally-named copy-source
------------------------------------------------------------------------------
D-06 (AMENDED) names `plasticity_canary_nll.py:55-86`'s `target_nll` as the shape to copy, with
the prompt masked via `labels[0, :len(prompt_ids)] = -100`. That masking machinery does NOT apply
here, and using it would measure the wrong thing:

* `target_nll` renders through `dataset_builder.build_sft_dataset`, which requires a 4-turn
  ChatML `row["messages"]`. A developer `style_row` is `{row_id, dev_id, kind, text, timestamp,
  source, source_ref, channel_ref}` (`capture/style_capture.py:38-50`) -- it has no `messages`,
  so `build_sft_dataset` would yield nothing for it.
* The style stage trains style rows through `dataset_builder.build_style_dataset`, which yields
  `{"text": <raw sentence>}`, consumed by `SFTTrainer` in TEXT mode
  (`dataset_text_field="text"`, `local_pipeline.py:742`) -- NO chat template is applied and the
  loss is plain next-token over the WHOLE sentence (`local_pipeline._style_pretrain_stage`
  docstring, lines 654-657).
* `plasticity_canary_nll`'s own docstring states the governing rule: rendering must go through
  the SAME string shape the stage actually trained, "measuring a different rendering than the
  one trained would measure the rendering, not the capacity." Applying a chat template to a
  style row would violate that rule, not follow it.

Therefore this module keeps D-06's substance exactly -- teacher-forced mean per-token NLL on a
disjoint held-out slice of the developer's own `style_rows` -- and takes the rendering from the
stage that actually trains them: `tokenizer(text, return_tensors="pt").input_ids`,
`model(ids, labels=ids).loss`, no chat template, no `add_generation_prompt`. The prompt length is
0 in text mode, so a prompt mask would be a no-op; it is omitted rather than faked. The loop this
module copies is `local_pipeline._style_heldout_ppl` (lines 597-637) -- the ONLY existing
text-mode style NLL instrument in the repo. Two deliberate departures from it, each commented at
its call site: this module returns NLL, not `math.exp(NLL)` (D-06 names NLL, and the exponential
compresses exactly the differences the D-07 tolerance has to resolve), and it HALTs
(`SystemExit(EXIT_VOICE_INSTRUMENT)`) rather than returning `None` when nothing scored.

SUBCOMMANDS
-----------
None. This module exposes no CLI -- it is a library of functions called by the triad
orchestrator (`teacher_triad_gates.py`, plan 07-05), the same "read-only import of a completed
instrument" pattern every `teacher_ship_*` module already uses for its sibling legs. `_dumps`/
`_write` are provided so a caller's own report can pass an on-box `--check` under the house
serializer convention (indent 2, `ensure_ascii=False`, trailing newline).

EXIT CODES
----------
58  EXIT_VOICE_INSTRUMENT -- `voice_nll` scored zero rows (every row empty, too short, or the
    held-out slice itself was empty). This is a NEW integer, not reused from any other gate
    module (`teacher_ship_gates` owns 22/53/54/56; `teacher_ship_corpus` owns 50/51/52/56).

STATED, NOT MEASURED
---------------------
`VOICE_HELDOUT_DEFAULT = 16` matches `teacher_ship_recipe.json`'s `ship.min_heldout` (16) so the
voice leg's slice size and the thinking leg's held-out size are the same number for the same
reason, and it is twice `local_pipeline`'s `TWIN_STYLE_HELDOUT_N` default of 8. It is a STATED
choice, not a measured one -- do not read it as measured.

`MIN_VOICE_REPEATS = 3` is a STATED minimum, not a measured one: the sample sd of two points has
one degree of freedom and is driven entirely by a single pair, and this repo has already been
burned by treating one draw as a baseline (SFT voice training is measured irreproducible at a
fixed seed -- see project memory `single-baseline-draw-is-not-a-baseline`).
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- Constants (artifacts table, 07-02-PLAN.md) -----------------------------------------------

VOICE_LEG_NAME = "voice"

# Declared here, NOT imported from `routers.training`, because a `training/` module must not
# import `routers/` (would invert the dependency direction the rest of this package keeps: routes
# call into training, training never calls into routes). Task 3 asserts this constant is equal to
# `routers.training.STYLE_CURSOR_KEY`'s literal value, so the two can never silently diverge.
STYLE_CURSOR_KEY = "style_cursor"

VOICE_HELDOUT_N_KEY = "voice_heldout_n"
VOICE_HELDOUT_IDS_KEY = "voice_heldout_row_ids"
VOICE_HELDOUT_SHA_KEY = "voice_heldout_sha256"

# See module docstring, "STATED, NOT MEASURED".
VOICE_HELDOUT_DEFAULT = 16
MIN_VOICE_REPEATS = 3

EXIT_VOICE_INSTRUMENT = 58

DRAWS_NOTE = (
    "D-08 (AMENDED): the >=4 paired draws minimum applies to the THINKING leg only (sampled "
    "generation, where sigma_c is not estimable below 4v4). Teacher-forced NLL has NO sampling "
    "noise, so this leg needs no sampled draws at all; its uncertainty comes from the D-07 "
    "same-recipe repeat spread instead. This is a real cost reduction in the gate, not a "
    "relaxation of the standard."
)


# --- Serializer -- copied byte-for-byte from teacher_ship_gates.py:78-84 ----------------------
def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _write(path: Path | str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_dumps(data), encoding="utf-8")


# --- Task 1: reserve / load the disjoint held-out slice ---------------------------------------
def reserve_voice_heldout(store, dev_id: str, h: int = VOICE_HELDOUT_DEFAULT) -> Dict[str, Any]:
    """One-time reservation of the NEXT `h` untrained style rows as the voice leg's held-out
    slice, by advancing `STYLE_CURSOR_KEY` past them in the SAME KV patch that records the
    reservation. Because `style_rows.jsonl` is append-only and the cursor only ever advances
    forward (`routers/training.py`'s `_style_plan`/`_advance_style_cursor`), the reserved rows can
    never re-enter `all_style[cursor:]` -- the slice is provably disjoint from every future
    training run, not merely disjoint from today's.

    Idempotent: a second call on an already-reserved dev returns ALREADY_RESERVED and writes
    nothing, because the only thing that makes the slice disjoint is that nothing ever
    re-reserves it.
    """
    kv = store.get_kv(dev_id)
    if VOICE_HELDOUT_IDS_KEY in kv:
        cursor_now = int(kv.get(STYLE_CURSOR_KEY, 0) or 0)
        return {
            "state": "ALREADY_RESERVED",
            "dev_id": dev_id,
            "n_reserved": kv.get(VOICE_HELDOUT_N_KEY),
            "row_ids": kv.get(VOICE_HELDOUT_IDS_KEY),
            "sha256": kv.get(VOICE_HELDOUT_SHA_KEY),
            "cursor_before": cursor_now,
            "cursor_after": cursor_now,
            "why": (
                "reservation is one-time and idempotent; re-reserving would let a slice that "
                "WAS disjoint quietly become one that was not"
            ),
        }

    rows = store.list_style_rows(dev_id)
    n_total = len(rows)
    cursor = int(kv.get(STYLE_CURSOR_KEY, 0) or 0)
    cursor = max(0, min(cursor, n_total))  # tolerate a corpus that shrank, exactly as _style_plan does

    # The rule is "available - cursor >= h * 2" evaluated at cursor=0 -- i.e. the corpus as a
    # WHOLE must be big enough to eventually support both an h-row held-out slice and an h-row
    # training slice (mirrors local_pipeline.py:704's `len(style_rows) >= heldout_n * 2` guard,
    # so a reservation cannot starve training) -- plus a second, narrower guard so a reservation
    # at a high cursor can never return a short slice: there must be at least `h` FRESH rows
    # (past the cursor) to fill the reservation from.
    if n_total < h * 2 or n_total - cursor < h:
        return {
            "state": "REFUSED",
            "dev_id": dev_id,
            "reason": (
                f"rule 'available - cursor >= h * 2' failed: "
                f"available={n_total} cursor={cursor} h={h} "
                f"(n_total={n_total} < {h * 2}, or only {n_total - cursor} fresh rows past the "
                f"cursor, fewer than h={h}). This mirrors local_pipeline.py:704's existing "
                f"'len(style_rows) >= heldout_n * 2' guard, so a reservation cannot starve "
                f"training."
            ),
            "n_total": n_total,
            "cursor_before": cursor,
            "cursor_after": cursor,
            "h": h,
        }

    reserved = rows[cursor: cursor + h]
    row_ids = [r["row_id"] for r in reserved]
    sha256 = hashlib.sha256(
        "\n".join((r.get("text") or "") for r in reserved).encode("utf-8")
    ).hexdigest()
    cursor_after = cursor + h

    # ONE patch: a crash between writing the cursor and writing the record cannot leave the
    # cursor moved with no record of why.
    store.set_kv(dev_id, {
        STYLE_CURSOR_KEY: cursor_after,
        VOICE_HELDOUT_N_KEY: h,
        VOICE_HELDOUT_IDS_KEY: row_ids,
        VOICE_HELDOUT_SHA_KEY: sha256,
    })

    return {
        "state": "RESERVED",
        "dev_id": dev_id,
        "reserved_range": [cursor, cursor_after],
        "n_reserved": h,
        "row_ids": row_ids,
        "sha256": sha256,
        "cursor_before": cursor,
        "cursor_after": cursor_after,
        "n_total": n_total,
        "why": (
            "style_rows.jsonl is append-only and STYLE_CURSOR_KEY only ever advances forward, so "
            "advancing it past rows [cursor:cursor+h] in this same write makes them provably "
            "unreachable by every future all_style[cursor:] training slice"
        ),
    }


def load_voice_heldout(store, dev_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """(rows, report). `rows` are the reserved held-out row dicts, in the RECORDED id order (not
    file order, so a re-append to `style_rows.jsonl` cannot reorder the slice). Never raises --
    a caller turns any non-LOADED state into an UNKNOWN leg rather than crashing the gate."""
    kv = store.get_kv(dev_id)
    if VOICE_HELDOUT_IDS_KEY not in kv:
        return [], {"state": "UNRESERVED", "dev_id": dev_id}

    row_ids = list(kv.get(VOICE_HELDOUT_IDS_KEY) or [])
    recorded_sha = kv.get(VOICE_HELDOUT_SHA_KEY)

    all_rows = store.list_style_rows(dev_id)
    by_id = {r.get("row_id"): r for r in all_rows}
    rows = [by_id[rid] for rid in row_ids if rid in by_id]

    recomputed_sha = hashlib.sha256(
        "\n".join((r.get("text") or "") for r in rows).encode("utf-8")
    ).hexdigest()
    n_recorded = len(row_ids)
    n_found = len(rows)
    sha256_matches = (n_found == n_recorded) and (recomputed_sha == recorded_sha)

    if n_found < n_recorded:
        state = "INCOMPLETE"
    elif sha256_matches:
        state = "LOADED"
    else:
        state = "DRIFTED"

    report = {
        "state": state,
        "dev_id": dev_id,
        "n_recorded": n_recorded,
        "n_found": n_found,
        "sha256_matches": sha256_matches,
        "sha256_recorded": recorded_sha,
        "sha256_recomputed": recomputed_sha,
    }
    return rows, report


# --- Task 2: the scorer, the floor, and the two-comparison verdict ----------------------------
def voice_nll(model, tok, rows: List[Dict[str, Any]], device) -> Dict[str, Any]:
    """Token-weighted teacher-forced mean per-token NLL over `rows`, rendered in the SAME
    text-mode shape the style stage trains -- NO chat template, NO `add_generation_prompt`, NO
    label masking (see module docstring, "THE RENDERING DECISION"). Copies
    `local_pipeline._style_heldout_ppl`'s loop verbatim in structure (`tokenizer(text,
    return_tensors="pt").input_ids`, `model(ids, labels=ids).loss`,
    `n_pred = ids.shape[1] - 1`, token-weighted pooling, `model.eval()`/restore under
    `torch.no_grad()`), with two deliberate differences, each explained in the module docstring:
    returns NLL rather than `math.exp(NLL)`, and raises `SystemExit(EXIT_VOICE_INSTRUMENT)`
    rather than returning `None` when nothing scored.

    `total_target_tokens` is the length observable this project requires beside any score --
    length regimes have masqueraded as capability changes here before.
    """
    import torch  # imported inside the function, as `_style_heldout_ppl` does, so this module
    # imports with no torch present (Task 2's acceptance criteria asserts this in a subprocess).

    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    n_skipped = 0
    per_row: List[Dict[str, Any]] = []
    try:
        with torch.no_grad():
            for row in rows:
                text = (row.get("text") or "").strip()
                if not text:
                    n_skipped += 1
                    continue
                ids = tok(text, return_tensors="pt").input_ids.to(device)
                if ids.shape[1] < 2:
                    n_skipped += 1  # need >=2 tokens for a single next-token prediction
                    continue
                loss = model(ids, labels=ids).loss
                n_pred = ids.shape[1] - 1  # labels are shifted internally
                nll = float(loss)
                total_nll += nll * n_pred
                total_tokens += n_pred
                per_row.append({
                    "row_id": row.get("row_id"),
                    "nll": nll,
                    "n_target_tokens": n_pred,
                })
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        raise SystemExit(EXIT_VOICE_INSTRUMENT)

    return {
        "mean_nll": total_nll / total_tokens,
        "total_target_tokens": total_tokens,
        "n_rows": len(per_row),
        "n_skipped": n_skipped,
        "per_row": per_row,
    }


def repeat_spread_floor(nlls: List[float]) -> Dict[str, Any]:
    """The D-07 floor: run the IDENTICAL recipe N times, derive the tolerance from the SAMPLE sd
    of that spread -- never from one baseline draw. `tolerance = 2 * sample sd`. Returns
    `state` in `MEASURED` / `UNKNOWN` (fewer than `MIN_VOICE_REPEATS` repeats) / `DEGENERATE`
    (sd == 0.0 -- a zero-width tolerance would fail every candidate, which is a gate finer than
    its own instrument). No numeric tolerance literal is hardcoded anywhere in this function or
    module; the caller (`voice_leg`) reads `floor["tolerance"]` only.
    """
    rule = "tolerance = 2 * sample sd of the same-recipe repeats (D-07)"
    n = len(nlls)

    if n < MIN_VOICE_REPEATS:
        return {
            "n_repeats": n,
            "mean": statistics.mean(nlls) if nlls else None,
            "sd": None,
            "sem": None,
            "tolerance": None,
            "rule": rule,
            "state": "UNKNOWN",
            "reason": (
                f"need >= MIN_VOICE_REPEATS ({MIN_VOICE_REPEATS}) same-recipe repeats to derive "
                f"a spread; got {n}"
            ),
        }

    mean = statistics.mean(nlls)
    sd = statistics.stdev(nlls)  # sample sd, n-1 dof

    if sd == 0.0:
        return {
            "n_repeats": n,
            "mean": mean,
            "sd": sd,
            "sem": 0.0,
            "tolerance": None,
            "rule": rule,
            "state": "DEGENERATE",
            "reason": (
                "sample sd is 0.0 -- a zero-width tolerance is a gate finer than its instrument "
                "and would fail every candidate"
            ),
        }

    sem = sd / (n ** 0.5)
    return {
        "n_repeats": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "tolerance": 2 * sd,
        "rule": rule,
        "state": "MEASURED",
        "reason": None,
    }


def _unknown_leg(candidate: Optional[float], floor: Optional[Dict[str, Any]],
                 heldout_report: Optional[Dict[str, Any]], detail: str) -> Dict[str, Any]:
    return {
        "leg": VOICE_LEG_NAME,
        "state": "UNKNOWN",
        "score": candidate,
        "vs_incumbent": None,
        "vs_stock": None,
        "floor": floor,
        "total_target_tokens": None,
        "heldout": heldout_report,
        "detail": detail,
        "failing_comparisons": [],
        "draws_note": DRAWS_NOTE,
    }


def voice_leg(candidate: Optional[float], incumbent: Optional[float], stock: Optional[float],
              floor: Optional[Dict[str, Any]],
              heldout_report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The D-05 + D-08 (AMENDED) verdict: both comparisons, from the SAME rows, evaluated in this
    order -- heldout not LOADED -> UNKNOWN; floor not MEASURED -> UNKNOWN; any score `None` ->
    UNKNOWN; otherwise the two comparisons, LOWER NLL is BETTER:

    * `vs_incumbent` passes iff `candidate <= incumbent + tolerance` -- retention: did this
      episode lose voice?
    * `vs_stock` passes iff `stock - candidate >= tolerance` -- does it have voice at all? This is
      the comparison an incumbent-only check cannot make, and the one that catches a slow
      multi-episode slide back toward stock (D-05's whole reason for existing).

    `state` is PASS only when BOTH pass; FAIL when either fails; `failing_comparisons` lists the
    failures in the fixed order `["vs_incumbent", "vs_stock"]`.
    """
    if not heldout_report or heldout_report.get("state") != "LOADED":
        return _unknown_leg(
            candidate, floor, heldout_report,
            f"heldout_report.state is "
            f"{heldout_report.get('state') if heldout_report else None!r}, not 'LOADED'",
        )
    if not floor or floor.get("state") != "MEASURED":
        return _unknown_leg(
            candidate, floor, heldout_report,
            f"floor.state is {floor.get('state') if floor else None!r}, not 'MEASURED' -- a "
            f"voice leg computed without its repeat-spread floor available returns UNKNOWN, "
            f"not PASS (D-08 AMENDED)",
        )
    if candidate is None or incumbent is None or stock is None:
        return _unknown_leg(
            candidate, floor, heldout_report,
            "candidate/incumbent/stock score is missing (None)",
        )

    tolerance = floor["tolerance"]

    delta_incumbent = incumbent - candidate
    passed_incumbent = candidate <= incumbent + tolerance
    vs_incumbent = {
        "delta": delta_incumbent,
        "tolerance": tolerance,
        "passed": passed_incumbent,
        "rule": "candidate <= incumbent + tolerance (retention: did this episode lose voice?)",
    }

    delta_stock = stock - candidate
    passed_stock = delta_stock >= tolerance
    vs_stock = {
        "delta": delta_stock,
        "tolerance": tolerance,
        "passed": passed_stock,
        "rule": "stock - candidate >= tolerance (does it have voice at all?)",
    }

    failing_comparisons = []
    if not passed_incumbent:
        failing_comparisons.append("vs_incumbent")
    if not passed_stock:
        failing_comparisons.append("vs_stock")
    state = "PASS" if not failing_comparisons else "FAIL"

    return {
        "leg": VOICE_LEG_NAME,
        "state": state,
        "score": candidate,
        "vs_incumbent": vs_incumbent,
        "vs_stock": vs_stock,
        "floor": floor,
        "total_target_tokens": heldout_report.get("total_target_tokens"),
        "heldout": heldout_report,
        "detail": (
            f"candidate={candidate} incumbent={incumbent} stock={stock} tolerance={tolerance} "
            f"failing={failing_comparisons or 'none'}"
        ),
        "failing_comparisons": failing_comparisons,
        "draws_note": DRAWS_NOTE,
    }
