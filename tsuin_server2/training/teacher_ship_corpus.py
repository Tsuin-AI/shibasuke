"""260920-twn: a live teacher's `corrections.jsonl` -> the shipped train format, with a floor
that REFUSES rather than producing an adapter it cannot license.

The recipe this feeds is 260919-cfq's: SFT at layers 12-15, then X64 DPO (the mkg GENTLE recipe
at 64 optimizer steps) trained on the SFT adapter with the frozen SFT adapter as the DPO
reference. Pooled at n=64 over 8 seeds: SFT 0.8696 -> X64 0.9198, d = +0.0502, guard CLEAR.

Three things this module is careful about:

1. **The floor is real, and it refuses.** 260918-rk8 measured X64 at n=16 BREAKING the misquote
   guard (rewrites_clean 0.7625 vs 0.8688), and 260917-njk put the retrieval-vs-training
   crossover at n* = 64. Below the floor, training a teacher's twin makes it WORSE at quoting
   students, and the product answer is retrieval at k=1 (260920-ess, `TT_TOPK=1`). So
   `min_train_pairs=64` AND a DISJOINT `min_heldout=16` -- the first train needs **80**
   corrections, not 64, because a promotion gate scored on the train set is scoring recall.
   There is no `--force`.

2. **The train prompt IS the eval prompt.** Both the train pairs' first two messages and the
   held-out records' `eval_messages` are built by `teacher_style.build_messages`, which IS
   `teacher_twin/app.py`'s own `_build_messages`, at k=0 with no style notes -- the exact shape
   cfq measured and the exact shape the app serves an adapter at. `assert_render_gate` proves
   it anyway; by construction it cannot fail, which is the point.

3. **The recipe is never retyped.** `teacher_ship_recipe.json` is a copy of cfq-prereg.json's
   recipe keys, shaped as a prereg dict so the campaigns' OWN kwargs builders
   (`teacher_mech_run.sft_kwargs_from_prereg`, `teacher_polish_run.build_q8i_dpo_kwargs`)
   consume it unchanged. `assert_recipe_pin` fails on any drift.

Every completed campaign's module (`teacher_fewshot_*`, `teacher_tinygentle_*`, `teacher_cfq_*`,
`teacher_mech_*`, `teacher_polish_*`, `teacher_settle_*`, `teacher_style*`, `teacher_corpus`) is
imported READ-ONLY here (D-09). Nothing in this file edits one.

Exit codes: 50 floor / render gate, 51 leakage, 52 recipe pin, 55 unlicensed corpus size,
56 --check mismatch.

260928 (Phase 7 plan 03, D-23/D-24): `split_corpus`'s window now SLIDES to the largest
measured-and-licensed size that fits the available usable corrections, instead of exact
equality with one constant. `licensed_window`/`licensed_heldout` solve for that size and its
disjoint held-out slice; `ship.licensed_train_sizes` is the single, DATA-driven set of sizes
that have actually been measured (today: `[64]` only -- 128 and 253 are plan 07-09's job, not
this one's). A size outside the measured bounds REFUSES (exit 55) and names the bounds; there
is no `--force`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_style as ts  # noqa: E402  (read-only; loads app.py under TT_FAKE_LLM=1)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = _TRAINING_DIR / "teacher_ship_recipe.json"
CFQ_PREREG_DEFAULT = (
    REPO_ROOT / ".planning" / "quick" / "260919-cfq-gentle-vs-sft-at-n-64-with-8-seeds"
    / "cfq-prereg.json"
)

EXIT_FLOOR = 50
EXIT_LEAKAGE = 51
EXIT_RECIPE_PIN = 52
EXIT_LICENCE = 55
EXIT_CHECK = 56

# 260920-t4c: the prompt profile the corpus is RENDERED under. `full` is the default and its
# behaviour is byte-unchanged (asserted, not assumed: `--profile full` reproduces 260920-twn's
# committed pairs_sha256 15f4ffa8...). `compact` dispatches the first two messages through
# 260917-oc5's `teacher_prompt_profile.build_messages_for_profile` so that a compact-RENDER
# adapter can be trained on the SAME 64 corrections -- exactly one factor apart.
PROFILES: Tuple[str, ...] = ("full", "compact")
DEFAULT_PROFILE = "full"

# The keys copied verbatim from cfq-prereg.json; `assert_recipe_pin` checks every one.
PINNED_KEYS: Tuple[str, ...] = (
    "sft_recipe", "dpo_recipe", "q8i_recipes", "capacity", "model", "date_pin",
    "step_schedule", "trained_gate", "sft_trained_gate", "noise_floors", "serving_budget",
)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path | str, data: Any) -> None:
    """One serializer everywhere: indent 2, ensure_ascii False, trailing newline. rk8 anomaly 1
    -- a report written any other way cannot pass its own `--check` on the box."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------------
def load_recipe(path: Path | str | None = None) -> Dict[str, Any]:
    return json.loads(Path(path or RECIPE_PATH).read_text(encoding="utf-8"))


def assert_recipe_pin(recipe: Dict[str, Any],
                      cfq_prereg_path: Path | str = CFQ_PREREG_DEFAULT) -> Dict[str, Any]:
    """The shipped recipe must BE cfq's, key for key. Any drift is exit 52 -- a run whose recipe
    is not the measured one has no licence to promote anything."""
    cfq = json.loads(Path(cfq_prereg_path).read_text(encoding="utf-8"))
    drift = [k for k in PINNED_KEYS if recipe.get(k) != cfq.get(k)]
    report = {
        "gate": "RECIPE-PIN",
        "pinned_keys": list(PINNED_KEYS),
        "cfq_prereg": str(cfq_prereg_path),
        "cfq_prereg_sha256": _sha256_file(cfq_prereg_path),
        "drift": drift,
        "pass": not drift,
    }
    if drift:
        _log(f"[teacher_ship_corpus] RECIPE-PIN HALT (exit {EXIT_RECIPE_PIN}): "
             f"teacher_ship_recipe.json drifted from {cfq_prereg_path} at: {', '.join(drift)}. "
             f"The shipped recipe must BE the one 260919-cfq measured; it is never retyped.")
        raise SystemExit(EXIT_RECIPE_PIN)
    return report


_RECIPE = load_recipe()
_SHIP = _RECIPE["ship"]
MIN_TRAIN_PAIRS: int = int(_SHIP["min_train_pairs"])
MIN_HELDOUT: int = int(_SHIP["min_heldout"])
TRAIN_WINDOW: int = int(_SHIP["train_window"])
DRAWS_PER_ARM: int = int(_SHIP["draws_per_arm"])
LICENSED_AT: str = _SHIP["licensed_at"]

# D-23/D-24 (Phase 7 plan 03): the measured-and-licensed train sizes, read from the committed
# recipe -- NEVER retyped. Today `[64]`; plan 07-09 appends 128 and 253 to this ONE key after
# measuring them, and nothing else may.
LICENSED_TRAIN_SIZES: Tuple[int, ...] = tuple(
    sorted(int(x) for x in (_SHIP.get("licensed_train_sizes") or [MIN_TRAIN_PAIRS])))
HELDOUT_FORMULA: str = _SHIP.get("heldout_formula") or ""
LICENSED_BOUNDS: Dict[str, Any] = _SHIP.get("licensed_at_bounds") or {}


# ---------------------------------------------------------------------------
# Reading corrections
# ---------------------------------------------------------------------------
def read_corrections(path: Path | str) -> List[Dict[str, Any]]:
    """The same tolerant JSONL read app.py does (a malformed line is skipped, never fatal). When
    the path IS the app's own corrections file, app.py's reader is reused outright."""
    path = Path(path)
    if path.resolve() == Path(ts._tt.CORRECTIONS_PATH).resolve():
        return ts._tt._read_corrections()
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def usable(record: Dict[str, Any]) -> bool:
    """Mirrors `api_export_dpo`'s skip rule so the ship corpus and the DPO export agree on what
    a correction IS: both sides present, and the teacher actually changed something."""
    draft = (record.get("draft") or "").strip()
    final = (record.get("final") or "").strip()
    return bool(draft) and bool(final) and draft != final


# ---------------------------------------------------------------------------
# The split, and the floor that refuses
# ---------------------------------------------------------------------------
def _floor_halt(n_total: int, n_usable: int, n_train: int, n_heldout: int,
                min_train: int, min_heldout: int) -> None:
    which = []
    if n_heldout < min_heldout:
        which.append(f"heldout {n_heldout} < {min_heldout}")
    if n_train < min_train:
        which.append(f"train {n_train} < {min_train}")
    _log(
        f"[teacher_ship_corpus] FLOOR HALT (exit {EXIT_FLOOR}): n_total={n_total} "
        f"n_usable={n_usable} n_train={n_train} n_heldout={n_heldout} -- {'; '.join(which)}.\n"
        f"  This corpus is below the measured floor and WILL NOT be trained.\n"
        f"  260918-rk8 measured X64 at n=16 BREAKING the misquote guard: rewrites_clean 0.7625 "
        f"vs 0.8688. Training here makes the twin WORSE at quoting students.\n"
        f"  260917-njk put the retrieval-vs-training crossover at n* = 64 (in (16, 64]).\n"
        f"  Below the floor the product answer is retrieval at k=1 (260920-ess), which is what "
        f"the app already ships. There is no --force.\n"
        f"  Needed: {min_train} train pairs PLUS a disjoint {min_heldout}-correction held-out "
        f"slice = {min_train + min_heldout} usable corrections."
    )
    raise SystemExit(EXIT_FLOOR)


def licensed_heldout(n_train: int) -> int:
    """D-24: 16 at n=64 as an ASSERTION (comparability with 260919-cfq's 8-seed campaign),
    scaling above it. `MIN_HELDOUT * max(1, n_train // MIN_TRAIN_PAIRS)` is CLAUDE'S DISCRETION,
    not a ratified decision -- D-24 names no formula, only that 16 stays exact at n=64 and that
    the realised band must be reported beside every verdict. This shape is chosen because it
    keeps `licensed_heldout(MIN_TRAIN_PAIRS) == MIN_HELDOUT` exactly (so the recipe's 16 stays a
    LIVE assertion rather than dead data) and stays integral at every licensed size measured so
    far (16 / 32 / 48 at 64 / 128 / 253). A later reader may replace the shape above n=64 without
    reopening D-24; only the n=64 exactness is locked.
    """
    return MIN_HELDOUT * max(1, int(n_train) // MIN_TRAIN_PAIRS)


def _bounds_text(tried: Sequence[int] = LICENSED_TRAIN_SIZES) -> str:
    """The D-18 refusal text: names every licensed size with the usable-correction count it
    needs, quotes `LICENSED_AT` (which itself names rk8's n=16 guard break), and states there is
    no force flag. Shared by `_licence_halt` and `split_corpus`'s `licensed_reason` so an
    explicit unlicensed override is told the same thing a halt would have told it."""
    sizes_text = "; ".join(
        f"n={w} needs {w + licensed_heldout(w)} usable corrections "
        f"({w} train + {licensed_heldout(w)} heldout)"
        for w in sorted(tried)
    ) or "none"
    return (
        f"Licensed sizes: {sizes_text}. {LICENSED_AT} Downward is refuted: 260918-rk8 measured "
        f"X64 at n=16 BREAKING the misquote guard (rewrites_clean 0.7625 vs 0.8688). There is no "
        f"--force."
    )


def _licence_halt(n_usable: int, tried: Sequence[int], bounds: Dict[str, Any]) -> None:
    _log(
        f"[teacher_ship_corpus] LICENCE HALT (exit {EXIT_LICENCE}): n_usable={n_usable} fits no "
        f"licensed train size.\n"
        f"  {_bounds_text(tried)}\n"
        f"  licensed_at_bounds={bounds!r}\n"
    )
    raise SystemExit(EXIT_LICENCE)


def licensed_window(n_usable: int) -> int:
    """D-23: the LARGEST size in `LICENSED_TRAIN_SIZES` for which `w + licensed_heldout(w) <=
    n_usable` -- "the largest measured-and-licensed size that fits". Solving for `w` (rather
    than computing forward) is what avoids the ordering problem a scaling held-out would
    otherwise create: held-out depends on `w`, and `w` depends on what is left after held-out.
    HALTs exit 55 (`_licence_halt`) when no licensed size fits; never invents a size outside
    `LICENSED_TRAIN_SIZES`.
    """
    fits = [w for w in LICENSED_TRAIN_SIZES if w + licensed_heldout(w) <= n_usable]
    if not fits:
        _licence_halt(n_usable, LICENSED_TRAIN_SIZES, LICENSED_BOUNDS)
    return max(fits)


def split_corpus(corrections: Sequence[Dict[str, Any]], min_train: int = None,
                 min_heldout: int = None, train_window: int = None,
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """(train, heldout, report). Held-out = the `min_heldout` most recent usable corrections;
    train = the `train_window` most recent of what remains. The window SLIDES, it never grows:
    when the caller does not pin `train_window`, it comes from `licensed_window` -- the largest
    measured-and-licensed size that fits (D-23) -- and `min_heldout` (when not pinned either)
    follows from that size via `licensed_heldout` (D-24). `licensed` is now membership in
    `LICENSED_TRAIN_SIZES`, not equality with one constant.

    The absolute floor (`min_train` usable train pairs PLUS a disjoint `min_heldout`-correction
    held-out slice) is checked BEFORE `licensed_window` is ever consulted, so a corpus below it
    still gets the original `_floor_halt` (exit 50) and its rk8/njk message byte-for-byte; a
    corpus that clears the floor but fits no licensed size gets `_licence_halt` (exit 55)
    instead. At today's `LICENSED_TRAIN_SIZES = (64,)` the two boundaries coincide (64 + 16 ==
    the floor), so this only starts to matter once 07-09 adds 128/253.
    """
    min_train = MIN_TRAIN_PAIRS if min_train is None else min_train
    heldout_explicit = min_heldout is not None
    resolved_heldout = MIN_HELDOUT if min_heldout is None else min_heldout
    window_explicit = train_window is not None
    resolved_window = TRAIN_WINDOW if train_window is None else train_window

    ordered = sorted((c for c in corrections if usable(c)), key=lambda c: (c.get("ts") or "", c["id"]))
    n_usable = len(ordered)

    if not window_explicit and n_usable >= min_train + resolved_heldout:
        # Enough usable corrections to consider a LARGER licensed size. At today's
        # LICENSED_TRAIN_SIZES == (64,) this always resolves back to 64 -- the window still
        # SLIDES, it does not grow (D-23) -- and starts mattering only once 128/253 are licensed.
        resolved_window = licensed_window(n_usable)
        if not heldout_explicit:
            resolved_heldout = licensed_heldout(resolved_window)
    elif not heldout_explicit and window_explicit:
        resolved_heldout = licensed_heldout(resolved_window)

    train_window = resolved_window
    min_heldout = resolved_heldout

    heldout = ordered[-min_heldout:] if min_heldout else []
    remainder = ordered[:-min_heldout] if min_heldout else list(ordered)
    train = remainder[-train_window:] if train_window else list(remainder)

    if len(train) < min_train or len(heldout) < min_heldout:
        _floor_halt(len(corrections), n_usable, len(train), len(heldout), min_train, min_heldout)

    licensed = len(train) in LICENSED_TRAIN_SIZES
    report = {
        "n_total": len(corrections),
        "n_usable": n_usable,
        "n_train": len(train),
        "n_heldout": len(heldout),
        "train_ids": [c["id"] for c in train],
        "heldout_ids": [c["id"] for c in heldout],
        "min_train_pairs": min_train,
        "min_heldout": min_heldout,
        "train_window": train_window,
        "licensed": licensed,
        "licensed_reason": None if licensed else _bounds_text(),
        "licensed_train_sizes": list(LICENSED_TRAIN_SIZES),
        "heldout_formula": HELDOUT_FORMULA,
        "realised_heldout": len(heldout),
        "n_unused": n_usable - len(train) - len(heldout),
    }
    return list(train), list(heldout), report


# ---------------------------------------------------------------------------
# Rendering: app.py's OWN builder, at k=0, with no style notes
# ---------------------------------------------------------------------------
def _assert_profile(profile: str) -> str:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r} (expected one of {PROFILES!r})")
    return profile


def _compact_dispatch():
    """Imported LAZILY, inside the compact branch only, so `--profile full`'s import graph --
    and therefore its behaviour -- is byte-unchanged by 260920-t4c."""
    import teacher_prompt_profile as tpp  # noqa: PLC0415  (deliberate: see docstring)

    return tpp


def compact_rubric_text() -> str:
    """The compact profile is DEFINED on the structured `teacher_style.GENERIC_RUBRIC` (oc5
    D-04: drop the 4-level descriptor ladder, keep one line per criterion). It is never derived
    from a record's free-text rubric -- see `_rubric_for`'s halt."""
    return _compact_dispatch().rubric_text_for_profile("compact", ts.GENERIC_RUBRIC)


def _rubric_for(record: Dict[str, Any], fallback: str, profile: str = DEFAULT_PROFILE) -> str:
    """`full` keeps its original rule exactly: the record's own rubric, else the fallback.

    `compact` HALTs on any record whose rubric is neither empty nor byte-equal to
    `teacher_style.GENERIC_RUBRIC_TEXT`, because compaction is defined on the STRUCTURED rubric
    and there is no way to compact arbitrary free text. The halt is what makes the compact
    corpus differ from the full one in exactly one way: the same structured rubric, rendered
    short. Silently falling back would be a second factor hiding inside a render change.
    """
    if _assert_profile(profile) == "full":
        return (record.get("rubric") or "").strip() or fallback
    own = (record.get("rubric") or "").strip()
    if own and own != ts.GENERIC_RUBRIC_TEXT.strip():
        _log(f"[teacher_ship_corpus] COMPACT RUBRIC HALT (exit {EXIT_FLOOR}): record "
             f"{record.get('id')!r} carries a free-text rubric that is not byte-equal to "
             f"teacher_style.GENERIC_RUBRIC_TEXT. The compact profile is defined on the "
             f"STRUCTURED rubric (oc5 D-04 drops the 4-level descriptor ladder), so there is "
             f"nothing to compact here. Either give the record the generic rubric or train "
             f"this corpus under --profile full.")
        raise SystemExit(EXIT_FLOOR)
    return fallback


def app_k0_messages(record: Dict[str, Any], rubric_text: str, teacher_name: str,
                    profile: str = DEFAULT_PROFILE) -> List[Dict[str, str]]:
    """`teacher_style.build_messages` IS `teacher_twin/app.py::_build_messages`. Calling it with
    examples=[], notes_count=0, style_notes=[] gives the k=0 shape 260919-cfq measured and the
    shape the app serves an adapter at (D-01).

    Under `profile="compact"` the SAME k=0 shape is produced by 260917-oc5's
    `teacher_prompt_profile.build_messages_for_profile`, which mirrors `_build_messages`'s turn
    structure and plugs in `prompt_profiles`' compact system prompt and rubric. `messages[2:]`
    -- the draft and the teacher's final -- are untouched by the profile, which is what makes
    the two corpora differ in exactly one factor.
    """
    resolved = _rubric_for(record, rubric_text, profile)
    if profile == "full":
        return ts.build_messages(
            teacher_name,
            resolved,
            record.get("assignment_title"),
            record.get("submission", ""),
            [], 0, [],
            record.get("student"),
        )[:2]
    return _compact_dispatch().build_messages_for_profile(
        "compact",
        teacher_name,
        resolved,
        record.get("assignment_title"),
        record.get("submission", ""),
        [], 0, [],
        record.get("student"),
    )[:2]


def ship_pair(record: Dict[str, Any], rubric_text: str, teacher_name: str,
              profile: str = DEFAULT_PROFILE) -> Dict[str, Any]:
    """The 4-message row, matching `teacher_corpus.build_train_pairs`'s shape exactly:
    [system, user, assistant(rejected=draft), assistant(chosen=final)]."""
    system, user = app_k0_messages(record, rubric_text, teacher_name, profile)
    return {
        "id": record["id"],
        "topic_id": record.get("sample_id") or record["id"],
        "student": record.get("student"),
        "prompt_sha256": hashlib.sha256(user["content"].encode("utf-8")).hexdigest(),
        "messages": [
            system,
            user,
            {"role": "assistant", "content": record["draft"]},
            {"role": "assistant", "content": record["final"]},
        ],
    }


def heldout_record(record: Dict[str, Any], rubric_text: str, teacher_name: str,
                   profile: str = DEFAULT_PROFILE) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "topic_id": record.get("sample_id") or record["id"],
        "student": record.get("student"),
        "submission": record.get("submission", ""),
        "eval_messages": app_k0_messages(record, rubric_text, teacher_name, profile),
        "has_valid_chosen": bool((record.get("final") or "").strip()),
        "chosen": record["final"],
        "rejected": record["draft"],
    }


def assert_render_gate(rows: Sequence[Dict[str, Any]], heldout: Sequence[Dict[str, Any]],
                       train_records: Sequence[Dict[str, Any]],
                       heldout_records: Sequence[Dict[str, Any]],
                       rubric_text: str, teacher_name: str,
                       profile: str = DEFAULT_PROFILE) -> Dict[str, Any]:
    """Recompute every k=0 render from the app builder and require equality. By construction
    this cannot fail -- which is exactly why it is worth asserting: it is the tripwire for any
    future edit that starts COPYING the prompt logic instead of calling it. It recomputes
    through the SAME builder under `compact`, so the gate holds for both profiles."""
    by_id = {r["id"]: r for r in train_records}
    for row in rows:
        want = app_k0_messages(by_id[row["id"]], rubric_text, teacher_name, profile)
        if row["messages"][:2] != want:
            _log(f"[teacher_ship_corpus] RENDER GATE HALT (exit {EXIT_FLOOR}): train pair "
                 f"{row['id']}'s first two messages are not app.py's own k=0 render")
            raise SystemExit(EXIT_FLOOR)
    h_by_id = {r["id"]: r for r in heldout_records}
    for rec in heldout:
        want = app_k0_messages(h_by_id[rec["id"]], rubric_text, teacher_name, profile)
        if rec["eval_messages"] != want:
            _log(f"[teacher_ship_corpus] RENDER GATE HALT (exit {EXIT_FLOOR}): held-out record "
                 f"{rec['id']}'s eval_messages are not app.py's own k=0 render")
            raise SystemExit(EXIT_FLOOR)
    builder = ("teacher_style.build_messages == teacher_twin/app.py::_build_messages"
               if profile == "full" else
               "teacher_prompt_profile.build_messages_for_profile('compact', ...) -- oc5's "
               "compact mirror of teacher_twin/app.py::_build_messages")
    return {"gate": "RENDER", "pass": True, "n_train": len(rows), "n_heldout": len(heldout),
            "builder": builder, "profile": profile, "k": 0, "style_notes": 0}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def assert_no_leakage(rows: Sequence[Dict[str, Any]],
                      heldout: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """A held-out correction that also sits in train turns the promotion gate into a recall
    test. Exit 51."""
    train_ids = {r["id"] for r in rows}
    shared_ids = sorted(train_ids & {r["id"] for r in heldout})
    train_users = {_normalise(r["messages"][1]["content"]) for r in rows}
    shared_subs = sorted(
        r["id"] for r in heldout
        if any(_normalise(r["submission"]) and _normalise(r["submission"]) in u for u in train_users)
    )
    report = {"shared_ids": shared_ids, "shared_submissions": shared_subs}
    if shared_ids or shared_subs:
        _log(f"[teacher_ship_corpus] LEAKAGE HALT (exit {EXIT_LEAKAGE}): held-out records leak "
             f"into train -- shared ids {shared_ids}, shared submissions {shared_subs}. The "
             f"promotion gate would be scoring recall, not held-out performance.")
        raise SystemExit(EXIT_LEAKAGE)
    return report


def roster(corrections: Sequence[Dict[str, Any]]) -> List[str]:
    """The TEACHER's own class, via app.py's `_known_students`. `teacher_style_eval`'s
    `score_config_completions` hardcodes jo2's FULL_ROSTER, which would make `name_leak_clean`
    meaningless for a real class -- so the production scorer calls `normalize_and_score`
    directly with THIS list (D-09b)."""
    return ts._tt._known_students(list(corrections))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _messages_sha256(rows: Sequence[Dict[str, Any]], index: int) -> str:
    """sha256 over the `index`-th message of every row, in row order -- the observable that
    makes 'the two corpora differ ONLY in messages[0:2]' a checkable claim (G-8)."""
    hasher = hashlib.sha256()
    for row in rows:
        hasher.update(row["messages"][index]["content"].encode("utf-8"))
    return hasher.hexdigest()


def build_ship_corpus(corrections: Sequence[Dict[str, Any]], teacher_name: str,
                      rubric_text: str, profile: str = DEFAULT_PROFILE, **split_kwargs
                      ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    _assert_profile(profile)
    train, heldout, report = split_corpus(corrections, **split_kwargs)
    rows = [ship_pair(r, rubric_text, teacher_name, profile) for r in train]
    held = [heldout_record(r, rubric_text, teacher_name, profile) for r in heldout]
    report["render_gate"] = assert_render_gate(rows, held, train, heldout, rubric_text,
                                               teacher_name, profile)
    report["leakage"] = assert_no_leakage(rows, held)
    report["roster"] = roster(corrections)
    report["teacher"] = teacher_name
    report["serving_k"] = 0
    report["style_notes_injected"] = False
    report["profile"] = profile
    report["render_provenance"] = {
        "profile": profile,
        "rubric_text_sha256": hashlib.sha256(rubric_text.encode("utf-8")).hexdigest(),
        "system_messages_sha256": _messages_sha256(rows, 0),
        "user_messages_sha256": _messages_sha256(rows, 1),
        "rejected_messages_sha256": _messages_sha256(rows, 2),
        "chosen_messages_sha256": _messages_sha256(rows, 3),
        "note": "the profile changes messages[0] and messages[1] ONLY; "
                "rejected_messages_sha256 and chosen_messages_sha256 are profile-invariant "
                "and are the observable that proves it (260920-t4c G-8).",
    }
    pairs = {"pairs": rows, "n": len(rows), "teacher": teacher_name, "k": 0}
    return pairs, held, report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="260920-twn: corrections.jsonl -> ship train corpus")
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--recipe", default=str(RECIPE_PATH))
    ap.add_argument("--cfq-prereg", default=str(CFQ_PREREG_DEFAULT))
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=list(PROFILES),
                    help="260920-t4c: the prompt profile the corpus is RENDERED under. "
                         "`full` (the default) is byte-unchanged and reproduces 260920-twn's "
                         "committed pairs_sha256.")
    ap.add_argument("--check", action="store_true",
                    help="re-derive and compare byte-for-byte (exit 56 on mismatch)")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    recipe = load_recipe(args.recipe)
    pin = assert_recipe_pin(recipe, args.cfq_prereg)

    teacher = args.teacher or ts._tt._load_samples()["teacher"]["name"]
    rubric_text = (ts._tt._render_rubric_text() if args.profile == "full"
                   else compact_rubric_text())
    corrections = read_corrections(args.corrections)

    pairs, held, report = build_ship_corpus(corrections, teacher, rubric_text, args.profile)
    report["recipe_pin"] = pin
    report["corrections_path"] = str(Path(args.corrections).resolve())
    report["corrections_sha256"] = _sha256_file(args.corrections)

    out_dir = Path(args.out_dir)
    pairs_path, heldout_path = out_dir / "pairs-train.json", out_dir / "heldout.json"
    report_path = out_dir / "ship-corpus.json"

    if args.check:
        problems = []
        for path, data in ((pairs_path, pairs), (heldout_path, held)):
            if not path.is_file():
                problems.append(f"{path} missing")
            elif path.read_text(encoding="utf-8") != _dumps(data):
                problems.append(f"{path} MISMATCH")
        if problems:
            _log(f"[teacher_ship_corpus] --check MISMATCH (exit {EXIT_CHECK}): "
                 + "; ".join(problems))
            return EXIT_CHECK
        print(f"ship-corpus --check OK: {report['n_train']} train / {report['n_heldout']} heldout")
        return 0

    _write_json(pairs_path, pairs)
    _write_json(heldout_path, held)
    report["pairs_sha256"] = _sha256_file(pairs_path)
    report["heldout_sha256"] = _sha256_file(heldout_path)
    _write_json(report_path, report)
    print(f"wrote {pairs_path} ({report['n_train']} pairs), {heldout_path} "
          f"({report['n_heldout']} held-out), {report_path}; licensed={report['licensed']}")
    print(f"  profile={report['profile']} pairs_sha256={report['pairs_sha256']} "
          f"heldout_sha256={report['heldout_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
