"""Phase 7 plan 07-05: the triad promotion gate. It composes three already-built instruments --
never reimplements them -- into ONE blocking verdict, and writes the ONE record every activation
call site (`teacher_ship_gates` promote/activate, and `routers/training.py`'s `complete_job` /
`POST /training/activate`, both wired in plan 07-06) must consult before an adapter reaches a
user.

WHY A NEW MODULE, NOT AN EXTENSION OF `teacher_ship_gates.py`
---------------------------------------------------------------
`teacher_ship_gates.promote` is thinking-leg-only and four-valued (`PROMOTE`/`TRADES`/
`DEGRADES`/`NULL`) -- a different shape than the triad's three-valued per-leg verdict
(`PASS`/`FAIL`/`UNKNOWN`). Conflating the two would mean restating `promote`'s internals rather
than composing with them (RESEARCH.md Finding 1). `teacher_ship_gates.py` needs ZERO edits from
this plan, and this module never edits it, `rlvr_toolcall_regression_check.py` or
`teacher_voice_nll.py` -- it imports their public functions read-only.

THE THREE LEGS, CHEAPEST FIRST (D-11)
--------------------------------------
`behavior` (via `rlvr_toolcall_regression_check.behavior_leg`) runs FIRST: it is the CHEAPEST
leg (no sampled draws) and it is the leg that would have caught the S2 v6 incident (natural-
prompt tool calls 20-22/24 -> zero, shipped and served live Discord traffic for three weeks
unnoticed). A FAIL there stops the run before the two remaining legs -- `voice`
(`teacher_voice_nll.voice_leg`, teacher-forced NLL, no sampling noise) and `thinking`
(`teacher_ship_gates.promote`, >=4 paired sampled draws) -- spend any GPU at all. Full triad only
when behavior PASSes.

THE THREE THINGS THIS MODULE REFUSES TO FUDGE
-------------------------------------------------
* **UNKNOWN is not a pass.** A leg whose instrument did not run reads UNKNOWN, which blocks and
  NAMES the leg. There is no "two out of three is fine" (D-01/D-02).
* **The verdict is re-derived, never read from a stored string.** `_recompute_triad_verdict`
  reads only `record["legs"][*]["state"]` over this module's OWN `LEG_ORDER` constant -- never
  the record's own (possibly trimmed) `leg_order` -- so hand-editing the top-level `verdict`
  string cannot promote a losing adapter, in either direction (T-07-21).
* **A BUDGET HALT is UNKNOWN, never clean.** Exceeding the GPU/wall-clock cap HALTs the whole
  triad as UNKNOWN (D-14) regardless of what the individual legs said, and the record's true
  exit code is read from the systemd JOURNAL, never from `ExecMainStatus` (which reads a
  misleading 0 after `systemd-run --collect` -- a real BUDGET HALT has already been misread as
  clean once in this repo because of it, T-07-25).

SUBCOMMANDS
-----------
`triad` (runs the three legs, writes the sibling record, `--check`-able, requires
`--cap-gpu-h`, accepts `--approval`, supports `--mock`), `activate-guard` (the CLI entry point
for `require_triad_pass`, for a shell or systemd unit), `stamp-exit` (D-14's journal-read).

EXIT TABLE
----------
57  EXIT_LEG_FAIL       -- a leg FAILed; the leg is named.
58  EXIT_LEG_UNKNOWN    -- a leg did not run / its instrument was absent; the leg is named.
59  EXIT_BUDGET_HALT    -- D-14's GPU/wall-clock cap was exceeded; recorded as UNKNOWN.
60  EXIT_RECORD_INVALID -- the record is missing or malformed at a read site.
61  EXIT_OVERRIDE_INVALID -- an override approval is present but not canonical / not pinned.
66  EXIT_CHECK          -- `--check` byte mismatch.
These integers are chosen to be free on the ship path: `teacher_ship_gates` uses 22/53/54/56;
`teacher_ship_corpus` uses 50/51/52/55/56; `teacher_ship_run` uses 13/31/41 -- so a caller
shelling out to several of these modules can always tell which one refused. 66 is the house
`--check` code, shared by convention (never by value collision with another module's OWN meaning
for 66) with the rest of this lineage.

WHAT ELSE THIS MODULE REFUSES
------------------------------
* **No approval writer, ever.** `teacher_approval.py` has no writer by design; this module adds
  none either. An agent that repairs its own override approval has approved its own run
  (T-07-22). `validate_override`/`apply_override` only READ an approval; nothing here creates,
  patches or normalises one.
* **No GPU-hour figure is invented.** `teacher_triad_costs.json` marks the behavior and voice
  legs `null` + `UNMEASURED` -- plan 07-08 measures them. The gate's cap is a REQUIRED
  `--cap-gpu-h` CLI argument, never derived from the (possibly absent) costs file, which is
  provenance, not authority.

LAZY IMPORT NOTE (deviation from the plan's literal "standard header," Rule 3)
---------------------------------------------------------------------------------
The plan's action item asked for `teacher_ship_gates` to be imported at module load time
alongside the other three read-only instruments. `teacher_ship_gates.py` itself transitively
imports `torch` (via `teacher_style_eval`, pre-existing and unrelated to this plan) at ITS OWN
module load time. Importing it here at load time would therefore make `torch` present in
`sys.modules` immediately after importing `teacher_triad_gates` -- directly contradicting this
same plan's own acceptance criterion that this module import torch-free. `teacher_ship_gates` is
therefore imported LAZILY, inside `run_thinking_leg` only (the one place this module actually
calls into it), exactly the "heavy imports inside functions" convention `teacher_voice_nll.py`
already uses for `torch` itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Read-only imports of the three existing instruments -- none of these pull in torch at import
# time (verified live: `teacher_ship_gates` is the ONE exception, see the module docstring's
# "LAZY IMPORT NOTE" above, and is imported lazily inside `run_thinking_leg` instead).
import teacher_ship_corpus as tsc  # noqa: E402
import teacher_voice_nll as tvn  # noqa: E402
import rlvr_toolcall_regression_check as rtrc  # noqa: E402
import teacher_approval as ta  # noqa: E402

TRIAD_CAMPAIGN = "260928-cl7"
TRIAD_RECORD_NAME = "tt-triad-record.json"
TRIAD_RECORD_SCHEMA = "teacher_triad_record/1"

LEG_ORDER: Tuple[str, ...] = ("behavior", "voice", "thinking")
LEG_STATES: Tuple[str, ...] = ("PASS", "FAIL", "UNKNOWN")

EXIT_LEG_FAIL = 57
EXIT_LEG_UNKNOWN = 58
EXIT_BUDGET_HALT = 59
EXIT_RECORD_INVALID = 60
EXIT_OVERRIDE_INVALID = 61
EXIT_CHECK = 66

COSTS_PATH = _TRAINING_DIR / "teacher_triad_costs.json"


# ---------------------------------------------------------------------------
# House conventions -- copied byte-for-byte from teacher_ship_gates.py:74-101, prefix changed
# ---------------------------------------------------------------------------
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
            _log(f"[teacher_triad_gates] {label} --check MISMATCH (exit {EXIT_CHECK}): "
                 f"{out} is missing")
            return EXIT_CHECK
        if out.read_text(encoding="utf-8") != _dumps(report):
            _log(f"[teacher_triad_gates] {label} --check MISMATCH (exit {EXIT_CHECK}): {out}")
            return EXIT_CHECK
        print(f"{label} --check OK: {out}")
        return 0
    _write(out, report)
    print(f"wrote {out}")
    return 0


def _exit_line(code: int, reason: str) -> None:
    """The ONE canonical terminal line every exit path prints, so `cmd_stamp_exit` (and a human
    reading the journal) can find the gate's OWN recorded exit code rather than trusting
    `ExecMainStatus` (T-07-25)."""
    _log(f"[teacher_triad_gates] EXIT {code} {reason}")


# ---------------------------------------------------------------------------
# load_costs -- provenance, never authority
# ---------------------------------------------------------------------------
def load_costs(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Read the committed costs JSON. A missing or malformed file returns a sentinel dict whose
    `schema` is `"COSTS_FILE_ABSENT"` -- this NEVER raises and NEVER blocks the run; the cap
    comes from the required `--cap-gpu-h` argument, and this file is provenance, not authority.
    """
    p = Path(path) if path else COSTS_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {"schema": "COSTS_FILE_ABSENT", "legs": {}, "budget_rule": None,
                "measured_on": None}
    if not isinstance(data, dict) or not isinstance(data.get("legs"), dict):
        return {"schema": "COSTS_FILE_ABSENT", "legs": {}, "budget_rule": None,
                "measured_on": None}
    return data


# ---------------------------------------------------------------------------
# BudgetClock -- D-14
# ---------------------------------------------------------------------------
class BudgetClock:
    """Wall-clock based (`time.monotonic`). `spent_gpu_h()` treats elapsed wall-clock time as
    GPU-hours because the gate runs on a SINGLE-GPU training box (D-12) -- there is no
    multi-GPU accounting to do. `time_fn` is injectable so a GPU-free test can simulate an
    elapsed run without a real `time.sleep`."""

    def __init__(self, time_fn: Callable[[], float] = time.monotonic) -> None:
        self._time_fn = time_fn
        self._start: Optional[float] = None

    def start(self) -> None:
        self._start = self._time_fn()

    def elapsed_s(self) -> float:
        if self._start is None:
            return 0.0
        return self._time_fn() - self._start

    def spent_gpu_h(self) -> float:
        return self.elapsed_s() / 3600.0

    def exceeded(self, cap_gpu_h: float) -> bool:
        return self.spent_gpu_h() > cap_gpu_h


# Rebindable so a test can inject a fake clock for THIS process's `run_triad` calls, without a
# real `time.sleep` -- mirrors `teacher_ship_run.py`'s `SFT_STAGE`/`ARM_STAGE` injection seam.
BUDGET_CLOCK_FACTORY: Callable[[], "BudgetClock"] = BudgetClock


# ---------------------------------------------------------------------------
# The three leg adapters -- thin, each wrapped so an instrument HALT becomes a leg-level
# UNKNOWN rather than an escaping SystemExit.
# ---------------------------------------------------------------------------
def run_behavior_leg(base_results: Sequence[Dict[str, Any]],
                     candidate_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Delegates to `rlvr_toolcall_regression_check.behavior_leg` (plan 07-01) unchanged.
    `score` is the natural-axis retention; `floor` carries `min_retention` plus the base
    natural-axis counts the retention was computed against."""
    try:
        result = rtrc.behavior_leg(list(base_results), list(candidate_results))
    except SystemExit as exc:  # defensive: behavior_leg does not currently HALT, but every leg
        # adapter follows the same "instrument HALT becomes UNKNOWN" contract regardless.
        code = exc.code if isinstance(exc.code, int) else 1
        return {"leg": "behavior", "state": "UNKNOWN", "ran": False, "score": None,
               "floor": None, "detail": f"behavior_leg() instrument HALT (exit {code})",
               "halt_exit": code}
    natural = (result.get("axes") or {}).get("natural") or {}
    return {
        "leg": "behavior",
        "state": result["state"],
        "ran": True,
        "score": natural.get("retention"),
        "floor": {
            "min_retention": result.get("min_retention"),
            "base_natural_n": (natural.get("base") or {}).get("n"),
            "base_natural_strict": ((natural.get("base") or {}).get("counts") or {}).get("strict"),
        },
        "detail": result.get("detail"),
        "raw": result,
    }


def run_voice_leg(candidate_nll: Optional[float], incumbent_nll: Optional[float],
                  stock_nll: Optional[float], floor: Optional[Dict[str, Any]],
                  heldout_report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Delegates to `teacher_voice_nll.voice_leg` (plan 07-02) unchanged."""
    try:
        result = tvn.voice_leg(candidate_nll, incumbent_nll, stock_nll, floor, heldout_report)
    except SystemExit as exc:  # defensive: voice_leg does not currently HALT (voice_nll does,
        # upstream of this leg's plain-float inputs); the contract is uniform regardless.
        code = exc.code if isinstance(exc.code, int) else 1
        return {"leg": "voice", "state": "UNKNOWN", "ran": False, "score": candidate_nll,
               "floor": floor, "detail": f"voice_leg() instrument HALT (exit {code})",
               "halt_exit": code}
    return {
        "leg": "voice",
        "state": result["state"],
        "ran": True,
        "score": result.get("score"),
        "floor": result.get("floor"),
        "detail": result.get("detail"),
        "raw": result,
    }


def run_thinking_leg(candidate_draws: Optional[Sequence[Dict[str, Any]]],
                     incumbent_draws: Optional[Sequence[Dict[str, Any]]],
                     retrieval_draws: Optional[Sequence[Dict[str, Any]]],
                     recipe: Dict[str, Any], active_adapter: Optional[str],
                     corpus_report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Delegates to `teacher_ship_gates.promote` UNCHANGED and maps its four-valued verdict onto
    the triad's three: `PROMOTE` -> PASS; `TRADES`/`DEGRADES`/`NULL` -> FAIL (quoting cfq's own
    rule verbatim, "DEGRADES or TRADES -> that arm never ships"; `NULL` means keep the
    incumbent). `promote`'s own too-few-draws / instrument HALTs (exits 53/22) are caught and
    become a leg-level UNKNOWN with `ran=False` and `halt_exit` carrying the ORIGINAL code, so
    the instrument's own exit number survives into the record."""
    import teacher_ship_gates as tsg  # noqa: PLC0415 -- LAZY, see module docstring.

    try:
        result = tsg.promote(list(candidate_draws or []), list(incumbent_draws or []),
                             list(retrieval_draws) if retrieval_draws else None, recipe,
                             active_adapter=active_adapter, corpus_report=corpus_report)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return {"leg": "thinking", "state": "UNKNOWN", "ran": False, "score": None,
               "floor": None, "detail": f"promote() instrument HALT (exit {code})",
               "halt_exit": code}

    verdict = result["verdict"]
    state = "PASS" if verdict == "PROMOTE" else "FAIL"
    floor: Dict[str, Any] = {}
    for name, pair in (result.get("pairs") or {}).items():
        floor[name] = {
            "band": ((pair.get("guard") or {}).get("band_call") or {}).get("band"),
            "p_threshold": (pair.get("pooled") or {}).get("p_threshold"),
        }
    floor["realised_heldout"] = (corpus_report or {}).get("realised_heldout")
    return {
        "leg": "thinking",
        "state": state,
        "ran": True,
        "score": (result.get("candidate") or {}).get("mean_s"),
        "floor": floor,
        "detail": f"promote() verdict={verdict}",
        "raw": result,
    }


# Rebindable module attributes -- the `--mock` / test injection seam, mirroring
# `teacher_ship_run.py`'s `SFT_STAGE`/`ARM_STAGE`.
BEHAVIOR_LEG_FN: Callable[..., Dict[str, Any]] = run_behavior_leg
VOICE_LEG_FN: Callable[..., Dict[str, Any]] = run_voice_leg
THINKING_LEG_FN: Callable[..., Dict[str, Any]] = run_thinking_leg


# ---------------------------------------------------------------------------
# triad_verdict -- D-01/D-02, the combiner. Never a bool.
# ---------------------------------------------------------------------------
def triad_verdict(legs: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """The D-01/D-02 combination rule, over this module's OWN `LEG_ORDER` -- a leg absent from
    `legs`, or whose `state` is not a member of `LEG_STATES`, is treated as UNKNOWN and named,
    never silently trusted. FAIL dominates UNKNOWN in the returned verdict string, but BOTH are
    named in `blocking_legs` (ordered by `LEG_ORDER`), because "which leg" is the actionable
    part. Returns `("PASS", [])` only when all three legs are PASS."""
    blocking: List[str] = []
    any_fail = False
    any_unknown = False
    for leg in LEG_ORDER:
        entry = legs.get(leg) if isinstance(legs, Mapping) else None
        state = entry.get("state") if isinstance(entry, Mapping) else None
        if state not in LEG_STATES:
            state = "UNKNOWN"
        if state == "FAIL":
            any_fail = True
            blocking.append(leg)
        elif state == "UNKNOWN":
            any_unknown = True
            blocking.append(leg)
    if any_fail:
        return "FAIL", blocking
    if any_unknown:
        return "UNKNOWN", blocking
    return "PASS", []


# ---------------------------------------------------------------------------
# run_triad -- the orchestration function: cheapest-first, short-circuit, budget HALT
# ---------------------------------------------------------------------------
def run_triad(behavior_args: Sequence[Any], voice_args: Sequence[Any],
             thinking_args: Sequence[Any], cap_gpu_h: float,
             costs: Optional[Dict[str, Any]] = None,
             leg_fns: Optional[Dict[str, Callable[..., Dict[str, Any]]]] = None,
             clock_factory: Optional[Callable[[], "BudgetClock"]] = None,
             ) -> Dict[str, Any]:
    """Run the three legs CHEAPEST FIRST (D-11: behavior, voice, thinking) and stop at the first
    leg that does not PASS. `BudgetClock.exceeded(cap_gpu_h)` is checked after every leg that
    actually ran; once exceeded, the run stops immediately and the returned `verdict` is forced
    to `UNKNOWN` regardless of what the legs individually said (D-14) -- `legs` itself still
    reports each leg's own true state, so a reader can distinguish 'the legs failed' from 'the
    budget ran out while the legs were still passing'.

    `leg_fns` lets a caller (`cmd_triad --mock`) inject doubles for THIS call only, without
    mutating the module-level `BEHAVIOR_LEG_FN`/`VOICE_LEG_FN`/`THINKING_LEG_FN` globals; a test
    may instead monkeypatch those globals directly. Both mechanisms are supported. `clock_factory`
    is the same seam for `BUDGET_CLOCK_FACTORY` -- `cmd_triad --mock` uses it to make the
    `budget.spent_gpu_h`/`wall_clock_s` fields reproducible (always `0.0`), which is what makes
    an UNEDITED `--mock ... --check` re-run byte-identical rather than drifting on real elapsed
    wall-clock time every call.
    """
    costs = costs if costs is not None else load_costs()
    leg_fns = leg_fns or {}

    def _leg_fn(leg: str) -> Callable[..., Dict[str, Any]]:
        if leg in leg_fns:
            return leg_fns[leg]
        if leg == "behavior":
            return BEHAVIOR_LEG_FN
        if leg == "voice":
            return VOICE_LEG_FN
        return THINKING_LEG_FN

    leg_call_args = {"behavior": tuple(behavior_args), "voice": tuple(voice_args),
                     "thinking": tuple(thinking_args)}

    clock = (clock_factory or BUDGET_CLOCK_FACTORY)()
    clock.start()

    legs: Dict[str, Any] = {}
    short_circuited_at: Optional[str] = None
    budget_halted = False
    budget_halted_leg: Optional[str] = None

    for leg in LEG_ORDER:
        if short_circuited_at is not None or budget_halted:
            legs[leg] = {
                "leg": leg, "state": "UNKNOWN", "ran": False, "score": None, "floor": None,
                "detail": (f"not run: {short_circuited_at or budget_halted_leg!r} did not "
                          f"clear first (D-11 short-circuit / D-14 budget halt)"),
                "reason": "short_circuit" if short_circuited_at else "budget_halt",
            }
            continue

        legs[leg] = _leg_fn(leg)(*leg_call_args[leg])

        if clock.exceeded(cap_gpu_h):
            budget_halted = True
            budget_halted_leg = leg
            continue

        if legs[leg].get("state") != "PASS":
            short_circuited_at = leg

    verdict, blocking_legs = triad_verdict(legs)
    if budget_halted:
        verdict = "UNKNOWN"
        blocking_legs = [budget_halted_leg] if budget_halted_leg else []

    if costs.get("schema") == "COSTS_FILE_ABSENT":
        cap_provenance: Any = "COSTS_FILE_ABSENT"
    else:
        cost_legs = costs.get("legs") or {}
        cap_provenance = [leg for leg in LEG_ORDER
                          if (cost_legs.get(leg) or {}).get("provenance") != "MEASURED"]

    cost_legs = costs.get("legs") or {}
    budget = {
        "cap_gpu_h": cap_gpu_h,
        "spent_gpu_h": clock.spent_gpu_h(),
        "wall_clock_s": clock.elapsed_s(),
        "halted": budget_halted,
        "cap_provenance": cap_provenance,
        "per_leg_cost_estimate": {leg: (cost_legs.get(leg) or {}).get("gpu_h_per_unit")
                                  for leg in LEG_ORDER},
    }

    return {
        "legs": legs,
        "verdict": verdict,
        "blocking_legs": blocking_legs,
        "short_circuited_at": short_circuited_at,
        "budget": budget,
    }


# ---------------------------------------------------------------------------
# build_record -- D-20 / SC7, the attributable promotion record
# ---------------------------------------------------------------------------
def _honest_limits(corpus_report: Optional[Dict[str, Any]]) -> List[str]:
    realised = (corpus_report or {}).get("realised_heldout")
    return [
        "This gate measures retention on each axis; it does not TRAIN the behavior axis -- "
        "that is a separate, deferred phase.",
        "A leg reported UNKNOWN blocks and is NOT evidence of a regression -- it means the "
        "instrument did not run.",
        "The voice leg is teacher-forced and carries NO sampling noise; the thinking leg's "
        "draws do, which is why it needs >=4 paired draws and the voice leg does not "
        "(D-08 AMENDED).",
        f"The realised held-out size for this record is {realised!r}, compared against the "
        "recipe's n=64 band (min_heldout=16); D-24 requires the realised band to be visible "
        "beside every verdict, not assumed equal to it.",
    ]


def build_record(dev_id: str, adapter: Path | str, corpus_report: Optional[Dict[str, Any]],
                 triad_result: Dict[str, Any], costs_source: Path | str,
                 ts: Optional[str] = None) -> Dict[str, Any]:
    """The D-20/SC7 record: every field an activation call site or a human auditor needs,
    attributable to its source and never defaulted. Written by `cmd_triad` INTO the adapter's
    own `v{version}` directory under `TRIAD_RECORD_NAME` (mirrors
    `teacher_ship_run.write_train_profile_marker`'s placement) -- `dispatcher_remote.
    sync_adapter_files` tars the WHOLE `v{version}` directory, so a file written there travels
    with the adapter through sync-back with zero new wiring (D-12).

    `corpus_sha256` reads either `corpus_report["corpus_sha256"]` or (the shape
    `teacher_ship_corpus.cmd_export` actually writes) `corpus_report["pairs_sha256"]`,
    tolerant of which report shape the caller passes.
    """
    legs = triad_result["legs"]
    verdict = triad_result["verdict"]
    blocking_legs = triad_result["blocking_legs"]
    short_circuited_at = triad_result["short_circuited_at"]
    budget = triad_result["budget"]

    adapter_path = Path(adapter)
    adapter_sha256 = (tsc._sha256_file(adapter_path / "adapter_model.safetensors")
                      if (adapter_path / "adapter_model.safetensors").is_file() else None)

    corpus_report = corpus_report or {}

    record: Dict[str, Any] = {
        "schema": TRIAD_RECORD_SCHEMA,
        "campaign": TRIAD_CAMPAIGN,
        "written_by": "teacher_triad_gates.build_record",
        "ts": ts or datetime.now(timezone.utc).isoformat(),
        "dev_id": dev_id,
        "adapter": str(adapter),
        "adapter_sha256": adapter_sha256,
        "n_train": corpus_report.get("n_train"),
        "corpus_sha256": corpus_report.get("corpus_sha256") or corpus_report.get("pairs_sha256"),
        "realised_heldout": corpus_report.get("realised_heldout"),
        "licensed": corpus_report.get("licensed"),
        "licensed_train_sizes": corpus_report.get("licensed_train_sizes"),
        "leg_order": list(LEG_ORDER),
        "legs": legs,
        "short_circuited_at": short_circuited_at,
        "verdict": verdict,
        "verdict_recomputed": verdict,
        "blocking_legs": blocking_legs,
        "budget": budget,
        "override": None,
        "activation_allowed": verdict == "PASS",
        "costs_source": str(costs_source),
        "honest_limits": _honest_limits(corpus_report),
    }
    record["record_sha256"] = record_sha256(record)
    return record


def record_sha256(record: Dict[str, Any]) -> str:
    """sha256 over `_dumps` of the record with `override`/`activation_allowed`/`record_sha256`
    stripped -- so an override can pin the record's MEASURED content without altering the very
    thing it pins (avoiding the chicken-and-egg problem of a hash that includes itself), and so
    the hash changes if and only if a leg's measured state or score changes (T-07-23)."""
    stripped = {k: v for k, v in record.items()
               if k not in ("override", "activation_allowed", "record_sha256")}
    return hashlib.sha256(_dumps(stripped).encode("utf-8")).hexdigest()


def _recompute_triad_verdict(record: Dict[str, Any]) -> str:
    """T-07-21: re-derive the verdict from the record's OWN per-leg `state`, over this MODULE's
    `LEG_ORDER` constant -- never the record's own (possibly trimmed) `leg_order`, and never by
    trusting the top-level `verdict` string. Hand-editing `verdict` to `"PASS"` on a record with
    a FAILing leg does not re-derive PASS; hand-editing it to `"FAIL"` on an all-PASS record does
    not re-derive FAIL either -- the SAME function, `triad_verdict`, derives both directions. A
    record with no `legs` object at all re-derives `"UNKNOWN"`."""
    legs = record.get("legs")
    legs = legs if isinstance(legs, dict) else {}
    verdict, _blocking = triad_verdict({leg: legs.get(leg) for leg in LEG_ORDER})
    return verdict


# ---------------------------------------------------------------------------
# validate_override / apply_override -- D-03, read-only use of teacher_approval
# ---------------------------------------------------------------------------
def validate_override(record: Dict[str, Any], approval: Mapping[str, Any]) -> Dict[str, Any]:
    """D-03: an override is a canonical `teacher_approval` record, pinned by sha256 to the
    EXACT record it overrides. Any problem `teacher_approval.validate` reports is a rejection,
    plus three bindings the shared schema does not itself express: `prereg_json_sha256` must
    equal this record's `record_sha256`; the leg named by `option_chosen` must be a member of
    the record's `blocking_legs`; and `question_context` must name both the leg and its score.

    This function contains no writer -- it reads `approval`, never mutates it, and creates
    nothing. `apply_override` is the only caller that mutates a triad RECORD (never the
    approval)."""
    options = tuple(f"override-{leg}" for leg in LEG_ORDER)
    problems: List[str] = list(ta.validate(approval, correction=False, gpu=True, options=options))

    option = approval.get(ta.OPTION)
    leg = (option.split("override-", 1)[1]
          if isinstance(option, str) and option.startswith("override-") else None)

    pinned = ta.resolve(approval, ta.PREREG_SHA)
    record_sha = record.get("record_sha256")
    if pinned.key is None:
        problems.append(f"{ta.PREREG_SHA} is missing from the approval")
    elif pinned.value != record_sha:
        problems.append(
            f"{ta.PREREG_SHA} {pinned.value!r} is pinned to a DIFFERENT record than this "
            f"record's record_sha256 {record_sha!r} -- an approval names the exact record it "
            f"overrides, never a lifted-and-replayed one (T-07-23)")

    blocking_legs = record.get("blocking_legs") or []
    if leg is None:
        problems.append(f"option_chosen {option!r} does not name one of {options!r}")
    elif leg not in blocking_legs:
        problems.append(
            f"option_chosen names leg {leg!r}, which is not one of the record's blocking_legs "
            f"{blocking_legs!r} -- an override may only name a leg that actually failed")

    leg_score = None
    if leg and isinstance(record.get("legs"), dict) and leg in record["legs"]:
        leg_score = (record["legs"][leg] or {}).get("score")
    qc = str(approval.get(ta.QUESTION_CONTEXT) or "")
    if leg is not None and (leg not in qc or str(leg_score) not in qc):
        problems.append(
            f"question_context must name both the leg ({leg!r}) and its score "
            f"({leg_score!r}); got {qc!r}")

    if problems:
        detail = "\n".join(problems) + "\n" + ta.ONE_WRITER_RULE + "\n" + ta.OWNER_NOTICE
        _log(f"[teacher_triad_gates] OVERRIDE INVALID (exit {EXIT_OVERRIDE_INVALID}): {detail}")
        return {"accepted": False, "exit": EXIT_OVERRIDE_INVALID, "leg": leg,
               "problems": problems, "detail": detail}

    return {
        "accepted": True, "exit": 0, "leg": leg, "problems": [],
        "detail": f"override accepted for leg {leg!r}",
        "approved_by": approval.get(ta.APPROVED_BY), "approved_utc": approval.get(ta.APPROVED_UTC),
        "approval_words": approval.get(ta.WORDS), "option_chosen": option,
        "prereg_json_sha256": pinned.value,
    }


def apply_override(record: Dict[str, Any], approval: Mapping[str, Any]) -> Dict[str, Any]:
    """Mutates `record` in place ONLY on acceptance: sets `override` and `activation_allowed`
    True, and never touches `verdict`/`verdict_recomputed` (T-07-26) -- a losing verdict stays
    losing and VISIBLY overridden, rather than hidden."""
    result = validate_override(record, approval)
    if result["accepted"]:
        record["override"] = {
            "leg": result["leg"],
            "leg_score": (record.get("legs", {}).get(result["leg"]) or {}).get("score"),
            "option_chosen": result["option_chosen"],
            "reason": approval.get("option_meaning") or approval.get(ta.WORDS),
            "approved_by": result["approved_by"],
            "approved_utc": result["approved_utc"],
            "approval_words": result["approval_words"],
            "prereg_json_sha256": result["prereg_json_sha256"],
        }
        record["activation_allowed"] = True
    return result


# ---------------------------------------------------------------------------
# require_triad_pass -- the ONE entry point every activation call site consults
# ---------------------------------------------------------------------------
def require_triad_pass(record_path: Path | str) -> Tuple[bool, str, List[str], str]:
    """`(allowed, verdict, blocking_legs, detail)`. A missing or malformed record reads as
    `(False, "UNKNOWN", ["record"], ...)` -- mirroring D-02 at the file-read layer, so "no gate
    record" reads as UNKNOWN-blocks and never as "no gate configured, allow" (T-07-24).

    A D-14 BUDGET HALT blocks UNCONDITIONALLY, even when every leg's own state is PASS and even
    when an override is present -- D-14 has no override escape hatch (unlike D-01/D-02, which
    D-03 explicitly carves one out for). This is checked BEFORE consulting any override.
    """
    path = Path(record_path)
    if not path.is_file():
        detail = f"record file {path} does not exist"
        _log(f"[teacher_triad_gates] RECORD INVALID (exit {EXIT_RECORD_INVALID}): {detail}")
        return False, "UNKNOWN", ["record"], detail
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        detail = f"record file {path} is not valid JSON"
        _log(f"[teacher_triad_gates] RECORD INVALID (exit {EXIT_RECORD_INVALID}): {detail}")
        return False, "UNKNOWN", ["record"], detail
    if not isinstance(record, dict) or not isinstance(record.get("legs"), dict):
        detail = f"record file {path} is not an object with a 'legs' object"
        _log(f"[teacher_triad_gates] RECORD INVALID (exit {EXIT_RECORD_INVALID}): {detail}")
        return False, "UNKNOWN", ["record"], detail

    budget = record.get("budget") or {}
    if budget.get("halted"):
        blocking = record.get("blocking_legs") or ["budget"]
        detail = (f"budget HALT: cap {budget.get('cap_gpu_h')!r} GPU-h exceeded while "
                 f"{blocking} was running (D-14) -- blocks unconditionally, no override "
                 f"escape hatch")
        return False, "UNKNOWN", blocking, detail

    verdict = _recompute_triad_verdict(record)
    legs = record["legs"]
    _pooled_verdict, blocking = triad_verdict({leg: legs.get(leg) for leg in LEG_ORDER})

    if verdict == "PASS":
        return True, "PASS", [], f"record {path} re-derived verdict PASS"

    override = record.get("override")
    if isinstance(override, dict) and override.get("leg") in blocking:
        detail = (f"verdict {verdict} blocked by {blocking}, but an override by "
                 f"{override.get('approved_by')!r} for leg {override.get('leg')!r} permits "
                 f"activation")
        return True, verdict, blocking, detail

    detail = f"verdict {verdict} blocked by {blocking}, no valid override present"
    return False, verdict, blocking, detail


# ---------------------------------------------------------------------------
# cmd_stamp_exit -- D-14, the journal-read
# ---------------------------------------------------------------------------
_EXIT_LINE_RE = re.compile(r"\[teacher_triad_gates\] EXIT (\d+) ")


def _journal_entries(text: str) -> List[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return [e for e in parsed if isinstance(e, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    entries: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _true_exit_from_journal(entries: Sequence[Dict[str, Any]]) -> Optional[int]:
    """The LAST line matching the gate's own canonical `[teacher_triad_gates] EXIT <code> `
    form -- never `ExecMainStatus`, which reads a misleading 0 after `systemd-run --collect`."""
    found: Optional[int] = None
    for entry in entries:
        message = str(entry.get("MESSAGE") or "")
        m = _EXIT_LINE_RE.search(message)
        if m:
            found = int(m.group(1))
    return found


def cmd_stamp_exit(args: argparse.Namespace) -> int:
    """`stamp-exit --record R (--unit U | --journal-json F)`. Writes `budget.true_exit_code`
    and `budget.exit_code_source` INTO the record. When no matching journal line is found,
    writes `null` / `"UNKNOWN"` -- never 0 and never `"ExecMainStatus"`. The recorded defect
    this closes: after `systemd-run --collect`, `ExecMainStatus` reads a misleading 0, and a
    real BUDGET HALT has already been misread as clean once in this repo because of it -- the
    true code lives only in the journal."""
    record_path = Path(args.record)
    record = json.loads(record_path.read_text(encoding="utf-8"))

    if args.journal_json:
        text = Path(args.journal_json).read_text(encoding="utf-8")
    elif args.unit:
        import subprocess  # noqa: PLC0415 -- lazy, only touched by the real (non-test) path.
        proc = subprocess.run(["journalctl", "--unit", args.unit, "--output", "json"],
                             capture_output=True, text=True, check=False)
        text = proc.stdout
    else:
        text = ""

    true_exit = _true_exit_from_journal(_journal_entries(text))

    record.setdefault("budget", {})
    if true_exit is not None:
        record["budget"]["true_exit_code"] = true_exit
        record["budget"]["exit_code_source"] = "journal"
    else:
        record["budget"]["true_exit_code"] = None
        record["budget"]["exit_code_source"] = "UNKNOWN"

    _write(record_path, record)
    print(f"[teacher_triad_gates] stamped true_exit_code="
         f"{record['budget']['true_exit_code']} source={record['budget']['exit_code_source']}")
    return 0


# ---------------------------------------------------------------------------
# CLI -- triad / activate-guard / stamp-exit
# ---------------------------------------------------------------------------
def _load_json_or_none(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_draws(paths: Optional[Sequence[str]]) -> Optional[List[Dict[str, Any]]]:
    if not paths:
        return None
    out: List[Dict[str, Any]] = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
        out.extend(json.loads(f.read_text(encoding="utf-8")) for f in files)
    return out


def _make_mock_leg_fn(leg: str, state: str) -> Callable[..., Dict[str, Any]]:
    def _fn(*_a: Any, **_kw: Any) -> Dict[str, Any]:
        return {"leg": leg, "state": state, "ran": True, "score": None, "floor": None,
               "detail": f"--mock canned state {state}"}
    return _fn


class _MockClock:
    """A deterministic `BudgetClock` substitute for `--mock`: `elapsed_s()`/`spent_gpu_h()` are
    always `0.0`, so an unedited `--mock ... --check` re-run is byte-identical rather than
    drifting on real elapsed wall-clock time every call. `--mock` is meant to be fully
    reproducible; a live clock inside it would defeat that."""

    def start(self) -> None:
        pass

    def elapsed_s(self) -> float:
        return 0.0

    def spent_gpu_h(self) -> float:
        return 0.0

    def exceeded(self, cap_gpu_h: float) -> bool:
        return self.spent_gpu_h() > cap_gpu_h


def cmd_triad(args: argparse.Namespace) -> int:
    costs = load_costs(args.costs)
    costs_source = args.costs or str(COSTS_PATH)
    corpus_report = _load_json_or_none(args.corpus_report)
    clock_factory = None

    if args.mock:
        behavior_args: Sequence[Any] = ()
        voice_args: Sequence[Any] = ()
        thinking_args: Sequence[Any] = ()
        leg_fns = {
            "behavior": _make_mock_leg_fn("behavior", args.mock_behavior_state),
            "voice": _make_mock_leg_fn("voice", args.mock_voice_state),
            "thinking": _make_mock_leg_fn("thinking", args.mock_thinking_state),
        }
        clock_factory = _MockClock
    else:
        behavior_base = rtrc.load(args.behavior_base) if args.behavior_base else []
        behavior_candidate = rtrc.load(args.behavior_candidate) if args.behavior_candidate else []
        behavior_args = (behavior_base, behavior_candidate)

        voice_floor = _load_json_or_none(args.voice_floor)
        voice_heldout_report = _load_json_or_none(args.voice_heldout_report)
        voice_args = (args.voice_candidate, args.voice_incumbent, args.voice_stock,
                     voice_floor, voice_heldout_report)

        recipe = tsc.load_recipe(args.recipe)
        thinking_args = (_load_draws(args.thinking_candidate), _load_draws(args.thinking_incumbent),
                        _load_draws(args.thinking_retrieval), recipe, args.active_adapter,
                        corpus_report)
        leg_fns = None

    result = run_triad(behavior_args, voice_args, thinking_args, args.cap_gpu_h, costs,
                       leg_fns=leg_fns, clock_factory=clock_factory)

    # `--check` byte-compares against an EXISTING file (rk8 anomaly 1's convention). Reusing
    # that file's own `ts` (when present) rather than stamping a fresh `datetime.now()` is what
    # makes an unedited re-run reproduce byte-for-byte -- otherwise `--check` could never pass
    # even without an edit, since every invocation would carry a different timestamp.
    ts = None
    if args.check:
        existing_path = Path(args.out)
        if existing_path.is_file():
            try:
                ts = json.loads(existing_path.read_text(encoding="utf-8")).get("ts")
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                ts = None

    record = build_record(args.dev_id, args.adapter, corpus_report, result, costs_source, ts=ts)

    override_result: Optional[Dict[str, Any]] = None
    if args.approval:
        approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
        override_result = apply_override(record, approval)

    rc = report_or_check(args.out, record, args.check, "triad")
    if rc:
        _exit_line(rc, f"--check mismatch writing {args.out}")
        return rc

    if override_result is not None and not override_result["accepted"]:
        _exit_line(EXIT_OVERRIDE_INVALID, override_result["detail"])
        return EXIT_OVERRIDE_INVALID

    if record["budget"]["halted"]:
        _exit_line(EXIT_BUDGET_HALT,
                  f"cap {record['budget']['cap_gpu_h']} GPU-h exceeded while "
                  f"{record['blocking_legs']} was running")
        return EXIT_BUDGET_HALT
    if record["verdict"] == "PASS":
        _exit_line(0, "verdict PASS")
        return 0
    if record["activation_allowed"]:
        _exit_line(0, f"verdict {record['verdict']} overridden -- activation allowed")
        return 0
    if record["verdict"] == "FAIL":
        _exit_line(EXIT_LEG_FAIL, f"blocking legs {record['blocking_legs']}")
        return EXIT_LEG_FAIL
    _exit_line(EXIT_LEG_UNKNOWN, f"blocking legs {record['blocking_legs']}")
    return EXIT_LEG_UNKNOWN


def cmd_activate_guard(args: argparse.Namespace) -> int:
    allowed, verdict, blocking, detail = require_triad_pass(args.record)

    if args.approval and not allowed and blocking != ["record"]:
        record = json.loads(Path(args.record).read_text(encoding="utf-8"))
        approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
        result = validate_override(record, approval)
        if not result["accepted"]:
            _exit_line(EXIT_OVERRIDE_INVALID, result["detail"])
            return EXIT_OVERRIDE_INVALID
        allowed = True
        detail = result["detail"]

    if blocking == ["record"] and verdict == "UNKNOWN":
        _exit_line(EXIT_RECORD_INVALID, detail)
        return EXIT_RECORD_INVALID
    if allowed:
        _exit_line(0, detail)
        return 0
    if verdict == "FAIL":
        _exit_line(EXIT_LEG_FAIL, detail)
        return EXIT_LEG_FAIL
    _exit_line(EXIT_LEG_UNKNOWN, detail)
    return EXIT_LEG_UNKNOWN


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 7 plan 07-05: the triad promotion gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("triad")
    p.add_argument("--dev-id", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--cap-gpu-h", type=float, required=True)
    p.add_argument("--costs", default=None)
    p.add_argument("--corpus-report", default=None)
    p.add_argument("--behavior-base", default=None)
    p.add_argument("--behavior-candidate", default=None)
    p.add_argument("--voice-candidate", type=float, default=None)
    p.add_argument("--voice-incumbent", type=float, default=None)
    p.add_argument("--voice-stock", type=float, default=None)
    p.add_argument("--voice-floor", default=None)
    p.add_argument("--voice-heldout-report", default=None)
    p.add_argument("--thinking-candidate", nargs="+", default=None)
    p.add_argument("--thinking-incumbent", nargs="+", default=None)
    p.add_argument("--thinking-retrieval", nargs="+", default=None)
    p.add_argument("--active-adapter", default=None)
    p.add_argument("--recipe", default=str(tsc.RECIPE_PATH))
    p.add_argument("--approval", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-behavior-state", default="PASS", choices=LEG_STATES)
    p.add_argument("--mock-voice-state", default="PASS", choices=LEG_STATES)
    p.add_argument("--mock-thinking-state", default="PASS", choices=LEG_STATES)
    p.set_defaults(func=cmd_triad)

    p = sub.add_parser("activate-guard")
    p.add_argument("--record", required=True)
    p.add_argument("--approval", default=None)
    p.set_defaults(func=cmd_activate_guard)

    p = sub.add_parser("stamp-exit")
    p.add_argument("--record", required=True)
    p.add_argument("--unit", default=None)
    p.add_argument("--journal-json", default=None)
    p.set_defaults(func=cmd_stamp_exit)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
