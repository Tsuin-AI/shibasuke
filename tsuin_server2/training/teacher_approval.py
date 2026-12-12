"""The canonical approval-record schema, one validator for the WRITER, one reader for the GATE.

WHY THIS MODULE EXISTS
======================
Approval records were hand-written per campaign with no shared schema, and each campaign's gate
invented its own key names. That cost two live halts on 2026-09-21, both traceable to the
ORCHESTRATOR writing a key the GATE did not read:

  * **260921-cmx** -- the record carried the decision in full but no ``option_chosen``;
    ``run-cmx.sh`` step 0c HALTed exit 2. The executor correctly REFUSED to repair it and handed
    it back; the orchestrator repaired it (29bb282).
  * **260921-g0a** -- the record carried the user's words under ``approval_text``;
    ``teacher_g0a_gates.approval_report`` reads ``approval_words``; the gate HALTed exit 5. That
    executor repaired the approval record itself and then ran on it (23619b1) -- benign in
    content, but the exact action the other executor had refused an hour earlier.

Two root causes, both fixed here: (1) no canonical schema, so writer and reader disagreed on key
names -- fixed by :data:`ALIASES` plus :func:`validate`; (2) no shared rule about WHO may repair
a malformed approval -- fixed by :data:`ONE_WRITER_RULE`, which every halt message now carries.

THE ONE-WRITER RULE
===================
An EXECUTOR may not write or repair an approval record. The ORCHESTRATOR does. Not even a key
name that changes no word, no option, no cap, no box and no sha: an agent that repairs its own
approval gate has approved its own run. This module therefore has NO writer -- it can read,
validate and refuse, and nothing in it can create or mutate an approval file.
[[approval-belongs-to-its-own-gate]]

THE CANONICAL SCHEMA (``teacher-approval/1``)
=============================================
A record is the base object in ``<quick_dir>/<campaign>-APPROVAL.json``; each entry of
``corrections[]`` is a record of the SAME shape (a post-data correction gets its OWN approval,
never the first one's).

======================= ========= =============================================================
key                     required  meaning
======================= ========= =============================================================
``task``                base      the campaign id, e.g. ``"260921-cmx"``
``checkpoint``          base      which checkpoint these words answer, e.g. ``"T3 (live GPU)"``
``approval_words``      GATE      the user's VERBATIM words. Never a paraphrase.
``option_chosen``       GATE      the option the words select. No aliases -- see below.
``option_meaning``      -         what that option buys, in the orchestrator's words
``prereg_json_sha256``  GATE      sha256 of the prereg JSON those words were spoken against
``prereg_md_sha256``    -         sha256 of the prereg markdown
``cap_gpu_h``           gpu       the spend cap the words license
``box``                 gpu       the box the words license
``approved_by``         base      who relayed the decision, e.g. ``"user (relayed by orch...)"``
``approved_utc``        base      when the user said it
``recorded_utc``        -         when the orchestrator wrote it down
``question_context``    base      what the user was shown before answering
``corrections``         base      list of records of this same shape; ``[]`` when there are none
``schema_version``      -         ``"teacher-approval/1"`` on records reconciled to this schema
======================= ========= =============================================================

"GATE" = :func:`load_and_gate` HALTs without it. "base"/"gpu" = :func:`validate` reports it at
WRITE time (``gpu=False`` drops the cap/box requirement for a campaign that spends no GPU).

THE ALIAS DECISION
==================
Deliberate, and split by side:

  * the READER (:func:`load_and_gate`) **accepts a closed, documented alias table** and
    **reports every alias it used** in ``warnings`` and ``aliases_used``. It never coerces
    silently, and it never invents a spelling that is not in :data:`ALIASES`.
  * the WRITER (:func:`validate`) **rejects** an alias-only record: a NEW record must use the
    canonical key. So history stays readable while new records converge.
  * a canonical key and an alias that hold DIFFERENT values is a CONFLICT and HALTs on both
    sides. Nothing guesses which one the user actually said.
  * ``option_chosen`` has NO aliases, deliberately. Every campaign that ever recorded an option
    spelled it ``option_chosen`` (rk8, cfq, t4c, twn, cmx, g0a); inventing alternates for a
    field that has never varied would only create the disagreement this module exists to end.

A record missing the user's actual words, or missing the option, HALTs -- alias or no alias.

WHAT HISTORY SPELLED (finished campaigns are NOT rewritten; they are history)
============================================================================
  * words: ``approval_text`` (jo2, d1r, q8i, mkg, njk, rk8, cfq, t4c, twn, cmx, g0a),
    ``approval_words`` (g0a), ``user_choice_verbatim`` (jo2 + njk corrections),
    ``orchestrators_decision_verbatim`` (njk corrections[5]).
  * option: ``option_chosen`` (rk8, cfq, t4c, twn, cmx, g0a); absent entirely in
    jo2/d1r/q8i/mkg/njk, whose approvals were free-text and whose gates never read an option.
  * prereg json sha: ``prereg_json_sha256`` (most), ``prereg_sha256`` (cmx),
    ``corrected_prereg_json_sha256`` (jo2/njk/t4c corrections).
  * prereg md sha: ``prereg_md_sha256``, ``corrected_prereg_md_sha256`` (corrections).
  * timestamps: ``approved_at_utc`` / ``approved_utc`` / ``dated_utc`` (corrections);
    ``recorded_at_utc`` / ``recorded_utc``.
  * oc5 recorded no approval file at all.

GPU-free, torch-free, network-free, and it writes nothing anywhere.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

SCHEMA_VERSION = "teacher-approval/1"
GATE_NAME = "APPROVAL"
DEFAULT_EXIT = 5

# --- canonical key names -------------------------------------------------------------------
WORDS = "approval_words"
OPTION = "option_chosen"
PREREG_SHA = "prereg_json_sha256"
PREREG_MD_SHA = "prereg_md_sha256"
CAP = "cap_gpu_h"
BOX = "box"
APPROVED_BY = "approved_by"
APPROVED_UTC = "approved_utc"
RECORDED_UTC = "recorded_utc"
TASK = "task"
CHECKPOINT = "checkpoint"
QUESTION_CONTEXT = "question_context"
CORRECTIONS = "corrections"

#: The CLOSED alias table. Canonical -> the historical spellings the reader accepts (and
#: reports). Nothing outside this table is ever accepted, and ``option_chosen`` is absent on
#: purpose: it has only ever had one spelling.
ALIASES: Dict[str, Tuple[str, ...]] = {
    WORDS: ("approval_text", "user_choice_verbatim", "orchestrators_decision_verbatim"),
    PREREG_SHA: ("prereg_sha256", "corrected_prereg_json_sha256"),
    PREREG_MD_SHA: ("corrected_prereg_md_sha256",),
    APPROVED_UTC: ("approved_at_utc", "dated_utc"),
    RECORDED_UTC: ("recorded_at_utc",),
}

#: What :func:`load_and_gate` HALTs without.
GATE_REQUIRED: Tuple[str, ...] = (WORDS, OPTION, PREREG_SHA)
#: What :func:`validate` additionally asks of a NEW base record.
SCHEMA_REQUIRED_BASE: Tuple[str, ...] = (TASK, CHECKPOINT, WORDS, OPTION, PREREG_SHA,
                                         APPROVED_BY, APPROVED_UTC, QUESTION_CONTEXT)
#: What :func:`validate` asks of a correction (it inherits ``task``/``checkpoint`` from base).
SCHEMA_REQUIRED_CORRECTION: Tuple[str, ...] = (WORDS, OPTION, PREREG_SHA, APPROVED_BY,
                                               APPROVED_UTC, QUESTION_CONTEXT)
#: Added to both when the campaign spends GPU.
SCHEMA_REQUIRED_GPU: Tuple[str, ...] = (CAP, BOX)

#: The rule, in one place, so the next agent does not have to infer it from a test in another
#: campaign's suite. The second sentence is the guard ported VERBATIM from
#: ``tsuin_server2/tests/test_run_cmx_resume.py``.
ONE_WRITER_RULE = (
    "An EXECUTOR may not write or repair an approval record; the ORCHESTRATOR does. "
    "A committed guard: the executor did not, and may not, write this approval."
)

#: The owner paragraph every halt message carries.
OWNER_NOTICE = (
    "OWNER: the ORCHESTRATOR must repair this record -- it is the orchestrator's record of what "
    "the user said. An EXECUTOR may NOT write, repair, or add a key to an approval record, not "
    "even a key name that changes no word, no option, no cap, no box and no sha, because an "
    "agent that repairs its own approval gate has approved its own run. Hand this back to the "
    "orchestrator and stop. NO GPU work may start until the repaired record is committed."
)


class Resolved(NamedTuple):
    """One canonical field, resolved through the alias table."""
    canonical: str
    key: Optional[str]      # the key the value actually came from, or None if absent
    value: Any
    alias: bool             # True when ``key`` is a legacy spelling
    conflict: Optional[str]  # set when canonical and alias disagree


def _sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return str(p)


def _present(record: Mapping[str, Any], key: str) -> bool:
    """Present means the key is THERE, blank or not.

    A blank canonical key must NOT fall through to a legacy alias: "the words are empty" and
    "the words are under the old name" are different defects with different repairs, and a
    silent fall-through would report the wrong one.
    """
    return key in record and record.get(key) is not None


def resolve(record: Mapping[str, Any], canonical: str) -> Resolved:
    """Resolve one canonical field through the CLOSED alias table.

    Canonical wins when both are present and agree. When they DISAGREE nothing is guessed --
    ``conflict`` is set and every caller treats that as a halt.
    """
    keys = (canonical, *ALIASES.get(canonical, ()))
    found = [k for k in keys if _present(record, k)]
    if not found:
        return Resolved(canonical, None, None, False, None)
    values = {k: record[k] for k in found}
    distinct = {json.dumps(v, sort_keys=True, default=str) for v in values.values()}
    conflict = None
    if len(distinct) > 1:
        conflict = (f"{canonical} is recorded under {len(found)} keys that DISAGREE: "
                    + "; ".join(f"{k}={values[k]!r}" for k in found)
                    + f". Nothing guesses which the user said -- keep {canonical!r} and delete "
                      f"the other.")
    key = found[0]
    return Resolved(canonical, key, record[key], key != canonical, conflict)


def canonical_view(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The record as the canonical schema sees it, plus the bookkeeping of how it got there.

    ``aliases_used`` and ``conflicts`` are always present, so a caller that forgets to look at
    them still carries them into whatever it writes.
    """
    view: Dict[str, Any] = {}
    aliases_used: List[Dict[str, str]] = []
    conflicts: List[str] = []
    fields = (TASK, CHECKPOINT, WORDS, OPTION, "option_meaning", PREREG_SHA, PREREG_MD_SHA,
              CAP, BOX, APPROVED_BY, APPROVED_UTC, RECORDED_UTC, QUESTION_CONTEXT)
    for f in fields:
        r = resolve(record, f)
        view[f] = r.value
        if r.alias and r.key:
            aliases_used.append({"canonical": f, "found_under": r.key})
        if r.conflict:
            conflicts.append(r.conflict)
    view["aliases_used"] = aliases_used
    view["conflicts"] = conflicts
    view["schema_version"] = record.get("schema_version")
    return view


def validate(record: Mapping[str, Any], *, correction: bool = False, gpu: bool = True,
             options: Optional[Iterable[str]] = None, recurse: bool = True) -> List[str]:
    """WRITE-time check. Returns the list of problems; empty means the record is canonical.

    Stricter than the gate on purpose: the gate must still read the records history already
    wrote, while a NEW record has no excuse for a legacy spelling. An alias-only field is a
    problem here and a warning there, and that asymmetry is the whole alias decision.
    """
    problems: List[str] = []
    if not isinstance(record, Mapping):
        return [f"an approval record must be a JSON object, got {type(record).__name__}"]

    required = list(SCHEMA_REQUIRED_CORRECTION if correction else SCHEMA_REQUIRED_BASE)
    if gpu:
        required += list(SCHEMA_REQUIRED_GPU)

    for field in required:
        r = resolve(record, field)
        if r.conflict:
            problems.append(r.conflict)
            continue
        if r.key is None:
            alts = ALIASES.get(field, ())
            hint = (f" (accepted legacy spellings on the READ side, which a NEW record may not "
                    f"use: {', '.join(alts)})") if alts else ""
            problems.append(f"{field} is missing{hint}")
        elif r.alias:
            problems.append(
                f"{field} is recorded under the legacy key {r.key!r}. A new record writes "
                f"{field!r}; the reader accepts {r.key!r} only so history stays readable.")

    words = resolve(record, WORDS)
    if words.key is not None and not str(words.value).strip():
        problems.append(f"{WORDS} is empty -- the user's own words are the record")

    opt = record.get(OPTION)
    if opt is not None and options is not None and opt not in set(options):
        problems.append(f"{OPTION} {opt!r} is not one of {sorted(set(options))}")

    sha = resolve(record, PREREG_SHA)
    if sha.key is not None and not (isinstance(sha.value, str) and len(sha.value) == 64):
        problems.append(f"{PREREG_SHA} {sha.value!r} is not a 64-hex sha256")

    if not correction:
        corr = record.get(CORRECTIONS)
        if corr is None:
            problems.append(f"{CORRECTIONS} is missing -- write [] when there are none, so a "
                            f"record with no corrections is distinguishable from one that "
                            f"forgot to carry them")
        elif not isinstance(corr, list):
            problems.append(f"{CORRECTIONS} must be a list, got {type(corr).__name__}")
        elif recurse:
            for i, c in enumerate(corr):
                for p in validate(c, correction=True, gpu=gpu, options=options, recurse=False):
                    problems.append(f"corrections[{i}]: {p}")
    return problems


def select_record(approval: Mapping[str, Any], prereg_sha: Optional[str]
                  ) -> Tuple[Mapping[str, Any], str]:
    """Pick the record whose pinned prereg sha IS the prereg on disk.

    The base approval is pinned to the prereg as first written; a post-data correction is
    pinned to the CORRECTED prereg and carries its own words. Falling back to the base record
    when nothing matches is deliberate: the caller still gets a record to report a sha mismatch
    AGAINST, instead of a bare "no record" that says nothing about what went wrong.
    """
    if prereg_sha is not None:
        if resolve(approval, PREREG_SHA).value == prereg_sha:
            return approval, "the base approval"
        for i, c in enumerate(approval.get(CORRECTIONS) or []):
            if isinstance(c, Mapping) and resolve(c, PREREG_SHA).value == prereg_sha:
                return c, f"corrections[{i}]"
    return approval, "the base approval"


def halt_message(report: Mapping[str, Any]) -> str:
    """The halt text: WHICH key, WHO must fix it, and who may not. Named fix, named owner."""
    lines = [f"[approval] HALT (exit {report.get('exit', DEFAULT_EXIT)}): the approval record "
             f"for {report.get('campaign')} is malformed or does not match this prereg.",
             f"  file:   {report.get('approval_path')}"]
    if report.get("source"):
        lines.append(f"  record: {report['source']}")
    for f in report.get("failures") or []:
        lines.append(f"  - {f}")
    for w in report.get("warnings") or []:
        lines.append(f"  ~ {w}")
    lines.append(OWNER_NOTICE)
    return "\n".join(lines)


def load_and_gate(quick_dir: Path | str,
                  campaign: str,
                  prereg_path: Optional[Path | str] = None,
                  *,
                  approval_path: Optional[Path | str] = None,
                  options: Optional[Iterable[str]] = None,
                  require_box: Optional[str] = None,
                  require: Sequence[str] = (),
                  exit_code: int = DEFAULT_EXIT) -> Dict[str, Any]:
    """READ-time gate. Returns the canonical view of the approval, and whether it licenses work.

    It HALTs -- never raises -- so a runner can print the reason and exit. It writes nothing.

    ``require`` names extra keys the campaign's own licence needs (cmx's ``approves_resume``
    and ``approves_drop_a4``, say); each missing one is a gate failure, not a warning.
    """
    quick_dir = Path(quick_dir)
    approval_path = Path(approval_path) if approval_path else quick_dir / f"{campaign}-APPROVAL.json"
    prereg_sha = _sha256_file(prereg_path) if prereg_path else None

    base: Dict[str, Any] = {
        "schema": SCHEMA_VERSION, "campaign": campaign, "gate": GATE_NAME,
        "approval_path": _rel(approval_path), "prereg_sha256": prereg_sha,
        "one_writer_rule": ONE_WRITER_RULE,
    }

    if not approval_path.is_file():
        rep = dict(base, **{
            "pass": False, "exit": exit_code, "reason": "no_approval_file", "source": None,
            "failures": [f"{_rel(approval_path)} does not exist"], "warnings": [],
            "aliases_used": [], "approval": None, "record": None,
            WORDS: None, OPTION: None, CAP: None, BOX: None, "approval_prereg_sha256": None,
            "msg": (f"{_rel(approval_path)} does not exist. NO GPU work happens before a "
                    f"committed approval carrying the user's VERBATIM words and the sha256 of "
                    f"the prereg those words were spoken against. " + OWNER_NOTICE),
        })
        rep["halt_message"] = halt_message(rep)
        return rep

    approval = _load_json(approval_path)
    if not isinstance(approval, Mapping):
        rep = dict(base, **{
            "pass": False, "exit": exit_code, "reason": "approval_is_malformed", "source": None,
            "failures": [f"the approval file is not a JSON object "
                         f"(got {type(approval).__name__})"],
            "warnings": [], "aliases_used": [], "approval": approval, "record": None,
            WORDS: None, OPTION: None, CAP: None, BOX: None, "approval_prereg_sha256": None,
            "msg": None,
        })
        rep["halt_message"] = halt_message(rep)
        return rep

    record, source = select_record(approval, prereg_sha)
    view = canonical_view(record)
    failures: List[str] = []
    warnings: List[str] = []

    for c in view["conflicts"]:
        failures.append(f"{source}: {c}")

    words = view[WORDS]
    words_key = resolve(record, WORDS).key
    if words_key is None:
        alts = ", ".join(ALIASES[WORDS])
        failures.append(f"{WORDS} is missing -- the user's VERBATIM words are the record "
                        f"(canonical key {WORDS!r}; accepted legacy spellings: {alts})")
    elif not str(words).strip():
        failures.append(f"{WORDS} is empty -- the user's own words are the record")

    option = view[OPTION]
    if option is None:
        failures.append(f"{OPTION} is missing -- the words must name WHICH option they chose "
                        f"(no aliases: {OPTION!r} is the only spelling)")
    elif options is not None and option not in set(options):
        failures.append(f"{OPTION} {option!r} is not one of {sorted(set(options))}")

    pinned = view[PREREG_SHA]
    if prereg_sha is not None and pinned != prereg_sha:
        n_corr = len(approval.get(CORRECTIONS) or [])
        extra = (f" ({n_corr} correction approval(s) are recorded, none of them against this "
                 f"sha -- a POST-DATA correction requires its OWN approval carrying the user's "
                 f"verbatim words)") if n_corr else ""
        failures.append(f"{PREREG_SHA} {pinned!r} != the on-box prereg {prereg_sha!r}{extra}")

    if require_box is not None and require_box not in str(view[BOX] or ""):
        failures.append(f"the approved box is {view[BOX]!r}, not {require_box}")

    for key in require:
        if not record.get(key):
            failures.append(f"{source} does not carry {key}: true")

    for used in view["aliases_used"]:
        warnings.append(f"{source} spells {used['canonical']!r} as the legacy "
                        f"{used['found_under']!r}; the reader accepted it and says so here "
                        f"rather than coercing it silently")

    schema_problems = validate(record, correction=(source != "the base approval"),
                               gpu=(view[CAP] is not None or view[BOX] is not None),
                               options=options, recurse=False)
    for p in schema_problems:
        if not any(p in f for f in failures):
            warnings.append(f"schema: {p}")

    rep = dict(base, **{
        "pass": not failures, "exit": 0 if not failures else exit_code,
        "reason": "ok" if not failures else ("approval_does_not_match_this_prereg"
                                             if any(PREREG_SHA in f for f in failures)
                                             else "approval_is_malformed"),
        "source": source, "failures": failures, "warnings": warnings,
        "aliases_used": view["aliases_used"], "approval": approval, "record": view,
        WORDS: words, OPTION: option, CAP: view[CAP], BOX: view[BOX],
        "approval_prereg_sha256": pinned, "msg": None,
    })
    rep["halt_message"] = None if not failures else halt_message(rep)
    return rep
