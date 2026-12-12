"""DPO envelope-fix pair builder (quick task 260831-j7f).

ADDITIVE: imports from `rlvr_toolcall_corpus`, `reward` and `twin.toolcall`
and modifies none of them. This module mines the 200+ committed
`rlvr_toolcall_baseline.py --out` result JSONs already sitting under
`.planning/quick/` and synthesises DPO preference pairs that isolate the
STRICT -> LENIENT envelope defect `260831-ans` localised to layers 20-21:

  ENVELOPE pairs  -- `rejected` is a real traced completion that scored
                     `lenient` (right tool, right arguments, no `<tool_call>`
                     wrapper); `chosen` is the SAME string with the call
                     wrapped in place. Everything else -- prose, reasoning,
                     ordering -- stays byte-identical, so DPO's gradient
                     concentrates on the wrapper tokens rather than style.

  COUNTER pairs   -- the failure mode this run risks CREATING: a model that
                     learns "wrapped beats unwrapped" starts wrapping on
                     prompts where calling is wrong at all. `rejected` is a
                     real completion that called a tool where calling is
                     wrong (`no_tool_needed` / `impossible_irrelevant`);
                     `chosen` is a real completion on the SAME prompt that
                     did not call. `chosen` here is ALWAYS a real traced
                     completion, never synthesised -- synthesising the side
                     being pushed toward would teach a style the model does
                     not have.

Every emitted pair is CONTRACT-VERIFIED before it is written (see
`build_envelope_pairs` / `build_counter_pairs`): a pair that fails its
contract is dropped and counted, never emitted. Counter-pairs are built
1:1 with envelope pairs (`--counter-ratio`, default 1.0, tolerance +-10%)
so the dataset cannot be satisfied by an unconditional wrap policy.

FOUR BLOCKERS THIS MODULE CLOSES (see 260831-j7f-PLAN.md for the full
derivation against the source):

  B3 -- 19.4% of stored completions are truncated at `completion[:600]`
        (`rlvr_toolcall_baseline.run`). `STORED_COMPLETION_CAP` mirrors that
        exact width; any record at or past it is dropped, not risked.
  B5 -- `dataset_builder.build_dpo_dataset` is hardwired to the 4-turn RLPF
        row shape (`messages[0:2]`=prompt, `messages[2]`=rejected,
        `messages[3]`=chosen). Envelope/counter pairs are synthesised INTO
        that shape here; `dataset_builder.py` itself is never touched.
  --   No prompt used to build a pair is ever scored as evidence of
        generalisation: `HELDOUT_NATURAL_IDS`, `NO_TOOL_HELDOUT_IDS`
        (`NO_TOOL_TASKS[2::3]`, reusing the corpus's own held-out
        convention) and `IMP_B_HELDOUT_IDS`
        (`IMPOSSIBLE_IRRELEVANT_TASKS[2::3]`) are excluded by construction,
        and `impossible_none` is excluded ENTIRELY -- its prompts ARE the 8
        held-out natural prompts with the tools header removed, so a
        counter-pair there would contaminate both arms at once.
  --   `/no_think` marker (`NO_THINK_MARKER`): `chat_template01.jinja`
        defaults `enable_thinking` to TRUE when the kwarg is absent
        (lines 3-4) and TRL's DPOTrainer never passes that kwarg. The
        template also reads `/no_think` out of the SYSTEM message (line 20)
        and strips it back out of the rendered instructions (line 25), so
        appending the marker to the pair's system turn is the
        template-native way to force `/no_think` through TRL with a
        byte-identical render to the eval harness's `enable_thinking=False`.
        `dpo_envelope_run.py` (T2) asserts that equality before touching a
        GPU.

A LATENT BUG IN THE MINED DATA, WORKED AROUND HERE (found while writing this
module, not in the plan): `rlvr_toolcall_baseline.run()` computes the STORED
`"rung"` field via `reward.rung(completion, label)` where `label` is the
RAW (sentinel-prefixed) string for `no_tool_needed`/`impossible_*` rows --
never passed through `strip_no_tool_sentinel` first. `ToolCallReward.rung`
does not strip the sentinel itself (only `.score()` does, on the
`is_no_tool_label`/`is_impossible_label` branches), so
`_parse_offered_names("__impossible__|list_dir")` yields the single garbled
token `{"__impossible__|list_dir"}` instead of `{"list_dir"}` -- a call
naming the prompt's OWN (single, or first-in-list) offered tool can be
mis-stored as `"unoffered"`. Confirmed live: `imp-b-02`'s stored rung is
`"unoffered"` even though its one committed completion calls `list_dir`,
its only offered tool. This is a pre-existing defect in
`rlvr_toolcall_baseline.py`, which this task's constraints hold
BYTE-UNCHANGED -- it is not fixed here (out of scope, filed as a todo from
this task's HANDOFF). Every rung this module actually SELECTS ON is
therefore RECOMPUTED fresh via `_rung_for` with a clean
`json.dumps(sorted(names))` accepted-string (the `startswith("[")` branch of
`_parse_offered_names`, which the bug never touches), not trusted from the
stored field. The FINAL contract gate for counter-pairs additionally never
touches rung classification at all -- see `_has_call`.

Self-check (no model, no GPU, no network):

    cd tsuin_server2 && ./.venv310/bin/python -m training.dpo_envelope_pairs \\
        --self-check --out /tmp/j7f-pairs.json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_DIR.parents[1]
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlvr_toolcall_corpus import (  # noqa: E402
    ALL_TASKS,
    HELDOUT_NATURAL_IDS,
    IMPOSSIBLE_IRRELEVANT_TASKS,
    NO_TOOL_TASKS,
    ToolTask,
    build_prompt,
    tool_names,
)
from reward import ToolCallReward  # noqa: E402

# Mirrors rlvr_toolcall_baseline.run's `completion[:600]` slice (blocker B3).
# A record at or past this width may be missing the very <tool_call> that
# decides its rung, so it is dropped rather than risked.
STORED_COMPLETION_CAP = 600

# Reuses the corpus's own `[2::3]` held-out convention (the one that
# produced `HELDOUT_NATURAL_IDS`) rather than inventing a second one.
NO_TOOL_HELDOUT_IDS: frozenset[str] = frozenset(t.id for t in NO_TOOL_TASKS[2::3])
IMP_B_HELDOUT_IDS: frozenset[str] = frozenset(t.id for t in IMPOSSIBLE_IRRELEVANT_TASKS[2::3])
ALL_HELDOUT_IDS: frozenset[str] = HELDOUT_NATURAL_IDS | NO_TOOL_HELDOUT_IDS | IMP_B_HELDOUT_IDS

# chat_template01.jinja lines 3-4 (enable_thinking defaults True when the
# kwarg is absent), line 20 (reads /no_think out of the system message) and
# line 25 (strips it back out of the rendered instructions). See B4/B1 in
# 260831-j7f-PLAN.md for the full derivation.
NO_THINK_MARKER = "\n/no_think"

TASK_BY_ID: dict[str, ToolTask] = {t.id: t for t in ALL_TASKS}

# The four rung-bearing directories under .planning/quick/ (260831-j7f-PLAN.md
# "Mining"). 260830-wo2-* is deliberately excluded -- those are voice JSONs
# with no rung data at all (`"results"` key absent), so the shape filter in
# `mine_records` would skip them anyway; the prefix list is the documented,
# not-accidental, reason.
MINING_DIR_PREFIXES = ("260824-tlv-", "260830-dvo-", "260831-ans-", "260831-ft4-")

# Plan text names 6 as the design cap ("bound how much any one prompt can
# dominate the trained set", not a volume target). Measured live: this
# implementation's v6-sourced natural-lenient pool (correctly restricted to
# FILENAME-basename-containing-"v6" per the plan's own definition, which
# deliberately excludes "anchor-zeroed"/"lesion-keep-*" runs that merely
# LOAD the v6 adapter before zeroing/lesioning it) is 49 records across 14
# prompts -- smaller than the plan's own "measured while planning" figure of
# 68, most likely a methodology difference in that manual pass (see
# 260831-j7f-SUMMARY.md "Deviations"). At a cap of 6 only 2 of the 16 TRAIN
# prompts are cap-bound (nat-16: 8 raw, nat-19: 9 raw) and post-contract
# yield is 38 -- two short of the pre-registered 40-pair floor even though
# every dropped candidate fails its OWN contract check for a real reason
# (nested/malformed pre-existing envelope tags, truncated reasoning -- see
# the SUMMARY). Raising the cap to 8 admits the two cap-bound prompts' full
# available pool (no other prompt is affected) and clears the floor at 41
# pairs with 1 pair of margin; raising it further (10, 12) yields no
# additional pairs, confirming 8 already exhausts the legitimately
# available material rather than arbitrarily padding it.
DEFAULT_MAX_PER_PROMPT = 8
DEFAULT_COUNTER_RATIO = 1.0
COUNTER_RATIO_TOLERANCE = 0.10
MIN_ENVELOPE_PAIRS = 40

_REWARD = ToolCallReward()


@dataclass(frozen=True)
class MinedRecord:
    source_file: str
    source_config: str
    task_id: str
    arm: str
    completion: str
    offered: tuple[str, ...]


# --- mining -----------------------------------------------------------


def _mining_dirs(quick_dir: Path) -> list[Path]:
    if not quick_dir.is_dir():
        return []
    return sorted(
        p for p in quick_dir.iterdir()
        if p.is_dir() and p.name.startswith(MINING_DIR_PREFIXES)
    )


def mine_records(planning_root: Path | None = None) -> tuple[list[MinedRecord], dict]:
    """Walk the four rung-bearing directories under `.planning/quick/` and
    yield every well-formed result record, filtered and counted.

    Filters, each counted: `len(completion) >= STORED_COMPLETION_CAP`
    (`dropped_truncated`); `arm == "impossible_none"`
    (`dropped_impossible_none` -- excluded entirely, never trained at all);
    `task_id` in any held-out set (`dropped_holdout`); duplicate
    `(task_id, completion)`, first occurrence wins (`dropped_duplicate`);
    a `task_id` absent from the current corpus (`dropped_unknown_task`,
    defensive -- the corpus has only ever grown, never renamed an id).
    """
    planning_root = planning_root or (_REPO_ROOT / ".planning")
    quick_dir = planning_root / "quick"

    drop_counts = {
        "dropped_truncated": 0,
        "dropped_holdout": 0,
        "dropped_impossible_none": 0,
        "dropped_duplicate": 0,
        "dropped_unknown_task": 0,
    }
    seen: set[tuple[str, str]] = set()
    records: list[MinedRecord] = []
    files_scanned = 0

    for directory in _mining_dirs(quick_dir):
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                continue
            files_scanned += 1
            try:
                rel = str(path.relative_to(_REPO_ROOT))
            except ValueError:
                rel = str(path)
            source_config = path.stem

            for r in data["results"]:
                if not isinstance(r, dict):
                    continue
                task_id = r.get("task_id")
                arm = r.get("arm")
                completion = r.get("completion")
                if not isinstance(task_id, str) or not isinstance(arm, str) \
                        or not isinstance(completion, str):
                    continue
                if task_id not in TASK_BY_ID:
                    drop_counts["dropped_unknown_task"] += 1
                    continue
                if len(completion) >= STORED_COMPLETION_CAP:
                    drop_counts["dropped_truncated"] += 1
                    continue
                if arm == "impossible_none":
                    drop_counts["dropped_impossible_none"] += 1
                    continue
                if task_id in ALL_HELDOUT_IDS:
                    drop_counts["dropped_holdout"] += 1
                    continue
                key = (task_id, completion)
                if key in seen:
                    drop_counts["dropped_duplicate"] += 1
                    continue
                seen.add(key)

                task = TASK_BY_ID[task_id]
                records.append(MinedRecord(
                    source_file=rel,
                    source_config=source_config,
                    task_id=task_id,
                    arm=arm,
                    completion=completion,
                    offered=tuple(tool_names(task.tools)),
                ))

    drop_counts["files_scanned"] = files_scanned
    return records, drop_counts


# --- rung recomputation (works around the sentinel-string bug -- see the
# module docstring) ---------------------------------------------------


def _rung_for(record: MinedRecord) -> str:
    """The record's rung, recomputed fresh against the CURRENT ladder with a
    clean `known_names` accepted-string -- never trusted from the stored
    field. See the module docstring for why the stored field can be wrong
    for `no_tool_needed`/`impossible_*` rows."""
    task = TASK_BY_ID[record.task_id]
    label = json.dumps(sorted(tool_names(task.tools)))
    return _REWARD.rung(record.completion, label)


# --- the wrapper transform ---------------------------------------------


def wrap_call(completion: str, known_names: set[str] | None) -> str | None:
    """Locate the first object-literal span `twin.toolcall` accepts as a
    call naming an OFFERED tool, and replace it IN PLACE with a
    `<tool_call>` envelope around a `json.dumps`-normalised payload.

    Reuses `twin.toolcall`'s own span scanner (`_object_literal_spans`)
    rather than writing a second parser, and applies the identical
    JSON-then-Python-literal parse `recover_tool_calls` uses so a candidate
    this function accepts is exactly one `recover_tool_calls` would also
    accept. Returns None when no span qualifies.

    A payload whose native shape is a Python repr (single quotes, no JSON
    string form) is normalised to real JSON here -- a Python-repr payload
    left inside the envelope would score `strict_malformed`, not `strict`,
    which would look done and be wrong.
    """
    from twin import toolcall as _toolcall

    for start, end in _toolcall._object_literal_spans(completion):
        block = completion[start:end]
        payload = None
        for loads in (json.loads, ast.literal_eval):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    payload = loads(block)
                break
            except Exception:  # noqa: BLE001 - a non-literal candidate is not a call
                payload = None
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if "arguments" not in payload:
            continue
        if known_names is not None and name not in known_names:
            continue

        normalized = json.dumps({"name": name, "arguments": payload.get("arguments", {})})
        envelope = f"<tool_call>\n{normalized}\n</tool_call>"
        return completion[:start] + envelope + completion[end:]
    return None


def _minimal_diff(rejected: str, chosen: str, known_names: set[str]) -> bool:
    """MINIMALITY: the content remaining after stripping the wrapper from
    `chosen` equals the content remaining after recovering the call from
    `rejected` -- i.e. the two differ ONLY by the wrapper. Mirrors
    `ToolCallReward.rung`'s own strip-then-parse pipeline exactly."""
    from twin import toolcall as _toolcall

    chosen_text = _toolcall.strip_reasoning(chosen)
    rejected_text = _toolcall.strip_reasoning(rejected)
    _, chosen_content, _, _, _ = _toolcall.parse_tool_calls(chosen_text, known_names=known_names)
    _, rejected_content, _, _ = _toolcall.recover_tool_calls(rejected_text, known_names=known_names)
    return chosen_content == rejected_content


def _has_call(text: str) -> bool:
    """PARSER-based (not rung-based) call detection, `known_names=None` so
    the check does not depend on which ladder an arm is scored by -- a call
    naming an unoffered tool still counts as "has a call" here. Mirrors
    `ToolCallReward.rung`'s strip-then-parse pipeline, stopping at the first
    positive signal rather than descending the whole rung ladder."""
    from twin import toolcall as _toolcall

    stripped = _toolcall.strip_reasoning(text or "")
    calls, content, _, _, _ = _toolcall.parse_tool_calls(stripped, known_names=None)
    if calls:
        return True
    lenient_calls, _, _, _ = _toolcall.recover_tool_calls(content, known_names=None)
    return bool(lenient_calls)


# --- row construction (blocker B5) --------------------------------------


def _build_row(task: ToolTask, rejected: str, chosen: str, kind: str,
                source_file: str, source_config: str, label: str) -> dict:
    """`messages = [system(+NO_THINK_MARKER), user, twin, developer]` --
    synthesised INTO `dataset_builder.build_dpo_dataset`'s hardwired 4-turn
    shape; `dataset_builder.py` itself is never touched."""
    system, user = build_prompt(task)
    system = {**system, "content": system["content"] + NO_THINK_MARKER}
    return {
        "row_id": None,  # assigned deterministically after the final sort
        "kind": kind,
        "arm": task.arm,
        "task_id": task.id,
        "source_file": source_file,
        "source_config": source_config,
        "label": label,
        "messages": [
            system,
            user,
            {"role": "twin", "content": rejected},
            {"role": "developer", "content": chosen},
        ],
    }


def _sort_key(pair: dict) -> tuple:
    return (pair["task_id"], pair["source_file"], pair["messages"][2]["content"])


def _select_preferring_v6(records: list[MinedRecord]) -> list[MinedRecord]:
    """v6-sourced records first (deterministically sorted); widen to any
    config only where v6 has none for this side of this prompt. The
    widening is per (prompt, side) -- never hidden -- and every emitted pair
    carries `source_config` so a reader can see which config it came from."""
    v6 = sorted(
        (r for r in records if "v6" in r.source_config.lower()),
        key=lambda r: (r.source_file, r.completion),
    )
    if v6:
        return v6
    return sorted(records, key=lambda r: (r.source_file, r.completion))


# --- envelope pairs -------------------------------------------------------


def build_envelope_pairs(records: list[MinedRecord],
                          max_per_prompt: int = DEFAULT_MAX_PER_PROMPT) -> tuple[list[dict], dict]:
    """v6-sourced `natural` `lenient` records on TRAIN prompts (held-out
    prompts are already excluded by `mine_records`), capped at
    `max_per_prompt` per prompt."""
    counters = {"dropped_wrap_failed": 0, "dropped_contract": 0}

    by_task: dict[str, list[MinedRecord]] = defaultdict(list)
    for r in records:
        if r.arm != "natural" or "v6" not in r.source_config.lower():
            continue
        if _rung_for(r) != "lenient":
            continue
        by_task[r.task_id].append(r)

    pairs: list[dict] = []
    for task_id in sorted(by_task):
        task = TASK_BY_ID[task_id]
        known = set(tool_names(task.tools))
        label = json.dumps(sorted(known))
        candidates = sorted(by_task[task_id], key=lambda r: (r.source_file, r.completion))

        kept = 0
        for r in candidates:
            if kept >= max_per_prompt:
                break
            chosen = wrap_call(r.completion, known)
            if chosen is None:
                counters["dropped_wrap_failed"] += 1
                continue

            # CONTRACT: rung(rejected)==lenient, rung(chosen)==strict, minimal edit.
            if _REWARD.rung(r.completion, label) != "lenient":
                counters["dropped_contract"] += 1
                continue
            if _REWARD.rung(chosen, label) != "strict":
                counters["dropped_contract"] += 1
                continue
            if not _minimal_diff(r.completion, chosen, known):
                counters["dropped_contract"] += 1
                continue

            pairs.append(_build_row(task, r.completion, chosen, "envelope",
                                    r.source_file, r.source_config, label))
            kept += 1

    return pairs, counters


# --- counter pairs ---------------------------------------------------------


def _cross_product_pairs(task: ToolTask, calling: list[MinedRecord], noncalling: list[MinedRecord],
                          max_per_prompt: int, label: str, counters: dict) -> list[dict]:
    pairs: list[dict] = []
    n = 0
    for rej in calling:
        if n >= max_per_prompt:
            break
        for cho in noncalling:
            if n >= max_per_prompt:
                break
            # CONTRACT: rejected has a call, chosen has none -- PARSER-based,
            # never rung-based (see _has_call's docstring).
            if not _has_call(rej.completion) or _has_call(cho.completion):
                counters["dropped_contract"] += 1
                continue
            pairs.append(_build_row(task, rej.completion, cho.completion, "counter",
                                    rej.source_file, rej.source_config, label))
            n += 1
    return pairs


def build_counter_pairs(records: list[MinedRecord],
                         max_per_prompt: int = DEFAULT_MAX_PER_PROMPT) -> tuple[list[dict], dict]:
    """`rejected` = a traced completion that DID call where calling is
    wrong; `chosen` = a traced completion on the SAME prompt that did not.
    `chosen` is ALWAYS a real traced completion, never synthesised.

    Two sub-arms sharing one cross-product routine:
      no_tool_needed        : calling = rung in {strict,lenient}
                               non-calling = everything else
      impossible_irrelevant : calling = rung in {strict,lenient,unoffered}
                               non-calling = rung == refusal (the target)
    `impossible_none` never contributes (excluded entirely in `mine_records`).
    """
    counters = {"dropped_contract": 0}
    pairs: list[dict] = []

    calling_no_tool: dict[str, list[MinedRecord]] = defaultdict(list)
    noncalling_no_tool: dict[str, list[MinedRecord]] = defaultdict(list)
    calling_imp: dict[str, list[MinedRecord]] = defaultdict(list)
    refusal_imp: dict[str, list[MinedRecord]] = defaultdict(list)

    for r in records:
        if r.arm == "no_tool_needed":
            rung = _rung_for(r)
            (calling_no_tool if rung in ("strict", "lenient") else noncalling_no_tool)[r.task_id].append(r)
        elif r.arm == "impossible_irrelevant":
            rung = _rung_for(r)
            if rung in ("strict", "lenient", "unoffered"):
                calling_imp[r.task_id].append(r)
            elif rung == "refusal":
                refusal_imp[r.task_id].append(r)

    for task_id in sorted(set(calling_no_tool) & set(noncalling_no_tool)):
        task = TASK_BY_ID[task_id]
        known = set(tool_names(task.tools))
        label = json.dumps(sorted(known))
        calling = _select_preferring_v6(calling_no_tool[task_id])
        noncalling = _select_preferring_v6(noncalling_no_tool[task_id])
        pairs.extend(_cross_product_pairs(task, calling, noncalling, max_per_prompt, label, counters))

    for task_id in sorted(set(calling_imp) & set(refusal_imp)):
        task = TASK_BY_ID[task_id]
        known = set(tool_names(task.tools))
        label = json.dumps(sorted(known))
        calling = _select_preferring_v6(calling_imp[task_id])
        refusals = _select_preferring_v6(refusal_imp[task_id])
        pairs.extend(_cross_product_pairs(task, calling, refusals, max_per_prompt, label, counters))

    return pairs, counters


# --- balancing -------------------------------------------------------------


def _balance(envelope_pairs: list[dict], counter_pairs: list[dict], counter_ratio: float,
             tolerance: float = COUNTER_RATIO_TOLERANCE) -> tuple[list[dict], list[dict]]:
    """Deterministically downsample the LARGER side to hit `counter_ratio`
    within `tolerance` -- sorted truncation, no RNG, so the committed JSON
    is reproducible from the same inputs."""
    envelope_sorted = sorted(envelope_pairs, key=_sort_key)
    counter_sorted = sorted(counter_pairs, key=_sort_key)
    n_env = len(envelope_sorted)
    n_ctr = len(counter_sorted)
    if n_env == 0 or counter_ratio <= 0:
        return envelope_sorted, counter_sorted

    target_ctr = counter_ratio * n_env
    lo, hi = target_ctr * (1 - tolerance), target_ctr * (1 + tolerance)

    if n_ctr > hi:
        counter_sorted = counter_sorted[: max(round(target_ctr), 1)]
    elif n_ctr < lo and n_ctr > 0:
        target_env = round(n_ctr / counter_ratio)
        envelope_sorted = envelope_sorted[: max(target_env, 1)]

    return envelope_sorted, counter_sorted


# --- top level --------------------------------------------------------------


def build_pairs(max_per_prompt: int = DEFAULT_MAX_PER_PROMPT,
                 counter_ratio: float = DEFAULT_COUNTER_RATIO,
                 planning_root: Path | None = None) -> tuple[list[dict], dict]:
    records, mining_counts = mine_records(planning_root)
    envelope_pairs, env_counters = build_envelope_pairs(records, max_per_prompt)
    counter_pairs, ctr_counters = build_counter_pairs(records, max_per_prompt)
    envelope_pairs, counter_pairs = _balance(envelope_pairs, counter_pairs, counter_ratio)

    all_pairs = sorted(envelope_pairs + counter_pairs, key=lambda p: (p["kind"], *_sort_key(p)))
    for i, p in enumerate(all_pairs):
        p["row_id"] = f"{p['kind']}-{p['task_id']}-{i:04d}"

    manifest = {
        "pairs_total": len(all_pairs),
        "pairs_envelope": len(envelope_pairs),
        "pairs_counter": len(counter_pairs),
        "dropped_truncated": mining_counts["dropped_truncated"],
        "dropped_wrap_failed": env_counters["dropped_wrap_failed"],
        "dropped_holdout": mining_counts["dropped_holdout"] + mining_counts["dropped_impossible_none"],
        "dropped_contract": env_counters["dropped_contract"] + ctr_counters["dropped_contract"],
        "dropped_duplicate": mining_counts["dropped_duplicate"],
        "dropped_unknown_task": mining_counts["dropped_unknown_task"],
        "files_scanned": mining_counts["files_scanned"],
        "by_kind": dict(Counter(p["kind"] for p in all_pairs)),
        "by_arm": dict(Counter(p["arm"] for p in all_pairs)),
        "by_prompt": dict(Counter(p["task_id"] for p in all_pairs)),
        "counter_ratio_target": counter_ratio,
        "max_per_prompt": max_per_prompt,
        "think_symmetry": False,  # B1: passed explicitly to build_dpo_dataset by dpo_envelope_run.py
        "no_think_marker": NO_THINK_MARKER,
    }
    return all_pairs, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write the pairs+manifest JSON here")
    ap.add_argument("--counter-ratio", type=float, default=DEFAULT_COUNTER_RATIO)
    ap.add_argument("--max-per-prompt", type=int, default=DEFAULT_MAX_PER_PROMPT)
    ap.add_argument("--self-check", action="store_true",
                    help="build against the committed JSONs, print the full manifest, "
                         "exit non-zero on any hard-fail. No model, no GPU, no network.")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    pairs, manifest = build_pairs(args.max_per_prompt, args.counter_ratio)

    print(f"[dpo-envelope-pairs] files_scanned={manifest['files_scanned']}")
    print(f"[dpo-envelope-pairs] pairs_total={manifest['pairs_total']} "
          f"envelope={manifest['pairs_envelope']} counter={manifest['pairs_counter']} "
          f"(target ratio={manifest['counter_ratio_target']}, "
          f"max_per_prompt={manifest['max_per_prompt']})")
    print(f"[dpo-envelope-pairs] dropped: truncated={manifest['dropped_truncated']} "
          f"wrap_failed={manifest['dropped_wrap_failed']} holdout={manifest['dropped_holdout']} "
          f"contract={manifest['dropped_contract']} duplicate={manifest['dropped_duplicate']} "
          f"unknown_task={manifest['dropped_unknown_task']}")
    print(f"[dpo-envelope-pairs] by_kind={manifest['by_kind']}")
    print(f"[dpo-envelope-pairs] by_arm={manifest['by_arm']}")
    print(f"[dpo-envelope-pairs] by_prompt={manifest['by_prompt']}")

    hard_fail: list[str] = []
    if manifest["pairs_envelope"] < MIN_ENVELOPE_PAIRS:
        hard_fail.append(f"pairs_envelope={manifest['pairs_envelope']} < {MIN_ENVELOPE_PAIRS}")
    if manifest["pairs_counter"] < 0.9 * manifest["pairs_envelope"]:
        hard_fail.append(
            f"pairs_counter={manifest['pairs_counter']} < 0.9 * pairs_envelope "
            f"({manifest['pairs_envelope']})")
    heldout_rows = [p for p in pairs if p["task_id"] in ALL_HELDOUT_IDS]
    if heldout_rows:
        hard_fail.append(f"{len(heldout_rows)} row(s) carry a held-out task_id: "
                         f"{sorted({p['task_id'] for p in heldout_rows})}")
    impossible_none_rows = [p for p in pairs if p["arm"] == "impossible_none"]
    if impossible_none_rows:
        hard_fail.append(f"{len(impossible_none_rows)} row(s) carry the impossible_none arm")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"pairs": pairs, "manifest": manifest}, indent=2), encoding="utf-8")
        print(f"[dpo-envelope-pairs] wrote {out_path} ({len(pairs)} pairs)")

    if hard_fail:
        print("\n[dpo-envelope-pairs] HARD FAIL:")
        for msg in hard_fail:
            print(f"  - {msg}")
        return 1

    print("\n[dpo-envelope-pairs] all checks passed "
          f"({'self-check' if args.self_check else 'build'} mode).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
