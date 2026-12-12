"""training/hedge_gate_replay.py -- offline, two-sided replay of
twin.grounding_gate.should_hedge over an already-recorded qa-run arm.

WHAT THIS ANSWERS, BEFORE ANY A10G TIME IS SPENT: "if this gate had been
live during the recorded run, what would it have done?" -- both the gain
(how many of the 6 unanswerable controls would now hedge) and the cost
(which ANSWERABLE questions would the gate have newly hedged, that the
recorded run actually answered). A one-sided estimate is not evidence;
this module exists to make the cost side impossible to skip.

This is a NEW, standalone module. `training/codeweights_qa_benchmark.py`
is a FIXED measuring instrument (the recorded baseline: coverage +0.154 CI
[+0.038,+0.269] p=0.039; hedge 1/6 off, 1/6 on, 6/6 oracle) and is never
edited, imported-and-monkeypatched, or otherwise perturbed by this module.

IMPORTANT LIMIT -- the replay sees strictly LESS evidence than the live
gate will. The recorded arm rows carry each question's retrieved
`source_ids` but NOT the retrieved snippet bodies (`{"id", "arm",
"answer", "source_ids": [...], "n_hits": int}` -- see
`training/findings/qa-run/qa_arm_*.json`). Reconstructed pseudo-hits
therefore have an empty `snippet` for every entry, so any symbol that only
appeared inside a snippet's TEXT (never in its source path) is invisible
to this replay. That makes the reported ANSWERABLE-SIDE COST an UPPER
BOUND (the live gate, with real snippet text, can only hedge the same
questions or fewer) and the reported CONTROL-SIDE GAIN a LOWER BOUND (the
live gate can only hedge the same controls or more). Under-claiming in
both directions is the only honest way to report an estimate built on
partial evidence.

This module imports `twin.grounding_gate.should_hedge` and calls it
DIRECTLY -- it does not reimplement the decision, or the estimate would be
measuring a second implementation rather than the one that will actually
run.
"""

from __future__ import annotations

import argparse
import json
import sys

from twin import grounding_gate

_STOCK_HEDGE_SUBSTRING = "don't have enough"


def _already_hedged(answer) -> bool:
    """True when the RECORDED answer already carries the stock hedge phrase
    -- such a row is never counted as a new gain or a new cost, because the
    delta this replay reports must be measured against what the recorded
    run actually did, not against a hypothetical zero baseline."""
    return _STOCK_HEDGE_SUBSTRING in str(answer or "").lower()


def _pseudo_hits(source_ids) -> list[dict]:
    """Reconstruct hit-shaped dicts from a recorded row's `source_ids`
    only -- snippet bodies were never recorded (see module docstring)."""
    return [{"source_id": sid, "snippet": ""} for sid in (source_ids or [])]


def replay(question_set: dict, rows: list[dict], index: set | None = None) -> dict:
    """Replay `twin.grounding_gate.should_hedge` over one recorded arm's
    rows. Returns:

        {"arm", "n_controls", "controls_hedged_before", "controls_hedged_after",
         "answerable_newly_hedged": [ids], "answerable_already_hedged": [ids]}

    `controls_hedged_before` is how many of the (up to) 6 unanswerable
    controls the RECORDED run already hedged (stock phrase present).
    `controls_hedged_after` is how many would be hedged once the gate is
    applied on top of the recorded run -- an already-hedged control stays
    counted, and a not-yet-hedged control is added when the gate would now
    fire. `answerable_newly_hedged` lists ANSWERABLE question ids the gate
    would hedge that the recorded run did NOT already hedge -- the
    answerable-side cost. `answerable_already_hedged` lists answerable ids
    the recorded run already hedged on its own (unrelated to this gate).
    """
    questions = {q["id"]: q for q in (question_set or {}).get("questions", []) if q.get("id")}
    rows_by_id = {r["id"]: r for r in (rows or []) if isinstance(r, dict) and r.get("id")}

    arm = "unknown"
    for r in rows or []:
        if isinstance(r, dict) and r.get("arm"):
            arm = r["arm"]
            break

    control_ids = [qid for qid, q in questions.items() if q.get("unanswerable")]
    answerable_ids = [qid for qid, q in questions.items() if not q.get("unanswerable")]

    controls_hedged_before = 0
    controls_hedged_after = 0
    answerable_newly_hedged: list[str] = []
    answerable_already_hedged: list[str] = []

    for qid in control_ids:
        row = rows_by_id.get(qid)
        if row is None:
            continue
        answer = row.get("answer", "")
        if _already_hedged(answer):
            controls_hedged_before += 1
            controls_hedged_after += 1
            continue
        question_text = questions[qid].get("question", "")
        hits = _pseudo_hits(row.get("source_ids"))
        would_hedge, _unknown = grounding_gate.should_hedge(question_text, hits, index=index)
        if would_hedge:
            controls_hedged_after += 1

    for qid in answerable_ids:
        row = rows_by_id.get(qid)
        if row is None:
            continue
        answer = row.get("answer", "")
        if _already_hedged(answer):
            answerable_already_hedged.append(qid)
            continue
        question_text = questions[qid].get("question", "")
        hits = _pseudo_hits(row.get("source_ids"))
        would_hedge, _unknown = grounding_gate.should_hedge(question_text, hits, index=index)
        if would_hedge:
            answerable_newly_hedged.append(qid)

    return {
        "arm": arm,
        "n_controls": len(control_ids),
        "controls_hedged_before": controls_hedged_before,
        "controls_hedged_after": controls_hedged_after,
        "answerable_newly_hedged": sorted(answerable_newly_hedged),
        "answerable_already_hedged": sorted(answerable_already_hedged),
    }


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline two-sided replay of twin.grounding_gate.should_hedge "
                     "over a recorded codeweights_qa_benchmark arm run."
    )
    parser.add_argument("--questions", required=True, help="path to codeweights_qa_questions.json")
    parser.add_argument(
        "--rows", action="append", required=True,
        help="path to one recorded arm's JSONL rows (repeatable, one per arm)",
    )
    parser.add_argument(
        "--index", default=None,
        help="optional path to a codeweights chunk-store JSONL (same entry shape "
             "store.list_codeweights_chunks returns) from which the authoritative "
             "symbol index is built; omit to replay the fallback (source_ids-only) rule",
    )
    args = parser.parse_args(argv)

    with open(args.questions, encoding="utf-8") as f:
        question_set = json.load(f)

    index = None
    if args.index:
        entries = _read_jsonl(args.index)
        index = grounding_gate.harvest_symbols_from_entries(entries)

    results = []
    for rows_path in args.rows:
        rows = _read_jsonl(rows_path)
        results.append(replay(question_set, rows, index=index))

    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
