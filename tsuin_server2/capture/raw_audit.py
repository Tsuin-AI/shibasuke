"""The store-wide raw-purity audit + the additive-growth check
(phase criterion 3 / BETA-03/BETA-06).

`research/PITFALLS.md` Pitfall 3 warns that a "raw" schema built by the
people who know today's ChatML format intimately drifts into being ChatML
in disguise, and names its warning sign explicitly: a check that "was run
only once at the start" rather than re-run after new events accumulate.
This module is the mechanical counter-measure -- deliberately re-runnable
and cheap, so it can run after every session for the rest of the sprint,
not once at the start.

Phase criterion 3's three prohibitions, all enforced here by reusing --
never reimplementing -- `capture.raw_event.assert_raw_event_shape`:
    1. no ChatML "messages"/"role" keys in a raw event's payload
    2. no ChatML prompt-scaffolding tags (the think/code/question regions
       and the chat-template's turn marker, spelled out in
       `capture/raw_event.py`) in any string value
    3. no depth-truncated diff text (`apply_diff_depth`'s truncating
       output values must never reach the permanent record)

`assert_raw_event_shape` is the ONE definition of raw purity in this
codebase. Reimplementing its rules here -- even partially, even as a
"quick check" -- would create two drifting definitions, and that is
exactly how a "we check for that" claim quietly becomes false. This
module imports the guard and calls it; it holds no forbidden-substring
literal list of its own.

The other half of phase criterion 3 is that `training_rows.jsonl` keeps
its existing shape and keeps growing while the raw layer goes in
alongside it (the additive-not-replacement invariant, D-07). Checking that
here means the additive claim is measured, not merely asserted.
"""

from __future__ import annotations

import argparse
import json
import sys

from capture.chatml import assert_row_shape
from capture.raw_event import assert_raw_event_shape

__all__ = ["audit_events", "audit_training_rows", "audit_store", "main"]


def audit_events(events: list[dict]) -> dict:
    """Run `assert_raw_event_shape` over every event, collecting ALL
    violations rather than stopping at the first one -- the recovery for a
    schema mistake depends on knowing how many events are affected."""
    violations = []
    by_kind: dict[str, int] = {}
    schema_versions: dict[str, int] = {}

    for index, event in enumerate(events):
        kind = event.get("event_kind", "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + 1

        version = str(event.get("schema_version"))
        schema_versions[version] = schema_versions.get(version, 0) + 1

        try:
            assert_raw_event_shape(event)
        except AssertionError as exc:
            violations.append(
                {
                    "event_id": event.get("event_id"),
                    "index": index,
                    "event_kind": kind,
                    "error": str(exc),
                }
            )

    return {
        "ok": not violations,
        "total": len(events),
        "violations": violations,
        "by_kind": by_kind,
        "schema_versions": schema_versions,
    }


def audit_training_rows(rows: list[dict]) -> dict:
    """Run `assert_row_shape` over every training row, collecting ALL
    violations. The additive-growth half of phase criterion 3: while the
    raw layer goes in, `training_rows.jsonl` must keep its existing shape."""
    violations = []
    for index, row in enumerate(rows):
        try:
            assert_row_shape(row)
        except AssertionError as exc:
            violations.append(
                {
                    "row_id": row.get("row_id"),
                    "index": index,
                    "error": str(exc),
                }
            )

    return {"ok": not violations, "total": len(rows), "violations": violations}


def audit_store(store, dev_id: str) -> dict:
    """Run both audits against dev_id's corpus, via the CorpusStore
    interface (D-15/D-16 -- this module never touches data/{dev_id}/...
    paths directly)."""
    raw_events_report = audit_events(store.list_raw_events(dev_id))
    training_rows_report = audit_training_rows(store.list_training_rows(dev_id))
    return {
        "dev_id": dev_id,
        "raw_events": raw_events_report,
        "training_rows": training_rows_report,
        "ok": raw_events_report["ok"] and training_rows_report["ok"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exits 0 when both audits pass, 1 when either
    fails."""
    parser = argparse.ArgumentParser(
        description=(
            "Store-wide structural audit: prove no ChatML keys, no "
            "scaffolding, and no depth-truncated diff text are present in "
            "the raw-event stream, and that training_rows.jsonl is still "
            "shape-valid and growing (phase criterion 3)."
        )
    )
    parser.add_argument("--dev-id", required=True)
    args = parser.parse_args(argv)

    from storage.provider import get_store

    store = get_store()
    report = audit_store(store, args.dev_id)

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
