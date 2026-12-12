"""The post-session durability check (phase criterion 1 / BETA-06's
"assert the mechanism ran" instrument).

This counts what is DURABLY STORED -- read back out of the store via
`CorpusStore.list_raw_events` -- never what the Electron UI displayed, and
never what an endpoint returned to a caller mid-request. A below-floor
result is a hard stop to investigate WHILE THE DEVELOPER IS STILL REACHABLE,
not a footnote reviewed after the fact -- `research/PITFALLS.md` Pitfall 4's
recovery table is blunt: caught during the session, you re-ask the same
ground immediately; discovered after he leaves, the content is
unrecoverable.

The graded count is DEVELOPER-authored events only (`developer_answered`,
`feedback_given`, `correction_given`). A session where the twin sent twenty
questions and the intern answered none must NOT pass a naive total-event
count -- MEMORY.md's "assert the mechanism ran" lesson applies exactly
here: an instrument that always passes is worse than no instrument. Every
twin-authored kind is still reported in `by_kind` for context, but it never
inflates the graded `counted` value, and zero events in the window is a
hard non-zero exit regardless of the stated floor.

Pure functions plus a thin CLI: the only store contact is inside `main`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from capture.inquiry import _parse_iso  # the same tolerant ISO parse inquiry.py uses -- not a second parser.

# The three DEVELOPER-authored EVENT_KINDS members (capture/raw_event.py).
# Grading on the developer's own turns -- not on all events -- is the whole
# point of this instrument.
_DEVELOPER_KINDS = ("developer_answered", "feedback_given", "correction_given")

__all__ = ["events_in_window", "heartbeat_report", "main"]


def events_in_window(events: list[dict], *, since: datetime, until: datetime) -> list[dict]:
    """Return only events whose `ts` falls inside the half-open window
    `[since, until)`. An event with a missing or unparseable `ts` is
    excluded here (without raising) -- `heartbeat_report` reports it
    separately as `unparseable_ts` rather than letting it vanish silently.
    """
    result = []
    for event in events:
        ts = _parse_iso(event.get("ts"))
        if ts is None:
            continue
        if since <= ts < until:
            result.append(event)
    return result


def heartbeat_report(
    events: list[dict],
    *,
    since: datetime,
    until: datetime,
    expected_turn_floor: int,
) -> dict:
    """Build the JSON-serializable heartbeat report for one session window.

    `counted` is the number of DEVELOPER-authored events in the window
    (`_DEVELOPER_KINDS`) -- twin-authored kinds are reported in `by_kind`
    for context but never raise `counted`. `below_floor` is True whenever
    `counted` is below `expected_turn_floor`, OR the window contains zero
    events at all (the total-silence case, which must never be reported as
    a pass regardless of what floor the operator supplied).
    """
    windowed = events_in_window(events, since=since, until=until)
    unparseable_ts = sum(1 for event in events if _parse_iso(event.get("ts")) is None)

    by_kind: dict[str, int] = {}
    for event in windowed:
        kind = event.get("event_kind", "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + 1

    counted = sum(by_kind.get(kind, 0) for kind in _DEVELOPER_KINDS)
    below_floor = counted < expected_turn_floor or len(windowed) == 0
    verdict = "BELOW_FLOOR" if below_floor else "OK"

    return {
        "window": {"since": since.isoformat(), "until": until.isoformat()},
        "counted": counted,
        "expected_floor": expected_turn_floor,
        "below_floor": below_floor,
        "verdict": verdict,
        "by_kind": by_kind,
        "developer_kinds": list(_DEVELOPER_KINDS),
        "unparseable_ts": unparseable_ts,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exits 0 on OK, 2 on BELOW_FLOOR (including the
    zero-events case) -- 2 rather than 1 so a below-floor verdict is
    distinguishable from a crash."""
    parser = argparse.ArgumentParser(
        description=(
            "Count the DEVELOPER-authored raw events durably stored for one "
            "session window, and exit non-zero when the count is below a "
            "stated floor -- the post-session capture heartbeat (BETA-06)."
        )
    )
    parser.add_argument("--dev-id", required=True)
    parser.add_argument("--since", required=True, help="ISO timestamp; the start of the session window.")
    parser.add_argument("--until", default=None, help="ISO timestamp; defaults to now.")
    parser.add_argument(
        "--floor",
        type=int,
        required=True,
        help="Expected minimum developer-authored turn count for this session, stated up front.",
    )
    args = parser.parse_args(argv)

    since = _parse_iso(args.since)
    if since is None:
        print(json.dumps({"error": f"--since is not a parseable ISO timestamp: {args.since!r}"}, indent=2))
        return 2
    if args.until:
        until = _parse_iso(args.until)
        if until is None:
            print(json.dumps({"error": f"--until is not a parseable ISO timestamp: {args.until!r}"}, indent=2))
            return 2
    else:
        until = datetime.now(timezone.utc)

    from storage.provider import get_store

    store = get_store()
    events = store.list_raw_events(args.dev_id)
    report = heartbeat_report(events, since=since, until=until, expected_turn_floor=args.floor)

    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
