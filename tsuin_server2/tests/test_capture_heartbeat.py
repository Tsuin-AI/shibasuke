"""Tests for capture/capture_heartbeat.py -- the post-session durability
check (phase criterion 1 / BETA-06). Fully offline: hand-built event dicts
and injected datetimes only, no store contact except via `main`, which is
driven against a tmp_path-backed FsCorpusStore via monkeypatched
`storage.provider.get_store` (mirrors tests/test_backfill_raw_events.py's
harness).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from capture import capture_heartbeat as CH
from storage.fs_corpus_store import FsCorpusStore

_SINCE = datetime(2026, 8, 11, 12, 0, tzinfo=timezone.utc)
_UNTIL = datetime(2026, 8, 11, 14, 0, tzinfo=timezone.utc)


def _event(event_kind: str, ts: str | None, **overrides) -> dict:
    event = {
        "schema_version": 1,
        "event_id": overrides.pop("event_id", f"eid-{event_kind}-{ts}"),
        "dev_id": "demo-dev",
        "event_kind": event_kind,
        "ts": ts,
        "source": "discord_dm",
        "payload": {},
    }
    event.update(overrides)
    return event


# --- events_in_window -------------------------------------------------------


def test_events_in_window_keeps_events_strictly_inside_half_open_window():
    inside = _event("developer_answered", "2026-08-11T13:00:00+00:00")
    at_since = _event("developer_answered", "2026-08-11T12:00:00+00:00")  # inclusive boundary
    at_until = _event("developer_answered", "2026-08-11T14:00:00+00:00")  # exclusive boundary
    before = _event("developer_answered", "2026-08-11T11:59:59+00:00")
    after = _event("developer_answered", "2026-08-11T14:00:01+00:00")

    got = CH.events_in_window([inside, at_since, at_until, before, after], since=_SINCE, until=_UNTIL)

    assert inside in got
    assert at_since in got
    assert at_until not in got
    assert before not in got
    assert after not in got


def test_events_in_window_excludes_missing_ts_without_raising():
    missing = _event("developer_answered", None)
    unparseable = _event("developer_answered", "not-a-timestamp")
    good = _event("developer_answered", "2026-08-11T13:00:00+00:00")

    got = CH.events_in_window([missing, unparseable, good], since=_SINCE, until=_UNTIL)

    assert got == [good]


def test_events_in_window_empty_input_returns_empty():
    assert CH.events_in_window([], since=_SINCE, until=_UNTIL) == []


# --- heartbeat_report: verdict + below_floor grading ------------------------


def test_heartbeat_report_below_floor_when_developer_count_short_of_floor():
    events = [
        _event("developer_answered", "2026-08-11T13:00:00+00:00"),
        _event("developer_answered", "2026-08-11T13:05:00+00:00"),
    ]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=5)

    assert report["below_floor"] is True
    assert report["verdict"] == "BELOW_FLOOR"
    assert report["counted"] == 2


def test_heartbeat_report_ok_when_developer_count_meets_floor_exactly():
    events = [_event("developer_answered", f"2026-08-11T13:0{i}:00+00:00") for i in range(3)]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=3)

    assert report["below_floor"] is False
    assert report["verdict"] == "OK"
    assert report["counted"] == 3


def test_heartbeat_report_ok_when_developer_count_exceeds_floor():
    events = [_event("developer_answered", f"2026-08-11T13:0{i}:00+00:00") for i in range(4)]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=3)

    assert report["below_floor"] is False
    assert report["verdict"] == "OK"


# --- heartbeat_report: grades DEVELOPER-authored events only ----------------


def test_heartbeat_report_twin_events_never_inflate_counted():
    events = [
        _event("twin_question_asked", "2026-08-11T13:00:00+00:00"),
        _event("twin_question_asked", "2026-08-11T13:01:00+00:00"),
        _event("twin_answered", "2026-08-11T13:02:00+00:00"),
        _event("hypothesis_generated", "2026-08-11T13:03:00+00:00"),
        _event("commit_observed", "2026-08-11T13:04:00+00:00"),
        _event("question_asked", "2026-08-11T13:05:00+00:00"),
    ]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=1)

    # Twenty twin-authored events, zero developer-authored ones: the twin
    # sent questions and the intern answered none -- this must NOT pass.
    assert report["counted"] == 0
    assert report["below_floor"] is True
    assert report["verdict"] == "BELOW_FLOOR"
    assert report["by_kind"]["twin_question_asked"] == 2
    assert report["by_kind"]["twin_answered"] == 1


def test_heartbeat_report_all_three_developer_kinds_count():
    events = [
        _event("developer_answered", "2026-08-11T13:00:00+00:00"),
        _event("feedback_given", "2026-08-11T13:01:00+00:00"),
        _event("correction_given", "2026-08-11T13:02:00+00:00"),
    ]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=3)

    assert report["counted"] == 3
    assert report["verdict"] == "OK"


# --- heartbeat_report: by_kind reports every observed kind ------------------


def test_heartbeat_report_by_kind_reports_every_kind_observed():
    events = [
        _event("developer_answered", "2026-08-11T13:00:00+00:00"),
        _event("developer_answered", "2026-08-11T13:01:00+00:00"),
        _event("twin_question_asked", "2026-08-11T13:02:00+00:00"),
    ]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=1)

    assert report["by_kind"] == {"developer_answered": 2, "twin_question_asked": 1}


# --- heartbeat_report: zero-events-in-window is never a pass ----------------


def test_heartbeat_report_zero_events_in_window_is_below_floor_even_with_zero_floor():
    report = CH.heartbeat_report([], since=_SINCE, until=_UNTIL, expected_turn_floor=0)

    assert report["counted"] == 0
    assert report["below_floor"] is True
    assert report["verdict"] == "BELOW_FLOOR"


# --- heartbeat_report: unparseable_ts is reported, not silently dropped -----


def test_heartbeat_report_reports_unparseable_ts_count():
    events = [
        _event("developer_answered", "2026-08-11T13:00:00+00:00"),
        _event("developer_answered", None),
        _event("developer_answered", "garbage"),
    ]

    report = CH.heartbeat_report(events, since=_SINCE, until=_UNTIL, expected_turn_floor=1)

    assert report["unparseable_ts"] == 2
    # The two unparseable events are excluded from counted -- only the one
    # good-ts event graded.
    assert report["counted"] == 1


# --- main: exit codes + JSON output ------------------------------------------


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


def _seed(store, dev_id, events):
    for event in events:
        store.append_raw_event(dev_id, event)


def test_main_exits_0_and_prints_json_on_ok(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    _seed(
        store,
        "demo-dev",
        [
            _event("developer_answered", "2026-08-11T13:00:00+00:00"),
            _event("developer_answered", "2026-08-11T13:01:00+00:00"),
        ],
    )

    exit_code = CH.main(
        [
            "--dev-id",
            "demo-dev",
            "--since",
            "2026-08-11T12:00:00+00:00",
            "--until",
            "2026-08-11T14:00:00+00:00",
            "--floor",
            "2",
        ]
    )

    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "OK"
    assert printed["counted"] == 2


def test_main_exits_2_on_below_floor(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    _seed(store, "demo-dev", [_event("developer_answered", "2026-08-11T13:00:00+00:00")])

    exit_code = CH.main(
        [
            "--dev-id",
            "demo-dev",
            "--since",
            "2026-08-11T12:00:00+00:00",
            "--until",
            "2026-08-11T14:00:00+00:00",
            "--floor",
            "5",
        ]
    )

    assert exit_code == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "BELOW_FLOOR"


def test_main_exits_2_on_zero_events(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    # Nothing seeded at all -- the total-silence case.

    exit_code = CH.main(
        [
            "--dev-id",
            "demo-dev",
            "--since",
            "2026-08-11T12:00:00+00:00",
            "--until",
            "2026-08-11T14:00:00+00:00",
            "--floor",
            "1",
        ]
    )

    assert exit_code == 2
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "BELOW_FLOOR"
    assert printed["counted"] == 0


def test_main_until_defaults_to_now(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    now = datetime.now(timezone.utc)
    _seed(store, "demo-dev", [_event("developer_answered", now.isoformat())])

    exit_code = CH.main(
        [
            "--dev-id",
            "demo-dev",
            "--since",
            "2020-01-01T00:00:00+00:00",
            "--floor",
            "1",
        ]
    )

    assert exit_code == 0
