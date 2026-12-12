"""Tests for capture/raw_audit.py -- the store-wide raw-purity audit +
additive-growth check (phase criterion 3). Fully offline: hand-built event
and row dicts, no store contact except via `main`, which is driven against
a tmp_path-backed FsCorpusStore via monkeypatched `storage.provider.get_store`
(mirrors tests/test_backfill_raw_events.py's harness).

Contaminated fixtures below are built as plain dict literals rather than
through `capture.raw_event.build_raw_event`/`build_training_row`, per this
task's own instruction -- a reader will otherwise wonder why the fixtures
bypass the builders. (The builders are pure constructors with no shape
validation of their own; going through the real writers instead would
still let a caller hand a malformed dict to `append_raw_event`, so
constructing directly here is the simplest way to exercise every
contamination class without a second, indirect path.)
"""

from __future__ import annotations

import json

import pytest

from capture import raw_audit
from capture.raw_event import _FORBIDDEN_SUBSTRINGS
from storage.fs_corpus_store import FsCorpusStore

_RAW_AUDIT_PATH = __import__("pathlib").Path(raw_audit.__file__)


def _well_formed_event(**overrides) -> dict:
    event = {
        "schema_version": 1,
        "event_id": "eid-1",
        "dev_id": "demo-dev",
        "event_kind": "commit_observed",
        "ts": "2026-08-11T12:00:00+00:00",
        "source": "git_commit",
        "payload": {"sha": "abc123", "diff": "some diff text", "repo": "demo-repo"},
    }
    event.update(overrides)
    return event


def _well_formed_row(**overrides) -> dict:
    row = {
        "row_id": "r1",
        "dev_id": "demo-dev",
        "repo": "demo-repo",
        "commit_sha": "abc123",
        "timestamp": "2026-08-11T12:00:00+00:00",
        "diff_depth": "truncated",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is demo-dev."},
            {"role": "tool", "content": "code committed\n<code>\ndiff\n</code>"},
            {"role": "twin", "content": "<think>\nreasoning\n</think>\n\nhypothesis"},
            {"role": "user", "content": "confirmed"},
        ],
        "feedback": {"free_text": "confirmed"},
        "provenance": "elicited",
        "skipped": False,
        "skip_count": 0,
    }
    row.update(overrides)
    return row


# --- audit_events: clean store -----------------------------------------------


def test_audit_events_ok_for_well_formed_events():
    events = [_well_formed_event(event_id="eid-1"), _well_formed_event(event_id="eid-2")]

    report = raw_audit.audit_events(events)

    assert report["ok"] is True
    assert report["total"] == 2
    assert report["violations"] == []


def test_audit_events_ok_for_empty_store():
    report = raw_audit.audit_events([])

    assert report["ok"] is True
    assert report["total"] == 0
    assert report["violations"] == []


# --- audit_events: four contamination classes ---------------------------------


def test_audit_events_detects_chatml_key_contamination():
    contaminated = _well_formed_event(event_id="bad-1")
    contaminated["payload"]["messages"] = [{"content": "hi"}]  # ChatML key leak

    report = raw_audit.audit_events([_well_formed_event(event_id="good-1"), contaminated])

    assert report["ok"] is False
    assert len(report["violations"]) == 1
    violation = report["violations"][0]
    assert violation["event_id"] == "bad-1"
    assert violation["error"]


def test_audit_events_detects_nested_role_key_contamination():
    contaminated = _well_formed_event(event_id="bad-2")
    contaminated["payload"]["turns"] = [{"nested": [{"role": "user"}]}]  # nested ChatML role key

    report = raw_audit.audit_events([contaminated])

    assert report["ok"] is False
    assert report["violations"][0]["event_id"] == "bad-2"
    assert "role" in report["violations"][0]["error"]


def test_audit_events_detects_scaffolding_substring_contamination():
    contaminated = _well_formed_event(event_id="bad-3")
    contaminated["payload"]["note"] = "<think>\nleaked reasoning\n</think>"  # scaffolding leak

    report = raw_audit.audit_events([contaminated])

    assert report["ok"] is False
    assert report["violations"][0]["event_id"] == "bad-3"


def test_audit_events_detects_truncating_diff_depth_contamination():
    contaminated = _well_formed_event(event_id="bad-4")
    contaminated["payload"]["diff_depth"] = "truncated"  # depth-truncated diff must never reach raw record

    report = raw_audit.audit_events([contaminated])

    assert report["ok"] is False
    assert report["violations"][0]["event_id"] == "bad-4"


def test_audit_events_reports_all_violations_not_just_first():
    bad_a = _well_formed_event(event_id="bad-a")
    bad_a["payload"]["diff_depth"] = "truncated"
    bad_b = _well_formed_event(event_id="bad-b")
    bad_b["payload"]["note"] = "<code>leak</code>"

    report = raw_audit.audit_events([bad_a, bad_b, _well_formed_event(event_id="good")])

    assert report["ok"] is False
    assert len(report["violations"]) == 2
    ids = {v["event_id"] for v in report["violations"]}
    assert ids == {"bad-a", "bad-b"}


# --- audit_events: missing schema_version -------------------------------------


def test_audit_events_detects_missing_schema_version():
    contaminated = _well_formed_event(event_id="bad-5")
    del contaminated["schema_version"]

    report = raw_audit.audit_events([contaminated])

    assert report["ok"] is False
    assert report["violations"][0]["event_id"] == "bad-5"
    assert "schema_version" in report["violations"][0]["error"]


# --- audit_events: by_kind + schema_versions histograms -----------------------


def test_audit_events_reports_by_kind_and_schema_versions():
    events = [
        _well_formed_event(event_id="e1", event_kind="commit_observed"),
        _well_formed_event(event_id="e2", event_kind="commit_observed"),
        _well_formed_event(event_id="e3", event_kind="feedback_given", payload={"row_id": "r1"}),
    ]

    report = raw_audit.audit_events(events)

    assert report["by_kind"] == {"commit_observed": 2, "feedback_given": 1}
    assert report["schema_versions"] == {"1": 3}


# --- audit_training_rows -------------------------------------------------------


def test_audit_training_rows_ok_for_well_formed_rows():
    rows = [_well_formed_row(row_id="r1"), _well_formed_row(row_id="r2")]

    report = raw_audit.audit_training_rows(rows)

    assert report["ok"] is True
    assert report["total"] == 2
    assert report["violations"] == []


def test_audit_training_rows_flags_shape_violation():
    bad_row = _well_formed_row(row_id="bad-row")
    bad_row["messages"] = bad_row["messages"][:2]  # wrong turn count

    report = raw_audit.audit_training_rows([bad_row, _well_formed_row(row_id="good-row")])

    assert report["ok"] is False
    assert report["total"] == 2
    assert len(report["violations"]) == 1
    assert report["violations"][0]["row_id"] == "bad-row"
    assert report["violations"][0]["error"]


def test_audit_training_rows_ok_for_empty_list():
    report = raw_audit.audit_training_rows([])

    assert report["ok"] is True
    assert report["total"] == 0


# --- audit_store: combines both audits -----------------------------------------


class _FakeStore:
    def __init__(self, events, rows):
        self._events = events
        self._rows = rows

    def list_raw_events(self, dev_id):
        return self._events

    def list_training_rows(self, dev_id):
        return self._rows


def test_audit_store_ok_when_both_clean():
    store = _FakeStore([_well_formed_event()], [_well_formed_row()])

    report = raw_audit.audit_store(store, "demo-dev")

    assert report["dev_id"] == "demo-dev"
    assert report["ok"] is True
    assert report["raw_events"]["ok"] is True
    assert report["training_rows"]["ok"] is True


def test_audit_store_not_ok_when_raw_events_fail():
    bad = _well_formed_event()
    bad["payload"]["diff_depth"] = "truncated"
    store = _FakeStore([bad], [_well_formed_row()])

    report = raw_audit.audit_store(store, "demo-dev")

    assert report["ok"] is False
    assert report["raw_events"]["ok"] is False
    assert report["training_rows"]["ok"] is True


def test_audit_store_not_ok_when_training_rows_fail():
    bad_row = _well_formed_row()
    bad_row["messages"] = bad_row["messages"][:1]
    store = _FakeStore([_well_formed_event()], [bad_row])

    report = raw_audit.audit_store(store, "demo-dev")

    assert report["ok"] is False
    assert report["raw_events"]["ok"] is True
    assert report["training_rows"]["ok"] is False


# --- main: exit codes + combined JSON output -----------------------------------


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


def test_main_exits_0_when_both_audits_pass(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    store.append_raw_event("demo-dev", _well_formed_event())
    store.append_training_row("demo-dev", _well_formed_row())

    exit_code = raw_audit.main(["--dev-id", "demo-dev"])

    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is True
    assert printed["raw_events"]["total"] == 1
    assert printed["training_rows"]["total"] == 1


def test_main_exits_1_when_raw_events_fail(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    bad = _well_formed_event()
    bad["payload"]["diff_depth"] = "truncated"
    store.append_raw_event("demo-dev", bad)

    exit_code = raw_audit.main(["--dev-id", "demo-dev"])

    assert exit_code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is False


def test_main_exits_1_when_training_rows_fail(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    store.append_raw_event("demo-dev", _well_formed_event())
    bad_row = _well_formed_row()
    bad_row["messages"] = bad_row["messages"][:1]
    store.append_training_row("demo-dev", bad_row)

    exit_code = raw_audit.main(["--dev-id", "demo-dev"])

    assert exit_code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is False
    assert printed["training_rows"]["ok"] is False


def test_main_report_carries_both_raw_event_and_training_row_totals(monkeypatch, store, capsys):
    monkeypatch.setattr("storage.provider.get_store", lambda: store)
    store.append_raw_event("demo-dev", _well_formed_event(event_id="e1"))
    store.append_raw_event("demo-dev", _well_formed_event(event_id="e2"))
    store.append_training_row("demo-dev", _well_formed_row())

    raw_audit.main(["--dev-id", "demo-dev"])

    printed = json.loads(capsys.readouterr().out)
    assert printed["raw_events"]["total"] == 2
    assert printed["training_rows"]["total"] == 1


# --- no forbidden-substring literal list of its own -----------------------------


def test_module_imports_purity_check_and_holds_no_forbidden_substring_list_of_its_own():
    source = _RAW_AUDIT_PATH.read_text(encoding="utf-8")
    assert "from capture.raw_event import assert_raw_event_shape" in source
    for substring in _FORBIDDEN_SUBSTRINGS:
        assert substring not in source, (
            f"raw_audit.py must not carry its own copy of the forbidden-substring "
            f"list -- found {substring!r} literally in the source"
        )
