"""Tests for capture/inquiry.py's pacing gate (quick task 260811-irz): the
two clamped config accessors, the pure `pacing_block_reason` predicate, and
the four wedge scenarios pinned at the `deliver_due_questions` level. Fully
offline: injected `now`, a local fake question store (mirrors
tests/test_inquiry_ask.py's `_FakeQuestionStore`), a stub async send_dm, no
model, no network, no Discord, no sleep.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from capture import config as capture_config
from capture import inquiry

_NOW = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)


# --- get_inquiry_max_open / get_inquiry_daily_budget (Task 1) ----------------


def test_get_inquiry_max_open_default_and_parse(monkeypatch):
    monkeypatch.delenv("TWIN_INQUIRY_MAX_OPEN", raising=False)
    assert capture_config.get_inquiry_max_open() == 1

    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "3")
    assert capture_config.get_inquiry_max_open() == 3

    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "garbage")
    assert capture_config.get_inquiry_max_open() == 1

    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "0")
    assert capture_config.get_inquiry_max_open() == 1

    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "-5")
    assert capture_config.get_inquiry_max_open() == 1


def test_get_inquiry_daily_budget_default_and_parse(monkeypatch):
    monkeypatch.delenv("TWIN_INQUIRY_DAILY_BUDGET", raising=False)
    assert capture_config.get_inquiry_daily_budget() == 12

    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "4")
    assert capture_config.get_inquiry_daily_budget() == 4

    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "garbage")
    assert capture_config.get_inquiry_daily_budget() == 12

    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "0")
    assert capture_config.get_inquiry_daily_budget() == 1


# --- pacing_block_reason (pure predicate, Task 2) -----------------------------


def test_pacing_block_reason_none_when_pending_is_only_record():
    pending = {"qid": "q-1", "state": "pending", "last_asked_at": None}
    reason = inquiry.pacing_block_reason(
        [pending], pending, now=_NOW, max_open=1, daily_budget=12
    )
    assert reason is None


def test_pacing_block_reason_open_cap_blocks_pending_at_cap():
    asked = {
        "qid": "q-1",
        "state": "asked",
        "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
    }
    pending = {"qid": "q-2", "state": "pending", "last_asked_at": None}
    records = [asked, pending]
    reason = inquiry.pacing_block_reason(
        records, pending, now=_NOW, max_open=1, daily_budget=12
    )
    assert reason is not None
    assert reason.startswith("open-cap")
    assert "1" in reason


def test_pacing_block_reason_open_cap_never_applies_to_reask_candidate():
    asked = {
        "qid": "q-1",
        "state": "asked",
        "last_asked_at": (_NOW - timedelta(hours=13)).isoformat(),
    }
    records = [asked]
    reason = inquiry.pacing_block_reason(
        records, asked, now=_NOW, max_open=1, daily_budget=12
    )
    assert reason is None


def test_pacing_block_reason_none_when_only_asked_record_is_about_to_expire():
    asked = {
        "qid": "q-1",
        "state": "asked",
        "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
    }
    pending = {"qid": "q-2", "state": "pending", "last_asked_at": None}
    records = [asked, pending]
    reason = inquiry.pacing_block_reason(
        records, pending, now=_NOW, max_open=1, daily_budget=12, to_expire=[asked]
    )
    assert reason is None


@pytest.mark.parametrize("candidate_state", ["pending", "asked"])
def test_pacing_block_reason_daily_budget_blocks_both_candidate_kinds(candidate_state):
    sent = {
        "qid": "q-sent",
        "state": "answered",
        "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
    }
    candidate_last_asked = (
        (_NOW - timedelta(hours=13)).isoformat() if candidate_state == "asked" else None
    )
    candidate = {"qid": "q-c", "state": candidate_state, "last_asked_at": candidate_last_asked}
    records = [sent, candidate]
    reason = inquiry.pacing_block_reason(
        records, candidate, now=_NOW, max_open=5, daily_budget=1
    )
    assert reason is not None
    assert reason.startswith("daily-budget")
    assert "1" in reason


def test_pacing_block_reason_none_when_sends_older_than_24h():
    old_sent = {
        "qid": "q-old",
        "state": "answered",
        "last_asked_at": (_NOW - timedelta(hours=25)).isoformat(),
    }
    pending = {"qid": "q-2", "state": "pending", "last_asked_at": None}
    records = [old_sent, pending]
    reason = inquiry.pacing_block_reason(
        records, pending, now=_NOW, max_open=5, daily_budget=1
    )
    assert reason is None


def test_pacing_block_reason_strings_contain_observed_count_and_limit():
    asked_records = [
        {
            "qid": f"q-{i}",
            "state": "asked",
            "last_asked_at": (_NOW - timedelta(hours=1)).isoformat(),
        }
        for i in range(3)
    ]
    pending = {"qid": "q-p", "state": "pending", "last_asked_at": None}
    records = asked_records + [pending]
    reason = inquiry.pacing_block_reason(
        records, pending, now=_NOW, max_open=2, daily_budget=99
    )
    assert reason is not None
    assert "3" in reason  # observed open count
    assert "2" in reason  # configured max_open


def test_pacing_block_reason_missing_or_unparseable_last_asked_at_never_raises_or_counts():
    weird_records = [
        {"qid": "q-1", "state": "answered", "last_asked_at": None},
        {"qid": "q-2", "state": "answered", "last_asked_at": "not-a-date"},
    ]
    pending = {"qid": "q-p", "state": "pending", "last_asked_at": None}
    records = weird_records + [pending]
    reason = inquiry.pacing_block_reason(
        records, pending, now=_NOW, max_open=5, daily_budget=1
    )
    assert reason is None


# --- Delivery-level wedge scenarios (Task 2) ----------------------------------


class _FakeQuestionStore:
    """Mirrors tests/test_inquiry_ask.py's `_FakeQuestionStore` exactly."""

    def __init__(self):
        self._by_dev: dict[str, dict[str, dict]] = {}

    def put_question(self, dev_id, record):
        self._by_dev.setdefault(dev_id, {})[record["qid"]] = dict(record)
        return record

    def list_questions(self, dev_id):
        return [dict(r) for r in self._by_dev.get(dev_id, {}).values()]

    def get_question(self, dev_id, qid):
        rec = self._by_dev.get(dev_id, {}).get(qid)
        return dict(rec) if rec is not None else None

    def update_question(self, dev_id, qid, patch):
        bucket = self._by_dev.get(dev_id, {})
        current = bucket.get(qid)
        if current is None:
            return None
        current.update(patch)
        return dict(current)

    def list_dev_ids_with_questions(self):
        return list(self._by_dev.keys())


def _seed_record(store, dev_id="dev-a", **overrides):
    record = inquiry.build_question_record(dev_id, "repo", "abc1234def", "why?", now=_NOW)
    record.update(overrides)
    store.put_question(dev_id, record)
    return record


async def _stub_send_dm_ok(dev_id, text):
    return True


def test_wedge_a_open_cap_blocks_second_pending_until_first_resolved(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "1")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "99")

    store = _FakeQuestionStore()
    _seed_record(
        store,
        dev_id="dev-a",
        qid="q-first",
        state="asked",
        asked_count=1,
        last_asked_at=(_NOW - timedelta(hours=1)).isoformat(),
    )
    _seed_record(
        store, dev_id="dev-a", qid="q-second", state="pending", asked_count=0, last_asked_at=None
    )

    calls = []

    async def stub_send_dm(dev_id, text):
        calls.append(text)
        return True

    # Second (pending) question is blocked while the first is still open.
    result1 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=_NOW, send_dm=stub_send_dm)
    )
    assert result1 is None
    assert calls == []
    assert store.get_question("dev-a", "q-second")["state"] == "pending"

    # Resolve the first (answered) -> next tick sends the pending one.
    answered = inquiry.apply_transition(store.get_question("dev-a", "q-first"), "answered", now=_NOW)
    store.update_question("dev-a", "q-first", answered)

    later = _NOW + timedelta(minutes=5)
    result2 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=later, send_dm=stub_send_dm)
    )
    assert result2 is not None
    assert result2["qid"] == "q-second"
    assert result2["state"] == "asked"
    assert len(calls) == 1


def test_wedge_b_over_cap_record_expires_on_gated_tick_and_frees_slot_next_tick(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "1")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "1")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "1")

    store = _FakeQuestionStore()
    _seed_record(
        store,
        dev_id="dev-a",
        qid="q-over",
        state="asked",
        asked_count=2,  # exceeds max_reasks=1
        last_asked_at=(_NOW - timedelta(hours=1)).isoformat(),  # a real send, within 24h
    )
    _seed_record(
        store, dev_id="dev-a", qid="q-pending", state="pending", asked_count=0, last_asked_at=None
    )

    calls = []

    async def stub_send_dm(dev_id, text):
        calls.append(text)
        return True

    # Tick 1: q-over is retired to expired (past max_reasks) even though the
    # daily budget (exhausted by q-over's own recent send) gates the pending
    # candidate's send on this same tick.
    result1 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=_NOW, send_dm=stub_send_dm)
    )
    assert result1 is None
    assert calls == []
    assert store.get_question("dev-a", "q-over")["state"] == "expired"
    assert store.get_question("dev-a", "q-pending")["state"] == "pending"

    # Tick 2 (past the rolling 24h window): the freed slot + rolled budget
    # let the pending question send.
    later = _NOW + timedelta(hours=25)
    result2 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=later, send_dm=stub_send_dm)
    )
    assert result2 is not None
    assert result2["qid"] == "q-pending"
    assert len(calls) == 1


def test_wedge_c_reask_sent_even_at_open_cap(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "1")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "99")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_REASKS", "2")

    store = _FakeQuestionStore()
    _seed_record(
        store,
        dev_id="dev-a",
        qid="q-reask",
        state="asked",
        asked_count=1,  # under the cap of 2
        last_asked_at=(_NOW - timedelta(hours=13)).isoformat(),  # past the 12h floor
    )

    calls = []

    async def stub_send_dm(dev_id, text):
        calls.append(text)
        return True

    result = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=_NOW, send_dm=stub_send_dm)
    )
    assert result is not None
    assert result["qid"] == "q-reask"
    assert result["asked_count"] == 2
    assert len(calls) == 1


def test_wedge_d_daily_budget_suppresses_then_permits_once_window_rolls(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "00:00-00:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "5")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "1")

    store = _FakeQuestionStore()
    _seed_record(
        store,
        dev_id="dev-a",
        qid="q-sent",
        state="answered",
        asked_count=1,
        last_asked_at=(_NOW - timedelta(hours=1)).isoformat(),
    )
    _seed_record(
        store, dev_id="dev-a", qid="q-pending", state="pending", asked_count=0, last_asked_at=None
    )

    calls = []

    async def stub_send_dm(dev_id, text):
        calls.append(text)
        return True

    result1 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=_NOW, send_dm=stub_send_dm)
    )
    assert result1 is None
    assert calls == []

    later = _NOW + timedelta(hours=25)
    result2 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=later, send_dm=stub_send_dm)
    )
    assert result2 is not None
    assert result2["qid"] == "q-pending"
    assert len(calls) == 1


def test_pacing_log_line_present_only_on_suppressed_tick(monkeypatch, capsys):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    monkeypatch.setenv("TWIN_TRAINING_SCHEDULE", "18:00-08:00")
    monkeypatch.setenv("TWIN_DEFAULT_TZ", "UTC")
    monkeypatch.setenv("TWIN_INQUIRY_MAX_OPEN", "1")
    monkeypatch.setenv("TWIN_INQUIRY_DAILY_BUDGET", "99")

    store = _FakeQuestionStore()
    _seed_record(
        store,
        dev_id="dev-a",
        qid="q-asked",
        state="asked",
        asked_count=1,
        last_asked_at=(_NOW - timedelta(hours=1)).isoformat(),
    )
    _seed_record(
        store, dev_id="dev-a", qid="q-pending", state="pending", asked_count=0, last_asked_at=None
    )

    not_quiet = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)  # outside 18:00-08:00

    # (1) Suppressed tick (open-cap): log line present, names the gate.
    result1 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=not_quiet, send_dm=_stub_send_dm_ok)
    )
    assert result1 is None
    out1 = capsys.readouterr().out
    assert out1.count("[inquiry]") == 1
    assert "pacing suppressed" in out1
    assert "open-cap" in out1

    # (2) Sending tick: resolve the open one, the pending one now sends ->
    # no pacing log line.
    answered = inquiry.apply_transition(
        store.get_question("dev-a", "q-asked"), "answered", now=not_quiet
    )
    store.update_question("dev-a", "q-asked", answered)
    result2 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=not_quiet, send_dm=_stub_send_dm_ok)
    )
    assert result2 is not None
    out2 = capsys.readouterr().out
    assert "pacing suppressed" not in out2

    # (3) Quiet-hours tick: short-circuits before the gate -> no log line.
    quiet_now = datetime(2026, 8, 9, 20, 0, tzinfo=timezone.utc)  # inside 18:00-08:00
    result3 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=quiet_now, send_dm=_stub_send_dm_ok)
    )
    assert result3 is None
    out3 = capsys.readouterr().out
    assert "pacing suppressed" not in out3

    # (4) No-candidate tick: everything terminal -> no pacing log line.
    store.update_question("dev-a", "q-pending", {"state": "declined"})
    result4 = asyncio.run(
        inquiry.deliver_due_questions("dev-a", store, now=not_quiet, send_dm=_stub_send_dm_ok)
    )
    assert result4 is None
    out4 = capsys.readouterr().out
    assert "pacing suppressed" not in out4
