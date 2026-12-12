"""TWIN_TRAIN_MIN_CORRECTIONS -- the configurable train-floor
(quick 261031-rmz A3).

Deck: "collect 80 corrections before training; retrieval wins below the
crossover". Per the user the knob ships INERT (default 0 = no floor) so it can
be set to 80 later without a code change. Gated at all THREE dispatch entry
points: POST /training/dispatch, run_manual_training, _maybe_scheduled_dispatch.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture.config import get_train_min_corrections
from capture.security import require_secret
from routers import training as training_router
from storage.provider import get_store
from training.dataset_builder import count_corrections


def _row(i: int, *, skipped: bool | None = None, source: str = "commit") -> dict:
    tool = ("code committed\n<code>\nx\n</code>" if source == "commit"
            else "question asked\n<question>\nq\n</question>")
    row = {
        "row_id": f"r{i}",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": tool},
            {"role": "twin", "content": "<think>\n\n</think>\n\nh"},
            {"role": "user", "content": f"correction {i}"},
        ],
    }
    if skipped is not None:
        row["skipped"] = skipped
    return row


def _partial(i: int) -> dict:
    """Feedback appended for a commit that never produced a hypothesis row."""
    return {"commit_sha": f"c{i}", "feedback": {"free_text": "x"}}


# --- config knob ----------------------------------------------------------------

def test_floor_defaults_to_zero_no_floor(monkeypatch):
    monkeypatch.delenv("TWIN_TRAIN_MIN_CORRECTIONS", raising=False)
    assert get_train_min_corrections() == 0


@pytest.mark.parametrize("raw,expected", [("80", 80), ("0", 0), ("-5", 0), ("abc", 0), ("", 0)])
def test_floor_parse_and_fail_safe(monkeypatch, raw, expected):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", raw)
    assert get_train_min_corrections() == expected


# --- count_corrections: what counts toward the floor ------------------------------

def test_count_corrections_counts_wellformed_four_turn_rows_only():
    rows = [_row(1), _row(2, source="conversation"), _partial(3), {"id": "r1"},
            {"messages": [{"role": "system", "content": "s"}]}]
    assert count_corrections(rows) == 2


def test_count_corrections_excludes_manually_pruned_rows():
    rows = [_row(1), _row(2, skipped=True), _row(3, skipped=False)]
    assert count_corrections(rows) == 2


def test_count_corrections_empty():
    assert count_corrections([]) == 0


# --- the shared gate -----------------------------------------------------------------

def test_gate_is_inert_at_default_and_does_not_even_inspect_rows(monkeypatch):
    monkeypatch.delenv("TWIN_TRAIN_MIN_CORRECTIONS", raising=False)
    assert training_router._below_train_floor([{"id": "malformed"}]) == (False, 0, 0)
    assert training_router._below_train_floor([]) == (False, 0, 0)


def test_gate_blocks_below_floor_and_passes_at_floor(monkeypatch):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "5")
    assert training_router._below_train_floor([_row(i) for i in range(4)]) == (True, 4, 5)
    assert training_router._below_train_floor([_row(i) for i in range(5)]) == (False, 5, 5)


def test_gate_counts_corrections_not_partials(monkeypatch):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "5")
    rows = [_row(i) for i in range(3)] + [_partial(i) for i in range(10)]
    assert training_router._below_train_floor(rows) == (True, 3, 5)


# --- the three dispatch entry points ---------------------------------------------------

class _Store:
    def __init__(self, rows):
        self.rows = rows

    def list_training_rows(self, dev_id):
        return self.rows

    def list_style_rows(self, dev_id):
        return []

    def get_active_adapter(self, dev_id):
        return None

    def get_kv(self, dev_id):
        return {}

    def set_kv(self, dev_id, patch):
        return dict(patch)

    def list_adapter_versions(self, dev_id):
        return []

    def adapters_dir(self, dev_id):
        return "/tmp/fake-adapters-train-floor"


class _Dispatcher:
    def __init__(self):
        self.dispatch_calls = []

    def dispatch(self, dev_id, config):
        self.dispatch_calls.append((dev_id, config))
        return "job-1"

    def poll(self, job_id):
        return "failed"  # run_manual_training exits cleanly without activating


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("TWIN_TRAIN_MIN_CORRECTIONS", raising=False)
    training_router._job_dev_ids.clear()
    training_router._completed_job_ids.clear()
    training_router._style_cursor_ends.clear()
    training_router._last_scheduled_dispatch_date = None
    yield
    training_router._job_dev_ids.clear()
    training_router._completed_job_ids.clear()
    training_router._style_cursor_ends.clear()
    training_router._last_scheduled_dispatch_date = None


@pytest.fixture
def dispatcher(monkeypatch):
    d = _Dispatcher()
    monkeypatch.setattr(training_router, "dispatcher", d)
    return d


def _client(store) -> TestClient:
    app = FastAPI()
    app.include_router(training_router.router)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[require_secret] = lambda: None
    return TestClient(app)


IN_WINDOW = datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc)


def _manual(store):
    msgs: list[str] = []

    async def notify(t):
        msgs.append(t)

    status = asyncio.run(training_router.run_manual_training(
        "demo-dev", notify, store=store, poll_interval_s=0))
    return status, msgs


# /dispatch

def test_dispatch_endpoint_default_floor_never_blocks_even_a_tiny_corpus(dispatcher):
    resp = _client(_Store([_row(1)])).post("/training/dispatch", json={"dev_id": "demo-dev"})
    assert resp.status_code == 200 and resp.json() == {"job_id": "job-1"}


def test_dispatch_endpoint_blocks_below_floor_with_409(monkeypatch, dispatcher):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "80")
    resp = _client(_Store([_row(i) for i in range(10)])).post(
        "/training/dispatch", json={"dev_id": "demo-dev"})
    assert resp.status_code == 409
    assert "below train floor (10 < 80" in resp.json()["detail"]
    assert dispatcher.dispatch_calls == []


def test_dispatch_endpoint_dispatches_at_or_above_floor(monkeypatch, dispatcher):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "10")
    resp = _client(_Store([_row(i) for i in range(10)])).post(
        "/training/dispatch", json={"dev_id": "demo-dev"})
    assert resp.status_code == 200
    assert len(dispatcher.dispatch_calls) == 1


# run_manual_training

def test_manual_training_default_floor_dispatches(dispatcher):
    status, _ = _manual(_Store([_row(1)]))
    assert status != "below-floor"
    assert len(dispatcher.dispatch_calls) == 1


def test_manual_training_below_floor_skips_and_tells_the_user(monkeypatch, dispatcher):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "80")
    status, msgs = _manual(_Store([_row(i) for i in range(10)] + [_partial(i) for i in range(200)]))
    assert status == "below-floor"
    assert dispatcher.dispatch_calls == []
    assert any("10" in m and "80" in m for m in msgs)


def test_manual_training_empty_corpus_is_still_no_data_not_below_floor(monkeypatch, dispatcher):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "80")
    status, _ = _manual(_Store([]))
    assert status == "no-data"


# _maybe_scheduled_dispatch

def test_scheduled_default_floor_fires(dispatcher):
    job = training_router._maybe_scheduled_dispatch(_Store([_row(1)]), dev_id="demo-dev", now=IN_WINDOW)
    assert job == "job-1"


def test_scheduled_below_floor_skips_and_does_not_burn_the_days_slot(monkeypatch, dispatcher):
    monkeypatch.setenv("TWIN_TRAIN_MIN_CORRECTIONS", "80")
    store = _Store([_row(i) for i in range(10)])
    assert training_router._maybe_scheduled_dispatch(store, dev_id="demo-dev", now=IN_WINDOW) is None
    assert dispatcher.dispatch_calls == []
    assert training_router._last_scheduled_dispatch_date is None  # slot not burned

    store.rows = [_row(i) for i in range(80)]  # crosses the floor later the same day
    assert training_router._maybe_scheduled_dispatch(store, dev_id="demo-dev", now=IN_WINDOW) == "job-1"
