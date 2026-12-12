"""Tests for capture/seed_questions.py's per-use-case seed sets (quick task
261018-lmr).

This file is the ENFORCEMENT that `seed_questions.py`'s own docstring claimed
("enforced by this plan's tests") and that MEASURABLY did not exist on this
branch or on `rescue/k2-deployed-20260822` -- the original 18 off-boarding
seeds shipped unguarded. The shape assertions call the REAL
`inquiry._clean_question` rather than re-implementing its rules, so they
cannot drift from the production filter, and every positive check has a
negative control that goes through the SAME helper.

Fully offline, in the style of tests/test_inquiry_ask.py: a local fake store,
an injected `now`, no model, no network, no Discord, no sleep.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from capture import inquiry, seed_questions
from capture.seed_questions import (
    DEFAULT_SEED_SET,
    MARKETING_SEEDS,
    OFFBOARDING_SEEDS,
    SEED_QUESTIONS,
    SEED_SETS,
)

_NOW = datetime(2026, 10, 18, 12, 0, tzinfo=timezone.utc)

# ---------------------------------------------------------------------------
# PROVENANCE OF THE FROZEN BASELINE (read this before touching it).
#
# `_FROZEN_OFFBOARDING_18` below is a snapshot of the 18 off-boarding seeds as
# they stood BEFORE quick task 261018-lmr, taken from commit 7c2f50c9 on
# `port/d01-capture-reconciliation`. It was generated MECHANICALLY, never
# typed, and it must NEVER be edited to make a test pass.
#
# To RE-DERIVE it (prints the literal to stdout; diff it against the block
# below -- they must be identical). `$OUT` is any scratch directory:
#
#   OUT=/path/to/scratch
#   W=/path/to/ai_twin_d01_port
#   git -C $W show 7c2f50c9:tsuin_server2/capture/seed_questions.py > "$OUT/seed_questions_pre.py"
#   PYTHONPATH=$W/tsuin_server2 <python3.10+> -c "
#   import importlib.util, sys
#   spec = importlib.util.spec_from_file_location('seed_questions_pre', sys.argv[1])
#   m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
#   print('_FROZEN_OFFBOARDING_18 = (')
#   for s in m.SEED_QUESTIONS:
#       print('    ' + repr((s['seed_key'], s['question'], s['selection_score'])) + ',')
#   print(')')
#   " "$OUT/seed_questions_pre.py"
#
# (In the pre-change file the tuple is still called `SEED_QUESTIONS`; that is
# why the command reads that name.)
#
# WHY THE COMPARISON MUST NOT BE MADE AGAINST THE BACK-COMPAT `SEED_QUESTIONS`
# ALIAS: after this change `SEED_QUESTIONS is OFFBOARDING_SEEDS`, so comparing
# the tuple to the alias compares it to ITSELF. That is circular -- it passes
# whatever anyone does to the tuple, and proves nothing about k2 behaviour
# being unchanged. Only an independent snapshot taken from the pre-change
# commit can detect a reworded question, a changed score, or a reordering.
# ---------------------------------------------------------------------------
# Generated mechanically from the pre-change module at 7c2f50c9; see above. Never edit
# to make a test pass.
_FROZEN_OFFBOARDING_18 = (
    ('seed:projects', 'What did you focus on during your internship?', 100.0),
    ('seed:delivered', "What parts are actually completed, and what's still half done?", 99.0),
    ('seed:test-worth-writing', 'What made a test case worth writing when you covered `BaseProtocol` and `Crc16Util`?', 98.14),
    ('seed:future-cancel', 'What happened when you tried the `Future.cancel(true)` fix for the slot that keeps charging after a stop?', 98.13),
    ('seed:task4-remaining', 'What remains in task 4 that you would pick up first if you had one more day?', 98.12),
    ('seed:thread-pool-choice', 'Why did a cached thread pool suit this better than a fixed-size pool, given how many slots a real charger has?', 98.11),
    ('seed:crc-computation', 'How is the CRC in `Crc16Util` actually computed for a frame?', 98.1),
    ('seed:golden-frames', 'Where did the golden frames come from, and what makes one trustworthy enough to test against?', 98.09),
    ('seed:sdk-ownership', 'Why is the `charger-iot-sdk` treated as unmodifiable, and who owns it?', 98.08),
    ('seed:node-backend-contract', 'What does the Node backend have to get right when it talks to the gateway?', 98.07),
    ('seed:http-malformed-start', 'What does the HTTP control plane do when a start payload is missing a field or is malformed?', 98.06),
    ('seed:charger-reconnect', 'What happens when a charger reconnects or logs in twice while a session is still open?', 98.05),
    ('seed:sessions-eviction', 'How are entries removed from the `sessions` map when a charge ends or errors?', 98.04),
    ('seed:serial-assignment', 'Who assigns the SERIAL number, and what happens when it wraps around?', 98.03),
    ('seed:heartbeat-timeout', 'What should the gateway do when a charger stops sending heartbeats?', 98.02),
    ('seed:pr-review-focus', 'What should whoever reviews your open pull requests look at most carefully?', 98.01),
    ('seed:trip-up', 'What might trip someone up when they look at this?', 98.0),
    ('seed:timezone', 'Which time zone do you usually work in?', 97.0),
)

# The tokens that must never reach Jordan's twin: Kai's EV-charger material.
_OFFBOARDING_ONLY_TOKENS = (
    "Crc16Util",
    "BaseProtocol",
    "charger-iot-sdk",
    "Future.cancel",
    "SERIAL",
    "internship",
)

_OFFBOARDING_DEFAULT_KEYS = [t[0] for t in _FROZEN_OFFBOARDING_18]
_MARKETING_KEYS = [s["seed_key"] for s in MARKETING_SEEDS]
# Keys that exist ONLY in the off-boarding set: 14 of the 18 (the plan's prose
# said 15; MEASURED is 14). The shared three (delivered / trip-up / timezone)
# plus the projects opener are in both sets.
_OFFBOARDING_ONLY_KEYS = [k for k in _OFFBOARDING_DEFAULT_KEYS if k not in set(_MARKETING_KEYS)]


class _FakeQuestionStore:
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

    # `main()` also reads these two for its reporting-only counters.
    def counts(self, dev_id):
        return {"feedbacks": 0}

    def list_raw_events(self, dev_id):
        return []


def _assert_seed_shape(question: str) -> None:
    """The ONE shape rule-set. Raises AssertionError on any violation. Both the
    positive test and the negative control go through this same helper, which
    is what proves the check discriminates."""
    assert "\n" not in question and "\r" not in question, "must be a single line"
    assert question.count("?") == 1, "must contain exactly one '?'"
    assert question.endswith("?"), "must end with '?'"
    assert len(question) <= 300, "must be at most 300 characters"
    lowered = question.lower()
    for opener in inquiry._REJECTED_OPENERS:
        assert not lowered.startswith(opener), f"diff-restating opener {opener!r}"
    for opener in inquiry._CLOSED_OPENERS:
        assert not lowered.startswith(opener), f"closed opener {opener!r}"
    # The mechanism-ran assertion: the REAL production filter returns it unchanged.
    assert inquiry._clean_question(question) == question, "real _clean_question altered or rejected it"


_ALL_SEEDS = [
    pytest.param(set_name, seed, id=f"{set_name}::{seed['seed_key']}")
    for set_name, seeds in SEED_SETS.items()
    for seed in seeds
]


# --- 1. shape ---------------------------------------------------------------


@pytest.mark.parametrize("set_name,seed", _ALL_SEEDS)
def test_every_seed_survives_the_real_clean_question(set_name, seed):
    _assert_seed_shape(seed["question"])


# --- 2. negative control ----------------------------------------------------

_MALFORMED = [
    pytest.param("Did you ship the cache?", id="closed-opener"),
    pytest.param("What files changed in this commit?", id="diff-restating-opener"),
    pytest.param("Why? Really? Okay?", id="two-question-marks"),
    pytest.param("No question mark here", id="no-question-mark"),
]


@pytest.mark.parametrize("bad", _MALFORMED)
def test_shape_check_rejects_a_malformed_question(bad):
    with pytest.raises(AssertionError):
        _assert_seed_shape(bad)
    # And the real filter agrees these are bad, so the control is not rejected
    # for some reason of the helper's own invention.
    assert inquiry._clean_question(bad) is None


# --- 3. byte-identity of the default set ------------------------------------


def test_offboarding_set_equals_the_frozen_pre_change_snapshot_in_order():
    actual = [(s["seed_key"], s["question"], s["selection_score"]) for s in OFFBOARDING_SEEDS]
    assert actual == list(_FROZEN_OFFBOARDING_18)


def test_back_compat_alias_and_default_registry_point_at_the_offboarding_set():
    assert SEED_QUESTIONS is OFFBOARDING_SEEDS
    assert SEED_SETS[DEFAULT_SEED_SET] is OFFBOARDING_SEEDS
    assert DEFAULT_SEED_SET == "offboarding"


# --- 4. uniqueness / ordering -----------------------------------------------


@pytest.mark.parametrize("set_name", sorted(SEED_SETS))
def test_keys_and_scores_are_unique_and_scores_strictly_descend(set_name):
    seeds = SEED_SETS[set_name]
    keys = [s["seed_key"] for s in seeds]
    scores = [s["selection_score"] for s in seeds]
    assert len(set(keys)) == len(keys)
    # A tie makes ask order undefined: select_next_to_send orders on score alone.
    assert len(set(scores)) == len(scores)
    # Strictly descending, so tuple order IS ask order.
    assert all(a > b for a, b in zip(scores, scores[1:]))


# --- 5. CLI -----------------------------------------------------------------


def test_cli_default_writes_exactly_the_18_offboarding_keys_in_frozen_order(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    summary = seed_questions.main(["--dev-id", "k2"], now=_NOW, store=store)

    assert summary["seed_set"] == "offboarding"
    # `seeded` is built from the written records in enqueue order.
    assert [s["seed_key"] for s in summary["seeded"]] == _OFFBOARDING_DEFAULT_KEYS
    assert len(store.list_questions("k2")) == 18
    assert {r["topic_key"] for r in store.list_questions("k2")} == set(_OFFBOARDING_DEFAULT_KEYS)
    assert {r["selection_signals"]["seed_set"] for r in store.list_questions("k2")} == {"offboarding"}


def test_cli_marketing_writes_the_14_marketing_keys_and_no_offboarding_only_key(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    summary = seed_questions.main(
        ["--dev-id", "j2", "--seed-set", "marketing"], now=_NOW, store=store
    )

    assert summary["seed_set"] == "marketing"
    records = store.list_questions("j2")
    written_keys = [r["topic_key"] for r in records]
    assert sorted(written_keys) == sorted(_MARKETING_KEYS)
    assert len(records) == 14
    assert len(_OFFBOARDING_ONLY_KEYS) == 14
    assert not set(written_keys) & set(_OFFBOARDING_ONLY_KEYS)
    # skipped_existing must describe the SELECTED set (nothing skipped on a fresh store).
    assert summary["skipped_existing"] == []
    for record in records:
        signals = record["selection_signals"]
        assert signals["seeded"] is True
        assert signals["seed_key"] == record["topic_key"]
        assert signals["seed_set"] == "marketing"


def test_cli_rerun_is_idempotent_and_skipped_existing_names_the_selected_set(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    seed_questions.main(["--dev-id", "j2", "--seed-set", "marketing"], now=_NOW, store=store)
    again = seed_questions.main(["--dev-id", "j2", "--seed-set", "marketing"], now=_NOW, store=store)

    assert again["seeded"] == []
    assert sorted(again["skipped_existing"]) == sorted(_MARKETING_KEYS)
    assert len(store.list_questions("j2")) == 14


def test_cli_unknown_seed_set_exits_nonzero_names_valid_sets_and_enqueues_nothing(monkeypatch, capsys):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    with pytest.raises(SystemExit) as excinfo:
        seed_questions.main(["--dev-id", "j2", "--seed-set", "nonsense"], now=_NOW, store=store)

    assert excinfo.value.code not in (0, None)
    err = capsys.readouterr().err
    assert "marketing" in err and "offboarding" in err
    assert store.list_questions("j2") == []


def test_enqueue_provenance_stamp_never_labels_an_injected_tuple_as_offboarding(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)
    store = _FakeQuestionStore()
    injected = ({"seed_key": "seed:x", "question": "Why this approach?", "selection_score": 1.0},)
    written = seed_questions.enqueue_seed_questions(store, "dx", now=_NOW, seeds=injected)
    assert [r["selection_signals"]["seed_set"] for r in written] == ["custom"]

    default_written = seed_questions.enqueue_seed_questions(store, "dy", now=_NOW)
    assert {r["selection_signals"]["seed_set"] for r in default_written} == {DEFAULT_SEED_SET}


# --- 6. cross-contamination -------------------------------------------------


def _tokens_found(store, dev_id):
    text = " ".join(r["question"] for r in store.list_questions(dev_id)).lower()
    return {tok for tok in _OFFBOARDING_ONLY_TOKENS if tok.lower() in text}


def test_marketing_records_carry_no_offboarding_material_and_the_scan_can_see_it(monkeypatch):
    monkeypatch.delenv("TWIN_INQUISITIVE_GATE", raising=False)

    marketing_store = _FakeQuestionStore()
    seed_questions.main(["--dev-id", "j2", "--seed-set", "marketing"], now=_NOW, store=marketing_store)
    # Read back out of the STORE, not the constant: assert the mechanism ran.
    assert len(marketing_store.list_questions("j2")) == 14
    assert _tokens_found(marketing_store, "j2") == set()

    # Negative control: the same scan over the default set finds ALL SIX.
    default_store = _FakeQuestionStore()
    seed_questions.main(["--dev-id", "k2"], now=_NOW, store=default_store)
    assert len(default_store.list_questions("k2")) == 18
    assert _tokens_found(default_store, "k2") == set(_OFFBOARDING_ONLY_TOKENS)
