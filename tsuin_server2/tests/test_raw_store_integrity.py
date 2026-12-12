"""The audit that re-runs as events accumulate (phase criterion 3 / BETA-06).

`research/PITFALLS.md` Pitfall 3's named warning sign is a structural check
that "was run only once at the start." This module is the counter-measure:
it reads the REAL per-developer corpus (when one is present on this
machine) and re-runs `capture.raw_audit.audit_store` against it every time
the test suite runs, for the rest of the sprint -- not a command someone
has to remember to type after each session.

Strictly READ-ONLY. This module never calls any store mutator method (no
appending, no puts, no writes -- only the two `list_*` read accessors) and
never copies real data into a `tmp_path` fixture -- it opens the real tree
only through `FsCorpusStore`'s read methods (`list_raw_events` /
`list_training_rows`), exactly as `capture.raw_audit.main` does when an
operator runs it by hand.

The corpus root and dev id are resolved from the environment the same way
the running backend resolves them (`capture.config.get_data_dir()` /
`storage.paths.corpus_root`, `TWIN_DEV_ID`) -- never hard-coded -- so this
test targets whatever real corpus this machine actually has, not an
invented path. When no real corpus is present (CI, a fresh clone, a
machine that is not the capture box), every test here SKIPS with an
explicit, loud reason -- "it skipped everywhere" must never be mistaken
for "it passed everywhere" (run with `-rs` to see the reasons).

No `@pytest.mark.integration` marker: this repo has no pytest marker
registry (no `pytest.ini`/`pyproject.toml` `[tool.pytest.ini_options]`
`markers` section), and introducing one here would add warning noise to a
suite that already carries pre-existing failures elsewhere -- out of this
plan's scope.
"""

from __future__ import annotations

import os

import pytest

from capture.config import get_data_dir
from capture.raw_audit import audit_store
from capture.raw_event import EVENT_KINDS
from storage.fs_corpus_store import FsCorpusStore
from storage.paths import corpus_root

# The three DEVELOPER-authored EVENT_KINDS members (mirrors
# capture/capture_heartbeat.py's _DEVELOPER_KINDS) -- kept as a local
# constant rather than importing capture_heartbeat, since this module only
# needs the membership check, not the heartbeat's windowing behavior.
_DEVELOPER_KINDS = ("developer_answered", "feedback_given", "correction_given")
assert set(_DEVELOPER_KINDS) <= EVENT_KINDS  # guard against the two lists drifting apart


def _resolve_real_corpus_or_skip():
    """Resolve (base_dir, dev_id) exactly the way the running backend does,
    or `pytest.skip` with an explicit, actionable reason. Never raises."""
    dev_id = os.environ.get("TWIN_DEV_ID")
    if not dev_id:
        pytest.skip("TWIN_DEV_ID is not set on this machine -- no real corpus to audit.")

    base_dir = get_data_dir()
    try:
        root = corpus_root(base_dir, dev_id)
    except ValueError as exc:
        pytest.skip(f"TWIN_DEV_ID={dev_id!r} does not resolve to a valid corpus path: {exc}")

    raw_events_path = root / "events" / "raw_events.jsonl"
    if not raw_events_path.is_file():
        pytest.skip(
            f"No real raw-event stream found for dev_id={dev_id!r} under {base_dir} "
            f"({raw_events_path} does not exist) -- this is not the capture box, or "
            "no session has been captured on it yet."
        )

    return base_dir, dev_id


def test_real_store_raw_events_pass_the_structural_audit():
    base_dir, dev_id = _resolve_real_corpus_or_skip()
    store = FsCorpusStore(base_dir)  # read-only use: list_raw_events/list_training_rows only.

    report = audit_store(store, dev_id)

    if not report["raw_events"]["ok"]:
        first_few = report["raw_events"]["violations"][:5]
        detail = "; ".join(f"{v['event_id']}: {v['error']}" for v in first_few)
        pytest.fail(
            f"raw-event store-wide audit found {len(report['raw_events']['violations'])} "
            f"violation(s) for dev_id={dev_id!r}: {detail}"
        )


def test_real_store_training_rows_are_shape_valid_and_non_empty():
    base_dir, dev_id = _resolve_real_corpus_or_skip()
    store = FsCorpusStore(base_dir)  # read-only use: list_raw_events/list_training_rows only.

    report = audit_store(store, dev_id)

    if not report["training_rows"]["ok"]:
        first_few = report["training_rows"]["violations"][:5]
        detail = "; ".join(f"{v['row_id']}: {v['error']}" for v in first_few)
        pytest.fail(
            f"training_rows.jsonl shape audit found "
            f"{len(report['training_rows']['violations'])} violation(s) for dev_id={dev_id!r}: {detail}"
        )
    # The additive-not-replacement invariant, measured: training_rows.jsonl
    # must still be growing, not merely still valid.
    assert report["training_rows"]["total"] > 0, (
        f"training_rows.jsonl is empty for dev_id={dev_id!r} -- the additive claim "
        "(raw events land ALONGSIDE, never instead of, the existing ChatML rows) is unmeasured."
    )


def test_real_store_contains_at_least_one_developer_authored_event():
    """A store holding only twin-authored events after a session is the
    exact silent-capture-failure signature `research/PITFALLS.md` Pitfall 4
    describes -- the UI showed responses, but nothing irreplaceable was
    actually captured from the developer."""
    base_dir, dev_id = _resolve_real_corpus_or_skip()
    store = FsCorpusStore(base_dir)  # read-only use: list_raw_events only.

    events = store.list_raw_events(dev_id)
    if not events:
        pytest.skip(f"dev_id={dev_id!r} has a raw-event stream file but it contains zero events.")

    developer_kinds_present = {e.get("event_kind") for e in events} & set(_DEVELOPER_KINDS)
    assert developer_kinds_present, (
        f"dev_id={dev_id!r} has {len(events)} raw event(s) but NONE are developer-authored "
        f"({_DEVELOPER_KINDS}) -- this is the silent-capture-failure signature: the twin "
        "may have sent questions or generated hypotheses, but the developer's own words "
        "were never durably captured."
    )
