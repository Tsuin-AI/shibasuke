"""Tests for the versioned adapter registry (TRN-02):
FsCorpusStore.register_adapter_version / list_adapter_versions.

Mirrors test_corpus_reads.py's structure (tmp_path fixture, register-then-read
pairing) for the new append-only `data/{dev_id}/adapters/registry.jsonl`
artifact — a trained adapter version must be recorded without ever
overwriting a prior version's registry entry, and the latest version must be
deterministically resolvable as entries[-1].
"""

from __future__ import annotations

import pytest

from storage.fs_corpus_store import FsCorpusStore


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


def test_register_adapter_version_returns_stored_entry(store):
    entry = store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    assert entry["version"] == 1
    assert entry["metrics"] == {"loss": 0.42}
    assert entry["promoted"] is False
    assert "created_at" in entry
    assert "stage" in entry


def test_two_distinct_versions_both_persist_append_only(store):
    first = store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    second = store.register_adapter_version("demo-dev", 2, {"loss": 0.31})

    versions = store.list_adapter_versions("demo-dev")
    assert len(versions) == 2
    assert versions[0]["version"] == first["version"] == 1
    assert versions[1]["version"] == second["version"] == 2
    # The first entry is untouched by the second write (never overwritten).
    assert versions[0]["metrics"] == {"loss": 0.42}
    assert versions[1]["metrics"] == {"loss": 0.31}


def test_list_adapter_versions_returns_entries_in_insertion_order_latest_last(store):
    for v in (1, 2, 3):
        store.register_adapter_version("demo-dev", v, {"step": v})

    versions = store.list_adapter_versions("demo-dev")
    assert [v["version"] for v in versions] == [1, 2, 3]
    assert versions[-1]["version"] == 3  # latest is deterministically entries[-1]


def test_list_adapter_versions_returns_empty_when_registry_absent(store):
    assert store.list_adapter_versions("nobody") == []


def test_register_adapter_version_source_job_id_carried_from_metrics(store):
    entry = store.register_adapter_version(
        "demo-dev", 1, {"loss": 0.1, "source_job_id": "job-abc"}
    )
    assert entry["source_job_id"] == "job-abc"


def test_registry_write_path_is_adapters_registry_jsonl(store):
    store.register_adapter_version("demo-dev", 1, {})
    path = store._registry_path("demo-dev")
    assert path.name == "registry.jsonl"
    assert path.parent.name == "adapters"
    assert path.is_file()


# ---------------------------------------------------------------------------
# 07-06 Task 3: mark_adapter_promoted -- D-20 append-only promotion flip,
# resolved last-append-wins per version.
# ---------------------------------------------------------------------------

def test_mark_adapter_promoted_appends_a_second_physical_line(store):
    store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    path = store._registry_path("demo-dev")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1

    store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": [],
                                                "record_sha256": "abc123"})
    # Physical line count goes 1 -> 2: the promotion is an APPEND, never a
    # rewrite or truncation of the original register_adapter_version line.
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_mark_adapter_promoted_resolves_to_one_entry_promoted_true_with_triad(store):
    original = store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": [],
                                                "record_sha256": "abc123"})

    versions = store.list_adapter_versions("demo-dev")
    assert len(versions) == 1
    entry = versions[0]
    assert entry["version"] == 1
    assert entry["promoted"] is True
    assert entry["triad"] == {"verdict": "PASS", "blocking_legs": [], "record_sha256": "abc123"}
    # provenance from the ORIGINAL register_adapter_version entry survives
    # EXACTLY -- the promotion append does not erase or overwrite it.
    assert entry["created_at"] == original["created_at"]
    assert entry["stage"] == original["stage"]
    assert entry["source_job_id"] == original["source_job_id"]
    assert entry["metrics"] == {"loss": 0.42}


def test_two_versions_only_one_promoted_resolves_in_ascending_order(store):
    store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    store.register_adapter_version("demo-dev", 2, {"loss": 0.31})
    store.mark_adapter_promoted("demo-dev", 2, {"verdict": "PASS", "blocking_legs": []})

    versions = store.list_adapter_versions("demo-dev")
    assert [v["version"] for v in versions] == [1, 2]
    assert versions[0]["promoted"] is False
    assert versions[1]["promoted"] is True


def test_mark_adapter_promoted_on_unregistered_version_raises(store):
    with pytest.raises(KeyError):
        store.mark_adapter_promoted("demo-dev", 99, {"verdict": "PASS", "blocking_legs": []})


def test_mark_adapter_promoted_twice_is_idempotent_in_the_resolved_view(store):
    store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": []})
    store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": []})

    versions = store.list_adapter_versions("demo-dev")
    assert len(versions) == 1
    assert versions[0]["promoted"] is True


def test_next_version_arithmetic_unaffected_by_a_promotion_append(store):
    """run_manual_training/dispatch_training derive next_version from
    len(list_adapter_versions(dev_id)) + 1 -- a promotion append must not make
    that skip a number."""
    store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": []})
    assert len(store.list_adapter_versions("demo-dev")) == 1


def test_register_adapter_version_is_byte_unchanged_default_promoted_false(store):
    """Negative control: register_adapter_version's OWN entry shape/default is
    untouched by this task -- promoted starts False until mark_adapter_promoted
    is called."""
    entry = store.register_adapter_version("demo-dev", 1, {"loss": 0.42})
    assert entry["promoted"] is False
    assert store.list_adapter_versions("demo-dev")[0]["promoted"] is False


def test_mark_adapter_promoted_is_concurrency_safe_every_line_parses_as_json(store, tmp_path):
    import json
    import threading

    store.register_adapter_version("demo-dev", 1, {"loss": 0.42})

    def _promote(i):
        store.mark_adapter_promoted("demo-dev", 1, {"verdict": "PASS", "blocking_legs": [],
                                                     "attempt": i})

    threads = [threading.Thread(target=_promote, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    path = store._registry_path("demo-dev")
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l]
    for line in lines:
        json.loads(line)  # every line parses -- no interleaved/corrupt write
    assert len(lines) == 3  # 1 register + 2 promote appends, none lost or corrupted
