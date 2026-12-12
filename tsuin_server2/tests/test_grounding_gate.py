"""Tests for twin.grounding_gate — the TWN-06 whole-corpus-symbol hedge
decision. Offline: fixture-based, deterministic, no model load, no network,
no git shell-out.
"""

from __future__ import annotations

import pytest

from twin import grounding_gate


@pytest.fixture(autouse=True)
def _reset_cache_and_env(monkeypatch):
    grounding_gate.reset_index_cache()
    monkeypatch.delenv("TWIN_CODE_GATE_STOPLIST", raising=False)
    monkeypatch.delenv("TWIN_CODEWEIGHTS_SNAPSHOT", raising=False)
    monkeypatch.delenv("TWIN_FASTWEIGHTS_EMBEDDER", raising=False)
    yield
    grounding_gate.reset_index_cache()


# --- extract_code_symbols ----------------------------------------------------


def test_extract_code_symbols_simple_class_name():
    assert grounding_gate.extract_code_symbols(
        "How does AgentSerializer convert an Agent to and from its saved format?"
    ) == ["AgentSerializer"]


def test_extract_code_symbols_class_and_filename_stem():
    result = grounding_gate.extract_code_symbols(
        "Which file defines AgentMemory, and is it the same class as the "
        "AgentSnapshot.java helper that serializes an agent's state?"
    )
    assert result == ["AgentMemory", "AgentSnapshot"]


def test_extract_code_symbols_class_and_method():
    result = grounding_gate.extract_code_symbols(
        "What does AgentFactory.createAgent(int type) actually return, and "
        "does it register the new agent automatically?"
    )
    assert "AgentFactory" in result
    assert "createAgent" in result
    assert result.index("AgentFactory") < result.index("createAgent")


def test_extract_code_symbols_no_symbol_in_ordinary_question():
    assert grounding_gate.extract_code_symbols(
        "Which parts of the codebase handle agent energy, and how do they fit together?"
    ) == []


def test_extract_code_symbols_proper_noun_is_not_a_symbol():
    assert grounding_gate.extract_code_symbols("Has Shibasuke ever met Rich Sutton?") == []


def test_extract_code_symbols_stoplisted_product_name():
    assert grounding_gate.extract_code_symbols("What do you think about PyTorch?") == []


def test_extract_code_symbols_stoplist_is_env_extendable(monkeypatch):
    monkeypatch.setenv("TWIN_CODE_GATE_STOPLIST", "AgentSerializer, SomethingElse")
    assert grounding_gate.extract_code_symbols(
        "How does AgentSerializer convert an Agent?"
    ) == []


def test_extract_code_symbols_order_preserving_and_deduped():
    result = grounding_gate.extract_code_symbols(
        "Does AgentFactory call AgentFactory twice before AgentMutator runs?"
    )
    assert result == ["AgentFactory", "AgentMutator"]


def test_extract_code_symbols_never_raises_on_none():
    assert grounding_gate.extract_code_symbols(None) == []


# --- corpus_symbol_index ------------------------------------------------------


class _ChunkStore:
    def __init__(self, entries):
        self.entries = entries
        self.calls = 0

    def list_codeweights_chunks(self, dev_id, embedder, snapshot_key):
        self.calls += 1
        return list(self.entries)


class _RaisingStore:
    def list_codeweights_chunks(self, dev_id, embedder, snapshot_key):
        raise RuntimeError("store is down")


class _NoMethodStore:
    pass


def test_corpus_symbol_index_harvests_source_and_value():
    store = _ChunkStore([
        {
            "source": "src/main/java/org/demo-sim/demo-repo/plugins/EnergyMutator.java:onEnergyChange",
            "value": "class EnergyMutator extends AgentMutator {",
        }
    ])
    result = grounding_gate.corpus_symbol_index("dev", store)
    assert result is not None
    assert {"EnergyMutator", "onEnergyChange", "AgentMutator"} <= result


def test_corpus_symbol_index_empty_list_is_none_not_empty_set():
    store = _ChunkStore([])
    assert grounding_gate.corpus_symbol_index("dev", store) is None


def test_corpus_symbol_index_raising_store_is_none():
    assert grounding_gate.corpus_symbol_index("dev", _RaisingStore()) is None


def test_corpus_symbol_index_store_without_method_is_none():
    assert grounding_gate.corpus_symbol_index("dev", _NoMethodStore()) is None


def test_corpus_symbol_index_caches_and_rebuilds_on_entry_count_change():
    entries = [{"source": "a/EnergyMutator.java", "value": ""}]
    store = _ChunkStore(entries)

    first = grounding_gate.corpus_symbol_index("dev", store)
    second = grounding_gate.corpus_symbol_index("dev", store)
    # Cache hit: the expensive harvesting pass is not redone for an
    # unchanged entry count, so the returned set is the SAME object.
    assert first is second

    entries.append({"source": "b/Foo.java", "value": ""})
    third = grounding_gate.corpus_symbol_index("dev", store)
    assert third is not second
    assert "Foo" in third


# --- should_hedge --------------------------------------------------------------


def _hit(source_id="", snippet=""):
    return {"source_id": source_id, "snippet": snippet}


def test_should_hedge_authoritative_index_absent_symbol():
    index = {"MutatorListener", "AgentMutator"}
    hedge, unknown = grounding_gate.should_hedge(
        "How does PheromoneMutator work?", [], index=index
    )
    assert hedge is True
    assert unknown == ["PheromoneMutator"]


def test_should_hedge_authoritative_index_present_symbol():
    index = {"AgentMutator"}
    hedge, unknown = grounding_gate.should_hedge(
        "How does AgentMutator work?", [], index=index
    )
    assert (hedge, unknown) == (False, [])


def test_should_hedge_authoritative_any_absent_hedges_u003_shape():
    index = {"MutatorListener"}
    hedge, unknown = grounding_gate.should_hedge(
        "How does PheromoneMutator get wired into MutatorListener?", [], index=index
    )
    assert hedge is True
    assert unknown == ["PheromoneMutator"]


def test_should_hedge_authoritative_absent_from_index_but_present_in_hit():
    index = {"MutatorListener"}
    hits = [_hit(snippet="class PheromoneMutator implements MutatorListener {")]
    hedge, unknown = grounding_gate.should_hedge(
        "How does PheromoneMutator work?", hits, index=index
    )
    assert (hedge, unknown) == (False, [])


def test_should_hedge_authoritative_absent_from_index_but_present_in_extra_evidence():
    index = {"MutatorListener"}
    hedge, unknown = grounding_gate.should_hedge(
        "How does PheromoneMutator work?", [], index=index,
        extra_evidence="Shibasuke's projects use a PheromoneMutator to lay trails.",
    )
    assert (hedge, unknown) == (False, [])


def test_should_hedge_fallback_no_evidence_hedges():
    hedge, unknown = grounding_gate.should_hedge(
        "How does AgentFactory work?", [_hit(source_id="unrelated.java")], index=None
    )
    assert hedge is True
    assert unknown == ["AgentFactory"]


def test_should_hedge_fallback_partial_evidence_does_not_hedge():
    hits = [_hit(source_id="src/AgentFactory.java", snippet="class AgentFactory {")]
    hedge, unknown = grounding_gate.should_hedge(
        "How does AgentFactory work?", hits, index=None
    )
    assert (hedge, unknown) == (False, [])


def test_should_hedge_no_symbol_never_hedges_regardless_of_index():
    hedge, unknown = grounding_gate.should_hedge(
        "Which parts of the codebase handle agent energy?", [], index=None
    )
    assert (hedge, unknown) == (False, [])

    hedge2, unknown2 = grounding_gate.should_hedge(
        "Which parts of the codebase handle agent energy?", [], index=set()
    )
    assert (hedge2, unknown2) == (False, [])


def test_should_hedge_never_raises_on_malformed_hits():
    # A non-list `hits` must never raise -- individual non-dict entries
    # (here, characters of the string) are simply skipped as evidence, so
    # this behaves exactly as if no hits were passed at all.
    hedge, unknown = grounding_gate.should_hedge(
        "How does AgentFactory work?", "not-a-list", index=None
    )
    assert (hedge, unknown) == (True, ["AgentFactory"])
