"""Tests for twin.fastweights.read.read_fastweights (Task 1, FW-04) and the
read-time injection into twin.harness.handle_question (Task 3, FW-04/FW-07).

No real embedder/model is loaded anywhere in this file -- the facade
(`twin.fastweights.get_memory`) is monkeypatched to a fake per test.
"""

from __future__ import annotations

import asyncio

import pytest


# --- Task 1: read_fastweights helper ---------------------------------------


class _FakeMemory:
    def __init__(self, hits=None, raise_exc=None):
        self._hits = hits if hits is not None else []
        self._raise_exc = raise_exc
        self.read_calls: list[tuple[str, int]] = []

    def read(self, question, top_k):
        self.read_calls.append((question, top_k))
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._hits


def test_read_fastweights_helper_passes_through_facade_hits_unchanged(monkeypatch):
    import twin.fastweights.read as read_mod

    known_hits = [{"source_id": "fastweights:kv:123", "snippet": "the correction", "score": 0.9}]
    fake = _FakeMemory(hits=known_hits)
    monkeypatch.setattr("twin.fastweights.get_memory", lambda dev_id: fake)

    result = read_mod.read_fastweights("demo-dev", "why the auth refactor?", top_k=3)

    assert result == known_hits
    assert fake.read_calls == [("why the auth refactor?", 3)]


def test_read_fastweights_helper_blank_question_returns_empty_and_skips_facade(monkeypatch):
    import twin.fastweights.read as read_mod

    fake = _FakeMemory(hits=[{"source_id": "x", "snippet": "y", "score": 1}])
    called = {"n": 0}

    def _get_memory(dev_id):
        called["n"] += 1
        return fake

    monkeypatch.setattr("twin.fastweights.get_memory", _get_memory)

    assert read_mod.read_fastweights("demo-dev", "", top_k=3) == []
    assert read_mod.read_fastweights("demo-dev", "   ", top_k=3) == []
    # A blank question never even needs to reach the facade.
    assert called["n"] == 0


def test_read_fastweights_helper_swallows_internal_exception_returns_empty(monkeypatch):
    import twin.fastweights.read as read_mod

    fake = _FakeMemory(raise_exc=RuntimeError("embedder boom"))
    monkeypatch.setattr("twin.fastweights.get_memory", lambda dev_id: fake)

    result = read_mod.read_fastweights("demo-dev", "some question", top_k=3)

    assert result == []


def test_read_fastweights_helper_does_not_import_retrieval_module():
    """Mechanical independence (05-PATTERNS.md #6): read.py must not import
    or reference twin.retrieval at all."""
    import inspect

    import twin.fastweights.read as read_mod

    source = inspect.getsource(read_mod)
    assert "twin.retrieval" not in source
    assert "from twin import retrieval" not in source
    assert not hasattr(read_mod, "retrieval")


# --- Task 3: harness.handle_question read-time injection --------------------


from twin import harness  # noqa: E402


class _FakeStore:
    def __init__(
        self,
        profile=None,
        kv=None,
        skills=None,
        rows=None,
        counts=None,
        skills_dir="fake-skills-dir",
        config=None,
    ):
        self._profile = profile
        self._kv = kv or {}
        self._skills = skills or {}
        self._rows = rows or []
        self._counts = counts or {"commits": 0, "feedbacks": 0, "skills": 0}
        self._skills_dir = skills_dir
        self._config = config or {}

    def get_config(self, dev_id):
        # Rule 3 (blocking-issue) fix, quick task 260808-t41: harness.py's
        # short-circuit checks (project-list/identity-mode/answer-mode) call
        # store.get_config(dev_id) unconditionally before handle_question
        # ever reaches the fastweights block this task edits -- without this
        # method every handle_question-based test in this file (old and new)
        # raised AttributeError before exercising anything this file tests.
        return self._config

    def read_profile(self, dev_id):
        return self._profile

    def get_kv(self, dev_id):
        return self._kv

    def list_skills(self, dev_id):
        return list(self._skills.keys())

    def read_skill(self, dev_id, name):
        return self._skills.get(name)

    def list_training_rows(self, dev_id):
        return self._rows

    def counts(self, dev_id):
        return self._counts

    def skills_dir(self, dev_id):
        return self._skills_dir


class _FakeModel:
    def __init__(self, dev_id, server):
        self.dev_id = dev_id
        self.server = server


class _FakeAgentSkills:
    def __init__(self, skills):
        self.skills = skills


class _FakeAgent:
    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeAgent.last_kwargs = kwargs

    async def invoke_async(self, prompt):
        raise NotImplementedError("override per-test")


@pytest.fixture(autouse=True)
def _patch_strands(monkeypatch):
    monkeypatch.setattr(harness, "Agent", _FakeAgent)
    monkeypatch.setattr(harness, "AgentSkills", _FakeAgentSkills)
    monkeypatch.setattr(harness, "SmolLM3StrandsModel", _FakeModel)
    # Rule 3 (blocking-issue) fix, quick task 260808-t41: the footprint
    # grounding block (twin/harness.py) is on by default and calls
    # twin.footprint_kg.get_kg(), which loads a REAL sentence-transformers
    # embedder -- orthogonal to what every handle_question test in this file
    # exercises, and forbidden by this task's "no model load" constraint.
    # Mirrors the same TWIN_FOOTPRINT=0 idiom test_grounding_gate_harness.py
    # already uses for the identical reason.
    monkeypatch.setenv("TWIN_FOOTPRINT", "0")


def _grounded_store():
    return _FakeStore(
        profile="Alice always writes migration rollback scripts.",
        skills={"deploy-runbook": "Deploy using the rollback-safe runbook."},
        rows=[{"commit_sha": "abcdef01234", "feedback": {"free_text": "rollback plan for migrations"}}],
        counts={"commits": 3, "feedbacks": 3, "skills": 3},
        # answerMode "coding" (Rule 3 fix, 260808-t41): default "conversational"
        # mode starts `hits` empty and relies entirely on the (now-disabled,
        # see TWIN_FOOTPRINT=0 above) footprint block for grounding -- these
        # tests need `twin.retrieval.retrieve`'s KEYWORD hits (no model load)
        # to populate `hits` directly, which only happens in "coding" mode.
        config={"answerMode": "coding"},
    )


def test_handle_question_flag_off_never_imports_or_calls_read_fastweights(monkeypatch):
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: False)
    store = _grounded_store()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    calls = {"n": 0}

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            return "keyword-only answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)

    # Prove twin.fastweights.read is never imported: if handle_question
    # imported it, this monkeypatch would matter; assert it's never touched
    # by making read_fastweights raise if called.
    import twin.fastweights.read as read_mod

    def _tripwire(*a, **k):
        calls["n"] += 1
        raise AssertionError("read_fastweights must not be called when the flag is OFF")

    monkeypatch.setattr(read_mod, "read_fastweights", _tripwire)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    assert answer == "keyword-only answer"
    assert calls["n"] == 0
    retrieved_ids = {h["source_id"] for h in sources}
    assert retrieved_ids <= {"profile.md", "skill:deploy-runbook", "commit:abcdef0"}


def test_handle_question_flag_on_merges_fast_hits_after_keyword_hits_badge_unchanged(monkeypatch):
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 3)
    store = _grounded_store()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    fast_hit = {"source_id": "fastweights:kv:commit:deadbee", "snippet": "recent correction", "score": 1.0}

    import twin.fastweights.read as read_mod

    monkeypatch.setattr(read_mod, "read_fastweights", lambda dev_id, question, top_k: [fast_hit])

    # Compute what the badge would be from keyword hits alone, for comparison.
    from twin import confidence, retrieval

    keyword_hits = retrieval.retrieve("alice", "what's the rollback plan for migrations?", store)
    expected_badge = confidence.confidence_badge(store.counts("alice"), keyword_hits)

    recorded = {}

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            recorded["prompt"] = prompt
            return "grounded answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    assert (emoji, label) == expected_badge  # badge stays keyword-only
    assert sources[-1] == fast_hit  # additive, appended after keyword hits
    assert any(h["source_id"] == fast_hit["source_id"] for h in sources)

    tool_turns = [m for m in recorded["prompt"] if m["role"] == "tool"]
    grounding_text = tool_turns[0]["content"][0]["text"]
    assert "recent correction" in grounding_text  # merged into grounding

    system_prompt_used = _FakeAgent.last_kwargs["system_prompt"]
    assert "recent correction" not in system_prompt_used  # never in the system prompt


def test_fast_memory_is_read_BEFORE_the_hedge_decides(monkeypatch):
    """CONTRACT REVERSED 2026-08-20, deliberately.

    This test previously asserted the OPPOSITE -- that read_fastweights must
    NOT be called on the hedge path -- and it passed, because the fast-memory
    read sat after the badge-unknown early return. That ordering was the
    defect, not the contract.

    MEASURED on S2 with 200 real corrections in fast memory: 37 of 42
    questions hedged, and 37 of those 37 had fast-memory hits above the
    production floor that the gate never consulted. Asked "Why did you change
    RegionOverlay.java?" the twin answered "I don't have enough from Shibasuke on
    this yet" while fast memory held "Bar graph behind stats".

    The code-grounding gate further down states the principle this restores:
    grounding sources merge BEFORE a gate judges the evidence, because "any
    earlier placement would hedge on grounding that was about to arrive".

    A SUB-FLOOR CORPUS STILL HEDGES. confidence_badge returns unknown when the
    corpus total is under TWIN_MIN_VIABLE_CORPUS regardless of hits, so a twin
    with almost no corpus is unaffected by this change -- what changes is a
    viable corpus whose KEYWORD retrieval missed while fast memory did not.
    """
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 3)
    store = _FakeStore(profile=None, counts={"commits": 0, "feedbacks": 0, "skills": 0})
    monkeypatch.setattr(harness, "get_store", lambda: store)

    import twin.fastweights.read as read_mod

    calls = {"n": 0}

    def _counting(*a, **k):
        calls["n"] += 1
        return []

    monkeypatch.setattr(read_mod, "read_fastweights", _counting)

    answer, emoji, label, sources = asyncio.run(harness.handle_question("alice", "why refactor auth?"))

    # Fast memory is now consulted before the hedge decides...
    assert calls["n"] == 1, "read_fastweights must run BEFORE the hedge decision"
    # ...but a sub-floor corpus with no hits still hedges, unchanged.
    assert (emoji, label) == ("—", "Don't know yet")
    assert sources == []


def test_handle_question_flag_on_read_fastweights_raising_still_answers_from_keyword_hits(monkeypatch):
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 3)
    store = _grounded_store()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    import twin.fastweights.read as read_mod

    def _boom(dev_id, question, top_k):
        raise RuntimeError("embedder down")

    monkeypatch.setattr(read_mod, "read_fastweights", _boom)

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            return "keyword-only fallback answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    assert answer == "keyword-only fallback answer"
    retrieved_ids = {h["source_id"] for h in sources}
    assert retrieved_ids <= {"profile.md", "skill:deploy-runbook", "commit:abcdef0"}


# --- Task 2 (260808-t41): harness honours self-abstention -------------------


_HYBRID_RUNG_HITS = [
    {"source_id": "src/Right.java", "snippet": "exact path rung hit", "score": 0.675},
    {"source_id": "Right.java", "snippet": "basename rung hit", "score": 0.483},
    {"source_id": "Right", "snippet": "stem rung hit -- the volume regression", "score": 0.339},
]


def _grounded_answering_harness(monkeypatch, *, hits, self_abstains, prompt_recorder=None):
    """Shared scaffolding for the Task 2 tests below: flag ON, a grounded
    store (so no hedge early-return), read_fastweights/form_self_abstains
    monkeypatched, and an Agent that records the prompt it was invoked
    with."""
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 10)
    store = _grounded_store()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    import twin.fastweights.read as read_mod

    monkeypatch.setattr(read_mod, "read_fastweights", lambda dev_id, question, top_k: list(hits))
    monkeypatch.setattr(read_mod, "form_self_abstains", lambda dev_id: self_abstains)

    recorded = prompt_recorder if prompt_recorder is not None else {}

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            recorded["prompt"] = prompt
            return "grounded answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)
    return recorded


def test_self_abstaining_form_low_scoring_hits_survive(monkeypatch):
    recorded = _grounded_answering_harness(monkeypatch, hits=_HYBRID_RUNG_HITS, self_abstains=True)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    retrieved_ids = {h["source_id"] for h in sources}
    assert {"src/Right.java", "Right.java", "Right"} <= retrieved_ids

    tool_turns = [m for m in recorded["prompt"] if m["role"] == "tool"]
    grounding_text = tool_turns[0]["content"][0]["text"]
    assert "stem rung hit -- the volume regression" in grounding_text


def test_non_self_abstaining_form_threshold_unchanged(monkeypatch):
    hits = _HYBRID_RUNG_HITS + [
        {"source_id": "at-boundary", "snippet": "exactly 0.4", "score": 0.4},
        {"source_id": "below-boundary", "snippet": "0.39 excluded", "score": 0.39},
    ]
    recorded = _grounded_answering_harness(monkeypatch, hits=hits, self_abstains=False)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    retrieved_ids = {h["source_id"] for h in sources}
    # Of the original three rungs, only the two at/above 0.4 survive (0.675,
    # 0.483); the 0.339 stem rung is dropped -- the pre-existing, correct
    # behavior for a form that does NOT self-abstain. The 0.4-exact hit pins
    # the `>=` boundary (inclusive); the 0.39 hit pins exclusion just below it.
    assert "src/Right.java" in retrieved_ids  # 0.675
    assert "Right.java" in retrieved_ids  # 0.483
    assert "at-boundary" in retrieved_ids  # 0.4, >= boundary
    assert "Right" not in retrieved_ids  # 0.339, below floor
    assert "below-boundary" not in retrieved_ids  # 0.39, below floor


def test_env_knob_still_works_on_non_self_abstaining_path(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_MIN_SCORE", "0.1")
    recorded = _grounded_answering_harness(monkeypatch, hits=_HYBRID_RUNG_HITS, self_abstains=False)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    retrieved_ids = {h["source_id"] for h in sources}
    assert "Right" in retrieved_ids  # 0.339 >= 0.1 override, proving the knob isn't bypassed


def test_hedge_side_structurally_untouched_by_self_abstaining_flag(monkeypatch):
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    store = _FakeStore(profile=None, counts={"commits": 0, "feedbacks": 0, "skills": 0})
    monkeypatch.setattr(harness, "get_store", lambda: store)

    import twin.fastweights.read as read_mod

    monkeypatch.setattr(read_mod, "read_fastweights", lambda dev_id, question, top_k: [])
    monkeypatch.setattr(read_mod, "form_self_abstains", lambda dev_id: True)

    answer, emoji, label, sources = asyncio.run(harness.handle_question("alice", "why refactor auth?"))

    assert (emoji, label) == ("—", "Don't know yet")
    assert sources == []


def test_read_fastweights_runs_before_form_self_abstains(monkeypatch):
    store = _grounded_store()
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 3)
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    call_order: list[str] = []

    import twin.fastweights.read as read_mod

    def _read(dev_id, question, top_k):
        call_order.append("read_fastweights")
        return []

    def _self_abstains(dev_id):
        call_order.append("form_self_abstains")
        return False

    monkeypatch.setattr(read_mod, "read_fastweights", _read)
    monkeypatch.setattr(read_mod, "form_self_abstains", _self_abstains)

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            return "answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)

    asyncio.run(harness.handle_question("alice", "what's the rollback plan for migrations?"))

    assert call_order == ["read_fastweights", "form_self_abstains"]


def test_form_self_abstains_raising_still_answers_falling_back_to_threshold(monkeypatch):
    store = _grounded_store()
    monkeypatch.setattr("capture.config.get_fastweights_enabled", lambda: True)
    monkeypatch.setattr("capture.config.get_fastweights_top_k", lambda: 10)
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness, "get_server", lambda: object())

    import twin.fastweights.read as read_mod

    monkeypatch.setattr(read_mod, "read_fastweights", lambda dev_id, question, top_k: list(_HYBRID_RUNG_HITS))

    def _boom(dev_id):
        raise RuntimeError("form_self_abstains boom")

    monkeypatch.setattr(read_mod, "form_self_abstains", _boom)

    class _AnsweringAgent(_FakeAgent):
        async def invoke_async(self, prompt):
            return "fallback answer"

    monkeypatch.setattr(harness, "Agent", _AnsweringAgent)

    answer, emoji, label, sources = asyncio.run(
        harness.handle_question("alice", "what's the rollback plan for migrations?")
    )

    assert answer == "fallback answer"
