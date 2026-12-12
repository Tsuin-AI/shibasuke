"""Tests for twin.harness — build_agent (TWN-01 skill injection) and
handle_question (grounded/attributed/badged answer or hedge, TWN-04/05/06).

All tests monkeypatch strands.Agent / AgentSkills / SmolLM3StrandsModel and
the CorpusStore/server accessors with fakes — no real model load, no real
corpus on disk.
"""

from __future__ import annotations

import asyncio

import pytest

from twin import harness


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
        # Rule 3 (blocking-issue fix, in scope for this task's own file):
        # _identity_system_prompt (called from build_agent, which both new
        # Task 3 tests exercise) reads store.get_config(dev_id) -- a method
        # this double never implemented. Pre-existing gap (confirmed present
        # before this task's changes via `git stash`), not introduced here;
        # added as a minimal default ({} unless a test overrides it) so
        # build_agent can be called at all.
        self._config = config or {}

    def read_profile(self, dev_id):
        return self._profile

    def get_kv(self, dev_id):
        return self._kv

    def get_config(self, dev_id):
        return self._config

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
    """Stand-in for SmolLM3StrandsModel — just records what it was built with."""

    def __init__(self, dev_id, server):
        self.dev_id = dev_id
        self.server = server


class _FakeAgentSkills:
    """Stand-in for strands.vended_plugins.skills.AgentSkills."""

    def __init__(self, skills):
        self.skills = skills


class _FakeAgent:
    """Stand-in for strands.Agent — records constructor kwargs.

    `last_kwargs` is a class attribute so tests can inspect the most recent
    construction without needing a handle to the returned instance.
    """

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeAgent.last_kwargs = kwargs

    async def invoke_async(self, prompt):
        raise NotImplementedError("override invoke_async per-test as needed")


@pytest.fixture(autouse=True)
def _patch_strands(monkeypatch):
    monkeypatch.setattr(harness, "Agent", _FakeAgent)
    monkeypatch.setattr(harness, "AgentSkills", _FakeAgentSkills)
    monkeypatch.setattr(harness, "SmolLM3StrandsModel", _FakeModel)


# --- Task 2: build_agent ---------------------------------------------------------



def test_build_agent_wires_agentskills_to_the_dev_skills_dir(monkeypatch):
    store = _FakeStore(profile="p", skills_dir="/corpus/alice/skills")
    monkeypatch.setattr(harness, "get_store", lambda: store)

    agent = harness.build_agent("alice", server=object())

    plugins = agent.kwargs["plugins"]
    assert any(
        isinstance(p, _FakeAgentSkills) and p.skills == "/corpus/alice/skills" for p in plugins
    )




def test_build_agent_raises_runtimeerror_when_server_is_none(monkeypatch):
    store = _FakeStore(profile="p")
    monkeypatch.setattr(harness, "get_store", lambda: store)

    with pytest.raises(RuntimeError):
        harness.build_agent("alice", None)


def test_build_agent_notices_zero_skills_naming_dev_id_and_skills_dir(monkeypatch, capsys):
    store = _FakeStore(profile="p", skills={}, skills_dir="/corpus/S2/skills")
    monkeypatch.setattr(harness, "get_store", lambda: store)

    harness.build_agent("S2", server=object())

    out = capsys.readouterr().out
    assert "S2" in out
    assert "/corpus/S2/skills" in out


def test_build_agent_no_notice_when_skills_present(monkeypatch, capsys):
    store = _FakeStore(
        profile="p",
        skills={"deploy-runbook": "body"},
        skills_dir="/corpus/alice/skills",
    )
    monkeypatch.setattr(harness, "get_store", lambda: store)

    harness.build_agent("alice", server=object())

    out = capsys.readouterr().out
    assert "zero captured skills" not in out


# --- Memory-tools toggle: env > per-dev config > default ---------------------------

_SENTINEL_TOOLS = ["memory-tool-sentinel"]


@pytest.fixture
def _tools_env(monkeypatch):
    """Fake make_memory_tools (no real tools built) and clear the env var."""
    import twin.memory_tools as memory_tools

    monkeypatch.setattr(memory_tools, "make_memory_tools", lambda dev_id: list(_SENTINEL_TOOLS))
    monkeypatch.delenv("TWIN_MEMORY_TOOLS", raising=False)
    return monkeypatch


def _build_with_config(monkeypatch, cfg):
    store = _FakeStore(profile="p", config=cfg)
    monkeypatch.setattr(harness, "get_store", lambda: store)
    return harness.build_agent("alice", server=object())


def test_memory_tools_env_off_wins_over_config_enabled(_tools_env):
    _tools_env.setenv("TWIN_MEMORY_TOOLS", "0")
    agent = _build_with_config(_tools_env, {"memoryToolsEnabled": True})
    assert agent.kwargs["tools"] == []


def test_memory_tools_env_on_wins_over_config_disabled(_tools_env):
    _tools_env.setenv("TWIN_MEMORY_TOOLS", "1")
    agent = _build_with_config(_tools_env, {"memoryToolsEnabled": False})
    assert agent.kwargs["tools"] == _SENTINEL_TOOLS


def test_memory_tools_config_false_turns_tools_off_when_env_unset(_tools_env, capsys):
    agent = _build_with_config(_tools_env, {"memoryToolsEnabled": False})
    assert agent.kwargs["tools"] == []
    assert "memory tools OFF (source=dev-config dev_id=alice)" in capsys.readouterr().out


def test_memory_tools_config_true_keeps_tools_on_when_env_unset(_tools_env):
    agent = _build_with_config(_tools_env, {"memoryToolsEnabled": True})
    assert agent.kwargs["tools"] == _SENTINEL_TOOLS


def test_memory_tools_missing_key_defaults_on(_tools_env, capsys):
    agent = _build_with_config(_tools_env, {"diffDepth": "truncated"})
    assert agent.kwargs["tools"] == _SENTINEL_TOOLS
    assert "memory tools ON (source=default dev_id=alice)" in capsys.readouterr().out


@pytest.mark.parametrize("raw", ["off", " false ", "No", "0", False])
def test_memory_tools_config_accepts_hand_edited_falsey_values(_tools_env, raw):
    agent = _build_with_config(_tools_env, {"memoryToolsEnabled": raw})
    assert agent.kwargs["tools"] == []


def test_memory_tools_get_config_raising_falls_back_to_default(_tools_env, capsys):
    class _Boom(_FakeStore):
        def get_config(self, dev_id):
            if getattr(self, "_armed", False):
                raise OSError("config unreadable")
            return super().get_config(dev_id)

    store = _Boom(profile="p")
    _tools_env.setattr(harness, "get_store", lambda: store)
    # _identity_system_prompt also reads get_config; arm the failure only for
    # the tools resolution so the test isolates it.
    _tools_env.setattr(harness, "_identity_system_prompt", lambda *a, **k: "sys")
    store._armed = True

    agent = harness.build_agent("alice", server=object())

    assert agent.kwargs["tools"] == _SENTINEL_TOOLS
    out = capsys.readouterr().out
    assert "falling back to default" in out
    assert "source=default-fallback" in out


def test_memory_tools_get_store_raising_falls_back_to_default(_tools_env):
    def _raise():
        raise RuntimeError("no store")

    _tools_env.setattr(harness, "get_store", _raise)
    assert harness._memory_tools_enabled("alice") is True


# --- Task 3: handle_question ------------------------------------------------------



def test_handle_question_hedges_on_zero_retrieval_hits_even_with_a_rich_corpus(monkeypatch):
    store = _FakeStore(
        profile="totally unrelated profile content",
        counts={"commits": 5, "feedbacks": 5, "skills": 5},
    )
    monkeypatch.setattr(harness, "get_store", lambda: store)

    calls = {"count": 0}

    def _tripwire_build_agent(dev_id, server):
        calls["count"] += 1
        raise AssertionError("build_agent must not be called when there are zero retrieval hits")

    monkeypatch.setattr(harness, "build_agent", _tripwire_build_agent)

    answer, emoji, label, sources = asyncio.run(harness.handle_question("alice", "xyzzy plugh quux"))

    assert (emoji, label) == ("—", "Don't know yet")
    assert sources == []
    assert calls["count"] == 0




def test_handle_question_replies_training_while_a_run_is_in_progress():
    # While a /train run is executing, handle_question short-circuits with a
    # friendly "I'm training" message BEFORE touching the store/model.
    import twin
    twin.set_training(True)
    try:
        answer, emoji, label, sources = asyncio.run(harness.handle_question("demo-dev", "anything"))
        assert "training" in answer.lower()
        assert sources == []
    finally:
        twin.set_training(False)
