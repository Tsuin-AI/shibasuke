"""The twin's three memory-write tools.

Registered on the live Agent (twin/harness.py) as of quick task 260824-tlv, so
these guard a path a spuriously-fired tool can now reach: the negative-control
arm of the 64-task eval shows the model dispatches on ~7/24 prompts that wanted
no tool, which makes the dedupe and the size caps load-bearing, not decorative.

Requires `strands` for the @tool decorator.
"""

from __future__ import annotations

import pytest

pytest.importorskip("strands")

from twin import memory_tools  # noqa: E402


class _StubStore:
    def __init__(self) -> None:
        self.kv: dict[str, dict] = {}

    def get_kv(self, dev_id):
        return dict(self.kv.get(dev_id, {}))

    def set_kv(self, dev_id, patch):
        self.kv.setdefault(dev_id, {}).update(patch)
        return self.kv[dev_id]


@pytest.fixture()
def store(monkeypatch):
    stub = _StubStore()
    monkeypatch.setattr(memory_tools, "get_store", lambda: stub)
    return stub


def _call(t, **kw):
    """Invoke a Strands-decorated tool's underlying function."""
    fn = getattr(t, "_tool_func", None) or getattr(t, "func", None) or t
    return fn(**kw)


def test_each_tool_writes_its_own_per_dev_field(store):
    user, assistant, project = memory_tools.make_memory_tools("dev-a")
    _call(user, memory="prefers squash merges")
    _call(assistant, memory="answer briefly")
    _call(project, memory="demo-repo ships on Fridays")
    kv = store.kv["dev-a"]
    assert kv[memory_tools.USER_FIELD] == "prefers squash merges"
    assert kv[memory_tools.ASSISTANT_FIELD] == "answer briefly"
    assert kv[memory_tools.PROJECT_FIELD] == "demo-repo ships on Fridays"


def test_memories_are_isolated_between_developers(store):
    _call(memory_tools.make_memory_tools("dev-a")[0], memory="a's secret")
    _call(memory_tools.make_memory_tools("dev-b")[0], memory="b's secret")
    assert "a's secret" not in store.kv["dev-b"][memory_tools.USER_FIELD]
    assert "b's secret" not in store.kv["dev-a"][memory_tools.USER_FIELD]


def test_a_repeated_memory_is_not_appended_twice(store):
    user = memory_tools.make_memory_tools("dev-a")[0]
    _call(user, memory="deploys on Friday")
    again = _call(user, memory="deploys on Friday")
    assert "Memory exists" in again
    assert store.kv["dev-a"][memory_tools.USER_FIELD].count("deploys on Friday") == 1


def test_appending_keeps_earlier_memories(store):
    user = memory_tools.make_memory_tools("dev-a")[0]
    _call(user, memory="first")
    _call(user, memory="second")
    assert store.kv["dev-a"][memory_tools.USER_FIELD] == "first\nsecond"


def test_an_oversized_memory_is_truncated_not_stored_whole(store):
    user = memory_tools.make_memory_tools("dev-a")[0]
    _call(user, memory="x" * (memory_tools.MAX_MEMORY_CHARS * 3))
    assert len(store.kv["dev-a"][memory_tools.USER_FIELD]) == memory_tools.MAX_MEMORY_CHARS


def test_a_full_field_refuses_further_writes(store):
    store.kv["dev-a"] = {memory_tools.USER_FIELD: "y" * memory_tools.MAX_FIELD_CHARS}
    out = _call(memory_tools.make_memory_tools("dev-a")[0], memory="one more")
    assert "full" in out
    assert "one more" not in store.kv["dev-a"][memory_tools.USER_FIELD]


def test_control_characters_are_stripped(store):
    _call(memory_tools.make_memory_tools("dev-a")[0], memory="clean\x00text\x07here")
    assert store.kv["dev-a"][memory_tools.USER_FIELD] == "cleantexthere"


def test_an_empty_memory_writes_nothing(store):
    out = _call(memory_tools.make_memory_tools("dev-a")[0], memory="   ")
    assert "Nothing to save" in out
    assert store.kv == {}


def test_read_memories_returns_all_three(store):
    user, assistant, project = memory_tools.make_memory_tools("dev-a")
    _call(user, memory="u")
    _call(project, memory="p")
    got = memory_tools.read_memories("dev-a")
    assert got == {"user": "u", "assistant": "", "project_context": "p"}
