"""SmolLM3StrandsModel.stream() must actually emit a Strands toolUse block.

Until quick task 260824-tlv this provider accepted `tool_specs`, ignored them,
and always closed with `stopReason="end_turn"` -- so Strands' native tool loop
could never fire and tool-call training had no live consumer. These tests drive
the real `stream()` against a stub server, so a regression to the text-only
path fails here rather than silently disabling every tool the twin is offered.

Requires the `strands` package (present on the serving boxes, absent in some
local dev envs), hence the skip guard.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("strands")

from twin.model_provider import SmolLM3StrandsModel  # noqa: E402

SPECS = [{"name": "read_file", "description": "read a file", "inputSchema": {}}]
MSGS = [{"role": "user", "content": "what is in README.md?"}]


class _StubServer:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list = []
        self.tools = None

    async def invoke(self, dev_id, chat_messages, *, tools=None, **kwargs):
        self.calls.append((dev_id, chat_messages))
        self.tools = tools
        return self.answer


async def _drain(model, **kw):
    return [ev async for ev in model.stream(MSGS, **kw)]


def _events(answer: str, **kw):
    model = SmolLM3StrandsModel("demo-dev", _StubServer(answer))
    import asyncio

    return asyncio.run(_drain(model, **kw))


def _stop_reason(events):
    return next(e["messageStop"]["stopReason"] for e in events if "messageStop" in e)


def _tool_use(events):
    for e in events:
        start = e.get("contentBlockStart", {}).get("start", {})
        if "toolUse" in start:
            return start["toolUse"]
    return None


def _tool_input(events):
    parts = [
        e["contentBlockDelta"]["delta"]["toolUse"]["input"]
        for e in events
        if "toolUse" in e.get("contentBlockDelta", {}).get("delta", {})
    ]
    return "".join(parts)


def test_a_bare_call_becomes_a_tool_use_block():
    """The envelope this model actually produces: no <tool_call> wrapper."""
    ev = _events('{"name": "read_file", "arguments": {"file_path": "README.md"}}',
                 tool_specs=SPECS)
    assert _tool_use(ev)["name"] == "read_file"
    assert json.loads(_tool_input(ev)) == {"file_path": "README.md"}
    assert _stop_reason(ev) == "tool_use"


def test_a_mangled_wrapper_becomes_a_tool_use_block():
    """Literal backslash-n inside the wrapper -- the other observed failure."""
    raw = r'<tool_call>\n{"name": "read_file", "arguments": {"file_path": "a.py"}}\n</tool_call>'
    ev = _events(raw, tool_specs=SPECS)
    assert _tool_use(ev)["name"] == "read_file"
    assert _stop_reason(ev) == "tool_use"


def test_plain_prose_still_ends_the_turn_as_text():
    ev = _events("README.md starts with a welcome line.", tool_specs=SPECS)
    assert _tool_use(ev) is None
    assert _stop_reason(ev) == "end_turn"
    assert any("text" in e.get("contentBlockDelta", {}).get("delta", {}) for e in ev)


def test_no_tool_specs_means_no_dispatch_even_for_a_perfect_call():
    """A conversational turn offers no tools; a call-shaped completion there must
    NOT dispatch, or every chat reply becomes a tool attempt."""
    ev = _events('{"name": "read_file", "arguments": {"file_path": "README.md"}}')
    assert _tool_use(ev) is None
    assert _stop_reason(ev) == "end_turn"


def test_an_unoffered_tool_is_not_dispatched():
    ev = _events('{"name": "rm_rf", "arguments": {"path": "/"}}', tool_specs=SPECS)
    assert _tool_use(ev) is None
    assert _stop_reason(ev) == "end_turn"


def test_kill_switch_restores_the_text_only_path(monkeypatch):
    monkeypatch.setenv("TWIN_TOOL_DISPATCH", "0")
    ev = _events('{"name": "read_file", "arguments": {"file_path": "README.md"}}',
                 tool_specs=SPECS)
    assert _tool_use(ev) is None
    assert _stop_reason(ev) == "end_turn"


# --- the tools header the model actually sees --------------------------------


def test_tool_specs_are_rendered_into_the_prompt():
    """A registered tool the model cannot SEE is a tool it can never call, so
    stream() must forward the specs to the chat template, not just accept them."""
    server = _StubServer("no call here")
    model = SmolLM3StrandsModel("demo-dev", server)
    import asyncio

    asyncio.run(_drain(model, tool_specs=SPECS))
    assert server.tools, "tools were not forwarded to the adapter server"
    spec = server.tools[0]
    # chat_template01.jinja renders `tool | string` and reads `parameters`;
    # Strands' own ToolSpec nests the schema under inputSchema.json.
    assert set(spec) == {"name", "description", "parameters"}
    assert spec["name"] == "read_file"


def test_no_tool_specs_forwards_no_tools():
    server = _StubServer("hello")
    model = SmolLM3StrandsModel("demo-dev", server)
    import asyncio

    asyncio.run(_drain(model))
    assert server.tools is None, "a tool-free turn must render the no-tools branch"
