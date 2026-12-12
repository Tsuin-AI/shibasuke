"""Tests for the twin serving seam (TWN-02, D-03/D-04):
- TwinAdapterServer.invoke(adapter_id, messages) routes by adapter name,
  fails fast on unknown adapters, and serializes set_adapter + generate.
- SmolLM3StrandsModel.stream() preserves the live ChatML contract, mapping
  the model's own turn to the assistant role and never emitting the
  storage-only stored-row role convention into apply_chat_template.

All tests use a fake PeftModel + a stubbed capture.inference.generate_completion
so no real 3B model is loaded.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import capture.inference as inference


class _FakePeftModel:
    """Records the active adapter; mimics PeftModel's set_adapter/load_adapter."""

    def __init__(self, first_name: str, first_path: str):
        self._adapters = {first_name: first_path}
        self.active_adapter = first_name

    def set_adapter(self, name: str) -> None:
        if name not in self._adapters:
            raise ValueError(f"peft: unknown adapter {name}")
        self.active_adapter = name

    def load_adapter(self, path: str, adapter_name: str) -> None:
        self._adapters[adapter_name] = path


@pytest.fixture
def server(monkeypatch):
    from twin import adapter_server as A

    def fake_from_pretrained(base_model, path, adapter_name):
        return _FakePeftModel(adapter_name, path)

    monkeypatch.setattr(A, "PeftModel", SimpleNamespace(from_pretrained=fake_from_pretrained))
    return A.TwinAdapterServer(
        base_model=object(),
        tokenizer=object(),
        adapter_paths={"alice": "/p/alice", "bob": "/p/bob"},
        checkpoint="ckpt-x",
    )


def _patch_generate(monkeypatch, server):
    recorded = {"messages": None, "adapter": None}

    def stub(messages, **kwargs):
        recorded["messages"] = messages
        recorded["adapter"] = server.model.active_adapter
        return f"answer::{server.model.active_adapter}"

    monkeypatch.setattr(inference, "generate_completion", stub)
    return recorded


# --- (1) routing --------------------------------------------------------------

def test_invoke_routes_to_the_named_adapter(server, monkeypatch):
    recorded = _patch_generate(monkeypatch, server)

    out_alice = asyncio.run(server.invoke("alice", [{"role": "user", "content": "hi"}]))
    assert recorded["adapter"] == "alice"
    assert out_alice == "answer::alice"

    out_bob = asyncio.run(server.invoke("bob", [{"role": "user", "content": "hi"}]))
    assert recorded["adapter"] == "bob"
    assert out_bob == "answer::bob"


# --- (2) unknown adapter fails fast ------------------------------------------

def test_invoke_unknown_adapter_raises_runtimeerror(server, monkeypatch):
    _patch_generate(monkeypatch, server)
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(server.invoke("carol", [{"role": "user", "content": "hi"}]))
    assert "carol" in str(ei.value)


# --- (2b) swap + generate is one serialized critical section -----------------

def test_concurrent_invokes_do_not_interleave(server, monkeypatch):
    observed = []

    def stub(messages, **kwargs):
        start = server.model.active_adapter
        time.sleep(0.02)  # widen the window a mid-swap could sneak into
        observed.append((start, server.model.active_adapter))
        return f"answer::{start}"

    monkeypatch.setattr(inference, "generate_completion", stub)

    async def run():
        await asyncio.gather(
            server.invoke("alice", [{"role": "user", "content": "x"}]),
            server.invoke("bob", [{"role": "user", "content": "y"}]),
        )

    asyncio.run(run())
    assert len(observed) == 2
    # The lock guarantees each generation sees a stable adapter start->end.
    for start, end in observed:
        assert start == end


# --- (3) role mapping: model turn -> assistant, never the stored-row role -----

def test_stream_maps_model_turn_to_assistant_and_never_the_stored_role(server, monkeypatch):
    recorded = _patch_generate(monkeypatch, server)
    from twin.model_provider import SmolLM3StrandsModel

    model = SmolLM3StrandsModel("alice", server)
    messages = [
        {"role": "user", "content": [{"text": "why refactor auth?"}]},
        {"role": "assistant", "content": [{"text": "a prior answer"}]},
    ]

    async def drain():
        events = []
        async for ev in model.stream(messages, system_prompt="You are alice's twin."):
            events.append(ev)
        return events

    events = asyncio.run(drain())

    sent_roles = [m["role"] for m in recorded["messages"]]
    assert "twin" not in sent_roles
    assert sent_roles[0] == "system"
    assert "assistant" in sent_roles  # incoming model turn preserved as assistant
    assert set(sent_roles) <= {"system", "tool", "user", "assistant"}


# --- (4) StreamEvent sequence carries the completion text --------------------

def test_stream_emits_streamevent_sequence_with_completion_text(server, monkeypatch):
    _patch_generate(monkeypatch, server)
    from twin.model_provider import SmolLM3StrandsModel

    model = SmolLM3StrandsModel("bob", server)
    messages = [{"role": "user", "content": [{"text": "hello"}]}]

    async def drain():
        return [ev async for ev in model.stream(messages, system_prompt="sys")]

    events = asyncio.run(drain())

    assert any("messageStart" in e and e["messageStart"]["role"] == "assistant" for e in events)
    deltas = [e["contentBlockDelta"]["delta"]["text"] for e in events if "contentBlockDelta" in e]
    assert any("answer::bob" in d for d in deltas)
    assert any("messageStop" in e for e in events)


# --- (5) reasoning seam: enable_thinking/max_new_tokens forwarding -----------


def _patch_generate_capture_kwargs(monkeypatch):
    """Local recorder (distinct from _patch_generate) that captures every
    kwarg generate_completion receives, for the invoke() seam-forwarding
    assertions (CRON-04 fallback lift, quick task 260730-52l)."""
    recorded: dict = {}

    def stub(messages, **kwargs):
        recorded["messages"] = messages
        recorded.update(kwargs)
        return "reasoning-answer"

    monkeypatch.setattr(inference, "generate_completion", stub)
    return recorded


def test_invoke_forwards_enable_thinking_and_max_new_tokens_when_passed(server, monkeypatch):
    recorded = _patch_generate_capture_kwargs(monkeypatch)

    out = asyncio.run(
        server.invoke(
            "alice",
            [{"role": "user", "content": "hi"}],
            enable_thinking=True,
            max_new_tokens=999,
        )
    )

    assert out == "reasoning-answer"
    assert recorded["enable_thinking"] is True
    assert recorded["max_new_tokens"] == 999


def test_invoke_defaults_reproduce_prior_behavior_when_no_new_kwargs(server, monkeypatch):
    monkeypatch.delenv("TWIN_ANSWER_TOKENS", raising=False)
    recorded = _patch_generate_capture_kwargs(monkeypatch)

    asyncio.run(server.invoke("alice", [{"role": "user", "content": "hi"}]))

    assert recorded["enable_thinking"] is False
    assert recorded["max_new_tokens"] == 256


# --- extra_body forwarding (quick task 260731-w6s) ---------------------------


def test_invoke_forwards_extra_body_when_passed(server, monkeypatch):
    recorded = _patch_generate_capture_kwargs(monkeypatch)

    out = asyncio.run(
        server.invoke(
            "alice",
            [{"role": "user", "content": "hi"}],
            extra_body={"guided_regex": "X"},
        )
    )

    assert out == "reasoning-answer"
    assert recorded["extra_body"] == {"guided_regex": "X"}


def test_invoke_forwards_extra_body_none_when_not_passed(server, monkeypatch):
    recorded = _patch_generate_capture_kwargs(monkeypatch)

    asyncio.run(server.invoke("alice", [{"role": "user", "content": "hi"}]))

    assert recorded["extra_body"] is None
