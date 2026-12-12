"""Tests for TwinAdapterServer.register_adapter (runtime hot-load, closes
RESEARCH Pitfall 8): a freshly-trained adapter version can be loaded into the
already-running server without a process restart, and multiple versions can
be resident simultaneously (needed by the 03-04 before/after eval harness).

Uses the same fake-PeftModel stub pattern as test_adapter_server.py, extended
with load_adapter/delete_adapter call recording.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import capture.inference as inference


class _FakePeftModel:
    """Records the active adapter; mimics PeftModel's set_adapter/load_adapter/delete_adapter."""

    def __init__(self, first_name: str, first_path: str):
        self._adapters = {first_name: first_path}
        self.active_adapter = first_name
        self.load_calls = []
        self.delete_calls = []

    def set_adapter(self, name: str) -> None:
        if name not in self._adapters:
            raise ValueError(f"peft: unknown adapter {name}")
        self.active_adapter = name

    def load_adapter(self, path: str, adapter_name: str) -> None:
        self._adapters[adapter_name] = path
        self.load_calls.append((path, adapter_name))

    def delete_adapter(self, adapter_name: str) -> None:
        self._adapters.pop(adapter_name, None)
        self.delete_calls.append(adapter_name)


@pytest.fixture
def server(monkeypatch):
    from twin import adapter_server as A

    def fake_from_pretrained(base_model, path, adapter_name):
        return _FakePeftModel(adapter_name, path)

    monkeypatch.setattr(A, "PeftModel", SimpleNamespace(from_pretrained=fake_from_pretrained))
    return A.TwinAdapterServer(
        base_model=object(),
        tokenizer=object(),
        adapter_paths={"alice": "/p/alice"},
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


# --- (1) register_adapter loads at runtime under the lock --------------------

def test_register_adapter_loads_new_adapter_at_runtime(server):
    asyncio.run(server.register_adapter("alice-v2", "/p/alice-v2"))
    assert "alice-v2" in server._adapter_ids
    assert server.model.load_calls == [("/p/alice-v2", "alice-v2")]


# --- (2) invoke() serves the newly-registered adapter, no restart ------------

def test_invoke_serves_newly_registered_adapter(server, monkeypatch):
    recorded = _patch_generate(monkeypatch, server)
    asyncio.run(server.register_adapter("alice-v2", "/p/alice-v2"))

    out = asyncio.run(server.invoke("alice-v2", [{"role": "user", "content": "hi"}]))
    assert recorded["adapter"] == "alice-v2"
    assert out == "answer::alice-v2"


# --- (3) two distinct ids can be simultaneously resident ---------------------

def test_two_adapter_versions_simultaneously_resident_and_invocable(server, monkeypatch):
    recorded = _patch_generate(monkeypatch, server)
    asyncio.run(server.register_adapter("alice-v1", "/p/alice-v1"))
    asyncio.run(server.register_adapter("alice-v2", "/p/alice-v2"))

    assert {"alice", "alice-v1", "alice-v2"} <= server._adapter_ids

    out_v1 = asyncio.run(server.invoke("alice-v1", [{"role": "user", "content": "x"}]))
    assert recorded["adapter"] == "alice-v1"
    assert out_v1 == "answer::alice-v1"

    out_v2 = asyncio.run(server.invoke("alice-v2", [{"role": "user", "content": "y"}]))
    assert recorded["adapter"] == "alice-v2"
    assert out_v2 == "answer::alice-v2"


# --- (4) re-registering an existing id reloads rather than raises ------------

def test_reregistering_existing_id_reloads_not_raises(server):
    asyncio.run(server.register_adapter("alice-v2", "/p/alice-v2-first"))
    asyncio.run(server.register_adapter("alice-v2", "/p/alice-v2-second"))

    assert "alice-v2" in server._adapter_ids
    assert server.model.delete_calls == ["alice-v2"]
    assert server.model.load_calls[-1] == ("/p/alice-v2-second", "alice-v2")
