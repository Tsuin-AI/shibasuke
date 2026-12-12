"""TwinAdapterServer — the shared, base-loaded-once, hot-swappable multi-adapter
serving object (TWN-02 load-once/hot-swap; D-03 one shared backend; D-04
AWS-ready seam).

One instance is constructed at process startup (by main.py) holding the base
SmolLM3-3B loaded exactly once, with N named PEFT LoRA adapters keyed by dev_id.
Every twin request, regardless of which developer's bot received it, goes
through the single seam:

    await server.invoke(adapter_id, messages) -> completion string

This invoke(adapter_id, messages) surface is deliberately the exact shape a
future SageMaker / Bedrock AgentCore provider will implement as a drop-in
replacement (SageMaker's base-inference-component + adapter-inference-component
model), so moving to cloud serving is a config change, not a rewrite. Do NOT
add per-caller branching here.

Concurrency (Pitfall 3): PeftModel.set_adapter mutates shared model state, and
the Discord bots run as concurrent asyncio tasks. One asyncio.Lock wraps
set_adapter + generation as a single critical section so two requests for
different developers queue rather than interleave (which could serve dev B's
question with dev A's adapter mid-swap). This is the first concurrency-safety
primitive in this codebase, closing the CLAUDE.md-documented not-thread-safe gap
for the twin path.

Anti-circular-import wiring: generation is delegated to
capture.inference.generate_completion (reused unchanged), whose MODEL/TOKENIZER
globals main.py points at this server's underlying multi-adapter PeftModel.
This module is referenced by module attribute so tests can monkeypatch
capture.inference.generate_completion with a stub.

vLLM engine (quick task 260723-5sn): when constructed with engine="vllm",
this server does NOT load a PeftModel at all -- main.py's build_twin_server
spawns the capture.vllm_engine sidecar separately and passes base_model=None
here. self.model stays None; routing to the right per-developer LoRA happens
by threading adapter_id through to generate_completion (the model= field on
the sidecar's /v1/completions call) rather than via set_adapter. This module
is referenced by module attribute (capture.vllm_engine) so tests can
monkeypatch capture.vllm_engine.load_lora with a stub.
"""

from __future__ import annotations

import asyncio
import os

import capture.inference as _inference
import capture.vllm_engine as _vllm
from peft import PeftModel


class TwinAdapterServer:
    def __init__(
        self,
        base_model,
        tokenizer,
        adapter_paths: dict[str, str],
        checkpoint: str | None = None,
        engine: str = "transformers",
    ):
        if not adapter_paths:
            raise RuntimeError(
                "TwinAdapterServer requires at least one adapter path but got an "
                "empty mapping. main.py builds adapter_paths from the "
                "TWIN_ADAPTER_PATH_{DEV_ID} env vars (demo-dev defaults to the "
                "stub adapter under data/demo-dev/adapters/stub)."
            )
        self.tokenizer = tokenizer
        # Kept for the provider's get_config (SmolLM3StrandsModel.get_config
        # returns {"dev_id": ..., "checkpoint": self.server.checkpoint}).
        self.checkpoint = checkpoint
        self.engine = engine
        self._lock = asyncio.Lock()
        self._adapter_ids = set(adapter_paths)

        if self.engine == "vllm":
            # The vllm sidecar (spawned separately by main.py) owns the base
            # model + LoRA residency; this server just tracks which
            # adapter_ids are known so invoke()'s unknown-adapter fast-fail
            # still works. No PeftModel is constructed.
            self.model = None
            return

        items = list(adapter_paths.items())
        first_dev, first_path = items[0]
        # Load the base once with the first adapter as the initial one, then
        # attach the rest by name (the load-once/hot-swap mechanism).
        self.model = PeftModel.from_pretrained(base_model, first_path, adapter_name=first_dev)
        for dev_id, path in items[1:]:
            self.model.load_adapter(path, adapter_name=dev_id)

    def get_config(self) -> dict:
        return {"checkpoint": self.checkpoint, "adapters": sorted(self._adapter_ids)}

    async def register_adapter(self, adapter_id: str, path: str) -> None:
        """Load a new PEFT adapter into the already-running model at runtime.

        This is the runtime counterpart to the construction-time load done
        in __init__ (RESEARCH Pitfall 8): a freshly-trained adapter version
        can be served without restarting the backend process. Runs under
        the same asyncio.Lock as invoke() so a swap-in-progress never races
        a concurrent invoke()/register_adapter() call.

        If adapter_id is already loaded, delete_adapter() then load_adapter()
        so re-registration REPLACES the existing adapter rather than raising
        -- e.g. reloading a corrected path for the same version id. This lets
        the 03-04 before/after eval harness hold v{N-1} and v{N} resident
        simultaneously under two distinct adapter_ids.
        """
        async with self._lock:
            if self.engine == "vllm":
                # RESEARCH Q2: dynamic load endpoint replaces (not appends)
                # by name -- no delete-then-load dance needed.
                _vllm.load_lora(adapter_id, path)
                self._adapter_ids.add(adapter_id)
                return
            if adapter_id in self._adapter_ids:
                self.model.delete_adapter(adapter_id)
            self.model.load_adapter(path, adapter_name=adapter_id)
            self._adapter_ids.add(adapter_id)

    def unload(self) -> None:
        """Drop the loaded model and free its GPU memory (called before a
        training run so the training subprocess gets the whole GPU). After
        this the server can no longer invoke() — callers MUST gate on
        twin.is_training() while unloaded; main.reload_twin_model() rebuilds
        it once training finishes. Idempotent.

        In vllm mode this is a no-op: the real teardown is
        main.unload_twin_model() -> capture.vllm_engine.kill() (a subprocess
        group-kill, not a PeftModel unload), so this method has nothing to
        do here beyond what the caller already handles."""
        if self.engine == "vllm":
            return

        import gc

        self.model = None
        self._adapter_ids = set()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - freeing cache is best-effort
            pass

    async def invoke(
        self,
        adapter_id: str,
        messages: list[dict],
        *,
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
        extra_body: dict | None = None,
        tools: list[dict] | None = None,
    ) -> str:
        """Swap to `adapter_id` and generate a completion for `messages`.

        The lock covers both the adapter swap and the generation so the two
        together are one serialized critical section (no interleave across
        concurrent requests for different developers). The blocking
        generate_completion runs off the event loop via run_in_executor.

        `enable_thinking`, `max_new_tokens`, and `extra_body` are keyword-only
        so every existing caller (harness, model_provider, /twin/ask) is
        unaffected: default `enable_thinking=False`, `max_new_tokens=None`
        (which falls back to TWIN_ANSWER_TOKENS/256), and `extra_body=None`
        reproduce today's behavior byte-for-byte. condition_eval's
        reasoning-enabled LLM fallback (CRON-04) was the first caller to
        pass non-default enable_thinking/max_new_tokens; `tools` (quick task
        260824-tlv) renders chat_template01.jinja's <tools> block so the model
        can SEE what it is allowed to call -- without it a registered tool is
        invisible to the model and the agent offers something it can never ask
        for; `extra_body` (quick task 260731-w6s) is forwarded unchanged to
        generate_completion,
        which forwards it to the vllm sidecar body only (guided/structured
        decoding params, e.g. guided_regex) -- never touches the
        transformers set_adapter branch above.

        Graceful vllm degradation (quick task 260723-er0): if the sidecar is
        unreachable/erroring even after vllm_engine.generate_text's own
        bounded respawn+retry, it raises the typed
        capture.vllm_engine.VllmSidecarUnavailable. Caught here and turned
        into a brief "recovering" reply (training-in-progress style,
        mirrors twin.training_wait_message()) instead of propagating into a
        hang or an unhandled 500 for /twin/ask or Discord callers. The raw
        exception is printed server-side only -- never surfaced to the
        caller (T-er0-03). Only wraps the executor await; the unknown-
        adapter fast-fail and the transformers set_adapter branch above are
        untouched, and this path is never hit there (generate_text is only
        called from the vllm branch of capture.inference).
        """
        async with self._lock:
            # dev_id casing is inconsistent across the system: _discover_adapter_paths
            # lowercases the TWIN_ADAPTER_PATH_{DEV_ID} env suffix (so the registry
            # holds 'd2'), while the ask path threads the dev_id through verbatim
            # ('S2'). Normalize the lookup to the registered key's case so a twin
            # named with any capitalization ('S2', 'demo-dev') resolves. The
            # footprint/corpus layers keep the caller's original dev_id casing;
            # only this adapter-registry lookup is case-insensitive.
            if isinstance(adapter_id, str) and adapter_id not in self._adapter_ids:
                lowered = adapter_id.lower()
                if lowered in self._adapter_ids:
                    adapter_id = lowered
            if adapter_id not in self._adapter_ids:
                raise RuntimeError(
                    f"TwinAdapterServer.invoke: unknown adapter_id {adapter_id!r}. "
                    f"Loaded adapters: {sorted(self._adapter_ids)}. Adapters are "
                    "registered once at construction from adapter_paths (main.py); "
                    "add the developer's adapter path there to serve them."
                )
            # In vllm mode self.model is None (RESEARCH Q2): there is no
            # in-process adapter to swap -- routing instead relies on the
            # adapter_id threaded through to generate_completion below,
            # which becomes the sidecar's /v1/completions model= field.
            if self.model is not None:
                self.model.set_adapter(adapter_id)
            loop = asyncio.get_event_loop()
            try:
                return await loop.run_in_executor(
                    None,
                    lambda: _inference.generate_completion(
                        messages,
                        max_new_tokens=(
                            max_new_tokens
                            if max_new_tokens is not None
                            else int(os.environ.get("TWIN_ANSWER_TOKENS", "256"))
                        ),
                        enable_thinking=enable_thinking,
                        adapter_id=adapter_id,
                        extra_body=extra_body,
                        tools=tools,
                    ),
                )
            except _vllm.VllmSidecarUnavailable as exc:
                print(
                    f"[vllm] invoke degraded for {adapter_id!r}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                return (
                    "The twin is briefly recovering its serving engine -- "
                    "please try again in a moment."
                )
