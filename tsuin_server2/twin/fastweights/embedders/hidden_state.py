"""HiddenStateEmbedder -- the heavier, Hinton-true arm of FW-02's 2-embedder
comparison: key/value = mean-pooled last-layer hidden states of the BASE
SmolLM3-3B for the text (memory over the model's OWN representations,
05-CONTEXT.md).

Reuse-or-load-separately (05-RESEARCH.md "Embedding Backend (a)"):
  1. If `capture.inference.MODEL` is resident (transformers-serve mode,
     non-vLLM) -- reuse it READ-ONLY. Because `TwinAdapterServer` holds one
     `PeftModel` with N named LoRA adapters and `set_adapter` mutates shared
     state, the forward pass runs inside `model.disable_adapter()` (when
     available) so hidden states reflect the BASE model consistently,
     regardless of which dev's adapter happens to be hot-swapped in.
  2. Else (vLLM mode, or MODEL is None) -- lazily load a SEPARATE
     `AutoModelForCausalLM` copy (no LoRA), cached as a module-level
     singleton (mirrors capture.inference's own MODEL/TOKENIZER global
     pattern), on `capture.config.get_fastweights_hidden_device()` (default
     "cpu" -- Pitfall 6 / FW-07: never default to GPU/MPS, a fresh ~6 GB copy
     contending with the serving engine is the resource-exhaustion risk this
     bounds).

IMPORT-LIGHT CONTRACT: torch/transformers (and the separate model load) are
imported/loaded LAZILY -- inside `encode()`/`_load_separate_copy_impl()` --
never at this module's top level, so importing this module alone never pulls
torch into `sys.modules` (proven by a subprocess-isolated test).

Off the serving hot path: the read path (`handle_question`) defaults to the
light sentence-transformer arm; this embedder is reserved for the write path
(threadpooled) and the comparison harness (FW-05), per 05-RESEARCH.md's
explicit recommendation.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np

import capture.inference as _inference
from twin.fastweights import Embedder

# Documented default hidden_size for SmolLM3-3B (05-CONTEXT.md's memory-
# footprint analysis: d=2048/36 layers) -- used when no resident model is
# available to read `.config.hidden_size` from directly.
_DEFAULT_HIDDEN_SIZE = 2048

# Truncation cap (Threat T-05-03, DoS): bound the tokenized sequence length
# so a 10k-char correction cannot produce an unbounded forward pass.
_MAX_TOKENS = 512

# Module-level singleton for the separate (non-resident) base-model copy --
# loaded once, lazily, on first use when capture.inference.MODEL is None.
_SEPARATE_MODEL = None
_SEPARATE_TOKENIZER = None


def _mean_pool_normalize(hidden_states, attention_mask):
    """Mean-pool the last hidden state over the sequence dim (masked), then
    L2-normalize. `hidden_states`: (batch, seq, hidden); `attention_mask`:
    (batch, seq)."""
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)
    return pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _resolve_base_model_id() -> str:
    """Mirror main.py's `_resolve_base_model_id()` (TWIN_BASE_MODEL env,
    else the checkpoint's PeftConfig.base_model_name_or_path, else
    "HuggingFaceTB/SmolLM3-3B") without importing main.py -- main.py loads
    models at import time and twin/* must never import it (anti-circular-
    import convention documented throughout this codebase, e.g.
    twin/adapter_server.py's module docstring)."""
    import os

    explicit = os.environ.get("TWIN_BASE_MODEL")
    if explicit:
        return explicit
    try:
        from peft import PeftConfig

        checkpoint = os.environ.get(
            "TWIN_CHECKPOINT",
            "HuggingFaceTB/SmolLM3-3B",
        )
        return PeftConfig.from_pretrained(checkpoint).base_model_name_or_path
    except Exception:
        return "HuggingFaceTB/SmolLM3-3B"


def _load_separate_copy_impl():
    """Real separate-copy loader: torch/transformers imported lazily here.
    Never invoked by tests directly (monkeypatched instead) -- exercised
    only when capture.inference.MODEL is None (vLLM mode)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from capture import config as _config

    base_model_id = _resolve_base_model_id()
    device = _config.get_fastweights_hidden_device()

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = AutoModelForCausalLM.from_pretrained(base_model_id)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _get_separate_copy():
    """Cache the separate copy at module level so it loads once, lazily,
    across every HiddenStateEmbedder instance -- mirrors capture.inference's
    own MODEL/TOKENIZER global pattern."""
    global _SEPARATE_MODEL, _SEPARATE_TOKENIZER
    if _SEPARATE_MODEL is None:
        _SEPARATE_MODEL, _SEPARATE_TOKENIZER = _load_separate_copy_impl()
    return _SEPARATE_MODEL, _SEPARATE_TOKENIZER


def _resolve_device(model):
    """Best-effort device lookup for moving tokenizer inputs onto the
    resident model's device (mirrors capture/inference.py's
    `next(MODEL.parameters()).device` idiom). Falls back to "cpu" for
    anything that doesn't expose `.parameters()` (e.g. test stubs)."""
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        return "cpu"


class HiddenStateEmbedder(Embedder):
    """Text -> L2-normalized float32 vector via mean-pooled last-layer
    hidden states of the base SmolLM3-3B (reused resident copy or a lazy
    separate CPU-default copy)."""

    def _resolve(self):
        if _inference.MODEL is not None:
            return _inference.MODEL, _inference.TOKENIZER  # transformers-serve mode: reuse
        return _get_separate_copy()  # vLLM mode or MODEL unset: lazy separate load

    def encode(self, text: str) -> np.ndarray:
        import torch

        model, tokenizer = self._resolve()
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=_MAX_TOKENS)
        inputs = inputs.to(_resolve_device(model))
        with torch.no_grad():
            disable_adapter = getattr(model, "disable_adapter", None)
            ctx = disable_adapter() if callable(disable_adapter) else nullcontext()
            with ctx:
                outputs = model(**inputs, output_hidden_states=True)
        pooled = _mean_pool_normalize(outputs.hidden_states[-1], inputs["attention_mask"])
        return np.asarray(pooled[0].cpu().numpy(), dtype=np.float32)

    @property
    def dim(self) -> int:
        model = _inference.MODEL
        if model is not None:
            cfg = getattr(model, "config", None)
            hidden_size = getattr(cfg, "hidden_size", None) if cfg is not None else None
            if hidden_size:
                return hidden_size
        return _DEFAULT_HIDDEN_SIZE
