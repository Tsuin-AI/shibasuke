"""Raw generation for archaeology Q&A (v1.5 Phase C).

Why this exists rather than reusing `/complete` or `/twin/ask`:

- `/complete` prepends the twin's identity system prompt, folds in
  `assistant_memory` / `code_memory`, and carries a server-side
  `conversation_buff`. Measured live on the A10G box, that machinery
  dominates a 3B model's attention: handed a retrieval-grounded archaeology
  prompt, it answered with persona ("I don't have the specific intent...")
  and generic Java commentary rather than the requested analysis.
- `/twin/ask` runs the hedge gate, which this project has already measured
  zeroing retrieval hits so the twin hedges *before the model runs*.

Archaeology supplies its own grounding and its own instruction, and needs the
model to follow them. So this router is a thin, deliberately dumb pass-through
to `capture.inference.generate_completion`: system + user in, text out, no
memory, no persona, no conversation state.

Auth: behind require_secret like every other non-public router.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from capture.security import require_secret

router = APIRouter(
    prefix="/archaeology", tags=["archaeology"], dependencies=[Depends(require_secret)]
)


class GenerateRequest(BaseModel):
    user: str
    system: str = ""
    max_new_tokens: int = 400
    enable_thinking: bool = False
    adapter_id: str | None = None
    greedy: bool = True


@router.get("/health")
async def health() -> dict:
    return {"ok": True, "router": "archaeology"}


@router.get("/adapters")
async def adapters() -> dict:
    """Which LoRA adapters the shared model actually carries, and which is
    active. Exposed so a claim about *which* twin answered is checkable
    rather than taken on trust."""
    from capture import inference as _inf

    model = getattr(_inf, "MODEL", None)
    if model is None:
        return {"engine": "none", "adapters": [], "active": None}
    names = list(getattr(model, "peft_config", {}) or {})
    return {
        "engine": "transformers",
        "base": os.environ.get("TWIN_CHECKPOINT", "?"),
        "adapters": names,
        "active": getattr(model, "active_adapter", None),
    }


@router.post("/generate")
async def generate(body: GenerateRequest) -> dict:
    """One ChatML round trip, nothing else.

    Errors surface as 503 rather than a placeholder string: the caller's
    citation-attribution layer must never mistake an outage for the twin
    having produced an ungrounded answer."""
    messages: list[dict] = []
    if body.system.strip():
        messages.append({"role": "system", "content": body.system})
    messages.append({"role": "user", "content": body.user})

    try:
        from capture.inference import generate_completion

        text = generate_completion(
            messages,
            max_new_tokens=body.max_new_tokens,
            enable_thinking=body.enable_thinking,
            adapter_id=body.adapter_id,
            greedy=body.greedy,
        )
    except RuntimeError as exc:  # MODEL/TOKENIZER unset
        raise HTTPException(status_code=503, detail=f"model unavailable: {exc}") from exc

    return {"text": text}
