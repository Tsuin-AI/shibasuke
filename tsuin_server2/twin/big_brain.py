"""BigBrainStrandsModel — the "upper-bound" reasoning core for the twin.

The shipped floor is SmolLM3-3B (twin.model_provider.SmolLM3StrandsModel),
chosen to stay cheap to train + serve. This hackathon demonstrates the
CEILING: when compute is not the bottleneck, the twin's brain can be any
large, OpenAI-compatible reasoning model — our own gpt-oss-20b on vLLM, a
Tenstorrent-hosted endpoint, or a frontier cloud model.

It mirrors SmolLM3StrandsModel exactly (same Strands event contract, same
role mapping) so build_agent can swap it in transparently. Selection is
purely env-gated, so an unconfigured deployment is byte-for-byte the floor:

  TWIN_BRAIN_BASE_URL   OpenAI-compatible base, e.g. http://gpu:8000/v1
                        (setting this ENABLES the big brain)
  TWIN_BRAIN_MODEL      model id (default: gpt-oss-20b)
  TWIN_BRAIN_API_KEY    optional bearer token
  TWIN_BRAIN_MAX_TOKENS default 512
  TWIN_BRAIN_TEMPERATURE default 0.3
"""

from __future__ import annotations

import os
import re
from typing import Any, AsyncIterable, Optional

import httpx
from strands.models import Model


def big_brain_enabled() -> bool:
    return bool(os.environ.get("TWIN_BRAIN_BASE_URL", "").strip())


class BigBrainStrandsModel(Model):
    """Strands Model provider backed by an OpenAI-compatible chat endpoint."""

    def __init__(self, dev_id: str, server=None, temperature: float | None = None) -> None:
        self.dev_id = dev_id
        self.server = server  # unused; kept for a uniform constructor signature
        self.base_url = os.environ.get("TWIN_BRAIN_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("TWIN_BRAIN_MODEL", "gpt-oss-20b")
        self.api_key = os.environ.get("TWIN_BRAIN_API_KEY", "")
        self.max_tokens = int(os.environ.get("TWIN_BRAIN_MAX_TOKENS", "512"))
        # General default ~0.55: the sweep showed higher temp gives more COMPLETE
        # (not less faithful) answers on clean grounding. A per-request override
        # (task-aware: lower for coding) takes precedence when supplied.
        self.temperature = (temperature if temperature is not None
                            else float(os.environ.get("TWIN_BRAIN_TEMPERATURE", "0.55")))

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> dict:
        return {"dev_id": self.dev_id, "base_url": self.base_url, "model": self.model}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError("BigBrainStrandsModel returns free-form completions only.")
        yield  # pragma: no cover - keeps this an async generator per the base contract

    async def stream(
        self,
        messages,
        tool_specs: Optional[list] = None,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict]:
        chat: list[dict] = []
        if system_prompt:
            chat.append({"role": "system", "content": system_prompt})
        for m in messages:
            role = "assistant" if m.get("role") == "assistant" else m.get("role", "user")
            # OpenAI chat only accepts system/user/assistant/tool; map the
            # twin's tool-role grounding turn to a user turn so no content is
            # dropped (the grounding block is prepended to the question).
            if role not in ("system", "user", "assistant"):
                role = "user"
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
            chat.append({"role": role, "content": content})

        yield {"messageStart": {"role": "assistant"}}

        answer = await self._complete(chat)

        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": answer}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    async def _complete(self, chat: list[dict]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": chat,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(f"{self.base_url}/chat/completions",
                                      headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
                return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:  # noqa: BLE001 - never break the answer path
            print(f"[big_brain] completion failed: {type(exc).__name__}: {exc}", flush=True)
            return ("I couldn't reach my reasoning core just now, but based on "
                    "the developer's footprint I can still point you at the "
                    "relevant sources above.")


def coding_temperature(question: str) -> float:
    """Task-aware temperature for the big brain: LOWER for coding tasks/questions
    (precision, less variety), the general default otherwise (completeness).

    TWIN_BRAIN_TEMPERATURE_CODE (default 0.2) vs TWIN_BRAIN_TEMPERATURE (0.55).
    """
    general = float(os.environ.get("TWIN_BRAIN_TEMPERATURE", "0.55"))
    code = float(os.environ.get("TWIN_BRAIN_TEMPERATURE_CODE", "0.2"))
    q = (question or "").lower()
    # Unambiguous coding signals -> code temp on their own.
    if "```" in question or re.search(r"\bdef \w|\bclass \w|=>|;\s*$", question):
        return code
    if re.search(r"\b(debug|refactor|compile|traceback|stack trace|unit test|leetcode|"
                 r"regex|codebase|c\+\+)\b", q):
        return code
    # Weaker coding verbs need a coding object to avoid false positives
    # ("fix the meeting" is not code).
    verb = re.search(r"\b(write|wrote|written|implement|coded?|fix(ed)?|optimi[sz]e|"
                     r"add a test|patch|function|method|class)\b", q)
    obj = re.search(r"\b(code|implementation|function|method|class|algorithm|snippet|query|"
                    r"sql|bug|error|exception|api|endpoint|script|module|test|logic|typescript|"
                    r"javascript|python|java\b|rust|golang|\bgo\b)\b", q)
    if verb and obj:
        return code
    return general


def select_twin_model(dev_id: str, server, temperature: float | None = None):
    """Return the big-brain model when TWIN_BRAIN_BASE_URL is set, else the
    shipped SmolLM3 floor — keeping an unconfigured deployment unchanged.
    `temperature`, when supplied, overrides the big brain's default (task-aware)."""
    if big_brain_enabled():
        print(f"[big_brain] enabled: {os.environ.get('TWIN_BRAIN_MODEL', 'gpt-oss-20b')} "
              f"@ {os.environ.get('TWIN_BRAIN_BASE_URL')} temp={temperature}", flush=True)
        return BigBrainStrandsModel(dev_id, server, temperature=temperature)
    from twin.model_provider import SmolLM3StrandsModel
    return SmolLM3StrandsModel(dev_id, server)
