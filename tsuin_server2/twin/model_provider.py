"""SmolLM3StrandsModel — the custom Strands Model provider for the twin
(TWN-02, D-04 AWS-ready seam).

One thin instance is constructed per dev_id, all sharing one TwinAdapterServer.
Its single job is to convert Strands' generic message list into the SAME role
vocabulary the live chat_template01.jinja understands and delegate generation
to the shared, lock-guarded adapter server.

CRITICAL role-mapping rule (RESEARCH Pitfall 1 / PATTERNS "CRITICAL role-mapping
rule"): the live tokenizer template only branches on system / user / tool /
assistant. The model's own turn maps to the assistant label at inference time.
The alternate label used only when writing stored training rows
(capture/chatml.py's ROLES tuple) is a storage convention and is deliberately
NOT imported into this live-serving path — feeding it to apply_chat_template
would silently drop that turn from the prompt. Retrieved grounding content stays
in tool/user turns and is never merged into the system turn (Pitfall 6).
"""

from __future__ import annotations

import os
from typing import Any, AsyncIterable, Optional

from strands.models import Model

from twin.toolcall import tool_use_from_completion


def _template_tools(tool_specs: list) -> list[dict]:
    """Strands ToolSpec -> the dict shape chat_template01.jinja renders.

    A ToolSpec carries its schema at `inputSchema.json`; the template wants a
    flat `parameters`. Anything without a name is dropped rather than rendered
    as a nameless entry the model could try to call.
    """
    out: list[dict] = []
    for spec in tool_specs or []:
        if not isinstance(spec, dict) or not spec.get("name"):
            continue
        schema = spec.get("inputSchema") or {}
        if isinstance(schema, dict) and "json" in schema:
            schema = schema["json"]
        out.append({
            "name": spec["name"],
            "description": spec.get("description", ""),
            "parameters": schema or {"type": "object", "properties": {}},
        })
    return out


class SmolLM3StrandsModel(Model):
    """One thin instance per dev_id; all instances share one TwinAdapterServer."""

    def __init__(self, dev_id: str, server) -> None:
        self.dev_id = dev_id
        self.server = server

    def update_config(self, **model_config: Any) -> None:
        # No per-call config surface is needed for the MVP.
        pass

    def get_config(self) -> dict:
        return {"dev_id": self.dev_id, "checkpoint": getattr(self.server, "checkpoint", None)}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        # The twin returns free-form ChatML completions only in the Phase 2 MVP;
        # structured (schema-constrained) output is out of scope. Declared to
        # satisfy the abstract Model contract; fails fast if ever invoked.
        raise NotImplementedError(
            "SmolLM3StrandsModel does not support structured_output in the Phase 2 "
            "MVP — the twin produces free-form ChatML completions only."
        )
        yield  # pragma: no cover - keeps this an async generator per the base contract

    async def stream(
        self,
        messages,
        tool_specs: Optional[list] = None,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict]:
        if self.server is None:
            raise RuntimeError(
                "SmolLM3StrandsModel.server is not set. main.py constructs the shared "
                "TwinAdapterServer and passes it into each provider instance; in tests, "
                "pass a TwinAdapterServer (or a stub) explicitly."
            )

        # Strands message list -> the live chat_template01.jinja role vocabulary.
        chat_messages: list[dict] = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        for m in messages:
            incoming = m.get("role")
            mapped = "assistant" if incoming == "assistant" else incoming
            content = m.get("content", "")
            if isinstance(content, list):
                text = "".join(
                    b.get("text", "") for b in content if isinstance(b, dict)
                )
            else:
                text = content
            chat_messages.append({"role": mapped, "content": text})

        yield {"messageStart": {"role": "assistant"}}

        # Render the offered tools into the prompt. chat_template01.jinja emits
        # `tool | string` -- Python's REPR of each dict, not JSON -- so the shape
        # here is the plain {name, description, parameters} the template (and the
        # 64-task eval corpus) expects, NOT Strands' ToolSpec. Without this the
        # model never learns the tools exist and cannot call what it cannot see.
        template_tools = _template_tools(tool_specs) if tool_specs else None

        # Delegate to the shared, lock-guarded adapter server (the AWS-ready seam).
        answer = await self.server.invoke(
            self.dev_id, chat_messages, tools=template_tools)

        # TOOL DISPATCH (quick task 260824-tlv). This provider used to accept
        # `tool_specs`, ignore them, and always close with end_turn, so Strands'
        # native tool loop could not fire against the live twin -- documented as
        # LOCKED in twin/schedule_intent.py, and the reason schedule_task is
        # prompted-JSON extraction. Unlocked deliberately: the model DOES emit
        # correct calls (right tool, right arguments) and the only thing
        # standing between it and a dispatch was this provider plus the envelope
        # damage that twin.toolcall.resolve_tool_call repairs.
        #
        # schedule_task is UNAFFECTED: it goes through server.invoke directly
        # (prompted JSON), never through this stream(), so that locked design
        # stands exactly as written.
        #
        # TWIN_TOOL_DISPATCH=0 restores the previous text-only behaviour.
        tool_use = None
        if tool_specs and os.environ.get("TWIN_TOOL_DISPATCH", "1").strip() not in ("0", "false", "no", "off"):
            offered = {
                spec.get("name") for spec in tool_specs
                if isinstance(spec, dict) and spec.get("name")
            }
            if offered:
                tool_use = tool_use_from_completion(answer, offered)

        if tool_use is None:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": answer}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return

        print(f"[twin] dispatching tool {tool_use['name']!r} for dev {self.dev_id}", flush=True)
        yield {"contentBlockStart": {"start": {"toolUse": {
            "toolUseId": tool_use["toolUseId"], "name": tool_use["name"]}}}}
        # Strands accumulates this as a string and json.loads it at block stop.
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": tool_use["input"]}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
