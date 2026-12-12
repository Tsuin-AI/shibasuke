"""GPU-free delegation helper for the POST /complete alias.

Routes /complete's normal message path through the Phase-2 twin
(twin.harness.handle_question) so /complete works in vLLM serving mode,
where main.model is None and the legacy Path-A model.generate agentic loop
in main.py would 500. Kept in the GPU-free twin package so this module and
its test (tests/test_complete_alias.py) import no torch/transformers; main.py
passes its module-global conversation_buff in.
"""

from __future__ import annotations

import os

# Bound into this module's namespace so tests monkeypatch
# complete_alias.handle_question, mirroring how test_twin_ask.py
# monkeypatches twin_ask_router.handle_question.
from twin.harness import handle_question

# Bound into this module's namespace (same reason as handle_question above)
# so tests monkeypatch complete_alias.write_chat_statement. The single shared
# declarative-statement write implementation -- also called by
# twin/discord_bots.py -- lives in twin/chat_memory.py.
from twin.chat_memory import write_chat_statement


async def complete_via_twin(msg: str, conversation_buff: list, language: str = "en") -> str:
    """Answer `msg` as the twin (dev_id via TWIN_DEV_ID env, default
    "demo-dev"), append the assistant turn to conversation_buff unless it
    starts with '{' or '[MEMORY]' (mirrors the existing guard in main.py's
    /complete handler), and return the answer as a bare str."""
    dev_id = os.environ.get("TWIN_DEV_ID", "demo-dev")
    print(f"[complete_alias] delegating /complete to twin for dev_id={dev_id}")

    # Cross-turn memory: main.py appends the current user turn to conversation_buff
    # BEFORE calling us, so conversation_buff[-1] is this question. Pass the PRIOR
    # turns (everything before it) as history so the twin has conversational
    # continuity again — the original Path-A loop fed conversation_buff[-N:] to the
    # model; the twin alias had dropped it. handle_question bounds the window.
    prior = [t for t in conversation_buff[:-1]
             if isinstance(t, dict) and t.get("role") in ("user", "assistant") and t.get("content")]

    answer, _emoji, _label, _sources = await handle_question(
        dev_id, msg, hedge=False, history=prior, language=language)

    if not (answer.startswith("{") or answer.startswith("[MEMORY]")):
        conversation_buff.append({"role": "assistant", "content": answer})  # clean, no marker

    # Write DECLARATIVE user statements to FastWeights so a later question can
    # RETRIEVE the fact ("Have I met X?" recalls "the user said they met X").
    # write_chat_statement (twin/chat_memory.py) owns the question guard, the
    # kill-switch check, and the never-raises contract -- see its docstring
    # for why questions are excluded. Bare call: it cannot raise.
    write_chat_statement(dev_id, msg)

    # Prepend machine-readable markers so the desktop app can render badges (like
    # the Discord bot's 🟢/🟡/🔴). The electron relay parses and STRIPS them before
    # TTS/display; other callers can ignore them. Short-circuits (greeting/mode-
    # switch) return empty emoji/label => no CONF marker.
    #   [[TOPIC|<subject>]]  -- the current conversation topic (empty => omitted)
    #   [[CONF|<emoji>|<label>]]  -- confidence of this answer
    prefix = ""
    try:
        from twin.harness import get_topic
        _topic = (get_topic(dev_id) or "").strip()
        if _topic:
            # Guard the delimiters so a topic can never break the marker parse.
            _topic = _topic.replace("[", "(").replace("]", ")").replace("|", "/")
            prefix += f"[[TOPIC|{_topic}]]"
    except Exception as _exc:  # noqa: BLE001 - topic marker must never break answering
        print(f"[topic] marker failed: {type(_exc).__name__}", flush=True)
    if _emoji or _label:
        prefix += f"[[CONF|{_emoji}|{_label}]]"
    return f"{prefix}{answer}" if prefix else answer
