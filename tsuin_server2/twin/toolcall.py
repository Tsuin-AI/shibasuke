"""Tool-call parsing, standalone (quick task 260824-tlv).

Lifted verbatim out of the Mistral Vibe shim's `routers/openai_compat.py`,
where it was measured, so the RLVR reward can score the same thing the CLI
scored. A reward function must not import a FastAPI router, and two copies of
this logic would drift on exactly the details that took live runs to get right.

The behaviour worth not re-deriving:

  - STRICT vs LENIENT are counted separately. Strict is the `<tool_call>` XML
    that chat_template01.jinja actually asks for; lenient is a call recovered
    from any other shape (tag-less, Python-repr with single quotes and `None`,
    or Mistral-v0.3's `[TOOL_CALLS][{...}]`). A merged rate is meaningless --
    Mistral's native syntax is lenient by construction, not by defect.
  - `name` is REQUIRED and never inferred from the offered-schema list.
    Inferring it happens to work only while exactly one schema is in play and
    silently invents a decision the model did not make in every other case.
  - Defect C: a call naming a tool that was never offered is rejected rather
    than dispatched.
"""

from __future__ import annotations

import ast
import json
import re
import uuid
import warnings
from typing import Any

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)



def _render_arguments(arguments) -> str:
    """A STABLE string for `arguments`, which is used as a dedup key.

    `json.dumps` alone is not safe here. The parser at `_parse_payload` falls
    back to `ast.literal_eval`, and a model that emits a Python SET literal --
    `{"location", "date"}`, i.e. a JSON object with the colons missing, a very
    plausible malformation -- yields a `set`, which `json.dumps` refuses:

        TypeError: Object of type set is not JSON serializable

    That crashed a scoring probe after 3.7h of GPU on 2026-09-09 (260907-hmb,
    the paired-checkpoint interleaved run, final step-600 checkpoint lost).
    A MALFORMED MODEL OUTPUT MUST NOT KILL THE SCORER -- it should be counted
    as malformed and scored. `repr` is a stable fallback and this value is only
    ever a dedup key, never re-parsed.
    """
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments)
    except TypeError:
        # Sets are SORTED rather than repr'd: Python randomises string hashing
        # per process (PYTHONHASHSEED), so `repr({"a","b"})` can order
        # differently between runs and would make the dedup key unstable across
        # processes. Sorting is deterministic; anything still unserialisable
        # falls back to repr, which is at least stable within one pass.
        def _fallback(o):
            if isinstance(o, (set, frozenset)):
                return sorted(o, key=repr)
            return repr(o)

        try:
            return json.dumps(arguments, default=_fallback)
        except TypeError:
            return repr(arguments)

def strip_reasoning(text: str) -> str:
    """Strip any <think>...</think> block before returning content."""
    return _THINK_RE.sub("", text or "").strip()


def parse_tool_calls(
    raw: str, *, known_names: set[str] | None = None
) -> tuple[list[dict[str, Any]], str, int, bool, int]:
    """Parse `<tool_call>{...}</tool_call>` XML blocks out of `raw`.

    Returns (openai_tool_calls, remaining_content, block_count, any_malformed,
    unknown_name_count). Only SUCCESSFULLY parsed blocks are removed from the returned content --
    a malformed block degrades to plain content (visible, not raised) and
    flips `any_malformed` for the trace.

    `known_names` (Defect C, SMOKE.md Run 6) is the set of tool names the
    request actually offered. When supplied, a block naming anything else
    degrades to visible content instead of becoming a call. Measured live:
    asked "What is your name?" with only `read_file` offered, the model
    answered `<tool_call>{"name": "S2", "arguments": {}}</tool_call>` -- its
    answer, in tool-call clothing. Without this check the shim handed Vibe a
    dispatchable call for a tool absent from its registry, and counted it as
    a successful tool call in the rate measurements. Default None keeps
    validation off so existing callers and tests are unchanged.
    """
    matches = list(_TOOL_CALL_RE.finditer(raw))
    calls: list[dict[str, Any]] = []
    malformed = False
    remove_spans: list[tuple[int, int]] = []
    unknown = 0

    for match in matches:
        block = match.group(1)
        try:
            payload = json.loads(block)
            name = payload["name"]
            arguments = payload.get("arguments", {})
        except Exception:  # noqa: BLE001 - a malformed block must not raise
            malformed = True
            continue
        if not isinstance(name, str):
            # A non-string "name" (list/dict/number/bool/null) cannot name a
            # tool, and is not necessarily hashable -- the `not in known_names`
            # test below raises TypeError on a list. That escaped the try/except
            # above, which exists so a malformed block never raises, and killed
            # sy4 arm 6 at training step 15 (quick task 260903-0u7). Treat it as
            # what it is: a malformed block, left in the content.
            malformed = True
            continue
        if known_names is not None and name not in known_names:
            unknown += 1
            continue  # leave it in the content; it is not a call anyone can dispatch
        calls.append({
            "index": len(calls),
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": _render_arguments(arguments),
            },
        })
        remove_spans.append(match.span())

    content = raw
    for start, end in sorted(remove_spans, reverse=True):
        content = content[:start] + content[end:]

    return calls, content.strip(), len(matches), malformed, unknown


def _object_literal_spans(text: str) -> list[tuple[int, int]]:
    """Yield (start, end) spans of every balanced `{...}` region in `text`.

    Brace-depth scan with minimal quote awareness, so a brace inside a quoted
    string does not open or close a candidate. Backslash escapes are honored.
    """
    spans: list[tuple[int, int]] = []
    depth = 0
    start = -1
    quote: str | None = None
    escaped = False

    for i, ch in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start >= 0:
                    spans.append((start, i + 1))
                    start = -1
    return spans


_TOOL_CALLS_RESIDUE_RE = re.compile(r"\[TOOL_CALLS\]\s*(?:\[\s*(?:,\s*)*\])?")


def recover_tool_calls(
    raw: str, *, known_names: set[str] | None = None
) -> tuple[list[dict[str, Any]], str, int, int]:
    """Lenient fallback for a tool call the model emitted WITHOUT `<tool_call>` tags.

    Measured on this model (see SMOKE.md "Run 3"): 3 of 10 attempts produced the
    right tool with right-shaped arguments but wrapped as a bare Python repr --
    single quotes, `None` instead of `null`, no XML tags. Those are formatting
    misses, not decision misses, so they are recoverable without touching the
    weights.

    Accepts a bare object literal carrying BOTH a non-empty string `name` and an
    `arguments` key, parsed as JSON first and as a Python literal second.
    `name` is REQUIRED and is never inferred from the request's tool schemas --
    inferring it happens to work only while exactly one schema is in play, and
    silently invents a decision the model did not make in every other case.

    `known_names` applies the same Defect C check as parse_tool_calls: a
    literal naming a tool the request never offered is left as content.

    Returns (openai_tool_calls, remaining_content, recovered_count,
    unknown_name_count). Duplicate
    (name, arguments) pairs collapse to one call: the observed repeats are the
    model restating one intent, not requesting the same tool twice.
    """
    calls: list[dict[str, Any]] = []
    remove_spans: list[tuple[int, int]] = []
    seen: set[tuple[str, str]] = set()
    unknown = 0

    for start, end in _object_literal_spans(raw or ""):
        block = raw[start:end]
        payload: Any = None
        for loads in (json.loads, ast.literal_eval):
            try:
                # ast.literal_eval COMPILES the candidate, and the candidate is
                # untrusted model output. Text containing regex escapes (`\.`,
                # `\d` -- both observed in live completions) makes the compiler
                # emit SyntaxWarning. The parse fails and is skipped either
                # way, but unsuppressed it floods a training log, and under
                # `-W error` it changes a skip into a raise. Scoping the filter
                # to this call keeps every other warning in the process intact.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    payload = loads(block)
                break
            except Exception:  # noqa: BLE001 - a non-literal candidate is just not a call
                payload = None
        if not isinstance(payload, dict):
            continue

        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            continue  # no name -> not recoverable; do NOT infer it from the schema list
        if "arguments" not in payload:
            continue
        if known_names is not None and name not in known_names:
            unknown += 1
            continue  # not a dispatchable call -- leave it visible as content

        arguments = payload.get("arguments")
        rendered = _render_arguments(arguments)
        key = (name, rendered)
        if key in seen:
            remove_spans.append((start, end))
            continue
        seen.add(key)

        calls.append({
            "index": len(calls),
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": rendered},
        })
        remove_spans.append((start, end))

    content = raw or ""
    for start, end in sorted(remove_spans, reverse=True):
        content = content[:start] + content[end:]

    # Mistral-v0.3 wraps its calls as `[TOOL_CALLS][{...}, {...}]`. The brace
    # scan above already lifts each object out (and Defect C still rejects an
    # unoffered name), so no new syntax is parsed here -- but removing the
    # objects leaves the marker and empty brackets behind as content. Left in
    # place they reach the user and, worse, sit in the string the honesty
    # guard scans. Only ever strips an EMPTY residue, so a `[TOOL_CALLS]` that
    # yielded no recoverable call stays fully visible.
    content = _TOOL_CALLS_RESIDUE_RE.sub("", content) if calls else content

    return calls, content.strip(), len(calls), unknown


def resolve_tool_call(completion: str, tool_call_str, known_names):
    """Return (func_call, tool_call_str) for a completion, recovering a mangled
    envelope when the tagged path could not produce one.

    ENVELOPE RECOVERY (quick task 260824-tlv). Measured on the 64-task tool-call
    corpus: the twin adapter picks the RIGHT tool with the RIGHT arguments and
    fails only on the envelope, in two mechanical ways -- a bare call with no
    <tool_call> wrapper, and a wrapper whose contents carry literal backslash-n
    instead of newlines. The tagged path drops the first (no regex match) and
    RAISES on the second (json.loads of "\n{...}\n"), so 23 of 40 correct calls
    per run were thrown away at serving time while the model was blamed for not
    making them.

    twin.toolcall.recover_tool_calls already handled exactly these cases and is
    covered by tests/test_toolcall.py; it was written for the training harness
    and never wired in here. It stays a FALLBACK -- a well-formed tagged call
    takes the identical route it always did -- and it keeps the Defect C check,
    so a cleanly-formatted call naming a tool nobody offered is still refused:
    that is a wrong DECISION, and a lenient parser must not rescue it.
    """
    func_call = None
    if tool_call_str:
        try:
            func_call = json.loads(tool_call_str)
        except (ValueError, TypeError) as exc:
            print(f"tagged tool call did not parse, trying recovery: {exc}")
            func_call = None

    if func_call is None:
        recovered, _, _, n_unknown = recover_tool_calls(
            completion, known_names=set(known_names))
        if n_unknown:
            print(f"recovery skipped {n_unknown} call(s) naming an unoffered tool")
        if recovered:
            fn = recovered[0]["function"]
            try:
                args = json.loads(fn["arguments"])
            except (ValueError, TypeError):
                args = fn["arguments"]
            func_call = {"name": fn["name"], "arguments": args}
            # keep the de-dupe key meaningful on the recovered path too
            tool_call_str = json.dumps(func_call, sort_keys=True)
            print(f"RECOVERED tool call from a malformed envelope: {fn['name']}")

    return func_call, tool_call_str


def tool_use_from_completion(completion: str, offered_names) -> dict | None:
    """Build a Strands `toolUse` block from a raw twin completion, or None.

    The bridge that lets the live twin dispatch at all (quick task 260824-tlv).
    `SmolLM3StrandsModel.stream()` previously accepted `tool_specs`, ignored
    them, and always closed with `stopReason="end_turn"`, so Strands' native
    tool loop could never fire -- which is why tool-call training had no live
    consumer no matter how well the model emitted calls.

    `input` is returned already JSON-ENCODED because Strands accumulates
    contentBlockDelta toolUse inputs as a STRING and then json.loads it, falling
    back to `{}` on a parse error WITHOUT raising. An unencodable argument would
    therefore dispatch the tool with empty arguments and no visible failure, so
    anything that will not serialise is refused here instead.
    """
    call, _ = resolve_tool_call(completion, None, offered_names)
    if not call:
        return None
    try:
        encoded = json.dumps(call["arguments"] if isinstance(call["arguments"], dict)
                             else json.loads(call["arguments"]))
    except (TypeError, ValueError):
        print(f"tool call {call['name']!r} had non-serialisable arguments; not dispatching")
        return None
    return {
        "toolUseId": f"tooluse_{uuid.uuid4().hex[:24]}",
        "name": call["name"],
        "input": encoded,
    }
