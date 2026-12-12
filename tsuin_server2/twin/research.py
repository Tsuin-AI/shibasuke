"""Twin-side research-digest synthesis for scheduled "research" jobs
(quick-260731-lg5).

`synthesize_post` asks the twin's own model (via `TwinAdapterServer.invoke`)
to pick the single best web-search result and produce a short curated post,
returning a strict {"message": str, "url": str} result or None on any
failure. Fails safe (None -- post nothing) on empty results or unparseable
model output, mirroring `twin/condition_eval.py`'s discipline exactly.

Untrusted-content boundary (T-lg5-01, mirrors twin/condition_eval.py's same
boundary): the query and result titles/snippets/urls are attacker-
influenceable content (arbitrary web-search hits) confined to a single
user-role turn, never concatenated into the fixed system prompt.
"""

from __future__ import annotations

import json
import os
import re

_RESEARCH_SYSTEM_PROMPT = (
    "You are picking the single best web-search result to share with a "
    "team, given a research query and a list of candidate results (title, "
    "snippet, url). Pick the ONE result that best answers the query and "
    "write a short (one or two sentence) blurb summarizing why it's worth "
    "sharing. Respond with ONLY a JSON object, no markdown fences, no "
    "explanation, no extra text: "
    '{"message": "<one short blurb>", "url": "<the chosen result\'s url>"}'
)

_MESSAGE_MAX_CHARS = 500

# Opt-in reasoning-mode guided-decoding constant (quick task 260731-w6s).
#
# WHY a guided_regex (not a whole-output guided_json): this path runs over
# /v1/completions with enable_thinking=True, which pre-fills the OPENING
# `<think>` into the PROMPT (see capture/vllm_engine.py's module docstring) --
# the model then free-generates reasoning text. A whole-output guided_json
# would force strict JSON from token 0, killing the reasoning block entirely.
# This regex instead allows ANY reasoning text ([\s\S]*?, non-greedy) up to
# the CLOSING `</think>`, then forces exactly one flat {"message", "url"}
# JSON object (message-before-url, escaped-char-tolerant strings) -- making
# a malformed/unclosed-think or non-JSON reasoning-mode reply impossible by
# construction. Verified to: search-match a valid close-think + flat JSON
# object; NOT match pure prose; NOT match a JSON object whose "url" appears
# only inside "message" (no top-level url field) -- see test_research.py.
_RESEARCH_GUIDED_REGEX = (
    r'[\s\S]*?</think>\s*\{"message":\s?"(\\.|[^"\\])*",\s?"url":\s?"(\\.|[^"\\])*"\}'
)


def _reasoning_enabled() -> bool:
    """Read TWIN_RESEARCH_REASONING (default OFF): opt-in gate for the
    reasoning+guided-decoding path in synthesize_post.

    Returns:
        True when the env var is set to a truthy string ("1", "true",
        "yes", case-insensitive, surrounding whitespace ignored); False
        otherwise (including when unset). Default OFF means synthesize_post
        reproduces today's behavior exactly unless an operator opts in.
    """
    return os.environ.get("TWIN_RESEARCH_REASONING", "").strip().lower() in {"1", "true", "yes"}


def _strip_fence(text: str) -> str:
    """Defensively strip a leading/trailing ```json (or bare ```) fence
    before json.loads (mirrors condition_eval._strip_fence -- 3B models
    routinely wrap JSON replies in a markdown code fence)."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[len("json"):].strip()
    return cleaned


def _format_results(results: list[dict]) -> str:
    lines = []
    for idx, item in enumerate(results, start=1):
        title = (item or {}).get("title", "") or ""
        url = (item or {}).get("url", "") or ""
        snippet = (item or {}).get("snippet", "") or ""
        lines.append(f"{idx}. title: {title}\n   url: {url}\n   snippet: {snippet}")
    return "\n".join(lines)


def _candidate_from_parsed(parsed) -> dict | None:
    """Validate a parsed JSON value as a research-post candidate: must be a
    dict with non-empty "message" (stripped, capped to _MESSAGE_MAX_CHARS)
    AND non-empty "url"; otherwise None. Never raises."""
    if not isinstance(parsed, dict):
        return None
    try:
        message = str(parsed.get("message", "")).strip()[:_MESSAGE_MAX_CHARS]
        url = str(parsed.get("url", "")).strip()
    except (TypeError, AttributeError):
        return None
    if not message or not url:
        return None
    return {"message": message, "url": url}


def _parse_research_output(raw: str) -> dict | None:
    """Tolerantly parse the model's research-synthesis reply into a
    {"message", "url"} dict, or None.

    WHY: short-reasoner adapters wrap the answer in `<think>` blocks,
    sometimes malformed, and the stronger v920 adapter emits the JSON
    BEFORE `</think>` and then repeats it
    (`{json}\\n\\n</think>\\n<think>\\n{json}`). A plain `_strip_fence` +
    `json.loads` only handles clean JSON or a well-formed
    `<think>...</think>{json}` shape, so it silently drops v920's good
    picks (twin posts nothing). This never raises on any input.
    """
    if not raw:
        return None

    # Strategy A: strip COMPLETE <think>...</think> blocks (non-greedy,
    # DOTALL) from raw, then parse the remainder normally. Handles clean
    # JSON, a well-formed think-before-answer (`<think>reason</think>
    # {json}`), and fenced-JSON shapes. This runs first so a clean or
    # well-closed reply is returned via the simple remainder path.
    try:
        stripped = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        cleaned = _strip_fence(stripped)
        parsed = json.loads(cleaned)
        candidate = _candidate_from_parsed(parsed)
        if candidate is not None:
            return candidate
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        pass

    # Strategy B (fallback, reached when A yields nothing valid): the v920
    # shape leaves a leading, unmatched `</think>` in the remainder (its
    # `<think>` opener never precedes the JSON), so Strategy A's
    # json.loads fails on the extra trailing text. Regex-scan the ORIGINAL
    # raw for flat (non-nested-brace) JSON-object substrings that mention
    # both "message" and "url", and take the FIRST one that parses to a
    # valid candidate -- this recovers the first, correct pick even though
    # the same JSON is repeated later in the reply.
    for match in re.finditer(r"\{[^{}]*\}", raw):
        text = match.group(0)
        if '"message"' not in text or '"url"' not in text:
            continue
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            continue
        candidate = _candidate_from_parsed(parsed)
        if candidate is not None:
            return candidate

    return None


async def synthesize_post(dev_id: str, query: str, results: list[dict], server) -> dict | None:
    """Pick the best result from `results` and synthesize a short curated
    post via `server.invoke`.

    `query` and `results` (untrusted, attacker-influenceable web content)
    are placed in the user turn ONLY -- never concatenated into the system
    prompt (T-lg5-01).

    Returns:
        {"message": str, "url": str} when the model picks a result and
        returns parseable, non-empty JSON. Returns None (fail-safe -- post
        nothing) when `results` is empty, or on any parse/type failure /
        missing field in the model's reply. Never raises.

    Reasoning + guided decoding (quick task 260731-w6s, default OFF): when
    `_reasoning_enabled()` (TWIN_RESEARCH_REASONING) is truthy, this calls
    server.invoke with `enable_thinking=True` and `extra_body` carrying the
    verified `_RESEARCH_GUIDED_REGEX` (forcing close-think then exactly one
    flat JSON object) plus an env-tunable guided_decoding_backend (default
    xgrammar). Both branches still finish through `_parse_research_output`
    -- guided decoding guarantees the tail JSON when active, but the raw
    reply still carries the think prefix, and the tolerant parser stays the
    safety net if guided decoding is ever unavailable/misbehaves.
    """
    if not results:
        return None

    user_msg = f"Query: {query}\nCandidate results:\n{_format_results(results)}"
    system_msg = {"role": "system", "content": _RESEARCH_SYSTEM_PROMPT}
    turns = [system_msg, {"role": "user", "content": user_msg}]

    if _reasoning_enabled():
        raw = await server.invoke(
            dev_id,
            turns,
            enable_thinking=True,
            max_new_tokens=int(os.environ.get("TWIN_RESEARCH_MAX_TOKENS", "640")),
            extra_body={
                "guided_regex": _RESEARCH_GUIDED_REGEX,
                "guided_decoding_backend": os.environ.get("TWIN_GUIDED_BACKEND", "xgrammar"),
            },
        )
    else:
        raw = await server.invoke(dev_id, turns)

    return _parse_research_output(raw)
