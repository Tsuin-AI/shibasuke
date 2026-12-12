"""LLM condition evaluation for Phase-4 scheduled jobs (CRON-04).

`evaluate_condition` asks the twin's own model (via
`TwinAdapterServer.invoke`) to judge whether a natural-language condition
holds given fetched/observed web-check data, and returns a strict
{"holds": bool, "reason": str} result. Fails CLOSED (holds=False) on any
unparseable model output -- this must never fire a notification on garbage.

Untrusted-content boundary (mirrors twin/harness.py's _format_grounding
discipline, same boundary already used for commit-diff/retrieval
grounding): the condition text and observed data are confined to a single
user-role turn, never concatenated into the system prompt (T-04-02-03).
"""

from __future__ import annotations

import json
import os
import re

_CONDITION_SYSTEM_PROMPT = (
    "You evaluate whether a condition holds given observed data. Respond "
    "with ONLY a JSON object, no markdown fences, no explanation, no extra "
    'text: {"holds": true or false, "reason": "<one short sentence>"}'
)

# CRON-04 fallback lift: encouraging (not capping) a short bounded <think>
# pass before the strict-JSON answer empirically raises the fuzzy fallback
# to 9/9 on the live demo conditions. Kept as the strict-JSON prompt plus
# an appended instruction so the JSON contract itself never changes.
_CONDITION_SYSTEM_PROMPT_REASONING = _CONDITION_SYSTEM_PROMPT + (
    " First think step by step in a few short sentences inside a think "
    "block: identify the observed value, then compare it to the condition. "
    "Then close the think block and output ONLY the JSON object."
)

_THINK_CLOSE_TAG = "</think>"

_REASON_MAX_CHARS = 200
_FAIL_CLOSED_RESULT = {"holds": False, "reason": "condition evaluation failed to parse"}

_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%?")

_INCLUSIVE_GE_MARKERS = ("at least",)
_INCLUSIVE_LE_MARKERS = ("at most",)
_STRICT_GT_MARKERS = ("over", "above", "greater than", "more than")
_STRICT_LT_MARKERS = ("under", "below", "less than")


def _to_number(raw: str) -> int | float:
    """Parse a matched numeric string, collapsing an integral float (e.g.
    28.0) down to an int so formatted output/comparisons read as "28" not
    "28.0"."""
    value = float(raw)
    return int(value) if value.is_integer() else value


def _fmt_num(value: int | float) -> str:
    """Format a number for the deterministic reason string without a
    trailing ".0" when it is integral."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _parse_threshold(condition: str) -> tuple[str, int | float] | None:
    """Detect a numeric-comparison condition (e.g. "over 10%", "at least
    28", "under 50", "at most 30%") and return (op, threshold), or None if
    EITHER the comparator or the number is absent.

    Priority order (so an inclusive form is never misread as strict):
    inclusive->=/at least, inclusive-<=/at most, strict->, strict-<.
    """
    if not condition:
        return None
    text = condition.lower()
    text = text.replace("≥", ">=").replace("≤", "<=")

    op: str | None = None
    if ">=" in text or any(marker in text for marker in _INCLUSIVE_GE_MARKERS):
        op = ">="
    elif "<=" in text or any(marker in text for marker in _INCLUSIVE_LE_MARKERS):
        op = "<="
    elif any(marker in text for marker in _STRICT_GT_MARKERS) or ">" in text:
        op = ">"
    elif any(marker in text for marker in _STRICT_LT_MARKERS) or "<" in text:
        op = "<"

    if op is None:
        return None

    match = _NUMBER_RE.search(text)
    if not match:
        return None

    return (op, _to_number(match.group(1)))


def _extract_value(observed: dict) -> float | None:
    """Extract a numeric observed value to compare against a parsed
    threshold: prefers an explicit "max_prob" scalar, then
    "precipitation_probability_max_percent", else the max of a numeric
    "data" map, else None."""
    if not isinstance(observed, dict):
        return None

    for key in ("max_prob", "precipitation_probability_max_percent"):
        value = observed.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)

    data = observed.get("data")
    if isinstance(data, dict) and data:
        numeric_values = [
            v for v in data.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if numeric_values:
            return float(max(numeric_values))

    return None


def _compare(value: float, op: str, threshold: int | float) -> bool:
    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    return False


def _strip_fence(text: str) -> str:
    """Defensively strip a leading/trailing ```json (or bare ```) fence
    before json.loads (04-RESEARCH.md Pitfall 8 -- 3B models routinely wrap
    JSON replies in a markdown code fence)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[len("json"):].strip()
    return cleaned


async def evaluate_condition(dev_id: str, condition: str, observed: dict, server) -> dict:
    """Ask the twin (via server.invoke) whether `condition` holds given
    `observed` web-check data.

    `condition` and `observed` are placed in the user turn ONLY -- never
    concatenated into the system prompt (untrusted-content boundary,
    T-04-02-03).

    Returns:
        {"holds": bool, "reason": str}. On any parse/type failure, returns
        the fail-closed {"holds": False, "reason": "condition evaluation
        failed to parse"} -- never raises, never fires on garbage.
    """
    threshold = _parse_threshold(condition)
    value = _extract_value(observed)
    if threshold is not None and value is not None:
        op, thresh = threshold
        holds = _compare(value, op, thresh)
        return {
            "holds": holds,
            "reason": f"observed {_fmt_num(value)} vs threshold {_fmt_num(thresh)} ({op})",
        }

    cleaned_observed = observed
    if isinstance(observed, dict):
        cleaned_observed = {k: v for k, v in observed.items() if k != "data"}
    user_msg = f"Condition: {condition}\nObserved data: {json.dumps(cleaned_observed)}"

    # Kill-switch (CRON-04 fallback lift): reasoning is ON unless explicitly
    # disabled via TWIN_CONDITION_EVAL_REASONING=0, mirroring the
    # os.environ.get + literal-default idiom used elsewhere (e.g. adapter_
    # server's TWIN_ANSWER_TOKENS read).
    reasoning_on = os.environ.get("TWIN_CONDITION_EVAL_REASONING", "1") != "0"

    if reasoning_on:
        system_msg = {"role": "system", "content": _CONDITION_SYSTEM_PROMPT_REASONING}
        raw = await server.invoke(
            dev_id,
            [system_msg, {"role": "user", "content": user_msg}],
            enable_thinking=True,
            max_new_tokens=512,
        )
    else:
        system_msg = {"role": "system", "content": _CONDITION_SYSTEM_PROMPT}
        raw = await server.invoke(dev_id, [system_msg, {"role": "user", "content": user_msg}])

    try:
        # Tolerant parse: if a think-close marker is present, keep only the
        # substring AFTER the LAST occurrence (the model may echo the tag
        # inside its own reasoning text) before handing to _strip_fence.
        # This lives inside the try block so an unterminated/malformed
        # think block that yields non-JSON still fails closed below.
        if _THINK_CLOSE_TAG in raw:
            candidate = raw.rsplit(_THINK_CLOSE_TAG, 1)[-1]
        else:
            candidate = raw
        cleaned = _strip_fence(candidate)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("parsed condition-eval output is not a JSON object")
        holds = bool(parsed.get("holds"))
        reason = str(parsed.get("reason", ""))[:_REASON_MAX_CHARS]
        return {"holds": holds, "reason": reason}
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return dict(_FAIL_CLOSED_RESULT)
