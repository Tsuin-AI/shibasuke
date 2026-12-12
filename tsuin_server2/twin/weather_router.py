"""Deterministic weather router.

SmolLM3-3B will NOT emit a weather tool call under the twin's persona prompt
(measured: it refuses, or fabricates a tool failure, even when told explicitly).
So dispatch happens OUTSIDE the model: detect a weather question deterministically,
fetch the real forecast via the SAME `weather_adapter` the Phase-4 scheduler uses,
and hand the result back as a grounding string that `handle_question` injects as a
tool-role turn. The twin then PHRASES from real data instead of refusing.

English-only intent match for v1 (the served twin's non-English handling is a
separate concern); returns None (no grounding) on anything it can't confidently
route, so the default answer path is unchanged.
"""
from __future__ import annotations

import re

_WEATHER_RE = re.compile(
    r"\b(weather|forecast|rain|raining|snow|temperature|how\s+hot|how\s+cold)\b", re.I
)
# A place name following in/for/at: 1-3 capitalized words (e.g. "Kuala Lumpur").
_CITY_RE = re.compile(
    r"\b(?:in|for|at)\s+([A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,2})"
)


def extract_city(msg: str) -> str | None:
    m = _CITY_RE.search(msg or "")
    if not m:
        return None
    city = m.group(1).strip().rstrip("?.!,")
    return city or None


async def maybe_weather_grounding(msg: str) -> str | None:
    """Return a grounding string with the real forecast when `msg` is a weather
    question naming a place, else None. Never raises."""
    if not msg or not _WEATHER_RE.search(msg):
        return None
    city = extract_city(msg)
    if not city:
        return None
    try:
        from twin.web_check import weather_adapter

        result = await weather_adapter({"location": city}) or {}
    except Exception:
        return None
    summary = (result or {}).get("summary")
    if not summary:
        return None
    source = result.get("source") or "a weather service"
    # Directive, authoritative phrasing: a plain lookup line loses to the twin's
    # "I can't access real-time data" reflex ~half the time (measured). Framing it
    # as authoritative fact the twin MUST report makes it use the data reliably.
    return (
        f"CURRENT WEATHER for {city}, retrieved just now from {source}: {summary}. "
        f"This is live, authoritative data you DO have. Answer the user's weather "
        f"question directly with it; do NOT say you lack real-time weather data."
    )
