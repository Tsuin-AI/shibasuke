"""A single weather tool for the twin's chat Agent, wrapping the SAME
`twin.web_check.weather_adapter` the Phase-4 scheduler already uses in prod.

This exists to TEST whether SmolLM3-3B will dispatch a weather tool call when
one is offered in the headers (parallel to the memory tools). It is gated
behind `TWIN_WEATHER_TOOL=1` in `harness.build_agent` so the default chat path
is unchanged.

The adapter is async; a Strands @tool here is sync, and the serving request is
already inside an event loop -- so we run the coroutine in a throwaway thread
with its own loop (asyncio.run inside the live loop would raise).
"""
from __future__ import annotations

import asyncio
import concurrent.futures

from strands import tool


def _run_async(coro):
    """Run an async coroutine to completion from a sync context, even when an
    outer event loop is already running (new thread, fresh loop)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()


@tool
def get_weather(city: str) -> str:
    """Get the weather in a city.

    Args:
        city: The city to get the weather for.
    """
    # Description/arg wording kept as the HF model card's canonical get_weather
    # so the rendered <tools> entry matches SmolLM3's trained prior (the Returns:
    # docstring section was leaking into the tool description as schema noise).
    # It returns Open-Meteo's rain-forecast summary via weather_adapter below.
    # Param is named `city` to match SmolLM3's trained prior for get_weather
    # (the HF model card's canonical example uses `city`), so a schema-correct
    # AND prior-correct call dispatches cleanly. The adapter's own contract key
    # stays `location` -- we map city -> location here.
    from twin.web_check import weather_adapter

    try:
        result = _run_async(weather_adapter({"location": city})) or {}
    except Exception as exc:  # never raise into the Agent loop
        return f"Weather lookup failed: {type(exc).__name__}: {exc}"
    return result.get("summary") or "No forecast data available."


def make_weather_tools() -> list:
    """Return the weather tool(s) to append to the Agent's tool list."""
    return [get_weather]
