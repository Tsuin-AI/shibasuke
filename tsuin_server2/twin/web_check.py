"""Generic web-check engine for Phase-4 scheduled jobs (CRON-04).

Hybrid engine (04-CONTEXT.md "Web-check engine"): a small adapter registry
keyed by `action["intent"]`, preferring a direct HTTP/API adapter when one
exists for the target (weather via Open-Meteo, no key). Unknown intents
route to `browser_fallback`, a lazy selenium/helium fallback that runs off
the event loop and refuses SSRF-risky targets before ever navigating.

Trust boundaries (see the plan's <threat_model>):
- `action["location"]` is only ever a `name=` query PARAMETER value against
  Open-Meteo's own fixed hosts -- never interpolated into a URL host/path
  (T-04-02-02).
- `action["target"]`/`action["query"]` (browser fallback) are validated by
  `_is_blocked_target` -- non-http(s) schemes and any loopback/private/
  link-local/metadata host are refused before navigation (T-04-02-01, the
  NEW control this phase adds).

Base-serving-path discipline (Pitfall 7): this module has NO top-level
`import helium`/`import selenium` -- those are deferred inside
`_run_browser_check`, only reached when the browser fallback is actually
exercised, so a developer who never installs
`deploy/requirements-webdriver.txt` never pays the import cost and never
breaks the base serving path.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Awaitable, Callable
from urllib.parse import urlparse

import httpx

# ---------------------------------------------------------------------------
# Adapter registry (RESEARCH Pattern 4)
# ---------------------------------------------------------------------------

_ADAPTERS: dict[str, Callable[[dict], Awaitable[dict]]] = {}


def register_adapter(key: str):
    """Decorator: register an async adapter function under `key` (the
    job's `action["intent"]` value it handles)."""

    def _decorator(fn: Callable[[dict], Awaitable[dict]]) -> Callable[[dict], Awaitable[dict]]:
        _ADAPTERS[key] = fn
        return fn

    return _decorator


async def run_web_check(job: dict) -> dict:
    """Dispatch `job["action"]` to the registered adapter matching its
    `intent`, falling back to the guarded browser fallback for any
    unmatched/no-adapter intent."""
    action = (job or {}).get("action") or {}
    adapter = _ADAPTERS.get(action.get("intent"))
    if adapter is not None:
        return await adapter(action)
    return await browser_fallback(action)


# ---------------------------------------------------------------------------
# Task 1: Open-Meteo weather adapter (httpx, no key)
# ---------------------------------------------------------------------------

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_HTTP_TIMEOUT_S = 10.0


def _new_async_client(timeout: float | None = None) -> httpx.AsyncClient:
    """Factory seam: tests monkeypatch this to route requests through an
    httpx.MockTransport instead of the real network."""
    return httpx.AsyncClient(timeout=timeout if timeout is not None else _HTTP_TIMEOUT_S)


async def _request_with_retry(
    client: httpx.AsyncClient, method: str, url: str, **kwargs
) -> httpx.Response:
    """Bounded 2-attempt HTTP idiom (RESEARCH "Don't Hand-Roll", mirroring
    capture/vllm_engine.py's generate_text): one retry on
    httpx.TransportError or a 5xx response; a 4xx (client error) is never
    retried -- it raises immediately via resp.raise_for_status()."""
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = await client.request(method, url, **kwargs)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt == 0:
                continue
            raise
        if resp.status_code >= 500:
            if attempt == 0:
                continue
            resp.raise_for_status()
        resp.raise_for_status()
        return resp
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("unreachable: _request_with_retry exhausted attempts without returning")


async def geocode(place_name: str) -> dict:
    """Resolve a place name to {lat, lon, name} via Open-Meteo's geocoding
    endpoint. `place_name` is only ever sent as the `name=` query parameter
    value to Open-Meteo's own fixed host -- never interpolated into the URL
    (T-04-02-02).

    Raises:
        ValueError: no geocoding match was found for `place_name`.
    """
    async with _new_async_client() as client:
        resp = await _request_with_retry(
            client, "GET", _GEOCODE_URL, params={"name": place_name, "count": 1}
        )
    results = resp.json().get("results") or []
    if not results:
        raise ValueError(f"no geocoding match for {place_name!r}")
    top = results[0]
    return {"lat": top["latitude"], "lon": top["longitude"], "name": top.get("name", place_name)}


async def fetch_forecast(lat: float, lon: float, tz: str = "auto") -> dict:
    """Fetch hourly precipitation_probability from Open-Meteo's forecast
    endpoint, returning a {iso_time: probability_pct} map."""
    async with _new_async_client() as client:
        resp = await _request_with_retry(
            client,
            "GET",
            _FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation_probability",
                "timezone": tz,
                "forecast_days": 1,
            },
        )
    data = resp.json()
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    probs = hourly.get("precipitation_probability") or []
    return dict(zip(times, probs))


@register_adapter("weather")
async def weather_adapter(action: dict) -> dict:
    """action = {"intent": "weather", "location": "<place name>"}. Geocodes
    action["location"], fetches hourly precipitation_probability, and
    returns a structured result. A geocoding miss surfaces as a clear
    failure result, never an unhandled exception."""
    location = (action or {}).get("location")
    if not location:
        return {
            "kind": "error",
            "summary": "weather adapter requires action.location",
            "data": {},
            "source": "Open-Meteo forecast",
        }
    try:
        coords = await geocode(location)
    except ValueError as exc:
        return {"kind": "error", "summary": str(exc), "data": {}, "source": "Open-Meteo geocoding"}

    hourly_map = await fetch_forecast(coords["lat"], coords["lon"])
    place = coords.get("name") or location
    max_prob = None
    if hourly_map:
        max_prob = max(hourly_map.values())
        summary = f"Rain forecast is {max_prob}%"
    else:
        summary = f"No forecast data returned for {place}"
    return {
        "kind": "structured",
        "summary": summary,
        "data": hourly_map,
        "source": "Open-Meteo forecast",
        "max_prob": max_prob,
    }


# ---------------------------------------------------------------------------
# Task 2: lazy selenium/helium browser fallback + SSRF host guard
# ---------------------------------------------------------------------------

_MAX_SCRAPE_CHARS = 4000
_UNAVAILABLE_SUMMARY = "browser fallback unavailable — install deploy/requirements-webdriver.txt"


def _resolve_via_find_url(query: str) -> str:
    """Resolve a bare site name/search query to a URL via ddgs -- lazy
    import (mirrors training/rlvr_webdriver_waitlist.py's find_url).
    Returns "" on no result or any search failure (never raises)."""
    try:
        from ddgs import DDGS

        results = DDGS().text(query, max_results=5)
        if not results:
            return ""
        return results[0].get("href", "") or ""
    except Exception:
        return ""


def _resolve_host_ip(host: str) -> str | None:
    """Best-effort DNS resolution for the SSRF guard. Returns None (never
    raises) if the host cannot be resolved -- callers fail OPEN on the
    guard itself in that case (an unresolvable host will simply fail to
    navigate), and fail CLOSED only on a resolvable private/loopback/
    link-local/metadata address."""
    try:
        return socket.gethostbyname(host)
    except Exception:
        return None


def _is_blocked_target(url: str) -> tuple[bool, str]:
    """SSRF guard (T-04-02-01, the NEW control this phase adds): refuse
    non-http(s) schemes and any loopback/private/link-local/metadata host
    BEFORE navigation. The webdriver harness's existing host_matches_domain
    only validates a target matches an EXPECTED domain -- it does not
    generally block private-network targets, hence this separate guard."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return True, f"unsupported scheme {parsed.scheme!r} (only http/https allowed)"

    host = (parsed.hostname or "").lower()
    if not host:
        return True, "target URL has no host"
    if host == "localhost":
        return True, "loopback host 'localhost' blocked"

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        resolved = _resolve_host_ip(host)
        if resolved is None:
            return False, ""
        try:
            ip_obj = ipaddress.ip_address(resolved)
        except ValueError:
            return False, ""

    if ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_link_local or ip_obj.is_reserved:
        return True, (
            f"host {host!r} resolves to {ip_obj} "
            "(loopback/private/link-local/metadata address)"
        )
    return False, ""


def _run_browser_check(target: str) -> dict:
    """Blocking selenium/helium navigate + text-scrape. HEAVY: lazy
    `import helium` -- NOT exercised unless
    `deploy/requirements-webdriver.txt` is installed and this helper is
    actually dispatched (always via loop.run_in_executor, never on the
    event loop directly). Fill-only/never-submit discipline, mirroring
    training/rlvr_webdriver_waitlist.py: navigate + read only, no
    click/submit tool exists here at all."""
    import helium

    helium.start_chrome(headless=True)
    try:
        helium.go_to(target)
        driver = helium.get_driver()
        page_text = (getattr(driver, "page_source", "") or "")[:_MAX_SCRAPE_CHARS]
    finally:
        helium.kill_browser()
    return {
        "kind": "text",
        "summary": page_text[:500],
        "data": {"raw_text": page_text},
        "source": target,
    }


# ---------------------------------------------------------------------------
# Research-digest dual-mode search (quick-260731-lg5)
# ---------------------------------------------------------------------------

_RESEARCH_MAX_RESULTS = 5


def _map_ddgs_results(raw_results: list) -> list[dict]:
    """Map ddgs's own {title, href, body} result shape to this module's
    {title, url, snippet} contract."""
    mapped = []
    for item in raw_results or []:
        mapped.append({
            "title": item.get("title", "") or "",
            "url": item.get("href", "") or "",
            "snippet": item.get("body", "") or "",
        })
    return mapped


def _ddgs_search(query: str) -> list[dict]:
    """Lazy `from ddgs import DDGS` + `.text(query)`, mirroring
    `_resolve_via_find_url`'s lazy-import + swallow-everything discipline.
    Returns [] on any exception or empty result -- never raises."""
    try:
        from ddgs import DDGS

        results = DDGS().text(query, max_results=_RESEARCH_MAX_RESULTS)
        if not results:
            return []
        return _map_ddgs_results(results)
    except Exception:
        return []


def research_search(query: str, mode: str = "ddgs") -> list[dict]:
    """Dual-mode research search (T-lg5-02): mode="ddgs" (default) maps
    ddgs's own top results; mode="browser" resolves the top ddgs result URL,
    refuses it via the SSRF guard, and scrapes it via `_run_browser_check`,
    degrading gracefully (falling back to the ddgs-mapped results, else [])
    when webdriver deps are absent (ModuleNotFoundError) or the target is
    blocked/scrape fails. Never raises."""
    if not query or not query.strip():
        return []

    ddgs_results = _ddgs_search(query)
    if mode != "browser":
        return ddgs_results

    if not ddgs_results:
        return []

    top_url = ddgs_results[0].get("url") or ""
    if not top_url:
        return ddgs_results

    blocked, _reason = _is_blocked_target(top_url)
    if blocked:
        return ddgs_results

    try:
        scraped = _run_browser_check(top_url)
    except ModuleNotFoundError:
        return ddgs_results
    except Exception:
        return ddgs_results

    summary = (scraped or {}).get("summary") or ""
    if not summary:
        return ddgs_results

    return [{
        "title": ddgs_results[0].get("title", ""),
        "url": top_url,
        "snippet": summary,
    }]


async def browser_fallback(action: dict) -> dict:
    """Adapter-of-last-resort for jobs with no registered intent adapter.

    Resolves `action["target"]` (an explicit URL) or `action["query"]` (a
    bare site name/search phrase, via `_resolve_via_find_url`/ddgs) to a
    target URL, refuses it via the SSRF guard if it fails, then runs the
    blocking browser check off the event loop via
    `loop.run_in_executor` (Pitfall 2) so it never blocks concurrent
    Discord bots or in-flight chat requests. Degrades to a clear
    "unavailable" result (never raises) when selenium/helium are not
    installed (Pitfall 7)."""
    action = action or {}
    target = action.get("target")
    if not target:
        query = action.get("query")
        if not query:
            return {
                "holds": False,
                "summary": "browser fallback requires action.target or action.query",
            }
        target = _resolve_via_find_url(query)
        if not target:
            return {"holds": False, "summary": f"could not resolve a URL for {query!r}"}

    blocked, reason = _is_blocked_target(target)
    if blocked:
        return {"holds": False, "summary": f"blocked target: {reason}", "kind": "blocked"}

    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, _run_browser_check, target)
    except ModuleNotFoundError:
        return {"holds": False, "summary": _UNAVAILABLE_SUMMARY}
