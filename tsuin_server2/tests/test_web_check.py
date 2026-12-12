"""Tests for twin/web_check.py (CRON-04): adapter registry + Open-Meteo
weather adapter (Task 1) + lazy selenium/helium browser fallback with an
SSRF host guard (Task 2).

All network access is mocked via httpx.MockTransport (Task 1) or by
monkeypatching the module's own dispatch points (Task 2) -- zero live
network in the automated gate.
"""

from __future__ import annotations

import asyncio
import inspect

import httpx

import twin.web_check as web_check


def _client_factory(handler):
    """Build a replacement for web_check._new_async_client that routes all
    requests through an httpx.MockTransport -- no real network."""

    def _factory(timeout=None):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout)

    return _factory


def _weather_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "geocoding-api.open-meteo.com" in url:
        assert request.url.host == "geocoding-api.open-meteo.com"
        assert request.url.params.get("name") == "Tokyo"
        return httpx.Response(
            200,
            json={"results": [{"latitude": 35.6895, "longitude": 139.6917, "name": "Tokyo"}]},
        )
    if "api.open-meteo.com" in url:
        assert request.url.host == "api.open-meteo.com"
        return httpx.Response(
            200,
            json={
                "latitude": 35.6895,
                "longitude": 139.6917,
                "hourly": {
                    "time": ["2026-07-29T00:00", "2026-07-29T01:00"],
                    "precipitation_probability": [10, 80],
                },
            },
        )
    raise AssertionError(f"unexpected host called: {url}")


def _geocode_miss_handler(request: httpx.Request) -> httpx.Response:
    if "geocoding-api.open-meteo.com" in str(request.url):
        return httpx.Response(200, json={"results": []})
    raise AssertionError(f"forecast host should never be called on a geocoding miss: {request.url}")


async def _async_stub_result():
    return {"holds": False, "summary": "stub"}


# ---------------------------------------------------------------------------
# Task 1: adapter registry + Open-Meteo weather adapter
# ---------------------------------------------------------------------------


def test_weather_adapter_parses_mocked_forecast(monkeypatch):
    monkeypatch.setattr(web_check, "_new_async_client", _client_factory(_weather_handler))

    result = asyncio.run(web_check.weather_adapter({"intent": "weather", "location": "Tokyo"}))

    assert result["kind"] == "structured"
    assert result["source"] == "Open-Meteo forecast"
    assert result["data"] == {"2026-07-29T00:00": 10, "2026-07-29T01:00": 80}
    assert "80" in result["summary"]


def test_weather_adapter_exposes_numeric_max_prob(monkeypatch):
    monkeypatch.setattr(web_check, "_new_async_client", _client_factory(_weather_handler))

    result = asyncio.run(web_check.weather_adapter({"intent": "weather", "location": "Tokyo"}))

    assert result["max_prob"] == 80
    assert result["kind"] == "structured"
    assert result["data"] == {"2026-07-29T00:00": 10, "2026-07-29T01:00": 80}
    assert result["source"] == "Open-Meteo forecast"


def test_run_web_check_routes_weather_intent_to_open_meteo(monkeypatch):
    monkeypatch.setattr(web_check, "_new_async_client", _client_factory(_weather_handler))

    result = asyncio.run(
        web_check.run_web_check({"action": {"intent": "weather", "location": "Tokyo"}})
    )

    assert result["kind"] == "structured"
    assert result["data"]["2026-07-29T01:00"] == 80


def test_weather_adapter_geocode_miss_returns_clear_failure_not_exception(monkeypatch):
    monkeypatch.setattr(web_check, "_new_async_client", _client_factory(_geocode_miss_handler))

    result = asyncio.run(web_check.weather_adapter({"intent": "weather", "location": "Nowhereville"}))

    assert result["kind"] == "error"
    assert "Nowhereville" in result["summary"]


def test_weather_adapter_only_hits_open_meteo_fixed_hosts(monkeypatch):
    seen_hosts = []
    injected_location = "some; injected/host"

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if "geocoding-api.open-meteo.com" in str(request.url):
            assert request.url.params.get("name") == injected_location
            return httpx.Response(
                200, json={"results": [{"latitude": 1.0, "longitude": 2.0, "name": injected_location}]}
            )
        return httpx.Response(
            200,
            json={"hourly": {"time": ["2026-07-29T00:00"], "precipitation_probability": [5]}},
        )

    monkeypatch.setattr(web_check, "_new_async_client", _client_factory(handler))

    asyncio.run(web_check.weather_adapter({"intent": "weather", "location": injected_location}))

    assert seen_hosts == ["geocoding-api.open-meteo.com", "api.open-meteo.com"]


def test_run_web_check_falls_back_to_browser_for_unknown_intent(monkeypatch):
    calls = []

    def fake_browser_fallback(action):
        calls.append(action)
        return _async_stub_result()

    monkeypatch.setattr(web_check, "browser_fallback", fake_browser_fallback)

    result = asyncio.run(
        web_check.run_web_check({"action": {"intent": "unknown-site", "target": "https://example.com"}})
    )

    assert calls == [{"intent": "unknown-site", "target": "https://example.com"}]
    assert result == {"holds": False, "summary": "stub"}


# ---------------------------------------------------------------------------
# Task 2: lazy selenium/helium browser fallback + SSRF host guard
# ---------------------------------------------------------------------------


def test_browser_fallback_uses_explicit_target_and_run_in_executor(monkeypatch):
    calls = []

    def fake_run_browser_check(target):
        calls.append(target)
        return {"kind": "text", "summary": "ok", "data": {}, "source": target}

    monkeypatch.setattr(web_check, "_run_browser_check", fake_run_browser_check)

    result = asyncio.run(web_check.browser_fallback({"target": "https://example.com/page"}))

    assert calls == ["https://example.com/page"]
    assert result["source"] == "https://example.com/page"
    # Static shape assertion: the dispatch path really is wrapped in
    # loop.run_in_executor (Pitfall 2), not called directly on the event loop.
    assert "run_in_executor" in inspect.getsource(web_check.browser_fallback)


def test_browser_fallback_resolves_bare_query_via_find_url(monkeypatch):
    monkeypatch.setattr(web_check, "_resolve_via_find_url", lambda query: "https://found.example.com/")
    calls = []
    monkeypatch.setattr(
        web_check,
        "_run_browser_check",
        lambda target: calls.append(target) or {"kind": "text", "summary": "ok", "data": {}, "source": target},
    )

    result = asyncio.run(web_check.browser_fallback({"query": "some site name"}))

    assert calls == ["https://found.example.com/"]
    assert result["source"] == "https://found.example.com/"


def test_browser_fallback_find_url_miss_returns_error_without_navigating(monkeypatch):
    monkeypatch.setattr(web_check, "_resolve_via_find_url", lambda query: "")
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"query": "nonexistent site xyz"}))

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_blocks_loopback_host_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"target": "http://127.0.0.1:8080/admin"}))

    assert calls == []
    assert result["holds"] is False
    assert "block" in result["summary"].lower()


def test_browser_fallback_blocks_private_host_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"target": "http://10.0.0.5/internal"}))

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_blocks_link_local_metadata_host_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(
        web_check.browser_fallback({"target": "http://169.254.169.254/latest/meta-data/"})
    )

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_blocks_ipv6_loopback_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"target": "http://[::1]/"}))

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_blocks_localhost_hostname_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"target": "http://localhost:5000/"}))

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_blocks_non_http_scheme_without_navigating(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_run_browser_check", lambda target: calls.append(target))

    result = asyncio.run(web_check.browser_fallback({"target": "file:///etc/passwd"}))

    assert calls == []
    assert result["holds"] is False


def test_browser_fallback_degrades_gracefully_when_browser_deps_missing(monkeypatch):
    def fake_run_browser_check(target):
        raise ModuleNotFoundError("No module named 'helium'")

    monkeypatch.setattr(web_check, "_run_browser_check", fake_run_browser_check)

    result = asyncio.run(web_check.browser_fallback({"target": "https://example.com"}))

    assert result == {
        "holds": False,
        "summary": "browser fallback unavailable — install deploy/requirements-webdriver.txt",
    }


# ---------------------------------------------------------------------------
# research_search: dual-mode (ddgs default, browser degrade)
# ---------------------------------------------------------------------------


class _FakeDDGS:
    """Stand-in for ddgs.DDGS -- .text(query, max_results=...) returns a
    canned list of {title, href, body} dicts (ddgs's own result shape)."""

    def __init__(self, results=None, raise_on_text: bool = False):
        self._results = results if results is not None else []
        self._raise_on_text = raise_on_text

    def text(self, query, max_results=5):
        if self._raise_on_text:
            raise RuntimeError("ddgs network exploded")
        return self._results


def test_research_search_ddgs_mode_maps_canned_results(monkeypatch):
    monkeypatch.setattr(
        web_check,
        "_ddgs_search",
        lambda query: [
            {"title": "Result A", "url": "https://a.example.com", "snippet": "snippet a"},
        ],
    )

    results = web_check.research_search("rust async runtimes", mode="ddgs")

    assert results == [{"title": "Result A", "url": "https://a.example.com", "snippet": "snippet a"}]








def test_research_search_defaults_to_ddgs_mode(monkeypatch):
    calls = []
    monkeypatch.setattr(
        web_check,
        "_ddgs_search",
        lambda query: calls.append(query) or [{"title": "t", "url": "u", "snippet": "s"}],
    )

    results = web_check.research_search("rust async runtimes")

    assert calls == ["rust async runtimes"]
    assert results == [{"title": "t", "url": "u", "snippet": "s"}]


def test_research_search_empty_query_returns_empty_list_without_calling_ddgs(monkeypatch):
    calls = []
    monkeypatch.setattr(web_check, "_ddgs_search", lambda query: calls.append(query) or [])

    assert web_check.research_search("", mode="ddgs") == []
    assert web_check.research_search("   ", mode="ddgs") == []
    assert calls == []


def test_research_search_browser_mode_scrapes_top_result(monkeypatch):
    monkeypatch.setattr(
        web_check,
        "_ddgs_search",
        lambda query: [{"title": "Result A", "url": "https://a.example.com", "snippet": "snippet a"}],
    )
    monkeypatch.setattr(
        web_check,
        "_run_browser_check",
        lambda target: {"kind": "text", "summary": "scraped page summary", "data": {}, "source": target},
    )

    results = web_check.research_search("rust async runtimes", mode="browser")

    assert results == [{"title": "Result A", "url": "https://a.example.com", "snippet": "scraped page summary"}]


def test_research_search_browser_mode_degrades_to_ddgs_when_webdriver_deps_missing(monkeypatch):
    monkeypatch.setattr(
        web_check,
        "_ddgs_search",
        lambda query: [{"title": "Result A", "url": "https://a.example.com", "snippet": "snippet a"}],
    )

    def raising_run_browser_check(target):
        raise ModuleNotFoundError("No module named 'helium'")

    monkeypatch.setattr(web_check, "_run_browser_check", raising_run_browser_check)

    results = web_check.research_search("rust async runtimes", mode="browser")

    assert results == [{"title": "Result A", "url": "https://a.example.com", "snippet": "snippet a"}]


def test_research_search_browser_mode_refuses_blocked_target_and_falls_back(monkeypatch):
    calls = []
    monkeypatch.setattr(
        web_check,
        "_ddgs_search",
        lambda query: [{"title": "Local", "url": "http://127.0.0.1:8080/admin", "snippet": "s"}],
    )
    monkeypatch.setattr(
        web_check, "_run_browser_check", lambda target: calls.append(target)
    )

    results = web_check.research_search("some query", mode="browser")

    assert calls == []  # blocked target never navigated
    assert results == [{"title": "Local", "url": "http://127.0.0.1:8080/admin", "snippet": "s"}]


def test_research_search_browser_mode_returns_empty_list_when_no_ddgs_results(monkeypatch):
    monkeypatch.setattr(web_check, "_ddgs_search", lambda query: [])

    results = web_check.research_search("nonexistent query xyz", mode="browser")

    assert results == []


def test_web_check_module_has_no_top_level_browser_imports():
    # Only column-0 (unindented) lines count as top-level -- an import
    # nested inside a function body (the required lazy-import discipline,
    # Pitfall 7) must NOT trip this check.
    source = inspect.getsource(web_check)
    for line in source.splitlines():
        if line.startswith("import helium") or line.startswith("from helium"):
            raise AssertionError(f"top-level helium import found: {line!r}")
        if line.startswith("import selenium") or line.startswith("from selenium"):
            raise AssertionError(f"top-level selenium import found: {line!r}")
