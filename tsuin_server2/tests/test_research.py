"""Tests for twin/research.py (quick-260731-lg5): twin-side synthesis of a
curated research-digest post from web-search results.

Uses a stub `server.invoke` returning canned JSON strings -- no real model
load, mirroring tests/test_schedule_intent.py's `_StubServer` convention.
"""

from __future__ import annotations

import asyncio
import json
import re

from twin import research


class _StubServer:
    """Stand-in for TwinAdapterServer -- returns canned replies in order,
    one per call to invoke(dev_id, messages)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []

    async def invoke(self, dev_id, messages):
        self.calls.append((dev_id, messages))
        return self.replies.pop(0)


_RESULTS = [
    {"title": "Great article", "url": "https://a.example.com", "snippet": "a great read on X"},
    {"title": "Meh article", "url": "https://b.example.com", "snippet": "an ok read on X"},
]

_VALID_JSON = json.dumps({"message": "This is a great read on X.", "url": "https://a.example.com"})


def test_synthesize_post_picks_and_formats_message_and_url():
    server = _StubServer([_VALID_JSON])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result == {"message": "This is a great read on X.", "url": "https://a.example.com"}
    assert len(server.calls) == 1


def test_synthesize_post_returns_none_on_empty_results_without_invoking_model():
    server = _StubServer([_VALID_JSON])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", [], server))

    assert result is None
    assert server.calls == []


def test_synthesize_post_returns_none_on_unparseable_output():
    server = _StubServer(["not json at all"])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result is None


def test_synthesize_post_returns_none_when_message_missing():
    bad = json.dumps({"url": "https://a.example.com"})
    server = _StubServer([bad])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result is None


def test_synthesize_post_returns_none_when_url_missing():
    bad = json.dumps({"message": "some message"})
    server = _StubServer([bad])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result is None


def test_synthesize_post_returns_none_when_parsed_output_is_not_a_dict():
    server = _StubServer([json.dumps(["not", "a", "dict"])])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result is None


def test_synthesize_post_strips_a_markdown_fence():
    fenced = "```json\n" + _VALID_JSON + "\n```"
    server = _StubServer([fenced])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result == {"message": "This is a great read on X.", "url": "https://a.example.com"}


def test_synthesize_post_confines_untrusted_query_and_results_to_user_turn():
    server = _StubServer([_VALID_JSON])

    asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    system_msg, user_msg = server.calls[0][1]
    assert system_msg["role"] == "system"
    assert user_msg["role"] == "user"
    assert "topic X" in user_msg["content"]
    assert "Great article" in user_msg["content"]
    assert "https://a.example.com" in user_msg["content"]
    # untrusted content boundary: never concatenated into the system prompt.
    assert "topic X" not in system_msg["content"]
    assert "Great article" not in system_msg["content"]


# --- _parse_research_output direct unit tests (quick-260731-s78) ----------


def test_parse_research_output_clean_json():
    raw = json.dumps({"message": "m", "url": "https://a.example.com"})

    assert research._parse_research_output(raw) == {"message": "m", "url": "https://a.example.com"}


def test_parse_research_output_think_before_close():
    raw = "<think>reasoning here</think>" + json.dumps(
        {"message": "m", "url": "https://a.example.com"}
    )

    assert research._parse_research_output(raw) == {"message": "m", "url": "https://a.example.com"}


def test_parse_research_output_v920_json_before_close_regression():
    """v920 emits the JSON BEFORE </think> and repeats it -- the parser
    must return the FIRST valid pick, not the second (regression fixed by
    quick-260731-s78)."""
    first = {"message": "first pick", "url": "https://a.example.com"}
    second = {"message": "second pick", "url": "https://b.example.com"}
    raw = json.dumps(first) + "\n\n</think>\n<think>\n" + json.dumps(second)

    result = research._parse_research_output(raw)

    assert result == {"message": "first pick", "url": "https://a.example.com"}
    assert result["message"] != second["message"]
    assert result["url"] != second["url"]


def test_parse_research_output_fenced_json():
    raw = "```json\n" + json.dumps({"message": "m", "url": "https://a.example.com"}) + "\n```"

    assert research._parse_research_output(raw) == {"message": "m", "url": "https://a.example.com"}


def test_parse_research_output_missing_message_returns_none():
    raw = json.dumps({"url": "https://a.example.com"})

    assert research._parse_research_output(raw) is None


def test_parse_research_output_missing_url_returns_none():
    raw = json.dumps({"message": "some message"})

    assert research._parse_research_output(raw) is None


def test_parse_research_output_pure_prose_returns_none():
    assert research._parse_research_output("just some prose, no json here") is None


def test_parse_research_output_empty_string_returns_none():
    assert research._parse_research_output("") is None


def test_parse_research_output_truncates_long_message():
    long_message = "x" * (research._MESSAGE_MAX_CHARS + 50)
    raw = json.dumps({"message": long_message, "url": "https://a.example.com"})

    result = research._parse_research_output(raw)

    assert result is not None
    assert len(result["message"]) == research._MESSAGE_MAX_CHARS


# --- synthesize_post integration tests for <think>-wrapped replies -------


def test_synthesize_post_handles_think_after_close():
    raw = "<think>reasoning here</think>" + _VALID_JSON
    server = _StubServer([raw])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result == {"message": "This is a great read on X.", "url": "https://a.example.com"}


def test_synthesize_post_recovers_v920_json_before_close_regression():
    second = json.dumps({"message": "second pick", "url": "https://b.example.com"})
    raw = _VALID_JSON + "\n\n</think>\n<think>\n" + second
    server = _StubServer([raw])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result == {"message": "This is a great read on X.", "url": "https://a.example.com"}


def test_synthesize_post_returns_none_on_pure_prose():
    server = _StubServer(["just rambling prose, no json anywhere"])

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert result is None


# --- _RESEARCH_GUIDED_REGEX (quick task 260731-w6s) -----------------------


def test_research_guided_regex_compiles_and_matches_valid_close_think_json():
    compiled = re.compile(research._RESEARCH_GUIDED_REGEX)

    assert compiled.search(
        'reasoning</think>\n{"message": "hi", "url": "http://x"}'
    )


def test_research_guided_regex_does_not_match_pure_prose():
    compiled = re.compile(research._RESEARCH_GUIDED_REGEX)

    assert not compiled.search("just prose no json")


def test_research_guided_regex_does_not_match_url_only_inside_message():
    compiled = re.compile(research._RESEARCH_GUIDED_REGEX)

    assert not compiled.search(
        'reason</think>\n{"message":"see http://u in text"}'
    )


# --- reasoning+guided-decoding opt-in path (quick task 260731-w6s) --------


class _KwargCapturingStubServer:
    """Distinct from _StubServer above (which has no **kwargs) -- records
    every kwarg invoke() receives so the reasoning-path forwarding
    assertions below can inspect them, mirroring test_adapter_server.py's
    `_patch_generate_capture_kwargs` recorder convention."""

    def __init__(self, reply: str):
        self.reply = reply
        self.recorded_kwargs: dict = {}
        self.calls: list[tuple[str, list[dict]]] = []

    async def invoke(self, dev_id, messages, **kwargs):
        self.calls.append((dev_id, messages))
        self.recorded_kwargs = kwargs
        return self.reply


def test_synthesize_post_reasoning_off_calls_invoke_with_no_new_kwargs(monkeypatch):
    monkeypatch.delenv("TWIN_RESEARCH_REASONING", raising=False)
    server = _KwargCapturingStubServer(_VALID_JSON)

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert server.recorded_kwargs == {}
    assert result == {"message": "This is a great read on X.", "url": "https://a.example.com"}


def test_synthesize_post_reasoning_on_forwards_enable_thinking_and_guided_regex(monkeypatch):
    monkeypatch.setenv("TWIN_RESEARCH_REASONING", "1")
    raw = 'reason</think>\n{"message":"m","url":"http://u"}'
    server = _KwargCapturingStubServer(raw)

    result = asyncio.run(research.synthesize_post("demo-dev", "topic X", _RESULTS, server))

    assert server.recorded_kwargs["enable_thinking"] is True
    assert server.recorded_kwargs["extra_body"]["guided_regex"] == research._RESEARCH_GUIDED_REGEX
    assert result == {"message": "m", "url": "http://u"}
