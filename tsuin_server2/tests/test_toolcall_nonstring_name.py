"""parse_tool_calls must survive a tool_call block whose "name" is not a string
(quick task 260903-0u7).

Found in the wild, not by inspection: sy4 arm 6 died at training step 15 with
TypeError("unhashable type: 'list'") from
    reward.py:733 -> reward.py:673 -> toolcall.py:75
        if known_names is not None and name not in known_names:
The model had emitted a block whose "name" was a JSON array. `name not in
known_names` hashes `name`, so an unhashable value raises -- outside the
try/except that exists precisely so "a malformed block must not raise". The run
lost 60 steps of GPU time and fell back to the DPO checkpoint.

A non-string name cannot name a tool, so the correct handling is the one the
function already has for junk: mark malformed and leave the text as content.
"""

from __future__ import annotations

import pytest

from twin.toolcall import parse_tool_calls


def _block(payload: str) -> str:
    return f"Sure.<tool_call>{payload}</tool_call>"


@pytest.mark.parametrize("bad_name", [
    '["read_file", "grep"]',   # the exact shape that crashed sy4 arm 6
    '{"a": 1}',
    '123',
    'null',
    'true',
])
def test_nonstring_name_is_malformed_not_a_crash(bad_name):
    raw = _block(f'{{"name": {bad_name}, "arguments": {{}}}}')
    calls, content, blocks, malformed, unknown = parse_tool_calls(
        raw, known_names={"read_file", "grep"})
    assert calls == []
    assert malformed is True
    assert blocks == 1


@pytest.mark.parametrize("bad_name", ['["read_file"]', '{"x": 1}', '7'])
def test_nonstring_name_also_safe_without_known_names(bad_name):
    """known_names=None skips the membership test, so this path never crashed --
    but it must still refuse to build a call with a non-string name."""
    raw = _block(f'{{"name": {bad_name}, "arguments": {{}}}}')
    calls, _content, _blocks, malformed, _unknown = parse_tool_calls(raw)
    assert calls == []
    assert malformed is True


def test_list_name_leaves_the_text_as_visible_content():
    raw = _block('{"name": ["read_file"], "arguments": {}}')
    _calls, content, _blocks, _malformed, _unknown = parse_tool_calls(
        raw, known_names={"read_file"})
    assert "Sure." in content


def test_a_real_call_still_parses_unchanged():
    """Regression guard: the fix must not narrow the happy path."""
    raw = _block('{"name": "read_file", "arguments": {"path": "a.py"}}')
    calls, _content, blocks, malformed, unknown = parse_tool_calls(
        raw, known_names={"read_file"})
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert malformed is False and unknown == 0 and blocks == 1


def test_unknown_string_name_still_counts_as_unknown_not_malformed():
    """The existing Defect-C behaviour must be preserved: a STRING name that
    was not offered is `unknown`, which is a different signal from malformed."""
    raw = _block('{"name": "S2", "arguments": {}}')
    calls, _content, _blocks, malformed, unknown = parse_tool_calls(
        raw, known_names={"read_file"})
    assert calls == [] and unknown == 1 and malformed is False
