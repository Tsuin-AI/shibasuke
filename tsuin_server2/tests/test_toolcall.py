"""Tool-call parsing, ported standalone (quick task 260824-tlv).

Every fixture is a REAL string a model produced during quick tasks 260823-9np
and -m7z, copied from the trace. An invented fixture only proves the regex
matches itself.
"""

from __future__ import annotations

import json

import pytest

from twin import toolcall


# --- strict: the <tool_call> XML the template actually asks for -----------


def test_strict_parses_the_shape_the_template_asks_for():
    raw = '<tool_call>\n{"name": "read_file", "arguments": {"file_path": "README.md"}}\n</tool_call>'
    calls, content, blocks, malformed, unknown = toolcall.parse_tool_calls(
        raw, known_names={"read_file"})
    assert blocks == 1 and malformed is False and unknown == 0
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"file_path": "README.md"}
    assert content == ""


def test_strict_rejects_a_tool_the_request_never_offered():
    """Defect C. Dispatching this would run something nobody authorised."""
    raw = '<tool_call>{"name": "bash", "arguments": {"cmd": "rm -rf /"}}</tool_call>'
    calls, content, blocks, _, unknown = toolcall.parse_tool_calls(raw, known_names={"read_file"})
    assert calls == [] and unknown == 1
    assert "bash" in content, "an unofferable call must stay visible as content"


def test_a_plain_answer_is_not_a_tool_call():
    calls, content, blocks, malformed, _ = toolcall.parse_tool_calls(
        "Sure, here's the answer.", known_names={"read_file"})
    assert calls == [] and blocks == 0 and malformed is False
    assert content == "Sure, here's the answer."


# --- lenient: everything the model actually emits instead -----------------


def test_lenient_recovers_the_python_repr_shape():
    """SMOKE.md Run 3: right tool, right arguments, wrong envelope -- single
    quotes and None instead of null, no XML tags. A formatting miss, not a
    decision miss."""
    raw = "{'name':'read_file', 'arguments': {'file_path': './README.md', 'offset': None}}"
    calls, _, count, unknown = toolcall.recover_tool_calls(raw, known_names={"read_file"})
    assert count == 1 and unknown == 0
    assert calls[0]["function"]["name"] == "read_file"


def test_lenient_recovers_mistrals_native_syntax():
    """Runs 13-14: Mistral-v0.3 emits this, not <tool_call> XML -- so it scores
    LENIENT by construction, which is a finding rather than a defect."""
    raw = '[TOOL_CALLS][{"name": "read_file", "arguments": {"file_path": "README.md"}}]'
    calls, content, count, _ = toolcall.recover_tool_calls(raw, known_names={"read_file"})
    assert count == 1 and content == ""
    # and strict must still see nothing here
    assert toolcall.parse_tool_calls(raw, known_names={"read_file"})[2] == 0


def test_lenient_recovers_every_call_in_a_mistral_array():
    raw = ('[TOOL_CALLS][{"name": "read_file", "arguments": {"file_path": "a"}}, '
           '{"name": "grep", "arguments": {"pattern": "b"}}]')
    calls, content, count, _ = toolcall.recover_tool_calls(
        raw, known_names={"read_file", "grep"})
    assert [c["function"]["name"] for c in calls] == ["read_file", "grep"]
    assert count == 2 and content == ""


def test_a_nameless_object_is_NOT_recovered():
    """SMOKE.md Run 3's run 10. Inferring the name from the schema list works
    only while exactly one schema is in play, and invents a decision the model
    did not make in every other case."""
    raw = "{'arguments': {'file_path': '/Users/x/.vibe/README.md', 'offset': 1}}"
    calls, _, count, unknown = toolcall.recover_tool_calls(raw, known_names={"read_file"})
    assert calls == [] and count == 0 and unknown == 0


def test_lenient_applies_defect_C_too():
    raw = '[TOOL_CALLS][{"name": "bash", "arguments": {"cmd": "rm -rf /"}}]'
    calls, content, count, unknown = toolcall.recover_tool_calls(raw, known_names={"read_file"})
    assert calls == [] and count == 0 and unknown == 1
    assert "[TOOL_CALLS]" in content and "bash" in content


def test_a_bare_marker_with_no_call_is_left_intact():
    """Runs 13-14's headline failure: the marker is reached for, the payload
    is prose. Nothing to recover -- and the marker must stay visible so that
    state is distinguishable from 'said nothing'."""
    raw = "[TOOL_CALLS] The first line of README.md is: # Neutral Repo"
    calls, content, count, _ = toolcall.recover_tool_calls(raw, known_names={"read_file"})
    assert calls == [] and count == 0
    assert content == raw


def test_duplicate_identical_calls_collapse():
    """The observed repeats are the model restating one intent, not asking for
    the same tool twice."""
    one = '{"name": "read_file", "arguments": {"file_path": "a"}}'
    calls, _, count, _ = toolcall.recover_tool_calls(one + "\n" + one, known_names={"read_file"})
    assert count == 1


# --- reasoning ------------------------------------------------------------


def test_strip_reasoning_removes_closed_think_blocks():
    assert toolcall.strip_reasoning("<think>hmm</think>answer").strip() == "answer"


# --- the module must stay importable by a reward function -----------------


def test_no_web_framework_import():
    """A reward runs inside the training subprocess; importing a FastAPI
    router there would drag the whole server in."""
    source = open(toolcall.__file__).read()
    for banned in ("fastapi", "pydantic", "APIRouter", "starlette"):
        assert banned not in source, f"{banned} leaked into the standalone parser"


# --- serving-path envelope recovery (quick task 260824-tlv) -------------------
# These three strings are VERBATIM completions from the 64-task tool-call eval
# (eval-64-dus-graft.json). Each carries the right tool and the right arguments
# and was dropped by the serving path in main.py, which required literal
# <tool_call> tags followed by json.loads. They are pinned here so the fix
# cannot silently regress.

_OFFERED = {"read_file", "list_dir"}


def test_recovers_bare_call_with_no_wrapper():
    """nat-01: a perfect call, no <tool_call> tags at all."""
    raw = ('<think>First line of README.md:\n"Welcome to the repository!"\n</think>\n\n'
           '</think>\n\n{"name": "read_file", "arguments": {"file_path": "README.md"}}')
    calls, _, count, _ = toolcall.recover_tool_calls(raw, known_names=_OFFERED)
    assert count == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"file_path": "README.md"}


def test_recovers_call_whose_wrapper_holds_literal_backslash_n():
    """nat-09: tags present, but the newlines are literal backslash-n, so the
    tagged path's json.loads raises on "\\n{...}\\n" rather than returning None."""
    raw = r'<tool_call>\n{"name": "list_dir", "arguments": {"path": "/config"}}\n</tool_call>'
    inner = toolcall.parse_tool_calls(raw, known_names=_OFFERED)[0]
    assert not inner, "precondition: the strict parser must NOT accept this"
    calls, _, count, _ = toolcall.recover_tool_calls(raw, known_names=_OFFERED)
    assert count == 1
    assert calls[0]["function"]["name"] == "list_dir"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/config"}


def test_recovery_still_refuses_an_unoffered_tool():
    """Defect C survives recovery: a wrong DECISION must not be rescued by a
    lenient parser just because its FORMAT happens to be clean."""
    raw = '{"name": "delete_repo", "arguments": {"name": "demo-repo"}}'
    calls, _, count, unknown = toolcall.recover_tool_calls(raw, known_names=_OFFERED)
    assert calls == [] and count == 0 and unknown == 1


# --- the serving decision itself --------------------------------------------
# resolve_tool_call is what main.py's /complete loop actually calls, so these
# exercise the shipped path rather than a copy of its logic.


def test_resolve_prefers_the_tagged_call_unchanged():
    """A well-formed tagged call must take the identical route it always did --
    recovery is a fallback, not a replacement."""
    tagged = '{"name": "read_file", "arguments": {"file_path": "a.py"}}'
    call, key = toolcall.resolve_tool_call("irrelevant completion", tagged, _OFFERED)
    assert call == {"name": "read_file", "arguments": {"file_path": "a.py"}}
    assert key == tagged, "the de-dupe key must not be rewritten on the tagged path"


def test_resolve_recovers_when_the_tagged_path_found_nothing():
    """nat-01 verbatim: no wrapper at all, so extract_code_from_text returns None."""
    raw = '{"name": "read_file", "arguments": {"file_path": "README.md"}}'
    call, key = toolcall.resolve_tool_call(raw, None, _OFFERED)
    assert call == {"name": "read_file", "arguments": {"file_path": "README.md"}}
    assert key, "a recovered call still needs a de-dupe key or the loop re-fires it"


def test_resolve_recovers_when_the_tagged_payload_raises():
    """nat-09 verbatim: the tagged path yields "\\n{...}\\n", whose json.loads
    raises. Before the fix that exception escaped /complete."""
    inner = r'\n{"name": "list_dir", "arguments": {"path": "/config"}}\n'
    raw = f"<tool_call>{inner}</tool_call>"
    call, _ = toolcall.resolve_tool_call(raw, inner, _OFFERED)
    assert call == {"name": "list_dir", "arguments": {"path": "/config"}}


def test_resolve_refuses_an_unoffered_tool():
    raw = '{"name": "delete_repo", "arguments": {"name": "demo-repo"}}'
    call, key = toolcall.resolve_tool_call(raw, None, _OFFERED)
    assert call is None and key is None


def test_resolve_returns_none_when_there_is_no_call_at_all():
    call, key = toolcall.resolve_tool_call("Sure -- the README says hello.", None, _OFFERED)
    assert call is None and key is None


# --- the Strands toolUse bridge ---------------------------------------------


def test_tool_use_block_is_built_from_a_recovered_call():
    raw = '{"name": "read_file", "arguments": {"file_path": "README.md"}}'
    block = toolcall.tool_use_from_completion(raw, _OFFERED)
    assert block["name"] == "read_file"
    assert block["toolUseId"].startswith("tooluse_")
    # Strands accumulates `input` as a STRING and json.loads it at block stop,
    # falling back to {} without raising -- so it must already be valid JSON.
    assert json.loads(block["input"]) == {"file_path": "README.md"}


def test_tool_use_block_is_none_when_there_is_no_call():
    assert toolcall.tool_use_from_completion("Just prose, no call.", _OFFERED) is None


def test_tool_use_block_refuses_an_unoffered_tool():
    raw = '{"name": "rm_rf", "arguments": {"path": "/"}}'
    assert toolcall.tool_use_from_completion(raw, _OFFERED) is None


def test_tool_use_input_is_json_even_when_arguments_arrive_as_a_string():
    raw = '{"name": "list_dir", "arguments": "{\\"path\\": \\"/config\\"}"}'
    block = toolcall.tool_use_from_completion(raw, _OFFERED)
    assert block is not None
    assert json.loads(block["input"]) == {"path": "/config"}
