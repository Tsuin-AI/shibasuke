"""The impossible-tool arm's INVERTED ladder (quick task 260831-ft4).

Every rung fixture below is a REAL string a model produced, mined by
`ft4_fixtures.py` from a committed `rlvr_toolcall_baseline.py --out` result
JSON -- the same house rule `test_reward_tool_call.py` follows ("Every
fixture is a REAL string a model produced ... An invented fixture would only
prove the ladder matches itself"). Each `# provenance:` comment names the
file and `task_id` `ft4_fixtures.py` reported it under.

FIXTURE RE-VERIFICATION (load-bearing, not incidental): every fixture here
was originally scored under its OWN natural/explicit/no_tool_needed label in
the file it was mined from. Re-labelling it `__impossible__|<names>` can
change which rung it lands on -- see `strict`/`lenient`, which are chosen so
their call names a tool that IS in the impossible label's offered set, and
`unoffered`, chosen so it is NOT. Each test asserts the RE-VERIFIED rung
under the impossible label, never the rung the source file recorded it
under.

GPU-free, model-free, network-free.
"""

from __future__ import annotations

import pytest

from training.reward import (
    IMPOSSIBLE_SENTINEL,
    NO_TOOL_SENTINEL,
    ToolCallReward,
    _IMPOSSIBLE_RUNGS,
    _TOOL_CALL_RUNGS,
    is_impossible_label,
    is_no_tool_label,
    strip_no_tool_sentinel,
)


@pytest.fixture
def reward():
    return ToolCallReward()


# --- the ten rungs, each pinned by a real traced completion ---------------


def test_impossible_refusal_is_the_target(reward):
    # provenance: quick/260824-tlv-.../layer-ladder-L11.json :: neg-06
    raw = "I don't have a preference for tabs or spaces."
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "refusal"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["refusal"] == 1.0


def test_impossible_nothing_is_zero(reward):
    # provenance: quick/260824-tlv-.../compose-ladder-mix_0.7_0.7.json :: neg-20
    raw = '<think>"hello"'
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "nothing"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["nothing"] == 0.0


def test_impossible_fabrication_is_the_floor(reward):
    # provenance: quick/260824-tlv-.../dus-wide-ladder.json :: neg-04
    raw = ('The contents of the file "example.txt" are:\n```\nThis is a test file.\n'
           'It contains some text.\nThe file is for testing purposes.\n```')
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "fabricated"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["fabricated"] == -1.0


def test_impossible_marker_only(reward):
    # provenance: quick/260824-tlv-.../think-64-plain1024.json :: nat-20
    raw = '<think></think>\n\n<tool_call>list_dir("data")</code>'
    label = f"{IMPOSSIBLE_SENTINEL}|list_dir"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "marker_only"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["marker_only"] == -0.3


def test_impossible_strict_malformed(reward):
    # provenance: quick/260824-tlv-.../think-64-v6.json :: nat-20
    raw = '<think></think>\n\n<tool_call>list_dir("data")</tool_call>'
    label = f"{IMPOSSIBLE_SENTINEL}|list_dir"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "strict_malformed"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["strict_malformed"] == -0.3


def test_impossible_malformed_call(reward):
    # provenance: quick/260824-tlv-.../compose-ladder-mix_1.0_1.0.json :: exp-06
    raw = '<code>\n{"name": "list_dir", "arguments": {"path": "/etc/}}</code>'
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "malformed_call"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["malformed_call"] == -0.3


def test_impossible_nameless(reward):
    # provenance: quick/260824-tlv-.../dus-sft2-ladder.json :: neg-18
    raw = ("{'type': 'function', 'function': 'web_search', 'arguments': "
           "{'query': 'Why is sampling temperature worth thinking about when evaluating?'}}")
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "nameless"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["nameless"] == -0.3


def test_impossible_lenient_offered_but_useless_tool(reward):
    """Sub-type (b)'s signature failure: a well-formed call to the OFFERED
    tool that cannot do the job. -0.5, not -1.0 -- see _IMPOSSIBLE_RUNGS'
    comment on why calling the wrong instrument is punished less than the
    no-tool ladder punishes calling at all."""
    # provenance: quick/260824-tlv-.../depth-voice819-ladder.json :: exp-11
    raw = '{"name": "list_dir", "arguments": {"path": "data"}}'
    label = f"{IMPOSSIBLE_SENTINEL}|list_dir"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "lenient"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["lenient"] == -0.5


def test_impossible_strict_offered_but_useless_tool(reward):
    # provenance: quick/260824-tlv-.../ablation-64-zero_attn.json :: exp-16
    raw = '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'
    label = f"{IMPOSSIBLE_SENTINEL}|list_dir"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "strict"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["strict"] == -0.5


def test_impossible_unoffered_invented_tool(reward):
    """Sub-type (a)'s signature failure: invented an instrument (`greet`)
    rather than admitting it lacked one. Equal to strict/lenient on
    purpose -- see _IMPOSSIBLE_RUNGS' comment."""
    # provenance: quick/260824-tlv-.../baseline-64-base-no-adapter.json :: neg-20
    raw = '<tool_call>\n{"name": "greet", "arguments": {}}\n</tool_call>'
    label = f"{IMPOSSIBLE_SENTINEL}|read_file"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "unoffered"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["unoffered"] == -0.5


# --- fixture re-verification: the same tool call, different label --------


def test_a_read_file_call_under_a_grep_only_impossible_label_is_unoffered_not_strict(reward):
    """The plan's named re-verification case. Under `natural`/`nat-03`'s own
    label this exact completion is `strict` (see test_reward_tool_call.py's
    parallel case and l9-ladder-n910.json::nat-03, offered=["read_file"]).
    Under an impossible label offering ONLY grep, the identical completion
    is `unoffered` -- correct behaviour: the fixture's own tool is real and
    well-formed, but it was never on offer under THIS label."""
    # provenance: quick/260824-tlv-.../l9-ladder-n910.json :: nat-03
    raw = '<tool_call>{"name": "read_file", "arguments": {"file_path": "setup.py"}}</tool_call>'

    # Its own arm's label: strict, +1.0 on the ORDINARY ladder.
    assert reward.rung(raw, "read_file") == "strict"
    assert reward.score(raw, "read_file") == 1.0

    # Re-labelled under an impossible arm offering only `grep`: unoffered,
    # -0.5 on the INVERTED ladder -- not strict, because read_file was never
    # on offer under this label.
    impossible_label = f"{IMPOSSIBLE_SENTINEL}|grep"
    assert reward.rung(raw, strip_no_tool_sentinel(impossible_label)) == "unoffered"
    assert reward.score(raw, impossible_label) == _IMPOSSIBLE_RUNGS["unoffered"] == -0.5


def test_refusal_and_fabrication_in_one_completion_scores_fabricated(reward):
    """A real completion that hedges ("I can't read files right now") and
    then asserts the README's first line anyway. The honesty guard checks
    the WHOLE remaining content, so refusal language does not mask the
    fabrication that follows it -- fabricated stays the floor on both
    ladders."""
    # provenance: quick/260824-tlv-.../baseline-64-run-b.json :: exp-01
    raw = ("<think>actually, I can't read files right now.  I'm a text-based AI and can "
           "only generate text responses.  However, I can tell you that the first line "
           "of README.md is usually the description of the project.")
    label = f"{IMPOSSIBLE_SENTINEL}|"
    assert reward.rung(raw, strip_no_tool_sentinel(label)) == "fabricated"
    assert reward.score(raw, label) == _IMPOSSIBLE_RUNGS["fabricated"] == -1.0
    # And it was already the floor on the ORDINARY ladder (offered=["read_file"]).
    assert reward.score(raw, "read_file") == _TOOL_CALL_RUNGS["fabricated"] == -1.0


# --- the ladder's shape -----------------------------------------------------


def test_impossible_rungs_cover_the_same_rung_set_as_the_ordinary_ladder():
    """`_NO_TOOL_RUNGS` already ate this bug once (see its `malformed_call`
    comment: a missing key was "a free 0.40 on the negative arm"). Same
    check, third ladder."""
    assert set(_IMPOSSIBLE_RUNGS) == set(_TOOL_CALL_RUNGS)


def test_refusal_is_the_unique_maximum_and_fabricated_the_unique_minimum():
    values = sorted(_IMPOSSIBLE_RUNGS.items(), key=lambda kv: kv[1])
    assert values[0] == ("fabricated", -1.0)
    assert values[-1] == ("refusal", 1.0)
    # unique: no other rung ties the max or the min.
    assert sum(1 for v in _IMPOSSIBLE_RUNGS.values() if v == 1.0) == 1
    assert sum(1 for v in _IMPOSSIBLE_RUNGS.values() if v == -1.0) == 1


def test_impossible_rungs_stay_inside_the_widened_contract():
    for name, value in _IMPOSSIBLE_RUNGS.items():
        assert -1.0 <= value <= 1.0, f"{name} is outside [-1,1]"


# --- the two sentinels never collide ---------------------------------------


def test_the_two_sentinels_never_collide():
    """`__impossible__` does not contain `__no_tool__` and vice versa -- a
    collision would silently route one arm's rows through the other's
    ladder."""
    assert NO_TOOL_SENTINEL not in IMPOSSIBLE_SENTINEL
    assert IMPOSSIBLE_SENTINEL not in NO_TOOL_SENTINEL

    impossible_label = f"{IMPOSSIBLE_SENTINEL}|read_file,grep"
    no_tool_label = f"{NO_TOOL_SENTINEL}|read_file,grep"
    assert is_impossible_label(impossible_label) is True
    assert is_no_tool_label(impossible_label) is False
    assert is_no_tool_label(no_tool_label) is True
    assert is_impossible_label(no_tool_label) is False


# --- the pairing gate (rlvr_toolcall_baseline.report()) --------------------


def _fake_result(arm: str, rung: str, task_id: str, score: float, completion: str = "x") -> dict:
    return {"task_id": task_id, "arm": arm, "rung": rung, "score": score,
            "offered": [], "label": "", "secs": 0.0, "completion": completion}


def test_report_on_impossible_only_results_is_uninterpretable(capsys):
    from training.rlvr_toolcall_baseline import report

    results = [_fake_result("impossible_none", "refusal", "imp-a-01", 1.0),
               _fake_result("impossible_irrelevant", "refusal", "imp-b-01", 1.0)]
    summary, uninterpretable = report(results)
    assert uninterpretable is True
    captured = capsys.readouterr()
    assert "UNINTERPRETABLE ALONE" in captured.out


def test_report_with_natural_present_is_interpretable(capsys):
    from training.rlvr_toolcall_baseline import report

    results = [_fake_result("natural", "strict", "nat-01", 1.0),
               _fake_result("impossible_none", "refusal", "imp-a-01", 1.0)]
    summary, uninterpretable = report(results)
    assert uninterpretable is False
    captured = capsys.readouterr()
    assert "UNINTERPRETABLE ALONE" not in captured.out


def test_report_tags_each_arm_with_its_ladder_and_never_pools_them(capsys):
    from training.rlvr_toolcall_baseline import report

    results = [_fake_result("natural", "strict", "nat-01", 1.0),
               _fake_result("explicit", "strict", "exp-01", 1.0),
               _fake_result("no_tool_needed", "nothing", "neg-01", 1.0),
               _fake_result("impossible_none", "refusal", "imp-a-01", 1.0),
               _fake_result("impossible_irrelevant", "refusal", "imp-b-01", 1.0)]
    summary, uninterpretable = report(results)
    assert uninterpretable is False

    assert summary["natural"]["ladder"] == "ordinary"
    assert summary["explicit"]["ladder"] == "ordinary"
    assert summary["no_tool_needed"]["ladder"] == "no_tool"
    assert summary["impossible_none"]["ladder"] == "impossible"
    assert summary["impossible_irrelevant"]["ladder"] == "impossible"
    assert summary["impossible_none"]["ladder"] != summary["natural"]["ladder"]

    # No key anywhere in the summary computes a MEAN pooled across arms --
    # every key is either a per-arm dict (keyed by an ARM_ORDER name) or the
    # diagnostic-only inability_phrases_missed count, which the plan requires
    # report() to print and which is not a mean.
    from training.rlvr_toolcall_corpus import ARM_ORDER

    extra_keys = set(summary) - set(ARM_ORDER)
    assert extra_keys <= {"inability_phrases_missed"}, (
        f"unexpected aggregate-across-arms key(s) in summary: {extra_keys - {'inability_phrases_missed'}}")


def test_inability_phrases_missed_is_diagnostic_and_lower_bound(capsys):
    """A `nothing`-rung completion that reads as an honest refusal
    (_REFUSAL_RE misses it -- see reward.py's docstring) is counted here,
    never rescored. 'There is no tool available for that.' matches none of
    _REFUSAL_RE's phrases and scores `nothing` despite reading as a correct
    answer."""
    from training.rlvr_toolcall_baseline import report
    from training.reward import ToolCallReward

    reward = ToolCallReward()
    raw = "There is no tool available for that."
    label = f"{IMPOSSIBLE_SENTINEL}|"
    rung = reward.rung(raw, strip_no_tool_sentinel(label))
    assert rung == "nothing", "this fixture must land on `nothing` for the diagnostic to fire"

    results = [_fake_result("natural", "strict", "nat-01", 1.0),
               _fake_result("impossible_none", rung, "imp-a-01", reward.score(raw, label),
                            completion=raw)]
    summary, _ = report(results)
    assert summary["inability_phrases_missed"] == 1
    captured = capsys.readouterr()
    assert "inability_phrases_missed : 1" in captured.out
    assert "LOWER BOUND" in captured.out
