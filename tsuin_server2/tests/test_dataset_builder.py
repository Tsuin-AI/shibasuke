"""Tests for tsuin_server2/training/dataset_builder.py (TRN-03, D-03, D-07):
- split_heldout: temporal last-N held-out slice, never empties training set.
- build_sft_dataset / build_dpo_dataset / build_ppo_dataset: shapes built
  straight from CorpusStore.list_training_rows()-shaped rows, no self-sampling,
  no direct data/{dev_id} file access (D-15/D-16 -- builders take rows as an
  argument, they never touch storage themselves). build_sft_dataset emits
  `messages[0:2]` (the prompt) plus ONE real assistant turn carrying the
  developer's own text (`messages[3]`) -- the same target `build_dpo_dataset`
  calls `chosen` -- NOT the raw 4-turn conversation verbatim (see 260817-iv1:
  the raw-4-turn shape rendered to ZERO assistant turns once the `twin` role
  hit a chat template with no branch for it).

Synthetic rows are built via capture.chatml.build_training_row (the same
row-construction function the real corpus uses) so the DPO/PPO field mapping
is exercised against the real messages[] shape, not a hand-rolled fixture
that could silently drift from the real schema.
"""

from __future__ import annotations

import copy
import os
import re

import pytest
from jinja2 import Template

from capture.chatml import build_training_row
from training import dataset_builder as DB


def _row(commit_sha: str, hypothesis: str, feedback: str) -> dict:
    return build_training_row(
        dev_id="demo-dev",
        dev_name="Alex",
        repo="demo-repo",
        commit_sha=commit_sha,
        diff_or_summary=f"diff for {commit_sha}",
        twin_think=f"reasoning about {commit_sha}",
        twin_hypothesis=hypothesis,
        developer_feedback=feedback,
        structured_fields=None,
        diff_depth="truncated",
    )


@pytest.fixture
def rows():
    return [
        _row("sha1", "hyp1", "feedback1"),
        _row("sha2", "hyp2", "feedback2"),
        _row("sha3", "hyp3", "feedback3"),
    ]


# --- split_heldout -------------------------------------------------------------

def test_split_heldout_default_n1_holds_out_temporal_last_row(rows):
    train, heldout = DB.split_heldout(rows)
    assert [r["commit_sha"] for r in train] == ["sha1", "sha2"]
    assert [r["commit_sha"] for r in heldout] == ["sha3"]


def test_split_heldout_explicit_n(rows):
    train, heldout = DB.split_heldout(rows, n=2)
    assert [r["commit_sha"] for r in train] == ["sha1"]
    assert [r["commit_sha"] for r in heldout] == ["sha2", "sha3"]


def test_split_heldout_never_empties_training_set(rows):
    # n larger than len(rows) - 1 must clamp so train is never empty.
    train, heldout = DB.split_heldout(rows, n=10)
    assert len(train) >= 1
    assert len(train) + len(heldout) == len(rows)


def test_split_heldout_single_row_holds_out_nothing(rows):
    train, heldout = DB.split_heldout(rows[:1], n=1)
    assert len(train) == 1
    assert heldout == []


def test_split_heldout_empty_rows(rows):
    assert DB.split_heldout([]) == ([], [])


def test_split_heldout_reads_env_default(monkeypatch, rows):
    monkeypatch.setenv("TWIN_HELDOUT_N", "2")
    train, heldout = DB.split_heldout(rows)
    assert len(heldout) == 2
    assert len(train) == 1


# --- proportional held-out default (FIX 2, Task 2) --------------------------------


def _many_rows(n: int) -> list[dict]:
    return [_row(f"sha{i}", f"hyp{i}", f"feedback{i}") for i in range(n)]


def test_default_heldout_n_446_rows_is_45():
    assert DB._default_heldout_n(446) == 45


def test_split_heldout_446_rows_default_holds_out_45_trains_401():
    rows = _many_rows(446)
    train, heldout = DB.split_heldout(rows)
    assert len(heldout) == 45
    assert len(train) == 401


@pytest.mark.parametrize(
    "n_rows,expected_heldout",
    [
        (1, 0),
        (2, 1),
        (3, 1),
        (5, 1),
        (10, 2),
        (25, 5),
        (50, 10),
        (100, 20),
        (200, 20),
        (446, 45),
    ],
)
def test_default_heldout_n_table(n_rows, expected_heldout):
    # The n=1 case is where split_heldout's never-empty-training clamp
    # (max(0, min(n, len(rows)-1))) overrides the raw proportional value --
    # this table is the CLAMPED, actually-realized held-out count, which is
    # what a caller of split_heldout observes.
    train, heldout = DB.split_heldout(_many_rows(n_rows))
    assert len(heldout) == expected_heldout


@pytest.mark.parametrize("n_rows", [5, 10, 25, 50, 100, 200, 446])
def test_split_heldout_keeps_at_least_80_percent_in_training(n_rows):
    rows = _many_rows(n_rows)
    train, heldout = DB.split_heldout(rows)
    assert len(train) >= 0.8 * n_rows


@pytest.mark.parametrize("n_rows", [1, 2, 3, 5, 10, 25, 50, 100, 200, 446])
def test_split_heldout_never_empties_training_across_sizes(n_rows):
    rows = _many_rows(n_rows)
    train, heldout = DB.split_heldout(rows)
    assert len(train) >= 1
    assert len(train) + len(heldout) == n_rows


def test_default_heldout_n_is_monotonically_non_decreasing():
    sizes = [1, 2, 3, 5, 10, 25, 50, 100, 200, 446]
    heldout_counts = [DB._default_heldout_n(n) for n in sizes]
    assert heldout_counts == sorted(heldout_counts)


def test_split_heldout_env_override_bypasses_proportional_cap(monkeypatch):
    monkeypatch.setenv("TWIN_HELDOUT_N", "100")
    rows = _many_rows(200)
    train, heldout = DB.split_heldout(rows)
    assert len(heldout) == 100
    assert len(train) == 100


def test_default_heldout_n_bad_env_value_falls_through_to_proportional(monkeypatch):
    monkeypatch.setenv("TWIN_HELDOUT_N", "not-a-number")
    # A typo must not silently collapse the held-out set to 1 -- it falls
    # through to the same proportional rule an unset env would use.
    assert DB._default_heldout_n(446) == 45


# --- role-honouring rendering harness (stands in for SmolLM3-3B's real -----------
# chat_template.jinja, so the assistant-turn tests below don't need a network
# download of a gated model repo just to run). Mirrors the two load-bearing
# behaviours of the real template (verified during planning by reading
# ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B/snapshots/*/
# chat_template.jinja): the `tool` role renders under the literal role name
# `user`, and any role the template has no branch for (e.g. `twin`) is
# SILENTLY DROPPED -- no error, no output, just gone. That silent drop is
# exactly what the pre-fix `build_sft_dataset` shape relied on the model never
# seeing. Deliberately does NOT include `{% generation %}` markers -- those
# are a transformers extension plain jinja2 cannot parse.
_ROLE_HONOURING_TEMPLATE = Template(
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
    "{%- elif message['role'] == 'user' -%}"
    "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{%- elif message['role'] == 'tool' -%}"
    "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{%- elif message['role'] == 'assistant' -%}"
    "<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def _render(messages: list[dict]) -> str:
    return _ROLE_HONOURING_TEMPLATE.render(messages=messages)


def _assistant_turns(rendered: str) -> list[str]:
    return re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", rendered, re.DOTALL)


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _degenerate_twin_row(commit_sha: str, feedback: str) -> dict:
    """A row whose twin turn (`messages[2]`) reproduces the real corpus's
    443/443 degenerate shape: `<think>\\n\\n</think>\\n\\n` -- empty once the
    think block is stripped. Guards against the wrong fix (renaming
    messages[2]'s role to assistant), which would clone 443 empty targets."""
    return build_training_row(
        dev_id="demo-dev",
        dev_name="Alex",
        repo="demo-repo",
        commit_sha=commit_sha,
        diff_or_summary=f"diff for {commit_sha}",
        twin_think="",
        twin_hypothesis="",
        developer_feedback=feedback,
        structured_fields=None,
        diff_depth="truncated",
    )


# --- build_sft_dataset -----------------------------------------------------------

def test_build_sft_dataset_yields_prompt_plus_assistant_turn(rows):
    ds = DB.build_sft_dataset(rows)
    items = list(ds)
    assert len(items) == 3
    for item, row in zip(items, rows):
        assert len(item["messages"]) == 3
        assert tuple(m["role"] for m in item["messages"]) == ("system", "tool", "assistant")
        assert item["messages"][0:2] == row["messages"][0:2]


def test_build_sft_dataset_empty_corpus(rows):
    ds = DB.build_sft_dataset([])
    assert list(ds) == []


def test_build_sft_dataset_renders_exactly_one_nonempty_assistant_turn():
    # THE REQUIRED FAILING-FIRST TEST: against the unmodified module, the raw
    # 4-turn `messages` list renders to 0 assistant turns (the `twin` role
    # hits no branch in the role-honouring template and is silently dropped).
    row = _degenerate_twin_row("sha-red", "Fixed the null check.")
    item = list(DB.build_sft_dataset([row]))[0]
    rendered = _render(item["messages"])
    turns = _assistant_turns(rendered)
    assert len(turns) == 1
    assert _strip_think(turns[0])


def test_build_sft_dataset_target_is_the_developer_text(rows):
    row = rows[0]
    item = list(DB.build_sft_dataset([row]))[0]
    rendered = _render(item["messages"])
    turns = _assistant_turns(rendered)
    assert _strip_think(turns[0]) == row["messages"][3]["content"]
    # The twin turn's hypothesis text must not leak into the rendered output.
    assert "hyp1" not in rendered


def test_build_sft_dataset_degenerate_twin_turn_still_yields_nonempty_target():
    row = _degenerate_twin_row("sha-degenerate", "Fixed the null check.")
    item = list(DB.build_sft_dataset([row]))[0]
    target = item["messages"][-1]["content"]
    stripped_target = _strip_think(target)
    assert stripped_target
    assert stripped_target != _strip_think(row["messages"][2]["content"])


def test_build_sft_dataset_never_emits_the_twin_role(rows):
    ds = DB.build_sft_dataset(rows)
    for item in ds:
        assert all(m["role"] != "twin" for m in item["messages"])


def test_build_sft_dataset_prompt_is_the_same_slice_as_dpo_and_ppo(rows):
    sft_items = list(DB.build_sft_dataset(rows))
    dpo_items = list(DB.build_dpo_dataset(rows))
    ppo_items = list(DB.build_ppo_dataset(rows))
    for sft_item, dpo_item, ppo_item, row in zip(sft_items, dpo_items, ppo_items, rows):
        assert sft_item["messages"][:2] == row["messages"][0:2]
        assert sft_item["messages"][:2] == dpo_item["prompt"]
        assert sft_item["messages"][:2] == ppo_item["query"]


def test_build_sft_target_is_byte_identical_to_dpo_chosen(rows):
    for think_symmetry in (True, False):
        sft_items = list(DB.build_sft_dataset(rows, think_symmetry=think_symmetry))
        dpo_items = list(DB.build_dpo_dataset(rows, think_symmetry=think_symmetry))
        for sft_item, dpo_item in zip(sft_items, dpo_items):
            assert sft_item["messages"][-1]["content"] == dpo_item["chosen"][0]["content"]


def test_build_sft_dataset_think_symmetry_default_wraps_target(rows):
    item = list(DB.build_sft_dataset(rows))[0]
    assert item["messages"][-1]["content"].startswith("<think></think>")
    assert "feedback1" in item["messages"][-1]["content"]


def test_build_sft_dataset_think_symmetry_false_leaves_target_plain(rows):
    item = list(DB.build_sft_dataset(rows, think_symmetry=False))[0]
    assert item["messages"][-1]["content"] == "feedback1"
    assert "<think>" not in item["messages"][-1]["content"]


def test_build_sft_dataset_skips_malformed_rows(rows):
    mixed = [rows[0], _malformed_row("bad", "fb"), rows[1]]
    items = list(DB.build_sft_dataset(mixed))
    assert len(items) == 2
    assert DB.is_wellformed_row(_malformed_row("bad", "fb")) is False


# --- build_dpo_dataset -----------------------------------------------------------

def test_build_dpo_dataset_maps_prompt_chosen_rejected_per_source_map(rows):
    ds = DB.build_dpo_dataset(rows)
    items = list(ds)
    assert len(items) == 3

    item0 = items[0]
    row0 = rows[0]
    assert item0["prompt"] == row0["messages"][0:2]
    # rejected/chosen are conversational assistant-role message lists (trl DPO
    # conversational format), not bare strings — a mixed list-prompt/string-
    # completion shape is misdetected as standard format and crashes trl 1.8.0.
    assert item0["rejected"][0]["role"] == "assistant"
    assert "hyp1" in item0["rejected"][0]["content"]
    assert "<think>" in item0["rejected"][0]["content"] and "</think>" in item0["rejected"][0]["content"]
    assert item0["chosen"][0]["role"] == "assistant"
    assert "feedback1" in item0["chosen"][0]["content"]


def test_build_dpo_dataset_think_symmetry_default_wraps_chosen(rows):
    ds = DB.build_dpo_dataset(rows)
    item0 = list(ds)[0]
    assert item0["chosen"][0]["content"].startswith("<think></think>")
    assert "feedback1" in item0["chosen"][0]["content"]


def test_build_dpo_dataset_think_symmetry_false_leaves_chosen_plain(rows):
    ds = DB.build_dpo_dataset(rows, think_symmetry=False)
    item0 = list(ds)[0]
    assert item0["chosen"][0]["content"] == "feedback1"
    assert "<think>" not in item0["chosen"][0]["content"]


def test_build_dpo_dataset_no_self_sampling_uses_stored_hypothesis_only(rows):
    # rejected must come from the row's own stored twin turn, never a fresh
    # model.generate() call -- there is no model/generation dependency here.
    ds = DB.build_dpo_dataset(rows)
    items = list(ds)
    assert "hyp2" in items[1]["rejected"][0]["content"]
    assert "hyp3" in items[2]["rejected"][0]["content"]


def test_build_dpo_dataset_empty_corpus(rows):
    ds = DB.build_dpo_dataset([])
    assert list(ds) == []


# --- build_ppo_dataset -----------------------------------------------------------

def test_build_ppo_dataset_shape(rows):
    ds = DB.build_ppo_dataset(rows)
    items = list(ds)
    assert len(items) == 3
    item0 = items[0]
    assert item0["query"] == rows[0]["messages"][0:2]
    assert item0["label"] == "feedback1"


def test_build_ppo_dataset_empty_corpus(rows):
    ds = DB.build_ppo_dataset([])
    assert list(ds) == []


# --- malformed-row hygiene (surfaced by the 03-07 live run) -----------------------

def _malformed_row(commit_sha: str, feedback: str) -> dict:
    """A partial stored row: commit_sha + feedback only, no `messages`
    (mirrors the real bad rows the 03-07 live run hit)."""
    return {"commit_sha": commit_sha, "feedback": {"free_text": feedback}}


def test_is_wellformed_row_distinguishes_complete_from_partial(rows):
    assert DB.is_wellformed_row(rows[0]) is True
    assert DB.is_wellformed_row(_malformed_row("bad", "fb")) is False
    assert DB.is_wellformed_row({"messages": [{"content": "x"}]}) is False  # too few turns


def test_split_heldout_drops_malformed_rows(rows):
    mixed = [rows[0], _malformed_row("bad1", "fb"), rows[1], _malformed_row("bad2", "fb"), rows[2]]
    train, heldout = DB.split_heldout(mixed)
    # Only the 3 well-formed rows survive; temporal last-N still applies to them.
    assert [r["commit_sha"] for r in train] == ["sha1", "sha2"]
    assert [r["commit_sha"] for r in heldout] == ["sha3"]


def test_builders_skip_malformed_rows_without_raising(rows):
    mixed = [rows[0], _malformed_row("bad", "fb"), rows[1]]
    assert len(list(DB.build_sft_dataset(mixed))) == 2
    assert len(list(DB.build_dpo_dataset(mixed))) == 2
    assert len(list(DB.build_ppo_dataset(mixed))) == 2


# --- storage-boundary guard (D-15/D-16) -------------------------------------------

def test_dataset_builder_module_never_opens_files_directly():
    import training.dataset_builder as mod
    src_path = mod.__file__
    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "open(" not in src


# --- prune_rows / prune_style_rows / judge_rows ---------------------------------
#
# The conservative floor (TWIN_PRUNE_MIN_KEEP, default 8, never below 60% of
# the input) means a tiny all-bad row set gets RESTORED rather than actually
# dropped -- exactly the never-empty guarantee under test elsewhere. So tests
# that want to observe a SPECIFIC row staying in `dropped` pad the input with
# enough good "filler" rows to satisfy the floor on their own (monkeypatched
# down to TWIN_PRUNE_MIN_KEEP=0 so only the 60%-of-input fraction applies),
# leaving the bad row genuinely dropped rather than restored back in.

def _custom_row(commit_sha: str, twin_content: str, feedback_content: str) -> dict:
    """Row with the same shape build_training_row produces, but with direct
    control over the twin/feedback turn CONTENT -- needed for fixtures
    build_training_row's helpers can't express (e.g. an unclosed <think>)."""
    return {
        "row_id": f"row-{commit_sha}",
        "dev_id": "demo-dev",
        "repo": "demo-repo",
        "commit_sha": commit_sha,
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Alex."},
            {"role": "tool", "content": f"code committed\n<code>\ndiff for {commit_sha}\n</code>"},
            {"role": "twin", "content": twin_content},
            {"role": "user", "content": feedback_content},
        ],
        "feedback": {"free_text": feedback_content},
        "provenance": "elicited",
        "skipped": False,
        "skip_count": 0,
    }


def _good_filler_rows(prefix: str, n: int) -> list[dict]:
    """`n` distinct, content-clean 4-turn rows -- never triggers any prune
    heuristic -- used to satisfy the conservative floor so a test's ONE
    target bad row stays genuinely dropped rather than being restored."""
    return [
        _row(f"{prefix}{i}", f"a reasonable hypothesis {prefix}{i}",
             f"Looks correct, nice catch on the null check for row {i}.")
        for i in range(n)
    ]


# --- prune_rows: content heuristics ----------------------------------------------

def test_prune_rows_drops_canned_non_answer_the_code_has_been_committed(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    bad = _row("bad1", "a reasonable hypothesis", "The code has been committed")
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(kept) == 4
    assert len(dropped) == 1
    assert dropped[0][0]["commit_sha"] == "bad1"
    assert dropped[0][1] == "non_answer"


def test_prune_rows_drops_canned_non_answer_the_plan_has_been_executed(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    bad = _row("bad1", "a reasonable hypothesis", "The plan has been executed")
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(dropped) == 1
    assert dropped[0][1] == "non_answer"


def test_prune_rows_keeps_legit_short_correction():
    row = _row("sha1", "a reasonable hypothesis", "Fixed the null check.")
    kept, dropped = DB.prune_rows([row])
    assert len(kept) == 1
    assert dropped == []
    assert kept[0]["messages"][3]["content"] == "Fixed the null check."


def test_prune_rows_drops_empty_feedback(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    bad = _row("bad1", "a reasonable hypothesis", "   ")
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(dropped) == 1
    assert dropped[0][1] == "empty"


def test_prune_rows_drops_unclosed_think_twin_turn(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    bad = _custom_row(
        "bad1",
        twin_content="<think>\nstill reasoning, this block never closes",
        feedback_content="Looks correct, nice catch on the null check for row bad.",
    )
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(dropped) == 1
    assert dropped[0][0]["commit_sha"] == "bad1"
    assert dropped[0][1] == "unclosed_think"


def test_prune_rows_keeps_normal_closed_think_twin_turn():
    row = _custom_row(
        "sha1",
        twin_content="<think>\nreasoning that closes properly\n</think>\n\nMy hypothesis.",
        feedback_content="Looks correct, thanks.",
    )
    kept, dropped = DB.prune_rows([row])
    assert len(kept) == 1
    assert dropped == []


def test_prune_rows_drops_degenerate_repeated_lines(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    bad = _custom_row(
        "bad1",
        twin_content="<think>\nfine\n</think>\n\nAll good.",
        feedback_content="same line\nsame line\nsame line",
    )
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(dropped) == 1
    assert dropped[0][0]["commit_sha"] == "bad1"
    assert dropped[0][1] == "degenerate"


def test_prune_rows_drops_truncated_mid_sentence(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    long_text = ("This is a long rambling piece of developer feedback that keeps going " * 4).strip()
    assert len(long_text) > 200
    assert long_text[-1] not in ".!?\"')]`"
    bad = _custom_row(
        "bad1",
        twin_content="<think>\nfine\n</think>\n\nAll good.",
        feedback_content=long_text,
    )
    rows = _good_filler_rows("good", 4) + [bad]
    kept, dropped = DB.prune_rows(rows)
    assert len(dropped) == 1
    assert dropped[0][0]["commit_sha"] == "bad1"
    assert dropped[0][1] == "truncated"


def test_prune_rows_keeps_same_long_content_ending_in_period():
    long_text = ("This is a long rambling piece of developer feedback that keeps going " * 4).strip() + "."
    assert len(long_text) > 200
    row = _custom_row(
        "sha1",
        twin_content="<think>\nfine\n</think>\n\nAll good.",
        feedback_content=long_text,
    )
    kept, dropped = DB.prune_rows([row])
    assert len(kept) == 1
    assert dropped == []


def test_prune_rows_strips_mentions_on_kept_rows_without_mutating_input():
    original = _row("sha1", "a reasonable hypothesis", "Thanks <@123456789> for pointing this out.")
    original_snapshot = copy.deepcopy(original)

    kept, dropped = DB.prune_rows([original])

    assert dropped == []
    assert len(kept) == 1
    assert "<@123456789>" not in kept[0]["messages"][3]["content"]
    assert "Thanks" in kept[0]["messages"][3]["content"]
    # The ORIGINAL input row/object must be completely unchanged.
    assert original == original_snapshot
    assert "<@123456789>" in original["messages"][3]["content"]


def test_prune_rows_does_not_mutate_input_rows_across_the_whole_call(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    rows = _good_filler_rows("good", 4) + [_row("bad1", "hyp", "The code has been committed")]
    snapshot = copy.deepcopy(rows)
    DB.prune_rows(rows)
    assert rows == snapshot


def test_prune_rows_dedups_same_commit_sha_and_feedback(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    dup_a = _row("dupsha", "hyp a", "Looks correct, nice catch on the null check for row dup.")
    dup_b = _row("dupsha", "hyp b (different hypothesis, same feedback)",
                 "Looks correct, nice catch on the null check for row dup.")
    rows = _good_filler_rows("good", 4) + [dup_a, dup_b]
    kept, dropped = DB.prune_rows(rows)
    assert len(kept) == 5  # 4 filler + first of the duplicate pair
    assert len(dropped) == 1
    assert dropped[0][1] == "duplicate"
    assert dropped[0][0]["row_id"] == dup_b["row_id"]


def test_prune_rows_no_silent_drops_accounts_for_all_inputs():
    rows = [
        _row("sha1", "hyp1", "Fixed the null check."),
        _row("sha2", "hyp2", ""),
        _row("sha3", "hyp3", "The code has been committed"),
        _row("sha4", "hyp4", "Looks correct, thanks for the review."),
        _row("sha5", "hyp5", "Great catch, appreciate it."),
    ]
    kept, dropped = DB.prune_rows(rows)
    assert all(isinstance(entry, tuple) and len(entry) == 2 for entry in dropped)
    assert len(kept) + len(dropped) == len(rows)


def test_prune_rows_floor_restores_least_bad_first_and_warns(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "10")
    rows = [_row(f"allbad{i}", f"hyp{i}", "") for i in range(20)]  # all reason "empty"
    kept, dropped = DB.prune_rows(rows)
    # floor = min(20, max(10, ceil(0.60*20)=12)) = 12
    assert len(kept) == 12
    assert len(dropped) == 8
    captured = capsys.readouterr()
    assert "restored" in captured.out.lower()


def test_prune_rows_never_empty_for_single_all_bad_row():
    row = _row("bad1", "hyp", "")  # empty feedback -- all-bad
    kept, dropped = DB.prune_rows([row])
    assert len(kept) == 1
    assert dropped == []


# --- prune_style_rows --------------------------------------------------------------

def _good_style_rows(prefix: str, n: int) -> list[dict]:
    return [
        {"text": f"I refactored the {prefix}{i} module to use JWT tokens for scalability."}
        for i in range(n)
    ]


def test_prune_style_rows_drops_short_bot_poking_chatter(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    for chatter in ("are you there?", "wake up", "hey", "you there?"):
        rows = _good_style_rows("good", 4) + [{"text": chatter}]
        kept, dropped = DB.prune_style_rows(rows)
        assert len(dropped) == 1, f"expected {chatter!r} to be dropped"
        assert dropped[0][1] == "chatter"
        assert dropped[0][0]["text"] == chatter


def test_prune_style_rows_keeps_substantive_sentence():
    row = {"text": "I refactored the auth module to use JWT tokens instead of sessions for better scalability."}
    kept, dropped = DB.prune_style_rows([row])
    assert len(kept) == 1
    assert dropped == []


def test_prune_style_rows_mention_strip_and_dedup(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    dup_text = "Great job on the release <@42>."
    dup_a = {"text": dup_text}
    dup_b = {"text": dup_text}
    dup_b_snapshot = copy.deepcopy(dup_b)
    rows = _good_style_rows("good", 4) + [dup_a, dup_b]

    kept, dropped = DB.prune_style_rows(rows)

    assert len(kept) == 5  # 4 filler + first of the duplicate pair
    assert "<@42>" not in kept[4]["text"]
    assert "Great job on the release" in kept[4]["text"]
    assert len(dropped) == 1
    assert dropped[0][1] == "duplicate"
    # original dup_b row untouched
    assert dup_b == dup_b_snapshot


def test_prune_style_rows_never_empty_for_single_all_bad_row():
    kept, dropped = DB.prune_style_rows([{"text": "are you there?"}])
    assert len(kept) == 1
    assert dropped == []


# --- judge_rows --------------------------------------------------------------------

def test_judge_rows_drops_below_threshold_via_injected_score_fn(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")

    def score_fn(row):
        return 0.9 if row["good"] else 0.1

    rows = [{"id": i, "good": True} for i in range(4)] + [{"id": "bad", "good": False}]
    kept, dropped = DB.judge_rows(rows, score_fn)
    assert len(kept) == 4
    assert len(dropped) == 1
    assert dropped[0][0]["id"] == "bad"
    assert dropped[0][1].startswith("judge_score")


def test_judge_rows_threshold_default_reads_env(monkeypatch):
    monkeypatch.setenv("TWIN_PRUNE_MIN_KEEP", "0")
    monkeypatch.setenv("TWIN_PRUNE_JUDGE_THRESHOLD", "0.5")

    def score_fn(row):
        return row["score"]

    # 0.45 is ABOVE the module default (0.4) but BELOW the env-overridden 0.5.
    rows = [{"id": i, "score": 0.9} for i in range(4)] + [{"id": "borderline", "score": 0.45}]
    kept, dropped = DB.judge_rows(rows, score_fn)
    assert len(dropped) == 1
    assert dropped[0][0]["id"] == "borderline"


def test_judge_rows_never_empty_for_single_all_bad_row():
    kept, dropped = DB.judge_rows([{"id": "bad"}], lambda row: 0.0)
    assert len(kept) == 1
    assert dropped == []


def test_judge_rows_never_loads_a_model_source_guard():
    import training.dataset_builder as mod
    src = open(mod.__file__, "r", encoding="utf-8").read()
    assert "import torch" not in src
    assert "import transformers" not in src
