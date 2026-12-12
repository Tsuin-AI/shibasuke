"""Quick task 261019-inh, Task 1: the manual-skip trainer filter and the
`question` / `instruction` teaching labels.

Why this file exists: `skipped`/`skip_count` were written on every training row
by `capture/chatml.py` and read by NOTHING, so marking a row skipped changed
nothing about training. These tests pin the wiring AND the two traps around it:

  * the conservative floor (`_restore_to_floor`) would silently RESURRECT manual
    prunes (floor for n=14 is 9, not 8), so a manual skip must never route
    through it -- and the floor must still work for HEURISTIC drops;
  * the filter must run on the REAL `local_pipeline.run()` path, before
    `split_heldout`, and unconditionally (TWIN_PRUNE_DATASET ships off).

Every discriminator is a NAMED committed test: a scratchpad probe proves a
thing once and guards it never. The function names are a contract with the
plan's verify gate -- do not rename them.

Scope of what is claimed: a pruned row does not reach Twin SFT/DPO/GRPO
training. Retrieval (twin/retrieval.py), readiness counting and the
out-of-band training scripts still see it (INH-OOS-07).
"""

from __future__ import annotations

import copy

import pytest

from training import dataset_builder as DB
from training import local_pipeline as LP


GOOD = "the lock was contended so we froze the schema for one release."


def _row(i: int, feedback: str, skipped: bool = False, twin: str = "ans") -> dict:
    """A real 4-turn conversation-shaped row (system / tool / twin / user)."""
    return {
        "row_id": f"r{i}",
        "commit_sha": f"sha{i}",
        "diff_depth": "conversation",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user."},
            {"role": "tool", "content": "question asked\n<question>\nq\n</question>"},
            {"role": "twin", "content": f"<think>\n\n</think>\n\n{twin}"},
            {"role": "user", "content": feedback},
        ],
        "feedback": {"free_text": feedback},
        "provenance": "elicited",
        "skipped": skipped,
        "skip_count": 1 if skipped else 0,
    }


# --- the manual-skip filter ----------------------------------------------------


def test_one_skipped_one_not_yields_only_the_unskipped_row():
    rows = [_row(1, GOOD, skipped=True), _row(2, GOOD + " again", skipped=False)]
    kept, dropped = DB.drop_skipped_rows(rows)
    # Both halves in ONE test: it cannot pass by returning an empty list.
    assert [r["row_id"] for r in kept] == ["r2"]
    assert [r["row_id"] for r, _ in dropped] == ["r1"]
    assert all(reason == "manual_skip" for _, reason in dropped)


def test_manual_skip_13_of_14_leaves_exactly_one_row():
    rows = [_row(i, GOOD, skipped=(i < 14)) for i in range(1, 15)]
    kept, dropped = DB.drop_skipped_rows(rows)
    # EXACTLY 1 -- not 9. The measured floor for n=14 is 9, so a filter routed
    # through the heuristic floor would resurrect 8 of the 13 manual prunes.
    assert len(kept) == 1
    assert kept[0]["row_id"] == "r14"
    assert len(dropped) == 13
    # ...and downstream heuristic pruning must not resurrect them either.
    kept2, _ = DB.prune_rows(kept)
    assert [r["row_id"] for r in kept2] == ["r14"]


def test_heuristic_floor_still_restores_to_nine_without_manual_skips(capsys):
    # NEGATIVE CONTROL: 13 of 14 heuristically droppable (empty target), no manual
    # skips. The floor must still restore up to 9 -- the fix did not disable it.
    rows = [_row(i, "" if i < 14 else GOOD) for i in range(1, 15)]
    kept, dropped = DB.prune_rows(rows)
    assert len(kept) == 9
    assert "prune floor restore" in capsys.readouterr().out


def test_drop_skipped_rows_does_not_mutate_its_input():
    rows = [_row(i, GOOD, skipped=(i % 2 == 0)) for i in range(1, 7)]
    snapshot = copy.deepcopy(rows)
    ids_before = [id(r) for r in rows]
    DB.drop_skipped_rows(rows)
    assert rows == snapshot
    assert [id(r) for r in rows] == ids_before
    assert len(rows) == 6


@pytest.mark.parametrize("value", [None, 0, "false", "False", 1, "true"])
def test_only_a_literal_true_drops(value):
    row = _row(1, GOOD)
    row["skipped"] = value
    kept, dropped = DB.drop_skipped_rows([row])
    assert kept == [row] and dropped == []


def test_row_without_skipped_key_is_kept():
    row = _row(1, GOOD)
    del row["skipped"]
    kept, dropped = DB.drop_skipped_rows([row])
    assert kept == [row] and dropped == []


# --- the filter on the REAL local_pipeline.run() path --------------------------


def _drive_run(monkeypatch, tmp_path, rows):
    """Run the REAL `local_pipeline.run()` with the two GPU subprocess spawns
    stubbed; return what the SFT/DPO child and the PPO child were handed."""
    seen: dict = {}

    def fake_sft_dpo(dev_id, output_dir, version, train_rows, heldout_rows, style_rows,
                     warm_start_path, style_adapter_path, style_adapter_save_dir):
        seen["train_rows"] = list(train_rows)
        seen["heldout_rows"] = list(heldout_rows)
        return {"dpo_save_path": str(tmp_path / "dpo")}

    def fake_ppo(dpo_save_path, output_dir, version, train_rows, style_adapter_save_dir):
        seen["ppo_train_rows"] = list(train_rows)
        return {"stage": "dpo"}

    monkeypatch.setattr(LP, "_spawn_sft_dpo_subprocess", fake_sft_dpo)
    monkeypatch.setattr(LP, "_spawn_ppo_subprocess", fake_ppo)
    result = LP.run("dev-a", {"rows": rows, "version": 1, "output_dir": str(tmp_path / "out")})
    seen["result"] = result
    return seen


def test_run_applies_skip_filter_before_split_heldout(monkeypatch, tmp_path):
    # The ONE unskipped row is the LAST one. If the filter ran after
    # split_heldout, the last two rows would be held out and train_rows would be
    # the 12 skipped rows; before it, the survivor is the only well-formed row.
    monkeypatch.delenv("TWIN_PRUNE_DATASET", raising=False)
    rows = [_row(i, GOOD, skipped=(i < 14)) for i in range(1, 15)]
    seen = _drive_run(monkeypatch, tmp_path, rows)
    assert [r["row_id"] for r in seen["train_rows"]] == ["r14"]
    assert seen["heldout_rows"] == []
    assert [r["row_id"] for r in seen["ppo_train_rows"]] == ["r14"]
    assert not any(r.get("skipped") is True for r in seen["train_rows"] + seen["heldout_rows"])


@pytest.mark.parametrize("prune_env", [None, "1"], ids=["unset", "1"])
def test_run_skip_filter_is_unconditional_under_twin_prune_dataset(monkeypatch, tmp_path, prune_env):
    if prune_env is None:
        monkeypatch.delenv("TWIN_PRUNE_DATASET", raising=False)
    else:
        monkeypatch.setenv("TWIN_PRUNE_DATASET", prune_env)
    rows = [_row(i, GOOD + f" variant {i}", skipped=(i == 3)) for i in range(1, 15)]
    seen = _drive_run(monkeypatch, tmp_path, rows)
    got = [r["row_id"] for r in seen["train_rows"] + seen["heldout_rows"]]
    # skipped row ABSENT and an unskipped sibling PRESENT, in both env cases.
    assert "r3" not in got
    assert "r4" in got or "r2" in got
    assert len(got) == 13


# --- the teaching labels -------------------------------------------------------

# <live_corpus>'s table: the SINGLE source of truth. All 14 rows, one id each.
LIVE = [
    pytest.param("yes you have", None, id="live_01_yes_you_have"),
    pytest.param("hi jordan twin i'm jordan chu, the owner of jordan'$ twin", None,
                 id="live_02_hi_jordan_twin_self_intro"),
    pytest.param("okay. in my understanding of this it just learns my answer based on a tied question",
                 None, id="live_03_my_understanding"),
    # The ONE durable fact in the corpus: this id fails if either detector widens.
    pytest.param("Yes sure, Jordan birthday is on 1999 September 9", None,
                 id="live_04_birthday_durable_fact"),
    pytest.param("Record it, your name is Jamy", "instruction",
                 id="live_05_record_it_your_name_is_jamy"),
    # Accepted miss, pinned so the decision names itself if it is ever changed.
    pytest.param("I'm Jordan chu, owner of you this Jordan's twin", None,
                 id="live_06_self_intro_not_flagged"),
    pytest.param("Remember me, I'm Jordan chu owner of Jordan twin", "instruction",
                 id="live_07_remember_me_self_intro"),
    pytest.param("Who is Jordan chu", "question", id="live_08_who_is_jordan_chu"),
    pytest.param('From Jordan:"your name is Jamy"', "instruction",
                 id="live_09_from_jordan_your_name_is_jamy"),
    pytest.param("Your name is Jamy", "instruction", id="live_10_your_name_is_jamy"),
    pytest.param("What's your name", "question", id="live_11_whats_your_name"),
    pytest.param("Your name is Jamy", "instruction", id="live_12_your_name_is_jamy_dup"),
    pytest.param("What's your name", "question", id="live_13_whats_your_name_dup"),
    pytest.param("What is your name, I'm Jordan chu", "question", id="live_14_what_is_your_name"),
]


@pytest.mark.parametrize("text,expected", LIVE)
def test_classify_target_reason_live_corpus(text, expected):
    assert DB.classify_target_reason(text) == expected


def test_classify_content_reason_unchanged_for_the_twin_turn():
    # The twin's own stored turn may be interrogative or say "your name is ..."
    # back to him: neither target-only reason may leak into the shared classifier.
    for text in ("Who is Jordan chu", "What's your name", "Your name is Jamy",
                 "Remember me, I'm Jordan chu owner of Jordan twin"):
        assert DB._classify_content_reason(text) not in ("question", "instruction")
        assert DB._classify_content_reason(text) is None
    # ...and prune_rows must therefore KEEP a good row whose twin turn is a question.
    rows = [_row(i, GOOD + f" variant {i}") for i in range(1, 15)]
    rows[4] = _row(5, GOOD + " variant 5", twin="What is your name?")
    kept, dropped = DB.prune_rows(rows)
    assert len(kept) == 14 and dropped == []


@pytest.mark.parametrize(
    "text",
    [
        "Note that the migration is idempotent, so a replay is safe.",
        "Store this in redis because the hot path reads it on every request.",
        "Remember to release the lock in the finally block, or the next writer blocks forever.",
        "Remember that the lock was contended, which is why we froze the schema.",
        "From the logs: the lock was contended for 400ms on every write.",
        # over-25-word aside carrying a second-person assignment: the whole-message cap.
        "Honestly I tried several approaches before settling on this one and your guess is "
        "wrong about the cause because the lock was contended on every single write path "
        "for four hundred milliseconds at peak load.",
    ],
    ids=["note_that", "store_this_in_redis", "remember_to", "remember_that",
         "from_the_logs", "over_25_word_aside"],
)
def test_reads_as_instruction_rejects_developer_prose(text):
    assert len(text.split()) > 0
    assert DB.reads_as_instruction(text) is False
    assert DB.classify_target_reason(text) != "instruction"


@pytest.mark.parametrize(
    "text",
    ["Your role is to answer as me.", "Remember this: I am the owner.", "your name is jamy",
     "YOUR NAME IS JAMY", "Remember me.", "Record it, your purpose is to mimic me."],
)
def test_reads_as_instruction_accepts_persona_directives(text):
    assert DB.reads_as_instruction(text) is True


def test_reads_as_instruction_aside_over_cap_but_short_form_fires():
    short = "your guess is wrong"
    assert DB.reads_as_instruction(short) is True
    long_ = short + " " + " ".join(["word"] * 30)
    assert DB.reads_as_instruction(long_) is False


@pytest.mark.parametrize("text", ["Record it, what is your name?", "Your name is Jamy, right?"])
def test_target_that_is_both_question_and_instruction_labels_question(text):
    assert DB.reads_as_instruction(text) is True
    assert DB.classify_target_reason(text) == "question"


def test_p3a_prune_rows_drops_question_and_instruction_targets():
    # BEHAVIOUR CHANGE, PINNED: with TWIN_PRUNE_DATASET on, the heuristic pruner
    # now drops question-target AND instruction-target rows. 12 is above the floor
    # of 9, so this is the reasons firing, not a floor effect.
    special = {7: "What's your name", 9: "Your name is Jamy"}
    rows = [_row(i, special.get(i, GOOD + f" variant {i}")) for i in range(1, 15)]
    kept, dropped = DB.prune_rows(rows)
    ids = [r["row_id"] for r in kept]
    assert len(kept) == 12
    assert "r7" not in ids and "r9" not in ids
    reasons = {reason for _, reason in dropped}
    assert "question" in reasons
    assert "instruction" in reasons


def test_severity_order_places_target_reasons_after_non_answer():
    order = DB._ROW_REASON_SEVERITY
    assert order == ["truncated", "non_answer", "question", "instruction",
                     "empty", "unclosed_think", "degenerate", "duplicate"]
