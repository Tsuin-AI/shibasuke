"""Quick task 261019-inh, Tasks 2 and 3: the row-review store path, the
`capture.row_review` command module (listing, footer, soft prune/unprune) and
the three owner-gated Discord commands.

Plain imports, no importorskip: a missing dependency must be a loud failure,
never a silent skip. Discord-side tests mirror test_ama.py's harness
(SimpleNamespace fakes, AsyncMock, asyncio.run(client.on_message(msg))).

The test function NAMES in the Task 3 section and the assertion shapes inside
them are a contract with the plan's verify gate -- do not rename or reshape.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from capture import row_review
from capture.row_review import format_row_listing, handle_row_review_command
from storage.fs_corpus_store import FsCorpusStore
from training import dataset_builder as DB
from twin import discord_bots


# --- fixtures and helpers -------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    return FsCorpusStore(str(tmp_path))


def _row(i: int, feedback: str, skipped: bool = False) -> dict:
    return {
        "row_id": f"row-{i:04d}-abcdef",
        "dev_id": "dev-a",
        "commit_sha": f"sha{i}",
        "diff_depth": "conversation",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": "question asked\n<question>\nq\n</question>"},
            {"role": "twin", "content": "<think>\n\n</think>\n\nans"},
            {"role": "user", "content": feedback},
        ],
        "feedback": {"free_text": feedback},
        "provenance": "elicited",
        "skipped": skipped,
        "skip_count": 1 if skipped else 0,
    }


def _seed(store, texts, dev="dev-a"):
    rows = [_row(i, t) for i, t in enumerate(texts, start=1)]
    for r in rows:
        store.append_training_row(dev, r)
    return rows


def _raw_lines(store, dev="dev-a"):
    return store._examples_path(dev).read_text(encoding="utf-8").splitlines()


def _run(coro):
    return asyncio.run(coro)


COUNT_RE = re.compile(r"^(\d+) rows total, showing (\d+)-(\d+)$", re.M)
SHOWN_RE = re.compile(r"^\s*(\d+)\. (ok|pruned|warn [a-z_]+)(?:\s|$)", re.M)
LINE4_RE = re.compile(
    r"^Prune the rest: /prune-rs (\d+(?: \d+)?) \| undo: /unprune-rs (\d+) \| see this again: /list-rs$",
    re.M,
)
FOOTER_1_2 = (
    "A row trains your twin only if it is a STATEMENT in your own words that answers the\n"
    "question you were asked -- one durable fact or decision, and the reason behind it."
)
FOOTER_3 = 'Not a question back at the twin. Not an instruction like "your name is Jamy".'
LEGEND = (
    'Markers: ok = no detector fired, NOT "keep this"; '
    "warn = advice only (a question or instruction), nothing is auto-pruned."
)


# --- Task 2: store update path ----------------------------------------------------


def test_prune_row_2_of_3_is_soft_ordered_and_byte_identical_elsewhere(store):
    _seed(store, ["alpha statement.", "beta statement.", "gamma statement."])
    before = _raw_lines(store)
    res = store.update_training_rows_skipped("dev-a", ["row-0002-abcdef"], True)
    after = _raw_lines(store)
    assert res == {"updated": ["row-0002-abcdef"], "unchanged": [], "not_found": []}
    assert len(after) == 3
    assert after[0] == before[0] and after[2] == before[2]  # byte-for-byte
    row2 = json.loads(after[1])
    assert row2["row_id"] == "row-0002-abcdef"
    assert row2["skipped"] is True and row2["skip_count"] == 1
    assert [json.loads(l)["row_id"] for l in after] == [f"row-000{i}-abcdef" for i in (1, 2, 3)]


def test_unprune_clears_skipped_and_keeps_skip_count(store):
    _seed(store, ["a.", "b.", "c."])
    store.update_training_rows_skipped("dev-a", ["row-0002-abcdef"], True)
    res = store.update_training_rows_skipped("dev-a", ["row-0002-abcdef"], False)
    assert res["updated"] == ["row-0002-abcdef"]
    row2 = json.loads(_raw_lines(store)[1])
    assert row2["skipped"] is False and row2["skip_count"] == 1  # the prune record is signal


def test_pruning_an_already_skipped_row_is_unchanged_and_does_not_bump(store):
    _seed(store, ["a.", "b."])
    store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], True)
    res = store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], True)
    assert res == {"updated": [], "unchanged": ["row-0001-abcdef"], "not_found": []}
    assert json.loads(_raw_lines(store)[0])["skip_count"] == 1


def test_update_skipped_reports_not_found_and_missing_file_creates_nothing(store):
    assert store.update_training_rows_skipped("nobody", ["x"], True) == {
        "updated": [], "unchanged": [], "not_found": ["x"]}
    assert not store._examples_path("nobody").exists()
    _seed(store, ["a."])
    res = store.update_training_rows_skipped("dev-a", ["row-0001-abcdef", "ghost"], True)
    assert res["updated"] == ["row-0001-abcdef"] and res["not_found"] == ["ghost"]


# --- Task 2: command handler ----------------------------------------------------


def test_handler_prune_resolves_index_to_row_id_before_writing(store):
    _seed(store, ["a.", "b.", "c."])
    original = store.update_training_rows_skipped

    def racing_update(dev_id, row_ids, skipped):
        # A concurrent capture lands AFTER the index was resolved, BEFORE the write.
        store.append_training_row(dev_id, _row(4, "late arrival."))
        return original(dev_id, row_ids, skipped)

    store.update_training_rows_skipped = racing_update
    out = _run(handle_row_review_command("dev-a", "prune", "2", store=store))
    rows = store.list_training_rows("dev-a")
    assert [r["skipped"] for r in rows] == [False, True, False, False]
    assert "row-0002" in out["text"]  # the echoed row_id prefix makes a mis-prune visible


def test_handler_prune_reply_echoes_index_and_row_id_prefix(store):
    _seed(store, ["a.", "b.", "c."])
    out = _run(handle_row_review_command("dev-a", "prune", "2 3", store=store))
    assert "2 (row-0002" in out["text"] and "3 (row-0003" in out["text"]
    assert "Undo: /unprune-rs 2 3" in out["text"]
    again = _run(handle_row_review_command("dev-a", "prune", "2", store=store))
    assert "unchanged" in again["text"]
    assert json.loads(_raw_lines(store)[1])["skip_count"] == 1


@pytest.mark.parametrize("args,bad", [
    ("2 3O 7", "3O"), ("0", "0"), ("-1", "-1"), ("99", "99"), ("abc", "abc"), ("2 4", "4"),
])
def test_handler_bad_token_rejects_whole_command_and_writes_nothing(store, args, bad):
    _seed(store, ["a.", "b.", "c."])
    before = store._examples_path("dev-a").read_bytes()
    out = _run(handle_row_review_command("dev-a", "prune", args, store=store))
    assert f"`{bad}`" in out["text"]
    assert out["text"].startswith("Nothing changed")
    assert store._examples_path("dev-a").read_bytes() == before


@pytest.mark.parametrize("action", ["prune", "unprune"])
def test_handler_no_arguments_is_a_usage_line_and_no_write(store, action):
    _seed(store, ["a."])
    before = store._examples_path("dev-a").read_bytes()
    out = _run(handle_row_review_command("dev-a", action, "", store=store))
    assert out["text"].startswith("usage:")
    assert store._examples_path("dev-a").read_bytes() == before


@pytest.mark.parametrize("action", ["list", "prune", "unprune"])
def test_handler_empty_corpus_creates_no_file(store, action):
    out = _run(handle_row_review_command("dev-a", action, "1", store=store))
    assert "no training rows yet" in out["text"]
    assert not store._examples_path("dev-a").exists()


def test_handler_row_without_row_id_is_a_named_error(store):
    row = _row(1, "a.")
    del row["row_id"]
    store.append_training_row("dev-a", row)
    before = store._examples_path("dev-a").read_bytes()
    out = _run(handle_row_review_command("dev-a", "prune", "1", store=store))
    assert "row 1 has no row_id" in out["text"]
    assert store._examples_path("dev-a").read_bytes() == before


def test_handler_list_argument_is_clamped_or_gets_usage(store):
    _seed(store, [f"statement number {i}." for i in range(1, 6)])
    assert _run(handle_row_review_command("dev-a", "list", "oops", store=store))["text"].startswith("usage:")
    m = COUNT_RE.search(_run(handle_row_review_command("dev-a", "list", "2", store=store))["text"])
    assert (m.group(1), m.group(2), m.group(3)) == ("5", "4", "5")
    m = COUNT_RE.search(_run(handle_row_review_command("dev-a", "list", "9999", store=store))["text"])
    assert (m.group(2), m.group(3)) == ("1", "5")


# --- Task 2: the listing --------------------------------------------------------

# <live_corpus>'s table: id, text, expected listing marker. The SINGLE source of truth.
LIVE = [
    ("live_01_yes_you_have", "yes you have", "ok"),
    ("live_02_hi_jordan_twin_self_intro", "hi jordan twin i'm jordan chu, the owner of jordan'$ twin", "ok"),
    ("live_03_my_understanding",
     "okay. in my understanding of this it just learns my answer based on a tied question", "ok"),
    ("live_04_birthday_durable_fact", "Yes sure, Jordan birthday is on 1999 September 9", "ok"),
    ("live_05_record_it_your_name_is_jamy", "Record it, your name is Jamy", "warn instruction"),
    ("live_06_self_intro_not_flagged", "I'm Jordan chu, owner of you this Jordan's twin", "ok"),
    ("live_07_remember_me_self_intro", "Remember me, I'm Jordan chu owner of Jordan twin", "warn instruction"),
    ("live_08_who_is_jordan_chu", "Who is Jordan chu", "warn question"),
    ("live_09_from_jordan_your_name_is_jamy", 'From Jordan:"your name is Jamy"', "warn instruction"),
    ("live_10_your_name_is_jamy", "Your name is Jamy", "warn instruction"),
    ("live_11_whats_your_name", "What's your name", "warn question"),
    ("live_12_your_name_is_jamy_dup", "Your name is Jamy", "warn instruction"),
    ("live_13_whats_your_name_dup", "What's your name", "warn question"),
    ("live_14_what_is_your_name", "What is your name, I'm Jordan chu", "warn question"),
]


@pytest.fixture(scope="module")
def live_listing():
    return format_row_listing([_row(i, t) for i, (_, t, _) in enumerate(LIVE, start=1)], limit=14)


def test_live_corpus_listing_renders_in_full(live_listing):
    print("\n" + live_listing)  # shown with `-s`: the checkpoint reviews this exact text
    m = COUNT_RE.search(live_listing)
    assert live_listing.splitlines()[0] == "14 rows total, showing 1-14"
    assert (m.group(1), m.group(2), m.group(3)) == ("14", "1", "14")
    assert len(live_listing) <= 1900


@pytest.mark.parametrize("n,marker", [pytest.param(i, m, id=lid) for i, (lid, _, m) in enumerate(LIVE, start=1)])
def test_live_corpus_listing_marker(live_listing, n, marker):
    got = {int(i): mk for i, mk in SHOWN_RE.findall(live_listing)}
    assert got[n] == marker
    # The four `your name is Jamy` rows must NEVER read `ok`: the footer forbids that string.
    if n in (5, 9, 10, 12):
        assert got[n] != "ok"


def test_listing_marks_a_skipped_row_pruned():
    rows = [_row(1, "a durable statement.", skipped=True), _row(2, "another statement.")]
    # gio: the default view HIDES the pruned row (original index 2 kept); `all` reveals it.
    got = {int(i): mk for i, mk in SHOWN_RE.findall(format_row_listing(rows))}
    assert got == {2: "ok"}
    got_all = {int(i): mk for i, mk in SHOWN_RE.findall(format_row_listing(rows, view="all"))}
    assert got_all == {1: "pruned", 2: "ok"}


def test_listing_quote_is_messages_3_single_line_and_truncated():
    long_text = "x" * 200
    out = format_row_listing([_row(1, "line one\nline two `tick`"), _row(2, long_text)])
    assert "line one line two 'tick'" in out
    row2 = [l for l in out.splitlines() if l.lstrip().startswith("2.")][0]
    assert row2.endswith("...") and len(row2.split("  ", 1)[1]) <= 55
    assert "twin" not in out.split("```")[1]  # messages[2] ("ans") is not what is shown


def _big(n=100):
    LONG = "a durable decision about the schema freeze "
    return [_row(i, "What's your name" if i % 7 == 0 else f"row {i}: " + LONG * 3) for i in range(1, n + 1)]


def test_listing_cap_and_both_line_formats_on_a_100_row_corpus():
    txt = format_row_listing(_big())
    assert len(txt) <= 1900
    m = COUNT_RE.search(txt)
    assert m, "no count line in P6's exact form"
    total, lo, hi = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert total == 100 and hi == 100
    assert lo > 1, "count line claims 1-100: the 1900-char cap is not being enforced"
    shown = [int(i) for i, _ in SHOWN_RE.findall(txt)]
    assert shown == list(range(lo, 101))  # global numbering, oldest-first, newest present
    assert 1 not in shown


def test_listing_footer_lines_1_to_3_are_verbatim():
    txt = format_row_listing(_big())
    assert FOOTER_1_2 in txt and FOOTER_3 in txt


def test_legend_is_pinned_verbatim_between_teaching_lines_and_worked_example():
    txt = format_row_listing(_big())
    assert LEGEND in txt
    assert txt.count(LEGEND) == 1
    lines = txt.splitlines()
    i3 = lines.index(FOOTER_3)
    assert lines[i3 + 1] == LEGEND  # directly after the teaching lines
    # 261020-axq: exactly ONE added legend line (trained_in), then the worked example.
    assert lines[i3 + 2] == row_review._TRAINED_LEGEND_LINE
    assert LINE4_RE.match(lines[i3 + 3])  # directly before the worked example
    # the two substantive claims, so the pin cannot rot into boilerplate:
    assert "ok = no detector fired, NOT" in LEGEND  # `ok` is not "good row"
    assert "advice only" in LEGEND and "nothing is auto-pruned" in LEGEND


def test_legend_present_on_the_live_corpus_listing(live_listing):
    assert LEGEND in live_listing


def _expected_example(rendered):
    shown = [(int(i), m) for i, m in SHOWN_RE.findall(rendered)]
    picks = [i for i, m in shown if m.startswith("warn ")]
    picks += [i for i, m in shown if m == "pruned" and i not in picks]
    if len(picks) < 2:
        picks.append(max(i for i, _ in shown))
    out = []
    for i in picks:
        if i not in out:
            out.append(i)
    return out[:2], shown


def test_worked_example_equals_the_selection_rule_recomputed_with_warn_rows():
    txt = format_row_listing(_big())
    e = LINE4_RE.search(txt)
    assert e, "P10 line 4 missing or reworded"
    cited = [int(x) for x in e.group(1).split()]
    want, shown = _expected_example(txt)
    assert len([1 for _, m in shown if m.startswith("warn ")]) >= 2, "fixture never exercised step 1"
    assert int(e.group(2)) == cited[0]
    assert cited == want  # EQUALITY, not membership: a hardcoded `99 100` would fail here


def test_worked_example_falls_back_to_the_newest_shown_index_without_warn_rows():
    rows = [_row(i, f"row {i}: " + "a durable decision about the schema freeze " * 3) for i in range(1, 101)]
    txt = format_row_listing(rows)
    e = LINE4_RE.search(txt)
    assert e
    cited = [int(x) for x in e.group(1).split()]
    shown = SHOWN_RE.findall(txt)
    assert not any(m.startswith("warn ") or m == "pruned" for _, m in shown)
    hi = int(COUNT_RE.search(txt).group(3))
    assert cited == [hi] and int(e.group(2)) == hi


def test_worked_example_extends_a_single_warn_with_the_newest_index():
    rows = [_row(1, "What's your name"), _row(2, "a durable statement."), _row(3, "another statement.")]
    txt = format_row_listing(rows)
    e = LINE4_RE.search(txt)
    assert [int(x) for x in e.group(1).split()] == [1, 3]
    assert int(e.group(2)) == 1


def test_worked_example_uses_pruned_rows_when_no_warn_is_shown():
    rows = [_row(1, "a statement.", skipped=True), _row(2, "another statement.")]
    e = LINE4_RE.search(format_row_listing(rows, view="all"))  # gio: pruned only in-window under `all`
    assert [int(x) for x in e.group(1).split()] == [1, 2]


def test_empty_corpus_has_the_teaching_lines_but_no_worked_example():
    out = format_row_listing([])
    assert out.splitlines()[0] == "no training rows yet"
    assert FOOTER_1_2 in out and FOOTER_3 in out
    assert not re.search(r"^Prune the rest:", out, re.M)
    assert LEGEND not in out  # no rows to label: the legend would be noise
    assert "Markers:" not in out


def test_listing_limit_is_clamped():
    rows = [_row(i, f"statement number {i}.") for i in range(1, 8)]
    assert COUNT_RE.search(format_row_listing(rows, limit=3)).groups() == ("7", "5", "7")
    assert COUNT_RE.search(format_row_listing(rows, limit=0)).groups() == ("7", "7", "7")
    assert COUNT_RE.search(format_row_listing(rows, limit=999)).groups() == ("7", "1", "7")


def test_module_constants_are_the_planned_values():
    assert (row_review._LIST_DEFAULT_N, row_review._LIST_MAX_N,
            row_review._QUOTE_MAX, row_review._LIST_MAX_CHARS) == (20, 60, 55, 1900)


# --- Task 3: owner-gated Discord dispatch ------------------------------------------

OWNER = 999


def _msg(content, author_id):
    return SimpleNamespace(
        content=content,
        mentions=[],
        role_mentions=[],
        guild=None,
        author=SimpleNamespace(bot=False, id=author_id),
        reference=None,
        reply=AsyncMock(),
        channel=SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=9001))),
    )


def _reply_msg(content, author_id, ref_message_id):
    m = _msg(content, author_id)
    m.reference = SimpleNamespace(message_id=ref_message_id)
    return m


def _sent_text(msg):
    return msg.channel.send.await_args.args[0]


def _bot(on_row_review=None, on_question=None, on_feedback=None):
    kw = {}
    if on_row_review is not None:
        kw["on_row_review"] = on_row_review
    if on_feedback is not None:
        kw["on_feedback"] = on_feedback
    return discord_bots.build_bot("dev-a", on_question or AsyncMock(), owner_id=OWNER, **kw)


def _real_handler_bot(store, monkeypatch, **kw):
    """Bot with `on_row_review` left at its DEFAULT, so the REAL handler runs
    against the tmp_path store (the requirement is the prune HAPPENED)."""
    import storage.provider as provider

    monkeypatch.setattr(provider, "get_store", lambda: store)
    return _bot(**kw)


def test_list_rs_from_owner_lists_and_does_not_call_on_question(store, monkeypatch):
    _seed(store, ["a durable statement.", "What's your name"])
    on_question = AsyncMock()
    client = _real_handler_bot(store, monkeypatch, on_question=on_question)
    msg = _msg("/list-rs", OWNER)
    _run(client.on_message(msg))
    on_question.assert_not_called()
    txt = _sent_text(msg)
    assert COUNT_RE.search(txt).groups() == ("2", "1", "2")
    assert "warn question" in txt


def test_prune_rs_from_owner_skips_the_named_rows_on_disk(store, monkeypatch):
    _seed(store, ["a.", "b.", "c.", "d."])
    on_question = AsyncMock()
    client = _real_handler_bot(store, monkeypatch, on_question=on_question)
    msg = _msg("/prune-rs 2 3", OWNER)
    _run(client.on_message(msg))
    on_question.assert_not_called()
    reloaded = store.list_training_rows("dev-a")
    assert [r["skipped"] for r in reloaded] == [False, True, True, False]
    assert [r["skip_count"] for r in reloaded] == [0, 1, 1, 0]


def test_unprune_rs_from_owner_reverses_the_prune_on_disk(store, monkeypatch):
    _seed(store, ["a.", "b.", "c."])
    on_question = AsyncMock()
    client = _real_handler_bot(store, monkeypatch, on_question=on_question)
    _run(client.on_message(_msg("/prune-rs 2", OWNER)))
    _run(client.on_message(_msg("/unprune-rs 2", OWNER)))
    on_question.assert_not_called()
    reloaded = store.list_training_rows("dev-a")
    assert reloaded[1]["skipped"] is False
    assert reloaded[1]["skip_count"] == 1


def test_non_owner_list_rs_is_ignored_and_corpus_unchanged(store):
    _seed(store, ["a.", "b.", "c."])
    on_row_review = AsyncMock()
    client = _bot(on_row_review=on_row_review)
    before = store._examples_path("dev-a").read_bytes()
    _run(client.on_message(_msg("/list-rs", 222)))  # 222 is not the owner
    after = store._examples_path("dev-a").read_bytes()
    on_row_review.assert_not_called()
    assert after == before


def test_non_owner_prune_rs_is_ignored_and_corpus_unchanged(store):
    _seed(store, ["a.", "b.", "c."])
    on_row_review = AsyncMock()
    client = _bot(on_row_review=on_row_review)
    before = store._examples_path("dev-a").read_bytes()
    _run(client.on_message(_msg("/prune-rs 2", 222)))  # 222 is not the owner
    after = store._examples_path("dev-a").read_bytes()
    on_row_review.assert_not_called()
    assert after == before


def test_non_owner_unprune_rs_is_ignored_and_corpus_unchanged(store):
    _seed(store, ["a.", "b.", "c."])
    store.update_training_rows_skipped("dev-a", ["row-0002-abcdef"], True)  # something TO unprune
    on_row_review = AsyncMock()
    client = _bot(on_row_review=on_row_review)
    before = store._examples_path("dev-a").read_bytes()
    _run(client.on_message(_msg("/unprune-rs 2", 222)))  # 222 is not the owner
    after = store._examples_path("dev-a").read_bytes()
    on_row_review.assert_not_called()
    assert after == before


def test_prune_rs_as_reply_dispatches_as_command_not_feedback(store, monkeypatch):
    """DISPATCH-ORDER: `/prune-rs 2` sent as a REPLY to a twin answer must be a
    COMMAND. Asserting only that on_feedback was not called would also pass if
    the command silently did nothing -- so the on-disk half is mandatory."""
    _seed(store, ["a.", "b.", "c."])
    on_feedback = AsyncMock()
    on_question = AsyncMock()
    client = _real_handler_bot(store, monkeypatch, on_question=on_question, on_feedback=on_feedback)
    msg = _reply_msg("/prune-rs 2", OWNER, ref_message_id=4242)
    _run(client.on_message(msg))
    on_feedback.assert_not_called()
    reloaded = store.list_training_rows("dev-a")
    assert reloaded[1]["skipped"] is True
    assert reloaded[0]["skipped"] is False


def test_row_review_handler_exception_does_not_fall_through_to_question(capsys):
    on_row_review = AsyncMock(side_effect=RuntimeError("boom"))
    on_question = AsyncMock()
    on_feedback = AsyncMock()
    client = _bot(on_row_review=on_row_review, on_question=on_question, on_feedback=on_feedback)
    for text in ("/list-rs", "/prune-rs 1", "/unprune-rs 1"):
        _run(client.on_message(_msg(text, OWNER)))
    assert on_row_review.await_count == 3
    on_question.assert_not_called()
    on_feedback.assert_not_called()
    assert "boom" in capsys.readouterr().out  # logged, not swallowed silently


def test_row_review_handler_receives_action_and_raw_args():
    on_row_review = AsyncMock(return_value={"text": "ok"})
    client = _bot(on_row_review=on_row_review)
    _run(client.on_message(_msg("/prune-rs 2 3", OWNER)))
    _run(client.on_message(_msg("/list-rs", OWNER)))
    _run(client.on_message(_msg("/UNPRUNE-RS 5", OWNER)))
    got = [c.args for c in on_row_review.await_args_list]
    assert got == [("dev-a", "prune", "2 3"), ("dev-a", "list", ""), ("dev-a", "unprune", "5")]


# --- quick task 261019-pwl: the listing's SUBSET of the shared vocabulary ---------
#
# `truncated` is hidden from the /list-rs LISTING only (capture/row_review.py,
# `_marker`); `classify_target_reason` and `prune_rows` still use it. The test
# NAMES below are a contract with the plan's verify gate -- do not rename.

# Both fixtures MEASURED to classify `truncated` today; the premise is re-asserted
# inside the tests so a later edit that makes one well-formed fails loudly.
_PWL_BASE = (
    "We froze the schema before the migration because a single writer owns the table, "
    "and the commit sha is the idempotency key, so a replayed backfill is harmless while "
    "the queue keeps draining behind the lock, which is why the cutover waits for "
)
# The ada majority shape (48 of 68 flagged rows): ends in a closing angle bracket.
PWL_TRUNC_TAG = _PWL_BASE + "<MigrationNote>"
# The other 20: ends in an ordinary letter.
PWL_TRUNC_WORD = _PWL_BASE + "drained"


@pytest.mark.parametrize("text", [PWL_TRUNC_TAG, PWL_TRUNC_WORD], ids=["tag_ending", "letter_ending"])
def test_pwl_truncated_renders_ok_in_the_listing_while_the_classifier_still_returns_it(text):
    # THE PAIRING GATE. Both halves in ONE body: a listing-only assertion cannot tell
    # this fix apart from gutting the classifier.
    assert len(text.strip()) > 200, "fixture premise: over _TRUNCATION_MIN_LEN"
    # (a) the shared classifier is INTACT -- the pruner still sees `truncated`.
    assert DB.classify_target_reason(text) == "truncated"
    # (b) ...while the listing renders the very same text as plain `ok`.
    shown = SHOWN_RE.findall(format_row_listing([_row(1, text)], limit=1))
    assert len(shown) == 1
    marker = shown[0][1]
    assert marker == "ok"


def test_pwl_prune_rows_still_drops_a_truncated_target():
    # NEGATIVE CONTROL: the REAL prune_rows must still drop a truncated target. If this
    # passes trivially or goes red, the exclusion landed in the wrong place.
    assert len(PWL_TRUNC_TAG.strip()) > 200
    assert DB.classify_target_reason(PWL_TRUNC_TAG) == "truncated"
    rows = [
        _row(i, PWL_TRUNC_TAG if i == 7 else f"Decision number {i}: we froze the schema for reason {i}.")
        for i in range(1, 15)
    ]
    kept, dropped = DB.prune_rows(rows)
    kept_ids = {r["row_id"] for r in kept}
    # 13 of 14 is MEASURED above the floor of 9, so this is the reason firing, not a floor effect.
    assert len(kept) == 13
    assert rows[6]["row_id"] == "row-0007-abcdef" and "row-0007-abcdef" not in kept_ids
    assert "truncated" in {reason for _, reason in dropped}


def test_pwl_partition_union_equals_every_reason_the_classifier_can_emit():
    # The vocabulary is READ OUT OF THE LIVE SOURCE, never transcribed, so a reason added to
    # the classifier next year belongs to neither half and FAILS here until a human chooses.
    src = inspect.getsource(DB.classify_target_reason) + inspect.getsource(DB._classify_content_reason)
    emitted = set(re.findall(r'return\s+"([a-z_]+)"', src))
    assert emitted, "UNKNOWN, not a pass: the source scan found no reason literals at all"
    visible, hidden = row_review._LISTING_VISIBLE_REASONS, row_review._LISTING_HIDDEN_REASONS
    assert visible | hidden == emitted
    assert not (visible & hidden)


def test_pwl_hidden_set_is_exactly_truncated():
    assert row_review._LISTING_HIDDEN_REASONS == frozenset({"truncated"})


_PWL_VISIBLE_FIXTURES = [
    ("empty", ""),
    ("non_answer", "The code has been committed"),
    ("unclosed_think", "<think>\nthe schema is frozen because one writer owns it"),
    ("degenerate", "the lock is held\n" * 4),
    ("question", "Who owns the migration lock?"),
    ("instruction", "Your name is Jamy"),
]


@pytest.mark.parametrize("reason,text", _PWL_VISIBLE_FIXTURES, ids=[r for r, _ in _PWL_VISIBLE_FIXTURES])
def test_pwl_visible_reason_is_reachable_and_renders_as_warn(reason, text):
    # The mechanism RAN: the fixture is MEASURED to produce this reason, not assumed to.
    assert DB.classify_target_reason(text) == reason
    got = {int(i): mk for i, mk in SHOWN_RE.findall(format_row_listing([_row(1, text)], limit=1))}
    assert got == {1: f"warn {reason}"}


def test_pwl_no_live_row_is_truncated_so_the_pinned_markers_cannot_move():
    # j2's 14 live rows: none classifies `truncated`, so this change cannot move any marker.
    for lid, text, _ in LIVE:
        assert DB.classify_target_reason(text) != "truncated", lid
    listing = format_row_listing([_row(i, t) for i, (_, t, _) in enumerate(LIVE, start=1)], limit=14)
    got = {int(i): mk for i, mk in SHOWN_RE.findall(listing)}
    assert len(got) == 14
    assert sorted(i for i, m in got.items() if m == "warn question") == [8, 11, 13, 14]
    assert sorted(i for i, m in got.items() if m == "warn instruction") == [5, 7, 9, 10, 12]
    assert sorted(i for i, m in got.items() if m == "ok") == [1, 2, 3, 4, 6]
    assert got[4] == "ok"  # the birthday -- the one durable fact in that corpus


def test_pwl_res_01_legend_names_question_and_instruction_and_both_stay_visible():
    # PWL-RES-01: the legend's parenthetical "(a question or instruction)" does not enumerate
    # the malformed-content reasons (empty, non_answer, unclosed_think, degenerate) and already
    # did not before this task; "ok = no detector fired" is now a looser gloss because `ok` can
    # also mean "a detector fired and the listing hides it". The legend's two SUBSTANTIVE claims
    # (ok is NOT "keep this"; a warn is advice, never a prune) still hold. The wording is
    # deliberately NOT reworded here -- nobody approved new wording.
    assert {"question", "instruction"} <= row_review._LISTING_VISIBLE_REASONS
    assert row_review._LEGEND_LINE == LEGEND


# --- quick task 261020-9f3: the read-only `/show-rs N` row detail ------------------
#
# Every test states a NAMED negative control (three-outcome discipline: a premise
# that cannot be established is a failure, never a silent pass). The test NAMES for
# the six gate tests are a contract with the plan's verify gate -- do not rename.

_NONE_RECORDED = "(none recorded -- built from git history, not a live exchange)"


def _detail_row(tool, think, answer, correction, provenance="elicited", skipped=False):
    return {
        "row_id": "row-9f30-abcdef",
        "dev_id": "dev-a",
        "diff_depth": "conversation",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": tool},
            {"role": "twin", "content": f"<think>\n{think}\n</think>\n\n{answer}"},
            {"role": "user", "content": correction},
        ],
        "provenance": provenance,
        "skipped": skipped,
        "skip_count": 1 if skipped else 0,
    }


def _commit_tool(diff):
    return f"code committed\n<code>\n{diff}\n</code>"


def _question_tool(q):
    return f"question asked\n<question>\n{q}\n</question>"


def _region(text, label, next_labels):
    """The slice of `text` from `label` to the nearest following label (or the end)."""
    start = text.index(label)
    ends = [text.index(n, start + len(label)) for n in next_labels if n in text[start + len(label):]]
    return text[start: min(ends)] if ends else text[start:]


def test_show_usage_and_constants_are_the_planned_values():
    assert row_review._USAGE["show"] == "usage: /show-rs N  -- full detail for one row number as printed by /list-rs"
    caps = (
        row_review._SHOW_QUESTION_MAX, row_review._SHOW_THINK_MAX,
        row_review._SHOW_ANSWER_MAX, row_review._SHOW_CORRECTION_MAX,
    )
    assert caps == (500, 300, 350, 450)
    # CONTROL: the sum leaves >= 300 of the 1900 budget for header, labels and markers.
    assert sum(caps) == 1600 < row_review._LIST_MAX_CHARS
    assert row_review._LIST_MAX_CHARS - sum(caps) >= 300


_ROUNDTRIP = [
    ("commit", _commit_tool("diff --git a/x.py b/x.py\n+def add(a, b): return a + b"),
     "diff --git a/x.py b/x.py", "def add(a, b)"),
    ("conversation", _question_tool("Why did we pin torch to 2.4?"), "Why did we pin torch to 2.4?", "pin torch"),
]


@pytest.mark.parametrize("kind,tool,q_needle,_n", _ROUNDTRIP, ids=[k for k, *_ in _ROUNDTRIP])
def test_show_commit_and_conversation_rows_render_all_three_regions_scaffold_stripped(kind, tool, q_needle, _n):
    row = _detail_row(tool, "weighing the options", "Pinned for CUDA wheels.", "We pinned torch because the CUDA wheel matrix needs it.")
    out = row_review.format_row_detail(row, 3, 14)
    assert "QUESTION" in out and "TWIN ANSWER" in out and "YOUR CORRECTION" in out
    assert q_needle in out
    assert "weighing the options" in out and "Pinned for CUDA wheels." in out
    assert "CUDA wheel matrix" in out
    for tag in ("<code>", "</code>", "<question>", "</question>", "<think>", "</think>"):
        assert tag not in out, tag
    # CONTROL: malformed / short / non-dict messages render the "" sentinel and NEVER raise.
    for bad in ({}, {"messages": None}, {"messages": []}, {"messages": [{"content": "x"}]},
                {"messages": ["a", "b", "c", "d"]}, {"messages": [{}, {}, {}, {}]}):
        assert isinstance(row_review.format_row_detail(bad, 1, 1), str)
        assert row_review._question_text(bad) == ""


def test_show_empty_twin_turn_is_labeled_not_blank():
    row = _detail_row(_commit_tool("diff --git a/a b/a"), "", "", "We froze the schema because one writer owns it.", provenance="git_history")
    out = row_review.format_row_detail(row, 5, 128)
    assert out.count(_NONE_RECORDED) == 2  # BOTH twin halves
    assert "YOUR CORRECTION" in out and "We froze the schema because one writer owns it." in out
    # does not end inside a region: the last thing is the marker sentence, after the correction.
    assert out.index("We froze the schema") < len(out) - 10
    assert not out.rstrip().endswith("YOUR CORRECTION:")
    assert "git_history" in out
    # CONTROL: a row with a non-empty think AND a non-empty answer carries no such label.
    full = row_review.format_row_detail(_detail_row(_commit_tool("d"), "reasoned", "answered", "c."), 1, 1)
    assert "(none recorded" not in full


def test_show_fits_discord_and_each_over_cap_region_is_marked_truncated():
    diff = "".join(f"line {i} of the diff\n" for i in range(300))[:3000]
    assert len(diff) == 3000
    correction = ("We froze the schema before the migration, " * 40)[:1302]
    assert len(correction) == 1302
    row = _detail_row(_commit_tool(diff), "t" * 500, "a" * 900, correction)
    out = row_review.format_row_detail(row, 120, 128)
    assert len(out) <= 1900
    q = _region(out, "QUESTION", ["TWIN ANSWER"])
    think = _region(out, "TWIN ANSWER -- think", ["TWIN ANSWER -- answer"])
    ans = _region(out, "TWIN ANSWER -- answer", ["YOUR CORRECTION"])
    corr = _region(out, "YOUR CORRECTION", [])
    # assert the marker RAN, not only the length; each carries the pre-cut length.
    assert "... [truncated, 3000 chars total]" in q
    assert "... [truncated, 500 chars total]" in think
    assert "... [truncated, 900 chars total]" in ans
    assert "... [truncated, 1302 chars total]" in corr
    # each over-cap body fits its own cap (label line excluded).
    assert len(q.split("\n", 1)[1].strip()) <= row_review._SHOW_QUESTION_MAX
    assert len(think.split("\n", 1)[1].strip()) <= row_review._SHOW_THINK_MAX
    assert len(ans.split("\n", 1)[1].strip()) <= row_review._SHOW_ANSWER_MAX
    # CONTROL: a small row produces NO truncation marker anywhere.
    small = row_review.format_row_detail(_detail_row(_commit_tool("tiny diff"), "short", "short", "short."), 1, 1)
    assert "[truncated," not in small


def test_show_marker_matches_list_rs_marker_and_calls_the_one_function(monkeypatch):
    shapes = [
        _detail_row(_question_tool("q"), "t", "a", "We froze the schema because one writer owns it."),   # ok
        _detail_row(_question_tool("q"), "t", "a", "Who owns the migration lock?"),                       # warn question
        _detail_row(_question_tool("q"), "t", "a", "Your name is Jamy"),                                  # warn instruction
        _detail_row(_question_tool("q"), "t", "a", "We froze the schema.", skipped=True),                 # pruned
    ]
    seen = set()
    for row in shapes:
        expected = row_review._marker(row)
        header = row_review.format_row_detail(row, 2, 4).splitlines()[0]
        # 261020-axq: the header is `... -- {marker} -- {trained expansion}`.
        assert f" -- {expected} -- " in header, (header, expected)
        seen.add(expected)
    # CONTROL: the shapes really cover the warn-question and pruned cases.
    assert {"ok", "warn question", "warn instruction", "pruned"} <= seen
    # SPY: format_row_detail CALLS the one _marker (shared, not a duplicated copy).
    calls = []

    def spy(row):
        calls.append(row)
        return "SPY-MARKER"

    monkeypatch.setattr(row_review, "_marker", spy)
    out = row_review.format_row_detail(shapes[0], 1, 1)
    assert calls == [shapes[0]] and "SPY-MARKER" in out.splitlines()[0]


def test_show_helpers_are_total_failure_safe():
    for bad in (None, {}, {"messages": None}, {"messages": []}, {"messages": [1, 2, 3, 4]},
                {"messages": [{}, {}, {}, {}]}, {"messages": [{}, {"content": None}, {"content": None}, {}]}):
        assert row_review._question_text(bad) == ""
        assert row_review._twin_think(bad) == ""
        assert row_review._twin_answer(bad) == ""
    # unrecognised scaffold: the raw content is returned unchanged, not guessed at.
    raw = {"messages": [{}, {"content": "something else entirely"}, {}, {}]}
    assert row_review._question_text(raw) == "something else entirely"
    # CONTROL: a well-formed row returns the expected non-empty substrings.
    ok = _detail_row(_commit_tool("the diff body"), "my reasoning", "my answer", "c.")
    assert row_review._question_text(ok) == "the diff body"
    assert row_review._twin_think(ok) == "my reasoning"
    assert row_review._twin_answer(ok) == "my answer"


@pytest.mark.parametrize("args", ["", "0", "999", "2 3"])
def test_handler_show_bad_input_never_raises(store, args):
    _seed(store, ["a.", "b.", "c."])
    out = _run(handle_row_review_command("dev-a", "show", args, store=store))
    assert isinstance(out, dict) and isinstance(out["text"], str)
    assert out["text"].startswith("usage:") or out["text"].startswith("Nothing changed")
    # CONTROL: a VALID single index DOES return a detail string (the gate is not vacuous).
    ok = _run(handle_row_review_command("dev-a", "show", "1", store=store))
    assert "QUESTION" in ok["text"] and not ok["text"].startswith("usage:")


def test_handler_show_empty_corpus_returns_no_rows_and_creates_no_file(store):
    out = _run(handle_row_review_command("dev-a", "show", "1", store=store))
    assert out == {"text": row_review._NO_ROWS}
    assert not store._examples_path("dev-a").exists()


def test_handler_show_is_read_only_no_write(store):
    _seed(store, ["a.", "b.", "c."])
    before = store._examples_path("dev-a").read_bytes()
    out = _run(handle_row_review_command("dev-a", "show", "2", store=store))
    rows = store.list_training_rows("dev-a")
    assert out["text"] == row_review.format_row_detail(rows[1], 2, 3)
    assert store._examples_path("dev-a").read_bytes() == before
    # CONTROL: a prune on the SAME store DOES change the bytes, so "unchanged" is discriminating.
    _run(handle_row_review_command("dev-a", "prune", "2", store=store))
    assert store._examples_path("dev-a").read_bytes() != before


def test_show_rs_from_owner_dispatches_show_action():
    on_row_review = AsyncMock(return_value={"text": "detail"})
    on_question, on_feedback = AsyncMock(), AsyncMock()
    client = _bot(on_row_review=on_row_review, on_question=on_question, on_feedback=on_feedback)
    msg = _msg("/show-rs 1", OWNER)
    _run(client.on_message(msg))
    assert [c.args for c in on_row_review.await_args_list] == [("dev-a", "show", "1")]
    on_question.assert_not_called()
    on_feedback.assert_not_called()
    assert _sent_text(msg) == "detail"
    # via the REAL handler too (the full chain, not only the dispatch tuple).


def test_show_rs_from_owner_through_the_real_handler_replies_with_detail(store, monkeypatch):
    _seed(store, ["a durable statement."])
    client = _real_handler_bot(store, monkeypatch)
    msg = _msg("/show-rs 1", OWNER)
    _run(client.on_message(msg))
    txt = _sent_text(msg)
    assert "YOUR CORRECTION" in txt and "a durable statement." in txt


def test_non_owner_show_rs_is_ignored_and_corpus_unchanged(store):
    _seed(store, ["a.", "b.", "c."])
    on_row_review = AsyncMock()
    client = _bot(on_row_review=on_row_review)
    before = store._examples_path("dev-a").read_bytes()
    _run(client.on_message(_msg("/show-rs 1", 222)))  # 222 is not the owner
    after = store._examples_path("dev-a").read_bytes()
    on_row_review.assert_not_called()
    assert after == before


def test_show_leaves_surrounding_symbols_unchanged(store):
    assert row_review._FOOTER_LINES[2] == FOOTER_3
    assert "\n".join(row_review._FOOTER_LINES[:2]) == FOOTER_1_2
    assert row_review._LEGEND_LINE == LEGEND
    assert row_review._LISTING_HIDDEN_REASONS == frozenset({"truncated"})
    assert callable(DB.classify_target_reason) and callable(DB.prune_rows)
    assert DB._TERMINAL_CHARS == {".", "!", "?", '"', "'", ")", "]", "`"}
    assert set(row_review._USAGE) == {"list", "prune", "unprune", "show"}
    # an existing prune path still flips skipped=True.
    _seed(store, ["a.", "b."])
    res = store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], True)
    assert res["updated"] == ["row-0001-abcdef"]
    assert store.list_training_rows("dev-a")[0]["skipped"] is True


# --- quick 261020-axq Task 1: mark_training_rows_trained (store, trained_in) ----------


def _mark(store, trained=(), heldout=(), skip=(), version=1, dev="dev-a"):
    return store.mark_training_rows_trained(dev, list(trained), list(heldout), list(skip), version)


def test_mark_trained_stamps_version_and_is_append_only(store):
    _seed(store, ["a.", "b.", "c."])
    res = _mark(store, trained=["row-0001-abcdef"], version=4)
    assert res == {"trained": ["row-0001-abcdef"], "marked_untrained": [], "unchanged": [], "not_found": []}
    assert json.loads(_raw_lines(store)[0])["trained_in"] == [4]
    _mark(store, trained=["row-0001-abcdef"], version=37)
    assert json.loads(_raw_lines(store)[0])["trained_in"] == [4, 37]  # v4 then v37 -> [4,37]


def test_mark_trained_is_idempotent_and_byte_identical_on_rerun(store):
    _seed(store, ["a.", "b."])
    _mark(store, trained=["row-0001-abcdef"], heldout=["row-0002-abcdef"], version=37)
    before = store._examples_path("dev-a").read_bytes()
    res = _mark(store, trained=["row-0001-abcdef"], heldout=["row-0002-abcdef"], version=37)
    assert res["trained"] == [] and res["marked_untrained"] == []
    assert sorted(res["unchanged"]) == ["row-0001-abcdef", "row-0002-abcdef"]
    assert store._examples_path("dev-a").read_bytes() == before


def test_mark_trained_ensures_empty_only_if_absent_keeps_prior_history(store):
    _seed(store, ["a.", "b.", "c."])
    _mark(store, trained=["row-0001-abcdef"], version=4)  # row 1 now [4]
    res = _mark(store, heldout=["row-0001-abcdef", "row-0002-abcdef"], skip=["row-0003-abcdef"], version=5)
    lines = [json.loads(l) for l in _raw_lines(store)]
    assert lines[0]["trained_in"] == [4]          # held-out row KEEPS prior history
    assert lines[1]["trained_in"] == []           # absent -> ensured []
    assert lines[2]["trained_in"] == []           # manual-skip, absent -> ensured []
    assert res["unchanged"] == ["row-0001-abcdef"]
    assert sorted(res["marked_untrained"]) == ["row-0002-abcdef", "row-0003-abcdef"]
    assert res["trained"] == []


def test_mark_trained_leaves_unaddressed_rows_byte_identical_and_absent(store):
    _seed(store, ["a.", "b.", "c."])
    before = _raw_lines(store)
    _mark(store, trained=["row-0002-abcdef"], version=1)
    after = _raw_lines(store)
    assert after[0] == before[0] and after[2] == before[2]  # byte-for-byte
    assert "trained_in" not in json.loads(after[0]) and "trained_in" not in json.loads(after[2])
    assert json.loads(after[1])["trained_in"] == [1]
    assert [json.loads(l)["row_id"] for l in after] == [f"row-000{i}-abcdef" for i in (1, 2, 3)]


def test_mark_trained_reports_not_found_and_missing_file_creates_nothing(store):
    assert _mark(store, trained=["x"], heldout=["y"], skip=["z"], dev="nobody") == {
        "trained": [], "marked_untrained": [], "unchanged": [], "not_found": ["x", "y", "z"]}
    assert not store._examples_path("nobody").exists()
    _seed(store, ["a."])
    res = _mark(store, trained=["row-0001-abcdef", "ghost"], version=2)
    assert res["trained"] == ["row-0001-abcdef"] and res["not_found"] == ["ghost"]


def test_mark_trained_never_touches_skipped_or_skip_count(store):
    _seed(store, ["a.", "b."])
    store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], True)
    _mark(store, trained=["row-0001-abcdef"], heldout=["row-0002-abcdef"], version=4)
    r1, r2 = (json.loads(l) for l in _raw_lines(store))
    assert r1["skipped"] is True and r1["skip_count"] == 1 and r1["trained_in"] == [4]
    assert r2["skipped"] is False and r2["skip_count"] == 0


def test_update_skipped_does_not_change_trained_in(store):
    """Orthogonality control: trained_in=[4] then /prune-rs keeps [4] and gains
    skipped=True; /unprune-rs flips skipped back and STILL leaves [4]."""
    _seed(store, ["a.", "b."])
    _mark(store, trained=["row-0001-abcdef"], version=4)
    store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], True)
    r1 = json.loads(_raw_lines(store)[0])
    assert r1["trained_in"] == [4] and r1["skipped"] is True
    store.update_training_rows_skipped("dev-a", ["row-0001-abcdef"], False)
    r1 = json.loads(_raw_lines(store)[0])
    assert r1["trained_in"] == [4] and r1["skipped"] is False
    # and a never-stamped row stays ABSENT through a prune (no [] invented)
    store.update_training_rows_skipped("dev-a", ["row-0002-abcdef"], True)
    assert "trained_in" not in json.loads(_raw_lines(store)[1])


def test_register_adapter_version_without_manifest_is_unchanged_and_with_manifest_adds_counts(store):
    plain = store.register_adapter_version("dev-a", 1, {"stage": "dpo"})
    assert set(plain) == {"version", "created_at", "stage", "source_job_id", "metrics", "promoted"}
    manifest = {"trained_row_ids": ["row-zzz1", "row-zzz2"], "heldout_row_ids": ["row-zzz3"],
                "manual_skip_row_ids": []}
    entry = store.register_adapter_version("dev-a", 2, {"stage": "grpo"}, manifest=manifest)
    assert entry["train_manifest"] == "v2/train_manifest.json"
    assert (entry["n_trained"], entry["n_heldout"], entry["n_manual_skip"]) == (2, 1, 0)
    assert "row-zzz" not in json.dumps(entry)  # counts only, no per-row ids in the registry line
    assert len(store.list_adapter_versions("dev-a")) == 2


# --- quick 261020-axq Task 2: three-state trained_in suffix --------------------------

_T_ABSENT = _row(1, "We froze the schema because one writer owns it.")                       # no field
_T_EMPTY = {**_row(2, "We pinned torch for the CUDA wheels."), "trained_in": []}
_T_TRAINED = {**_row(3, "We chose SQLite because it is zero-ops."), "trained_in": [4, 37, 12]}


def _list_line(txt, n):
    return next(l for l in txt.splitlines() if re.match(rf"^\s*{n}\. ", l))


def test_trained_suffix_three_states_by_field_presence():
    assert row_review._trained_suffix(_T_TRAINED) == "t37"      # non-empty -> t{max}
    assert row_review._trained_suffix(_T_EMPTY) == ""           # present-empty -> blank
    assert row_review._trained_suffix(_T_ABSENT) == "t?"        # ABSENT -> t?
    assert "trained_in" not in _T_ABSENT


@pytest.mark.parametrize("bad", [None, "row", 7, [], ["x"], [1, "2"], [True], {"trained_in": "4"},
                                 {"trained_in": None}, {"trained_in": 4}, {"trained_in": ["4"]},
                                 {"trained_in": [1.5]}])
def test_trained_suffix_is_total_failure_safe_and_never_blank_on_garbage(bad):
    out = row_review._trained_suffix(bad)
    assert out == "t?" and out != ""


def test_absent_trained_in_renders_t_question_not_blank():
    """Discriminating control: ABSENT renders `t?` (NOT blank) in BOTH surfaces and is
    distinct from the present-empty [] row, which renders blank."""
    txt = format_row_listing([_T_ABSENT, _T_EMPTY, _T_TRAINED])
    assert re.match(r"^1\. ok t\?  ", _list_line(txt, 1))                 # ABSENT -> t?
    assert re.match(r"^2\. ok  {2,}", _list_line(txt, 2))                 # [] -> blank, no t
    assert "t?" not in _list_line(txt, 2) and "t?" not in _list_line(txt, 3)
    assert re.match(r"^3\. ok t37  ", _list_line(txt, 3))                 # non-empty -> t{max}
    d_absent = row_review.format_row_detail(_T_ABSENT, 1, 3).splitlines()[0]
    d_empty = row_review.format_row_detail(_T_EMPTY, 2, 3).splitlines()[0]
    d_trained = row_review.format_row_detail(_T_TRAINED, 3, 3).splitlines()[0]
    assert d_absent.endswith("training history not recorded")
    assert d_empty.endswith("not yet trained")
    assert d_trained.endswith("trained in v37")
    assert d_absent != d_empty != d_trained


def test_list_rs_pruned_and_warn_markers_carry_the_suffix_and_stay_parseable():
    pruned = {**_row(4, "We froze it.", skipped=True), "trained_in": [4]}
    warn = _row(5, "Who owns the migration lock?")
    txt = format_row_listing([_T_TRAINED, pruned, warn], view="all")  # gio: pruned visible only under `all`
    shown = {int(i): m for i, m in SHOWN_RE.findall(txt)}
    assert shown == {1: "ok", 2: "pruned", 3: "warn question"}
    assert re.match(r"^2\. pruned t4  ", _list_line(txt, 2))      # orthogonal: skipped AND trained
    assert re.match(r"^3\. warn question t\?  ", _list_line(txt, 3))


def test_full_60_row_window_with_suffixes_fits_and_a_suffix_rendered():
    rows = [{**_row(i, f"statement number {i} about the schema."), "trained_in": [i % 7 + 1]}
            for i in range(1, 121)]
    txt = format_row_listing(rows, limit=row_review._LIST_MAX_N)
    assert len(txt) <= row_review._LIST_MAX_CHARS
    assert re.search(r"^\s*\d+\. ok t\d+  ", txt, re.M)           # mechanism RAN
    shown = [int(i) for i, _ in SHOWN_RE.findall(txt)]
    assert shown and shown[-1] == 120


def test_show_header_with_suffix_stays_under_the_discord_cap():
    big = {**_row(1, "c" * 1302), "trained_in": [60]}
    out = row_review.format_row_detail(big, 120, 128)
    assert len(out) <= row_review._LIST_MAX_CHARS
    assert out.splitlines()[0].endswith("trained in v60")


def test_legend_is_extended_by_exactly_one_line_and_the_old_one_is_verbatim():
    txt = format_row_listing([_T_ABSENT, _T_TRAINED])
    assert txt.count(LEGEND) == 1 and txt.count(row_review._TRAINED_LEGEND_LINE) == 1
    assert row_review._TRAINED_LEGEND_LINE == (
        "t60 = last trained into adapter v60; blank = considered but not trained; "
        "t? = trained-state not recorded yet.")
    lines = txt.splitlines()
    assert lines.index(row_review._TRAINED_LEGEND_LINE) == lines.index(LEGEND) + 1
    # the empty corpus adds NEITHER legend line, as before
    empty = format_row_listing([])
    assert LEGEND not in empty and row_review._TRAINED_LEGEND_LINE not in empty


def test_marker_vocabulary_and_prune_flow_unchanged_by_trained_in():
    # _marker is blind to trained_in: same marker with or without the field.
    for base in (_row(1, "We froze it because X."), _row(2, "Who owns it?"),
                 _row(3, "Your name is Jamy"), _row(4, "We froze it.", skipped=True)):
        assert row_review._marker({**base, "trained_in": [9]}) == row_review._marker(base)
        assert row_review._marker({**base, "trained_in": []}) == row_review._marker(base)


_GIO_GOLDEN_ZERO_PRUNED = '4 rows total, showing 1-4\n```\n1. ok t?  We froze the schema for reason 1 because one writer...\n2. ok t?  We froze the schema for reason 2 because one writer...\n3. ok t?  We froze the schema for reason 3 because one writer...\n4. ok t?  We froze the schema for reason 4 because one writer...\n```\n\nA row trains your twin only if it is a STATEMENT in your own words that answers the\nquestion you were asked -- one durable fact or decision, and the reason behind it.\nNot a question back at the twin. Not an instruction like "your name is Jamy".\nMarkers: ok = no detector fired, NOT "keep this"; warn = advice only (a question or instruction), nothing is auto-pruned.\nt60 = last trained into adapter v60; blank = considered but not trained; t? = trained-state not recorded yet.\nPrune the rest: /prune-rs 4 | undo: /unprune-rs 4 | see this again: /list-rs'
_GIO_GOLDEN_MIX_ALL = '12 rows total, showing 1-12\n```\n 1. pruned t?  We froze the schema for reason 1 because one writer...\n 2. pruned t?  We froze the schema for reason 2 because one writer...\n 3. pruned t?  We froze the schema for reason 3 because one writer...\n 4. pruned t?  We froze the schema for reason 4 because one writer...\n 5. pruned t?  We froze the schema for reason 5 because one writer...\n 6. pruned t?  We froze the schema for reason 6 because one writer...\n 7. pruned t?  We froze the schema for reason 7 because one writer...\n 8. pruned t?  We froze the schema for reason 8 because one writer...\n 9. ok t?      We froze the schema for reason 9 because one writer...\n10. ok t?      We froze the schema for reason 10 because one writer...\n11. ok t?      We froze the schema for reason 11 because one writer...\n12. ok t?      We froze the schema for reason 12 because one writer...\n```\n\nA row trains your twin only if it is a STATEMENT in your own words that answers the\nquestion you were asked -- one durable fact or decision, and the reason behind it.\nNot a question back at the twin. Not an instruction like "your name is Jamy".\nMarkers: ok = no detector fired, NOT "keep this"; warn = advice only (a question or instruction), nothing is auto-pruned.\nt60 = last trained into adapter v60; blank = considered but not trained; t? = trained-state not recorded yet.\nPrune the rest: /prune-rs 1 2 | undo: /unprune-rs 1 | see this again: /list-rs'


# --- quick task 261020-gio: hide pruned rows from /list-rs by default --------------------

_GIO_BODY_RE = re.compile(r"```\n(.*?)\n```", re.S)
_GIO_IDX_RE = re.compile(r"^\s*(\d+)\. ", re.M)


def _gio_zero_rows():
    return [_row(i, f"We froze the schema for reason {i} because one writer owns it.") for i in range(1, 5)]


def _gio_mix12():
    return [_row(i, f"We froze the schema for reason {i} because one writer owns it.", skipped=(i <= 8))
            for i in range(1, 13)]


def _gio_body(txt):
    return _GIO_BODY_RE.search(txt).group(1)


def _gio_corpus128():
    """122 pruned (oldest) + 6 active (newest); each target BEGINS with a delimited,
    zero-padded token [#NNNN] so no token is a substring of another."""
    return [_row(i, f"[#{i:04d}] We froze the schema because one writer owns it.", skipped=(i <= 122))
            for i in range(1, 129)]


def test_gio_zero_pruned_is_byte_identical_to_the_captured_baseline():
    rows = _gio_zero_rows()
    assert format_row_listing(rows) == _GIO_GOLDEN_ZERO_PRUNED
    # negative control: the golden is not vacuous -- a pruned row changes the default output
    assert format_row_listing([{**rows[0], "skipped": True}, *rows[1:]]) != _GIO_GOLDEN_ZERO_PRUNED


def test_gio_default_hides_pruned_and_keeps_original_indexes():
    rows = _gio_corpus128()
    txt = format_row_listing(rows)
    body = _gio_body(txt)
    assert len(txt) <= row_review._LIST_MAX_CHARS
    assert txt.splitlines()[0] == "128 rows total (122 pruned, hidden); showing 123-128"
    # negative control inside the same test: "pruned" is in the count line, never in the body
    assert "pruned" in txt.splitlines()[0] and "pruned" not in body
    printed = {int(i): line for i, line in
               ((m.group(1), l) for l in body.splitlines() for m in [_GIO_IDX_RE.match(l)] if m)}
    assert sorted(printed) == [123, 124, 125, 126, 127, 128]
    for k in range(1, 123):
        assert f"[#{k:04d}]" not in body
    # (a) the row printed at K is the real rows[K-1]
    for k in printed:
        assert f"[#{k:04d}]" in printed[k]
    # (b) renumber negative control: nothing printed in 1..6, naive rows[0] token absent
    naive = {k: rows[k - 1] for k in range(1, 7)}
    assert not any(k in printed for k in naive)
    assert "[#0001]" not in body


def test_gio_hidden_pruned_row_is_still_addressable_by_original_index(store):
    for r in _gio_corpus128():
        store.append_training_row("dev-a", r)
    listing = _run(handle_row_review_command("dev-a", "list", "", store=store))["text"]
    assert "[#0050]" not in listing  # hidden from the default view ...
    shown = _run(handle_row_review_command("dev-a", "show", "50", store=store))["text"]
    assert shown.startswith("Row 50/128") and "[#0050]" in shown  # ... but reachable by index
    assert store.list_training_rows("dev-a")[49]["skipped"] is True
    _run(handle_row_review_command("dev-a", "unprune", "50", store=store))
    assert store.list_training_rows("dev-a")[49]["skipped"] is False
    after = _run(handle_row_review_command("dev-a", "list", "", store=store))["text"]
    assert "[#0050]" in after  # unpruned -> now visible, still at original index 50
    assert after.splitlines()[0] == "128 rows total (121 pruned, hidden); showing 50-128"


def test_gio_list_all_reveals_pruned_byte_identical_to_todays_default():
    mix = _gio_mix12()
    assert format_row_listing(mix, view="all") == _GIO_GOLDEN_MIX_ALL
    # negative control: today's default is no longer the all-rows view
    assert format_row_listing(mix) != _GIO_GOLDEN_MIX_ALL
    pr = format_row_listing(mix, view="pruned")
    assert pr.splitlines()[0] == "12 rows total (8 pruned); showing 1-8"
    assert {int(i): m for i, m in SHOWN_RE.findall(pr)} == {i: "pruned" for i in range(1, 9)}
    # numeric limit is honoured on both reveal views
    assert [int(i) for i, _ in SHOWN_RE.findall(format_row_listing(mix, limit=3, view="all"))] == [10, 11, 12]
    assert [int(i) for i, _ in SHOWN_RE.findall(format_row_listing(mix, limit=3, view="pruned"))] == [6, 7, 8]


def test_gio_no_active_rows_points_to_list_all_and_does_not_raise():
    all_skipped = [_row(i, f"statement {i}.", skipped=True) for i in range(1, 6)]
    out = format_row_listing(all_skipped)
    assert isinstance(out, str) and "/list-rs all" in out and "5" in out and "```" not in out
    # pruned view on a zero-pruned corpus
    none = format_row_listing(_gio_zero_rows(), view="pruned")
    assert "none pruned" in none and "/list-rs" in none and "```" not in none
    # empty corpus unchanged
    assert format_row_listing([]).splitlines()[0] == "no training rows yet"
    # negative control: the same all-skipped corpus under `all` is a real listing
    assert "```" in format_row_listing(all_skipped, view="all")


def test_gio_active_view_sheds_oldest_active_and_fits_discord():
    long = "a durable decision about the schema freeze " * 6
    rows = [_row(i, f"[#{i:04d}] " + long, skipped=(i <= 10)) for i in range(1, 71)]
    txt = format_row_listing(rows, limit=row_review._LIST_MAX_N)
    assert len(txt) <= row_review._LIST_MAX_CHARS
    shown = [int(i) for i, _ in SHOWN_RE.findall(txt)]
    assert shown and shown[-1] == 70 and shown == list(range(shown[0], 71))  # strict suffix
    assert len(shown) < 60 and shown[0] > 11                               # shedding happened
    assert "pruned" not in _gio_body(txt)                                  # never a pruned row
    assert txt.splitlines()[0].startswith("70 rows total (10 pruned, hidden); showing ")


def test_gio_worked_example_never_cites_a_hidden_pruned_index():
    rows = [_row(1, "pruned one.", skipped=True), _row(2, "pruned two.", skipped=True),
            _row(3, "Who owns the lock?"), _row(4, "We froze it because X."),
            _row(5, "Your name is Jamy"), _row(6, "Another statement because Y.")]
    txt = format_row_listing(rows)
    shown = {int(i) for i, _ in SHOWN_RE.findall(txt)}
    assert shown == {3, 4, 5, 6}
    cited = [int(x) for x in LINE4_RE.search(txt).group(1).split()] + [int(LINE4_RE.search(txt).group(2))]
    assert cited and set(cited) <= shown and not (set(cited) & {1, 2})


@pytest.mark.parametrize("args", ["xyz", "0", "all xyz", "pruned 0", "all 5 6", "-3"])
def test_gio_bad_list_args_return_usage_never_raise(store, args):
    _seed(store, ["a statement.", "another statement."])
    out = _run(handle_row_review_command("dev-a", "list", args, store=store))
    assert isinstance(out["text"], str) and out["text"].startswith("usage:")


@pytest.mark.parametrize("args", ["", "2", "all", "pruned", "ALL 2", "pruned 50"])
def test_gio_good_list_args_return_a_listing(store, args):
    for r in [_row(1, "a statement.", skipped=True), _row(2, "another statement.")]:
        store.append_training_row("dev-a", r)
    out = _run(handle_row_review_command("dev-a", "list", args, store=store))["text"]
    assert not out.startswith("usage:") and "rows total" in out

