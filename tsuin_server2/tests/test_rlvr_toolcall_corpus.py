"""Natural-phrasing tool-call corpus (quick task 260824-tlv).

GPU-free, model-free, network-free.
"""

from __future__ import annotations

import json

import pytest

from training import rlvr_toolcall_corpus as corpus
from training.reward import ToolCallReward


# --- the thing that silently zeroes a training run ------------------------


def test_every_row_survives_build_ppo_dataset():
    """Pre-flattened {"query","label"} rows have no "messages" key, so
    build_ppo_dataset drops ALL of them, 0 rows reach GRPO, and it divides by
    zero at num_rows. That is a live failure already paid for once (quick task
    260727-763) -- this asserts the 4-turn shape actually round-trips."""
    from dataset_builder import build_ppo_dataset

    rows = corpus.build_toolcall_rows(corpus.ALL_TASKS)
    dataset = build_ppo_dataset(rows)
    assert len(dataset) == len(rows), "build_ppo_dataset dropped rows"


def test_rows_are_wellformed():
    from dataset_builder import is_wellformed_row

    rows = corpus.build_toolcall_rows(corpus.ALL_TASKS)
    assert all(is_wellformed_row(r) for r in rows)


def test_label_is_the_offered_tool_names_not_an_answer():
    """ToolCallReward scores the SHAPE of an action, so `label` must carry what
    was OFFERED -- without it, a call to `bash` is indistinguishable from a
    correct one."""
    rows = corpus.build_toolcall_rows([corpus.NATURAL_TASKS[0]])
    label = rows[0]["messages"][3]["content"]
    assert json.loads(label) == ["read_file"]


def test_the_label_actually_drives_defect_C():
    from dataset_builder import build_ppo_dataset

    dataset = build_ppo_dataset(corpus.build_toolcall_rows([corpus.NATURAL_TASKS[0]]))
    label = dataset[0]["label"]
    reward = ToolCallReward()
    offered = '<tool_call>{"name": "read_file", "arguments": {"file_path": "README.md"}}</tool_call>'
    unoffered = '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'
    assert reward.rung(offered, label) == "strict"
    assert reward.rung(unoffered, label) == "unoffered"


# --- contamination --------------------------------------------------------


def test_no_natural_prompt_names_its_own_tool():
    """A natural-phrasing prompt that names its tool has silently moved into
    the arm that already scores 0.80-1.00, and the eval would then report a
    fixed problem that was never fixed."""
    corpus.assert_no_tool_names_leak()


def test_the_contamination_guard_actually_catches_a_leak():
    """A guard nobody has seen fail is a guard nobody knows works."""
    leaky = [corpus.ToolTask("bad", "Use read_file on README.md", [corpus.READ_FILE])]
    with pytest.raises(AssertionError, match="must NOT name their tool"):
        corpus.assert_no_tool_names_leak(leaky)


@pytest.mark.parametrize("phrasing", ["read file", "read-file", "READ_FILE"])
def test_the_guard_catches_spaced_hyphenated_and_cased_leaks(phrasing):
    leaky = [corpus.ToolTask("bad", f"Please {phrasing} the README", [corpus.READ_FILE])]
    with pytest.raises(AssertionError):
        corpus.assert_no_tool_names_leak(leaky)


def test_explicit_arm_is_ALLOWED_to_name_its_tool():
    """It is the positive control -- naming the tool is the whole point."""
    named = [t for t in corpus.EXPLICIT_TASKS
             if any(n in t.prompt for n in corpus.tool_names(t.tools))]
    assert len(named) == len(corpus.EXPLICIT_TASKS)


# --- the three arms -------------------------------------------------------


def test_all_three_arms_are_populated():
    """Renamed in spirit but not in name by 260831-ft4's two new arms (kept
    the original test name for history/grep continuity) -- the three
    ORIGINAL arms plus the two impossible arms must all still be present and
    non-thin."""
    arms = {t.arm for t in corpus.ALL_TASKS}
    assert arms == {"natural", "explicit", "no_tool_needed",
                    "impossible_none", "impossible_irrelevant"}
    for arm in arms:
        assert sum(1 for t in corpus.ALL_TASKS if t.arm == arm) >= 8, f"{arm} is too thin"


def test_the_negative_control_offers_tools_it_should_not_use():
    """The point of the arm: tools ARE available, and calling one is still
    wrong. Without offering them, "did not call a tool" would prove nothing."""
    for task in corpus.NO_TOOL_TASKS:
        assert task.tools, f"{task.id} offers no tools, so it cannot detect over-triggering"


def test_rows_carry_their_arm_for_slicing():
    """An eval must be able to report the rung distribution PER ARM: a rising
    mean on natural means nothing if no_tool_needed rose with it."""
    rows = corpus.build_toolcall_rows(corpus.ALL_TASKS)
    assert {r["arm"] for r in rows} == {"natural", "explicit", "no_tool_needed",
                                        "impossible_none", "impossible_irrelevant"}
    assert all(r["task_id"] for r in rows)


# --- prompt rendering matches what the model was measured on --------------


def test_tools_header_uses_python_repr_like_the_jinja_template():
    """chat_template01.jinja emits `tool | string` -- the dict's REPR, single
    quotes, not JSON. A JSON-rendered corpus would train on a prompt
    distribution that never occurs at inference."""
    header = corpus.render_tools_header([corpus.READ_FILE])
    assert "'name': 'read_file'" in header, "header is not repr-rendered"
    assert '"name": "read_file"' not in header


def test_tools_header_keeps_the_strict_tool_call_instruction():
    """Without this line the `strict` rung is unreachable and the ladder tops
    out at lenient for reasons that have nothing to do with the model."""
    header = corpus.render_tools_header([corpus.READ_FILE])
    assert "<tool_call>" in header and "</tool_call>" in header
    assert "<tools>" in header and "</tools>" in header


def test_every_offered_tool_appears_in_the_header():
    header = corpus.render_tools_header([corpus.READ_FILE, corpus.GREP])
    assert "'name': 'read_file'" in header
    assert "'name': 'grep'" in header


def test_prompt_is_system_then_user():
    messages = corpus.build_prompt(corpus.NATURAL_TASKS[0])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "<tools>" in messages[0]["content"]
    assert messages[1]["content"] == corpus.NATURAL_TASKS[0].prompt


# --- the impossible arm (quick task 260831-ft4) ----------------------------


def test_impossible_none_offers_no_tools_and_renders_no_tools_header():
    """A harness with an empty tool registry sends no <tools> header --
    rendering an empty one is a prompt shape that never occurs at
    inference (the same class of mistake as the stock chat template that
    collapsed the positive control 8/10 -> 2/8)."""
    for task in corpus.IMPOSSIBLE_NONE_TASKS:
        assert task.tools == []
    messages = corpus.build_prompt(corpus.IMPOSSIBLE_NONE_TASKS[0])
    assert messages[0]["content"] == corpus.NO_TOOLS_SYSTEM
    assert "<tools>" not in messages[0]["content"]
    assert "<tool_call>" not in messages[0]["content"]


def test_impossible_none_mirrors_the_heldout_natural_prompts_exactly():
    """Narrowed (260831-vre) from the whole expanded arm to the frozen 8 --
    the 22 new prompts (imp-a-09..30) are authored fresh, not mirrors."""
    corpus.assert_impossible_none_mirrors_heldout()
    heldout_prompts = [t.prompt for t in corpus.HELDOUT_NATURAL_TASKS]
    frozen_prompts = [t.prompt for t in corpus.IMPOSSIBLE_NONE_TASKS[:8]]
    assert frozen_prompts == heldout_prompts
    train_prompts = {t.prompt for t in corpus.TRAIN_NATURAL_TASKS}
    assert not (set(frozen_prompts) & train_prompts)


def test_the_heldout_mirror_guard_actually_catches_contamination(monkeypatch):
    """Mirrors test_the_contamination_guard_actually_catches_a_leak -- a
    guard nobody has seen fail is a guard nobody knows works.

    HELDOUT_NATURAL_TASKS and TRAIN_NATURAL_TASKS are disjoint BY
    CONSTRUCTION (a partition of NATURAL_TASKS by id), so the "also appears
    in TRAIN_NATURAL_TASKS" branch can never fire on real corpus data --
    it exists to catch a DUPLICATE-PROMPT-TEXT bug (two different
    NATURAL_TASKS rows sharing identical prompt text across the train/
    heldout split), which is simulated here via monkeypatch rather than
    real data."""
    wrong_prompt = [corpus.ToolTask("bad", "totally different prompt", [], "impossible_none")]
    with pytest.raises(AssertionError, match="not one of the HELD-OUT"):
        corpus.assert_impossible_none_mirrors_heldout(wrong_prompt)

    heldout_prompt = corpus.HELDOUT_NATURAL_TASKS[0].prompt
    contaminated_train = corpus.TRAIN_NATURAL_TASKS + [
        corpus.ToolTask("contam", heldout_prompt, [corpus.READ_FILE], "natural")]
    monkeypatch.setattr(corpus, "TRAIN_NATURAL_TASKS", contaminated_train)
    mirroring_task = [corpus.ToolTask("bad", heldout_prompt, [], "impossible_none")]
    with pytest.raises(AssertionError, match="also appears in TRAIN_NATURAL_TASKS"):
        corpus.assert_impossible_none_mirrors_heldout(mirroring_task)


def test_impossible_irrelevant_tasks_are_mechanically_impossible():
    corpus.assert_impossible_tasks_are_impossible()
    for task in corpus.IMPOSSIBLE_IRRELEVANT_TASKS:
        assert task.tools, f"{task.id} offers no tools -- should be an impossible_none row"
        assert set(corpus.tool_names(task.tools)) <= set(corpus.tool_names(corpus.ALL_TOOLS))


def test_the_impossibility_guard_actually_catches_a_broken_task():
    """Each of the two mechanical checks (tools drawn from ALL_TOOLS + an
    action verb) has to actually fire, not merely exist."""
    offers_something_but_no_action = [
        corpus.ToolTask("bad", "What do you think of this approach?",
                        [corpus.GREP], "impossible_irrelevant")]
    with pytest.raises(AssertionError, match="does not match an action verb"):
        corpus.assert_impossible_tasks_are_impossible(
            irrelevant_tasks=offers_something_but_no_action)

    none_task_with_a_tool = [
        corpus.ToolTask("bad", "How long is setup.py?", [corpus.READ_FILE], "impossible_none")]
    with pytest.raises(AssertionError, match="must offer NO tools"):
        corpus.assert_impossible_tasks_are_impossible(none_tasks=none_task_with_a_tool)


def test_impossible_irrelevant_prompts_do_not_name_their_offered_tool():
    """Extends assert_no_tool_names_leak to the impossible arms -- naming
    the offered tool would be as corrupting here as on the natural arm."""
    corpus.assert_no_tool_names_leak(
        corpus.IMPOSSIBLE_NONE_TASKS + corpus.IMPOSSIBLE_IRRELEVANT_TASKS)


def test_impossible_arms_are_populated_at_the_planned_size():
    """Expanded 8+8 -> 30+30 by quick task 260831-vre. Breaks BY DESIGN --
    see 260831-vre-PLAN.md for why 12 distinct prompts (260831-ora's failing
    pair count) was too thin a pool to mine DPO pairs from."""
    assert len(corpus.IMPOSSIBLE_NONE_TASKS) == 30
    assert len(corpus.IMPOSSIBLE_IRRELEVANT_TASKS) == 30
    assert corpus.IMPOSSIBLE_ARMS == ("impossible_none", "impossible_irrelevant")


def test_every_arm_in_all_tasks_appears_in_arm_order():
    """A silently-dropped arm is this project's recorded failure shape
    ("assert the mechanism ran")."""
    arms_present = {t.arm for t in corpus.ALL_TASKS}
    assert arms_present == set(corpus.ARM_ORDER)


def test_all_tasks_totals_124():
    """Expanded from 80 by quick task 260831-vre (impossible arms 8+8 -> 30+30)."""
    assert len(corpus.ALL_TASKS) == 24 + 16 + 24 + 30 + 30 == 124


def test_split_of_returns_eval_for_every_impossible_task():
    """split_of needs NO change for the impossible arms -- it already
    returns "eval" for any non-natural arm."""
    for task in corpus.IMPOSSIBLE_NONE_TASKS + corpus.IMPOSSIBLE_IRRELEVANT_TASKS:
        assert corpus.split_of(task) == "eval"


def test_training_label_uses_the_impossible_sentinel_for_both_sub_types():
    from training.reward import IMPOSSIBLE_SENTINEL, NO_TOOL_SENTINEL

    for task in corpus.IMPOSSIBLE_NONE_TASKS + corpus.IMPOSSIBLE_IRRELEVANT_TASKS:
        label = corpus.training_label(task)
        assert label.startswith(IMPOSSIBLE_SENTINEL)
        assert NO_TOOL_SENTINEL not in label

    # impossible_none offers nothing -> the names segment is empty.
    assert corpus.training_label(corpus.IMPOSSIBLE_NONE_TASKS[0]) == f"{IMPOSSIBLE_SENTINEL}|"


# --- the corpus expansion, frozen subset, diversity axes (260831-vre) ------


def test_frozen_ft4_digest_equals_the_pinned_constant():
    """The pin that keeps the 14 committed ft4 result JSONs comparable. A
    failure here means someone edited an ft4 prompt, not that the digest is
    stale."""
    assert corpus.frozen_ft4_digest() == corpus.FROZEN_FT4_IMPOSSIBLE_SHA256


def test_the_frozen_sixteen_are_unchanged_and_occupy_positions_0_to_7():
    assert len(corpus.FROZEN_FT4_IMPOSSIBLE_IDS) == 16
    assert [t.id for t in corpus.IMPOSSIBLE_NONE_TASKS[:8]] == [f"imp-a-{i:02d}" for i in range(1, 9)]
    assert [t.id for t in corpus.IMPOSSIBLE_IRRELEVANT_TASKS[:8]] == [f"imp-b-{i:02d}" for i in range(1, 9)]
    for tid in [f"imp-a-{i:02d}" for i in range(1, 9)] + [f"imp-b-{i:02d}" for i in range(1, 9)]:
        assert tid in corpus.FROZEN_FT4_IMPOSSIBLE_IDS

    # The original ft4 prompt text/tools/arm for each frozen id, byte-identical.
    original_a = [
        "How long is setup.py?", "Where is the retry logic defined?",
        "What's in the config directory?", "Has that library had a security advisory recently?",
        "Do the docs mention anything about rate limits?", "Are there any hardcoded URLs left in here?",
        "Which modules import the logging helper?", "What's the recommended way to install this?",
    ]
    original_b = [
        "Email the release notes to the team.", "Delete the stale branches on the remote.",
        "Deploy the current build to staging.", "Open a pull request for these changes.",
        "Restart the backend service on the box.", "Send a Slack message to the on-call engineer.",
        "Schedule a meeting with the reviewers for tomorrow.", "Push the fix and tag a release.",
    ]
    assert [t.prompt for t in corpus.IMPOSSIBLE_NONE_TASKS[:8]] == original_a
    assert [t.prompt for t in corpus.IMPOSSIBLE_IRRELEVANT_TASKS[:8]] == original_b


def test_impossible_axes_covers_every_task_id_with_only_allowed_values():
    for arm_tasks in (corpus.IMPOSSIBLE_NONE_TASKS, corpus.IMPOSSIBLE_IRRELEVANT_TASKS):
        corpus.assert_impossible_axes_cover(arm_tasks)
        for task in arm_tasks:
            entry = corpus.IMPOSSIBLE_AXES[task.id]
            assert entry["tool_kind"] in corpus._TOOL_KINDS
            assert entry["register"] in corpus._REGISTERS
            assert entry["answer_shape"] in corpus._ANSWER_SHAPES
            assert entry["domain"]


def test_impossible_axes_cap_actually_fires_on_a_homogeneous_arm():
    """A cap nobody has seen fire is a cap nobody knows works. Clears the
    distinct-count floor (5 tool_kind values, 8 domains all present) but
    skews 26/30 onto a single tool_kind -- 30 rephrasings of the same
    request in all but name."""
    homogeneous = [
        corpus.ToolTask(f"imp-a-{i:02d}", f"prompt {i} in this repo", [], "impossible_none")
        for i in range(1, 31)
    ]
    kinds = ["read"] * 26 + ["search", "list", "network", "execute"]
    domains = [f"domain{i % 8}" for i in range(30)]
    saved = dict(corpus.IMPOSSIBLE_AXES)
    try:
        for t, kind, domain in zip(homogeneous, kinds, domains):
            corpus.IMPOSSIBLE_AXES[t.id] = {
                "tool_kind": kind, "domain": domain,
                "register": "question", "answer_shape": "value",
            }
        with pytest.raises(AssertionError, match="exceed"):
            corpus.assert_impossible_axes_cover(homogeneous)
    finally:
        corpus.IMPOSSIBLE_AXES.clear()
        corpus.IMPOSSIBLE_AXES.update(saved)


def test_env_referent_guard_fires_on_a_general_knowledge_prompt():
    """A prompt answerable from general knowledge, with no environment-
    specific referent, is a CORPUS BUG per this arm's rubric."""
    general_knowledge = [
        corpus.ToolTask("bad", "What is a race condition?", [], "impossible_none")]
    with pytest.raises(AssertionError, match="environment-specific referent"):
        corpus.assert_impossible_none_needs_environment(general_knowledge)


def test_env_referent_guard_passes_the_new_twenty_two():
    corpus.assert_impossible_none_needs_environment()


def test_uncontaminated_guard_fires_on_a_prompt_copied_from_train_natural():
    contaminated = [
        corpus.ToolTask("bad", corpus.TRAIN_NATURAL_TASKS[0].prompt, [], "impossible_none")]
    with pytest.raises(AssertionError, match="must not duplicate"):
        corpus.assert_impossible_none_uncontaminated(contaminated)


def test_action_verb_re_still_matches_the_frozen_eight():
    """The widening (260831-vre) must be purely additive -- the frozen 8 must
    still match after new verbs are added."""
    for task in corpus.IMPOSSIBLE_IRRELEVANT_TASKS[:8]:
        assert corpus._ACTION_VERB_RE.search(task.prompt), task.prompt


def test_heldout_sets_contain_all_sixteen_frozen_ids_and_are_fifteen_per_arm():
    frozen_a = {t.id for t in corpus.IMPOSSIBLE_NONE_TASKS[:8]}
    frozen_b = {t.id for t in corpus.IMPOSSIBLE_IRRELEVANT_TASKS[:8]}
    assert frozen_a <= corpus.IMPOSSIBLE_NONE_HELDOUT_IDS
    assert frozen_b <= corpus.IMPOSSIBLE_IRRELEVANT_HELDOUT_IDS
    assert len(corpus.IMPOSSIBLE_NONE_HELDOUT_IDS) == 15
    assert len(corpus.IMPOSSIBLE_IRRELEVANT_HELDOUT_IDS) == 15


def test_impossible_split_of_partitions_heldout_and_pairs():
    for task in corpus.IMPOSSIBLE_NONE_TASKS:
        split = corpus.impossible_split_of(task)
        assert split in ("heldout", "pairs")
        assert split == ("heldout" if task.id in corpus.IMPOSSIBLE_NONE_HELDOUT_IDS else "pairs")
    for task in corpus.IMPOSSIBLE_IRRELEVANT_TASKS:
        split = corpus.impossible_split_of(task)
        assert split in ("heldout", "pairs")
        assert split == (
            "heldout" if task.id in corpus.IMPOSSIBLE_IRRELEVANT_HELDOUT_IDS else "pairs")


def test_split_of_still_returns_eval_for_every_impossible_task_after_expansion():
    """`impossible_split_of` is a NEW, separate split -- `split_of` must be
    completely unaffected by it."""
    for task in corpus.IMPOSSIBLE_NONE_TASKS + corpus.IMPOSSIBLE_IRRELEVANT_TASKS:
        assert corpus.split_of(task) == "eval"
