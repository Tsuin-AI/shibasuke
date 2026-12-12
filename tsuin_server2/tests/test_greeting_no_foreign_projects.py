"""The greeting must never name another developer's projects.

Regression test for cross-developer leakage found on the live customer twin
during the AWS->GCP migration: the greeting short-circuit interpolated the
right *name* but carried Shibasuke's project list as a string literal, so Alex's
twin greeted her teammates with "Ask me about Alex's work -- the demo-sim agent
simulation, the Vextra startup, or the reinforcement-learning projects".
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from twin import harness  # noqa: E402


ALEX_OVERVIEW = (
    "Alex - founder and CEO of Tsuin AI. Her real projects and work:\n\n"
    "- Tsuin AI: per-developer AI Twins that preserve a developer's reasoning.\n"
    "- Mobile app: a Tsuin mobile app launching in September 2026.\n"
    "- Adapter serving: one base model, per-developer LoRA adapters swapped by name.\n"
    "- Concurrency model: why model mutation is serialized under a lock.\n"
)

# Names belonging to a DIFFERENT developer (S2/Shibasuke). None may ever appear in
# another developer's greeting.
FOREIGN = ["demo-sim", "vextra", "reinforcement-learning projects", "space invaders"]


class _Store:
    def __init__(self, cfg):
        self._cfg = cfg

    def get_config(self, dev_id):
        return self._cfg


def test_overview_names_are_parsed():
    names = harness._overview_project_names(ALEX_OVERVIEW)
    assert names == ["Tsuin AI", "Mobile app", "Adapter serving",
                     "Concurrency model"], names


def test_greeting_uses_own_projects_and_no_foreign_ones():
    """With an overview present the greeting names THIS developer's projects."""
    src = _greeting_text(_Store({"twinOverview": ALEX_OVERVIEW}))
    low = src.lower()
    for bad in FOREIGN:
        assert bad not in low, f"greeting leaked a foreign project: {bad!r} in {src!r}"
    assert "Tsuin AI" in src, src


def test_greeting_without_overview_names_no_projects():
    """No overview => invite the question, never fall back to someone else's work."""
    src = _greeting_text(_Store({}))
    low = src.lower()
    for bad in FOREIGN:
        assert bad not in low, f"greeting leaked a foreign project: {bad!r} in {src!r}"


def _greeting_branch_code():
    """Source where the greeting text and its selection logic live.

    Covers BOTH the ``_GREET_TEMPLATES`` table (where the localized greeting
    strings now live, after the greeting was moved behind per-language
    templates) AND the greeting short-circuit branch that selects from it. A
    hardcoded project literal could hide in either, so both are scanned.

    Anchored on CODE, not on a comment: an earlier version keyed off a string
    that lived only in a comment and was removed by the comment filter, so the
    slice silently went empty and the check passed vacuously. A later version
    sliced only the branch and anchored on the greeting literal "Hi! I'm",
    which the localization refactor moved into ``_GREET_TEMPLATES`` -- so the
    anchor drifted out of the slice and the self-check (correctly) tripped.
    Both regions are included here so the anchor is stable again.
    """
    path = os.path.join(os.path.dirname(__file__), "..", "twin", "harness.py")
    with open(path) as fh:
        lines = fh.readlines()

    def _slice(start_pred, end_pred):
        start = end = None
        for i, line in enumerate(lines):
            if start is None and start_pred(line):
                start = i
            elif start is not None and end_pred(line):
                end = i
                break
        assert start is not None and end is not None and end > start, \
            "could not locate a greeting region in harness.py"
        return lines[start:end]

    # The localized greeting string table: `_GREET_TEMPLATES = {` ... up to its
    # closing brace at column 0 (inner dicts close with an indented `},`).
    templates = _slice(lambda l: "_GREET_TEMPLATES = {" in l,
                       lambda l: l.rstrip() == "}")
    # The short-circuit branch that selects a template and fills in the list.
    branch = _slice(lambda l: '_norm = ""' in l,
                    lambda l: "_LIST_PROJECTS_RE" in l)

    body = templates + branch
    # Comments may legitimately describe the old bug; only code is asserted on.
    return "".join(l for l in body if not l.lstrip().startswith("#"))


def test_source_has_no_hardcoded_project_literals():
    """The foreign literals must not exist in the greeting branch's CODE."""
    branch = _greeting_branch_code().lower()
    # Self-check: if the anchors ever drift so this slice goes empty, the
    # assertions below would pass for the wrong reason.
    assert "hi! i'm" in branch, "greeting branch slice did not capture the greeting"
    for bad in FOREIGN:
        assert bad not in branch, f"greeting branch still hardcodes {bad!r}"


def _greeting_text(store):
    """Reproduce the greeting branch exactly as harness.py builds it."""
    name = "Alex"
    projects = harness._overview_project_names(
        ((store.get_config("demo-dev") or {}).get("twinOverview") or ""))
    if projects:
        shown = projects[:3]
        listed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + f", or {shown[-1]}"
        return f"Hi! I'm {name}'s twin. Ask me about {name}'s work — {listed}."
    return (f"Hi! I'm {name}'s twin. I'm still in the pre-school phase -- I need "
            f"more training before I'm useful. Ask {name} to answer my questions "
            f"and I'll get there.")


if __name__ == "__main__":
    test_overview_names_are_parsed()
    test_greeting_uses_own_projects_and_no_foreign_ones()
    test_greeting_without_overview_names_no_projects()
    test_source_has_no_hardcoded_project_literals()
    print("ALL GREETING TESTS PASSED")


# --------------------------------------------------------------------------
# The tests below call the REAL greeting path. Everything above this line
# either calls a real helper (`_overview_project_names`) or scans the real
# source; `_greeting_text` alone REIMPLEMENTS the message, and that is the
# gap these close.
#
# Why it mattered: on 2026-10-18 the no-overview greeting was changed from
# "Ask me about X's work and the reasoning behind it" to the pre-school
# message, and NOTHING in this file would have failed -- `_greeting_text`
# asserts against its own copy. This file had already been fixed once for
# being vacuous (see `_greeting_branch_code`'s docstring); that was a
# recurrence of the same failure mode, not a one-off.
#
# `store = get_store()` is module-level in harness, so monkeypatching
# `harness.get_store` reaches the real short-circuit. The greeting returns
# before any retrieval or model call, so no model is needed.
# --------------------------------------------------------------------------

import asyncio  # noqa: E402

PRESCHOOL_MARKER = "pre-school phase"


def _real_greeting(cfg, monkeypatch_target="demo-dev"):
    """Drive the REAL handle_question greeting short-circuit."""
    store = _Store(cfg)
    original = harness.get_store
    harness.get_store = lambda *a, **k: store
    try:
        answer, _emoji, _label, sources = asyncio.run(
            harness.handle_question(monkeypatch_target, "hi")
        )
    finally:
        harness.get_store = original
    return answer, sources


def test_real_greeting_without_overview_says_preschool():
    """No overview => say pre-school honestly, do NOT invite questions."""
    answer, sources = _real_greeting({"twinOverview": ""})
    assert PRESCHOOL_MARKER in answer, answer
    assert sources == []
    # The overclaim that was live on j2 must be gone.
    assert "Ask me about" not in answer, answer
    # It must still tell the reader what unblocks it.
    assert "answer my questions" in answer, answer


def test_real_greeting_with_overview_still_names_own_projects():
    """A twin that HAS an overview is unchanged -- it still names its work."""
    answer, _sources = _real_greeting({"twinOverview": ALEX_OVERVIEW})
    assert "Tsuin AI" in answer, answer
    assert PRESCHOOL_MARKER not in answer, answer
    for bad in FOREIGN:
        assert bad not in answer.lower(), answer


def test_real_greeting_without_overview_leaks_no_foreign_projects():
    """The original regression, now asserted on the REAL path."""
    answer, _sources = _real_greeting({"twinOverview": ""})
    for bad in FOREIGN:
        assert bad not in answer.lower(), answer


def test_source_no_longer_carries_the_old_overclaim():
    """NEGATIVE CONTROL for the above: prove the old string is really gone.

    Without this, `test_real_greeting_without_overview_says_preschool` could
    pass against a harness that emitted BOTH messages on different paths.
    """
    path = os.path.join(os.path.dirname(__file__), "..", "twin", "harness.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "reasoning behind it." not in src, (
        "the pre-school change left the old overclaim in harness.py"
    )
    assert PRESCHOOL_MARKER in src
