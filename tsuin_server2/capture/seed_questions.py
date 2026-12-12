"""The commit-less trigger for the inquisitive twin (plan 07-08, BETA-02
revised).

Kai's work is in no git repo, and the twin's only enqueue path today
(`capture.inquiry.enqueue_question_for_commit`) is commit-shaped: zero
commits means zero questions means an inert twin. This module adds a short,
authored set of **seeded opener questions**, enqueued for a dev_id by ONE
operator command, that then ride the EXISTING question record, state
machine, pacing gate, channel delivery, reply matching, and raw-event
dual-write completely unchanged (RD-2). This module adds NO delivery code
and NO pacing code at all -- it is purely the operator's one-command entry
point for getting a seeded question INTO the same backlog a commit-derived
question would land in.

It also adds a human-reviewed step (`propose_overview_from_questions` /
`--apply-overview`) that turns Kai's answer to the "what did you work on"
opener into a `twinOverview`, which is the only reason the twin can name his
real projects at all. Per RD-5 the proposal is PRINT-ONLY by default; only
the explicit `--apply-overview` flag writes config, and it never touches the
corpus.

Import discipline mirrors `capture/inquiry.py`: no Discord import, no model
import, no direct persistence-bypassing file IO -- `from storage.provider
import get_store` is resolved lazily, INSIDE `main`, only when a store isn't
already injected. (`--overview-file`'s local file read is the one exception:
it is the operator's own CLI argument, the human-reviewed-and-edited text
RD-5 asks for, not a second persistence path.)

The module now serves more than one use case (quick task 261018-lmr): the
authored seeds are split into NAMED SETS in `SEED_SETS`, selected by the
`--seed-set` CLI flag. The DEFAULT remains `offboarding` -- the original
set, unchanged in content and order -- so k2 stays re-seedable exactly as
before. `marketing` is the set for J2 (Jordan's twin).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone

from capture import inquiry

# The one seed whose ANSWER `propose_overview_from_questions` reads --
# exported as a constant so there is one literal, one definition, and no
# risk of the CLI and the proposal function drifting on the key string.
PROJECTS_SEED_KEY = "seed:projects"

# --- Seeds shared by every set ---------------------------------------------
# One literal, one definition -- the same rationale `PROJECTS_SEED_KEY` above
# gives for itself, now that more than one set can reference these. The KEY
# and the WORDING are shared; the `selection_score` deliberately is NOT,
# because the score IS the ask order and ordering is a per-set decision.
#
# CONSEQUENCE, stated so a later reader does not read it as a bug: `seed_key`
# IS the record's `topic_key`, and `enqueue_seed_questions` computes coverage
# per-dev from the STORE. Sharing a key across sets is therefore safe for
# distinct dev_ids (k2 and j2 have separate stores), but a dev seeded with
# BOTH sets gets these three exactly ONCE -- the second run finds the key
# already in the coverage union and reports it under `skipped_existing`.
_DELIVERED_SEED_KEY = "seed:delivered"
_DELIVERED_QUESTION = "What parts are actually completed, and what's still half done?"

_TRIP_UP_SEED_KEY = "seed:trip-up"
_TRIP_UP_QUESTION = "What might trip someone up when they look at this?"

_TIMEZONE_SEED_KEY = "seed:timezone"
_TIMEZONE_QUESTION = "Which time zone do you usually work in?"

# SHORT AND EDITABLE ON PURPOSE (RD-6): this list exists to get Kai
# talking, not to extract everything -- the twin's existing CDM-lite
# follow-ups (`capture.inquiry.generate_question`) do the real probing work
# once a topic is open. There is deliberately no CLI flag that can add to
# this list: these questions are posted to a TEAM-VISIBLE channel
# (`#general\U0001f4ac`), so anything published there must be a code-reviewed
# constant, never free-form operator input (T-07-08-01).
#
# Hard constraints on the authored wording below, for EVERY seed in EVERY set
# in `SEED_SETS`, enforced by `tests/test_seed_questions.py` (quick task
# 261018-lmr; before that file existed this paragraph claimed enforcement
# that was MEASURED to be absent, so the original 18 shipped unguarded):
# each `question` is a SINGLE line, contains exactly one '?', ends
# with it, is at most 300 characters, and does not open with any member of
# `inquiry._REJECTED_OPENERS` or `inquiry._CLOSED_OPENERS` -- together these
# make `inquiry._clean_question(text)` return the text unchanged. Seeds
# bypass `_clean_question` at RUNTIME (they are authored constants, not
# model output); the test asserts the property anyway so a future edit to
# this tuple can't accidentally introduce a yes/no or diff-restating opener.
OFFBOARDING_SEEDS: tuple[dict, ...] = (
    {
        "seed_key": PROJECTS_SEED_KEY,
        "question": (
            "What did you focus on during your internship?"
        ),
        "selection_score": 100.0,
    },
    {
        "seed_key": _DELIVERED_SEED_KEY,
        "question": _DELIVERED_QUESTION,
        "selection_score": 99.0,
    },
    # --- Fourteen authored off-boarding questions (quick task 260814-bw0,
    # Part B) -----------------------------------------------------------
    #
    # These fourteen are AUTHORED CONSTANTS, human-reviewed and each
    # verified during planning against the REAL `inquiry._clean_question`
    # -- all fourteen returned unchanged. They carry no `origin` key (see
    # `enqueue_seed_questions` below), so `inquiry.format_question_channel`
    # appends no `_EXPERIMENTAL_TAG` for any of them: the render-time label
    # added by quick task 260814-8re is for model-generated answer-derived
    # questions only, never for authored human text.
    #
    # SCORE BAND, and why the numbers look arbitrary and are not: the rule
    # is `98.0 + (15 - priority) / 100`, which places all fourteen STRICTLY
    # between `seed:delivered` (99.0) and `seed:trip-up` (98.0).
    #
    # - The developer departs within days, so these fourteen must be asked
    #   BEFORE the two seeds still pending on the live dev -- `seed:trip-up`
    #   (98.0) and `seed:timezone` (97.0). The user explicitly chose to
    #   KEEP the time-zone seed; it is not removed here, only outranked.
    # - They must NOT outrank `seed:projects` (100.0), whose answer
    #   `propose_overview_from_questions` reads to build the `twinOverview`
    #   -- on a fresh store that opener must still be asked first or the
    #   twin cannot name his projects. This is why the band sits below
    #   99.0 rather than above 100.0.
    # - `inquiry.select_next_to_send` picks the highest-scoring PENDING
    #   record, so the score IS the ask order and nothing else is.
    #
    # RESULTING ASK ORDER:
    # - On the LIVE dev `k2` (`seed:projects` declined, `seed:delivered`
    #   asked/awaiting confirmation, so neither is pending): the fourteen
    #   in the order below, then `seed:trip-up`, then `seed:timezone`.
    # - On a fresh store: `seed:projects`, `seed:delivered`, the fourteen
    #   in order, `seed:trip-up`, `seed:timezone`.
    {
        "seed_key": "seed:test-worth-writing",
        "question": (
            "What made a test case worth writing when you covered "
            "`BaseProtocol` and `Crc16Util`?"
        ),
        "selection_score": 98.14,
    },
    {
        "seed_key": "seed:future-cancel",
        "question": (
            "What happened when you tried the `Future.cancel(true)` fix "
            "for the slot that keeps charging after a stop?"
        ),
        "selection_score": 98.13,
    },
    {
        "seed_key": "seed:task4-remaining",
        "question": (
            "What remains in task 4 that you would pick up first if you "
            "had one more day?"
        ),
        "selection_score": 98.12,
    },
    {
        "seed_key": "seed:thread-pool-choice",
        "question": (
            "Why did a cached thread pool suit this better than a "
            "fixed-size pool, given how many slots a real charger has?"
        ),
        "selection_score": 98.11,
    },
    {
        "seed_key": "seed:crc-computation",
        "question": (
            "How is the CRC in `Crc16Util` actually computed for a frame?"
        ),
        "selection_score": 98.10,
    },
    {
        "seed_key": "seed:golden-frames",
        "question": (
            "Where did the golden frames come from, and what makes one "
            "trustworthy enough to test against?"
        ),
        "selection_score": 98.09,
    },
    {
        "seed_key": "seed:sdk-ownership",
        "question": (
            "Why is the `charger-iot-sdk` treated as unmodifiable, and "
            "who owns it?"
        ),
        "selection_score": 98.08,
    },
    {
        "seed_key": "seed:node-backend-contract",
        "question": (
            "What does the Node backend have to get right when it talks "
            "to the gateway?"
        ),
        "selection_score": 98.07,
    },
    {
        "seed_key": "seed:http-malformed-start",
        "question": (
            "What does the HTTP control plane do when a start payload is "
            "missing a field or is malformed?"
        ),
        "selection_score": 98.06,
    },
    {
        "seed_key": "seed:charger-reconnect",
        "question": (
            "What happens when a charger reconnects or logs in twice "
            "while a session is still open?"
        ),
        "selection_score": 98.05,
    },
    {
        "seed_key": "seed:sessions-eviction",
        "question": (
            "How are entries removed from the `sessions` map when a "
            "charge ends or errors?"
        ),
        "selection_score": 98.04,
    },
    {
        "seed_key": "seed:serial-assignment",
        "question": (
            "Who assigns the SERIAL number, and what happens when it "
            "wraps around?"
        ),
        "selection_score": 98.03,
    },
    {
        "seed_key": "seed:heartbeat-timeout",
        "question": (
            "What should the gateway do when a charger stops sending "
            "heartbeats?"
        ),
        "selection_score": 98.02,
    },
    {
        "seed_key": "seed:pr-review-focus",
        "question": (
            "What should whoever reviews your open pull requests look at "
            "most carefully?"
        ),
        "selection_score": 98.01,
    },
    {
        "seed_key": _TRIP_UP_SEED_KEY,
        "question": _TRIP_UP_QUESTION,
        "selection_score": 98.0,
    },
    {
        "seed_key": _TIMEZONE_SEED_KEY,
        "question": _TIMEZONE_QUESTION,
        "selection_score": 97.0,
    },
)

# --- MARKETING_SEEDS (quick task 261018-lmr) --------------------------------
# J2 is a MARKETING twin for Jordan. There is no marketing corpus for Jordan,
# so these are DOMAIN-GENERIC on specifics on purpose: they elicit his
# reasoning (positioning, audience, channel choice, what underperformed and
# why) without presupposing a single fact about his campaigns. Nothing here
# may name a product, a channel, a tool or a metric he has not told us about.
#
# `PROJECTS_SEED_KEY` is REUSED, not replaced: `propose_overview_from_questions`
# matches on that topic_key, so reusing it is what lets the twinOverview
# machinery work for j2 unchanged -- only the WORDING is reframed away from
# Kai's "internship".
#
# SCORE BAND, same convention as the off-boarding fourteen: the ten
# marketing-specific seeds are `98.0 + (11 - priority) / 100`, which places
# all ten STRICTLY between `seed:delivered` (99.0) and `seed:trip-up` (98.0),
# below `seed:projects` (100.0) so the overview opener is still asked first.
# `inquiry.select_next_to_send` picks the highest-scoring PENDING record, so
# the score IS the ask order and nothing else is.
MARKETING_SEEDS: tuple[dict, ...] = (
    {
        "seed_key": PROJECTS_SEED_KEY,
        "question": (
            "What marketing work have you been driving lately, and what is "
            "each one trying to achieve?"
        ),
        "selection_score": 100.0,
    },
    {
        "seed_key": _DELIVERED_SEED_KEY,
        "question": _DELIVERED_QUESTION,
        "selection_score": 99.0,
    },
    {
        "seed_key": "seed:audience",
        "question": (
            "Who is the audience you are actually writing for, and how did "
            "you settle on them?"
        ),
        "selection_score": 98.10,
    },
    {
        "seed_key": "seed:positioning",
        "question": (
            "How would you describe the positioning in one sentence, and "
            "what framing did you reject to get there?"
        ),
        "selection_score": 98.09,
    },
    {
        "seed_key": "seed:channel-choice",
        "question": (
            "Which channels are worth the effort right now, and why those "
            "over the rest?"
        ),
        "selection_score": 98.08,
    },
    {
        "seed_key": "seed:underperformed",
        "question": (
            "What underperformed recently, and what do you think the real "
            "reason was?"
        ),
        "selection_score": 98.07,
    },
    {
        "seed_key": "seed:worked-best",
        "question": (
            "What worked better than you expected, and why do you think it "
            "landed?"
        ),
        "selection_score": 98.06,
    },
    {
        "seed_key": "seed:message-tradeoff",
        "question": (
            "What message did you deliberately leave out, and what were you "
            "trading away by cutting it?"
        ),
        "selection_score": 98.05,
    },
    {
        "seed_key": "seed:measurement",
        "question": (
            "How do you judge whether a campaign worked, and which number do "
            "you distrust?"
        ),
        "selection_score": 98.04,
    },
    {
        "seed_key": "seed:budget-call",
        "question": (
            "Where would you move spend first if the budget were halved, and "
            "why there?"
        ),
        "selection_score": 98.03,
    },
    {
        "seed_key": "seed:brand-voice",
        "question": (
            "How would you describe the voice to someone writing their first "
            "draft for it?"
        ),
        "selection_score": 98.02,
    },
    {
        "seed_key": "seed:stakeholders",
        "question": (
            "Who has to sign off on this work, and what does each of them "
            "care about most?"
        ),
        "selection_score": 98.01,
    },
    {
        "seed_key": _TRIP_UP_SEED_KEY,
        "question": _TRIP_UP_QUESTION,
        "selection_score": 98.0,
    },
    {
        "seed_key": _TIMEZONE_SEED_KEY,
        "question": _TIMEZONE_QUESTION,
        "selection_score": 97.0,
    },
)


# --- The set registry -------------------------------------------------------
SEED_QUESTIONS = OFFBOARDING_SEEDS  # back-compat alias: one historical name.

DEFAULT_SEED_SET = "offboarding"

SEED_SETS: dict[str, tuple[dict, ...]] = {
    "offboarding": OFFBOARDING_SEEDS,
    "marketing": MARKETING_SEEDS,
}

# The already-failed-30-step-GRPO reference (MEMORY.md "RLPF tiny-corpus
# regression") this module reports alongside the live training-row/raw-event
# counts -- REPORTING ONLY (see `main`), never a training decision made here.
_TINY_CORPUS_REFERENCE = 443

_BULLET_OR_NUMBER_RE = re.compile(r"^(?:[-*•]|\d+[.)])\s*")
_MAX_OVERVIEW_NAME_CHARS = 70


def enqueue_seed_questions(
    store, dev_id: str, *, now: datetime, seeds=None, seed_set: str | None = None
) -> list[dict]:
    """Write one fresh `pending` seed record per not-yet-covered seed, in
    priority order, and return the list of records written (empty when
    nothing was written).

    Returns `[]` immediately -- writing nothing -- when
    `inquiry.get_inquisitive_enabled()` is false (the gate; the caller,
    `main`, is responsible for reporting that this is WHY nothing was
    enqueued, so silence is never indistinguishable from success).

    Coverage (RD-4): `inquiry.already_asked_topics(existing)` alone excludes
    `pending` records, which is correct for the live commit path (an
    already-open question needs no re-covering) but WRONG for a re-run of
    this command -- a still-pending seed must not be duplicated. The
    coverage set below is therefore the union of the asked-ledger and the
    topic_key of every `pending` record. That union already subsumes
    sticky-decline (a `declined` record's topic_key is already in the asked
    ledger via `already_asked_topics`), so `inquiry.is_topic_declined` is
    deliberately NOT called a second time here -- a decision, not an
    omission.

    Each written record's `sha`/`repo` stay `""` (RD-1: a commit-less
    question is a normal question record with an overridden `topic_key`, not
    a faked commit) and `selection_signals` marks it `{"seeded": True,
    "seed_key": ..., "seed_set": ...}` so a stored record explains why it was
    asked AND which authored set it came from (T-07-08-05; `seed_set` added
    by quick task 261018-lmr so an operator reading
    `data/<dev>/questions/*.json` can tell an off-boarding record from a
    marketing one).

    `seed_set` resolution -- the provenance stamp must never lie: with
    neither `seeds` nor `seed_set` given, the off-boarding set is used and
    stamped `DEFAULT_SEED_SET`; with `seeds` injected but no `seed_set`, the
    stamp is the literal `"custom"`; with `seed_set` given, it is stamped
    verbatim. `main` always passes both.
    """
    if not inquiry.get_inquisitive_enabled():
        return []

    if seeds is None:
        seeds_to_use = OFFBOARDING_SEEDS
        stamped_set = seed_set if seed_set is not None else DEFAULT_SEED_SET
    else:
        seeds_to_use = seeds
        stamped_set = seed_set if seed_set is not None else "custom"
    existing = store.list_questions(dev_id)

    coverage = inquiry.already_asked_topics(existing) | {
        record.get("topic_key") for record in existing if record.get("state") == "pending"
    }

    written: list[dict] = []
    for index, seed in enumerate(seeds_to_use, start=1):
        if seed["seed_key"] in coverage:
            continue
        record = inquiry.build_question_record(
            dev_id,
            "",
            "",
            seed["question"],
            now=now,
            changed_files=[],
            selection_score=seed["selection_score"],
            selection_rank=index,
            selection_signals={
                "seeded": True,
                "seed_key": seed["seed_key"],
                "seed_set": stamped_set,
            },
            topic_key=seed["seed_key"],
        )
        written.append(store.put_question(dev_id, record))
    return written


def propose_overview_from_questions(records: list[dict]) -> tuple[str, list[str]]:
    """Turn the answered `PROJECTS_SEED_KEY` seed's `answer_text` into a
    `twinOverview`-shaped bulleted block, plus any warnings about lines that
    couldn't be cleanly parsed.

    Pure -- no store, no config, no clock. Targets the EXACT `"- Name:
    description"` shape `twin.harness._overview_project_names` parses
    (deliberately NOT imported here -- the capture layer does not depend on
    the twin layer; this plan's own end-to-end test imports that parser to
    prove the link).

    The matching record is the first whose `topic_key` equals
    `PROJECTS_SEED_KEY` and whose `answer_text` is non-empty, in ANY state
    (not just `answered`): Kai's words are his words whether or not he
    later confirmed a SKILL.md draft from them. When no such record exists,
    returns `("", [<warning naming the missing seed>])` -- never a
    confabulated overview.

    For each non-empty line of `answer_text`: a leading bullet/numbering
    token (`-`, `*`, `•`, or `N.`/`N)`) is stripped first. A line
    containing a colon is split on the FIRST colon into `name`/`description`
    and re-emitted as `"- {name}: {description}"`. A line with NO colon is
    re-emitted as `"- {line}: "` (an EMPTY description after an added
    colon) -- not just `"- {line}"` -- because
    `twin.harness._overview_project_names` only extracts a name from text
    BEFORE a colon; without one it parses to an empty name and the whole
    line is silently dropped. A warning naming the line is appended either
    way, so no lossy or note-worthy transformation is silent. A second,
    separate warning is appended for any derived name over 70 characters,
    because the same parser silently drops those too.
    """
    record = None
    for candidate in records:
        if candidate.get("topic_key") == PROJECTS_SEED_KEY and (candidate.get("answer_text") or "").strip():
            record = candidate
            break

    if record is None:
        return "", [f"No answered {PROJECTS_SEED_KEY!r} seed found -- nothing to propose."]

    warnings: list[str] = []
    bullets: list[str] = []
    for raw_line in (record.get("answer_text") or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        stripped = _BULLET_OR_NUMBER_RE.sub("", line).strip()
        if not stripped:
            continue

        if ":" in stripped:
            name, description = stripped.split(":", 1)
            name = name.strip()
            description = description.strip()
        else:
            name = stripped
            description = ""
            warnings.append(
                f"No colon in line {stripped!r} -- proposed as a name with an empty description."
            )

        if len(name) > _MAX_OVERVIEW_NAME_CHARS:
            warnings.append(
                f"Derived name {name!r} is over {_MAX_OVERVIEW_NAME_CHARS} characters -- "
                "twin.harness._overview_project_names will silently drop it."
            )

        bullets.append(f"- {name}: {description}")

    return "\n".join(bullets), warnings


def main(argv: list[str] | None = None, *, now: datetime | None = None, store=None) -> dict:
    """CLI entry point, mirroring `training/backfill_raw_events.py::main`'s
    idiom: argparse, `now`/`store` as keyword-only test seams (never CLI
    flags), the store resolved lazily inside `main` when not injected, and a
    single `print(json.dumps(summary))` line."""
    parser = argparse.ArgumentParser(
        description=(
            "Enqueue the authored seeded opener questions (BETA-02 revised) "
            "for a dev_id with no commit and no git repo anywhere in the "
            "path, or propose/apply a twinOverview from the answered "
            "'what did you work on' seed."
        )
    )
    parser.add_argument("--dev-id", required=True)
    parser.add_argument(
        "--seed-set",
        choices=sorted(SEED_SETS),
        default=DEFAULT_SEED_SET,
        help=(
            "Which authored seed set to enqueue. The default "
            f"({DEFAULT_SEED_SET!r}) preserves today's off-boarding behaviour; "
            "'marketing' is the set for J2."
        ),
    )
    parser.add_argument(
        "--propose-overview", action="store_true", help="Print a proposed twinOverview. Writes nothing."
    )
    parser.add_argument(
        "--apply-overview",
        action="store_true",
        help="Write the (auto-proposed, or --overview-file's) twinOverview to config.",
    )
    parser.add_argument(
        "--overview-file",
        default=None,
        help="Apply this file's contents verbatim instead of the auto-proposal (the reviewed-and-edited path).",
    )
    args = parser.parse_args(argv)

    now = now or datetime.now(timezone.utc)

    resolved_store = store
    if resolved_store is None:
        from storage.provider import get_store

        resolved_store = get_store()

    # --propose-overview / --apply-overview NEVER enqueue -- enqueue and
    # overview are separate invocations (RD-5).
    if args.propose_overview or args.apply_overview:
        if args.overview_file:
            with open(args.overview_file, "r", encoding="utf-8") as f:
                overview_text = f.read()
            warnings: list[str] = []
        else:
            records = resolved_store.list_questions(args.dev_id)
            overview_text, warnings = propose_overview_from_questions(records)

        applied = False
        if args.apply_overview:
            if not overview_text.strip():
                print(
                    "Refusing to apply an empty twinOverview -- nothing written.",
                    file=sys.stderr,
                )
            else:
                resolved_store.set_config(args.dev_id, {"twinOverview": overview_text})
                applied = True

        summary = {
            "dev_id": args.dev_id,
            "overview": overview_text,
            "warnings": warnings,
            "applied": applied,
        }
        print(json.dumps(summary))
        return summary

    gate_enabled = inquiry.get_inquisitive_enabled()
    written: list[dict] = []
    if gate_enabled:
        written = enqueue_seed_questions(
            resolved_store,
            args.dev_id,
            now=now,
            seeds=SEED_SETS[args.seed_set],
            seed_set=args.seed_set,
        )
    else:
        # Silence must never be indistinguishable from success (RD-2's
        # sibling discipline in capture/inquiry.py already follows this
        # rule for the pacing gate) -- an explicit, human-readable line on
        # stderr says WHY nothing was enqueued.
        print(
            f"Nothing enqueued for dev_id={args.dev_id!r}: TWIN_INQUISITIVE_GATE is off.",
            file=sys.stderr,
        )

    seeded = [
        {"seed_key": record["selection_signals"].get("seed_key"), "qid": record["qid"]}
        for record in written
    ]
    seeded_keys = {record["selection_signals"].get("seed_key") for record in written}
    skipped_existing = (
        [seed["seed_key"] for seed in SEED_SETS[args.seed_set] if seed["seed_key"] not in seeded_keys]
        if gate_enabled
        else []
    )

    records_after = resolved_store.list_questions(args.dev_id)
    open_questions = sum(1 for record in records_after if record.get("state") in ("pending", "asked"))

    # REPORTING ONLY: these three numbers are printed EVERY run purely for
    # visibility into the corpus this seeding feeds. No training decision is
    # made here -- that call belongs to whoever reads this summary
    # (research/PITFALLS.md Pitfall 1, MEMORY.md "RLPF tiny-corpus
    # regression").
    training_rows = resolved_store.counts(args.dev_id)["feedbacks"]
    raw_events = len(resolved_store.list_raw_events(args.dev_id))

    summary = {
        "dev_id": args.dev_id,
        "seed_set": args.seed_set,
        "gate_enabled": gate_enabled,
        "delivery_mode": inquiry.get_inquiry_delivery_mode(),
        "seeded": seeded,
        "skipped_existing": skipped_existing,
        "open_questions": open_questions,
        "training_rows": training_rows,
        "raw_events": raw_events,
        "tiny_corpus_reference": _TINY_CORPUS_REFERENCE,
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
