"""The inquisitive twin: after a consent-gated commit lands, ask Shibasuke ONE
grounded "why" question on Discord, and -- only on his explicit yes -- file
the confirmed answer as a skill (quick task 260809-ajk).

This module is the policy core: pure decisions over question records plus
CorpusStore calls. No Discord import at module level (the delivery half
resolves `twin.discord_bots.send_dm` lazily, function-level, inside
`deliver_due_questions`/`handle_owner_reply`), no model import at module
level (`capture.inference.generate_completion` is resolved the same way
inside `generate_question`), and no direct file IO -- every persistence call
goes through the injected CorpusStore (D-15/D-16).

State machine (exactly five states, no sixth):
    pending -> asked -> answered | declined | expired
A terminal state (answered/declined/expired) has NO outgoing edges. The
"awaiting confirmation" step -- the developer has answered, the twin has
drafted a SKILL.md and DM'd it back, and the developer must now say an exact
"yes" -- is deliberately NOT a sixth state. It is encoded as a DERIVED
sub-condition of `asked`: an `asked` record that already carries both
`answer_text` and `draft_markdown` is awaiting confirmation
(`is_awaiting_confirmation`). This choice is documented here so a later
reader sees a decision, not a missing state.

Ground truth chokepoint (T-ajk-01): the ONLY call to `store.write_skill` in
this module sits behind `is_explicit_confirmation`, an EXACT whole-string
match against a small frozenset -- never a substring match. "yes but rename
it" is NOT a confirmation (unchanged), and as of quick task 260814-6qr it is
not a decline either -- it is AMBIGUOUS, and ambiguity leaves the draft
exactly as it is: not filed, not dropped, still open and awaiting an exact
"yes" or an exact "no" (see `_CONFIRM_AMBIGUOUS_REASK`, bounded at
`_CONFIRM_REASK_MAX` re-asks before falling back to a decline). Ambiguity is
still default-deny in the direction that matters: nothing that is not an
exact confirmation ever reaches `store.write_skill`.

Channel delivery (quick task 260812-iv5): behind the single
`get_inquiry_delivery_mode() == "channel"` knob (default "dm", so nothing
here changes for any twin that doesn't set TWIN_DISCORD_DELIVERY), questions
are posted to a named Discord channel instead of a DM, and answers/
confirmations are accepted from that same channel. This extends, rather than
replaces, the ground-truth chokepoint above: in channel mode the entire
`is_awaiting_confirmation` branch additionally requires the incoming message
to be an explicit Discord REPLY to one of the twin's own messages for that
record (`match_question_by_message_id` against `channel_message_ids`) --
an ambient "yes" addressed to someone else in a public channel must neither
file the draft nor drop it, so the whole branch is gated, not just the "yes"
comparison. Accepted noise (deliberate): while a question is open, any
owner-authored message in the target channel is routed to the answer path,
so an unrelated remark can produce a DRAFT -- this is recoverable because
nothing reaches the corpus without that reply-gated explicit yes.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone

from capture.config import (
    get_dev_display_name,
    get_inquiry_daily_budget,
    get_inquiry_delivery_mode,
    get_inquiry_blurb_grace_messages,
    get_inquiry_blurb_grace_minutes,
    get_inquiry_intro_enabled,
    get_inquiry_intro_min_messages,
    get_inquiry_rlpf_blurb_enabled,
    get_inquiry_max_open,
    get_inquiry_max_reasks,
    get_inquiry_turn_taking_enabled,
    get_inquisitive_enabled,
    get_raw_events_enabled,
    is_quiet_hours,
)
# capture.raw_event is pure (no CorpusStore import, no model import) so
# importing it at module top does not violate this module's lazy-import
# discipline, which exists specifically to keep Discord and the model out
# of import time.
from capture.raw_event import assert_raw_event_shape, build_raw_event, deterministic_event_id
from capture.skill_draft import (
    append_verbatim_answer,
    compose_skill_markdown,
    parse_skill_frontmatter,
    resolve_frontmatter_fields,
)
from capture.skill_validate import validate_skill_frontmatter

# --- Channel delivery (quick task 260812-iv5) --------------------------------


def _channel_delivery() -> bool:
    """The ONE comparison every new channel-mode branch in this module reads,
    so `get_inquiry_delivery_mode() == "channel"` is never re-derived (and
    never drifts) at more than one call site."""
    return get_inquiry_delivery_mode() == "channel"


# --- State machine -----------------------------------------------------------

_VALID_STATES = ("pending", "asked", "answered", "declined", "expired")

# Legal edges only. A terminal state (answered/declined/expired) maps to an
# empty set -- no outgoing edges, ever. `pending -> expired` is legal (a
# question can expire before it is ever sent, e.g. its topic goes stale);
# `asked -> asked` is legal (a re-ask bumps `asked_count` in place, it is
# NOT a new record).
_LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"asked", "expired"}),
    "asked": frozenset({"asked", "answered", "declined", "expired"}),
    "answered": frozenset(),
    "declined": frozenset(),
    "expired": frozenset(),
}

# Minimum time between re-asks of the same record. Deliberately a module
# constant, NOT a new env knob -- the cap (TWIN_INQUIRY_MAX_REASKS) is the
# tunable; this interval is a hard, non-configurable floor so two ticks a
# minute apart can never double-send.
_REASK_MIN_INTERVAL_HOURS = 12


def _now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def topic_key_for_commit(repo: str, changed_files: list[str]) -> str:
    """Deterministic, path-primary topic key for sticky-decline matching.

    Order-independent (sorted first) so the same (repo, changed_files) set
    always yields the same key regardless of the diff's listing order; empty
    `changed_files` yields a repo-only key (`f"{repo}:*"`).
    """
    if not changed_files:
        return f"{repo}:*"
    primary = sorted(changed_files)[0]
    return f"{repo}:{primary}"


def build_question_record(
    dev_id: str,
    repo: str,
    sha: str,
    question: str,
    *,
    now: datetime | None = None,
    changed_files: list[str] | None = None,
    selection_score: float = 0.0,
    selection_rank: int = 0,
    selection_signals: dict | None = None,
    topic_key: str | None = None,
) -> dict:
    """Build a fresh `pending` question record. Never persists -- the caller
    (`enqueue_question_for_commit`) is responsible for `store.put_question`.

    `selection_score`/`selection_rank`/`selection_signals` (Task 1) store the
    coverage-priority ranking that CHOSE this question ON the record itself,
    so the choice is reconstructable from the record alone (T-07-09). All
    three are keyword-only with safe defaults so every existing caller keeps
    working unchanged.

    `topic_key` (plan 07-08, RD-1) is a keyword-only override, defaulting to
    None. When None, `topic_key` is derived exactly as before --
    `topic_key_for_commit(repo, changed_files or [])` -- so every existing
    caller is byte-identical. When a string, it is stored verbatim. This
    function is otherwise commit-shaped: it needs a `repo` and
    `changed_files` to derive a key, and a seeded off-boarding opener has
    neither. The alternative would be to invent a fake repo and a fake
    changed-file path purely to satisfy the derivation -- which would poison
    `topic_key_for_commit`'s honest "no repo, no files" semantics -- so this
    override exists instead.

    `channel_message_ids` (quick task 260812-iv5) holds the ids of the
    twin's OWN channel messages for this question -- the ask, then the
    draft. It is what a Discord reply is correlated against
    (`match_question_by_message_id`) to establish that a reply is a reply
    to THE TWIN AT ALL, which is the entire security value of the
    reply-required confirmation gate. It stays empty in DM mode."""
    now = now or datetime.now(timezone.utc)
    resolved_topic_key = (
        topic_key if topic_key is not None else topic_key_for_commit(repo, changed_files or [])
    )
    return {
        "qid": f"q-{uuid.uuid4()}",
        "dev_id": dev_id,
        "repo": repo,
        "sha": sha,
        "short_sha": sha[:7],
        "topic_key": resolved_topic_key,
        "question": question,
        "state": "pending",
        "created_at": _now_iso(now),
        "asked_count": 0,
        "last_asked_at": None,
        "answer_text": None,
        "answered_at": None,
        "draft_markdown": None,
        "draft_name": None,
        "skill_name": None,
        "resolved_at": None,
        "selection_score": selection_score,
        "selection_rank": selection_rank,
        "selection_signals": selection_signals if selection_signals is not None else {},
        "channel_message_ids": [],
    }


def apply_transition(record: dict, to_state: str, *, now: datetime | None = None) -> dict:
    """Return a NEW record (the input is never mutated) with `state` moved to
    `to_state`. Raises ValueError for any edge not present in
    `_LEGAL_TRANSITIONS` -- including an unrecognized `to_state` name, and
    including every attempt to leave a terminal state.

    A transition to `asked` increments `asked_count` and sets
    `last_asked_at`; a transition to answered/declined/expired sets
    `resolved_at`.
    """
    if to_state not in _VALID_STATES:
        raise ValueError(f"unknown state: {to_state!r}")

    current = record.get("state")
    allowed = _LEGAL_TRANSITIONS.get(current, frozenset())
    if to_state not in allowed:
        raise ValueError(f"illegal transition: {current!r} -> {to_state!r}")

    now = now or datetime.now(timezone.utc)
    updated = dict(record)
    updated["state"] = to_state
    if to_state == "asked":
        updated["asked_count"] = int(updated.get("asked_count") or 0) + 1
        updated["last_asked_at"] = _now_iso(now)
    if to_state in ("answered", "declined", "expired"):
        updated["resolved_at"] = _now_iso(now)
    return updated


def is_awaiting_confirmation(record: dict) -> bool:
    """True for an `asked` record that already carries BOTH `answer_text`
    and `draft_markdown` -- the derived "awaiting confirmation" sub-condition
    documented in this module's docstring. Not a sixth state."""
    return (
        record.get("state") == "asked"
        and bool(record.get("answer_text"))
        and bool(record.get("draft_markdown"))
    )


# --- Predicates over a dev's question records (pure, injected `now`) --------


def find_open_question(records: list[dict]) -> dict | None:
    """The one-open-question-at-a-time invariant: the single record whose
    state is `pending` or `asked`, or None when every record is terminal."""
    for record in records:
        if record.get("state") in ("pending", "asked"):
            return record
    return None


def is_topic_declined(records: list[dict], topic_key: str) -> bool:
    """True iff any record with this `topic_key` is `declined` -- sticky by
    topic, so a later record with the same key stays declined forever."""
    return any(
        record.get("topic_key") == topic_key and record.get("state") == "declined"
        for record in records
    )


def select_next_to_send(
    records: list[dict], *, now: datetime, max_reasks: int
) -> tuple[dict | None, list[dict]]:
    """Decide what (if anything) should be sent on this delivery tick.

    Returns `(record_to_send, records_to_expire)`:
    - An `asked` record whose `asked_count` already exceeds `max_reasks`
      goes into `records_to_expire` and is NEVER returned as sendable (the
      twin never nags past the cap).
    - An `asked` record whose `last_asked_at` is newer than
      `_REASK_MIN_INTERVAL_HOURS` is skipped -- neither sent nor expired --
      so two ticks close together can never double-send.
    - When any `pending` record exists, the HIGHEST-SCORING pending record
      (by `selection_score`, tie-broken by `created_at` then `qid` for
      determinism) is returned as the record to send -- the FIFO->
      informativeness switch (Task 1). Otherwise, an `asked` record past the
      re-ask interval and under the cap is returned, in the same first-
      eligible order as before.
    """
    to_expire: list[dict] = []
    pending: list[dict] = []
    asked_candidate: dict | None = None
    for record in records:
        state = record.get("state")
        if state == "pending":
            pending.append(record)
            continue
        if state != "asked":
            continue
        asked_count = int(record.get("asked_count") or 0)
        if asked_count > max_reasks:
            to_expire.append(record)
            continue
        last_asked = _parse_iso(record.get("last_asked_at"))
        if last_asked is not None:
            elapsed_hours = (now - last_asked).total_seconds() / 3600.0
            if elapsed_hours < _REASK_MIN_INTERVAL_HOURS:
                continue
        if asked_candidate is None:
            asked_candidate = record

    if pending:
        candidate = max(
            pending,
            key=lambda r: (
                float(r.get("selection_score") or 0.0),
                r.get("created_at") or "",
                r.get("qid") or "",
            ),
        )
    else:
        candidate = asked_candidate
    return candidate, to_expire


# --- Pacing gate (quick task 260811-irz) -------------------------------------


def pacing_block_reason(
    records: list[dict],
    candidate: dict,
    *,
    now: datetime,
    max_open: int,
    daily_budget: int,
    to_expire: list[dict] | None = None,
) -> str | None:
    """Decide whether `candidate` (already chosen by `select_next_to_send`)
    should be SUPPRESSED this tick by the pacing gate, and if so, which gate
    fired and why. Returns None (send allowed) or a single formatted reason
    string naming the gate, the observed count, and the configured limit it
    met or exceeded -- so a suppressed send is always attributable from the
    log alone (T-irz-03), never silent-and-indistinguishable-from-idle.

    Pure: takes `records`, `candidate`, `now`, and both caps as arguments,
    reads no config, and is deliberately a SIBLING of `select_next_to_send`
    rather than a parameter threaded through it -- threading the gate
    through the selector would either change its two-tuple return arity
    (breaking the four existing `select_next_to_send` tests) or hide WHICH
    gate fired from the caller that must log it.

    Two independent gates, checked in this order:

    1. OPEN CAP -- applies ONLY to a `pending` candidate (a first send). A
       re-ask (`candidate["state"] == "asked"`) is EXEMPT: a re-ask targets
       an already-open record and cannot raise the open count, so gating it
       would let one unanswered question wedge the twin into permanent
       silence at the default open cap of 1 -- the single most dangerous
       failure mode this feature must avoid. The open count itself excludes
       any record whose qid is in `to_expire`: those records are being
       retired to `expired` on this very same tick (see
       `deliver_due_questions`), so their slot is already free and must not
       count against a new send.

    2. DAILY BUDGET -- applies to BOTH a first send and a re-ask, because a
       re-ask is a real outbound DM and should be bounded too. This is safe
       specifically because the 24-hour window ROLLS off `now`: an
       exhausted budget always frees itself as old sends age out of the
       window, so it can delay a send for a while but never silence the
       twin forever. Unlike the open-cap check, the daily count does NOT
       exclude `to_expire` records -- an expiring record's most recent send
       really did happen and really did consume a slot in the rolling
       window.

       The daily count is derived from each record's `last_asked_at`, which
       stores only that record's MOST RECENT send -- a record sent twice
       within 24h is therefore undercounted by up to 2x. That undercount is
       bounded by the existing 12-hour re-ask floor
       (`_REASK_MIN_INTERVAL_HOURS`) and errs toward SENDING rather than
       toward silence, which is the correct direction for this feature: the
       open cap is the primary flood defense, and silence -- not an
       occasional extra DM -- is the dangerous failure mode. A missing or
       unparseable `last_asked_at` (via the existing `_parse_iso`) never
       contributes to the count and never raises.
    """
    to_expire_qids = {record.get("qid") for record in (to_expire or [])}

    if candidate.get("state") == "pending":
        open_count = sum(
            1
            for record in records
            if record.get("state") == "asked" and record.get("qid") not in to_expire_qids
        )
        if open_count >= max_open:
            return f"open-cap: {open_count} open >= max_open {max_open}"

    daily_count = 0
    for record in records:
        sent_at = _parse_iso(record.get("last_asked_at"))
        if sent_at is None:
            continue
        elapsed_hours = (now - sent_at).total_seconds() / 3600.0
        if 0 <= elapsed_hours < 24:
            daily_count += 1

    if daily_count >= daily_budget:
        return f"daily-budget: {daily_count} sent in last 24h >= daily_budget {daily_budget}"

    return None


# --- Turn-taking gate (quick task 260813-cqp) --------------------------------

# The ONE kv key producer and consumer both read -- defined once so the two
# sides cannot drift. Holds an ISO timestamp string: the last time the
# developer said ANYTHING (an answer, a "skip", or idle chat) since the twin
# last asked him something.
_LAST_SPOKE_KV_KEY = "inquiry_last_dev_message_at"


def last_twin_question_at(records: list[dict]) -> str | None:
    """The twin's half of the turn, DERIVED rather than stored: the GREATEST
    parseable `last_asked_at` string across `records`. Falsy values are
    skipped. None when no record was ever asked (bootstrap -- see D-02 in
    the plan's design notes).

    When at least one `last_asked_at` value is present but NONE of them
    parses, this returns one of the present (unparseable) strings rather
    than None -- deliberately, so the caller (`turn_taking_block_reason`)
    sees a non-None "twin has asked" signal it then fails to parse itself,
    and fails OPEN per D-06 rather than silently treating a corrupt record
    as "never asked" (which would incorrectly re-open the bootstrap
    exemption for a developer who has, in fact, already been asked)."""
    present = [r.get("last_asked_at") for r in records if r.get("last_asked_at")]
    if not present:
        return None
    parseable = [(value, _parse_iso(value)) for value in present]
    parsed = [(value, dt) for value, dt in parseable if dt is not None]
    if not parsed:
        return present[0]
    return max(parsed, key=lambda pair: pair[1])[0]


def turn_taking_block_reason(
    records: list[dict],
    *,
    last_dev_message_at: str | None,
    twin_last_spoke_at: str | None = None,
) -> str | None:
    """Decide whether the turn-taking gate should SUPPRESS this tick, and if
    so, why. A SIBLING of `pacing_block_reason` -- do not fold this into
    that function or thread it through `select_next_to_send`.

    `twin_last_spoke_at` (quick task 260813-inw, keyword-only, defaults
    None) folds the intro's timestamp into the twin's side of the turn
    WITHOUT teaching `last_twin_question_at` about non-question records
    (D-05): it is a pure function over question records with its own tests,
    and the intro is not a question record. The twin's side is derived from
    the non-falsy members of `(last_twin_question_at(records),
    twin_last_spoke_at)`; when both are present, the LATER of the two wins.
    With the parameter omitted, every existing call site and every existing
    test is behaviourally identical to before this parameter existed.

    Returns None (send allowed) when:
    - the twin has said NOTHING at all -- neither asked a question nor sent
      an intro -- bootstrap, the twin opens the conversation. This is more
      honest than the prior "no question was ever asked" bootstrap
      definition: a cold developer still gets the intro on the first tick,
      and the tick after that the twin HAS spoken, so the gate holds until
      he replies;
    - nothing on the twin's side parses -- fail open (D-06's fail-open
      direction applies here too: a corrupt twin-side timestamp must never
      wedge the twin silent);
    - the developer's last-message timestamp parses STRICTLY NEWER than the
      twin's side.

    Otherwise returns a single formatted reason string naming BOTH
    timestamps -- including when the developer has never spoken at all
    (`last_dev_message_at` is None) and when the two timestamps are EXACTLY
    EQUAL (he has not spoken *since* -- equal does not count as newer).

    Unlike `pacing_block_reason`, this reason does NOT self-prefix with a
    gate name: there is exactly one gate here, and the caller
    (`deliver_due_questions`) names it in the log line it prints."""
    candidates = [
        value for value in (last_twin_question_at(records), twin_last_spoke_at) if value
    ]
    if not candidates:
        return None

    parsed = [(value, _parse_iso(value)) for value in candidates]
    parsed = [(value, dt) for value, dt in parsed if dt is not None]
    if not parsed:
        return None
    twin_last, twin_dt = max(parsed, key=lambda pair: pair[1])

    dev_dt = _parse_iso(last_dev_message_at)
    if dev_dt is not None and dev_dt > twin_dt:
        return None

    if dev_dt is None:
        return f"developer has not spoken since the twin's last question at {twin_last}"
    return (
        f"developer's last message at {last_dev_message_at!r} is not newer than "
        f"the twin's last question at {twin_last!r}"
    )


def record_developer_spoke(dev_id: str, store=None, *, now: datetime | None = None) -> str | None:
    """The ONE producer of the turn-taking signal (D-01/D-04). Writes the
    current instant under `_LAST_SPOKE_KV_KEY`, AND the incremented
    developer-message count under `_DEV_MESSAGE_COUNT_KV_KEY` (quick task
    260813-inw), through the injected/resolved store's `set_kv` seam in ONE
    call, and returns the ISO string written. The count rides the SAME
    patch as the timestamp so the two can never disagree about one message.

    Deliberately NOT gated on `get_inquiry_turn_taking_enabled()` or
    `get_inquiry_intro_enabled()` (D-05/D-08): recording is one tiny kv
    write, and if it were gated too, flipping either knob on mid-sprint
    would leave a twin with no signal and a stale `last_asked_at` -- silent
    until the developer next spoke, for a reason no operator would guess.
    Record unconditionally; gate conditionally at the read side.

    Resolves `store` lazily from `storage.provider.get_store` (function-
    level import, this module's lazy-Discord/lazy-store discipline) only
    when not injected -- so an offline test that injects a fake store never
    touches the live corpus.

    Defensive end to end: never raises. Returns None (does nothing) when the
    resolved store has no `set_kv` at all, and returns None (having done
    nothing observable) when `set_kv` itself raises -- this sits on the hot
    path of every owner message, so a storage hiccup here must never break
    reply handling. On a `set_kv` failure, prints one line naming dev_id and
    the exception TYPE only, never the message content (this function is
    never given message content to begin with). The count is read via
    `_read_kv_dict` AFTER the `setter is None` early return, so a store with
    no `set_kv` still returns None having done nothing."""
    resolved = store
    if resolved is None:
        from storage.provider import get_store

        resolved = get_store()

    setter = getattr(resolved, "set_kv", None)
    if setter is None:
        return None

    kv = _read_kv_dict(resolved, dev_id) or {}
    current_count = kv.get(_DEV_MESSAGE_COUNT_KV_KEY)
    current_count = current_count if isinstance(current_count, int) else 0

    ts = _now_iso(now)
    try:
        setter(
            dev_id,
            {_LAST_SPOKE_KV_KEY: ts, _DEV_MESSAGE_COUNT_KV_KEY: current_count + 1},
        )
    except Exception as exc:  # noqa: BLE001 - must never break the reply path
        print(
            f"[inquiry] dev_id={dev_id!r} record_developer_spoke failed: {type(exc).__name__}",
            flush=True,
        )
        return None
    return ts


def read_developer_spoke_signal(store, dev_id: str) -> tuple[bool, str | None]:
    """The ONE consumer of the turn-taking signal. Returns `(readable, ts)`.

    `readable=False` in two distinct cases, per D-06:
    - the store exposes no `get_kv` at all -- a STRUCTURAL fact (this
      codebase has stores, e.g. every existing inquiry test's fake store,
      that simply don't implement the kv seam yet), silently, because
      logging it would be pure noise on every tick of every such store;
    - `get_kv` itself raises -- an ANOMALY, logged, because a store that
      claims to support `get_kv` but fails is worth knowing about.

    `readable=False` is load-bearing for the EXISTING suites, not just new
    ones: not one of the four inquiry test fake stores defines `get_kv`, so
    a caller that treated `readable=False` as "block" (fail CLOSED) would
    flip every existing delivery test to "nothing sent" simultaneously. The
    caller (`deliver_due_questions`) must skip the gate entirely when
    `readable` is False -- never substitute a safe-looking default and gate
    on it anyway.

    When readable, returns `(True, value_or_None)`: the value stored under
    `_LAST_SPOKE_KV_KEY`, normalized to None when absent, non-string, or
    empty -- `(True, None)` therefore also covers "the seam works but the
    developer has never spoken", which `turn_taking_block_reason` already
    handles (bootstrap aside, that reads as "hasn't spoken since")."""
    getter = getattr(store, "get_kv", None)
    if getter is None:
        return False, None
    try:
        kv = getter(dev_id)
    except Exception as exc:  # noqa: BLE001 - anomaly, log and fail open
        print(
            f"[inquiry] dev_id={dev_id!r} read_developer_spoke_signal failed: "
            f"{type(exc).__name__}",
            flush=True,
        )
        return False, None
    value = (kv or {}).get(_LAST_SPOKE_KV_KEY)
    if not isinstance(value, str) or not value:
        value = None
    return True, value


# --- Introduction before questions (quick task 260813-inw) ------------------
#
# OPERATOR RUNBOOK for tonight's re-enable: (1) reset the question queue,
# (2) confirm TWIN_INQUIRY_INTRO is unset or truthy (it is ON by default),
# (3) optionally set TWIN_INQUIRY_INTRO_MIN_MESSAGES, then (4) set
# TWIN_INQUISITIVE_GATE back to a truthy value. The first cron tick after
# that posts the introduction and nothing else; the first question follows
# only after the developer has replied at least the configured number of
# times since the intro.

# Three kv key constants, defined once alongside `_LAST_SPOKE_KV_KEY` so the
# producer (`record_intro_sent`/`record_developer_spoke`) and the consumer
# (`read_intro_state`) cannot drift on the string values.
_INTRO_SENT_AT_KV_KEY = "inquiry_intro_sent_at"
_DEV_MESSAGE_COUNT_KV_KEY = "inquiry_dev_message_count"
_INTRO_BASELINE_COUNT_KV_KEY = "inquiry_intro_baseline_count"
# Fourth and fifth kv keys, same producer/consumer-cannot-drift reason as
# the three above: `record_rlpf_blurb_sent` writes both,
# `read_rlpf_blurb_state` reads both.
_RLPF_BLURB_SENT_AT_KV_KEY = "inquiry_rlpf_blurb_sent_at"
_RLPF_BLURB_BASELINE_COUNT_KV_KEY = "inquiry_rlpf_blurb_baseline_count"

# AUTHORED CONSTANT, same discipline as `_INTRO_MESSAGE_TEMPLATE` below:
# code-reviewed literal, never model output, never `_clean_question`.
#
# Why the twin says this at all: the developer is being asked to spend his
# last week correcting a twin, and the corrections ARE the training signal
# (`conversation_feedback.capture_conversation_feedback` -> Personal Feedback
# rows -> RLPF). Someone who does not know that reads a wrong answer as a
# broken toy and stops replying; someone who does know it reads the same wrong
# answer as the thing worth fixing.
#
# The last sentence is load-bearing and must not be "improved" into a promise.
# MEMORY.md "RLPF tiny-corpus regression": a 30-step GRPO run on a 443-row
# corpus did not improve the twin, it slightly REGRESSED it. So the honest
# claim is that corrections accumulate into training data, NOT that the next
# answer is better. Do not add "immediately", "right away", or "you'll see the
# difference" -- that would be a false statement about our own system, made in
# writing, to a departing employee, in front of his team.
#
# WHERE it is said matters as much as what it says. It was first drafted into
# `_INTRO_MESSAGE_TEMPLATE` and deliberately moved OUT: in the intro it is a
# third paragraph of mechanism aimed at someone who has not yet been asked
# anything, stacked on top of the twin explaining itself and the recording
# disclosure. It is sent instead at the small-talk -> questions boundary,
# one message ahead of the first real question, where it reads as the reason
# for the question that follows. Do not fold it back into the intro.
_RLPF_BLURB = (
    "One thing worth knowing: correcting me is how I get trained. When I get "
    "something wrong -- a bad guess about why you built something, or an "
    "answer that just doesn't sound like you -- tell me so in your reply. "
    "Those corrections are kept as Personal Feedback and used to fine-tune me "
    "through RLPF, which is the whole point of me being here rather than a "
    "generic chatbot. It takes a fair number of them before the difference "
    "shows, so don't worry if I'm still off after one or two. The correcting "
    "is the training."
)


def format_rlpf_blurb(dev_id: str) -> str:
    """The authored RLPF explanation, sent once per developer by
    `deliver_due_questions` immediately before the first question that
    actually goes out -- i.e. at the moment small talk turns into questions.

    `dev_id` is accepted but unused: it keeps the signature parallel to
    `format_intro_message` and leaves room for per-dev wording without
    changing call sites. Pure -- no store, no model, no network.
    """
    return _RLPF_BLURB


# AUTHORED CONSTANT -- posts to a team-visible channel, so this is a
# code-reviewed constant, never model output and never free-form operator
# input (matching seed_questions.py's SEED_QUESTIONS discipline, T-07-08-01).
# It deliberately never passes through `_clean_question`. `{name}` is the
# ONLY substitution slot -- filled by `format_intro_message` from
# `get_dev_display_name` (D-02), the same resolver the harness greeting
# short-circuit already renders into this same channel.
_INTRO_MESSAGE_TEMPLATE = (
    # AUTHORED-CONSTANT DISCIPLINE, but the WORDING is the deployed
    # SmolLM3-3B's own: it was produced by few-shot paraphrase of an
    # authored example on the live box, then human-reviewed and frozen
    # (quick-260813-inw). The point is distributional consistency -- the
    # intro and the seeds must sit in the same register as the model's
    # own follow-up questions, or the conversation lurches the moment the
    # scripted part ends.
    #
    # Two clauses are load-bearing and were checked specifically:
    #  * "your AI twin" -- the twin must never be mistaken for him. The
    #    explicit "I'm an AI, not a person" was REMOVED as redundant:
    #    "AI twin" already carries it, and the clause was an insertion
    #    rather than the model's own wording.
    #  * The recording sentence. It said "Nothing is recorded unless you say
    #    it's OK", which became FALSE the moment TWIN_STYLE_CAPTURE was
    #    enabled: every message the developer posts is captured as a style
    #    row, and raw events are dual-written, neither of which asks per
    #    message. Only the SKILL.md draft is gated on an explicit "yes". The
    #    wording now states both halves truthfully -- we record the
    #    conversation, and we ask before FILING anything lasting. Do not
    #    reintroduce a blanket "nothing is recorded" claim. Separately, a
    #    FREE-GENERATION run
    #    produced "I'm not saved without your explicit OK", which is a false
    #    statement about data handling. Few-shot anchoring fixed it in every
    #    sample. Do not regenerate this line without re-reading it.
    "Hi {name},\n"
    "\n"
    "I'm your AI twin. I'm here to learn how you "
    "think about your work, the reasoning behind your decisions, and the "
    "logic you applied to your projects. This way, after you've moved on, "
    "the team can still ask about the choices you made and get your actual "
    "insights, not just a guess. I'd like to ask you a few questions about "
    "the project you've been working on. I keep a record of our conversation "
    "so I can learn from it, and before anything is filed as a lasting note "
    "about your work I'll show you the draft and wait for your OK. How's "
    "everything going?"
)


def format_intro_message(dev_id: str, *, mention: bool = False) -> str:
    """The once-per-developer introduction, with the developer's display
    name (`get_dev_display_name`, D-02) substituted into
    `_INTRO_MESSAGE_TEMPLATE`. Pure apart from that one config read -- no
    store, no model, no network.

    `mention=True` prefixes a Discord `<@id>` ping resolved from
    `TWIN_DISCORD_OWNER_{DEV_ID}`, so the intro actually notifies the
    developer instead of landing silently in a busy team channel. The
    resolve is lazy and best-effort: `twin.discord_bots` pulls in the
    discord library, and an unresolvable owner must degrade to the plain
    intro rather than losing the message entirely -- the intro is sent
    once, so a raise here costs the whole introduction.
    """
    name = get_dev_display_name(dev_id)
    body = _INTRO_MESSAGE_TEMPLATE.format(name=name)
    if not mention:
        return body
    try:
        from twin.discord_bots import resolve_owner_id

        owner_id = resolve_owner_id(dev_id)
    except Exception as exc:  # noqa: BLE001 - never lose the intro over a ping
        print(f"[inquiry] dev_id={dev_id!r} intro mention resolve failed: "
              f"{type(exc).__name__}", flush=True)
        return body
    if not owner_id:
        print(f"[inquiry] dev_id={dev_id!r} intro sent WITHOUT a mention: no "
              f"owner id configured", flush=True)
        return body
    return f"<@{owner_id}> {body}"


def _read_kv_dict(store, dev_id: str) -> dict | None:
    """Small private helper returning the dev's kv dict, or None when the
    store exposes no `get_kv` or `get_kv` raises. Mirrors
    `read_developer_spoke_signal`'s split between a silent structural miss
    (no log -- every existing inquiry fake store lacks this seam, and
    logging that on every tick would be pure noise) and a logged anomaly (a
    store that claims the seam but fails, naming dev_id and the exception
    TYPE only). Deliberately NOT used to refactor
    `read_developer_spoke_signal` itself -- that function is covered by
    existing tests and must stay byte-stable."""
    getter = getattr(store, "get_kv", None)
    if getter is None:
        return None
    try:
        return getter(dev_id) or {}
    except Exception as exc:  # noqa: BLE001 - anomaly, log and fail open
        print(
            f"[inquiry] dev_id={dev_id!r} _read_kv_dict failed: {type(exc).__name__}",
            flush=True,
        )
        return None


def record_intro_sent(dev_id: str, store=None, *, now: datetime | None = None) -> str | None:
    """The producer half of the intro's kv state, mirroring
    `record_developer_spoke`'s defensive shape exactly: lazy
    `storage.provider.get_store` resolution only when not injected, return
    None when the store has no `set_kv`, one `set_kv` call inside a
    try/except that never raises and logs only the exception type, and
    return the ISO string written.

    The single patch carries BOTH the intro timestamp and the baseline
    count (D-03) -- the current developer-message count read via
    `_read_kv_dict`, defaulting to 0 when unreadable or non-integer -- so
    the two can never disagree about when the intro was sent relative to
    the message count."""
    resolved = store
    if resolved is None:
        from storage.provider import get_store

        resolved = get_store()

    setter = getattr(resolved, "set_kv", None)
    if setter is None:
        return None

    kv = _read_kv_dict(resolved, dev_id) or {}
    baseline = kv.get(_DEV_MESSAGE_COUNT_KV_KEY)
    baseline = baseline if isinstance(baseline, int) else 0

    ts = _now_iso(now)
    try:
        setter(
            dev_id,
            {_INTRO_SENT_AT_KV_KEY: ts, _INTRO_BASELINE_COUNT_KV_KEY: baseline},
        )
    except Exception as exc:  # noqa: BLE001 - must never break the delivery path
        print(
            f"[inquiry] dev_id={dev_id!r} record_intro_sent failed: {type(exc).__name__}",
            flush=True,
        )
        return None
    return ts


def read_intro_state(store, dev_id: str) -> tuple[bool, str | None, int]:
    """The consumer half of the intro's kv state. Returns a `(readable,
    intro_sent_at, messages_since_intro)` triple from ONE `_read_kv_dict`
    call.

    `readable` is False when the kv dict is unreadable (D-07) -- the caller
    (`deliver_due_questions`) must then skip the whole intro/warm-up block
    entirely, never substitute a safe-looking default and gate on it
    anyway. `intro_sent_at` is normalized to None when absent, non-string,
    or empty. `messages_since_intro` is the stored message count minus the
    stored baseline count (D-04), floored at 0, with non-integer stored
    values treated as 0 -- deliberately measured SINCE the intro rather than
    as a raw lifetime count, so a developer who spoke to the twin before the
    intro was ever enabled is not denied his warm-up small talk."""
    kv = _read_kv_dict(store, dev_id)
    if kv is None:
        return False, None, 0

    intro_sent_at = kv.get(_INTRO_SENT_AT_KV_KEY)
    if not isinstance(intro_sent_at, str) or not intro_sent_at:
        intro_sent_at = None

    count = kv.get(_DEV_MESSAGE_COUNT_KV_KEY)
    count = count if isinstance(count, int) else 0
    baseline = kv.get(_INTRO_BASELINE_COUNT_KV_KEY)
    baseline = baseline if isinstance(baseline, int) else 0
    messages_since_intro = max(count - baseline, 0)

    return True, intro_sent_at, messages_since_intro


def record_rlpf_blurb_sent(dev_id: str, store=None, *, now: datetime | None = None) -> str | None:
    """Producer half of the RLPF blurb's kv state, mirroring
    `record_intro_sent` line for line: lazy store resolution only when not
    injected, None when the store has no `set_kv`, one `set_kv` inside a
    try/except that never raises, the ISO string returned on success.

    Like the intro's, the single patch carries BOTH the timestamp and the
    developer-message baseline, so the follow-up grace window can never
    disagree with itself about when the blurb was sent relative to the
    message count it is measured against."""
    resolved = store
    if resolved is None:
        from storage.provider import get_store

        resolved = get_store()

    setter = getattr(resolved, "set_kv", None)
    if setter is None:
        return None

    kv = _read_kv_dict(resolved, dev_id) or {}
    baseline = kv.get(_DEV_MESSAGE_COUNT_KV_KEY)
    baseline = baseline if isinstance(baseline, int) else 0

    ts = _now_iso(now)
    try:
        setter(
            dev_id,
            {_RLPF_BLURB_SENT_AT_KV_KEY: ts, _RLPF_BLURB_BASELINE_COUNT_KV_KEY: baseline},
        )
    except Exception as exc:  # noqa: BLE001 - must never break the delivery path
        print(
            f"[inquiry] dev_id={dev_id!r} record_rlpf_blurb_sent failed: "
            f"{type(exc).__name__}",
            flush=True,
        )
        return None
    return ts


def read_rlpf_blurb_state(store, dev_id: str) -> tuple[bool, str | None, int]:
    """Consumer half, the same `(readable, sent_at, messages_since)` triple
    `read_intro_state` returns and for the same reasons.

    `readable` False (unreadable kv dict) means the caller must skip the
    whole blurb block rather than substitute a default -- fail open, ask the
    question, exactly as the intro does. `messages_since_blurb` is the
    stored count minus the baseline captured when the blurb was sent,
    floored at 0, so it counts only what he said AFTER reading it."""
    kv = _read_kv_dict(store, dev_id)
    if kv is None:
        return False, None, 0

    sent_at = kv.get(_RLPF_BLURB_SENT_AT_KV_KEY)
    if not isinstance(sent_at, str) or not sent_at:
        sent_at = None

    count = kv.get(_DEV_MESSAGE_COUNT_KV_KEY)
    count = count if isinstance(count, int) else 0
    baseline = kv.get(_RLPF_BLURB_BASELINE_COUNT_KV_KEY)
    baseline = baseline if isinstance(baseline, int) else 0

    return True, sent_at, max(count - baseline, 0)


def _minutes_since(iso_ts: str, now: datetime) -> float | None:
    """Minutes elapsed from an ISO timestamp to `now`, or None if it does
    not parse. Never raises -- an unparseable stored timestamp must degrade
    to a decision the caller can make, not to a traceback on the delivery
    path. Naive timestamps are read as UTC, matching `_now_iso`'s output.
    Clock skew (a stored timestamp in the future) floors at 0.0 rather than
    going negative."""
    try:
        parsed = datetime.fromisoformat(iso_ts)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max((now - parsed).total_seconds() / 60.0, 0.0)


# --- Coverage-priority ranking (Task 1: informativeness score + dedupe) ------

# The exact rationale-keyword set `research/FEATURES.md` names, plus `todo`
# and `fixme` -- distinct hits (case-insensitive) are counted, not raw
# occurrences.
_RATIONALE_KEYWORDS = (
    "workaround",
    "hack",
    "revert",
    "fix for",
    "temporary",
    "for now",
    "todo",
    "fixme",
)


def score_commit_informativeness(
    subject: str, body: str, diff: str, changed_files: list[str]
) -> tuple[float, dict]:
    """The one-week-feasible heuristic proxy for expected information gain
    from asking about this commit -- the coverage-priority ranking
    `research/FEATURES.md` rates P1. This is deliberately NOT a trained
    model; true Bayesian EIG selection is explicitly deferred to v2.

    Three additive components, each named in the returned `signals` dict so
    a stored question record can explain the score that chose it:

    - `unexplained`: the diff-size-to-message-length ratio, the "message
      says little, diff does a lot" proxy. `message` is subject+body joined
      exactly as `build_commit_corpus._developer_feedback` joins them.
    - `keywords`: count of DISTINCT `_RATIONALE_KEYWORDS` hit
      (case-insensitive) in the message, capped at 3.
    - `breadth`: number of changed files, capped at 5.

    Returns `(round(score, 4), signals)`. Deterministic: identical inputs
    give an identical float across two calls (plain arithmetic over
    `len()`/`in`, no randomness, no wall-clock read).
    """
    subject = (subject or "").strip()
    body = (body or "").strip()
    message = f"{subject}\n\n{body}".strip() if body else subject
    diff = diff or ""

    ratio = len(diff) / max(1, len(message))
    unexplained = min(ratio / 100.0, 1.0) * 2.0

    lowered_message = message.lower()
    keyword_hits = [kw for kw in _RATIONALE_KEYWORDS if kw in lowered_message]
    keywords = min(len(keyword_hits), 3) * 1.0

    breadth_count = len(changed_files or [])
    breadth = min(breadth_count / 5.0, 1.0) * 1.0

    score = round(unexplained + keywords + breadth, 4)
    signals = {
        "unexplained": round(unexplained, 4),
        "keywords": round(keywords, 4),
        "breadth": round(breadth, 4),
        "ratio": round(ratio, 4),
        "keyword_hits": keyword_hits,
    }
    return score, signals


def already_asked_topics(records: list[dict]) -> set[str]:
    """The asked-ledger dedupe phase criterion 2 requires: the `topic_key`
    of every record whose state is anything OTHER than `pending` (i.e.
    `asked`, `answered`, `declined`, or `expired`) -- so ground already
    covered is never re-queued, directly defending `research/PITFALLS.md`
    Pitfall 5's "same ground gets covered near-identically in two different
    sessions" warning sign.

    This is BROADER than `is_topic_declined` (which is sticky-decline
    only) and does not replace it -- both remain in use."""
    return {record.get("topic_key") for record in records if record.get("state") != "pending"}


def rank_question_candidates(candidates: list[dict]) -> list[dict]:
    """Return a NEW list of `candidates` (each carrying at least
    `selection_score` and `sha`) sorted by `selection_score` descending,
    tie-broken by `sha` ascending so the order is deterministic under equal
    scores, with `selection_rank` set to the 1-based position. Never
    mutates the input list or any input dict."""
    ordered = sorted(
        candidates,
        key=lambda c: (-(float(c.get("selection_score") or 0.0)), c.get("sha") or ""),
    )
    ranked: list[dict] = []
    for index, candidate in enumerate(ordered, start=1):
        updated = dict(candidate)
        updated["selection_rank"] = index
        ranked.append(updated)
    return ranked


# --- Grounded question generation (Task 2) ------------------------------------

_MAX_QUESTION_CHARS = 300
_DIFF_EXCERPT_MAX_CHARS = 2000

# A small, deliberately narrow set of openers that mark a question as merely
# RESTATING the diff ("what changed") rather than asking about the decision
# behind it ("why did you change it this way").
_REJECTED_OPENERS = (
    "what files",
    "what changed",
    "which files",
    "what does this commit",
)

# A separate, deliberately narrow set of openers that mark a question as a
# CLOSED/LEADING confirmation the intern could satisfice with a one-word
# "yes"/"no" -- distinct from `_REJECTED_OPENERS` above (diff-restating),
# and never merged with it: this guards against confirmation-seeking,
# `_REJECTED_OPENERS` guards against restating the diff.
_CLOSED_OPENERS = (
    "did you",
    "were you",
    "was it",
    "is it",
    "do you",
    "does this",
    "so you",
    "should you",
    "have you",
    "are you",
)

_QUESTION_SYSTEM_PROMPT = (
    "You are helping the developer teach whoever inherits this code -- you "
    "are not asking for a record, you are asking so the next person doesn't "
    "have to guess. Ask EXACTLY ONE of these CDM-lite probes about the "
    "DECISION behind this commit: what the developer was WEIGHING at that "
    "moment, what they TRIED AND REJECTED before landing here, or what "
    "would TRIP UP the next person who touches this. Never ask what the "
    "diff already shows, and never ask a yes/no or leading question -- the "
    "developer must not be able to answer with a single word. Name the "
    "short sha and the file you are asking about. One sentence, under 200 "
    "characters, ending in a question mark. Output the question only."
)


def build_question_messages(
    short_sha: str, subject: str, changed_files: list[str], diff_excerpt: str
) -> list[dict]:
    """Two-message ChatML list for the question-generation prompt. The user
    turn carries the short sha, the commit subject, the changed paths, and
    the diff excerpt truncated to `_DIFF_EXCERPT_MAX_CHARS` -- the same
    depth-limited text the hypothesis saw (`diff_or_summary`), never the raw
    verbatim diff."""
    files_text = ", ".join(changed_files) if changed_files else "(no files listed)"
    excerpt = (diff_excerpt or "")[:_DIFF_EXCERPT_MAX_CHARS]
    user_content = (
        f"short sha: {short_sha}\n"
        f"subject: {subject}\n"
        f"changed files: {files_text}\n"
        f"diff excerpt:\n{excerpt}"
    )
    return [
        {"role": "system", "content": _QUESTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _primary_path(changed_files: list[str]) -> str:
    return sorted(changed_files)[0] if changed_files else "this change"


# Three teach-back-framed CDM-lite templates -- weighing, rejected,
# trip-up, in that order so index 0/1/2 map onto the same probe names the
# system prompt uses. `{short_sha}`, `{subject_bit}`, and `{path}` are the
# only load-bearing substitutions: `generate_question` treats a question
# that doesn't name the short sha as ungrounded.
_FALLBACK_TEMPLATES = (
    "In {short_sha}{subject_bit}, what were you weighing when you chose "
    "this approach to {path} -- what should whoever inherits it know?",
    "In {short_sha}{subject_bit}, what approach to {path} did you try and "
    "reject before landing here?",
    "In {short_sha}{subject_bit}, what would trip up the next person who "
    "touches {path} without knowing what you know?",
)


def _fallback_question(short_sha: str, subject: str, primary_path: str) -> str:
    """Deterministic, teach-back-framed CDM-lite template -- used whenever
    the generator is unavailable, raises, or returns unusable text.

    Selected by `int(short_sha, 16) % 3`, never randomly, so the same sha
    always yields the same template and all three probes (weighing,
    rejected, trip-up) are reachable; a non-hex short sha falls back to
    index 0. Always names the short sha and the primary path -- both
    load-bearing, see `_FALLBACK_TEMPLATES`."""
    subject_bit = f' ("{subject}")' if subject else ""
    try:
        index = int(short_sha, 16) % 3
    except ValueError:
        index = 0
    text = _FALLBACK_TEMPLATES[index].format(
        short_sha=short_sha, subject_bit=subject_bit, path=primary_path
    )
    return text[:_MAX_QUESTION_CHARS]


def _clean_question(raw: str | None) -> str | None:
    """Extract a single grounded question from `raw`, or None on rejection.

    Rejects (falls back) when: there is no line ending in '?', more than one
    line ends in '?' (the model asked more than one question, violating
    "output the question only"), the cleaned candidate is empty or over
    `_MAX_QUESTION_CHARS`, it contains more than one '?', it opens with a
    diff-restating interrogative (`_REJECTED_OPENERS`), or it opens with a
    closed/leading interrogative the developer could satisfice with a
    one-word confirmation (`_CLOSED_OPENERS`).
    """
    if not raw:
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    question_lines = [line for line in lines if line.endswith("?")]
    if len(question_lines) != 1:
        return None

    candidate = question_lines[0].strip("`\"'* ").strip()
    if not candidate or not candidate.endswith("?"):
        return None
    if len(candidate) > _MAX_QUESTION_CHARS:
        return None
    if candidate.count("?") > 1:
        return None

    lowered = candidate.lower()
    if any(lowered.startswith(opener) for opener in _REJECTED_OPENERS):
        return None
    if any(lowered.startswith(opener) for opener in _CLOSED_OPENERS):
        return None

    return candidate


def generate_question(
    sha: str,
    subject: str,
    diff_or_summary: str,
    changed_files: list[str],
    *,
    generate=None,
) -> str:
    """Produce a grounded, single "why" question for this commit.

    Resolves `generate` lazily from `capture.inference.generate_completion`
    when not injected, calls it inside a try/except that catches Exception
    (including the RuntimeError generate_completion raises when no model is
    loaded), then runs `_clean_question`. Any rejection or exception falls
    back to `_fallback_question`. The short sha is guaranteed to appear in
    the returned text either way -- a "cleaned" candidate that somehow
    doesn't name it is treated as ungrounded and replaced by the fallback
    too."""
    short_sha = sha[:7]
    primary = _primary_path(changed_files)
    fallback = _fallback_question(short_sha, subject, primary)

    gen = generate
    if gen is None:
        from capture.inference import generate_completion

        gen = generate_completion

    raw: str | None = None
    try:
        messages = build_question_messages(short_sha, subject, changed_files, diff_or_summary)
        raw = gen(messages)
    except Exception:  # noqa: BLE001 - no model loaded, network error, etc. -- fall back
        raw = None

    cleaned = _clean_question(raw)
    if cleaned is None or short_sha not in cleaned:
        return fallback
    return cleaned


# --- Commit-hook enqueue (Task 2) ----------------------------------------------


def enqueue_question_for_commit(
    store,
    dev_id: str,
    repo: str,
    sha: str,
    subject: str,
    diff_or_summary: str,
    changed_files: list[str],
    *,
    generate=None,
    now: datetime | None = None,
) -> dict | None:
    """Enqueue a fresh `pending` question record for this commit, or write
    nothing (and return None) when the gate is off
    (`get_inquisitive_enabled`), the topic is sticky-declined
    (`is_topic_declined`), or an open question already exists
    (`find_open_question` -- the one-open-question-at-a-time invariant).

    Sole caller: `routers/events.py`'s `_process_commit`, reached only after
    `require_consent` has passed (CAP-07) -- consent needs no new code here.
    The caller wraps this in a best-effort try/except; this function is also
    defensive on its own, but a store-level failure during generation is not
    swallowed here -- that is the caller's job, per the DiffStore idiom it
    already follows.
    """
    if not get_inquisitive_enabled():
        return None

    now = now or datetime.now(timezone.utc)
    topic_key = topic_key_for_commit(repo, changed_files)
    existing = store.list_questions(dev_id)

    if is_topic_declined(existing, topic_key):
        return None
    if find_open_question(existing) is not None:
        return None

    question = generate_question(sha, subject, diff_or_summary, changed_files, generate=generate)
    record = build_question_record(dev_id, repo, sha, question, now=now, changed_files=changed_files)
    return store.put_question(dev_id, record)


# --- Delivery on the existing cron tick (Task 2) -------------------------------


def format_question_dm(record: dict) -> str:
    """The DM body: the question plus one line telling the developer he can
    reply in this DM or say "skip"."""
    return f'{record["question"]}\n(Reply in this DM with your answer, or say "skip".)'


# --- Answer-derived follow-up provenance + label (quick task 260814-8re) ---

# The value `capture/answer_followups.py` stamps onto `record["origin"]` for
# every record it enqueues. Lives HERE, in the module that RENDERS it
# (`format_question_channel` below), so the producer and the renderer read
# ONE definition and can never drift. `answer_followups` imports it from
# `inquiry`, never the reverse: `answer_followups` already imports `inquiry`
# at module level, and the reverse would be a circular import.
_ORIGIN_ANSWER_FOLLOWUP = "answer_followup"

# Marks an answer-derived question as experimental AND invites him to say
# when one misses. Three constraints shaped this wording, each a scar:
#
#  - SHORT and single-line, because quick task 260813-cqp removed a
#    two-line mechanics footer from every question -- three questions with
#    three identical footers in three minutes read as a bot looping in a
#    live team channel. A brief tag is right; a paragraph is not.
#  - NOT footer-once, unlike that mechanics footer: it renders on EVERY
#    answer-derived question, because its job is to let him judge each one
#    on its own merits, and a label he saw once an hour ago cannot do that.
#    The tension with 260813-cqp is real and is resolved in the opposite
#    direction on purpose -- that footer taught a mechanic he only needs to
#    learn once; this tag is a live, per-question quality disclosure.
#  - The invitation is the point, not politeness. This generator runs on
#    the local SmolLM3-3B on an untrained stub adapter;
#    `inquiry._clean_question` catches malformed questions and cannot catch
#    shallow ones. A bad question he corrects becomes a `correction_given`
#    event, which is training data -- the failure mode turning itself into
#    signal, the mitigation the user chose in place of an operator review
#    queue.
_EXPERIMENTAL_TAG = (
    "(Experimental follow-up -- if it misses, say so; correcting me is what trains me.)"
)


def format_question_channel(record: dict, *, include_footer: bool = True) -> str:
    """The channel-post body (quick task 260812-iv5): the question plus one
    line telling the developer to REPLY to this message with his answer, or
    say "skip".

    Wording deliberately differs from `format_question_dm`: in channel mode
    the confirmation gate (`is_awaiting_confirmation`'s channel extension)
    requires a real Discord REPLY, not just a plain typed message, so the
    instruction that teaches him to use the reply feature is load-bearing --
    without it the gate is unreachable in practice and the loop dead-ends.

    `include_footer` (quick task 260813-cqp, keyword-only, defaults True so
    every existing caller keeps today's exact byte-identical output): when
    False, returns `record["question"]` alone, with none of the mechanics
    boilerplate. `deliver_due_questions` passes `include_footer=False` for
    every channel send after the FIRST one this twin has ever sent this
    developer -- the two-line footer teaching him how to reply is the exact
    "same boilerplate on every question" pattern that read as a bot looping
    in a live team channel (three questions, three identical footers, three
    minutes). The skip affordance is not re-taught on later questions
    because under turn-taking, ignoring a question already IS skipping it.
    The one instruction that is genuinely load-bearing -- that nothing is
    saved until he replies "yes" -- is NOT being removed: it lives on the
    draft-confirmation message this module sends when it actually has a
    draft to confirm (`handle_owner_reply`, ~"Reply to THIS message with
    \"yes\" to file this as a skill."), sent at the exact moment consent is
    actually exercised, every single time, footer-once or not.

    Answer-derived experimental label (quick task 260814-8re): applied at
    RENDER time, keyed off `record.get("origin") == _ORIGIN_ANSWER_FOLLOWUP`
    -- NEVER baked into `record["question"]`, because that field must stay
    a single line with exactly one '?' for `_clean_question`'s invariants,
    AND because it is what `build_sop_text` feeds to the SKILL.md drafter --
    putting the label there would re-create exactly the class of leak quick
    task 260814-723 removed, where an internal string handed to the drafter
    came back inside the skill's own retrieval metadata. A record with no
    `origin` key (every seeded and commit-derived record) renders exactly as
    it did before this task, at both `include_footer` values.
    `format_question_dm` is deliberately untouched: it is frozen at commit
    `bfae68a`, and this box runs channel delivery, so DM mode needs no
    label.
    """
    body = record["question"]
    if include_footer:
        body = (
            f'{body}\n'
            '(Reply to this one, or say "skip". Nothing is saved without your OK.)'
        )
    if record.get("origin") == _ORIGIN_ANSWER_FOLLOWUP:
        body = f"{body}\n{_EXPERIMENTAL_TAG}"
    return body


async def _deliver_text(
    dev_id: str, text: str, *, send_dm=None, post_to_channel=None
) -> tuple[bool, str | None]:
    """The single outbound chokepoint (quick task 260812-iv5): EVERY message
    this module sends -- the question, the drafted skill, the confirmation
    acknowledgment, the decline notice -- goes through this one function, so
    there is exactly one place that decides DM vs. channel and exactly one
    place that resolves the live Discord sender lazily.

    In channel mode (`_channel_delivery()`), uses the injected `post_to_channel`
    or lazily resolves `twin.discord_bots.post_to_channel_with_id`
    function-level (never at module import -- this module's lazy-Discord
    discipline is deliberate). Tolerates an injected poster that returns a
    plain `bool` (as `twin.discord_bots.post_to_channel` does) by treating
    the id as None, so a simple stub is a valid injection.

    In DM mode, uses the injected `send_dm` or lazily resolves
    `twin.discord_bots.send_dm`, and always reports the id as None -- a DM
    has no message id this module ever correlates against.
    """
    if _channel_delivery():
        poster = post_to_channel
        if poster is None:
            from twin.discord_bots import post_to_channel_with_id as poster

        result = await poster(dev_id, text)
        if isinstance(result, tuple):
            return result
        return bool(result), None

    dm_sender = send_dm
    if dm_sender is None:
        from twin.discord_bots import send_dm as dm_sender

    sent = await dm_sender(dev_id, text)
    return bool(sent), None


def match_question_by_message_id(records: list[dict], message_id) -> dict | None:
    """The reply-first half of answer attribution (quick task 260812-iv5):
    the first record whose `channel_message_ids` contains the stringified
    `message_id`, or None when `message_id` is falsy (None or empty) or
    matches no record. Pure."""
    if not message_id:
        return None
    target = str(message_id)
    for record in records:
        if target in (record.get("channel_message_ids") or []):
            return record
    return None


def most_recently_asked_question(records: list[dict]) -> dict | None:
    """The most-recently-asked-second half of answer attribution (quick task
    260812-iv5): the `asked` record with the greatest
    `(last_asked_at or "", qid or "")`, or None when no record is `asked`.
    Pure."""
    asked = [record for record in records if record.get("state") == "asked"]
    if not asked:
        return None
    return max(asked, key=lambda r: (r.get("last_asked_at") or "", r.get("qid") or ""))


async def deliver_due_questions(
    dev_id: str, store, *, now: datetime | None = None, send_dm=None, post_to_channel=None
) -> dict | None:
    """Send the next due question (if any) for `dev_id`, moving it
    pending/asked -> asked. Returns the updated record on a successful send,
    otherwise None -- and in EVERY "nothing sent" case (gate off, quiet
    hours, nothing sendable, or a failed send) no record's state changes and
    no re-ask budget is burned.

    Quiet hours are checked FIRST, before even the re-ask-cap expirations
    below, so a quiet tick changes nothing at all -- not even retiring a
    record that has exceeded its cap; that expiration simply happens on the
    next non-quiet tick instead.

    The pacing gate (`pacing_block_reason`, quick task 260811-irz) is
    consulted AFTER the expirations below and after the "nothing sendable"
    check -- deliberately, so an over-re-ask-cap record is ALWAYS retired
    even on a tick the gate then suppresses; an over-cap record must never
    hold an open slot forever just because pacing also blocked this tick's
    send. A tick the gate suppresses is another "nothing sent" case: no
    record's state changes and no re-ask budget is burned, the same
    no-op-on-suppression contract quiet hours already honors. The one thing
    a suppressed tick DOES do is log exactly which gate fired and its
    observed counts, so a bulk backfill going quiet is always attributable,
    never indistinguishable from a healthy, idle twin (T-irz-03).

    Channel mode (quick task 260812-iv5, `_channel_delivery()`): the outbound
    body is `format_question_channel` instead of `format_question_dm`, sent
    through `_deliver_text` (which resolves the injected/live
    `post_to_channel` poster rather than `send_dm`). On a successful send
    that returns a message id, the id is APPENDED to the updated record's
    `channel_message_ids` (a new list -- the input record is never mutated)
    so a later Discord reply to this specific message can be correlated back
    to this question (`match_question_by_message_id`). DM mode is otherwise
    completely unchanged -- `channel_message_ids` stays empty.

    Introduction and warm-up (quick task 260813-inw): consulted AFTER the
    pacing gate above returns and BEFORE turn-taking -- see the ordering
    comment at the call site (D-06). Behind `get_inquiry_intro_enabled()`
    (default ON, single lever for BOTH gates together), a cold developer's
    first tick sends the authored `format_intro_message` instead of any
    question and writes NOTHING further this tick (`record_intro_sent` is
    the one durable effect, making the intro once-per-developer); once an
    intro has been sent, this block instead compares the developer's
    message count SINCE the intro against `get_inquiry_intro_min_messages()`
    (default 2) and suppresses until he has said enough. Both sub-gates are
    "nothing sent" cases in the same no-op-on-suppression contract as quiet
    hours, pacing, and turn-taking. Four escapes keep this from ever
    wedging the twin permanently silent: the block does nothing at all on a
    store with no kv seam (D-07, fail open); `TWIN_INQUIRY_INTRO=0`
    disables the intro AND the warm-up together with no redeploy;
    `TWIN_INQUIRY_INTRO_MIN_MESSAGES=0` disables the threshold alone; and
    any single owner message advances the count via the unconditional
    `record_developer_spoke`. Every suppressed tick logs the observed count
    and the configured minimum, so silence is always attributable. The
    intro's own timestamp then participates in the turn-taking call below
    via `twin_last_spoke_at` (D-05) -- the intro counts as the twin having
    spoken, so the tick right after it sends nothing.

    Turn-taking (quick task 260813-cqp): consulted AFTER the pacing gate
    above returns and BEFORE the body is formatted -- this order is
    load-bearing (D-08), see the comment at the call site. A
    turn-taking-suppressed tick is ANOTHER "nothing sent" case: no record's
    state changes and no re-ask budget is burned, the same no-op contract
    quiet hours and pacing already honor. Three escapes keep this gate from
    ever wedging the twin permanently silent: the bootstrap rule (a
    developer with no `last_asked_at` on any record and no intro ever sent
    has never been spoken to at all, so the gate never fires and his first
    question always goes out), any single owner message re-opening the gate
    (`record_developer_spoke`, called unconditionally from
    `handle_owner_reply`), and `TWIN_INQUIRY_TURN_TAKING=0` disabling the
    gate with no redeploy. The footer-once decision (D-07) reads the exact
    same `last_asked_at` field the turn-taking gate reads, off the same
    `records` list, so the two can never disagree about whether the twin
    has ever spoken to this developer.
    """
    if not get_inquisitive_enabled():
        return None

    now = now or datetime.now(timezone.utc)
    if is_quiet_hours(now):
        return None

    records = store.list_questions(dev_id)
    max_reasks = get_inquiry_max_reasks()
    candidate, to_expire = select_next_to_send(records, now=now, max_reasks=max_reasks)

    for record in to_expire:
        expired = apply_transition(record, "expired", now=now)
        store.update_question(dev_id, record["qid"], expired)

    if candidate is None:
        return None

    reason = pacing_block_reason(
        records,
        candidate,
        now=now,
        max_open=get_inquiry_max_open(),
        daily_budget=get_inquiry_daily_budget(),
        to_expire=to_expire,
    )
    if reason is not None:
        print(
            f"[inquiry] dev_id={dev_id!r} qid={candidate['qid']} pacing suppressed: {reason}",
            flush=True,
        )
        return None

    # Intro/warm-up gate (quick task 260813-inw). Ordering is load-bearing
    # (D-06): AFTER pacing above returns, so an open-cap-suppressed tick
    # still prints exactly ONE "[inquiry]" line and
    # `test_pacing_log_line_present_only_on_suppressed_tick` stays green;
    # BEFORE turn-taking, because the intro is the twin's first utterance
    # and must not be gated on "has the developer replied to my last
    # question" -- there was no question. Placed AFTER `select_next_to_send`
    # already found a candidate, deliberately: there is no point introducing
    # yourself with nothing to ask. `intro_sent_at` stays None (byte-
    # equivalent to today's turn-taking call below) whenever this block is
    # skipped for any reason -- knob off, no kv seam, or the block already
    # returned this tick.
    intro_sent_at: str | None = None
    if get_inquiry_intro_enabled():
        readable, kv_intro_sent_at, messages_since_intro = read_intro_state(store, dev_id)
        if readable:
            if kv_intro_sent_at is None:
                # Mention only in channel mode: a DM already notifies, and a
                # ping inside a DM just renders as noise.
                intro_body = format_intro_message(
                    dev_id, mention=_channel_delivery()
                )
                intro_sent, _ = await _deliver_text(
                    dev_id, intro_body, send_dm=send_dm, post_to_channel=post_to_channel
                )
                if not intro_sent:
                    print(
                        f"[inquiry] dev_id={dev_id!r} intro send failed -- will retry next tick",
                        flush=True,
                    )
                    return None
                record_intro_sent(dev_id, store, now=now)
                print(
                    f"[inquiry] dev_id={dev_id!r} intro sent (once-per-developer)",
                    flush=True,
                )
                return None
            else:
                min_messages = get_inquiry_intro_min_messages()
                if messages_since_intro < min_messages:
                    print(
                        f"[inquiry] dev_id={dev_id!r} qid={candidate['qid']} intro warm-up "
                        f"suppressed: {messages_since_intro} messages since intro < "
                        f"configured minimum {min_messages}",
                        flush=True,
                    )
                    return None
                intro_sent_at = kv_intro_sent_at

    # RLPF blurb + follow-up grace (quick task 260813-j2z). Runs AFTER the
    # warm-up gate above has passed -- i.e. exactly at the small-talk ->
    # questions boundary, the moment the twin was about to start asking.
    # That placement is the point: in the intro this is a third paragraph of
    # mechanism aimed at someone who has not been asked anything yet; here it
    # is the answer to "why are you suddenly asking me things".
    #
    # Two sub-gates, same shape as the intro/warm-up pair above:
    #
    #  1. Blurb not yet sent -> send it and send NOTHING else this tick. The
    #     `return None` is load-bearing. Posting the blurb and the first
    #     question together would bury the invitation to ask about it under
    #     the thing it is explaining, and the developer would answer the
    #     question instead of engaging with how his corrections are used.
    #
    #  2. Blurb sent, but he may still be asking about it -> hold questions
    #     for a grace window so his follow-ups get ANSWERED (by the ordinary
    #     conversational path) rather than talked over by a seeded question.
    #     The window ends on EITHER enough messages since the blurb OR enough
    #     elapsed time -- the time escape is what stops a developer who never
    #     replies to the blurb from wedging the twin permanently silent, and
    #     it is the reason this is not a message-count gate alone.
    #
    # Fail-open on an unreadable kv dict (`readable` False), same as the
    # intro: skip the whole block, ask the question. Fail-open cannot cause a
    # duplicate blurb here because an unreadable kv dict means nothing is
    # sent, only that this block is skipped.
    # Gated on BOTH knobs. `get_inquiry_intro_enabled` stays the master lever
    # for the whole conversational arc -- its contract is a complete
    # single-lever rollback to bare questions, and a blurb still firing under
    # it would break that. `get_inquiry_rlpf_blurb_enabled` is the finer lever
    # that drops the blurb while keeping the intro and warm-up. There is also
    # no boundary to mark with the intro off: questions just start.
    if get_inquiry_intro_enabled() and get_inquiry_rlpf_blurb_enabled():
        readable, blurb_sent_at, messages_since_blurb = read_rlpf_blurb_state(store, dev_id)
        if readable:
            if blurb_sent_at is None:
                blurb_delivered, _ = await _deliver_text(
                    dev_id,
                    format_rlpf_blurb(dev_id),
                    send_dm=send_dm,
                    post_to_channel=post_to_channel,
                )
                if not blurb_delivered:
                    print(
                        f"[inquiry] dev_id={dev_id!r} RLPF blurb send failed -- "
                        f"will retry next tick",
                        flush=True,
                    )
                    return None
                record_rlpf_blurb_sent(dev_id, store, now=now)
                print(
                    f"[inquiry] dev_id={dev_id!r} RLPF blurb sent "
                    f"(once-per-developer)",
                    flush=True,
                )
                return None

            grace_messages = get_inquiry_blurb_grace_messages()
            grace_minutes = get_inquiry_blurb_grace_minutes()
            elapsed_minutes = _minutes_since(blurb_sent_at, now)
            # `elapsed_minutes is None` means the stored timestamp did not
            # parse. Treat that as the time escape having EXPIRED (proceed to
            # ask) rather than as "no time has passed": a corrupt timestamp
            # must not be able to hold the twin silent indefinitely.
            time_escape = elapsed_minutes is None or elapsed_minutes >= grace_minutes
            if messages_since_blurb < grace_messages and not time_escape:
                print(
                    f"[inquiry] dev_id={dev_id!r} qid={candidate['qid']} RLPF blurb "
                    f"follow-up grace: {messages_since_blurb} messages since blurb < "
                    f"{grace_messages} and {elapsed_minutes:.1f}m elapsed < "
                    f"{grace_minutes}m -- holding questions so follow-ups get answered",
                    flush=True,
                )
                return None

    # Turn-taking gate (quick task 260813-cqp), consulted AFTER the pacing
    # gate above returns and BEFORE the body is formatted -- ordering is
    # load-bearing (D-08): a turn-taking log line emitted before pacing
    # returns would make `test_pacing_log_line_present_only_on_suppressed_tick`
    # see two "[inquiry]" lines on an open-cap-suppressed tick instead of
    # one, breaking a currently-green test. A turn-taking-suppressed tick is
    # another "nothing sent" case: no record's state changes and no re-ask
    # budget is burned, the same no-op-on-suppression contract quiet hours
    # and pacing already honor. Three escapes keep this from ever wedging
    # the twin silent (D-02): the bootstrap rule (no `last_asked_at` on any
    # record -> the gate never fires, so the twin's first question is never
    # blocked), any single owner message re-opening the gate, and
    # `TWIN_INQUIRY_TURN_TAKING=0` disabling the gate with no redeploy.
    # `twin_last_spoke_at=intro_sent_at` (quick task 260813-inw, D-05) folds
    # the intro into the twin's side of the turn without teaching
    # `last_twin_question_at` about non-question records.
    if get_inquiry_turn_taking_enabled():
        readable, last_dev_message_at = read_developer_spoke_signal(store, dev_id)
        if readable:
            turn_reason = turn_taking_block_reason(
                records, last_dev_message_at=last_dev_message_at, twin_last_spoke_at=intro_sent_at
            )
            if turn_reason is not None:
                print(
                    f"[inquiry] dev_id={dev_id!r} qid={candidate['qid']} "
                    f"turn-taking suppressed: {turn_reason}",
                    flush=True,
                )
                return None

    # The footer-once decision (D-07) reads the SAME `records` list already
    # in hand, off the SAME `last_asked_at` field the turn-taking gate reads
    # above -- if it were tracked separately the two could disagree about
    # whether the twin has ever spoken to this developer. True (include the
    # full mechanics footer) only when NOTHING has ever been sent to this
    # developer; every later channel question is the question text alone.
    if _channel_delivery():
        include_footer = not any(record.get("last_asked_at") for record in records)
        body = format_question_channel(candidate, include_footer=include_footer)
    else:
        body = format_question_dm(candidate)
    sent, message_id = await _deliver_text(
        dev_id, body, send_dm=send_dm, post_to_channel=post_to_channel
    )
    if not sent:
        return None

    updated = apply_transition(candidate, "asked", now=now)
    if message_id:
        updated["channel_message_ids"] = list(candidate.get("channel_message_ids") or []) + [message_id]
    return store.update_question(dev_id, candidate["qid"], updated)


async def sweep_due_questions(
    store, *, now: datetime | None = None, send_dm=None, post_to_channel=None
) -> None:
    """Deliver each dev's next due question, one dev at a time, inside its
    own try/except so one dev's failure (a raising send_dm, a store hiccup)
    never stops the sweep for the others -- mirrors
    `scheduler.cron_loop.run_cron_loop`'s own per-dev exception discipline.
    Sole delivery driver: this rides the EXISTING cron tick
    (`scheduler/cron_loop.py`); a second scheduler is exactly the
    double-fire class of bug CRON-03 already solved."""
    now = now or datetime.now(timezone.utc)
    print(
        f"[inquiry] sweep pacing: max_open={get_inquiry_max_open()} "
        f"daily_budget={get_inquiry_daily_budget()}",
        flush=True,
    )
    try:
        dev_ids = store.list_dev_ids_with_questions()
    except Exception as exc:  # noqa: BLE001 - never let a store hiccup kill the sweep
        print(f"[inquiry] sweep failed to list dev_ids: {exc!r}", flush=True)
        return

    for dev_id in dev_ids:
        try:
            await deliver_due_questions(
                dev_id, store, now=now, send_dm=send_dm, post_to_channel=post_to_channel
            )
        except Exception as exc:  # noqa: BLE001 - never let one dev's failure stop the sweep
            print(f"[inquiry] dev_id={dev_id!r} delivery failed: {exc!r}", flush=True)


# --- Owner DM reply -> SKILL.md draft -> explicit yes -> corpus (Task 3) ------

_ANSWER_TEXT_MAX_CHARS = 2000

# Ground-truth chokepoint (T-ajk-01): EXACT whole-string match only. Never a
# substring/contains check -- "yes but rename it" must NOT confirm.
_CONFIRM_PHRASES = frozenset({
    "yes", "y", "yep", "yeah", "yup", "ok", "okay",
    "confirm", "confirmed", "approve", "approved",
    "save it", "file it", "ship it",
})

_DECLINE_PHRASES = frozenset({"skip", "no", "nope", "not now", "later", "pass"})

_FRONTMATTER_NAME_LINE_RE = re.compile(r"(?m)^name:\s*.*$")


def _normalize_reply(text: str) -> str:
    """Lowercase, strip surrounding whitespace and trailing punctuation.
    Used ONLY for matching against `_CONFIRM_PHRASES`/`_DECLINE_PHRASES` --
    never for storage (the verbatim reply is what gets saved as
    `answer_text`)."""
    return (text or "").strip().rstrip(".!,").strip().lower()


def is_explicit_confirmation(text: str) -> bool:
    """The ground-truth chokepoint (T-ajk-01): True only for an EXACT
    whole-string match (after normalization) against a small allowlist.
    "yes but rename it" is NOT a yes -- ambiguity is default-deny. This is
    the ONLY gate in front of this module's single `write_skill` call site
    (see `_save_confirmed_skill`)."""
    return _normalize_reply(text) in _CONFIRM_PHRASES


# NOTE (quick task 260814-6qr): as of this task `is_decline` is ALSO called
# at the confirmation step -- its docstring's sentence saying otherwise is
# now knowingly stale. It is deliberately NOT corrected below, because this
# function must stay byte-identical to commit 87b86bf for the consent-proof
# tests (`ast.get_source_segment` starts at the `def` line, so this comment
# above it does not break that byte-identity). The corrected statement lives
# here and in the module docstring above instead.
def is_decline(text: str) -> bool:
    """EXACT whole-string match (after normalization) against a small
    decline allowlist -- used at the QUESTION step (before an answer has
    been given), never at the confirmation step (where anything that isn't
    an explicit yes is already treated as a decline)."""
    return _normalize_reply(text) in _DECLINE_PHRASES


def build_sop_text(record: dict) -> str:
    """The commit short sha, its primary changed path (derived from
    `topic_key`), the question the twin asked, and the developer's verbatim
    answer -- the "SOP" text fed to `draft_skill_markdown`. The twin's own
    hypothesis is DELIBERATELY excluded (it is not even a field on this
    record): the twin's words are never evidence, only Shibasuke's -- the same
    principle the fabrication scorer applies elsewhere in this codebase.

    A record with a falsy `sha` (plan 07-08, RD-1: a seeded off-boarding
    opener) takes a SEPARATE branch instead of falling through to the
    commit-framed format string below. With an empty `sha` and an empty
    `repo`, that single format string would render a header naming an empty
    commit id and empty parentheses (`"Commit  () touched ..."`) -- which is
    exactly the text fed to the SKILL.md drafter and then shown to Kai for
    his approval, at the one moment he decides whether to approve it. The
    commit branch itself is left completely untouched, so a commit-derived
    SOP stays byte-identical to today's.

    (Quick task 260814-723.) The seeded branch used to open with
    `f"Off-boarding note from {dev_id} on {topic_key}."`. `topic_key` for a
    seeded record is the internal seeded-question identifier from
    `capture/seed_questions.py` (e.g. `seed:delivered`) -- an INTERNAL
    ROUTING KEY, not a subject. Handing that literal string to the drafter
    made it echo the key back into the skill's own retrieval metadata: a
    real answer about charger/gateway frame encoding was filed with
    `description`/`when_to_use` about "the current status of the
    off-boarding process ... in the seed project" -- a project that does not
    exist, hallucinated from `seed:delivered`. The drafter needs the
    question and the developer's answer and nothing else, so the header
    (and the dev_id and topic_key it carried) is deleted outright rather
    than reworded: no prompt wording can be trusted to un-leak a value the
    model was never handed in the first place. The commit branch below is
    deliberately untouched -- this fix is scoped to the seeded branch only."""
    if not record.get("sha"):
        return (
            f"Question asked: {record.get('question') or ''}\n"
            f"Developer's answer: {record.get('answer_text') or ''}"
        )
    topic_key = record.get("topic_key") or ""
    primary_path = topic_key.split(":", 1)[1] if ":" in topic_key else topic_key
    return (
        f"Commit {record.get('short_sha', '')} ({record.get('repo', '')}) touched {primary_path}.\n"
        f"Question asked: {record.get('question', '')}\n"
        f"Developer's answer: {record.get('answer_text', '')}"
    )


# Standard English stopwords ONLY (quick task 261020-cn8). Deliberately NOT a
# hand-picked "abstract filler" list tuned to one example: that overfits to a
# single input. The seeded name keeps the first few remaining content tokens of
# the developer's own answer, where the concrete subject words sit up front.
_SKILL_NAME_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
        "of", "to", "with", "there", "more", "this", "that", "these", "those",
        "you", "your", "it", "its", "for", "and", "or", "but", "if", "so",
        "when", "how", "which", "have", "has", "had", "in", "on", "at", "as",
        "we", "i", "my", "our", "will", "would", "can", "could", "do", "does",
        "not", "from", "by", "about", "than", "then",
    }
)
_SKILL_NAME_CONTENT_TOKENS = 5
_SKILL_NAME_MAX = 64
_SKILL_NAME_SUFFIX_LEN = 6
_SKILL_NAME_LAST_RESORT = "developer-knowledge"


def _slug_content_tokens(source: str) -> str:
    """Lowercase `source`, tokenize on non-`[a-z0-9]` runs, drop standard
    stopwords, and join the first few content tokens with hyphens. Returns
    "" when nothing sluggable remains (e.g. non-Latin or punctuation-only)."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", (source or "").lower()) if t]
    content = [t for t in tokens if t not in _SKILL_NAME_STOPWORDS]
    return "-".join(content[:_SKILL_NAME_CONTENT_TOKENS])


def fallback_skill_name(record: dict, answer_text: str = "", description: str = "") -> str:
    """The SKILL.md name for a record: `f"why-{record['short_sha']}"` when
    `short_sha` is truthy (today's exact expression, unchanged and ignoring
    both extra args), otherwise a valid slug of the developer's SUBJECT MATTER.

    Why this exists (plan 07-08): `validate_skill_frontmatter`'s name regex
    forbids a trailing hyphen, and a seeded record (RD-1: `sha` and therefore
    `short_sha` are both `""`) fed through a bare `f"why-{short_sha}"` gives
    `"why-"` -- which FAILS validation and silently dead-ends the one path that
    reaches the corpus.

    Seeded naming (quick task 261020-cn8): the old no-sha branch slugged
    `topic_key`, which for a seed question IS the seed id (`seed:trip-up`),
    producing unretrievable names like `seed-trip-up`. The name is now derived
    from the developer's VERBATIM ANSWER -- `answer_text`, else
    `record["answer_text"]` -- because the answer carries the concrete subject
    words up front, whereas the model's `description` is abstract and
    filler-first. Source order: answer -> `description` (only if the answer
    yields no sluggable token, e.g. non-Latin text) -> the fixed literal
    `developer-knowledge`; `topic_key` / the seed id is NEVER used. Slug =
    lowercase, standard English stopwords dropped, first ~5 content tokens.

    Uniqueness (quick task 261020-cn8, W4): `store.write_skill` does
    `mkdir(exist_ok=True)` + write, so two different records slugging to the
    same name would silently overwrite each other's approved skill (the old
    `seed-<id>` names were unique per question). A short DETERMINISTIC suffix
    derived from the record's `qid` is appended: two different records get
    different folders, while the SAME record re-approved resolves to the same
    name and updates its own folder. A record with no `qid` gets the bare slug.
    The result is always <= 64 chars with no trailing hyphen.
    """
    short_sha = record.get("short_sha") or ""
    if short_sha:
        return f"why-{short_sha}"
    slug = (
        _slug_content_tokens(answer_text or record.get("answer_text") or "")
        or _slug_content_tokens(description)
        or _SKILL_NAME_LAST_RESORT
    )
    qid = record.get("qid") or ""
    if not qid:
        return slug[:_SKILL_NAME_MAX].rstrip("-")
    suffix = hashlib.sha1(qid.encode("utf-8")).hexdigest()[:_SKILL_NAME_SUFFIX_LEN]
    base = slug[: _SKILL_NAME_MAX - 1 - _SKILL_NAME_SUFFIX_LEN].rstrip("-")
    return f"{base}-{suffix}"


def _rewrite_frontmatter_name(markdown: str, new_name: str) -> str:
    """Rewrite the `name:` line inside a drafted SKILL.md's frontmatter so
    the approved draft and the saved skill are identical. Prepends a
    minimal frontmatter block if the draft somehow has no `name:` line at
    all -- never raises."""
    if _FRONTMATTER_NAME_LINE_RE.search(markdown or ""):
        return _FRONTMATTER_NAME_LINE_RE.sub(f"name: {new_name}", markdown, count=1)
    return f"---\nname: {new_name}\n---\n\n{markdown or ''}"


async def _save_confirmed_skill(store, dev_id: str, record: dict, *, now: datetime, sender) -> None:
    """The module's ONE corpus-write call site (T-ajk-01). Validates the
    (possibly name-normalized) draft one last time; on failure writes
    NOTHING and notifies of the failure. On success: `store.write_skill`,
    transition to `answered` with `skill_name` recorded, and an
    acknowledgment. Reachable ONLY from `handle_owner_reply`'s
    awaiting-confirmation branch, behind `is_explicit_confirmation`.

    `sender` (quick task 260812-iv5) is a ONE-ARGUMENT async callable
    (`sender(text)`) -- `handle_owner_reply`'s local outbound helper, already
    closed over `dev_id` -- so this function stays agnostic to DM vs.
    channel delivery. Its return value is ignored, exactly as the previous
    two-argument `send_dm(dev_id, text)` was."""
    name = record.get("draft_name") or ""
    markdown = record.get("draft_markdown") or ""
    _, description = parse_skill_frontmatter(markdown)
    errors = validate_skill_frontmatter(name, description or "", name)
    if errors:
        await sender(
            "I couldn't save that skill -- its draft failed validation. Nothing was written.",
        )
        return

    store.write_skill(dev_id, name, markdown)
    updated = apply_transition(record, "answered", now=now)
    updated["skill_name"] = name
    store.update_question(dev_id, record["qid"], updated)
    await sender(f'Saved as skill "{name}". Thanks!')


# AUTHORED CONSTANT (quick task 260814-594, wording corrected by 260814-5xq)
# -- posts to a TEAM-VISIBLE Discord channel, so it is a code-reviewed
# authored constant, same discipline as `_RLPF_BLURB` and
# `_INTRO_MESSAGE_TEMPLATE` above: never model output, never operator
# free-form input, and it deliberately never passes through `_clean_question`.
# It has ZERO substitution slots on purpose. The only interpolatable field on
# the record it is offered is `draft_name`, which is derived from MODEL
# frontmatter (`parse_skill_frontmatter`) -- and no model-derived string
# should ever be assembled into a message the twin posts in front of the
# whole team. `format_confirm_nudge` accepts `record` and ignores it
# entirely; do not "improve" this by interpolating anything from it later
# without re-reading this comment.
#
# WHY this message existed at all: the live incident (2026-08-14, dev_id
# `k2`/Kai). Twice on 2026-08-14 (10:26:40 and 10:28:07 UTC) the channel
# confirmation gate below refused an explicit "yes" from a real departing
# developer -- against a record already carrying two of the twin's own known
# message ids -- printed one log line nobody but an operator would see, and
# returned False without telling him anything. `data/k2/skills/` was still
# empty; nothing had ever passed the gate. He believed he was confirming; he
# was told nothing. 594 shipped this message to fix that.
#
# WHY the wording changed again 30 minutes later (quick task 260814-5xq):
# 594's nudge never reached him. It was gated on `is_explicit_confirmation`,
# an exact whole-string match, and his message did not match it, so
# `confirm_nudge_count` stayed absent through ~10 failed attempts over ~45
# minutes -- the instruction meant to explain his problem was itself hidden
# behind his problem. Separately, the live log after deploy showed he IS
# using Discord's reply feature: the refusal reason was "replied to a
# message id registered on no record," not "no reply reference at all." The
# previous wording instructed him to perform the exact gesture the live log
# shows he was already performing -- worse than silence, because it reads as
# a canned response that isn't listening. He is almost certainly replying to
# one of the twin's own Q&A answers, posted through the SEPARATE
# `twin.harness.handle_question` path, whose message ids are never appended
# to any question record. The fix is to tell him WHICH message to reply to,
# never to register those Q&A answer ids into `channel_message_ids` --
# those posts carry no draft, and accepting a reply to one would be exactly
# the regression this module exists to prevent.
#
# AUTHORED CONSTANT (quick task 260814-6qr): the physical recovery. 594 made
# the gate fail loud; 5xq widened the trigger and named the message to reply
# to -- but that message was still an hour up a busy channel, buried behind
# ~10 of his own failed attempts. Realistically he was never going to scroll
# back and find it. The fix is not another sentence: it's to stop pointing
# at the buried message and RE-POST THE DRAFT, so the thing he must reply to
# is the most recent message in the channel, directly in front of him. The
# wording below is therefore emitted exclusively through
# `format_confirm_repost`, immediately below a re-post of the draft itself --
# "repeated directly above this line" is only true because of that pairing.
# It is the instruction half of the re-post; see `_CONFIRM_NUDGE_NO_DRAFT`
# below for the defensive fallback used when a draft cannot be carried at
# all.
#
# The wording is fixed by the plan -- do not paraphrase, regenerate, or
# shorten it. It is one paragraph; no newlines in the sent text.
_CONFIRM_NUDGE = (
    "Quick flag: nothing has been saved yet -- and I don't want you to think it "
    "has. The draft is repeated directly above this line, so you don't have to "
    "go find the older one. Reply to THIS message: \"yes\" files it, \"no\" "
    "drops it, anything else and I'll just ask again rather than guess. The "
    "draft is still open and waiting; it hasn't been dropped."
)
# NOTE (post-review correction, still 260814-6qr): an earlier draft of this
# constant said "reply with anything else and I will drop it instead" --
# describing the behavior only after the ambiguity re-ask budget
# (`_CONFIRM_REASK_MAX`) is exhausted, which is NOT what happens on the
# first two ambiguous replies (the overwhelmingly likely case, since Task 2
# exists precisely because this developer's replies are non-exact). That
# was a false statement about what happens to his consent on the FIRST
# thing he reads after the recovery finally puts the draft in front of
# him -- not an acceptable "over-warning," a claim about a different,
# scarier system than the one this module implements. Default-deny means
# nothing is FILED on ambiguity; it never meant threatening to DESTROY on
# ambiguity. The wording above states the true behavior instead: an exact
# "yes" files, an exact "no" drops, and anything else gets asked again
# rather than guessed at -- which is also the same nudge toward the two
# words that act.

# AUTHORED CONSTANT (quick task 260814-594/5xq, moved unedited to this name
# by 260814-6qr): today's proven scroll-back wording, kept byte-identical as
# the defensive fallback for the rare case a re-post cannot carry the draft
# at all (empty/whitespace `draft_markdown`, or an instruction so long no
# draft survives the length budget -- see `format_confirm_repost`). Pointing
# at the original draft post is the only correct advice left when there is
# no draft to repeat above this message.
_CONFIRM_NUDGE_NO_DRAFT = (
    "Quick flag: nothing has been saved yet -- and I don't want you to think it "
    "has. To file it I need a Discord reply landing on one specific message: the "
    "one that shows the drafted skill itself. Not my most recent message, and "
    "not my answers to your questions -- scroll back to the message with the "
    "draft in it, reply to that one, and send \"yes\". Nothing of yours gets "
    "filed on an ambiguous OK, which is why I'm this strict. The draft is still "
    "open and waiting; it hasn't been dropped."
)

# AUTHORED CONSTANT (quick task 260814-6qr, Task 2): sent on a matched reply
# that is neither an exact confirmation nor an exact decline. Says "the same
# way you just replied" instead of "reply to this message" DELIBERATELY: this
# message carries no draft, so its id is never registered (see
# `format_confirm_ambiguous_reask`), so a reply to it would land in the
# unmatched path -- the 594 dead end. He has just successfully replied to a
# registered message, so telling him to do that again is the one instruction
# guaranteed to work, and it is equally true in DM mode, where there is no
# Discord reply at all. Zero substitution slots, one paragraph, no newlines.
_CONFIRM_AMBIGUOUS_REASK = (
    "I'm not sure that was a yes, so I've done nothing -- the draft is neither "
    "saved nor dropped, it is still waiting. Send exactly \"yes\" to file it, or "
    "exactly \"no\" to drop it, the same way you just replied. Those two words "
    "are all I act on, because I would rather ask twice than file something "
    "you did not mean."
)

# Local-bound constants (this module's existing pattern: see
# `_ANSWER_TEXT_MAX_CHARS`, `_DIFF_EXCERPT_MAX_CHARS`, and
# `capture/style_capture.py::STYLE_MAX_CHARS`). `_REPOST_MAX_CHARS`
# deliberately RESTATES `twin.discord_bots._DISCORD_MAX_MESSAGE_CHARS`
# rather than importing it: this module keeps Discord out of import time by
# design (see the module docstring), `format_confirm_repost` must stay pure,
# and a lazy function-level import inside a pure formatter would drag the
# Discord package into it anyway. The two are pinned equal by
# `test_repost_max_chars_matches_discord_bots_truncation_bound` in
# tests/test_inquiry_confirm_nudge.py, a drift guard so they can never
# silently disagree.
_REPOST_MAX_CHARS = 2000
_REPOST_SEPARATOR = "\n\n"
_REPOST_TRUNCATION_MARKER = (
    "\n\n[... draft shortened to fit one Discord message -- the full version "
    "is in my earlier post ...]"
)
_REPOST_FENCE_CLOSE = "\n```"
_CONFIRM_REASK_MAX = 2


def format_confirm_nudge(record: dict) -> str:
    """The authored instruction half of the re-post (quick task 260814-594,
    wording corrected by 260814-5xq, reworked to a re-post by 260814-6qr).
    As of 260814-6qr this string is emitted ONLY through
    `format_confirm_repost`, immediately below a re-post of the draft
    itself, and must never be sent alone -- its own text asserts a draft is
    directly above it, which is true only when this discipline is honored.

    Args:
        record: Accepted but DELIBERATELY unused. Kept for signature
            parallelism with `format_rlpf_blurb`/`format_intro_message`, and
            it leaves room for per-draft wording later -- but today it
            guarantees that nothing record-derived (and therefore nothing
            model-derived) reaches this team-visible channel post.

    Returns:
        `_CONFIRM_NUDGE`, verbatim. Pure -- no store, no model, no network.
    """
    return _CONFIRM_NUDGE


def format_confirm_repost(record: dict) -> tuple[str, bool]:
    """Build the bounded re-post body: the pending draft itself, followed by
    `format_confirm_nudge`'s instruction, as ONE Discord message.

    Returns `(body, may_register)` as a SINGLE value on purpose -- the
    caller cannot register a message id for a body that does not show the
    draft, because the two are never computed separately. This is the
    consent invariant of quick task 260814-6qr, stated precisely: every id
    in `channel_message_ids` must belong to a message that SHOWS HIM THE
    DRAFT he would be filing. `may_register` is `False` for both draft-free
    outcomes below; the caller must never append an id when it is `False`.

    `post_to_channel_with_id` (twin/discord_bots.py) truncates an over-long
    body at the TAIL rather than raising, so an unbounded
    `draft + instruction` body over `_REPOST_MAX_CHARS` would silently drop
    the instruction -- the load-bearing half -- while still posting (and
    registering) the draft. This function bounds the body BEFORE the send:
    the instruction always survives intact at the tail, and the DRAFT is
    what gets trimmed, with a visible truncation marker. The trim is
    display-only -- the corpus always receives the full `draft_markdown`
    from the record (see `_save_confirmed_skill`), never the trimmed body
    built here.

    Args:
        record: Only `draft_markdown` is read. `draft_name` (model-derived
            frontmatter) and every other field deliberately never reach this
            body, for the same reason the constants above have zero
            substitution slots.

    Returns:
        `(_CONFIRM_NUDGE_NO_DRAFT, False)` when `draft_markdown` is empty or
        whitespace-only, or when the instruction alone leaves no budget for
        any draft at all. Otherwise `(body, True)`, where `body` is at most
        `_REPOST_MAX_CHARS` chars and ends with `_CONFIRM_NUDGE` intact.
    """
    instruction = format_confirm_nudge(record)
    draft = (record.get("draft_markdown") or "").strip()
    budget = _REPOST_MAX_CHARS - len(_REPOST_SEPARATOR) - len(instruction)
    keep = budget - len(_REPOST_TRUNCATION_MARKER) - len(_REPOST_FENCE_CLOSE)
    if not draft or keep <= 0:
        return _CONFIRM_NUDGE_NO_DRAFT, False
    if len(draft) > budget:
        draft = draft[:keep]
        if draft.count("```") % 2 == 1:
            draft += _REPOST_FENCE_CLOSE
        draft += _REPOST_TRUNCATION_MARKER
    return draft + _REPOST_SEPARATOR + instruction, True


def format_confirm_ambiguous_reask(record: dict) -> str:
    """The authored re-ask sent on a matched reply that is neither an exact
    confirmation nor an exact decline (quick task 260814-6qr, Task 2).

    Args:
        record: Accepted but DELIBERATELY unused, for the same reason as
            `format_confirm_nudge` -- nothing model-derived may reach a
            team-visible channel post, and accepting-but-ignoring the record
            is what guarantees that structurally rather than by convention.

    Returns:
        `_CONFIRM_AMBIGUOUS_REASK`, verbatim. Pure -- no store, no model, no
        network. Carries no draft, so its message id must never be
        registered -- see the call site in `handle_owner_reply`.
    """
    return _CONFIRM_AMBIGUOUS_REASK


def _reply_matches_record(record: dict, reply_to_message_id) -> bool:
    """True when `reply_to_message_id` is an explicit Discord reply to one of
    THIS record's own outbound messages.

    Deliberately a separate predicate from the inline check inside the
    `is_awaiting_confirmation` branch rather than a refactor of it: that
    branch's check is a consent gate with its own log line and its own
    fail-closed contract, and folding the two together would put a
    routing-convenience helper on the path to `store.write_skill`. Compares
    as strings on both sides -- Discord ids arrive as `int` from the gateway
    and as `str` from the store.
    """
    if not reply_to_message_id:
        return False
    known = record.get("channel_message_ids") or []
    return str(reply_to_message_id) in {str(known_id) for known_id in known}


async def handle_owner_reply(
    dev_id: str,
    text: str,
    store=None,
    *,
    draft=None,
    send_dm=None,
    now: datetime | None = None,
    reply_to_message_id=None,
    post_to_channel=None,
) -> bool:
    """Route one Discord message (DM or, in channel mode, a channel message)
    from the twin's owner through the answer half of the state machine.
    Returns True once it consumed the message (the caller must not fall
    through to any other path); False when the gate is off, or when no
    `asked` record can be attributed to this message (nothing outstanding to
    reply to) -- the message then falls through to Discord's other paths
    unconsumed.

    Channel delivery (quick task 260812-iv5, `_channel_delivery()`):

    - **Record selection** is reply-first, most-recently-asked-second
      (`match_question_by_message_id` then `most_recently_asked_question`)
      instead of DM mode's single-open-question `find_open_question`.
    - **The confirmation gate is reply-required.** The entire
      `is_awaiting_confirmation` branch is gated on `reply_to_message_id`
      matching one of the record's own `channel_message_ids` -- not just the
      exact-"yes" check inside it. An ambient "yes" in a public channel
      addressed to someone else must neither file the draft nor drop it;
      gating the WHOLE branch (rather than only the yes) is what achieves
      that, since the alternative (gating only the yes) would still let an
      ambient non-yes DECLINE a draft nobody meant to answer.
    - **Accepted noise** (deliberate, not a bug): while a question is open,
      ANY owner-authored message in the target channel is routed here, so an
      unrelated remark can be captured as the "answer" and produce a DRAFT.
      This is recoverable -- nothing reaches the corpus without the
      reply-gated explicit yes above -- and is the price of decision 2
      (reply-first, most-recently-asked-second attribution) rather than a
      stricter but more fragile heuristic.

    DM mode is completely unchanged: `find_open_question`, no reply
    requirement anywhere, the exact same wording and state transitions as
    before 260812-iv5.
    """
    if not get_inquisitive_enabled():
        return False

    resolved_store = store
    if resolved_store is None:
        from storage.provider import get_store

        resolved_store = get_store()

    # Turn-taking producer half (quick task 260813-cqp, D-04): record that
    # the developer said SOMETHING right here, above every attribution
    # decision below, so idle chat that matches no open question -- and is
    # therefore returned as unconsumed (`False`) -- still counts as his turn.
    # `now` may still be None at this point; `record_developer_spoke`
    # defaults it itself, so the `now = now or datetime.now(timezone.utc)`
    # line below is not moved up to feed it. Deliberately NOT gated on
    # `get_inquiry_turn_taking_enabled()` (D-05) -- recording always happens
    # so the signal is never stale when the knob is flipped on mid-sprint.
    record_developer_spoke(dev_id, resolved_store, now=now)

    records = resolved_store.list_questions(dev_id)
    if _channel_delivery():
        record = match_question_by_message_id(records, reply_to_message_id) or most_recently_asked_question(
            records
        )
    else:
        record = find_open_question(records)
    if record is None or record.get("state") != "asked":
        if _channel_delivery():
            print(
                f"[inquiry] dev_id={dev_id!r} channel: no open question to attribute this "
                "message to -- ignored.",
                flush=True,
            )
        return False

    # Freeflow-question routing (quick task 260813-k43). The module docstring
    # above used to call this "accepted noise": while a question was open, ANY
    # owner message was attributed to it, so if he asked the twin something --
    # "how does the training work?" -- his QUESTION was captured as his ANSWER
    # and drafted back at him as his own reasoning, and he never got a reply.
    # That was a defensible trade when the only expected input was an answer.
    # It stopped being one once the RLPF blurb (260813-j2z) started inviting
    # him to ask.
    #
    # An explicit Discord reply always wins: replying to the twin's question
    # IS answering it, whatever shape the text has, so the check below only
    # applies to messages that are not replies. Returning False leaves the
    # record untouched and unconsumed, so the message falls through to the
    # ordinary Q&A path and the question simply stays open.
    #
    # Quick task 261019-7ij widened the test. It used to be
    # `is_twin_directed_question`, which required BOTH a trailing "?" AND a
    # message naming the twin -- so on tsuin-j2 (2026-10-18) "what is 1+1",
    # "what is an api?" and "can you give me some examples? i don't know what
    # you mean" were all consumed as his ANSWERS, drafted as skills and filed
    # under a header asserting they were his own words. The consume guard now
    # asks only "is this a question at all?" (`reads_as_question`); the
    # "is it ABOUT THE TWIN" gate stays with `match_self_knowledge`. The
    # `discord_bots` routing site MUST use the same predicate, or every
    # message rescued here is dropped unanswered by its mention gate.
    if not _reply_matches_record(record, reply_to_message_id):
        from capture.self_knowledge import reads_as_question

        if reads_as_question(text):
            print(
                f"[inquiry] dev_id={dev_id!r} qid={record['qid']} message reads as a "
                "question, not an answer -- left unconsumed for the Q&A "
                "path; the question stays open.",
                flush=True,
            )
            return False

    now = now or datetime.now(timezone.utc)

    async def _send(body: str) -> tuple[bool, str | None]:
        """The single outbound chokepoint for this function -- every
        message it sends (drafts, acknowledgments, decline notices) goes
        through `_deliver_text` with both injected senders, so DM vs.
        channel delivery is decided in exactly one place."""
        return await _deliver_text(dev_id, body, send_dm=send_dm, post_to_channel=post_to_channel)

    async def _sender_only(body: str) -> None:
        await _send(body)

    if is_awaiting_confirmation(record):
        if _channel_delivery():
            known_ids = record.get("channel_message_ids") or []
            if not reply_to_message_id or str(reply_to_message_id) not in known_ids:
                # Diagnostic log line (quick task 260814-594): the two live
                # refusals against k2 (10:26:40 and 10:28:07 UTC) printed the
                # SAME text for two genuinely different causes -- a plain
                # message with no reply reference at all, versus a reply to a
                # twin message that belongs to no question record (very
                # plausible here: three Q&A answers went out via the separate
                # `handle_question` path between the draft and his
                # confirmations). Printed FIRST, before any nudge work below,
                # so the journal always carries the diagnosis even if
                # everything after it fails.
                if not reply_to_message_id:
                    reason = "no reply reference at all -- a plain message, not a Discord reply"
                else:
                    reason = "replied to a message id registered on no record"
                print(
                    f"[inquiry] dev_id={dev_id!r} qid={record['qid']} channel confirmation "
                    f"ignored ({reason}): reply_to_message_id={reply_to_message_id!r}, "
                    f"{len(known_ids)} known message id(s) on this record -- an explicit "
                    "Discord reply to one of this question's own messages is required "
                    "before anything is saved.",
                    flush=True,
                )

                # Fail-LOUD nudge (quick task 260814-594; trigger widened by
                # 260814-5xq). The defect this plan exists to fix: a refusal
                # he cannot see is indistinguishable from a broken twin. This
                # converts SILENCE into INSTRUCTION and never converts
                # non-consent into consent -- the `known_ids` comparison
                # above (byte-for-byte unchanged) already decided nothing may
                # be written this turn; everything below can only ever
                # produce an outbound message. It cannot reach
                # `_save_confirmed_skill`, cannot decline, cannot transition
                # the record, and cannot append to `channel_message_ids`.
                # The branch still returns False below, so the message keeps
                # falling through exactly as it does today.
                #
                # WHY WIDENED (260814-5xq): 594 gated this nudge on
                # `is_explicit_confirmation(text)`, an exact whole-string
                # match. The live log after deploy shows the refusal firing
                # with reason "replied to a message id registered on no
                # record" while `confirm_nudge_count` stayed absent -- so his
                # text was not an exact confirmation phrase, and the
                # instruction built to explain his problem was itself hidden
                # behind his problem. He hit ~10 failed attempts over ~45
                # minutes and was told nothing. The trigger is now ANY
                # message that reaches this refusal, because the person who
                # needs the instruction is precisely the person whose
                # wording does not match.
                #
                # ACCEPTED NOISE BOUND, stated as a knowing trade, not an
                # oversight: an ordinary conversational message sent while a
                # draft is pending can now consume nudge budget. That is
                # accepted. The hard cap of TWO per record (below) is what
                # bounds it, and it is why the cap must not be raised or
                # removed. One free filter already exists: a twin-directed
                # QUESTION never reaches here at all, because the
                # freeflow-question route above this branch (quick task
                # 260813-k43) returns False first -- so his questions to the
                # twin, which are frequent, cost nothing.
                #
                # This widening changes only WHO GETS TOLD, never what
                # counts as consent. The `known_ids` comparison above already
                # decided nothing may be written this turn; everything below
                # can only ever produce an outbound message.
                count = record.get("confirm_nudge_count") or 0
                nudge_id = record.get("confirm_nudge_message_id")
                is_reinstruct = False
                if count == 0:
                    should_send = True
                elif (
                    count == 1
                    and nudge_id
                    and reply_to_message_id
                    and str(reply_to_message_id) == str(nudge_id)
                ):
                    # He replied to the INSTRUCTION message itself -- proof
                    # he is engaging with it and still aiming at the wrong
                    # message. Leaving him in silence here would repeat the
                    # very defect this plan fixes, one level up.
                    should_send = True
                    is_reinstruct = True
                else:
                    # Hard cap of TWO nudges per record (count >= 2), or an
                    # unmatched second attempt that does not reply to the
                    # nudge: silent, whatever it replies to, so a repeated
                    # "yes" in a shared channel can never become a message
                    # loop.
                    should_send = False

                if should_send:
                    try:
                        body, carries_draft = format_confirm_repost(record)
                        sent, message_id = await _send(body)
                        if sent:
                            patch = {
                                "confirm_nudge_count": count + 1,
                                "confirm_nudge_sent_at": _now_iso(now),
                            }
                            # `confirm_nudge_message_id` stays exactly what
                            # it always was: routing-only bookkeeping that
                            # lets the re-instruct decision above be made
                            # WITHOUT widening the authorization set. This
                            # branch holds TWO comparisons against
                            # `reply_to_message_id` and they are NOT
                            # interchangeable. The one against
                            # `known_ids`/`channel_message_ids` decides
                            # whether anything may be WRITTEN and stays
                            # byte-for-byte as it is above. This one
                            # decides only whether to repeat a sentence, so
                            # it normalizes both sides to `str` precisely
                            # BECAUSE it is not an authorization decision.
                            # `confirm_nudge_message_id` must never be read
                            # by `_reply_matches_record`, by
                            # `match_question_by_message_id`, or by the
                            # `known_ids` comparison above -- moving it
                            # into the authorization set by any route is a
                            # consent regression, not a convenience. A
                            # poster may legitimately report success with
                            # no id (`post_to_channel_with_id` documents
                            # `(True, None)` as a valid outcome) -- in that
                            # case this key is simply omitted and the
                            # re-instruct escape cannot fire, degrading to
                            # once-only rather than raising.
                            if message_id:
                                patch["confirm_nudge_message_id"] = message_id
                            resolved_store.update_question(dev_id, record["qid"], patch)

                            # THE CONSENT INVARIANT, restated precisely
                            # because its conclusion below is the OPPOSITE
                            # of the comment this replaces, and a reader
                            # skimming the diff must not mistake the new
                            # code for the 594/5xq regression those tasks
                            # existed to prevent (quick task 260814-6qr):
                            #
                            #   Every id in `channel_message_ids` must
                            #   belong to a message that SHOWS HIM THE
                            #   DRAFT he would be filing.
                            #
                            # The bare nudge-alone message (594's original
                            # design, rejected), the twin's Q&A answer ids
                            # (5xq), and the ambiguity re-ask (Task 2) all
                            # FAIL that test -- none of them carries a
                            # draft -- and none of their ids is ever
                            # registered here or anywhere else. A RE-POST
                            # of the draft carries the SAME draft content as
                            # the original draft post whose id is already
                            # registered and already authorizes filing, so
                            # it passes by the identical standard. This is
                            # the ONE id besides the original draft post
                            # that this module has ever registered.
                            #
                            # `carries_draft` comes from `format_confirm_repost`
                            # ALONGSIDE the body it decided on, in one
                            # return value, precisely so the body actually
                            # sent and the permission to register its id can
                            # never disagree -- there is no way to reach
                            # this append with a body that does not show the
                            # draft. When the re-post carries the draft its
                            # id lands in BOTH `confirm_nudge_message_id`
                            # (routing-only, above) and
                            # `channel_message_ids` (authorizing, below);
                            # the append below is the ONLY route by which
                            # this id becomes authorization -- routing-only
                            # bookkeeping never does.
                            #
                            # Registering this id is only safe because Task
                            # 2 landed first: an ambiguous reply to this
                            # very re-post now re-asks instead of declining,
                            # so "he replies 'yes please file that' and it
                            # gets DECLINED" -- the most probable outcome of
                            # this recovery on the live evidence -- cannot
                            # happen.
                            if carries_draft and message_id:
                                existing_ids = list(record.get("channel_message_ids") or [])
                                resolved_store.update_question(
                                    dev_id,
                                    record["qid"],
                                    {"channel_message_ids": existing_ids + [message_id]},
                                )
                            print(
                                f"[inquiry] dev_id={dev_id!r} qid={record['qid']} sent "
                                f"{'re-instruction' if is_reinstruct else 'confirmation nudge'} "
                                f"({count + 1}/2) -- draft re-posted={carries_draft}, "
                                f"registered id={message_id if (carries_draft and message_id) else None!r} "
                                "-- nothing filed and nothing declined; the only record changes "
                                "are the nudge bookkeeping plus the registered id, if any.",
                                flush=True,
                            )
                        else:
                            # Do NOT write a marker on a failed post -- a
                            # marker here would permanently suppress the
                            # instruction. Precedent: `deliver_due_questions`
                            # calls `record_rlpf_blurb_sent` only after a
                            # SUCCESSFUL delivery.
                            print(
                                f"[inquiry] dev_id={dev_id!r} qid={record['qid']} confirmation "
                                "nudge send reported failure -- will retry on his next "
                                "confirmation attempt.",
                                flush=True,
                            )
                    except Exception as exc:  # noqa: BLE001 - never let the nudge
                        # crash or write; degrade to today's exact silent
                        # refusal. The live k2 backend is mid-conversation
                        # with a real departing developer.
                        print(
                            f"[inquiry] dev_id={dev_id!r} qid={record['qid']} confirmation "
                            f"nudge failed: {type(exc).__name__} -- falling back to today's "
                            "silent refusal.",
                            flush=True,
                        )
                return False
        if is_explicit_confirmation(text):
            await _save_confirmed_skill(resolved_store, dev_id, record, now=now, sender=_sender_only)
        elif is_decline(text):
            declined = apply_transition(record, "declined", now=now)
            resolved_store.update_question(dev_id, record["qid"], declined)
            await _send("No problem -- I dropped that draft. It won't be saved.")
        else:
            # WHY ambiguity stops being a decline (quick task 260814-6qr,
            # Task 2) -- read this as the OPPOSITE of a relaxation, because
            # at a glance it looks like one. Default-deny means nothing gets
            # FILED on ambiguity -- `is_explicit_confirmation` above is
            # untouched and still the only gate in front of
            # `_save_confirmed_skill`. Default-deny never required that
            # ambiguity DESTROY the draft. "yes but rename it" is not a
            # request to throw the draft away; it's a person still thinking.
            # The only two things that can move a draft to a terminal state
            # remain the two exact-match predicates above --
            # `is_explicit_confirmation` and `is_decline`, both AST-proven
            # byte-identical to commit 87b86bf.
            #
            # The live evidence that forces this: 594's nudge was gated on
            # `is_explicit_confirmation(text)`, an exact whole-string match,
            # and it NEVER FIRED across ~10 of his attempts over ~45 minutes
            # (`confirm_nudge_count` stayed absent on his record) -- direct
            # proof this developer does not send exact confirmation phrases.
            # Registering the re-post's id (Task 3) without this split would
            # make "he finally sees the draft, replies 'yes please file
            # that', and it gets DECLINED" the single most probable outcome
            # of this very recovery -- destroying the thing it recovers.
            reask_count = record.get("confirm_reask_count") or 0
            if reask_count < _CONFIRM_REASK_MAX:
                try:
                    sent, _message_id = await _send(format_confirm_ambiguous_reask(record))
                    # The re-ask's returned message id is DISCARDED and
                    # never stored under any key: there is no routing
                    # decision that needs it, and not keeping it is a
                    # STRONGER guarantee than `confirm_nudge_message_id`'s
                    # routing-only discipline (which is at least read by the
                    # re-instruct escape above). The re-ask carries no
                    # draft, so its id must never become authorization by
                    # any route, including a routing-only one.
                    if sent:
                        resolved_store.update_question(
                            dev_id,
                            record["qid"],
                            {
                                "confirm_reask_count": reask_count + 1,
                                "confirm_reask_sent_at": _now_iso(now),
                            },
                        )
                        print(
                            f"[inquiry] dev_id={dev_id!r} qid={record['qid']} ambiguous reply "
                            f"({reask_count + 1}/{_CONFIRM_REASK_MAX}) -- nothing filed, nothing "
                            "dropped, draft still open and waiting.",
                            flush=True,
                        )
                    else:
                        # Do NOT write a marker on a failed post -- same
                        # precedent as the nudge above and
                        # `record_rlpf_blurb_sent`: never mark on a failed
                        # delivery.
                        print(
                            f"[inquiry] dev_id={dev_id!r} qid={record['qid']} ambiguous re-ask "
                            "send reported failure -- record left untouched.",
                            flush=True,
                        )
                except Exception as exc:  # noqa: BLE001 - fail-safe: never
                    # crash or write on a raising sender. Leaving the record
                    # untouched rather than falling through to a decline is
                    # the point of this whole branch -- a failure here must
                    # never become a write.
                    print(
                        f"[inquiry] dev_id={dev_id!r} qid={record['qid']} ambiguous re-ask "
                        f"failed: {type(exc).__name__} -- record left untouched.",
                        flush=True,
                    )
                return True
            # Re-ask budget exhausted (quick task 260814-6qr): fall back to
            # TODAY'S exact decline behavior, so a developer replying in
            # prose forever terminates instead of looping. Residual risk
            # stated plainly: a developer who replies in prose three times
            # still loses the draft, but only after two explicit
            # instructions naming the exact words.
            print(
                f"[inquiry] dev_id={dev_id!r} qid={record['qid']} ambiguous re-ask budget "
                f"exhausted ({_CONFIRM_REASK_MAX}/{_CONFIRM_REASK_MAX}) -- declining.",
                flush=True,
            )
            declined = apply_transition(record, "declined", now=now)
            resolved_store.update_question(dev_id, record["qid"], declined)
            await _send("No problem -- I dropped that draft. It won't be saved.")
        return True

    if is_decline(text):
        declined = apply_transition(record, "declined", now=now)
        resolved_store.update_question(dev_id, record["qid"], declined)
        await _send("Got it -- I won't ask about that again.")
        return True

    answer_text = (text or "").strip()[:_ANSWER_TEXT_MAX_CHARS]

    # Raw-event dual-write, twin_question_asked/developer_answered (Phase 7
    # plan 07-05): BETA-06's actual capture mechanism -- no new endpoint, no
    # new auth path, no new elicitation surface, just this dual-write on the
    # already-running Discord channel (research/ARCHITECTURE.md Q5).
    # Appended HERE, before the drafting attempt below, deliberately:
    # research/PITFALLS.md Pitfall 4 is silent capture loss, and the
    # developer's words must be durable regardless of whether a SKILL.md
    # draft succeeds, whether validation passes, or whether he ever says
    # yes -- the existing code already keeps the answer on a drafting
    # failure; this makes the raw record equally unconditional.
    # `answer_text` here is the EXACT string about to be written to the
    # record -- not `_normalize_reply`'s normalized form, which exists only
    # for matching and must never reach storage (this module's own
    # docstring already states the verbatim reply is what gets saved).
    # Best-effort, gated on get_raw_events_enabled() (the Pitfall-7 rollback
    # lever), and resolved off the already-resolved `resolved_store` local
    # -- never re-resolved.
    if get_raw_events_enabled():
        try:
            question_payload = {
                "qid": record["qid"],
                "question": record.get("question", ""),
                "sha": record.get("sha", ""),
                "repo": record.get("repo", ""),
                "topic_key": record.get("topic_key", ""),
                "short_sha": record.get("short_sha", ""),
            }
            # Carry the score/rank that CHOSE this question, when present, so
            # the raw record itself explains why this question was asked
            # (phase criterion 2 -- the score that chose a question must be
            # recoverable).
            if record.get("selection_score") is not None:
                question_payload["selection_score"] = record["selection_score"]
            if record.get("selection_rank") is not None:
                question_payload["selection_rank"] = record["selection_rank"]

            question_event = build_raw_event(
                dev_id,
                "twin_question_asked",
                "discord_dm",
                question_payload,
                event_id=deterministic_event_id("twin_question_asked", record["qid"]),
                ts=_now_iso(now),
            )
            answered_event = build_raw_event(
                dev_id,
                "developer_answered",
                "discord_dm",
                {
                    "qid": record["qid"],
                    "answer_text": answer_text,
                    "sha": record.get("sha", ""),
                    "topic_key": record.get("topic_key", ""),
                },
                event_id=deterministic_event_id("developer_answered", record["qid"]),
                ts=_now_iso(now),
            )
            assert_raw_event_shape(question_event)
            assert_raw_event_shape(answered_event)
            resolved_store.append_raw_event(dev_id, question_event)
            resolved_store.append_raw_event(dev_id, answered_event)
        except Exception as _exc:  # noqa: BLE001 - must never break the elicitation path
            print(f"[raw_event] inquiry append failed: {type(_exc).__name__}", flush=True)

    sop_text = build_sop_text({**record, "answer_text": answer_text})

    # Quick task 260814-egu: the model now writes THREE metadata scalars
    # (name/description/when_to_use) via `draft_skill_frontmatter` and
    # nothing else -- it no longer writes the body. Measured motivation:
    # four regenerations of the model-written `## Procedure` against a real
    # developer answer produced empty steps in all four, and the
    # best-scoring candidate INVERTED his own facts (REC/SND). No
    # structural validator catches that -- faithfulness is not
    # deterministically checkable -- so the body below is composed in code
    # (`compose_skill_markdown`) from authored constants + `record["question"]`
    # + `answer_text` (appended further below), never from whatever the
    # model actually returned.
    draft_fn = draft
    if draft_fn is None:
        from capture.skill_draft import draft_skill_frontmatter

        draft_fn = draft_skill_frontmatter

    try:
        draft_markdown = draft_fn(sop_text)
    except Exception:  # noqa: BLE001 - drafting failed; keep the answer, stay `asked`
        resolved_store.update_question(dev_id, record["qid"], {"answer_text": answer_text})
        await _send("Thanks -- I saved your answer, but couldn't draft a skill from it just now.")
        return True

    resolved_name, resolved_description, resolved_when_to_use = resolve_frontmatter_fields(
        draft_markdown, record.get("question") or ""
    )
    # Passing `resolved_name or fallback_skill_name(record)` here is
    # deliberate: `compose_skill_markdown` must never emit a value-less
    # `name:` line (its own docstring explains why -- a regex hazard in
    # `_FRONTMATTER_NAME_LINE_RE` below), and letting `_rewrite_frontmatter_name`
    # take its prepend branch instead would put a SECOND frontmatter block
    # above the composed one, which `parse_skill_frontmatter` would then
    # read as the file's frontmatter -- yielding a skill with a name, no
    # description, and a stray block in the middle. With a name always
    # present, the substitution branch just below is the only reachable
    # one, and the outcome for all three name cases (valid model name /
    # invalid model name / absent model name) is identical to today's.
    draft_markdown = compose_skill_markdown(
        # Seeded (no-sha) records: the deterministic answer-slug is AUTHORITATIVE and the
        # model's drafted name is ignored (quick task 261020-cn8). Commit records are
        # byte-identical: short_sha truthy -> `resolved_name or why-{sha}`.
        name=(resolved_name if record.get("short_sha") else None)
        or fallback_skill_name(record, answer_text, resolved_description),
        description=resolved_description,
        when_to_use=resolved_when_to_use,
        question=record.get("question") or "",
        verbatim_answer_follows=bool(answer_text and answer_text.strip()),
    )

    name, description = parse_skill_frontmatter(draft_markdown)
    valid = bool(name) and not validate_skill_frontmatter(name, description or "", name)
    if not valid:
        name = fallback_skill_name(record, answer_text, resolved_description)
        draft_markdown = _rewrite_frontmatter_name(draft_markdown, name)

    # Quick task 260814-723: append his answer verbatim, deterministically,
    # in code, with no model in the loop -- BEFORE he is ever asked to
    # approve it. This exact position is load-bearing for four reasons:
    #   1. AFTER generation, never before -- his answer is evidence, and the
    #      whole point is that no model ever touches it. Feeding it back
    #      through the drafter would reintroduce the paraphrase this exists
    #      to defeat.
    #   2. AFTER parse_skill_frontmatter / validate_skill_frontmatter above
    #      -- so his prose can never be read as frontmatter.
    #   3. AFTER _rewrite_frontmatter_name -- that regex is
    #      `(?m)^name:\s*.*$` applied with count=1, and when the model's
    #      draft carries no `name:` line at all, the first match in the file
    #      would be one inside HIS answer. Appending first would let the
    #      rename land in the middle of his sentence.
    #   4. BEFORE update_question below, and therefore before confirm_text
    #      is built from this same local -- so what he is shown, what is
    #      stored, and what `_save_confirmed_skill` writes are the identical
    #      string. Moving it later would file text he never approved; that
    #      is a consent regression, not a cosmetic one.
    # Note: the drafting-FAILURE path above (the `except` that keeps
    # answer_text and returns early) deliberately does NOT get a
    # verbatim-only skill -- his answer is already durable there, in the
    # record and in raw_events.jsonl, and manufacturing a skill on that path
    # would create a second thing to file without his approval.
    draft_markdown = append_verbatim_answer(draft_markdown, answer_text)

    # Sending after the draft is stored (not before) is deliberate: a failed
    # post must still leave the answer and draft durable, exactly as today.
    resolved_store.update_question(
        dev_id,
        record["qid"],
        {"answer_text": answer_text, "draft_markdown": draft_markdown, "draft_name": name},
    )
    if _channel_delivery():
        confirm_text = f'{draft_markdown}\n\nReply to THIS message with "yes" to file this as a skill.'
    else:
        confirm_text = f'{draft_markdown}\n\nReply "yes" to file this as a skill.'
    _sent, message_id = await _send(confirm_text)
    if message_id:
        # ONE additional patch appending the posted draft's id, so a later
        # reply to THIS message can satisfy the confirmation gate above --
        # the twin posts the question first and this draft second, and the
        # developer may reply to either.
        existing_ids = list(record.get("channel_message_ids") or [])
        resolved_store.update_question(
            dev_id, record["qid"], {"channel_message_ids": existing_ids + [message_id]}
        )
    return True


__all__ = [
    "already_asked_topics",
    "apply_transition",
    "build_question_messages",
    "build_question_record",
    "build_sop_text",
    "deliver_due_questions",
    "enqueue_question_for_commit",
    "fallback_skill_name",
    "find_open_question",
    "format_confirm_ambiguous_reask",
    "format_confirm_nudge",
    "format_confirm_repost",
    "format_intro_message",
    "format_question_channel",
    "format_question_dm",
    "format_rlpf_blurb",
    "generate_question",
    "handle_owner_reply",
    "is_awaiting_confirmation",
    "is_decline",
    "is_explicit_confirmation",
    "is_topic_declined",
    "last_twin_question_at",
    "match_question_by_message_id",
    "most_recently_asked_question",
    "pacing_block_reason",
    "rank_question_candidates",
    "read_developer_spoke_signal",
    "read_intro_state",
    "read_rlpf_blurb_state",
    "record_developer_spoke",
    "record_intro_sent",
    "record_rlpf_blurb_sent",
    "score_commit_informativeness",
    "select_next_to_send",
    "sweep_due_questions",
    "topic_key_for_commit",
    "turn_taking_block_reason",
    "get_inquiry_daily_budget",
    "get_inquiry_delivery_mode",
    "get_inquiry_intro_enabled",
    "get_inquiry_intro_min_messages",
    "get_inquiry_max_open",
    "get_inquiry_max_reasks",
    "get_inquiry_turn_taking_enabled",
    "get_inquisitive_enabled",
    "is_quiet_hours",
]
