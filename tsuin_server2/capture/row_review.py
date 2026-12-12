"""Owner-only training-row review commands: `/list-rs`, `/prune-rs N...`,
`/unprune-rs N...` (quick task 261019-inh).

Purpose: let the developer SEE exactly which rows will train his twin, prune
the junk by hand, and -- the stated point -- LEARN FROM THE LISTING how to
format his interactions so they capture well. The footer is therefore the
deliverable; the commands are the mechanism.

Shape mirrors `capture/ama.py`: a lazy `from storage.provider import
get_store`, a `store=None` keyword for injection, and async handlers returning
a dict with a `"text"` key. `format_row_listing` is PURE (no store) so the cap
and the footer are testable without a filesystem.

Soft and reversible (D1): a prune sets `skipped=True` and bumps `skip_count`;
the row stays on disk and `/unprune-rs` flips it back. The claim is narrow: a
pruned row is filtered out of Twin SFT/DPO/GRPO training by
`training/local_pipeline.run()`. Retrieval at serve time, readiness counting
and the out-of-band training scripts still see it (INH-OOS-07).

Numbering is the GLOBAL 1-based position in the training file (P5), never
page-local, so `/prune-rs 3` means the same row whichever page was listed.
"""

from __future__ import annotations

import asyncio
import re

# Discord rejects a message over 2000 chars; leave headroom for the thread/reply wrapper.
_LIST_MAX_CHARS = 1900
# Default and ceiling for how many of the NEWEST rows /list-rs asks for (the cap, not N, is the guarantee).
_LIST_DEFAULT_N = 20
_LIST_MAX_N = 60
# Quote width: keeps one row to a single readable line at Discord's code-block width.
_QUOTE_MAX = 55

_NO_ROWS = "no training rows yet"

# P10 -- the teaching footer, TRANSCRIBED, not composed. Lines 1-3 are fixed prose
# (pinned as exact substrings in the tests); line 4 is the worked example whose
# indexes are computed from the listing being printed.
_FOOTER_LINES = (
    "A row trains your twin only if it is a STATEMENT in your own words that answers the",
    "question you were asked -- one durable fact or decision, and the reason behind it.",
    'Not a question back at the twin. Not an instruction like "your name is Jamy".',
)

# The legend (user-approved addition to P10, "line 3a"): it sits between the three
# teaching lines and the worked example, is pinned verbatim, and appears ONLY when
# there are rows to label (the empty corpus omits it, like the worked example).
# Its substance: `ok` means "no detector fired", NOT "this is a good row" (live rows
# 1, 2, 3 and 6 all read `ok` and none is usable); a warn is advice, never a prune.
_LEGEND_LINE = (
    'Markers: ok = no detector fired, NOT "keep this"; '
    "warn = advice only (a question or instruction), nothing is auto-pruned."
)

# Quick task 261020-axq -- training provenance legend. ONE added line, emitted right
# after `_LEGEND_LINE` (which is unchanged). Same register as the legend above.
_TRAINED_LEGEND_LINE = (
    "t60 = last trained into adapter v60; blank = considered but not trained; "
    "t? = trained-state not recorded yet."
)

# Quick task 261019-pwl -- the LISTING shows a SUBSET of the shared target vocabulary.
#
# DELIBERATE DIVERGENCE from 261019-inh's P3 (not drift). P3 made
# `training.dataset_builder.classify_target_reason` the one vocabulary shared by the
# heuristic pruner and this listing, and rejected a flag that would make that function
# answer differently depending on who asks. That still holds: the function is untouched
# and has no flag. What differs is the two consumers' JOBS. The pruner's job is data
# hygiene (a target with no terminal punctuation may be a genuinely truncated
# generation, so `prune_rows` keeps dropping `truncated`). The listing's job is
# TEACHING the developer what to write next, and "your answer does not end with a full
# stop" is not advice anyone can act on. So the exclusion lives HERE, at the listing's
# own call site (`_marker`), and nowhere else.
#
# Measured on tsuin-ada, 2026-10-19: `truncated` fired on 68 of demo-dev's 122 commit
# rows (56%), lengths min=214 median=499 max=1302 -- the developer's LONGEST reasoning
# -- and 48 of the 68 were flagged for nothing but ending in `>` (a closing tag, absent
# from `_TERMINAL_CHARS`). A marker that fires on the majority of good rows also
# devalues the markers beside it. The user was offered adding `>` to `_TERMINAL_CHARS`
# and DECLINED: that constant is shared with a pruner that has no live observer today
# (`TWIN_PRUNE_DATASET` ships off). `training/dataset_builder.py` is NOT modified.
#
# The two sets below are a declared PARTITION of the classifier's vocabulary. Their union
# is gated against the reasons `classify_target_reason` can actually return, read out of
# its source, by test_pwl_partition_union_equals_every_reason_the_classifier_can_emit --
# so a reason added to the classifier next year belongs to neither half and FAILS that
# test until a human chooses. `_marker` consults the HIDDEN half on purpose: an
# unassigned new reason is therefore SHOWN (loud, a reader sees `warn <newthing>`)
# rather than silently dropped from the teaching surface (invisible).
_LISTING_HIDDEN_REASONS = frozenset({"truncated"})
# The declared other side of the partition. Deliberately NOT consulted at runtime, only
# by the partition test -- do not collapse the two sets into one.
_LISTING_VISIBLE_REASONS = frozenset(
    {"empty", "non_answer", "unclosed_think", "degenerate", "question", "instruction"}
)

_USAGE = {
    "list": (
        "usage: /list-rs [N]  -- show the newest N active rows (1-%d, default %d); "
        "pruned rows are hidden.  /list-rs all [N] includes pruned rows; "
        "/list-rs pruned [N] shows only pruned rows"
    ) % (_LIST_MAX_N, _LIST_DEFAULT_N),
    "prune": "usage: /prune-rs N [N ...]  -- row numbers as printed by /list-rs",
    "unprune": "usage: /unprune-rs N [N ...]  -- row numbers as printed by /list-rs",
    "show": "usage: /show-rs N  -- full detail for one row number as printed by /list-rs",
}

# Quick task 261020-9f3 -- `/show-rs N` caps. Each of the four sub-parts is capped
# INDEPENDENTLY, before assembly, so the reply is bounded by sum(caps)=1600 plus a
# small fixed overhead (header, labels, marker sentence) -- always < _LIST_MAX_CHARS
# with no post-assembly trimming. Do not raise a cap without re-checking that sum.
_SHOW_QUESTION_MAX = 500
_SHOW_THINK_MAX = 300
_SHOW_ANSWER_MAX = 350
_SHOW_CORRECTION_MAX = 450

_NONE_RECORDED_BOTH = "(none recorded -- built from git history, not a live exchange)"
_NONE_RECORDED_ONE = "(none recorded)"


def _target_text(row: dict) -> str:
    """`messages[3]["content"]` -- the developer's own text, the target the trainer learns."""
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) > 3 and isinstance(msgs[3], dict):
        return str(msgs[3].get("content") or "")
    return ""


def _msg_content(row: dict, i: int) -> str:
    """`messages[i]["content"]` as a str; "" on ANY malformed shape. Never raises."""
    try:
        msgs = row.get("messages")
        if isinstance(msgs, list) and len(msgs) > i and isinstance(msgs[i], dict):
            return str(msgs[i].get("content") or "")
    except Exception:
        pass
    return ""


_SCAFFOLD_RES = (
    re.compile(r"\A\s*code committed\s*<code>\n?(.*?)\n?</code>\s*\Z", re.DOTALL),
    re.compile(r"\A\s*question asked\s*<question>\n?(.*?)\n?</question>\s*\Z", re.DOTALL),
)


def _question_text(row: dict) -> str:
    """`messages[1]` with the `code committed`/`<code>` or `question asked`/
    `<question>` scaffold stripped. Content matching neither scaffold is returned
    UNCHANGED (do not guess). "" on a malformed row."""
    raw = _msg_content(row, 1)
    for rx in _SCAFFOLD_RES:
        m = rx.match(raw)
        if m:
            return m.group(1).strip()
    return raw


def _twin_think(row: dict) -> str:
    """The text between `<think>` and `</think>` in `messages[2]`, else ""."""
    m = re.search(r"<think>(.*?)</think>", _msg_content(row, 2), re.DOTALL)
    return m.group(1).strip() if m else ""


def _twin_answer(row: dict) -> str:
    """The text after `</think>` in `messages[2]`; the whole content when there is
    no `</think>` (a stray leading `<think>` tag is dropped so no tag text leaks);
    "" on a malformed row."""
    raw = _msg_content(row, 2)
    if "</think>" in raw:
        return raw.split("</think>", 1)[1].strip()
    return raw.replace("<think>", "").strip()


def _cap(text: str, cap: int) -> str:
    """Cut an over-cap part to (cap - len(marker)) and append the shown marker, so the
    result is never longer than `cap`. An in-cap part is returned unchanged."""
    if len(text) <= cap:
        return text
    marker = f"... [truncated, {len(text)} chars total]"
    return text[: max(0, cap - len(marker))] + marker


# Sentinel default for row.get("trained_in") so ABSENT and [] are DISTINGUISHED.
# Collapsing them is the confident-lie failure this feature exists to prevent.
_ABSENT = object()


def _trained_suffix(row) -> str:
    """Training-provenance suffix by FIELD PRESENCE: a non-empty `trained_in` list ->
    `t{max}`; present-and-empty `[]` -> "" (considered, never trained); ABSENT -> `t?`.

    `t?` is UNKNOWN (no run has stamped this row yet, or it predates the feature) and
    must NEVER be rendered as blank or "untrained": showing unknown as never-trained is
    a confident lie. Total-failure-safe: a non-dict row or a malformed `trained_in`
    (not a list of ints) returns `t?`, never "" and never a crash.

    `trained_in` is a DERIVED cache of the per-adapter train_manifest.json (the source
    of truth), orthogonal to `skipped` (forward intent): a row may hold both."""
    try:
        t = row.get("trained_in", _ABSENT)
        if t is _ABSENT:
            return "t?"
        if isinstance(t, list):
            if not t:
                return ""
            if any(isinstance(x, bool) or not isinstance(x, int) for x in t):
                return "t?"
            return f"t{max(t)}"
    except Exception:
        pass
    return "t?"


def _trained_expansion(suffix: str) -> str:
    """The /show-rs header's long form of `_trained_suffix`, derived from it so the two
    surfaces cannot disagree."""
    if suffix == "t?":
        return "training history not recorded"
    if suffix == "":
        return "not yet trained"
    return f"trained in v{suffix[1:]}"


def _marker_gloss(marker: str) -> str:
    if marker == "pruned":
        return "pruned: skipped by /prune-rs, so it is left out of training; /unprune-rs restores it."
    if marker == "warn question":
        return "warn question: reads as a question back at the twin, not a statement it can learn."
    if marker.startswith("warn "):
        return f"{marker}: advice only, nothing is auto-pruned."
    return "ok: only means no detector fired -- it does not mean keep this."


def format_row_detail(row: dict, idx: int, total: int) -> str:
    """One row's anatomy: QUESTION, TWIN ANSWER (think + answer), YOUR CORRECTION.

    PURE and total-failure-safe. The header marker comes from `_marker` -- the
    same function `/list-rs` uses -- so the two surfaces cannot disagree. Every
    sub-part is capped independently (`_SHOW_*_MAX`), so the whole reply stays
    under `_LIST_MAX_CHARS` without any final trimming."""
    marker = _marker(row)
    prov = str((row.get("provenance") if isinstance(row, dict) else None) or "unknown")[:30]
    header = f"Row {idx}/{total} -- {prov} -- {marker} -- {_trained_expansion(_trained_suffix(row))}"

    think, answer = _twin_think(row), _twin_answer(row)
    if not think and not answer:
        think = answer = _NONE_RECORDED_BOTH
    else:
        think = think or _NONE_RECORDED_ONE
        answer = answer or _NONE_RECORDED_ONE

    return "\n".join([
        header,
        "QUESTION:",
        _cap(_question_text(row), _SHOW_QUESTION_MAX),
        "TWIN ANSWER -- think:",
        _cap(think, _SHOW_THINK_MAX),
        "TWIN ANSWER -- answer:",
        _cap(answer, _SHOW_ANSWER_MAX),
        "YOUR CORRECTION:",
        _cap(_target_text(row), _SHOW_CORRECTION_MAX),
        _marker_gloss(marker),
    ])


def _quote(text: str) -> str:
    """Single-line, fence-safe, truncated to `_QUOTE_MAX` with an ellipsis."""
    one = " ".join((text or "").split()).replace("`", "'")
    if len(one) > _QUOTE_MAX:
        one = one[: _QUOTE_MAX - 3].rstrip() + "..."
    return one


def _marker(row: dict) -> str:
    """`pruned` for a skipped row, `warn {reason}` when the shared target
    classifier objects with a reason worth showing, else `ok`. `ok` means "no
    detector fired, or the one that fired is not actionable advice" -- NOT
    "good row", which is why the footer teaches the positive criterion.

    The exclusion of `_LISTING_HIDDEN_REASONS` lives HERE, on purpose, and not
    in `classify_target_reason`: the pruner keeps using the full vocabulary.
    See the constant block above for the divergence from 261019-inh's P3 and
    the measurement that motivates it."""
    if row.get("skipped") is True:
        return "pruned"
    from training.dataset_builder import classify_target_reason, is_dictated_row  # lazy: keep this module light

    if is_dictated_row(row):  # developer-dictated `Reply w/` is authoritative: never warn
        return "ok"
    reason = classify_target_reason(_target_text(row))
    if reason and reason not in _LISTING_HIDDEN_REASONS:
        return f"warn {reason}"
    return "ok"


def _example_indexes(shown: list[tuple[int, str]]) -> list[int]:
    """P10's selection rule over the rows ACTUALLY SHOWN, in listing order:
    first two `warn` indexes; extend with `pruned`; if still fewer than two,
    extend with the newest shown index; dedupe, keep order, at most two."""
    picks = [i for i, m in shown if m.startswith("warn ")]
    picks += [i for i, m in shown if m == "pruned" and i not in picks]
    if len(picks) < 2:
        picks.append(max(i for i, _ in shown))
    out: list[int] = []
    for i in picks:
        if i not in out:
            out.append(i)
    return out[:2]


def _count_line(total: int, lo: int, hi: int, p: int, view: str) -> str:
    """The first listing line. `all`, and `active` with nothing pruned, keep today's exact
    wording (this is what makes a zero-pruned corpus byte-identical to before 261020-gio);
    the other two views say how many rows are pruned and whether they are hidden."""
    if view == "pruned":
        return f"{total} rows total ({p} pruned); showing {lo}-{hi}"
    if view == "active" and p > 0:
        return f"{total} rows total ({p} pruned, hidden); showing {lo}-{hi}"
    return f"{total} rows total, showing {lo}-{hi}"


def _no_subset_message(view: str, total: int, p: int) -> str:
    """Single fence-free line for a view with nothing to show (never goes through `_render`,
    which would index an empty window)."""
    if view == "pruned":
        return f"none pruned: all {total} rows are active -- see them with /list-rs"
    return f"no active rows: all {p} of {total} rows are pruned -- see them with /list-rs all"


def _render(total: int, window: list[tuple[int, dict]], p: int = 0, view: str = "all") -> str:
    lo, hi = window[0][0], window[-1][0]
    marked = [(idx, _marker(row)) for idx, row in window]
    # Label = marker + training-provenance suffix (blank suffix -> just the marker).
    labels = [f"{m} {_trained_suffix(row)}".rstrip() for (_, row), (_, m) in zip(window, marked)]
    mw = max(len(lab) for lab in labels)
    iw = len(str(hi))
    lines = [
        f"{idx:>{iw}}. {lab:<{mw}}  {_quote(_target_text(row))}"
        for (idx, row), lab in zip(window, labels)
    ]
    cited = _example_indexes(marked)
    example = (
        f"Prune the rest: /prune-rs {' '.join(str(i) for i in cited)} "
        f"| undo: /unprune-rs {cited[0]} | see this again: /list-rs"
    )
    return "\n".join(
        [_count_line(total, lo, hi, p, view), "```", *lines, "```", "", *_FOOTER_LINES, _LEGEND_LINE, _TRAINED_LEGEND_LINE, example]
    )


def format_row_listing(rows: list[dict], limit: int | None = None, view: str = "active") -> str:
    """Render the newest rows (newest-first assembly under `_LIST_MAX_CHARS`,
    emitted oldest-first so it reads in file order).

    `view` (quick task 261020-gio): `active` (default) HIDES pruned rows, `all` shows
    every row, `pruned` shows only pruned rows. Hiding is display-only: indexes are
    enumerated over the FULL corpus before filtering, so a shown row keeps its original
    GLOBAL index (gaps are correct) and a hidden row is still `rows[i-1]` for /show-rs and
    /unprune-rs.

    Two PINNED line formats (P6): the first line is `{total} rows total,
    showing {lo}-{hi}` with GLOBAL 1-based indexes (`all` view, or `active` with nothing
    pruned); with pruned rows it reads `{total} rows total ({p} pruned, hidden); showing
    {lo}-{hi}` (`active`) or `{total} rows total ({p} pruned); showing {lo}-{hi}`
    (`pruned`). Each row line is
    `{idx}. {marker} {suffix}  {quote}` (suffix possibly empty), marker one of `ok` /
    `pruned` / `warn {reason}`, suffix `t{N}` / blank / `t?` (261020-axq).
    The footer is P10, six lines after one blank line (three teaching lines, the
    legend, the trained-in legend, the worked example); the empty corpus gets `no training rows yet` plus
    the three teaching lines and NO legend and NO worked example (nothing to label,
    no real index to cite).
    """
    if not rows:
        return "\n".join([_NO_ROWS, "", *_FOOTER_LINES])

    total = len(rows)
    numbered = list(enumerate(rows, start=1))  # FULL corpus first: indexes never renumber
    p = sum(1 for r in rows if r.get("skipped") is True)
    if view == "pruned":
        subset = [(i, r) for i, r in numbered if r.get("skipped") is True]
    elif view == "all":
        subset = numbered
    else:
        view = "active"
        subset = [(i, r) for i, r in numbered if r.get("skipped") is not True]
    if not subset:
        return _no_subset_message(view, total, p)

    n = _LIST_DEFAULT_N if limit is None else limit
    n = max(1, min(int(n), _LIST_MAX_N, len(subset)))

    # The footer and count line are part of the message, so the cap is enforced on
    # the whole rendering: shed the OLDEST shown row until it fits.
    while True:
        text = _render(total, subset[len(subset) - n:], p, view)
        if len(text) <= _LIST_MAX_CHARS or n == 1:
            return text
        n -= 1


def _parse_list_args(args: str) -> tuple[str, int | None] | None:
    """`/list-rs` arguments -> (view, limit), or None for usage. Accepts nothing, `N`,
    `all [N]`, `pruned [N]` (view keyword case-insensitive); N is all digits and >= 1."""
    toks = args.split()
    if not toks:
        return "active", None
    if len(toks) == 1 and re.fullmatch(r"[0-9]+", toks[0]):
        return ("active", int(toks[0])) if int(toks[0]) >= 1 else None
    if toks[0].lower() in ("all", "pruned") and len(toks) <= 2:
        view = toks[0].lower()
        if len(toks) == 1:
            return view, None
        if re.fullmatch(r"[0-9]+", toks[1]) and int(toks[1]) >= 1:
            return view, int(toks[1])
    return None


def _parse_indexes(args: str, total: int) -> tuple[list[int] | None, str | None]:
    """All-or-nothing parse (P7). Returns (indexes, None) or (None, error)."""
    out: list[int] = []
    for tok in args.split():
        if not re.fullmatch(r"[0-9]+", tok) or not (1 <= int(tok) <= total):
            shown = tok.replace("`", "'")[:20]
            return None, f"Nothing changed: `{shown}` is not a row number between 1 and {total}."
        i = int(tok)
        if i not in out:
            out.append(i)
    return out, None


async def handle_row_review_command(dev_id: str, action: str, args: str = "", *, store=None) -> dict:
    """Single entry point the bot calls. `action` is `list`, `show`, `prune` or `unprune`;
    `args` is the raw argument string after the command. Returns {"text": str}."""
    from storage.provider import get_store  # lazy: same idiom as capture/ama.py

    if action not in _USAGE:
        return {"text": f"unknown row-review action: {action!r}"}

    store = store or get_store()
    rows = await asyncio.to_thread(store.list_training_rows, dev_id)
    args = (args or "").strip()

    if action == "list":
        if not rows:
            return {"text": format_row_listing([])}
        parsed = _parse_list_args(args)
        if parsed is None:
            return {"text": _USAGE["list"]}
        view, limit = parsed
        return {"text": format_row_listing(rows, limit=limit, view=view)}

    if action == "show":
        # Read-only, placed BEFORE the prune/unprune write path. Exactly one row.
        if not rows:
            return {"text": _NO_ROWS}
        if not args:
            return {"text": _USAGE["show"]}
        indexes, err = _parse_indexes(args, len(rows))
        if err:
            return {"text": err}
        if len(indexes) != 1:
            return {"text": _USAGE["show"]}
        return {"text": format_row_detail(rows[indexes[0] - 1], indexes[0], len(rows))}

    # prune / unprune
    if not rows:
        return {"text": _NO_ROWS}
    if not args:
        return {"text": _USAGE[action]}
    indexes, err = _parse_indexes(args, len(rows))
    if err:
        return {"text": err}

    row_ids: list[str] = []
    by_id: dict[str, int] = {}
    for i in indexes:
        rid = rows[i - 1].get("row_id")
        if not rid:
            return {"text": f"Nothing changed: row {i} has no row_id, so it cannot be addressed safely."}
        row_ids.append(rid)
        by_id[rid] = i

    skipped = action == "prune"
    result = await asyncio.to_thread(store.update_training_rows_skipped, dev_id, row_ids, skipped)

    def _fmt(ids: list[str]) -> str:
        return ", ".join(f"{by_id[r]} ({r[:8]})" for r in ids if r in by_id)

    verb = "Pruned" if skipped else "Unpruned"
    parts = []
    if result["updated"]:
        parts.append(f"{verb}: {_fmt(result['updated'])}")
    if result["unchanged"]:
        parts.append(f"Already {'pruned' if skipped else 'not pruned'} (unchanged): {_fmt(result['unchanged'])}")
    if result["not_found"]:
        parts.append(f"Not found on disk: {_fmt(result['not_found'])}")
    if result["updated"]:
        undo = "/unprune-rs" if skipped else "/prune-rs"
        parts.append(f"Undo: {undo} {' '.join(str(by_id[r]) for r in result['updated'])}")
    text = "\n".join(parts) or "Nothing changed."
    if len(text) > _LIST_MAX_CHARS:
        text = (
            f"{verb} {len(result['updated'])} row(s); {len(result['unchanged'])} unchanged; "
            f"{len(result['not_found'])} not found. Run /list-rs to see the result."
        )
    return {"text": text}
