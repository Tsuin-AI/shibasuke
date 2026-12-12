"""Corpus-to-dataset builders (TRN-03, D-03, D-07): turn CorpusStore-shaped
training rows into the SFT/DPO/PPO datasets the three training stages
consume.

Storage boundary (D-15/D-16): this module NEVER touches `data/{dev_id}/...`
paths directly -- callers pass in `rows` already read via
`CorpusStore.list_training_rows(dev_id)`, sliced through `split_heldout`
first. No direct filesystem read/write belongs in this file.

DPO negatives (D-07, locked): `rejected` is the twin's actually-stored
original hypothesis (`messages[2]`), NEVER a fresh `model.generate()`
sample -- this module has no model/generation dependency at all, by design.

DPO format-symmetry (RESEARCH Assumption A1, Open Question 1 -- explicitly
left to the planner by 03-CONTEXT.md D-07): `rejected` (the twin turn)
naturally carries a `<think>...</think>` prefix; `chosen` (the developer's
plain-text feedback) does not. Left asymmetric, DPO's implicit preference
signal can key on "shorter / no-think-block" rather than actual content --
a structural confound (RESEARCH Pitfall 5). DEFAULT (`think_symmetry=True`):
wrap `chosen` in a matching empty `<think></think>` so the preference signal
isolates content. Exposed as a toggle so it can be disabled; validate this
default downstream in 03-05 by checking post-DPO generations retain
reasoning blocks.
"""

from __future__ import annotations

import math
import os
import re
from typing import Iterable

try:
    # Pure stdlib string parser -- no filesystem/model dependency is added.
    from capture.chatml import parse_reply_directive
except ImportError:  # pragma: no cover - e.g. modal_app ships only training/
    def parse_reply_directive(text):  # type: ignore[misc]
        """Fallback when `capture` is not importable: no directive support."""
        return None

try:
    from datasets import Dataset  # type: ignore
except ImportError:  # pragma: no cover - datasets is a training-env dependency
    Dataset = None  # type: ignore


HELDOUT_MIN_N = 20
HELDOUT_TARGET_FRACTION = 0.10
HELDOUT_MAX_FRACTION = 0.20


def _default_heldout_n(n_rows: int) -> int:
    """Resolve the default held-out count for a corpus of `n_rows`
    well-formed rows (FIX 2, D-03).

    Precedence: `TWIN_HELDOUT_N` from env (read at call time, mirrors the
    minimal stdlib env-access convention already established in
    capture/config.py) if it is SET AND PARSES returns it VERBATIM -- an
    explicit operator value is an override and deliberately BYPASSES the
    proportional rule below; only `split_heldout`'s never-empty-training
    clamp still applies to it. If it is set but does NOT parse, this falls
    through to the proportional rule rather than silently collapsing to 1
    -- a typo should not quietly shrink the held-out set to a single row.

    Otherwise: `min(max(HELDOUT_MIN_N, ceil(HELDOUT_TARGET_FRACTION *
    n_rows)), max(1, floor(HELDOUT_MAX_FRACTION * n_rows)))`.

    THE RULE, four parts, all load-bearing:

    1. WHY A FLOOR OF 20 (`HELDOUT_MIN_N`): a single held-out row makes the
       pipeline's own eval a coin flip by construction -- today's retrain
       reported `heldout_n: 1` on a 446-row corpus. The floor exists to
       make the DEFAULT eval mean something, not to hit a round number.
    2. WHY 10% AS THE TARGET (`HELDOUT_TARGET_FRACTION`): it scales the
       held-out set with the corpus, so a bigger corpus buys a
       better-resolved eval instead of the same single row forever.
    3. WHY A 20% CAP (`HELDOUT_MAX_FRACTION`): training must always keep
       the large majority of the corpus. The cap is what GUARANTEES at
       least 80% of well-formed rows stay in training, and is the reason a
       25-row corpus holds out 5 rather than 20 (the floor).
    4. WHY `max(1, ...)` INSIDE THE CAP: a tiny corpus must still hold out
       SOMETHING rather than nothing, so the 3-row development fixtures
       behave exactly as they do today and no existing caller loses its
       eval set entirely.

    THIS IS A DELIBERATE CHANGE TO TRAINING BEHAVIOUR, not a refactor: on
    the 446-row S2 corpus, the training set goes from 445 rows to 401.
    """
    raw = os.environ.get("TWIN_HELDOUT_N")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass  # fall through to the proportional rule -- see docstring

    desired = max(HELDOUT_MIN_N, math.ceil(HELDOUT_TARGET_FRACTION * n_rows))
    cap = max(1, math.floor(HELDOUT_MAX_FRACTION * n_rows))
    return min(desired, cap)


def is_wellformed_row(row: dict) -> bool:
    """True iff `row` carries a complete 4-turn ChatML conversation
    (system, tool/user, twin-assistant, developer-feedback) with a `content`
    on each of the first four turns.

    Data hygiene (surfaced by the 03-07 live run): some stored feedback rows
    are partial (`commit_sha` + `feedback` only, no `messages`) — e.g. feedback
    appended for a commit that never produced a hypothesis row. Those rows are
    not trainable OR scorable (every builder here, and the eval harness, index
    `messages[0:2]`/`messages[2]`/`messages[3]`), so they are dropped at the
    single entry points rather than KeyError-ing mid-run.
    """
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        return False
    return all(isinstance(m, dict) and "content" in m for m in msgs[:4])


def count_corrections(rows: list[dict]) -> int:
    """Number of TRAINABLE correction rows in `rows`: complete 4-turn ChatML
    rows (`is_wellformed_row`) that the developer has not manually pruned.

    This is what the train-floor (`TWIN_TRAIN_MIN_CORRECTIONS`, quick
    261031-rmz) counts. It deliberately does NOT use `store.counts()` (which
    counts raw JSONL lines): partial `commit_sha`+feedback rows with no
    `messages`, style rows, and `skipped is True` rows (dropped by
    `drop_skipped_rows` before training) are not corrections the trainer can
    use, so they must not count toward "enough data to train".
    """
    return sum(
        1 for r in rows
        if isinstance(r, dict) and is_wellformed_row(r) and r.get("skipped") is not True
    )


def apply_train_window(rows: list[dict], window: int) -> tuple[list[dict], list[dict]]:
    """Sliding training window (`TWIN_TRAIN_WINDOW`, quick 261031-rmz).

    Returns `(kept, windowed_out)`. `window <= 0` is the default and returns
    `(rows, [])` -- `rows` itself, untouched, so a run with the knob off is
    byte-identical to before. `window > 0` first drops malformed rows (so the
    window counts real corrections, exactly as `split_heldout` would) and keeps
    the most-recent `window` of them in their original order; the older
    well-formed rows come back as `windowed_out` for manifest provenance.

    Applied BEFORE `split_heldout`: the held-out set is carved from inside the
    window and so still scores the CURRENT voice. Pure and non-mutating.
    """
    if window <= 0:
        return rows, []
    wellformed = [r for r in rows if is_wellformed_row(r)]
    if len(wellformed) <= window:
        return wellformed, []
    return wellformed[-window:], wellformed[:-window]


def split_heldout(rows: list[dict], n: int | None = None) -> tuple[list[dict], list[dict]]:
    """Split `rows` into (train_rows, heldout_rows) by temporal last-N (D-03).

    `rows` are already in commit/insertion order (CorpusStore.list_training_rows
    returns rows in file-append order). Malformed/partial rows are dropped first
    (see is_wellformed_row) so neither the training set nor the held-out eval
    set ever contains a row missing its `messages`, and so the proportional
    rule below is computed over well-formed rows, not raw rows that will be
    dropped anyway. The held-out set is the temporal LAST `n` well-formed
    rows; the rest is training data. `n` defaults to `_default_heldout_n`'s
    rule -- the ONE place it lives (env override, else proportional to
    corpus size; see that function's docstring) -- and is always clamped to
    at most len(rows) - 1 so the training set is never emptied by an
    over-large N. That clamp is the ONLY one that still applies to an
    explicit `n=` or `TWIN_HELDOUT_N` override.
    """
    rows = [r for r in rows if is_wellformed_row(r)]
    if not rows:
        return [], []
    if n is None:
        n = _default_heldout_n(len(rows))
    n = max(0, min(n, len(rows) - 1))
    if n == 0:
        return list(rows), []
    return list(rows[:-n]), list(rows[-n:])


def _to_dataset(gen) -> Iterable[dict]:
    """Wrap a generator function in an HF Dataset when `datasets` is
    available (the Standard Stack idiom, RESEARCH/PATTERNS "generator ->
    Dataset.from_generator"); fall back to a plain list of dicts otherwise
    so callers/tests never hard-depend on `datasets` being importable.

    An empty corpus is handled explicitly: Dataset.from_generator cannot
    infer a schema from zero yielded rows (DatasetGenerationError), so an
    empty generator short-circuits to an empty list instead.
    """
    materialized = list(gen())
    if not materialized:
        return []
    if Dataset is not None:
        return Dataset.from_generator(lambda: iter(materialized))
    return materialized


# Think-symmetry wrapper (D-07/RESEARCH Pattern 3, Pitfall 5, Assumption A1):
# the twin's stored turn naturally carries a `<think>...</think>` prefix; the
# developer's plain-text target does not. Left asymmetric, a preference/loss
# signal can key on "has a think block" rather than actual content. ONE
# constant, ONE helper -- shared by build_dpo_dataset and build_sft_dataset --
# so both stages can never drift into teaching different target shapes.
_THINK_SYMMETRY_PREFIX = "<think></think>\n\n"


def _assistant_target(text: str, think_symmetry: bool) -> str:
    """Wrap `text` in the shared empty-think prefix when `think_symmetry`,
    else return it unwrapped. The single definition of the SFT/DPO target's
    structural shape (see module docstring on the two stages teaching one
    target shape, not two)."""
    return f"{_THINK_SYMMETRY_PREFIX}{text}" if think_symmetry else text


def normalize_reply_directive_row(row: dict) -> dict:
    """Train-load counterpart of the capture-time `Reply w/ "<text>"` rewrite.

    If the row's correction (feedback.free_text, falling back to
    messages[3]["content"]) is a `Reply w/ "<text>"` directive, return a NEW
    row whose messages[3] content and feedback.free_text are the unwrapped
    `<text>` and whose feedback.reply_directive keeps the original raw string.
    This corrects already-captured raw directive rows at corpus-build time with
    no data migration.

    Pure, non-mutating and idempotent: a non-directive row (or an already
    normalized one, whose unwrapped text no longer matches the prefix) is
    returned unchanged; the prompt (messages[0:2]) and the rejected twin turn
    (messages[2]) are never touched.

    Args:
        row: A ChatML training row.

    Returns:
        The same row object if nothing to normalize, else a normalized copy.
    """
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 4:
        return row
    feedback = row.get("feedback") or {}
    candidate = feedback.get("free_text")
    if candidate is None:
        candidate = messages[3].get("content")
    directive = parse_reply_directive(candidate)
    if directive is None:
        return row
    new_messages = list(messages)
    new_messages[3] = {**messages[3], "content": directive}
    new_feedback = {
        **feedback,
        "free_text": directive,
        "reply_directive": feedback.get("reply_directive") or candidate,
    }
    return {**row, "messages": new_messages, "feedback": new_feedback}


def is_dictated_row(row: dict) -> bool:
    """True iff the row's correction was dictated by the developer via
    `Reply w/ "<text>"` (it carries a non-empty `feedback.reply_directive`).

    A dictated correction is authoritative: the developer typed exactly what
    the twin should have said, so the question/instruction target heuristics
    (which exist to catch bot-poking chatter) must not flag or prune it.
    Pure and total: any malformed input returns False.
    """
    if not isinstance(row, dict):
        return False
    feedback = row.get("feedback")
    if not isinstance(feedback, dict):
        return False
    return bool(feedback.get("reply_directive"))


def _anchor_count(n_train: int, frac: float) -> int:
    """How many anchor rows make anchors ~`frac` of the FINAL mix:
    a / (n + a) = frac  =>  a = frac * n / (1 - frac), rounded."""
    if n_train <= 0 or frac <= 0.0 or frac >= 1.0:
        return 0
    return int(round(frac * n_train / (1.0 - frac)))


def build_sft_dataset(rows: list[dict], think_symmetry: bool = True,
                      anchor_rows: list[dict] | None = None,
                      anchor_frac: float = 0.0, anchor_seed: int = 42,
                      harddefer_rows: list[dict] | None = None,
                      harddefer_frac: float = 0.0, harddefer_seed: int = 43,
                      emit_rows: list[dict] | None = None,
                      emit_frac: float = 0.0, emit_seed: int = 44,
                      defer_rows: list[dict] | None = None,
                      defer_frac: float = 0.0, defer_seed: int = 45) -> Iterable[dict]:
    """Yield {"id", "messages"} per row for SFT (behavioural cloning), where
    `messages` = the prompt turns (`messages[0:2]`) plus ONE real assistant
    turn carrying the developer's own text.

    Prompt = `messages[0:2]` -- the IDENTICAL slice `build_dpo_dataset`,
    `build_ppo_dataset`, `eval_harness.py` and `deterministic_eval.py` all
    use, so what SFT trains at the assistant position is what eval and
    serving prompt at the assistant position.

    Target = `messages[3]["content"]` -- the developer's own feedback text,
    what `build_dpo_dataset` calls `chosen` -- NOT `messages[2]` (the twin's
    stored original hypothesis). `think_symmetry` (default True, same
    parameter/default as `build_dpo_dataset`) wraps that target in the same
    empty `<think></think>` prefix `chosen` gets, so SFT and DPO teach one
    target shape instead of two.

    WHY NOT the previous shape (`row["messages"]` verbatim, all 4 turns):
    SmolLM3's chat template has branches for `user`, `assistant` and `tool`
    only. `system`/`tool`/`user` render fine, but the fourth role here,
    `twin`, hits no branch and is SILENTLY DROPPED -- so the previous shape
    rendered to ZERO assistant turns. SFT was optimising a rendered string
    with no assistant target in it at all.

    Renaming `messages[2]`'s role to `assistant` is NOT the fix, even though
    it would produce one assistant turn: that turn is the twin's stored
    hypothesis, and in the real corpus it is `<think>\\n\\n</think>\\n\\n` --
    empty once the think block is stripped -- in every row seen to date. A
    rename would clone that many empty assistant targets rather than
    teaching the developer's actual words.

    ANCHORING (quick 261031-rmz; default OFF here -- `anchor_rows=None` /
    `anchor_frac=0.0` is byte-identical to before): when `anchor_rows` (the
    cached stock-completion fixture, see `anchor_fixture.load_anchor_rows`) is given and
    `anchor_frac > 0`, anchor rows are mixed in so they make up ~`anchor_frac`
    of the final dataset. This is DATASET-level mixing of plain rows whose
    targets are the STOCK model's OWN completions on eval-shaped prompts -- it
    stops SFT overwriting the stock distribution -- and is a different mechanism
    from the gradient-level KL-ref path. Anchor targets get the same
    think-symmetry wrapper as corpus targets so the two teach one shape. The
    mix is deterministic (`anchor_seed`); when the fixture is smaller than the
    number of anchors needed it is cycled.

    HARDDEFER + EMIT + DEFER POOLS (quick 261114-dax, FU11 recipe; quick
    261116-2fg for defer; all default OFF -- `harddefer_frac=0.0` /
    `emit_frac=0.0` / `defer_frac=0.0` is byte-identical to before, and in that
    case NO `render_with_tools` key is added to any row):

    * `harddefer_rows` / `harddefer_frac` -- hand-written real-time/personal
      DEFERRAL exemplars. Treated EXACTLY like anchors: bare [system, tool,
      assistant] envelope, target wrapped by the same think-symmetry prefix.
    * `emit_rows` / `emit_frac` -- get_weather tool-call EMISSION exemplars.
      Their target is the RAW `<tool_call>` text, VERBATIM (NO think-symmetry
      wrapper -- serving emits the bare tool call), and the row is tagged
      `render_with_tools=True` so the trainer's formatting_func can render it
      WITH the served tool header later (this module stays tokenizer-free).
    * `defer_rows` / `defer_frac` -- defer(reason) tool-call DEFERRAL
      exemplars (deferral as a TOOL CALL, not prose). Exactly like emit: the
      target is the RAW `<tool_call>` text, VERBATIM (no think-symmetry
      wrapper) and the row is tagged `render_with_tools=True`. The caller must
      only enable this when the served header carries `defer`
      (`TWIN_DEFER_TOOL`), else it trains against a header that never ships.

    Whenever any new pool is active, EVERY emitted row (base/anchor/
    harddefer: False, emit/defer: True) carries a `render_with_tools` key so all rows
    share ONE key set. That is REQUIRED: `_to_dataset` wraps the rows in
    `Dataset.from_generator`, whose arrow schema is inferred from the FIRST row
    -- a key present only on emit rows would be silently dropped whenever a
    non-emit row comes first, silently losing the tools block. Each pool is
    cycled by its own seed (`harddefer_seed`, `emit_seed`, `defer_seed`) and one final
    deterministic shuffle covers all rows.
    """
    def gen():
        base = []
        for row in rows:
            if not is_wellformed_row(row):
                continue
            row = normalize_reply_directive_row(row)
            messages = row["messages"]
            target = _assistant_target(messages[3]["content"], think_symmetry)
            base.append({
                "id": row.get("row_id"),
                "messages": list(messages[0:2]) + [{"role": "assistant", "content": target}],
            })

        n_anchor = _anchor_count(len(base), anchor_frac) if anchor_rows else 0
        n_harddefer = _anchor_count(len(base), harddefer_frac) if harddefer_rows else 0
        n_emit = _anchor_count(len(base), emit_frac) if emit_rows else 0
        n_defer = _anchor_count(len(base), defer_frac) if defer_rows else 0

        if n_harddefer > 0 or n_emit > 0 or n_defer > 0:
            # MULTI-POOL branch: every row carries `render_with_tools` (see the
            # docstring -- one uniform key set survives Dataset.from_generator).
            import random

            mixed = [{**r, "render_with_tools": False} for r in base]
            if n_anchor > 0:
                a_rng = random.Random(anchor_seed)
                a_order = list(range(len(anchor_rows)))
                a_rng.shuffle(a_order)
                for k in range(n_anchor):
                    src = anchor_rows[a_order[k % len(a_order)]]
                    msgs = src["messages"]
                    mixed.append({
                        "id": f"{src.get('id', 'anchor')}#{k}",
                        "messages": list(msgs[:-1]) + [{
                            "role": "assistant",
                            "content": _assistant_target(msgs[-1]["content"], think_symmetry),
                        }],
                        "render_with_tools": False,
                    })
            if n_harddefer > 0:
                h_rng = random.Random(harddefer_seed)
                h_order = list(range(len(harddefer_rows)))
                h_rng.shuffle(h_order)
                for k in range(n_harddefer):
                    src = harddefer_rows[h_order[k % len(h_order)]]
                    msgs = src["messages"]
                    mixed.append({
                        "id": f"{src.get('id', 'harddefer')}#hd{k}",
                        "messages": list(msgs[:-1]) + [{
                            "role": "assistant",
                            "content": _assistant_target(msgs[-1]["content"], think_symmetry),
                        }],
                        "render_with_tools": False,
                    })
            if n_emit > 0:
                e_rng = random.Random(emit_seed)
                e_order = list(range(len(emit_rows)))
                e_rng.shuffle(e_order)
                for k in range(n_emit):
                    src = emit_rows[e_order[k % len(e_order)]]
                    msgs = src["messages"]
                    mixed.append({
                        "id": f"{src.get('id', 'emit')}#emit{k}",
                        "messages": list(msgs[:-1]) + [{
                            "role": "assistant",
                            # RAW <tool_call> target: serving emits it bare, so
                            # NO think-symmetry wrapper here.
                            "content": msgs[-1]["content"],
                        }],
                        "render_with_tools": True,
                    })
            if n_defer > 0:
                d_rng = random.Random(defer_seed)
                d_order = list(range(len(defer_rows)))
                d_rng.shuffle(d_order)
                for k in range(n_defer):
                    src = defer_rows[d_order[k % len(d_order)]]
                    msgs = src["messages"]
                    mixed.append({
                        "id": f"{src.get('id', 'defer')}#defer{k}",
                        "messages": list(msgs[:-1]) + [{
                            "role": "assistant",
                            # RAW defer <tool_call> target (served bare as the
                            # FINAL turn): NO think-symmetry wrapper.
                            "content": msgs[-1]["content"],
                        }],
                        "render_with_tools": True,
                    })
            random.Random(anchor_seed).shuffle(mixed)
            yield from mixed
            return

        if n_anchor <= 0:
            yield from base
            return

        import random

        rng = random.Random(anchor_seed)
        order = list(range(len(anchor_rows)))
        rng.shuffle(order)
        mixed = list(base)
        for k in range(n_anchor):
            src = anchor_rows[order[k % len(order)]]
            msgs = src["messages"]
            mixed.append({
                "id": f"{src.get('id', 'anchor')}#{k}",
                "messages": list(msgs[:-1]) + [{
                    "role": "assistant",
                    "content": _assistant_target(msgs[-1]["content"], think_symmetry),
                }],
            })
        rng.shuffle(mixed)
        yield from mixed

    return _to_dataset(gen)


# Function words carry no personal style — masking "the"/"to" teaches nothing
# about how THIS developer writes, so cloze targets content words only.
_CLOZE_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "is", "was", "are", "were", "be", "been", "being", "to",
    "of", "in", "on", "at", "for", "with", "from", "by", "as", "it", "its",
    "we", "i", "you", "they", "he", "she", "our", "your", "their", "my",
    "so", "not", "no", "do", "did", "does", "have", "has", "had", "will",
    "would", "can", "could", "should", "just", "only", "also", "there", "here",
    "when", "where", "which", "who", "what", "how", "why", "because", "into",
    "out", "up", "down", "over", "under", "about", "after", "before", "all",
    # prepositions/quantifiers >=4 chars — same reasoning: no personal style in
    # "against"/"through", and they are common enough to soak up the mask budget.
    "against", "through", "during", "without", "within", "between", "among",
    "across", "around", "since", "until", "while", "upon", "onto", "each",
    "every", "some", "both", "more", "most", "much", "many", "such", "same",
    "other", "them", "else", "very", "still", "even", "were", "them", "then",
    "they", "with", "your", "will", "been", "does", "have", "than", "that",
}

_CLOZE_MIN_WORDS = 6
_CLOZE_BLANK = "_____"


def _cloze_candidates(words: list[str]) -> list[int]:
    """Indices of content words worth masking (>=4 chars, not a function word)."""
    out = []
    for i, w in enumerate(words):
        bare = w.strip(".,!?;:()[]\"'`").lower()
        if len(bare) >= 4 and bare not in _CLOZE_STOPWORDS and bare.isalpha():
            out.append(i)
    return out


def build_cloze_text(text: str, rng) -> str | None:
    """Turn one sentence into a fill-in-the-blank COMPLETION example, or None if
    the sentence is too short / has no maskable content word.

        "I hardened the retry logic"
     -> "I _____ the retry logic\nFill in the blank. Answer: hardened"

    Why this works on a causal decoder (where true MLM cannot): the right-hand
    context ("the retry logic") sits in the PROMPT — to the LEFT of the answer
    token — so the model conditions on both sides while still doing ordinary
    next-token prediction. This is fill-in-the-middle (FIM) expressed with plain
    English delimiters rather than sentinel tokens, which matters because
    SmolLM3 was never pretrained with FIM tokens (it has none) but does
    understand "Fill in the blank." as an instruction out of the box.

    CAVEAT worth remembering: this optimizes a CONDITIONAL task
    (P(word | context, instruction)), whereas style is the MARGINAL P(text) that
    plain next-token already targets. It is used to AUGMENT the plain rows, never
    to replace them.
    """
    words = (text or "").split()
    if len(words) < _CLOZE_MIN_WORDS:
        return None
    cands = _cloze_candidates(words)
    if not cands:
        return None
    i = rng.choice(cands)
    answer = words[i].strip(".,!?;:()[]\"'`")
    if not answer:
        return None
    masked = list(words)
    masked[i] = _CLOZE_BLANK
    return f"{' '.join(masked)}\nFill in the blank. Answer: {answer}"


def build_style_dataset(style_rows: list[dict], cloze_ratio: float = 0.0,
                        seed: int = 0) -> Iterable[dict]:
    """Yield {"text": <developer's raw sentence>} per style row, for the style
    pre-training phase (plain next-token prediction on the developer's own voice).

    Deliberately NOT a conversational dataset: style rows carry no ChatML turns
    and no `<think>` block, so `is_wellformed_row` does NOT apply here (it would
    reject every row). The consumer is trl's SFTTrainer in TEXT mode
    (`dataset_text_field="text"`), which applies no chat template — the loss is
    plain next-token over the developer's sentence, which is the whole point:
    we want their phrasing, not an instruction-following format.

    `cloze_ratio` (0.0 = off) ADDS a fill-in-the-blank variant for that fraction
    of rows — augmentation on top of the plain row, never a replacement, so the
    plain-LM style signal stays fully intact. Seeded so a given version is
    reproducible.

    Rows lacking a non-empty "text" are skipped (mirrors the other builders'
    skip-malformed-rows convention rather than raising).
    """
    import random

    def gen():
        rng = random.Random(seed)
        for row in style_rows:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            yield {"text": text}
            if cloze_ratio > 0.0 and rng.random() < cloze_ratio:
                cloze = build_cloze_text(text, rng)
                if cloze:
                    yield {"text": cloze}

    return _to_dataset(gen)


def build_dpo_dataset(rows: list[dict], think_symmetry: bool = True) -> Iterable[dict]:
    """Yield conversational {prompt, chosen, rejected} triples per row (D-07's
    verified source map, no self-sampling):

    - prompt   = messages[0:2]            (system + tool turns, a message list)
    - rejected = [{role: assistant, content: messages[2]["content"]}]
                 (the twin's stored original hypothesis,
                 "<think>...</think>\\n\\n{hypothesis}")
    - chosen   = [{role: assistant, content: messages[3]["content"]}]
                 (== feedback.free_text, the developer's accepted/corrected text)

    ALL THREE fields are conversational (message lists), not a mix. trl's
    DPOTrainer auto-detects format from the example shape: a mix of a
    list `prompt` with string `chosen`/`rejected` is misread as the "standard"
    (all-string) format, so it skips chat-template rendering and then does
    `prompt + chosen` (list + str) -> TypeError (surfaced by the 03-07 live
    run against trl==1.8.0). Emitting chosen/rejected as assistant-role message
    lists keeps the whole triple conversational so trl applies the chat
    template consistently. This preserves this module's no-tokenizer design
    (rendering is trl's job, not ours).

    When think_symmetry (default True), `chosen`'s content is wrapped in an
    empty `<think></think>` to match `rejected`'s structural shape (RESEARCH
    Pattern 3 / Pitfall 5 / Assumption A1).
    """
    def gen():
        for row in rows:
            if not is_wellformed_row(row):
                continue
            row = normalize_reply_directive_row(row)
            messages = row["messages"]
            prompt = messages[0:2]
            rejected_raw = messages[2]["content"]
            chosen_raw = messages[3]["content"]

            chosen_content = _assistant_target(chosen_raw, think_symmetry)

            yield {
                "prompt": prompt,
                "rejected": [{"role": "assistant", "content": rejected_raw}],
                "chosen": [{"role": "assistant", "content": chosen_content}],
            }

    return _to_dataset(gen)


def build_ppo_dataset(rows: list[dict]) -> Iterable[dict]:
    """Yield {query, label} per row for PPO (RLPF): query = the prompt
    turns (messages[0:2]), label = the developer's accepted feedback
    (messages[3]["content"]) that the reward function scores hypotheses
    against.
    """
    def gen():
        for row in rows:
            if not is_wellformed_row(row):
                continue
            row = normalize_reply_directive_row(row)
            messages = row["messages"]
            yield {
                "query": messages[0:2],
                "label": messages[3]["content"],
            }

    return _to_dataset(gen)


# --- Dataset pruning (TRN-03 follow-up): flag-gated, conservative cleanup --------
#
# A live audit of the demo-dev corpus found bad rows that dilute BC/DPO/RL
# signal: truncated/degenerate hypotheses, unclosed-<think> leaks, canned
# non-answers ("The code has been committed"), raw Discord mention ids, and
# low-signal style chatter. `prune_rows`/`prune_style_rows`/`judge_rows`
# below are PURE heuristic (and, for judge_rows, injected-score) filters --
# no filesystem access, no model dependency, no input mutation -- guarded
# behind TWIN_PRUNE_DATASET/TWIN_PRUNE_JUDGE in local_pipeline.run() so the
# default (both flags off) leaves every existing builder byte-for-byte
# unchanged. A conservative floor (`TWIN_PRUNE_MIN_KEEP`, default 8, never
# below 60% of the input) restores the least-bad dropped rows rather than
# ever risking emptying the tiny live-loop training corpus.

_PRUNE_MIN_KEEP_DEFAULT = 8
_PRUNE_MIN_KEEP_FRACTION = 0.60
_NEAR_EMPTY_LEN = 40
_TRUNCATION_MIN_LEN = 200
_REPEAT_LINE_THRESHOLD = 3
_STYLE_CHATTER_MAX_LEN = 40
_PRUNE_JUDGE_THRESHOLD_DEFAULT = 0.4

# Terminal punctuation a well-formed sentence/answer is expected to end on --
# closing quote/paren/backtick included since a quoted or parenthetical
# final clause is still a complete thought.
_TERMINAL_CHARS = {".", "!", "?", '"', "'", ")", "]", "`"}

# Discord user-mention token, e.g. "<@123456789>" or "<@!123456789>".
_MENTION_RE = re.compile(r"<@!?\d+>")

# A short "the {subject} has been {done}" canned non-answer -- e.g. "The code
# has been committed", "The plan has been executed". Bounded quantifier
# (`.{0,30}?`) between the two groups keeps this linear-time / ReDoS-safe
# (no unbounded `.*` between quantified alternations). Verb alternatives are
# STEMS (no trailing `\b`) so inflected forms ("committed", "executed",
# "completed", "applied", "finished", "pushed", "merged") all match; the
# subject alternatives keep a trailing `\b` so a whole-word match is
# required (guards against e.g. "Fixed the null check." matching on "fix").
_NON_ANSWER_RE = re.compile(
    r"\b(code|plan|change|commit|task|work|pr|fix|update)\b.{0,30}?"
    r"\b(commit|execut|complet|appli|made|finish|push|merg|done)",
    re.IGNORECASE,
)

# Short bot-poking test/meta chatter in the style corpus ("are you there?",
# "wake up", "hey"). Fixed alternation, no unbounded quantifiers -- ReDoS-safe.
_STYLE_CHATTER_RE = re.compile(
    r"are you there|awake|whats up|wake up|why you|quiet|respond|"
    r"you there|still there|\bhi\b|\bhey\b",
    re.IGNORECASE,
)

# --- `instruction` target detector (quick 261019-inh, P3b) -----------------------
#
# A developer's feedback text that is a PERSONA DIRECTIVE aimed at the twin
# ("Your name is Jamy", "Remember me, I'm ...") is unlearnable as a target: SFT
# would teach the twin to EMIT persona directives at whoever asked. This rule
# was MEASURED against all 14 live j2 targets plus 18 controls before it was
# written, and every inclusion/exclusion below is load-bearing:
#
#   * Family A `your <word> is|are` -- ANCHORED on the possessive "your", so it
#     only fires on text ADDRESSED TO the twin about the twin. One optional
#     "own" and exactly ONE intervening word, so "your name is" / "your role
#     is" fire while a long aside cannot drift into range. Case-insensitive.
#   * Family B memory imperative at the START (record|remember|memorise|
#     memorize) with a DEICTIC object (it/this/that/these/those/me/us) and a
#     clause boundary after it. The lookahead `(?=\s*[,.;:!?]|\s*$)` is what
#     separates the bare directive "Remember me," from the fact-carrying
#     "Remember that the lock was contended, which is why ...". `note`, `save`
#     and `store` were tried and REMOVED after measurement: "Note that the
#     migration is idempotent, so a replay is safe." and "Store this in redis
#     because the hot path reads it" are legitimate developer prose.
#   * The 25-word cap applies to BOTH families, making this a WHOLE-MESSAGE
#     rule (cf. `reads_as_question`'s 12-word discipline): one "your guess is
#     wrong" aside inside a long, genuinely good answer must not warn it.
#   * REJECTED: an attribution-prefix family (`^From <name>:`).
#     "From the logs: the lock was contended for 400ms" is a legitimate answer
#     opening, and live row 9 (`From Jordan:"your name is Jamy"`) is already
#     caught by Family A -- a pattern that catches nothing new and costs a real
#     false positive is not worth its surface area.
_INSTRUCTION_MAX_WORDS = 25
_SECOND_PERSON_ASSIGN_RE = re.compile(
    r"\byour\s+(?:own\s+)?[a-z][a-z'\-]{1,14}\s+(?:is|are)\b", re.IGNORECASE)
_MEMORY_IMPERATIVE_RE = re.compile(
    r"^[\"'\s]*(?:please\s+)?(?:record|remember|memorise|memorize)\s+"
    r"(?:it|this|that|these|those|me|us)(?=\s*[,.;:!?]|\s*$)", re.IGNORECASE)

# Least-bad-first restore order for the conservative floor (see
# `_restore_to_floor`) -- "duplicate" is restored last since a literal repeat
# carries zero incremental training signal even though it isn't malformed.
# "question" / "instruction" (target-only reasons, see `classify_target_reason`)
# sit just after "non_answer": worse than a truncated or canned answer, better
# than an empty one. "instruction" follows "question" because an instruction
# target is the one that actively teaches the twin to emit persona directives.
_ROW_REASON_SEVERITY = [
    "truncated", "non_answer", "question", "instruction",
    "empty", "unclosed_think", "degenerate", "duplicate",
]
_STYLE_REASON_SEVERITY = ["chatter", "duplicate"]
_JUDGE_REASON_SEVERITY = ["judge_score"]


def _env_int(name: str, default: int) -> int:
    """os.environ.get + int-with-safe-fallback -- generalizes
    `_default_heldout_n`'s exact convention for the pruning knobs below."""
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Float counterpart of `_env_int`, same os.environ.get + safe-fallback
    convention."""
    raw = os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _default_judge_threshold() -> float:
    """Read TWIN_PRUNE_JUDGE_THRESHOLD from env, default 0.4."""
    return _env_float("TWIN_PRUNE_JUDGE_THRESHOLD", _PRUNE_JUDGE_THRESHOLD_DEFAULT)


def _strip_mentions(text: str) -> str:
    """Remove Discord user-mention tokens (`<@123>` / `<@!123>`) from `text`,
    leaving everything else intact."""
    return _MENTION_RE.sub("", text or "")


def _clean_row_mentions(row: dict) -> dict:
    """Return a NEW row dict with a NEW `messages` list whose turn contents
    are mention-stripped -- never mutates `row` or any of its nested dicts."""
    new_messages = []
    for m in row.get("messages", []):
        if isinstance(m, dict):
            new_m = dict(m)
            if "content" in new_m:
                new_m["content"] = _strip_mentions(new_m["content"])
            new_messages.append(new_m)
        else:
            new_messages.append(m)
    new_row = dict(row)
    new_row["messages"] = new_messages
    return new_row


def _is_degenerate(stripped: str) -> bool:
    """True iff any non-blank line of `stripped` repeats at least
    `_REPEAT_LINE_THRESHOLD` times (degenerate line-repetition)."""
    counts: dict[str, int] = {}
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        counts[line] = counts.get(line, 0) + 1
        if counts[line] >= _REPEAT_LINE_THRESHOLD:
            return True
    return False


def _classify_content_reason(text: str) -> str | None:
    """Classify one turn's content against the prune heuristics, in priority
    order: empty -> near-empty canned non-answer -> unclosed <think> ->
    degenerate line-repetition -> truncated-mid-sentence. Returns the reason
    string, or None if the content is fine."""
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if len(stripped) < _NEAR_EMPTY_LEN and _NON_ANSWER_RE.search(stripped):
        return "non_answer"
    if "<think>" in (text or "") and "</think>" not in (text or ""):
        return "unclosed_think"
    if _is_degenerate(stripped):
        return "degenerate"
    if len(stripped) > _TRUNCATION_MIN_LEN and stripped[-1] not in _TERMINAL_CHARS:
        return "truncated"
    return None


def reads_as_instruction(text: str) -> bool:
    """True iff `text` reads as a persona directive aimed at the twin.

    Module-private by intent: it is not a capture-side routing predicate and
    has exactly ONE consumer (`classify_target_reason`); it must not quietly
    acquire a second without a decision. Whole-message rule: more than
    `_INSTRUCTION_MAX_WORDS` words is never an instruction. See the pattern
    block above `_INSTRUCTION_MAX_WORDS` for the three design choices (the
    `your <word> is|are` anchor, the deictic-object + clause-boundary
    lookahead with `note`/`save`/`store` measured and REMOVED, and the 25-word
    cap) and the rejected `^From <name>:` family.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    if len(stripped.split()) > _INSTRUCTION_MAX_WORDS:
        return False
    return bool(_SECOND_PERSON_ASSIGN_RE.search(stripped) or _MEMORY_IMPERATIVE_RE.match(stripped))


def classify_target_reason(text: str) -> str | None:
    """Classify the developer's TARGET text (`messages[3]`) -- the single
    vocabulary shared by the heuristic pruner and the `/list-rs` listing.

    Precedence, deliberate: `_classify_content_reason` runs FIRST and
    unchanged (a malformed target is malformed whatever else it reads as);
    then "question"; then "instruction". A target that is BOTH (e.g. "Your
    name is Jamy, right?") is labelled "question" for two reasons: the older
    predicate has 33 pinned ids in test_self_knowledge_guard.py while
    `reads_as_instruction` is new and carries an accepted false-positive
    cost, so the new, looser detector goes LAST to bound its blast radius;
    and it mirrors the listing footer's own order ("Not a question back at
    the twin. Not an instruction like ...").

    `reads_as_question` is IMPORTED, never reimplemented: it lives in
    `capture/self_knowledge.py` because quick task 261019-7ij put it there in
    commit 6017f46b. The narrow sibling `is_twin_directed_question` is the
    WRONG one -- it additionally requires the text to name the twin.

    TARGET-ONLY: `_classify_content_reason` stays as-is for `messages[2]`
    (the twin's own stored turn may legitimately be interrogative, or say
    "your name is Jamy" back to him).
    """
    # Function-local import (P4): keeps this module's advertised purity and
    # flat-import ability under a narrow sys.path. No try/except on purpose --
    # a path failure must be a loud ImportError, not a silently degraded
    # classifier.
    from capture.self_knowledge import reads_as_question

    reason = _classify_content_reason(text)
    if reason:
        return reason
    if reads_as_question(text):
        return "question"
    if reads_as_instruction(text):
        return "instruction"
    return None


def drop_skipped_rows(rows: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Drop rows the developer marked `skipped` by hand (`/prune-rs`).

    Returns `(kept, dropped)` with reason "manual_skip", the same shape as
    `prune_rows`/`prune_style_rows`/`judge_rows`. PURE and non-mutating.

    Deliberately does NOT call `_restore_to_floor` (P2): a manual prune is a
    DIFFERENT AUTHORITY from a heuristic one. The floor exists to stop an
    over-eager AUTOMATIC filter starving a run; it must not overrule the
    developer. Routed through the floor, 13 of 14 manual skips would be
    resurrected back up to the floor of 9. Do not "fix the inconsistency".

    Only a literal `True` drops: a row whose `skipped` is absent, None, 0 or
    "false" is KEPT, so a malformed legacy row can never silently vanish.

    Scope of the claim: this keeps a pruned row out of Twin SFT/DPO/GRPO
    training (via `local_pipeline.run()`) and nothing broader.
    """
    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    for row in rows:
        if row.get("skipped") is True:
            dropped.append((row, "manual_skip"))
        else:
            kept.append(row)
    return kept, dropped


def _restore_to_floor(
    kept: list,
    dropped: list[tuple[dict, str]],
    total_n: int,
    severity_order: list[str],
    clean_fn=None,
) -> tuple[list, list[tuple[dict, str]]]:
    """Shared conservative-floor guard used by `prune_rows`, `prune_style_rows`,
    and `judge_rows` so all three apply it identically.

    floor = min(total_n, max(TWIN_PRUNE_MIN_KEEP, ceil(0.60 * total_n))). When
    `kept` falls short of the floor, restores the least-bad dropped rows
    (per `severity_order`, ascending -- least severe first) back into `kept`
    until the floor is met, printing a one-line warning naming how many were
    restored. Guarantees a non-empty `total_n` never yields an empty `kept`.
    `clean_fn`, when given, is applied to a restored row before it re-enters
    `kept` (mirrors the mention-stripped shape the rest of `kept` already has).
    """
    if total_n == 0 or not dropped:
        return kept, dropped

    min_keep = _env_int("TWIN_PRUNE_MIN_KEEP", _PRUNE_MIN_KEEP_DEFAULT)
    floor = min(total_n, max(min_keep, math.ceil(_PRUNE_MIN_KEEP_FRACTION * total_n)))
    if len(kept) >= floor:
        return kept, dropped

    order = {reason: i for i, reason in enumerate(severity_order)}

    def _sort_key(item: tuple[dict, str]) -> int:
        base_reason = item[1].split(":", 1)[0]
        return order.get(base_reason, len(severity_order))

    ordered_dropped = sorted(dropped, key=_sort_key)
    n_needed = max(floor - len(kept), 0)
    to_restore, remaining = ordered_dropped[:n_needed], ordered_dropped[n_needed:]

    restored_rows = [clean_fn(row) if clean_fn else row for row, _ in to_restore]
    new_kept = kept + restored_rows

    # Defensive never-empty fallback (the floor math above already guarantees
    # floor >= 1 whenever total_n >= 1, so this should be unreachable).
    if not new_kept and remaining:
        row, _ = remaining[0]
        new_kept = [clean_fn(row) if clean_fn else row]
        remaining = remaining[1:]

    if restored_rows:
        print(
            f"[dataset_builder] prune floor restore: {len(restored_rows)} row(s) "
            f"restored to satisfy floor={floor} (TWIN_PRUNE_MIN_KEEP={min_keep}, "
            f"total_n={total_n})"
        )
    return new_kept, remaining


def _dedup_rows(kept: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Dedup well-formed rows by (commit_sha, feedback content); first
    occurrence wins. Rows without a resolvable key (e.g. a malformed row
    passed through unchanged) are never treated as duplicates of one
    another."""
    seen: set = set()
    new_kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    for row in kept:
        msgs = row.get("messages")
        if isinstance(msgs, list) and len(msgs) >= 4:
            key = (row.get("commit_sha"), msgs[3].get("content"))
        else:
            key = ("__unkeyed__", id(row))
        if key in seen:
            dropped.append((row, "duplicate"))
        else:
            seen.add(key)
            new_kept.append(row)
    return new_kept, dropped


def prune_rows(rows: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Prune 4-turn ChatML training rows of low-signal/malformed entries.

    PURE and non-mutating: never touches the filesystem, loads no model, and
    returns NEW (mention-stripped) row copies rather than mutating `rows`.
    A row that fails `is_wellformed_row` is passed through to `kept`
    unchanged (this function drops on CONTENT quality, not shape -- shape
    hygiene is `is_wellformed_row`/`split_heldout`'s job).

    Drop reasons (first match wins, checked against BOTH the twin turn
    `messages[2]` and the feedback turn `messages[3]`): "empty", "non_answer"
    (a short canned non-answer like "The code has been committed"),
    "unclosed_think" (a `<think>` opened but never closed), "degenerate"
    (a line repeated 3+ times), "truncated" (long content not ending on
    terminal punctuation). A second pass drops exact "duplicate"s by
    (commit_sha, feedback text). Every drop is returned as `(original_row,
    reason)` -- never silent.

    A conservative floor (`TWIN_PRUNE_MIN_KEEP`, default 8, never below 60%
    of the input) restores the least-bad dropped rows so a non-empty input
    NEVER yields an empty `kept` list -- see `_restore_to_floor`.
    """
    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []

    for row in rows:
        if not is_wellformed_row(row):
            kept.append(row)
            continue
        cleaned = _clean_row_mentions(row)
        # A developer-dictated `Reply w/ "..."` correction is authoritative:
        # exempt it from the content/question/instruction heuristics below.
        if is_dictated_row(row):
            kept.append(cleaned)
            continue
        twin_content = cleaned["messages"][2].get("content", "")
        feedback_content = cleaned["messages"][3].get("content", "")
        # The twin turn keeps the narrow classifier: the twin's own stored turn
        # may legitimately be interrogative or say "your name is ..." back to
        # him (P3). The FEEDBACK turn uses `classify_target_reason`, so with
        # TWIN_PRUNE_DATASET on this heuristic pruner now ALSO drops
        # question-target AND instruction-target rows (P3a, deliberate and
        # pinned by test_p3a_*). That is the same judgement the /list-rs
        # listing shows the developer, and unlike a manual skip it IS
        # floor-protected by `_restore_to_floor`.
        reason = _classify_content_reason(twin_content) or classify_target_reason(feedback_content)
        if reason:
            dropped.append((row, reason))
        else:
            kept.append(cleaned)

    kept, dedup_dropped = _dedup_rows(kept)
    dropped.extend(dedup_dropped)

    return _restore_to_floor(kept, dropped, len(rows), _ROW_REASON_SEVERITY, clean_fn=_clean_row_mentions)


def prune_style_rows(rows: list[dict]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Prune style-corpus rows (`{"text": ...}`) of short bot-poking
    test/meta chatter ("are you there?", "wake up", "hey"). PURE and
    non-mutating, same (kept, dropped) shape, mention-stripping, dedup (by
    cleaned text), and conservative-floor guarantees as `prune_rows`.
    """
    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []

    for row in rows:
        cleaned_text = _strip_mentions(row.get("text") or "")
        stripped = cleaned_text.strip()
        if len(stripped) < _STYLE_CHATTER_MAX_LEN and _STYLE_CHATTER_RE.search(stripped):
            dropped.append((row, "chatter"))
            continue
        cleaned_row = dict(row)
        cleaned_row["text"] = cleaned_text
        kept.append(cleaned_row)

    seen: set = set()
    deduped_kept: list[dict] = []
    for row in kept:
        key = row.get("text")
        if key in seen:
            dropped.append((row, "duplicate"))
        else:
            seen.add(key)
            deduped_kept.append(row)
    kept = deduped_kept

    def _clean_style_row(row: dict) -> dict:
        new_row = dict(row)
        new_row["text"] = _strip_mentions(row.get("text") or "")
        return new_row

    return _restore_to_floor(kept, dropped, len(rows), _STYLE_REASON_SEVERITY, clean_fn=_clean_style_row)


def judge_rows(
    rows: list[dict], score_fn, threshold: float | None = None
) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Drop rows scoring below `threshold` via the INJECTED `score_fn(row) ->
    float`. PURE and model-free: `dataset_builder` never resolves or loads a
    model itself -- the caller supplies `score_fn` (GPU-free testable via a
    stub callable), which is what keeps this function unit-testable without
    the training stack installed.

    `threshold` defaults to `TWIN_PRUNE_JUDGE_THRESHOLD` (env, default 0.4)
    when None. Same conservative-floor / never-empty guarantee as
    `prune_rows`/`prune_style_rows`.
    """
    if threshold is None:
        threshold = _default_judge_threshold()

    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    for row in rows:
        score = score_fn(row)
        if score < threshold:
            dropped.append((row, f"judge_score:{score}"))
        else:
            kept.append(row)

    return _restore_to_floor(kept, dropped, len(rows), _JUDGE_REASON_SEVERITY)
