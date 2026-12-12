"""HybridCodeChunkForm -- lexical ladder + cosine fusion + calibrated
abstention (quick task 260808-r15, hybrid CodeWeights retrieval).

SIBLING to CodeChunkForm (Phase 6, CW-02), not a replacement: this form
subclasses CodeChunkForm and overrides ONLY `read`. Subclassing rather than
copying is load-bearing, not a style choice -- inheriting `write`,
`needs_value_vector`, and the snapshot-key fallback guarantees BY
CONSTRUCTION that both forms produce identical store entries and read the
identical snapshot rows. That is what makes the pure-semantic-vs-hybrid
comparison a comparison of RANKING and nothing else: one ingest, two arms,
no re-ingest, no drift between what each form sees.

## Why pure cosine loses signal already in hand

`twin/fastweights/query.py`'s `build_query` hands the retriever the changed
file paths and hunk-header symbols VERBATIM. Pure cosine similarity throws
that literal evidence away and ranks purely on embedding proximity. This
form fuses the two: an exact repo-relative path match in the query
outranks a semantically-similar-but-wrong file that has a strictly HIGHER
cosine.

## The scoring model

Per chunk, from the stored `source` string (`path` or `path:symbol`) split
on the FIRST colon -- the same convention `chunk_path`
(training/codeweights_retrieval_quality.py) and `classify_source_id`
(training/codeweights_qa_benchmark.py) use, so all three agree on what the
"path part" of a source id is -- and three token sets built ONCE per
`read` (never per chunk):

    path_tokens     = query_text.split()                       (verbatim, whitespace-split)
    basename_tokens = {t.rsplit("/", 1)[-1] for t in path_tokens}
    word_tokens     = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query_text)   (case-SENSITIVE)

Rungs (first match wins for the path ladder):

    path_score   = 1.0  if stored path in path_tokens              (exact repo-relative path)
                 = 0.6  if stored basename in basename_tokens      (e.g. Environment.java)
                 = 0.3  if stored stem in word_tokens               (e.g. Environment, from a hunk header)
                 = 0.0  otherwise
    symbol_score = 1.0  if the chunk has a `:symbol` suffix and that symbol is in word_tokens
                 = 0.0  otherwise
                          (OFF by default as of quick task 260808-v62 -- opt-in only; see
                          "Component toggles (ablation)" below for the measured reason)

    lexical = _PATH_WEIGHT * path_score + _SYMBOL_WEIGHT * symbol_score   in [0.0, 1.0]
    score   = (1 - alpha) * cosine_similarity(q, key) + alpha * lexical

Symbol carries deliberate MINORITY weight (0.2 vs the path ladder's 0.8):
its job is to break ties WITHIN the right file (pick the right method), not
to select the file -- the file is what the path rungs select. Matching is
case-SENSITIVE throughout: Java identifiers are, and folding case would let
a lowercase English word in a commit-adjacent hunk header claim a
class-name rung. That description of what the 0.2 weight MEANS still holds
whenever the rung is enabled -- but as of quick task 260808-v62 the rung is
no longer enabled by default: the same-file tie-break it buys was measured
to be worth nothing once the path ladder has already selected the file.

## Why the bar is (1 - alpha) * 0.4997, not a guessed number

Measured (32 git-verified questions over demo-repo@4b835376): real relevant
hits scored cosine 0.4883-0.4997. The distractors that beat them (pure-
cosine P@1 0.284) necessarily sit at or above that band -- they outranked
hits inside it. The cosine axis has essentially NO separating margin, which
is exactly what kills the naive fix of raising `TWIN_FASTWEIGHTS_MIN_SCORE`:
any bar above 0.4883 starts suppressing measured true positives, and any
bar at or below it still admits the distractors that outranked them. The
bar has to live on the FUSED score, where lexical evidence supplies the
separation cosine does not.

    C_HI  = _RELEVANT_COSINE_BAND_HI = 0.4997      the TOP of the measured relevant-hit band
    FLOOR = (1 - alpha) * C_HI                     default alpha=0.6 -> 0.4 * 0.4997 = 0.19988

Read that as a sentence: a chunk with ZERO lexical evidence must post a
cosine at least as good as the best relevant cosine EVER MEASURED in the
probe, or it abstains. Anything inside the band's noise returns nothing.

Cross-checks, using the measured band's low endpoint (alpha=0.6, cosine=0.4883):

    | Case                 | lexical | score  | vs FLOOR 0.19988 | vs harness 0.4                |
    |-----------------------|---------|--------|-------------------|--------------------------------|
    | exact path + symbol  | 1.00    | 0.795  | passes            | passes                          |
    | exact path only      | 0.80    | 0.675  | passes            | passes                          |
    | basename only        | 0.48    | 0.483  | passes            | passes                          |
    | stem only             | 0.24    | 0.339  | passes            | dropped by harness (was a defect)|
    | no lexical evidence  | 0.00    | 0.195  | ABSTAINS          | n/a                              |

## Why the harness must not re-threshold this form's scores (self_abstains)

The table's last column was originally labeled "dropped by harness
(intended)" -- that was never intended, it was the defect fixed by quick
task 260808-t41. `twin/harness.py` applies `TWIN_FASTWEIGHTS_MIN_SCORE`
(default 0.4) as a SECOND relevance gate on top of this form's own `FLOOR`
above -- but that 0.4 default is calibrated for the KV/matrix forms' RAW
COSINE scale (`cosine_similarity * Hebbian decay`, 0..1), and this form's
`score` lives on a different, FUSED scale entirely: `score = (1 - alpha) *
cosine + alpha * lexical`. Measured, the fused rungs at the band-low cosine
are ~0.675 (exact path), ~0.483 (basename) and ~0.34 (stem). A 0.4 floor
calibrated for raw cosine accepts the first two rungs and silently prunes
the third -- exactly the hit class that carries the extra grounding volume
claim coverage rewards (both arms of the two-sided eval grounded on the
identical 11 of 26 answerable questions, but the hybrid injected only 1-4
hits per question against the semantic arm's 4-7, flattening claim coverage
from +0.154 to +0.019).

This form declares `self_abstains = True` (see the property override below)
precisely so the harness skips that second, mis-scaled decision: this
form's own `FLOOR` above IS the relevance decision, already applied, on the
correct scale. `CodeChunkForm`, `KVForm` and `MatrixForm` all score on the
raw-cosine-compatible scale the 0.4 default was calibrated for, so they do
not override the flag and keep the harness floor byte-identically.

ANTI-SUPPRESSION PROOF: a true positive is by construction a chunk whose
path `build_query` put into the query, so it earns
>= alpha * _PATH_WEIGHT = 0.6 * 0.8 = 0.48 from the path rung ALONE -- 2.4x
the floor -- before any cosine is added (cosine >= 0 always). The floor
CANNOT suppress it. This is the proof the naive "raise the raw-cosine
threshold" fix cannot give: a threshold that high would sit inside the
measured true-positive cosine band and suppress real hits.

UNANSWERABLE-CONTROL MECHANISM falls out of the same table: a question
about code absent from the snapshot names a file no chunk carries, so every
chunk lands on the "no lexical evidence" row, every score is capped at
(1 - alpha) * cosine, nothing clears the floor, `read` returns [],
`read_fastweights` returns [], and the harness injects no grounding turn at
all -- this is what lets the model hedge instead of confabulating on an
unanswerable question.

FLOOR is DERIVED from alpha at construction time (not a second independent
magic number) unless `TWIN_CODEWEIGHTS_HYBRID_FLOOR` (or an explicit
`floor=` kwarg) overrides it for a calibration sweep -- retuning alpha
re-derives the bar automatically.

## Component toggles (ablation)

The measured win (P@1 0.284 -> 0.728, R@10 0.339 -> 0.637 -- see
`training/findings/CODEWEIGHTS-PATH-A-DIAGNOSTICS.md`) is CONFOUNDED across
three contributions, each independently switchable via a keyword-only
constructor kwarg and its own env knob (quick task 260808-ues):

    path_matching   / TWIN_CODEWEIGHTS_HYBRID_PATH_MATCHING    (the path ladder)
    symbol_matching / TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING  (the symbol rung)
    abstention      / TWIN_CODEWEIGHTS_HYBRID_ABSTENTION       (the relevance gate)

As of quick task 260808-v62 the three no longer share one default: the
path ladder ships ON, the abstention gate ships ON, and the symbol rung
ships OFF. The governing invariant is that each toggle fails safe to ITS
OWN SHIPPED DEFAULT -- not uniformly to ON. That is why the two
shipped-ON toggles (`path_matching`, `abstention`) keep parsing through
`capture/config.py`'s `_hybrid_toggle_fail_safe_on()` (an unset, blank, or
mistyped value yields ON, because the danger for a shipped-ON component on
a live serving path is silently REMOVING it) while the shipped-OFF toggle
(`symbol_matching`) now parses through the mirror helper
`_hybrid_toggle_fail_safe_off()` (an unset, blank, or mistyped value
yields OFF, because the danger for a component that no longer ships is
silently ADDING IT BACK and perturbing ranking away from the measured
configuration). See `capture/config.py`'s getters for the full parse
rationale.

**Why the symbol rung's default flipped.** A component ablation on
snapshot `4b835376b4` (81 records, retrieval-level, deduped):

    | config    | P@1       | P@3       | R@10      | empty |
    |-----------|-----------|-----------|-----------|-------|
    | full      | 0.728     | 0.646     | 0.637     | 3     |
    | no-symbol | 0.728     | 0.650     | 0.637     | 3     |
    | no-path   | 0.506     | 0.313     | 0.490     | 3     |

With path matching on, the symbol rung contributes nothing -- P@1 and R@10
are identical and P@3 is marginally BETTER without it. The two components
are redundant and path dominates: symbols only matter when path is
absent (the `no-path` row), lifting P@1 from the pure-semantic 0.284 to
0.506 -- a configuration this project does not ship.

**The code is deliberately RETAINED, not deleted.** The symbol-matching
rung (`_SYMBOL_WEIGHT`, `_SYMBOL_RUNG_HIT`/`_SYMBOL_RUNG_MISS`, and
`read()`'s `if self.symbol_matching:` branch) stays fully intact and
reachable via the toggle for two reasons: it is the measured fallback for
the no-path configuration above, and deleting it would destroy the very
ablation capability that produced this default-flip decision. A reader
who finds this rung looking unused by default should read this as a
MEASURED decision, not an oversight -- the rung is off because it was
tested, not because it was forgotten.

`abstention=False` removes the relevance gate ENTIRELY: `read` accepts
every scored chunk unconditionally (both `score >= self.floor` and
`score > 0.0` are skipped -- both are abstention machinery, not two
independent checks), up to `top_k`. `self_abstains` stays `True`
unconditionally regardless of this toggle -- see its property docstring.

**Reading a path/symbol ablation honestly.** `FLOOR` is derived from
`alpha` ALONE (see "Why the bar is (1 - alpha) * 0.4997" above) and does
NOT move when a lexical component is switched off. Since lexical evidence
is what lifts a chunk over that floor, turning the path ladder off while
abstention stays ON necessarily RAISES the abstention rate as a side
effect -- that arm measures "no path rung, same bar", not "no path rung,
everything else held equal". Do not read a path-off or symbol-off arm as
an isolated single-variable change; the clean isolation of the abstention
component specifically is the abstention-OFF arm.

The `full` vs `no-symbol` ablation above is the empirical CONFIRMATION of
that same warning, not an exception to it: the measured `empty` count
(abstention rate) stayed at 3 in BOTH arms, exactly as expected for a
component whose contribution to score was already redundant with path
matching. Flipping the symbol rung's shipped default is therefore a
SIMPLIFICATION, not a re-calibration -- `alpha` stays 0.6 and `FLOOR`
stays `(1 - alpha) * 0.4997 = 0.19988`, unchanged.

## Contracts preserved (unchanged from CodeChunkForm)

`read_fastweights` never raises (this method raises nothing internally, and
its caller already wraps `read()` defensively); this form never opens,
stats, or writes a file -- all persistence stays with the injected `store`
(CorpusStore, D-15/D-16); `FastWeightMemory.build()` constructs this form
via the same uniform 5-positional-argument call as every other form;
`source_id` is passed through byte-for-byte -- no wrapper, no prefix, no
normalization -- so `twin/harness.py`'s `_format_grounding` and the
benchmark's `classify_source_id` both treat a hybrid hit exactly as they
treat a CodeChunkForm hit. Symbol-suffixed source ids of the shape
`path:symbol` still exist in the store, are still returned, and still
render, regardless of the symbol-matching toggle's state -- flipping that
toggle's default (quick task 260808-v62) changes only the SCORING rung,
never the id shape.
"""

from __future__ import annotations

import re

import numpy as np

from twin.fastweights.forms.code_chunks import CodeChunkForm
from twin.fastweights.util import cosine_similarity

# Lexical/path rung weights -- see module docstring's "The scoring model".
# lexical = _PATH_WEIGHT * path_score + _SYMBOL_WEIGHT * symbol_score.
# Symbol carries deliberate minority weight: it breaks ties WITHIN a file,
# it never selects the file -- that is the path ladder's job.
_PATH_WEIGHT = 0.8
_SYMBOL_WEIGHT = 0.2

# Path ladder rungs, highest-specificity first (see module docstring).
_PATH_RUNG_EXACT = 1.0
_PATH_RUNG_BASENAME = 0.6
_PATH_RUNG_STEM = 0.3
_PATH_RUNG_NONE = 0.0

_SYMBOL_RUNG_HIT = 1.0
_SYMBOL_RUNG_MISS = 0.0

# The TOP of the measured relevant-hit cosine band (0.4883-0.4997), 32
# git-verified questions over demo-repo@4b835376 -- see the module docstring's
# "Why the bar is (1 - alpha) * 0.4997" section for the full derivation and
# anti-suppression proof.
_RELEVANT_COSINE_BAND_HI = 0.4997

# Matches build_query's own identifier-shaped word rung (case-SENSITIVE --
# Java identifiers are).
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _stem(basename: str) -> str:
    """`Environment.java` -> `Environment`; a component with no `.` is
    returned unchanged."""
    return basename.rsplit(".", 1)[0] if "." in basename else basename


class HybridCodeChunkForm(CodeChunkForm):
    """See module docstring for the full scoring model and calibration
    derivation. `write`, `needs_value_vector`, and the snapshot-key
    fallback are all inherited unchanged from `CodeChunkForm` -- only
    `read` is overridden."""

    def __init__(
        self,
        dim: int,
        decay: float,
        write_rate: float,
        capacity: int,
        embedder_name: str,
        *,
        snapshot_key: str | None = None,
        alpha: float | None = None,
        floor: float | None = None,
        path_matching: bool | None = None,
        symbol_matching: bool | None = None,
        abstention: bool | None = None,
    ) -> None:
        # `dim`/`decay`/`write_rate`/`capacity` are accepted-but-unused by
        # the parent for the same uniform-call-shape reason its own
        # docstring states -- see CodeChunkForm.__init__.
        super().__init__(dim, decay, write_rate, capacity, embedder_name, snapshot_key=snapshot_key)

        if alpha is None:
            from capture import config

            alpha = config.get_codeweights_hybrid_alpha()
        self.alpha = min(1.0, max(0.0, float(alpha)))

        if floor is not None:
            self.floor = max(0.0, float(floor))
        else:
            from capture import config

            override = config.get_codeweights_hybrid_floor_override()
            if override is not None:
                self.floor = max(0.0, float(override))
            else:
                # DERIVED, not guessed -- see module docstring's
                # "Why the bar is (1 - alpha) * 0.4997" section. NEVER
                # depends on any component toggle -- see module docstring's
                # "Component toggles (ablation)" section.
                self.floor = (1.0 - self.alpha) * _RELEVANT_COSINE_BAND_HI

        # Three independently-ablatable component toggles (quick task
        # 260808-ues) -- see module docstring's "Component toggles
        # (ablation)" section. Explicit kwarg wins; None falls through to
        # the matching capture.config getter, which fails safe to ON.
        if path_matching is None:
            from capture import config

            path_matching = config.get_codeweights_hybrid_path_matching()
        self.path_matching = bool(path_matching)

        if symbol_matching is None:
            from capture import config

            symbol_matching = config.get_codeweights_hybrid_symbol_matching()
        self.symbol_matching = bool(symbol_matching)

        if abstention is None:
            from capture import config

            abstention = config.get_codeweights_hybrid_abstention()
        self.abstention = bool(abstention)

    @property
    def wants_query_text(self) -> bool:
        return True

    @property
    def self_abstains(self) -> bool:
        # See the module docstring's "Why the harness must not re-threshold
        # this form's scores" section: this form's own `FLOOR` above already
        # applies a relevance bar calibrated for the FUSED score scale, so
        # `twin/harness.py` must not re-apply TWIN_FASTWEIGHTS_MIN_SCORE
        # (calibrated for raw cosine) on top of it.
        #
        # UNCONDITIONAL, including when `self.abstention` is False (quick
        # task 260808-ues) -- this flag is a statement about SCALE
        # compatibility ("is this score on the scale TWIN_FASTWEIGHTS_MIN_SCORE
        # was calibrated for?"), not about whether a relevance bar is
        # CURRENTLY applied. The score returned by `read` is always the
        # FUSED `(1 - alpha) * cosine + alpha * lexical`, on a different
        # scale from raw cosine, regardless of any toggle. Coupling this
        # flag to the abstention toggle would hand the relevance decision
        # back to the raw-cosine 0.4 floor that quick task 260808-t41
        # removed -- an "ablation" that silently swaps one bar for a worse
        # one instead of removing it.
        return True

    def read(
        self,
        store,
        dev_id: str,
        query_vec: np.ndarray,
        top_k: int,
        *,
        query_text: str | None = None,
    ) -> list[dict]:
        if not query_text or not query_text.strip():
            # Fail CLOSED -- never silently degrade to pure-cosine ranking,
            # which would produce a number that reads like a real hybrid
            # measurement. See module docstring.
            print(
                "[twin.fastweights.forms.code_chunks_hybrid] read() called "
                "without query_text -- refusing to degrade to pure-cosine "
                "ranking; returning no hits.",
                flush=True,
            )
            return []

        entries = store.list_codeweights_chunks(dev_id, self.embedder_name, self.snapshot_key)
        if not entries:
            return []

        # Token sets built ONCE per read, never per chunk (T-r15-03: keeps
        # cost O(n_chunks + n_query_tokens)).
        path_token_list = query_text.split()
        path_tokens = set(path_token_list)
        basename_tokens = {t.rsplit("/", 1)[-1] for t in path_token_list}
        word_tokens = set(_WORD_RE.findall(query_text))

        q = np.asarray(query_vec, dtype=np.float32)

        scored: list[dict] = []
        for entry in entries:
            key = np.asarray(entry["key"], dtype=np.float32)
            cosine = cosine_similarity(q, key)

            source = entry["source"]
            # Split on the FIRST colon -- the same convention chunk_path()
            # and classify_source_id() use, so all three agree on what the
            # "path part" of a source id is.
            parts = source.split(":", 1)
            path = parts[0]
            symbol = parts[1] if len(parts) > 1 else None
            basename = path.rsplit("/", 1)[-1]
            stem = _stem(basename)

            if self.path_matching:
                if path in path_tokens:
                    path_score = _PATH_RUNG_EXACT
                elif basename in basename_tokens:
                    path_score = _PATH_RUNG_BASENAME
                elif stem in word_tokens:
                    path_score = _PATH_RUNG_STEM
                else:
                    path_score = _PATH_RUNG_NONE
            else:
                path_score = _PATH_RUNG_NONE

            if self.symbol_matching:
                symbol_score = _SYMBOL_RUNG_HIT if (symbol and symbol in word_tokens) else _SYMBOL_RUNG_MISS
            else:
                symbol_score = _SYMBOL_RUNG_MISS

            lexical = _PATH_WEIGHT * path_score + _SYMBOL_WEIGHT * symbol_score
            score = (1.0 - self.alpha) * cosine + self.alpha * lexical

            # `score > 0.0` on top of `score >= self.floor` is what keeps a
            # degenerate alpha=1.0 (which derives floor 0.0) from silently
            # disabling abstention altogether (T-r15-01). When
            # `self.abstention` is False (quick task 260808-ues), BOTH
            # guards are skipped -- not just the floor -- because both are
            # abstention machinery: skipping only the floor would leave a
            # zero-cosine, no-lexical-evidence chunk still vanishing, which
            # reads like abstention was never disabled. See module
            # docstring's "Component toggles (ablation)" section.
            accepted = (score >= self.floor and score > 0.0) if self.abstention else True
            if accepted:
                scored.append(
                    {
                        "source_id": source,
                        "snippet": entry["value"],
                        "score": float(score),
                    }
                )

        scored.sort(key=lambda h: -h["score"])
        return scored[:top_k]
