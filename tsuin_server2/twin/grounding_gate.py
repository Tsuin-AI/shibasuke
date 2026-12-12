"""twin/grounding_gate.py -- the TWN-06 code-grounding decision (whole-corpus
symbol existence, not top-k support).

THE MEASURED GAP THIS CLOSES: on 6 unanswerable controls whose identifiers
are git-verified ABSENT at demo-repo@4b835376, `twin.harness.handle_question`
currently hedges 1/6 with NO grounding and 1/6 with CodeWeights retrieval,
while the oracle arm (correct files injected) gets 6/6. The retriever
returns its top-k regardless of relevance, so the harness has no signal
distinguishing "this symbol is absent from the repo" from "the ranker
missed it" -- and answers from parametric knowledge in both cases.

WHY WHOLE-CORPUS INDEX, NOT TOP-K SUPPORT: replaying the recorded qa-run
arm rows (see `training/hedge_gate_replay.py`) shows that a rule keyed on
"did the symbol appear in the top-k hits" would newly hedge TWO ANSWERABLE
questions -- q016 ("What single extra method does UpdateMutator add on top
of AgentMutator?") and q023 ("...what exact method signatures connect
Agent to EnergyMutator?") -- whose named symbols (UpdateMutator,
AgentMutator, EnergyMutator) are real repo classes the ranker simply
missed for that query (it retrieved MutatorListener.java and
WasteMutator.java chunks instead). Absence-from-top-k is not evidence of
absence-from-repo. Keying the decision on the WHOLE-CORPUS symbol index
(built once from every ingested chunk, not from one query's top-k) is what
separates "this symbol was never ingested" from "this symbol exists but
this particular retrieval missed it".

This module imports ONLY stdlib (`os`, `re`) and must NEVER import from
`training/` in any form: the production detector stays mechanically
independent of `training/codeweights_qa_benchmark.py`, the instrument that
scores it -- the same non-tautology discipline `eval_harness.py`'s ROUGE-L
already keeps against `training.reward`.
"""

from __future__ import annotations

import os
import re

# --- symbol shape -----------------------------------------------------------
# A code symbol carries an INTERNAL lowercase/digit-to-uppercase transition
# (AgentSerializer, onEnergyChange, LocationDirection); an ordinary proper
# noun (Shibasuke, Hinton, Sutton) does not. This one rule is what keeps the
# gate from ever mistaking a person's name for a code symbol -- the
# external-person path twin/harness.py's topic gate already handles stays
# untouched.
_IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_INTERNAL_TRANSITION_RE = re.compile(r"[a-z0-9][A-Z]")

# Source filenames carrying a code extension contribute their STEM as a
# symbol, extension dropped (e.g. "AgentSnapshot.java" -> "AgentSnapshot").
_CODE_EXTS = frozenset({"java", "py", "ts", "tsx", "js", "jsx", "kt", "go", "rs", "c", "cpp", "h"})
_FILENAME_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\.(?:" + "|".join(sorted(_CODE_EXTS)) + r")\b"
)
_PATH_SPLIT_RE = re.compile(r"[/:.]")

# Well-known product/framework names that are CamelCase-shaped (they carry
# the same internal transition a real symbol does) but are never repo
# symbols. Extendable at runtime via a comma-separated env var, re-read per
# call -- the same runtime-tunable convention twin/confidence.py uses for
# its thresholds.
_COMMON_TECH_NAMES = frozenset({
    "GitHub", "JavaScript", "TypeScript", "PyTorch", "TensorFlow", "FastAPI",
    "OpenAI", "HuggingFace", "ChatGPT", "NumPy", "SmolLM", "LoRA", "macOS",
    "iPhone", "MacBook", "JSON",
})


def _stoplist() -> frozenset[str]:
    extra_raw = os.environ.get("TWIN_CODE_GATE_STOPLIST", "") or ""
    extra = {name.strip() for name in extra_raw.split(",") if name.strip()}
    return _COMMON_TECH_NAMES | extra


def _camel_tokens(text) -> list[str]:
    """Order-preserving identifier tokens in `text` carrying an internal
    lower/digit-to-upper transition. Never raises; non-string input yields
    []. Shared by `extract_code_symbols` (over a question) and
    `harvest_symbols_from_entries` (over a chunk's `value` text) so both
    apply the identical "what looks like a code symbol" rule."""
    if not isinstance(text, str) or not text:
        return []
    return [m.group(0) for m in _IDENT_RE.finditer(text) if _INTERNAL_TRANSITION_RE.search(m.group(0))]


def extract_code_symbols(question) -> list[str]:
    """Order-preserving, de-duplicated code symbols named in `question`.

    Two sources, both anchored on the internal-transition rule above:
      - CamelCase-shaped identifier tokens (AgentSerializer, onEnergyChange);
      - source filenames with a code extension, contributing the STEM.
    A `TWIN_CODE_GATE_STOPLIST`-extendable stoplist removes CamelCase-shaped
    product/framework names (PyTorch, TypeScript, ...) that are never repo
    symbols. Returns [] for a question naming no symbol at all -- the
    common case (14 of the 26 answerable benchmark questions) -- and for
    any non-string input, including None. Never raises.
    """
    text = question if isinstance(question, str) else ""
    if not text:
        return []

    stoplist = _stoplist()
    found: list[tuple[int, str]] = []

    for m in _FILENAME_RE.finditer(text):
        found.append((m.start(1), m.group(1)))

    for m in _IDENT_RE.finditer(text):
        token = m.group(0)
        if _INTERNAL_TRANSITION_RE.search(token):
            found.append((m.start(), token))

    found.sort(key=lambda pair: pair[0])

    seen: set[str] = set()
    result: list[str] = []
    for _start, symbol in found:
        if symbol in stoplist or symbol in seen:
            continue
        seen.add(symbol)
        result.append(symbol)
    return result


# --- whole-corpus symbol index -----------------------------------------------


def _harvest_symbols_from_source(source) -> set[str]:
    """Identifier-shaped tokens from a chunk entry's `source` field (a
    stored `path` or `path:symbol` string): split on `/`, `:` and `.`,
    dropping code-extension segments (so "EnergyMutator.java" yields
    "EnergyMutator", not "EnergyMutator" + "java")."""
    if not source:
        return set()
    tokens: set[str] = set()
    for part in _PATH_SPLIT_RE.split(str(source)):
        if not part or part.lower() in _CODE_EXTS:
            continue
        tokens.add(part)
    return tokens


def harvest_symbols_from_entries(entries) -> set[str]:
    """Build the whole-corpus symbol set from raw chunk-store entries (the
    same `{"source": ..., "value": ..., ...}` shape
    `store.list_codeweights_chunks` returns, and the shape a codeweights
    chunk-store JSONL carries one row per line).

    Shared by `corpus_symbol_index` (reading live via the store) AND by
    `training.hedge_gate_replay`'s `--index` CLI flag (reading a JSONL file
    directly) so both build the IDENTICAL index from the IDENTICAL entry
    shape -- the replay must not reimplement this harvesting. Never raises;
    a malformed entry is skipped, not fatal.
    """
    tokens: set[str] = set()
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        tokens |= _harvest_symbols_from_source(entry.get("source", ""))
        tokens |= set(_camel_tokens(entry.get("value", "")))
    return tokens


# Module-level cache: (dev_id, embedder, snapshot_key) -> (entry_count, symbols).
# `list_codeweights_chunks` reads the whole JSONL, so a per-request REBUILD
# (the regex harvesting pass over every entry) would be a real latency cost
# -- this cache is load-bearing (T-rn8-02), not an optimisation. The store
# is still queried on every call to learn the current entry count (a bounded
# JSONL parse the store already has to do), but the expensive harvest is
# skipped whenever that count is unchanged, and redone the moment it isn't
# -- so a re-ingest is picked up live, with no restart.
_INDEX_CACHE: dict[tuple[str, str, str], tuple[int, set[str]]] = {}


def reset_index_cache() -> None:
    """Clear the module-level corpus-symbol-index cache. Test-only hook so
    index state never leaks between tests."""
    _INDEX_CACHE.clear()


def corpus_symbol_index(dev_id: str, store) -> set[str] | None:
    """Whole-corpus symbol index for `dev_id`'s ingested CodeWeights
    snapshot, or `None` -- NEVER an empty set -- when no authoritative
    index exists (the store has no `list_codeweights_chunks` method, the
    call raises, or the snapshot has zero chunk entries).

    `None` is a materially different state from "the index exists and this
    symbol is not in it": an unbuilt or wrong-snapshot corpus must never be
    read as proof a symbol is absent (T-rn8-05) -- `should_hedge` degrades
    to its weaker, evidence-based fallback rule on `None` rather than
    treating a missing index as a confident refusal.

    `snapshot_key`/`embedder` are read exactly as
    `training.codeweights_qa_benchmark`'s own `--arm on` preflight reads
    them: `TWIN_CODEWEIGHTS_SNAPSHOT` / `TWIN_FASTWEIGHTS_EMBEDDER`
    (default `"sentence_transformer"`).
    """
    embedder = (os.environ.get("TWIN_FASTWEIGHTS_EMBEDDER", "sentence_transformer") or "").strip()
    embedder = embedder or "sentence_transformer"
    snapshot_key = (os.environ.get("TWIN_CODEWEIGHTS_SNAPSHOT", "") or "").strip()
    cache_key = (str(dev_id), embedder, snapshot_key)

    try:
        list_fn = getattr(store, "list_codeweights_chunks", None)
        if list_fn is None:
            return None
        entries = list_fn(dev_id, embedder, snapshot_key)
    except Exception:  # noqa: BLE001 - a store read must never break answering
        return None

    if not entries:
        return None

    entry_count = len(entries)
    cached = _INDEX_CACHE.get(cache_key)
    if cached is not None and cached[0] == entry_count:
        return cached[1]

    try:
        symbols = harvest_symbols_from_entries(entries)
    except Exception:  # noqa: BLE001 - harvesting must never break answering
        return None

    _INDEX_CACHE[cache_key] = (entry_count, symbols)
    return symbols


# --- the two-sided decision ---------------------------------------------------


def _evidence_text(hits, extra_evidence) -> str:
    parts: list[str] = []
    for hit in hits or []:
        if isinstance(hit, dict):
            parts.append(str(hit.get("source_id", "") or ""))
            parts.append(str(hit.get("snippet", "") or ""))
    parts.append(str(extra_evidence or ""))
    return "\n".join(parts)


def should_hedge(question, hits, *, index, extra_evidence="") -> tuple[bool, list[str]]:
    """The two-sided TWN-06 hedge decision. Returns `(hedge, unknown_symbols)`.

    - `symbols = extract_code_symbols(question)`; empty -> `(False, [])`
      immediately. This is what keeps ordinary chat and the symbol-free
      answerable questions completely untouched.
    - Evidence text is every hit's `source_id` + `snippet`, plus
      `extra_evidence` (the caller's curated `twinOverview`) -- so the
      developer's own world is never hedged away.
    - `index is not None` (AUTHORITATIVE): a symbol is unknown when it is in
      NEITHER the index nor the evidence text. Hedges on ANY unknown symbol
      -- deliberate: a question naming one invented symbol next to one real
      one is exactly the confabulation shape, and every symbol named in the
      12 symbol-bearing ANSWERABLE benchmark questions is a real repo
      symbol, so this costs the answerable side nothing while catching all
      6 controls.
    - `index is None` (FALLBACK, weaker/non-authoritative evidence): hedges
      only when NO named symbol appears in the evidence at all -- the
      weaker rule is required precisely because the evidence is weaker;
      partial evidence must not trigger a refusal.
    - Never raises; any internal failure degrades to `(False, [])` (fail
      open toward answering, matching `read_fastweights`'s never-raises
      contract downstream in `harness.py`).
    """
    try:
        symbols = extract_code_symbols(question)
        if not symbols:
            return (False, [])

        evidence = _evidence_text(hits, extra_evidence)

        if index is not None:
            unknown = [s for s in symbols if s not in index and s not in evidence]
            return (bool(unknown), unknown)

        if any(s in evidence for s in symbols):
            return (False, [])
        return (True, list(symbols))
    except Exception:  # noqa: BLE001 - the gate must never raise
        return (False, [])
