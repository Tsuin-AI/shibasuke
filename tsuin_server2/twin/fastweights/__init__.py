"""twin.fastweights -- Fast-Weight Memory (Tier 1) facade (FW-01/FW-02/FW-03).

Mirrors this codebase's ONE clean "interface + concrete-impl + cached-factory"
seam (`storage/corpus_store.py` ABC + `storage/provider.py` DI, per
05-PATTERNS.md #1): two small ABCs (`Embedder`, `MemoryForm`) plus a
`FastWeightMemory` orchestrator that composes one of each -- selected by
`capture.config`'s `get_fastweights_embedder()`/`get_fastweights_form()`
knobs -- and a `get_memory(dev_id)` factory cached per dev_id (mirrors
`twin.get_server()`'s module-level-cache-by-key pattern).

IMPORT-LIGHT CONTRACT (FW-07): this module imports only `numpy` (already a
light, declared dependency) plus stdlib ABCs at top level. `torch`,
`sentence_transformers`, and the concrete embedder/form modules are imported
LAZILY -- only inside `FastWeightMemory.build()`, and only for the specific
embedder/form the active config selects -- so a disabled deployment
(`TWIN_FASTWEIGHTS_ENABLED` unset/OFF) never pays any of that import cost
just from `import twin.fastweights` (proved by
`tests/test_fastweights_facade.py`'s subprocess-isolated import check).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Text -> L2-normalized float32 embedding vector, shape (dim,)."""

    @abstractmethod
    def encode(self, text: str) -> np.ndarray:
        """Return an L2-normalized float32 embedding vector, shape (dim,)."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """The embedder's output vector dimensionality."""


class MemoryForm(ABC):
    """One of the config-selectable fast-weight memory forms (FW-03): the
    outer-product associative matrix, the top-k decay-weighted KV store, or
    (Phase 6, CW-02) the attributable snapshot code-chunk retrieval form.
    All persistence is delegated to the injected `store`
    (CorpusStore) -- a form never opens `data/{dev_id}/...` itself (D-15/D-16)."""

    @property
    @abstractmethod
    def needs_value_vector(self) -> bool:
        """True iff this form's write() needs the VALUE embedded (not just
        the key) -- e.g. the matrix form's outer product needs both k and v;
        the KV form stores the value as text only, so it returns False and
        FastWeightMemory.write() skips the (wasted) value embedding call."""

    @abstractmethod
    def write(
        self,
        store,
        dev_id: str,
        key_vec: np.ndarray,
        value_text: str,
        value_vec: np.ndarray | None,
        source: str,
        ts: str,
    ) -> None:
        """Fold one (key, value) correction into this dev's persisted
        fast-weight state, via `store`."""

    @abstractmethod
    def read(self, store, dev_id: str, query_vec: np.ndarray, top_k: int) -> list[dict]:
        """Return up to `top_k` hits shaped {"source_id": str, "snippet": str,
        "score": float} -- the same contract `twin/retrieval.py`'s
        `retrieve()` returns, so `_format_grounding` renders these unmodified."""

    @property
    def wants_query_text(self) -> bool:
        """False by default (non-abstract, so no existing form needs
        editing to inherit it). A form that overrides this to return True
        receives the raw query TEXT as a keyword-only `query_text=` argument
        to `read`, IN ADDITION to the embedded query vector -- for forms
        with a lexical component that needs the literals the embedding
        discards (quick task 260808-r15's HybridCodeChunkForm). `read`'s own
        ABC signature above does not widen to include it: doing so would
        have forced an edit into every existing form (kv_store.py,
        matrix.py, code_chunks.py) just to add an unused parameter."""
        return False

    @property
    def self_abstains(self) -> bool:
        """False by default (non-abstract, so no existing form needs
        editing to inherit it -- making this abstract would force an edit
        into kv_store.py, matrix.py and code_chunks.py just to declare a
        value they do not need).

        MEANING, not just the return value: a form returning True has
        ALREADY applied its own calibrated relevance bar to the scores it
        emits -- its own FLOOR, on its own scale -- so a caller MUST NOT
        re-threshold those scores against a bar calibrated for a different
        scale. This flag exists to prevent one concrete failure (quick task
        260808-t41): a fused lexical+cosine score (HybridCodeChunkForm)
        judged against a raw-cosine floor (`TWIN_FASTWEIGHTS_MIN_SCORE`,
        calibrated for the KV/matrix cosine*decay scale) silently drops the
        form's own accepted hits -- the ones that cleared its FLOOR but sit
        below the foreign floor. `KVForm`, `MatrixForm` and `CodeChunkForm`
        all score on that raw-cosine-compatible scale, so they keep
        inheriting False and the harness's threshold keeps applying to them
        byte-identically."""
        return False


class FastWeightMemory:
    """Composes one Embedder + one MemoryForm (selected by config) behind a
    single write/read surface, per dev_id."""

    def __init__(self, dev_id: str, embedder: Embedder, form: MemoryForm, store) -> None:
        self.dev_id = dev_id
        self.embedder = embedder
        self.form = form
        self.store = store

    @classmethod
    def build(cls, dev_id: str) -> "FastWeightMemory":
        """Read the active config knobs, instantiate the selected embedder +
        form, inject the shared CorpusStore, and compose them into one
        FastWeightMemory. Embedder/form CLASSES are resolved lazily via
        `_EMBEDDERS`/`_FORMS` -- never imported at this module's top level."""
        from capture import config
        from storage.provider import get_store

        embedder_name = config.get_fastweights_embedder()
        form_name = config.get_fastweights_form()

        embedder_cls = _EMBEDDERS[embedder_name]()
        embedder = embedder_cls()

        form_cls = _FORMS[form_name]()
        form = form_cls(
            embedder.dim,
            config.get_fastweights_decay(),
            config.get_fastweights_write_rate(),
            config.get_fastweights_capacity(),
            embedder_name,
        )

        return cls(dev_id, embedder, form, get_store())

    def write(self, key_text: str, value_text: str, *, source: str, ts: str) -> None:
        """Encode `key_text` always; encode `value_text` only when the
        active form needs the value vector (needs_value_vector gate)."""
        key_vec = self.embedder.encode(key_text)
        value_vec = self.embedder.encode(value_text) if self.form.needs_value_vector else None
        self.form.write(self.store, self.dev_id, key_vec, value_text, value_vec, source, ts)

    def read(self, query_text: str, top_k: int) -> list[dict]:
        """Encode the query and delegate to the active form's read().

        Branches on `self.form.wants_query_text`: a form with a lexical
        component (e.g. HybridCodeChunkForm) additionally receives the raw
        query text it needs but the embedding discards; every other form
        gets the existing 4-positional-argument call, byte-identical to
        before this seam existed. This is why MemoryForm.read's ABC
        signature does not change -- widening it would have forced an edit
        into all three pre-existing forms. `getattr(..., False)` (rather
        than a direct attribute access) so a duck-typed test double that
        predates this seam and never declared `wants_query_text` still
        gets the pre-existing 4-positional-argument call rather than
        raising."""
        query_vec = self.embedder.encode(query_text)
        if getattr(self.form, "wants_query_text", False):
            return self.form.read(self.store, self.dev_id, query_vec, top_k, query_text=query_text)
        return self.form.read(self.store, self.dev_id, query_vec, top_k)


def _import_sentence_transformer_embedder():
    from twin.fastweights.embedders.sentence_transformer import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder


def _import_hidden_state_embedder():
    from twin.fastweights.embedders.hidden_state import HiddenStateEmbedder

    return HiddenStateEmbedder


def _import_matrix_form():
    from twin.fastweights.forms.matrix import MatrixForm

    return MatrixForm


def _import_kv_form():
    from twin.fastweights.forms.kv_store import KVForm

    return KVForm


def _import_code_chunks_form():
    from twin.fastweights.forms.code_chunks import CodeChunkForm

    return CodeChunkForm


def _import_code_chunks_hybrid_form():
    from twin.fastweights.forms.code_chunks_hybrid import HybridCodeChunkForm

    return HybridCodeChunkForm


# Config-name -> lazy-import callable returning the CLASS (never the module
# import itself at this module's top level) -- 05-04 plugs the two embedder
# entries in; the matrix/kv memory forms were built by Phase 5's plan
# (Tasks 2/3); "code_chunks" (Phase 6, CW-02) is the third form, added by
# plan 06-04; "code_chunks_hybrid" (quick task 260808-r15) is the fourth --
# a disabled deployment still pays no form-import cost since every entry
# here is a callable returning the class, not the class itself.
_EMBEDDERS = {
    "sentence_transformer": _import_sentence_transformer_embedder,
    "hidden_state": _import_hidden_state_embedder,
}

_FORMS = {
    "matrix": _import_matrix_form,
    "kv": _import_kv_form,
    "code_chunks": _import_code_chunks_form,
    "code_chunks_hybrid": _import_code_chunks_hybrid_form,
}

_MEMORY_CACHE: dict[str, FastWeightMemory] = {}


def get_memory(dev_id: str) -> FastWeightMemory:
    """Cached per-dev FastWeightMemory, mirroring `twin.get_server()`'s
    module-level-cache-by-key pattern (harness.py) -- the embedder model is
    not reloaded on every request."""
    if dev_id not in _MEMORY_CACHE:
        _MEMORY_CACHE[dev_id] = FastWeightMemory.build(dev_id)
    return _MEMORY_CACHE[dev_id]


def reset_memory_cache() -> None:
    """Test helper: clear the per-dev_id cache."""
    _MEMORY_CACHE.clear()


def peek_memory(dev_id: str) -> FastWeightMemory | None:
    """CACHE-ONLY lookup: `_MEMORY_CACHE.get(dev_id)`, or None on a miss.
    NEVER constructs (unlike `get_memory`, which calls `FastWeightMemory.build()`
    on a miss).

    This is not just `get_memory` with a different name: a caller that only
    wants to know WHICH form is active (quick task 260808-t41's
    `read.form_self_abstains`) must not pay `build()`'s embedder model load,
    and must not populate the cache as a side effect of merely asking. A
    cold cache -- nothing has read/written for this dev_id yet this process
    -- returns None, not a freshly built memory."""
    return _MEMORY_CACHE.get(dev_id)
