"""CodeChunkForm -- the attributable snapshot code-chunk retrieval memory
form (Phase 6, plan 06-04, CW-02).

This is Path A's retrieval mechanism: it indexes repo-snapshot code chunks
(one entry per chunk, written once at ingest time for a pinned commit `T`)
and returns top-k hits ranked by similarity. Each hit's `source_id` is the
REAL stored `path` or `path:symbol` string, byte-for-byte, so claim-level
attribution (TWN-04) survives unmodified into `twin/harness.py`'s
`_format_grounding` -- this is the whole reason this form exists rather than
reusing `KVForm` (which namespace-wraps its source with an f-string module
prefix + colon) or `MatrixForm` (which returns a synthetic module-prefix
constant and is explicitly non-attributable by design). For code, the file
path IS a large part of the answer's value, so no wrapper or synthetic id
is acceptable here.

Key and value are the SAME chunk text (symmetric embedding), so exactly one
embedding call happens per chunk -- `needs_value_vector` returns False, the
same shape as `KVForm`.

Ranking is PURE cosine similarity, with NO age/decay term. `KVForm` decays
by write-order age because corrections accrue over time; a repo snapshot
pinned at one commit `T` has no such time axis -- every chunk in a snapshot
is written in a single ingest pass, so a decay term would rank chunks by
*file traversal order*, an arbitrary artifact that would silently bias the
CW-06 measurement. The `decay` constructor argument is accepted and ignored,
exactly the way `KVForm` accepts and ignores `dim`/`write_rate` for uniform
call-shape compatibility.

All persistence is delegated to the injected `store` (CorpusStore), via the
snapshot-keyed `append_codeweights_chunk`/`list_codeweights_chunks` pair
(06-01) -- this form never opens a file itself (D-15/D-16).
"""

from __future__ import annotations

import numpy as np

from twin.fastweights import MemoryForm
from twin.fastweights.util import cosine_similarity


class CodeChunkForm(MemoryForm):
    def __init__(
        self,
        dim: int,
        decay: float,
        write_rate: float,
        capacity: int,
        embedder_name: str,
        *,
        snapshot_key: str | None = None,
    ) -> None:
        # `dim`/`decay`/`write_rate`/`capacity` are accepted (but unused) so
        # FastWeightMemory.build() can construct this form via the same
        # uniform 5-positional-argument call shape as KVForm/MatrixForm.
        # `decay` in particular is deliberately NEVER applied to scoring --
        # see the module docstring's "Ranking is PURE cosine" section above
        # for why a code snapshot has no write-order age to decay against.
        self.embedder_name = embedder_name
        if snapshot_key is not None:
            self.snapshot_key = snapshot_key
        else:
            from capture import config

            self.snapshot_key = config.get_codeweights_snapshot_key()

    @property
    def needs_value_vector(self) -> bool:
        return False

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
        existing = store.list_codeweights_chunks(dev_id, self.embedder_name, self.snapshot_key)
        entry = {
            "key": np.asarray(key_vec, dtype=np.float32).tolist(),
            "value": value_text,
            "source": source,
            "ts": ts,
            "write_index": len(existing),
        }
        store.append_codeweights_chunk(dev_id, self.embedder_name, self.snapshot_key, entry)

    def read(self, store, dev_id: str, query_vec: np.ndarray, top_k: int) -> list[dict]:
        entries = store.list_codeweights_chunks(dev_id, self.embedder_name, self.snapshot_key)
        if not entries:
            return []

        q = np.asarray(query_vec, dtype=np.float32)

        scored: list[dict] = []
        for entry in entries:
            key = np.asarray(entry["key"], dtype=np.float32)
            score = cosine_similarity(q, key)
            scored.append(
                {
                    "source_id": entry["source"],
                    "snippet": entry["value"],
                    "score": float(score),
                }
            )

        scored.sort(key=lambda h: -h["score"])
        return scored[:top_k]
