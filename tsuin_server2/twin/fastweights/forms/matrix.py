"""MatrixForm -- the outer-product associative matrix memory form (FW-03a).

Gradient-free Hebbian-with-decay: `M <- decay*M + write_rate*outer(v, k)`,
read `r = M @ q`. Constant memory (dim x dim), lossy / NOT attributable --
the read is a linear combination of every value ever written, weighted by
key-similarity and recency-decay; there is no discrete "winning item" to
point back to (05-RESEARCH.md "Why NOT attributable").

Because `r` is a vector in embedding space, not text, this form keeps a
small, capped, rolling side-buffer of the last N raw (value_text, value_vec)
pairs written (persisted by the store, pruned to `capacity`) purely to decode
`r` back to a display snippet via nearest-neighbor cosine lookup -- the
side-buffer is decode-only and never exposed as source_id/ts; the single
synthetic hit this form returns is always attributed to the constant
"fastweights:matrix" source_id, never anything more specific (FW-03's
"not attributable" contract).

All persistence is delegated to the injected `store` (CorpusStore) -- this
form never opens a file itself (D-15/D-16).
"""

from __future__ import annotations

import numpy as np

from twin.fastweights import MemoryForm
from twin.fastweights.util import cosine_similarity, l2_normalize


class MatrixForm(MemoryForm):
    def __init__(
        self,
        dim: int,
        decay: float,
        write_rate: float,
        capacity: int,
        embedder_name: str,
    ) -> None:
        self.dim = dim
        self.decay = decay
        self.write_rate = write_rate
        self.capacity = capacity
        self.embedder_name = embedder_name
        self._write_count = 0

    @property
    def needs_value_vector(self) -> bool:
        return True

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
        if value_vec is None:
            raise ValueError("MatrixForm.write requires a value_vec (needs_value_vector=True)")

        matrix = store.load_or_init_fastweights_matrix(dev_id, self.embedder_name, self.dim)
        k = l2_normalize(np.asarray(key_vec, dtype=np.float32))
        v = l2_normalize(np.asarray(value_vec, dtype=np.float32))

        matrix = self.decay * matrix + self.write_rate * np.outer(v, k)
        self._write_count += 1

        meta = {
            "embedder": self.embedder_name,
            "dim": self.dim,
            "decay": self.decay,
            "write_rate": self.write_rate,
            "write_count": self._write_count,
            "last_write_ts": ts,
        }
        store.save_fastweights_matrix(dev_id, self.embedder_name, matrix, meta)
        store.append_fastweights_matrix_value(
            dev_id,
            self.embedder_name,
            {"value_text": value_text, "value_vec": v.tolist(), "ts": ts},
            capacity=self.capacity,
        )

    def read(self, store, dev_id: str, query_vec: np.ndarray, top_k: int) -> list[dict]:
        matrix = store.load_or_init_fastweights_matrix(dev_id, self.embedder_name, self.dim)
        q = l2_normalize(np.asarray(query_vec, dtype=np.float32))
        r = matrix @ q

        if float(np.linalg.norm(r)) < 1e-6:
            return []  # cold start / no accumulated signal -- never NaN/crash

        values = store.list_fastweights_matrix_values(dev_id, self.embedder_name)
        if not values:
            return []

        best_text = None
        best_score = -1.0
        for entry in values:
            value_vec = np.asarray(entry["value_vec"], dtype=np.float32)
            score = cosine_similarity(r, value_vec)
            if score > best_score:
                best_score = score
                best_text = entry["value_text"]

        return [{"source_id": "fastweights:matrix", "snippet": best_text, "score": float(best_score)}]
