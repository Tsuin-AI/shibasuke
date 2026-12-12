"""KVForm -- the top-k decay-weighted KV store memory form (FW-03b).

Discrete (key, value, source, ts, write_index) entries, append-only.
Preserves claim-level source attribution (TWN-04/FW-03): each read hit's
`source_id` carries the REAL commit/hypothesis source
(`f"fastweights:{entry['source']}"`), never a synthetic/generic id.

Decay is computed at READ time only, from each entry's `write_index`
(the count of existing entries at append time) versus the CURRENT total
entry count -- this keeps the store append-only; no line is ever mutated
on write. All persistence is delegated to the injected `store`
(CorpusStore) -- this form never opens a file itself (D-15/D-16).
"""

from __future__ import annotations

import numpy as np

from twin.fastweights import MemoryForm
from twin.fastweights.util import cosine_similarity


class KVForm(MemoryForm):
    def __init__(
        self,
        dim: int,
        decay: float,
        write_rate: float,
        capacity: int,
        embedder_name: str,
    ) -> None:
        # `dim`/`write_rate` are accepted (but unused) so FastWeightMemory.build()
        # can construct both forms via the same uniform call shape -- only the
        # matrix form's outer-product write actually needs them.
        self.decay = decay
        self.capacity = capacity
        self.embedder_name = embedder_name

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
        existing = store.list_fastweights_kv(dev_id, self.embedder_name)
        entry = {
            "key": np.asarray(key_vec, dtype=np.float32).tolist(),
            "value": value_text,
            "source": source,
            "ts": ts,
            "write_index": len(existing),
        }
        store.append_fastweights_kv(dev_id, self.embedder_name, entry, capacity=self.capacity)

    def read(self, store, dev_id: str, query_vec: np.ndarray, top_k: int) -> list[dict]:
        entries = store.list_fastweights_kv(dev_id, self.embedder_name)
        if not entries:
            return []

        current_count = len(entries)
        q = np.asarray(query_vec, dtype=np.float32)

        scored: list[dict] = []
        for entry in entries:
            key = np.asarray(entry["key"], dtype=np.float32)
            age = max(current_count - entry["write_index"], 0)
            decayed_weight = self.decay ** age
            score = cosine_similarity(q, key) * decayed_weight
            scored.append(
                {
                    "source_id": f"fastweights:{entry['source']}",
                    "snippet": entry["value"],
                    "score": float(score),
                }
            )

        scored.sort(key=lambda h: -h["score"])
        return scored[:top_k]
