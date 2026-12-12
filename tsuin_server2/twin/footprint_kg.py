"""Hand-rolled local memory / knowledge layer for the "upper-bound" twin.

Replaces the (unavailable-this-hackathon) xtrace cloud memory with a fully
local SQLite + sentence-transformers store that gives the twin two things:

  * a temporal FACT graph  -- declarative facts about the developer, with
    embedding-similarity SUPERSESSION so a restated value hides the stale
    one (mirrors the xtrace value-restatement semantics we validated), and
  * a footprint DOC corpus -- chunks of the developer's real work (GitHub
    PRs/issues/commits, blog, SO ...) each carrying a source URL, so the
    twin can give GROUNDED, CITED answers.

Design goals (hackathon "max brain + footprint" centerpiece):
  - Zero new infra: one SQLite file under {TWIN_DATA_DIR}/footprint/kg.db.
  - Best-effort everywhere: retrieval/recall NEVER raise (they degrade to
    []/"" so they can be dropped into handle_question additively, exactly
    like the fast-weights read block).
  - Citable hits: retrieve_footprint() returns {source_id, snippet, score}
    dicts, the same shape twin.retrieval.retrieve yields, so they flow
    through _format_grounding and the /twin/ask `sources` field for free.
  - Graceful embedding degradation: if sentence-transformers is missing we
    fall back to a deterministic hashing embedding so the store still
    functions offline (lower quality, but never a hard dependency).

Env:
  TWIN_KG_EMBED_MODEL   sentence-transformers model id
                        (default: sentence-transformers/all-MiniLM-L6-v2)
  TWIN_KG_SUPERSEDE_SIM cosine threshold above which a new fact supersedes
                        a prior one for the same dev (default 0.82)
  TWIN_KG_DB            explicit db path override (default data_dir/footprint/kg.db)
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import struct
import threading
import time
from typing import Iterable

import numpy as np

# Reuse the proven declarative normaliser so "we moved X to Y" style change
# narratives become clean "X is now Y." restatements that supersede cleanly.
try:
    from cloud_memory import normalize_to_declarative
except Exception:  # noqa: BLE001 - never let an import shape our availability
    def normalize_to_declarative(text: str) -> str:  # type: ignore
        return text

from cloud_memory import MemoryProvider


_DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_DEFAULT_SUPERSEDE_SIM = 0.82
_HASH_DIM = 384  # matches all-MiniLM-L6-v2 so a mixed store still cosines


# --------------------------------------------------------------------------
# Embedding backend (lazy, guarded, with a deterministic offline fallback)
# --------------------------------------------------------------------------

_embed_lock = threading.Lock()
_embed_model = None          # SentenceTransformer instance, or False if unavailable
_embed_dim = _HASH_DIM


def _hash_embed(text: str) -> np.ndarray:
    """Deterministic bag-of-hashed-tokens embedding — the offline fallback.

    Not semantic, but stable and better than nothing: token-overlap becomes
    a real (if coarse) cosine signal. Used only when sentence-transformers
    cannot be imported/loaded."""
    vec = np.zeros(_HASH_DIM, dtype=np.float32)
    for tok in _tokenize(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % _HASH_DIM] += 1.0
    n = np.linalg.norm(vec)
    return vec / n if n else vec


def _tokenize(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(t) > 1]


def _get_model():
    """Lazy-load the SentenceTransformer once; cache False if unavailable."""
    global _embed_model, _embed_dim
    if _embed_model is not None:
        return _embed_model
    with _embed_lock:
        if _embed_model is not None:
            return _embed_model
        try:
            from sentence_transformers import SentenceTransformer

            name = os.environ.get("TWIN_KG_EMBED_MODEL", _DEFAULT_EMBED_MODEL)
            model = SentenceTransformer(name)
            _dim_fn = (getattr(model, "get_embedding_dimension", None)
                       or model.get_sentence_embedding_dimension)
            _embed_dim = int(_dim_fn())
            _embed_model = model
            print(f"[footprint_kg] embeddings: {name} (dim={_embed_dim})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[footprint_kg] sentence-transformers unavailable "
                  f"({type(exc).__name__}); using hashing fallback", flush=True)
            _embed_model = False
            _embed_dim = _HASH_DIM
    return _embed_model


def embed(texts: Iterable[str]) -> np.ndarray:
    """Return an (n, dim) L2-normalised float32 matrix for `texts`."""
    items = [t if isinstance(t, str) else str(t) for t in texts]
    if not items:
        return np.zeros((0, _embed_dim), dtype=np.float32)
    model = _get_model()
    if model is False:
        return np.vstack([_hash_embed(t) for t in items]).astype(np.float32)
    vecs = model.encode(items, normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vecs, dtype=np.float32)


def _embed_one(text: str) -> np.ndarray:
    return embed([text])[0]


def _pack(vec: np.ndarray) -> bytes:
    return struct.pack(f"<{vec.shape[0]}f", *vec.astype(np.float32).tolist())


def _unpack(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"<{n}f", blob), dtype=np.float32)


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------

def _db_path() -> str:
    override = os.environ.get("TWIN_KG_DB")
    if override:
        return override
    try:
        from capture.config import get_data_dir

        root = os.path.join(get_data_dir(), "footprint")
    except Exception:  # noqa: BLE001
        root = os.path.join(os.path.expanduser("~"), ".twin", "footprint")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "kg.db")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dev_id        TEXT NOT NULL,
    text          TEXT NOT NULL,
    embedding     BLOB NOT NULL,
    source        TEXT,
    created_at    REAL NOT NULL,
    active        INTEGER NOT NULL DEFAULT 1,
    superseded_by INTEGER
);
CREATE INDEX IF NOT EXISTS idx_facts_dev_active ON facts(dev_id, active);

CREATE TABLE IF NOT EXISTS docs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    dev_id     TEXT NOT NULL,
    source_id  TEXT NOT NULL,
    url        TEXT,
    title      TEXT,
    chunk      TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_dev ON docs(dev_id);
"""


class FootprintKG:
    """SQLite-backed fact graph + footprint doc corpus with embedding search."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or _db_path()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---- facts -----------------------------------------------------------

    def add_fact(self, dev_id: str, text: str, *, source: str | None = None,
                 supersede: bool = True) -> int:
        """Insert a declarative fact; optionally supersede near-duplicates.

        Returns the new fact id. Supersession marks any prior ACTIVE fact of
        the same dev whose cosine similarity to the new fact exceeds
        TWIN_KG_SUPERSEDE_SIM as inactive + points it at the new id."""
        text = normalize_to_declarative((text or "").strip())
        if not text:
            return -1
        vec = _embed_one(text)
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO facts(dev_id, text, embedding, source, created_at, active) "
                "VALUES(?,?,?,?,?,1)",
                (dev_id, text, _pack(vec), source, now),
            )
            new_id = int(cur.lastrowid)
            if supersede:
                thr = _supersede_sim()
                rows = self._conn.execute(
                    "SELECT id, embedding FROM facts WHERE dev_id=? AND active=1 AND id!=?",
                    (dev_id, new_id),
                ).fetchall()
                stale = [r["id"] for r in rows
                         if float(np.dot(vec, _unpack(r["embedding"]))) >= thr]
                for sid in stale:
                    self._conn.execute(
                        "UPDATE facts SET active=0, superseded_by=? WHERE id=?",
                        (new_id, sid),
                    )
            self._conn.commit()
        return new_id

    def search_facts(self, dev_id: str, query: str, top_k: int = 5) -> list[dict]:
        vec = _embed_one(query)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, embedding, source FROM facts "
                "WHERE lower(dev_id)=lower(?) AND active=1",
                (dev_id,),
            ).fetchall()
        scored = [
            {"source_id": r["source"] or f"fact:{r['id']}", "snippet": r["text"],
             "score": float(np.dot(vec, _unpack(r["embedding"])))}
            for r in rows
        ]
        scored.sort(key=lambda h: -h["score"])
        return scored[:top_k]

    # ---- docs ------------------------------------------------------------

    def add_docs(self, dev_id: str, items: list[dict]) -> int:
        """Bulk-insert footprint chunks.

        Each item: {source_id, chunk, url?, title?}. Returns count inserted."""
        items = [it for it in items if (it.get("chunk") or "").strip()]
        if not items:
            return 0
        mat = embed([it["chunk"] for it in items])
        now = time.time()
        with self._lock:
            self._conn.executemany(
                "INSERT INTO docs(dev_id, source_id, url, title, chunk, embedding, created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                [
                    (dev_id, it.get("source_id") or "doc", it.get("url"),
                     it.get("title"), it["chunk"], _pack(mat[i]), now)
                    for i, it in enumerate(items)
                ],
            )
            self._conn.commit()
        return len(items)

    def search_docs(self, dev_id: str, query: str, top_k: int = 5) -> list[dict]:
        vec = _embed_one(query)
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_id, url, title, chunk, embedding FROM docs "
                "WHERE lower(dev_id)=lower(?)",
                (dev_id,),
            ).fetchall()
        scored = [
            {"source_id": r["source_id"], "url": r["url"], "title": r["title"],
             "snippet": r["chunk"],
             "score": float(np.dot(vec, _unpack(r["embedding"])))}
            for r in rows
        ]
        scored.sort(key=lambda h: -h["score"])
        return scored[:top_k]

    # ---- combined --------------------------------------------------------

    def retrieve(self, dev_id: str, query: str, *, top_k_facts: int = 4,
                 top_k_docs: int = 4, min_score: float = 0.15) -> list[dict]:
        """Merged, citable hits (facts first, then docs), score-filtered."""
        hits = (self.search_facts(dev_id, query, top_k_facts)
                + self.search_docs(dev_id, query, top_k_docs))
        hits = [h for h in hits if h["score"] >= min_score]
        hits.sort(key=lambda h: -h["score"])
        return hits[: top_k_facts + top_k_docs]

    def counts(self, dev_id: str) -> dict:
        with self._lock:
            f = self._conn.execute(
                "SELECT COUNT(*) FROM facts WHERE lower(dev_id)=lower(?) AND active=1",
                (dev_id,)).fetchone()[0]
            d = self._conn.execute(
                "SELECT COUNT(*) FROM docs WHERE lower(dev_id)=lower(?)", (dev_id,)).fetchone()[0]
        return {"facts": int(f), "docs": int(d)}


def _supersede_sim() -> float:
    try:
        return float(os.environ.get("TWIN_KG_SUPERSEDE_SIM", _DEFAULT_SUPERSEDE_SIM))
    except (TypeError, ValueError):
        return _DEFAULT_SUPERSEDE_SIM


# --------------------------------------------------------------------------
# Module-level singleton + best-effort public API
# --------------------------------------------------------------------------

_kg_singleton: FootprintKG | None = None
_kg_lock = threading.Lock()


def get_kg() -> FootprintKG:
    global _kg_singleton
    if _kg_singleton is None:
        with _kg_lock:
            if _kg_singleton is None:
                _kg_singleton = FootprintKG()
    return _kg_singleton


def retrieve_footprint(dev_id: str, question: str, top_k: int = 6) -> list[dict]:
    """Best-effort citable retrieval for handle_question — NEVER raises."""
    try:
        return get_kg().retrieve(dev_id, question, top_k_facts=top_k // 2 + 1,
                                 top_k_docs=top_k // 2 + 1)[:top_k]
    except Exception as exc:  # noqa: BLE001
        print(f"[footprint_kg] retrieve failed: {type(exc).__name__}", flush=True)
        return []


# --------------------------------------------------------------------------
# MemoryProvider adapter (drop-in for the /complete recall/ingest path)
# --------------------------------------------------------------------------

class LocalKGMemory(MemoryProvider):
    """MemoryProvider backed by the local FootprintKG.

    recall() composes the top facts+docs for the query into a plain-text
    block; ingest() distils the latest user/assistant turn into a fact.
    Both are best-effort and never raise, per the MemoryProvider contract."""

    def recall(self, query, *, user_id=None, mode=None, include=None, group_ids=None) -> str:
        try:
            dev_id = user_id or os.environ.get("TWIN_DEV_ID", "demo-dev")
            hits = get_kg().retrieve(dev_id, query or "")
            if not hits:
                return ""
            lines = []
            for h in hits:
                src = h.get("url") or h.get("source_id") or ""
                tag = f" [{src}]" if src else ""
                lines.append(f"- {h['snippet'].strip()}{tag}")
            return "Known about the developer:\n" + "\n".join(lines)
        except Exception:  # noqa: BLE001 - recall must never raise
            return ""

    def ingest(self, messages, *, user_id, conv_id, outcome=None, agent_id=None,
               app_id=None, agentic=False) -> None:
        try:
            texts = []
            for m in messages or []:
                c = m.get("content") if isinstance(m, dict) else None
                if isinstance(c, str):
                    texts.append(c)
                elif isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and part.get("text"):
                            texts.append(part["text"])
            if outcome:
                texts.append(str(outcome))
            joined = " ".join(t.strip() for t in texts if t and t.strip())
            if joined:
                get_kg().add_fact(user_id, joined[:500], source=f"conv:{conv_id}")
        except Exception:  # noqa: BLE001 - ingest is fire-and-forget
            return None
