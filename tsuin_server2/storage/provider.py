"""FastAPI dependency provider for CorpusStore.

`get_store()` is what every router imports via `Depends(get_store)` — the
one indirection point that lets an S3-backed CorpusStore drop in later
without touching router code.
"""

from __future__ import annotations

from storage.corpus_store import CorpusStore
from storage.fs_corpus_store import FsCorpusStore
from capture.config import get_data_dir


def get_store() -> CorpusStore:
    return FsCorpusStore(get_data_dir())
