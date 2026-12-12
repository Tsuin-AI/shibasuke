"""SentenceTransformerEmbedder -- the light, config-selectable default arm of
FW-02's 2-embedder comparison (05-CONTEXT.md: "small MiniLM-class model...
Light, decoupled from the served model, works regardless of vLLM").

Model: `sentence-transformers/all-MiniLM-L6-v2` (6-layer, 384-dim, ~80 MB).
Runs comfortably on CPU; fully decoupled from the vLLM/transformers serving
path -- the recommended default for any live/enabled deployment (05-RESEARCH.md
"Embedding Backend (b)").

IMPORT-LIGHT CONTRACT: `sentence_transformers` is imported LAZILY inside
`_resolve()`, never at this module's top level (mirrors
`training/eval_harness.py`'s `import evaluate  # lazy import` idiom, per
05-PATTERNS.md #4) -- importing this module alone must never pull the heavy
optional dependency into `sys.modules` (proven by a subprocess-isolated test
in tests/test_fastweights_embedders.py).
"""

from __future__ import annotations

import numpy as np

from twin.fastweights import Embedder

_DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_DIM = 384

# Input-length cap (Threat T-05-03, DoS): bound the text handed to the
# tokenizer before encoding, mirroring the harness's existing input-cap
# discipline, so an oversized correction/query cannot force an unbounded
# encode cost.
_MAX_INPUT_CHARS = 2000


class SentenceTransformerEmbedder(Embedder):
    """Text -> 384-dim L2-normalized float32 vector via a lazily-loaded
    MiniLM sentence-transformer model, cached on the instance after first
    use (mirrors capture.inference's MODEL/TOKENIZER lazy-singleton style,
    scoped to this instance rather than the module)."""

    def __init__(self, model_name: str = _DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None

    def _resolve(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy optional dep

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, text: str) -> np.ndarray:
        capped = text[:_MAX_INPUT_CHARS]
        model = self._resolve()
        vec = model.encode(capped, normalize_embeddings=True)  # built-in L2 normalization
        return np.asarray(vec, dtype=np.float32)

    @property
    def dim(self) -> int:
        return _DIM
