"""twin.fastweights.embedders -- the two config-selectable Embedder
implementations (FW-02), lazily imported by `twin.fastweights._EMBEDDERS`.

This package marker intentionally does NOT import either concrete embedder
module at package-import time -- `twin.fastweights._import_sentence_transformer_embedder`
/`_import_hidden_state_embedder` import `sentence_transformer`/`hidden_state`
directly, so importing `twin.fastweights.embedders` itself must stay
import-light (no torch/sentence_transformers), matching the IMPORT-LIGHT
CONTRACT documented in `twin/fastweights/__init__.py`.
"""

from __future__ import annotations
