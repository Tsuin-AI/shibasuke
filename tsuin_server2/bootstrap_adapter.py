"""bootstrap_adapter — fetch the published Shibasuke V1 LoRA for a pristine twin.

On first launch a brand-new ("pristine") twin should answer the seeded Tsuin
knowledge and defer on unknowns from turn one — before any per-developer
training. That behaviour lives in the published adapter
``debisoft/shibasuke-smollm3-3B-short-reasoner-V1`` (r32 on layers [12-15], base
``HuggingFaceTB/SmolLM3-3B`` — matches the default checkpoint/base, ~27 MB).

This script downloads that adapter once into the canonical demo-dev slot
``<data_dir>/demo-dev/adapters/shibasuke-v1``. ``main._discover_adapter_paths``
prefers that directory as demo-dev's floor when it exists, so no env var is
required; after a developer's first RLPF job the persisted active-adapter
pointer outranks this floor, so personalization still supersedes it.

Idempotent: if ``adapter_model.safetensors`` already exists at the destination
the download is skipped, so first launch needs the network but later launches
are offline-safe.

Run once (cwd MUST be tsuin_server2, so capture.config resolves the data dir):

    python bootstrap_adapter.py

Env knobs:
    TWIN_SHIBASUKE_REPO         HF repo id (default
                                debisoft/shibasuke-smollm3-3B-short-reasoner-V1)
    TWIN_SHIBASUKE_ADAPTER_DIR  output dir (default
                                <data_dir>/demo-dev/adapters/shibasuke-v1)
    TWIN_DATA_DIR               data root (see capture.config.get_data_dir)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_REPO = "debisoft/shibasuke-smollm3-3B-short-reasoner-V1"

# Only the adapter files — never the (absent) base weights. README travels with
# it for provenance.
_ALLOW_PATTERNS = ["adapter_config.json", "adapter_model.safetensors", "README.md"]


def default_adapter_dir() -> Path:
    from capture.config import get_data_dir

    return Path(get_data_dir()) / "demo-dev" / "adapters" / "shibasuke-v1"


def bootstrap(dest: Path, repo: str) -> Path:
    """Download the adapter into ``dest`` unless it is already present.

    Returns the destination Path. Raises on a genuine download failure (so a
    first-launch network error is loud, not a silent fall-through to the stub).
    """
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "adapter_model.safetensors").is_file():
        print(f"bootstrap_adapter: already present, skipping download -> {dest}")
        return dest

    from huggingface_hub import snapshot_download

    print(f"bootstrap_adapter: downloading {repo} -> {dest}")
    snapshot_download(
        repo_id=repo,
        local_dir=str(dest),
        allow_patterns=_ALLOW_PATTERNS,
    )
    return dest


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    repo = os.environ.get("TWIN_SHIBASUKE_REPO", DEFAULT_REPO)
    override = os.environ.get("TWIN_SHIBASUKE_ADAPTER_DIR")
    dest = Path(override) if override else default_adapter_dir()
    written = bootstrap(dest, repo)
    print(f"bootstrap_adapter: Shibasuke V1 adapter ready at: {written}")
    for f in sorted(written.iterdir()):
        print(f"  - {f.name}")
    print(
        "bootstrap_adapter: demo-dev will load this automatically at boot "
        "(main._discover_adapter_paths prefers it over the untrained stub)."
    )
