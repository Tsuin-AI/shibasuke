"""make_stub_adapter — create an UNTRAINED LoRA adapter for demo-dev.

RESEARCH Open Question 1: the Phase 2 walking skeleton runs before Phase 3
lands a trained adapter. Rather than bypassing PEFT and calling the base model
directly, we save a trivially-initialized (untrained) real LoRA adapter so the
exact load_adapter / set_adapter hot-swap code path TWN-02 requires is exercised
now — Phase 3 later drops a trained adapter into data/{dev_id}/adapters/v{N}/
at the same seam.

Run once (heavy: loads the base SmolLM3-3B to attach the adapter):

    tsuin_server2/.venv310/bin/python -m twin.make_stub_adapter

Env knobs:
    TWIN_BASE_MODEL        base model repo id / path (default HuggingFaceTB/SmolLM3-3B)
    TWIN_STUB_ADAPTER_DIR  output dir (default <data_dir>/demo-dev/adapters/stub)
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

# The base model the trained SmolLM3-3B+LoRA adapters are built on
# (matches the base_model_name_or_path recorded in the existing adapter_config).
BASE_MODEL = os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")

# LoRA attention/MLP projections. lm_head is intentionally excluded to keep the
# stub small and fast — it only needs to exercise the load/swap path, not match
# a trained adapter's exact module set.
_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_stub_adapter(out_dir: str) -> Path:
    """Apply an untrained LoraConfig to the base model and save the adapter.

    Writes adapter_config.json + adapter_model.safetensors under `out_dir`.
    Returns the output Path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16 if torch.backends.mps.is_available() or torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)

    lora = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=_TARGET_MODULES,
    )
    peft_model = get_peft_model(base, lora)
    # save_pretrained on a PeftModel writes ONLY the adapter (config + weights),
    # not the base — a small artifact suitable for the stub.
    peft_model.save_pretrained(str(out))
    return out


def _default_out_dir() -> str:
    from capture.config import get_data_dir

    return str(Path(get_data_dir()) / "demo-dev" / "adapters" / "stub")


if __name__ == "__main__":
    out_dir = os.environ.get("TWIN_STUB_ADAPTER_DIR") or _default_out_dir()
    written = make_stub_adapter(out_dir)
    print(f"Wrote untrained stub LoRA adapter to: {written}")
    for f in sorted(written.iterdir()):
        print(f"  - {f.name}")
