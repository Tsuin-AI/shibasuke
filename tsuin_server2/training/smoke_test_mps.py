"""Wave-0 MPS placement + bf16-flag probe (D-01b, RESEARCH Pitfall 11/13).

`smoke_test_ppo.py` (TRN-05) already proved the vendored `trl_0_11_4`
`AutoModelForCausalLMWithValueHead` is API-compatible with the pinned
`transformers==4.57.6` -- but that test never calls `.to("mps")` and never
places its inputs on `mps`; it runs on the implicit default device (CPU).
That proves transformers-API compatibility, NOT MPS-placement compatibility
(RESEARCH.md "Local MPS Training (D-01b revision)" Pitfall 11 -- this is a
still-open gap this module closes cheaply, before any real 3B run).

This module also answers RESEARCH Pitfall 13: whether `SFTConfig(bf16=True)`
(a `TrainingArguments` subclass) constructs cleanly on a non-CUDA/XPU device
for the exact pinned `transformers==4.57.6` -- historically this flag was
gated to CUDA/XPU-class accelerators. The result is *recorded*, not
asserted True -- 03-06 uses the recorded value to decide whether to set the
SFTConfig bf16 flag or fall back to native-bf16-weights training (load
weights in `torch.bfloat16` directly, skip the TrainingArguments
`bf16=`/`fp16=` knob entirely).

Device resolution mirrors this project's ALREADY-established idiom
(`tsuin_server2/main.py`'s `_resolve_device`: "auto" -> cuda > mps > cpu) --
this module does NOT invent a new one, it just narrows to mps-or-cpu since
there is no local CUDA GPU by design (RESEARCH Pitfall 10).

Run standalone:

    tsuin_server2/.venv310/bin/python -m training.smoke_test_mps

(run with cwd=tsuin_server2/ so the `training` package resolves).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

# Make the vendored `trl_0_11_4` package resolve as a top-level import,
# mirroring smoke_test_ppo.py's exact sys.path setup.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

DEFAULT_SMOKE_MODEL_ID = "sshleifer/tiny-gpt2"


def _resolve_mps_or_cpu_device() -> str:
    """Mirror main.py's `_resolve_device` "auto" idiom (cuda > mps > cpu),
    narrowed to mps-or-cpu since this project has no local CUDA GPU by
    design (RESEARCH Pitfall 10 -- training dispatch/eval only runs
    locally, real CUDA training happens on Modal/cloud). Never invents a
    new device-pick convention."""
    import torch

    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_mps_placement_smoke_test(model_id: str = DEFAULT_SMOKE_MODEL_ID) -> dict[str, Any]:
    """Load `model_id` wrapped in the vendored AutoModelForCausalLMWithValueHead,
    explicitly place the model and its inputs on the resolved device, and
    exercise `.forward()` and `.generate()` -- the exact placement step
    smoke_test_ppo.py's existing PASS result left unverified (Pitfall 11).

    Returns a result dict with `passed`, `device`, `transformers_version`,
    `model_id`, and (when not passed) `error`/`skipped_reason`. Records a
    clean "mps_unavailable" skip result (never raises) when mps is not
    present on this machine -- this function's job is to prove MPS
    placement works WHEN mps is available, not to require it be available.
    A genuine forward/generate failure ON mps is a real result, not a skip.
    """
    import torch
    import transformers
    from transformers import AutoTokenizer

    from trl_0_11_4.trl import AutoModelForCausalLMWithValueHead

    transformers_version = transformers.__version__
    device = _resolve_mps_or_cpu_device()

    if device != "mps":
        return {
            "passed": True,
            "skipped_reason": "mps_unavailable",
            "device": device,
            "transformers_version": transformers_version,
            "model_id": model_id,
            "error": None,
        }

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLMWithValueHead.from_pretrained(model_id)
    model = model.to(device)

    inputs = tokenizer("Hello world", return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    try:
        with torch.no_grad():
            forward_out = model(**inputs)
            # Same 3-tuple (logits, loss, value) value-head assertion
            # smoke_test_ppo.py already makes on CPU -- now on mps.
            if not (isinstance(forward_out, tuple) and len(forward_out) == 3):
                raise AssertionError(
                    f"expected a 3-tuple (logits, loss, value) from forward(), got {type(forward_out)}"
                )
            value = forward_out[2]
            if value is None or value.shape[:2] != inputs["input_ids"].shape[:2]:
                raise AssertionError(
                    f"value-head output shape {getattr(value, 'shape', None)} does not match "
                    f"input shape {inputs['input_ids'].shape}"
                )
            if value.device.type != "mps":
                raise AssertionError(f"value-head output lives on {value.device}, expected mps")

            generated = model.generate(**inputs, max_new_tokens=5, do_sample=False)
            if generated.shape[1] <= inputs["input_ids"].shape[1]:
                raise AssertionError("generate() did not produce any new tokens")
            if generated.device.type != "mps":
                raise AssertionError(f"generate() output lives on {generated.device}, expected mps")
    except AttributeError as e:
        # The exact documented failure mode smoke_test_ppo.py's Pitfall 2
        # already watches for on CPU -- record it here for the mps device too.
        return {
            "passed": False,
            "skipped_reason": None,
            "device": device,
            "transformers_version": transformers_version,
            "model_id": model_id,
            "error": f"AttributeError: {e}",
        }

    return {
        "passed": True,
        "skipped_reason": None,
        "device": device,
        "transformers_version": transformers_version,
        "model_id": model_id,
        "error": None,
    }


def probe_bf16_trainingargs_on_device() -> dict[str, Any]:
    """Answer RESEARCH Pitfall 13: does `SFTConfig(bf16=True)` construct
    cleanly on the resolved non-CUDA device for the pinned transformers
    version? Records whether construction raises -- this is an
    observation, not an assertion; the caller (03-06) uses the recorded
    boolean to decide whether to set the bf16 TrainingArguments flag or
    fall back to native-bf16-weights training (load model weights in
    torch.bfloat16 directly, skip the bf16=/fp16= flag entirely)."""
    from trl import SFTConfig

    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            SFTConfig(output_dir=tmp_dir, bf16=True, report_to="none")
            return {"bf16_flag_accepted": True, "error": None}
        except (ValueError, AssertionError, RuntimeError) as e:
            return {"bf16_flag_accepted": False, "error": repr(e)}


def main() -> int:
    placement_result = run_mps_placement_smoke_test()
    if placement_result.get("skipped_reason") == "mps_unavailable":
        print(
            f"[smoke_test_mps] SKIPPED -- mps not available on this machine "
            f"(device={placement_result['device']!r}); nothing to verify."
        )
    elif placement_result["passed"]:
        print(
            f"[smoke_test_mps] PASS -- value-head forward()/generate() ran on "
            f"device={placement_result['device']!r} against "
            f"transformers=={placement_result['transformers_version']}."
        )
    else:
        print(
            f"[smoke_test_mps] FAIL -- device={placement_result['device']!r} "
            f"transformers=={placement_result['transformers_version']}: "
            f"{placement_result['error']}"
        )

    bf16_result = probe_bf16_trainingargs_on_device()
    print(f"[smoke_test_mps] SFTConfig(bf16=True) probe: {bf16_result}")

    if placement_result.get("skipped_reason") == "mps_unavailable" or placement_result["passed"]:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
