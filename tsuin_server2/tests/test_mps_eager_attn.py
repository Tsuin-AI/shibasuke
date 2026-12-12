"""Tests for the shared, torch-free `attn_impl_for_device` helper (quick task
260726-elc) and GPU-free source-level assertions proving every generation
site that later runs `generate(do_sample=True)` passes eager attention on
MPS.

Root cause (verified live on SmolLM3-3B, transformers 4.57.6 / torch 2.8.0):
on MPS, fp16/bf16 combined with the default SDPA attention kernel corrupts
the cached-decode path, so sampled generation raises an invalid-probability
error. Eager attention on MPS is crash-free and byte-identical to fp32
greedy. CUDA and CPU are unaffected and keep the fast default.

No torch/transformers import anywhere in this file (mirrors
tests/test_hf_token_config.py) -- the automated gate must never load the
real 3B model or require a GPU.
"""

from __future__ import annotations

from pathlib import Path

import capture.config as config

# tsuin_server2/tests/ -> tsuin_server2/
_TSUIN_SERVER2 = Path(__file__).resolve().parent.parent
_MAIN_PY = _TSUIN_SERVER2 / "main.py"
_LOCAL_PIPELINE_PY = _TSUIN_SERVER2 / "training" / "local_pipeline.py"
_RLVR_CODEAGENT_TRACE_PY = _TSUIN_SERVER2 / "training" / "rlvr_codeagent_trace.py"
_RLVR_BASELINE_DENSITY_PY = _TSUIN_SERVER2 / "training" / "rlvr_baseline_density.py"


def test_attn_impl_for_device_maps():
    """mps* -> "eager"; cuda*/cpu/None -> None (omit the kwarg, default SDPA)."""
    assert config.attn_impl_for_device("mps") == "eager"
    assert config.attn_impl_for_device("mps:0") == "eager"
    assert config.attn_impl_for_device("cuda") is None
    assert config.attn_impl_for_device("cuda:0") is None
    assert config.attn_impl_for_device("cpu") is None
    assert config.attn_impl_for_device(None) is None


# ---------------------------------------------------------------------------
# Task 2: SERVING site (main.py) -- source-level assertions only. Importing
# main.py triggers the real 3B model load, so we read the source text
# instead of importing the module.
# ---------------------------------------------------------------------------


def test_main_py_serving_load_uses_attn_impl_for_device():
    source = _MAIN_PY.read_text(encoding="utf-8")
    assert "attn_implementation=attn_impl_for_device(device)" in source
    # The import line must pull in the helper alongside get_data_dir.
    import_lines = [line for line in source.splitlines() if line.startswith("from capture.config import")]
    assert any("attn_impl_for_device" in line for line in import_lines)


# ---------------------------------------------------------------------------
# Task 3: TRAINING + HARNESS sites -- source-level assertions (GPU-free, no
# heavy-ML import triggered).
# ---------------------------------------------------------------------------


def test_local_pipeline_uses_attn_impl_for_device_at_all_three_sites():
    source = _LOCAL_PIPELINE_PY.read_text(encoding="utf-8")
    # PPO, GRPO, RLOO non-CUDA loads -- a floor of 3 occurrences.
    assert source.count("attn_impl_for_device") >= 3


def test_local_pipeline_mps_dtype_follows_bf16_flag_not_forced_fp16():
    """quick-260726-f3j: the PPO/GRPO/RLOO non-CUDA training loads no longer
    force fp16 on MPS. Each dtype selection reverts to the bf16-support-probe
    form (torch.bfloat16 if bf16_flag else torch.float16), so MPS uses
    bf16+eager (now live-verified crash-free + byte-identical to fp32 greedy)
    when the probe accepts bf16, and fp16+eager otherwise. Eager attention
    stays wired via attn_impl_for_device because bf16+SDPA on MPS is only
    stochastically safe. Source-level: importing local_pipeline would pull
    the heavy ML stack, so read the source text instead."""
    source = _LOCAL_PIPELINE_PY.read_text(encoding="utf-8")
    mps_force = "device == " + chr(34) + "mps" + chr(34)
    assert mps_force not in source
    assert source.count("torch.bfloat16 if bf16_flag else torch.float16") >= 3
    assert source.count("attn_impl_for_device") >= 3




