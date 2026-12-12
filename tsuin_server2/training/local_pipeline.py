"""MPS-safe local SFT -> DPO -> PPO training entrypoint (D-01b, D-07, D-05,
TRN-03, TRN-04).

This is the subprocess `training.dispatcher_local.LocalTrainingDispatcher`
already launches (`python -m training.local_pipeline --dev-id <id>
--config-file <path> --result-file <path>`) -- see 03-05-SUMMARY.md.
It adapts `training/modal_app.py`'s CUDA-container SFT pipeline (and the
Colab reference script `training_smollm_3b_cuda_..._baseline.py`) to run
the FULL three-stage pipeline in one process on Apple MPS, per
`.planning/phases/03-model-customization-bc-rlpf/03-RESEARCH.md`'s
"Local MPS Training (D-01b revision)" section:

  - Device: `_resolve_device()` mirrors main.py's `_resolve_device` idiom
    (cuda > mps > cpu), narrowed to mps-or-cpu -- this project has no local
    CUDA GPU by design (RESEARCH Pitfall 10).
  - Model loading (RESEARCH Pitfall 12): NO 4-bit quantization config and
    NO accelerate multi-device auto-dispatch kwarg -- load the base model
    directly in bf16, then explicitly place it on the resolved device
    (mirrors main.py's own existing MPS/CPU load: `from_pretrained(...,
    torch_dtype=...)` then `.to(device)`).
  - SFT/DPO precision (RESEARCH Pitfall 13): the bf16 TrainingArguments
    flag is gated on `smoke_test_mps.probe_bf16_trainingargs_on_device()`'s
    recorded result at runtime, rather than assumed -- 03-05 already found
    it IS accepted for the pinned transformers version, but this keeps the
    pipeline correct if that ever changes.
  - Stage-level checkpointing (RESEARCH §6): the adapter is saved after SFT
    (`<output_dir>/sft`) and after DPO (`<output_dir>/dpo`) -- NOT only
    after PPO -- so a PPO crash/OOM still leaves a working BC/DPO adapter
    on disk (CONTEXT.md's Claude's-Discretion BC-only fallback).
  - PPO (RLPF), EXPERIMENTAL: `training.reward_validate.block_if_invalid`
    gates dispatch BEFORE the loop starts; the vendored `trl_0_11_4`
    PPOTrainer runs with `adap_kl_ctrl=True` and `stats["objective/kl"]`
    persisted every step (TRN-04). A caught exception during this stage
    falls back to the DPO checkpoint (`stage="dpo"`) rather than losing
    the whole run -- an uncatchable OOM SIGKILL is handled one level up by
    `LocalTrainingDispatcher.poll()`'s "failed" state, not here.

All heavy ML imports (torch/transformers/peft/trl/trl_0_11_4) are deferred
to inside `run()`'s body (mirrors modal_app.py's convention) so this module
stays importable -- and its CLI wiring/dataset-builder reuse/discipline
statically testable -- without the training stack installed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Make the vendored `trl_0_11_4` package (and this package's own siblings,
# e.g. `dataset_builder`, `reward`, `reward_validate`, `smoke_test_mps`)
# resolve as top-level imports -- mirrors smoke_test_ppo.py/smoke_test_mps.py's
# exact sys.path-insert idiom, not a new convention.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from capture.config import (
    attn_impl_for_device,
    get_anchor_fixture_path,
    get_defer_tool_enabled,
    get_dev_display_name,
    get_sft_anchor_frac,
    get_sft_defer_frac,
    get_sft_emit_frac,
    get_sft_harddefer_frac,
    get_train_window,
)

import schema_converter  # pure/CPU (inspect + typing only); NO torch at module load


# --- SERVED tool header (quick 261114-dax, FU11 emit8) --------------------------------
#
# LOCKSTEP with main.py. Serving renders its tool header from
#     active_tools = [user_memory_save, assistant_memory_save,
#                     project_context_memory_save, get_weather]          (main.py:2092)
#     active_tools_schema = schema_converter.generate_tool_schema(active_tools)  (main.py:2101)
#     for schema in active_tools_schema:                                  (main.py:2103)
#         schema["parameters"] = schema.pop("input_schema")               (main.py:2104)
# and passes it as `xml_tools=active_tools_schema` (main.py:2213). It is NOT the
# hand-written `tools` literal at main.py:2066.
#
# This module CANNOT import main.py (main imports torch; the no-torch-at-module-load
# test forbids it), so the four stubs below exist ONLY to derive that schema CPU-side.
# Each mirrors its main.py callable's signature AND docstring VERBATIM (only these two
# drive the generated schema; bodies are irrelevant):
#     user_memory_save             <- main.py:1496
#     assistant_memory_save        <- main.py:1477
#     project_context_memory_save  <- main.py:1458
#     get_weather                  <- main.py:1617
# They MUST stay in lockstep with the main.py callables (and the serving ORDER above,
# get_weather LAST) so training xml_tools == served xml_tools byte-for-byte. A CPU test
# locks this list against the recomputed transform; the human confirms the byte-match
# against the REAL served active_tools_schema on Ada (hard gate).

def user_memory_save(memory: str):
    """Save important information about the user.

    Args:
        memory: Memory to save about the user.

    Returns:
        The result of the save.
    """
    return ""


def assistant_memory_save(memory: str):
    """Save important information about you, the assistant.

    Args:
        memory: Memory to save in assistant memory.

    Returns:
        The result of the save.
    """
    return ""


def project_context_memory_save(memory: str):
    """Save important information about the project context.

    Args:
        memory: Memory to save in the project context.

    Returns:
        The result of the save.
    """
    return ""


def get_weather(city: str):
    """Get the weather in a city.

    Args:
        city: The city to get the weather for
    """
    return ""


def defer(reason: str):
    """Decline the request when it needs real-time, private, or device/account
    data the twin cannot access, instead of guessing or fabricating an answer.

    Args:
        reason: Short reason the request can't be answered (real-time data,
            personal/account data, or device access the twin lacks).
    """
    return ""


def _build_served_tools_schema() -> list:
    """Replay serving's two steps (main.py:2101 + 2104) over the stubs, in serving order.

    `defer` (quick 261116-2fg) is appended LAST only when the SINGLE shared gate
    `capture.config.get_defer_tool_enabled()` is on -- main.py's `active_tools` calls
    the SAME helper, so the training and serving headers cannot drift. Gate off
    (default) => byte-identical 4-tool header.
    """
    fns = [user_memory_save, assistant_memory_save, project_context_memory_save, get_weather]
    if get_defer_tool_enabled():
        fns.append(defer)
    schema = schema_converter.generate_tool_schema(fns)
    for entry in schema:
        entry["parameters"] = entry.pop("input_schema")
    return schema


SERVED_TOOLS_SCHEMA = _build_served_tools_schema()

BASE_MODEL_NAME = os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")
LORA_RANK = 32  # ltc recipe default (r32/[12-15], base-style-kl runbook 2026-12-12); was 8. alpha follows 2*rank (see line ~505 -> 64 at r32). env: TWIN_LORA_RANK
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
# Matches modal_app.py's LORA_TARGET_MODULES exactly (the already-deployed
# demo-dev stub adapter's shape) -- lm_head/embed_tokens deliberately
# excluded so a freshly-trained adapter round-trips into
# TwinAdapterServer.register_adapter without a shape mismatch.
LORA_TARGET_MODULES = [
    "o_proj", "q_proj", "gate_proj", "up_proj", "v_proj", "down_proj", "k_proj",
]

# Named presets for TWIN_LORA_TARGET_MODULES (quick task 260824-tlv).
#
# The default adapts ALL SEVEN projections, and that width was measured to be
# the problem: S2's adapter v6 (r=16, all seven) took SmolLM3-3B from 20/24
# natural prompts emitting well-formed <tool_call> to ZERO. Zeroing EITHER
# family of its LoRA restores the positive control from 0/16 to 16/16, so the
# destruction needs attention AND MLP together -- an interaction, not one
# guilty projection.
#
# The two families carry different things. Attention-only kept the
# DISCRIMINATION (negative control 6/24 against full v6's 3/24) with 8/24
# strict; MLP-only kept more CAPABILITY (13/24 strict) but lost discrimination
# entirely (15/24, indistinguishable from base). "attn" is therefore the
# preset the evidence points at: the only configuration measured that holds
# some tool-call competence AND the twin's discrimination at once.
#
# SUPERSEDED for the voice/envelope question (quick task 260907-hmb, measured
# 2026-09-11 on tsuin-s2; see 260907-hmb-FINDING-module-presets.md). Retrained
# at layer 12 on an envelope-merged base with the `impossible` restraint arms
# 260824-tlv did not have, NEITHER preset spares the envelope and the asymmetry
# above does not reproduce:
#
#     arm        params@L12   refusals   natural   over-trigger   voice
#     A stock        --         24/60      23/24       16/24        --
#     all seven   839,680        8/60      17/24        6/24      0.0823
#     mlp         626,688        9/60      15/24        8/24      0.0790
#     attn        212,992        2/60      15/24        6/24      0.0863
#
# MLP and attn have IDENTICAL capability here (15/24 each), and MLP kept MORE
# discrimination than attn (9 vs 2), not less. Both land on all-seven. The
# consistent story is REDUNDANCY: either family alone suffices to cause the
# damage, so zeroing one AFTER training helps while training WITHOUT one does
# not -- post-hoc ablation locates where an update ended up, not what a fresh
# run would avoid. Note also that attn installs the voice as well as all seven
# on a QUARTER of the parameters: capacity is not the lever either.
#
# So do NOT reach for "attn" expecting it to protect tool-calling. Most gaps in
# both tables are within their noise floors (~3.2 on /24, ~3.7 on /60); what is
# supported is the negative claim that module choice does not spare the
# envelope. Depth (TWIN_LORA_LAYERS) is unaffected by this and remains the
# productive axis.
_LORA_TARGET_PRESETS = {
    "all": LORA_TARGET_MODULES,
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
    # PEFT's own default for this architecture -- the narrowest common choice.
    "qv": ["q_proj", "v_proj"],
}


def _lora_target_modules() -> list[str]:
    """TWIN_LORA_TARGET_MODULES: a preset name ("all", "attn", "mlp", "qv") or
    a comma-separated explicit list. Unset keeps today's all-seven default, so
    every existing caller is unchanged.

    An unrecognised value is a hard error rather than a fallback to the
    default: silently training the WIDE configuration when someone asked for a
    narrow one is exactly the failure this knob exists to avoid, and it would
    not be visible until the adapter was evaluated.
    """
    raw = os.environ.get("TWIN_LORA_TARGET_MODULES", "").strip()
    if not raw:
        return LORA_TARGET_MODULES
    if raw.lower() in _LORA_TARGET_PRESETS:
        return list(_LORA_TARGET_PRESETS[raw.lower()])
    explicit = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [m for m in explicit if m not in LORA_TARGET_MODULES]
    if not explicit or unknown:
        raise ValueError(
            f"TWIN_LORA_TARGET_MODULES={raw!r} is not a preset "
            f"({sorted(_LORA_TARGET_PRESETS)}) nor a comma-separated subset of "
            f"{LORA_TARGET_MODULES}. Unknown: {unknown or 'none'}."
        )
    return explicit

_DEFAULT_PPO_MAX_STEPS = 30
_DEFAULT_PPO_REWARD_THRESHOLD = 0.9
_PPO_GENERATION_MIN_LENGTH = 32
# ltc recipe: raised 96 -> 1024 (2026-12-12). The short-reasoner terminates early,
# so the GRPO completion-cap sweep 256->16384 was FLAT on the T4 (no OOM, no extra
# allocation): raising the cap is effectively free. Tunable: TWIN_PPO_GEN_MAX_LENGTH.
_PPO_GENERATION_MAX_LENGTH = 1024
_DEFAULT_GRPO_CE_CHUNK = 0

# ltc recipe SFT defaults (voice installs at SFT: high rank x high-LR x high-epochs
# x band [12-15]; base-style-kl runbook 2026-12-12). Both env-tunable via
# TWIN_SFT_EPOCHS / TWIN_SFT_LR. Raised from the previous 1 / 1e-4. NOTE global
# blast radius: these apply to EVERY SFT run (base build + each feedback-correction
# retrain), so a small-n retrain overfits harder -- override per-run if undesired.
SFT_DEFAULT_EPOCHS = 15
SFT_DEFAULT_LR = 3e-4


def _resolve_device() -> str:
    """Full cuda > mps > cpu device pick (mirrors main.py's `_resolve_device`).

    Originally narrowed to mps-or-cpu because the *local* MPS box had no NVIDIA
    GPU (RESEARCH Pitfall 10). But cloud training (SageMaker / a dedicated GPU
    instance) DOES run on CUDA, and the manual PPO stage places its query
    tensors on this device explicitly -- so returning "cpu" on a CUDA box put
    the queries on CPU while `accelerate` put the PPO model on cuda:0, causing
    an index-on-cpu/model-on-cuda device mismatch in `ppo_trainer.generate`.
    The HF Trainer hid this for SFT/DPO by relocating the model itself; PPO
    needs the real device here."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _env_int(name: str, default: int) -> int:
    """os.environ.get + int-with-safe-fallback, mirroring
    dataset_builder._default_heldout_n's exact convention."""
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _grad_ckpt_use_reentrant() -> bool:
    """Gradient-checkpointing implementation selector.

    Default False (non-reentrant, torch's modern default). Set
    TWIN_GRAD_CKPT_USE_REENTRANT=true to force the *reentrant* implementation
    -- a workaround for the torch-2.7+cu128 non-reentrant recompute-metadata
    bug that aborts SFT on the g4dn (T4) DLAMI. Compute profile is unchanged;
    this only picks which checkpoint impl torch uses. Safe here because every
    checkpointed model either calls enable_input_require_grads() or is
    prepared via prepare_model_for_kbit_training(use_gradient_checkpointing=True),
    both of which make inputs require grad (required by reentrant mode).
    """
    return _env_bool("TWIN_GRAD_CKPT_USE_REENTRANT", False)


def _gen_length_bounds() -> tuple[int, int]:
    """Env-tunable generation-length bounds for the PPO/GRPO `LengthSampler`.

    Reads `TWIN_PPO_GEN_MIN_LENGTH` / `TWIN_PPO_GEN_MAX_LENGTH` via the
    existing `_env_int` helper (its try/except int-with-safe-fallback already
    discards a non-integer env value back to the default -- no extra parsing
    needed here), defaulting to the module constants
    `_PPO_GENERATION_MIN_LENGTH` (32) / `_PPO_GENERATION_MAX_LENGTH` (1024),
    which remain unchanged. Read at CALL time (mirrors `_grpo_ce_chunk`), so a
    re-run picks up a new env value with no re-import.

    Guard: both bounds are clamped to a floor of 1, then `gmax` is clamped up
    to `gmin` if the pair is inverted (`gmax < gmin`), so `LengthSampler`
    never receives an inverted/empty range. A one-line flushed note
    (containing the token "generation length bounds guard") is printed ONLY
    when the guard actually adjusted a raw value; the default 32/96 path and
    any already-valid user-provided values stay silent.

    Note that `LengthSampler`'s upper bound is EXCLUSIVE -- per
    `trl_0_11_4/trl/core.py`, `LengthSampler.__init__` builds
    `self.values = list(range(min_value, max_value))`, so a call built from
    the 32/96 defaults samples integer lengths in [32, 95], not [32, 96].

    Honest cost note: this knob EXPOSES longer completions, it does not by
    itself make them fit. Raising `TWIN_PPO_GEN_MAX_LENGTH` alone OOMs on a
    16GB T4 inside `model.generate` -- quick-260724-do5's long-seq A/B showed
    the binding constraint at long context is the generation KV-cache, not
    the logits family `_completion_logprob`/the do5 chunked cross-entropy
    bounds.

    Returns:
        tuple[int, int]: `(gmin, gmax)`, guard-clamped, ready to pass
        directly as the two positional args to `LengthSampler`.
    """
    raw_min = _env_int("TWIN_PPO_GEN_MIN_LENGTH", _PPO_GENERATION_MIN_LENGTH)
    raw_max = _env_int("TWIN_PPO_GEN_MAX_LENGTH", _PPO_GENERATION_MAX_LENGTH)

    gmin = max(1, raw_min)
    gmax = max(1, raw_max)
    if gmax < gmin:
        gmax = gmin

    if (gmin, gmax) != (raw_min, raw_max):
        print(
            f"[local_pipeline] generation length bounds guard: adjusted to "
            f"min={gmin} max={gmax}",
            flush=True,
        )

    return gmin, gmax


def _grpo_generation_kwargs(pad_token_id) -> dict:
    """GRPO rollout `generation_kwargs`, env-tunable via
    `TWIN_GRPO_INHERIT_SAMPLING` (quick task 260902-jxh, root-caused in
    [[2026-09-02-grpo-rollouts-disable-nucleus-sampling]]). Read at CALL
    TIME (mirrors `_gen_length_bounds`/`_grpo_ce_chunk`), so a re-run picks
    up a new env value with no re-import and a test can
    `monkeypatch.setenv` after import.

    Unset (default): returns `{"do_sample": True, "top_p": 1.0, "top_k": 0,
    "pad_token_id": pad_token_id}` -- the SAME four keys this call site has
    always literal-constructed, so every existing/committed run stays
    byte-identical.

    Set truthy: `top_p` and `top_k` are OMITTED from the returned dict --
    never replaced with a different literal -- so `model.generate` inherits
    whatever `top_p`/`top_k` the model's own `generation_config` ships.
    Hardcoding the model card's current values here would silently drift if
    that card ever changes, and would make this diff lie about what it
    does.

    Exists because a measured A/B (same model/prompts/temperature 1.3/1024
    cap, only the sampling kwargs varied) found: eval-path kwargs (no
    top_p/top_k) truncation 0.000 mean 46.8 max 112, vs these GRPO kwargs
    truncation 0.438 mean 493.5 max 1024. The entire gap is the sampling
    distribution, not the generation cap.
    """
    inherit = _env_bool("TWIN_GRPO_INHERIT_SAMPLING", False)
    result = {"do_sample": True, "pad_token_id": pad_token_id}
    if inherit:
        print(
            "[grpo] rollout sampling: TWIN_GRPO_INHERIT_SAMPLING is set -- "
            "top_p/top_k OMITTED from generation_kwargs, generation inherits "
            "the model's own generation_config",
            flush=True,
        )
    else:
        result["top_p"] = 1.0
        result["top_k"] = 0
    return result


def _resolve_output_dir(dev_id: str, config: dict) -> str:
    """`config["output_dir"]` when the caller supplies one; otherwise fall
    back to `CorpusStore.adapters_dir(dev_id)` -- reached through the
    existing storage boundary (D-15/D-16), never a hand-constructed
    `data/{dev_id}/...` path. This is also exactly the parent directory
    `routers/training.py complete_job` computes `f"{adapters_dir}/v{version}"`
    under, so the PPO stage's final save path lines up with
    `LocalTrainingDispatcher.sync_adapter_files`'s same-machine identity
    no-op path."""
    output_dir = config.get("output_dir")
    if output_dir:
        return output_dir
    from storage.provider import get_store

    return get_store().adapters_dir(dev_id)


def _bf16_flag_accepted() -> bool:
    """Gate the SFT/DPO TrainingArguments bf16 flag on
    smoke_test_mps.probe_bf16_trainingargs_on_device()'s recorded result
    (RESEARCH Pitfall 13) -- 03-05 found it IS accepted for the pinned
    transformers version, but re-probing here (cheap: one SFTConfig
    construction) keeps this pipeline correct if that ever changes,
    instead of hardcoding an assumption."""
    from smoke_test_mps import probe_bf16_trainingargs_on_device

    result = probe_bf16_trainingargs_on_device()
    return bool(result.get("bf16_flag_accepted"))


def _bnb_4bit_config():
    """4-bit (QLoRA) quantization config, or None to keep the bf16 path.

    Cuts the 3B base weights from ~6GB (bf16) to ~2GB, which is what lets the
    SFT->DPO->PPO pipeline fit on a single GPU alongside a resident serving
    model. bitsandbytes 4-bit is CUDA-only (no MPS kernels), so this returns
    None off CUDA and on TWIN_TRAIN_4BIT=false, leaving the original MPS/CPU
    bf16 load untouched (RESEARCH Pitfall 12)."""
    import torch

    if _resolve_device() != "cuda" or not _env_bool("TWIN_TRAIN_4BIT", True):
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _load_base_model(device: str):
    """Base-model load for SFT/DPO. On CUDA with TWIN_TRAIN_4BIT (default) this
    is a QLoRA load: 4-bit weights placed via device_map (bitsandbytes forbids a
    later `.to()`), then `prepare_model_for_kbit_training` (casts norms to fp32,
    enables gradient-checkpointing input hooks). Off CUDA it keeps the original
    bf16 `from_pretrained(...).to(device)` shape (RESEARCH Pitfall 12)."""
    import torch
    from transformers import AutoModelForCausalLM

    bnb = _bnb_4bit_config()
    if bnb is not None:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16
        )
        from peft import prepare_model_for_kbit_training

        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=torch.bfloat16)
    return base_model.to(device)


def _lora_config():
    from peft import LoraConfig, TaskType

    # Rank is env-tunable (TWIN_LORA_RANK, default 8): a bigger rank gives the
    # adapter more capacity to memorize a small single-developer corpus. Alpha
    # tracks 2*rank by convention (env-overridable) so the effective LoRA scale
    # stays consistent as rank grows.
    rank = _env_int("TWIN_LORA_RANK", LORA_RANK)
    alpha = _env_int("TWIN_LORA_ALPHA", 2 * rank)
    targets = _lora_target_modules()
    if targets != LORA_TARGET_MODULES:
        print(f"[lora] target_modules={targets} (TWIN_LORA_TARGET_MODULES)", flush=True)

    # TWIN_LORA_LAYERS narrows the adapter by DEPTH, e.g. "8-19" or "8,9,10".
    # Measured (quick task 260824-tlv, matched-capacity graft sweep): the twin's
    # voice lives in layers 8-19 and peaks at 8-11, and tool-call ability
    # anti-correlates with it across depth at r = -0.903. Narrowing by MODULE
    # (attn-only, mlp-only) was tried and failed; depth is the axis the sweep
    # actually implicates. Unset => layers 8-19 (quick 261115-3xg; was the
    # 12-15 deck recipe, quick 261031-rmz); TWIN_LORA_LAYERS=all => every layer.
    layers = _lora_layers()
    kwargs = {}
    if layers is not None:
        kwargs["layers_to_transform"] = layers
        kwargs["layers_pattern"] = "layers"
        print(f"[lora] layers_to_transform={layers} (TWIN_LORA_LAYERS)", flush=True)
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=LORA_DROPOUT,
        target_modules=targets,
        task_type=TaskType.CAUSAL_LM,
        **kwargs,
    )


# History: the deck recipe (quick 261031-rmz) was r4/[12-15]: SFT@12-15 carries
# 98.8% of the full-depth effect and was the only trade-table arm that kept
# restraint (PASS, 0%); r12/r36/all-layers all FAILED restraint.
# 2026-11-15 (quick 261115-3xg) default bumped to r8/[8-19] for DEFERRAL. MEASURED
# on tsuin-ada (harness-regime reconstruction, pools-only, 16 harddefer
# exemplars, held-out DEFER probe, emit8 OFF): r4/[12-15] 0.25 -> r16/all 0.5 ->
# r8/[8-19] 0.625 (0.0 with emit8 ON). r8/[8-19] is the best deferral/capacity
# point measured.
# VOICE COST MEASURED 2026-11-15 (quick 261115-b10) on tsuin-ada: two full S2
# twins trained on the SAME 401-row train split under the emit8-off recipe,
# r4/[12-15] vs r8/[8-19], scored rougeL LCS-F1 vs the dev's own gold feedback on
# 45 held-out rows, greedy, noise floor 0.0 so row-paired SE is the yardstick.
# base 0.0215; r8/[8-19] 0.032 = +0.0105 at 4.04 row-paired-SE (IMPROVED); old
# r4/[12-15] +0.0010 at 0.59 SE (INCONCLUSIVE); r8_minus_r4 = +0.0095. Degeneration
# fraction also dropped vs base (0.289 -> 0.178). So [8-19] overlapping the voice
# ltc recipe: layers [12-15] (base-style-kl runbook 2026-12-12). This narrower band
# is the voice/restraint floor-safe window at r32 and is what the ltc adapter
# (voice 0.399, impI 29/30) trained on. The prior [8-19] default (MEMORY
# voice-lives-in-layers-8-19, fu11-real-pipeline-emit-transfers-deferral-doesnt)
# stays reproducible via TWIN_LORA_LAYERS=8-19. env: TWIN_LORA_LAYERS.
DEFAULT_LORA_LAYERS = [12, 13, 14, 15]
_LORA_LAYERS_ALL_TOKEN = "all"


def _lora_layers():
    """Parse TWIN_LORA_LAYERS -> a list of layer indices, or None for ALL layers.

    DEFAULT (unset / empty) is `[8, 9, ..., 19]` (quick 261115-3xg, measured
    2026-11-15: best deferral point, with r8). It was the deck recipe
    `[12, 13, 14, 15]` (quick 261031-rmz) and before that None (all 36 layers);
    the all-layers "overfit arm" is still reproducible via the explicit escape
    hatch `TWIN_LORA_LAYERS=all`, which returns None.

    [8-19] overlaps the voice layers, but the voice cost was MEASURED 2026-11-15
    (rougeL vs the dev's gold feedback, 45 held-out S2 rows, greedy) and is
    POSITIVE: r8/[8-19] +0.0105 at 4.04 row-paired-SE over base (IMPROVED) vs
    r4/[12-15]'s +0.0010 (INCONCLUSIVE). The bump wins on both deferral and
    voice -- see the block above DEFAULT_LORA_LAYERS.

    Accepts "8-19" (inclusive range), "8,9,10" (explicit list) and "all". An
    unparseable value is a hard error rather than a silent fallback: a typo
    that quietly trained the wrong surface (full depth, or the default) would
    look like the depth-narrowed run that was asked for and report a
    completely misleading result.
    """
    raw = os.environ.get("TWIN_LORA_LAYERS", "").strip()
    if not raw:
        return list(DEFAULT_LORA_LAYERS)
    if raw.lower() == _LORA_LAYERS_ALL_TOKEN:
        return None
    try:
        if "-" in raw and "," not in raw:
            lo, hi = (int(x) for x in raw.split("-", 1))
            if lo > hi:
                raise ValueError(f"range {raw!r} is inverted")
            return list(range(lo, hi + 1))
        return [int(x) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError(
            f"TWIN_LORA_LAYERS={raw!r} is not 'all', a range like '8-19' or a "
            f"list like '8,9,10': {exc}"
        ) from exc


def _sft_anchor_kwargs() -> dict:
    """kwargs for `build_sft_dataset` that mix the cached stock-completion
    ANCHOR rows into the SFT corpus (deck recipe, quick 261031-rmz: ~8% stock
    completions on eval-shaped prompts, with their correct stock targets).

    Returns `{}` -- today's behaviour, byte-for-byte -- whenever anchoring is
    off or cannot run:
      * TWIN_SFT_ANCHOR_FRAC <= 0 (explicit disable);
      * the fixture file is absent/empty (a fresh box before
        training/build_anchor_fixture.py has been run) -- logged, never fatal;
      * TWIN_SFT_ROUTE / TWIN_SFT_KL_REF is set: those experiment paths carry
        their own rehearsal mechanism and must not be silently confounded.
    Every outcome is logged so a silent no-op cannot hide (assert the mechanism
    ran). Pure apart from reading the fixture and printing.
    """
    from anchor_fixture import load_anchor_rows

    frac = get_sft_anchor_frac()
    if frac <= 0.0:
        print("[sft-anchor] off (TWIN_SFT_ANCHOR_FRAC<=0)", flush=True)
        return {}
    if _env_bool("TWIN_SFT_ROUTE", False) or os.environ.get("TWIN_SFT_KL_REF", "").strip():
        print("[sft-anchor] skipped: TWIN_SFT_ROUTE / TWIN_SFT_KL_REF carry their own "
              "rehearsal mechanism", flush=True)
        return {}
    path = get_anchor_fixture_path()
    anchors = load_anchor_rows(path)
    if not anchors:
        print(f"[sft-anchor] no-op: fixture absent or empty at {path} "
              f"(generate it with training/build_anchor_fixture.py)", flush=True)
        return {}
    print(f"[sft-anchor] ON: frac={frac} fixture_rows={len(anchors)} path={path}", flush=True)
    return {"anchor_rows": anchors, "anchor_frac": frac}


def _sft_committed_pool_kwargs(tag: str, env_name: str, frac: float, loader, rows_key: str,
                               frac_key: str, dev_name: str) -> dict:
    """Shared body of `_sft_harddefer_kwargs` / `_sft_emit_kwargs`: mirrors
    `_sft_anchor_kwargs` (off at frac<=0, skipped under TWIN_SFT_ROUTE /
    TWIN_SFT_KL_REF, every outcome logged) but reads a COMMITTED asset."""
    if frac <= 0.0:
        print(f"[{tag}] off ({env_name}<=0)", flush=True)
        return {}
    if _env_bool("TWIN_SFT_ROUTE", False) or os.environ.get("TWIN_SFT_KL_REF", "").strip():
        print(f"[{tag}] skipped: TWIN_SFT_ROUTE / TWIN_SFT_KL_REF carry their own "
              "rehearsal mechanism", flush=True)
        return {}
    rows = loader(dev_name)
    print(f"[{tag}] ON: frac={frac} rows={len(rows)}", flush=True)
    return {rows_key: rows, frac_key: frac}


def _sft_harddefer_kwargs(dev_name: str) -> dict:
    """kwargs for `build_sft_dataset` mixing the COMMITTED harddefer8 pool
    (real-time/personal DEFERRAL exemplars, FU11 lever B; quick 261114-dax).
    Default frac 0.08 (TWIN_SFT_HARDDEFER_FRAC); `{}` when off/skipped."""
    from anchor_fixture import load_harddefer_rows

    return _sft_committed_pool_kwargs(
        "sft-harddefer", "TWIN_SFT_HARDDEFER_FRAC", get_sft_harddefer_frac(),
        load_harddefer_rows, "harddefer_rows", "harddefer_frac", dev_name)


def _sft_emit_kwargs(dev_name: str) -> dict:
    """kwargs for `build_sft_dataset` mixing the COMMITTED emit8 pool
    (get_weather tool-call EMISSION exemplars, FU9/10; quick 261114-dax).
    Default frac 0.08 (TWIN_SFT_EMIT_FRAC); `{}` when off/skipped."""
    from anchor_fixture import load_emit_rows

    return _sft_committed_pool_kwargs(
        "sft-emit", "TWIN_SFT_EMIT_FRAC", get_sft_emit_frac(),
        load_emit_rows, "emit_rows", "emit_frac", dev_name)


def _sft_defer_kwargs(dev_name: str) -> dict:
    """kwargs for `build_sft_dataset` mixing the COMMITTED defer pool
    (defer(reason) tool-call DEFERRAL exemplars; quick 261116-2fg). Default
    frac 0.0 (TWIN_SFT_DEFER_FRAC); `{}` when off/skipped.

    Returns `{}` unless the shared TWIN_DEFER_TOOL gate is on: defer rows are
    rendered WITH the served tool header, so training them against a header
    that lacks `defer` would be exactly the train/serve skew the gate prevents.
    """
    if not get_defer_tool_enabled():
        print("[sft-defer] off: TWIN_DEFER_TOOL not set (defer absent from served header)",
              flush=True)
        return {}
    from anchor_fixture import load_defer_rows

    return _sft_committed_pool_kwargs(
        "sft-defer", "TWIN_SFT_DEFER_FRAC", get_sft_defer_frac(),
        load_defer_rows, "defer_rows", "defer_frac", dev_name)


# Gentle-DPO recipe defaults (deck "Continual Learning in Production Twins",
# quick 261031-rmz): beta 0.5, lr 1e-5, 1 epoch.
DPO_DEFAULT_BETA = 0.5
DPO_DEFAULT_LR = 1e-5
DPO_DEFAULT_EPOCHS = 1


def _dpo_hparams() -> dict:
    """Resolve the DPO hyper-parameters from env (read at call time).

    TWIN_DPO_BETA (default 0.5) / TWIN_DPO_LR (default 1e-5) / TWIN_DPO_EPOCHS
    (default 1). A malformed value falls back to the default, matching the
    `_env_*` convention used by the SFT knobs. Pure: touches no model/torch.
    """
    return {
        "beta": _env_float("TWIN_DPO_BETA", DPO_DEFAULT_BETA),
        "learning_rate": _env_float("TWIN_DPO_LR", DPO_DEFAULT_LR),
        "num_train_epochs": _env_int("TWIN_DPO_EPOCHS", DPO_DEFAULT_EPOCHS),
    }


def _build_train_manifest(dev_id: str, version, trained_rows: list, heldout_rows: list,
                          manual_skip_rows: list, input_rows: list,
                          windowed_out_rows: "list | None" = None) -> dict:
    """Pure builder for train_manifest.json (manifest_version 1).

    The manifest is the SOURCE OF TRUTH for "which rows trained into which adapter";
    a row's `trained_in` field is only a DERIVED cache stamped from it on sync-back
    (routers/training.py complete_job). Do not delete the manifest to "simplify".

    The three row_id lists are pairwise disjoint (first list wins on a clash, in the
    order trained > heldout > manual_skip). `dropped_malformed` counts input rows that
    landed in none of the three lists (no usable row_id, malformed, duplicate, or removed
    by an opt-in TWIN_PRUNE_* flag), so len(trained)+len(heldout)+len(manual_skip)+
    dropped_malformed == len(input_rows) always. Such a row is intentionally left
    untouched on sync-back (trained_in stays ABSENT = unknown).
    """
    from datetime import datetime, timezone

    seen: set = set()

    def _ids(rows: list) -> list:
        out: list = []
        for r in rows:
            rid = r.get("row_id") if isinstance(r, dict) else None
            if isinstance(rid, str) and rid and rid not in seen:
                seen.add(rid)
                out.append(rid)
        return out

    trained_ids = _ids(trained_rows)
    heldout_ids = _ids(heldout_rows)
    skip_ids = _ids(manual_skip_rows)
    # Every input row lands in exactly one list OR is counted here, so the partition
    # is exact by construction: rows with no usable row_id, rows split_heldout dropped
    # as malformed, duplicate row_ids, and rows removed by an opt-in TWIN_PRUNE_* flag.
    dropped_malformed = len(input_rows) - len(trained_ids) - len(heldout_ids) - len(skip_ids)
    manifest = {
        "manifest_version": 1,
        "dev_id": dev_id,
        "version": version,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "trained_row_ids": trained_ids,
        "heldout_row_ids": heldout_ids,
        "manual_skip_row_ids": skip_ids,
        "dropped_malformed": dropped_malformed,
    }
    if windowed_out_rows is not None:
        # TWIN_TRAIN_WINDOW provenance (quick 261031-rmz): well-formed rows that
        # were older than the sliding window and so NOT trained. INFORMATIONAL --
        # they are still counted inside `dropped_malformed` above, so the
        # partition identity (trained+heldout+manual_skip+dropped_malformed ==
        # len(input)) is unchanged and sync-back still leaves their `trained_in`
        # ABSENT (unknown). The key is only present when a window was applied.
        manifest["windowed_out_row_ids"] = _ids(windowed_out_rows)
    return manifest


def _write_train_manifest(adapter_path: str, manifest: dict) -> None:
    """Drop train_manifest.json INTO `adapter_path` (the adapter dir itself, never its
    parent: dispatcher.sync_adapter_files mirrors exactly the dir fetch_result returns).

    `adapter_path` is result["adapter_path"] and is NOT always v{version}: it is
    output_dir/dpo for a DPO-only (TWIN_SKIP_PPO) or RL-failed run, and
    output_dir/v{version} only for a successful PPO/GRPO run. Defensive: a disk error
    must never lose a trained adapter, so every failure is printed and swallowed.

    KNOWN LIMITATION (out of scope, not fixed): dispatcher_remote.sync_adapter_files
    parses dev_id/version from the remote path with
    `/data/([^/]+)/adapters/v(\\d+)/?$`, so a `.../dpo` path does not match and a
    REMOTE-dispatched DPO-fallback run would fail to sync its manifest (it raises).
    j2/ada use the LOCAL dispatcher (copytree/identity), so the live path is unaffected.
    """
    try:
        os.makedirs(adapter_path, exist_ok=True)
        with open(os.path.join(adapter_path, "train_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - never lose a trained adapter over provenance
        print(f"[local_pipeline] train_manifest write failed: {type(exc).__name__}: {exc}",
              flush=True)


def run(dev_id: str, config: dict) -> dict:
    """GPU-free orchestrator for SFT -> DPO -> PPO. Loads/creates NO model and
    no CUDA context itself -- it only computes the CPU-only held-out split
    (the single source of truth for train_rows, shared by both children) and
    then spawns two child processes in sequence: `_spawn_sft_dpo_subprocess`
    (which fully EXITS, releasing the ~10GB of accelerate/optimizer residual
    SFT+DPO leave behind) followed by `_spawn_ppo_subprocess` (the RL stage,
    now guaranteed a clean full GPU). Returns the result dict the caller
    (`main()`) writes to `--result-file`, matching the shape
    `LocalTrainingDispatcher.fetch_result` / `routers/training.py
    complete_job` already consume: {"adapter_path", "stage", "version",
    "metrics": {...}}.
    """
    from dataset_builder import drop_skipped_rows, split_heldout

    output_dir = _resolve_output_dir(dev_id, config)
    os.makedirs(output_dir, exist_ok=True)
    version = config.get("version", 1)

    # Multi-turn SFT recipe (quick 261118-x87): a PARALLEL, env-gated stage that
    # replaces the SFT->DPO->RL chain below. Unset => this branch is skipped and
    # the default path is untouched.
    if _multiturn_enabled():
        mt_metrics = _multiturn_sft_stage(dev_id, output_dir, version)
        return {"adapter_path": mt_metrics.get("adapter_path"), "stage": "multiturn",
                "version": version, "metrics": mt_metrics}

    # AUTO multi-turn pre-stage (quick 261119-0wt): if NEW untrained multi-turn threads
    # exist, train them FIRST (own subprocess) and warm-start the standard recipe from the
    # result, composing both into one v<version>. No-op when none are new. Kill switch:
    # TWIN_MULTITURN_AUTO_OFF=1.
    if not _env_bool("TWIN_MULTITURN_AUTO_OFF", False):
        try:
            _new_mt = _untrained_multiturn_sessions(dev_id)
        except Exception as _exc:  # detection must never break a normal run
            _new_mt = []
            print(f"[multiturn] pre-stage detection failed: {type(_exc).__name__}; standard proceeds", flush=True)
        if _new_mt:
            _mt_out = os.path.join(output_dir, "_multiturn_pre", f"v{version}")
            _incoming_warm = _multiturn_warm_start_source(dev_id, config)
            print(f"[multiturn] pre-stage warm-start from "
                  f"{_incoming_warm or '(fresh LoRA — no accumulated adapter yet)'}", flush=True)
            print(f"[multiturn] {len(_new_mt)} untrained multi-turn session(s); pre-stage -> {_mt_out}", flush=True)
            _mt_res = _spawn_multiturn_subprocess(dev_id, output_dir, version, _mt_out, _new_mt, _incoming_warm)
            if _mt_res.get("trained"):
                _mark_multiturn_trained(dev_id, _new_mt)
                config = {**config, "warm_start_path": _mt_out}
                os.environ["TWIN_WARM_START"] = "1"  # standard child warm-starts from the pre-stage adapter
                print(f"[multiturn] pre-stage done ({_mt_res.get('n_examples')} ex); standard warm-starts from {_mt_out}", flush=True)
            else:
                print(f"[multiturn] pre-stage trained nothing ({_mt_res.get('reason')}); standard proceeds", flush=True)

    rows = config.get("rows", [])
    _input_rows = list(rows)  # for the train_manifest partition (captured pre-filter)
    # --- Manual-skip filter (quick 261019-inh): UNCONDITIONAL, before the split.
    # A row the developer pruned with /prune-rs never reaches Twin SFT/DPO/GRPO
    # training. Not behind an env flag (TWIN_PRUNE_DATASET ships off, so a gated
    # filter would be dead code -- the defect being fixed) and BEFORE
    # split_heldout (after it, a skipped row would still land in held-out and be
    # scored against). The claim is narrow: this covers the run() path only.
    rows, _manual_skipped = drop_skipped_rows(rows)
    print(f"[local_pipeline] manual skip: dropped={len(_manual_skipped)} "
          f"(of {len(_manual_skipped) + len(rows)})")
    for _skipped_row, _ in _manual_skipped:
        _msgs = _skipped_row.get("messages")
        _fb = _msgs[3] if isinstance(_msgs, list) and len(_msgs) > 3 else None
        _fb_text = _fb.get("content", "") if isinstance(_fb, dict) else ""
        print(f"[local_pipeline] manual skip: dropped row_id={_skipped_row.get('row_id')!r} "
              f"feedback={str(_fb_text)[:40]!r}")
    # --- Sliding training window (TWIN_TRAIN_WINDOW, default 0 = off; quick
    # 261031-rmz). When > 0, train on only the most-recent N well-formed
    # corrections ("above 64, slide the window: track the current voice"). Applied
    # AFTER the manual-skip filter (a pruned row must not occupy a window slot) and
    # BEFORE split_heldout (the held-out set is carved from inside the window).
    # With the knob unset this is a no-op returning `rows` itself.
    from dataset_builder import apply_train_window

    _window = get_train_window()
    rows, _windowed_out = apply_train_window(rows, _window)
    if _window > 0:
        print(f"[local_pipeline] window applied: kept={len(rows)} windowed_out="
              f"{len(_windowed_out)} (TWIN_TRAIN_WINDOW={_window})", flush=True)
    train_rows, heldout_rows = split_heldout(rows, n=config.get("heldout_n"))
    assert train_rows, (
        "training.local_pipeline.run: no training rows remain after the "
        "held-out split (config['rows'] was empty or too small). Dispatch "
        "with a non-empty corpus (CorpusStore.list_training_rows(dev_id))."
    )

    # --- Flag-gated dataset pruning (TWIN_PRUNE_DATASET, default off) -------
    # Conservative, heuristic cleanup of the training corpus (audit-identified
    # bad rows: truncated/degenerate hypotheses, unclosed-<think> leaks, canned
    # non-answers, raw Discord mention ids, low-signal style chatter, exact
    # duplicates) BEFORE training. Default OFF: with the flag unset, run() is
    # byte-for-byte identical to today -- matches this project's every-new-
    # TWIN_*-flag-ships-off convention (TWIN_SKIP_PPO, TWIN_WARM_START,
    # TWIN_STYLE_KL_REF, TWIN_SERVE_ENGINE all default off). The conservative
    # floor inside prune_rows/prune_style_rows guarantees train_rows is never
    # emptied even when this is later flipped on for the tiny live corpus.
    # NOTE: the manual-skip filter above is deliberately OUTSIDE this flag and
    # outside that floor -- a manual prune is the developer's own authority and
    # must neither be gated off by default nor resurrected by the floor.
    if _env_bool("TWIN_PRUNE_DATASET", False):
        from dataset_builder import prune_rows, prune_style_rows

        incoming_style_rows = config.get("style_rows", [])
        pruned_train_rows, dropped_train = prune_rows(train_rows)
        pruned_style_rows, dropped_style = prune_style_rows(incoming_style_rows)

        print(f"[local_pipeline] prune: train_rows kept={len(pruned_train_rows)} "
              f"dropped={len(dropped_train)} (of {len(train_rows)})")
        for _dropped_row, _reason in dropped_train:
            print(f"[local_pipeline] prune: dropped train row "
                  f"commit_sha={_dropped_row.get('commit_sha')!r} reason={_reason}")
        print(f"[local_pipeline] prune: style_rows kept={len(pruned_style_rows)} "
              f"dropped={len(dropped_style)} (of {len(incoming_style_rows)})")
        for _dropped_row, _reason in dropped_style:
            print(f"[local_pipeline] prune: dropped style row "
                  f"text={_dropped_row.get('text')!r} reason={_reason}")

        train_rows = pruned_train_rows
        # Rebind config to a dict-spread copy overriding ONLY "style_rows", so
        # the existing `style_rows = config.get("style_rows", [])` read below
        # transparently picks up the pruned rows and every other config key
        # (output_dir/version/warm_start_path/style_adapter_path/...) is
        # preserved untouched.
        config = {**config, "style_rows": pruned_style_rows}

    # --- Optional LLM-judge prune (TWIN_PRUNE_JUDGE, default off) -----------
    # Minimal guarded hook: applies ONLY when a caller-injected score_fn is
    # present in config (the JSON dispatch path cannot carry a callable, so in
    # the real subprocess this is normally absent). Loads NO model and imports
    # no torch/transformers here -- run() stays a GPU-free orchestrator; the
    # model-backed score_fn provider is out of scope for this code+tests-only
    # change (judge_rows itself is fully implemented and unit-tested via a
    # stub score_fn in dataset_builder).
    if _env_bool("TWIN_PRUNE_JUDGE", False):
        judge_score_fn = config.get("judge_score_fn")
        if callable(judge_score_fn):
            from dataset_builder import judge_rows

            train_rows, dropped_judge = judge_rows(train_rows, judge_score_fn)
            print(f"[local_pipeline] judge prune: train_rows kept={len(train_rows)} "
                  f"dropped={len(dropped_judge)}")
        else:
            print("[local_pipeline] TWIN_PRUNE_JUDGE is on but no judge_score_fn "
                  "is available in config; skipping the judge prune stage")

    # --- Stages 1+2: SFT (Behavioral Cloning) + DPO — run in a SUBPROCESS ---
    # that fully EXITS before the RL child starts, releasing the ~10GB of
    # accelerate/optimizer residual SFT+DPO leave behind (process exit is the
    # only reliable release of that memory). Failure here is FATAL (there is
    # no adapter below DPO) -- _spawn_sft_dpo_subprocess raises on child
    # failure rather than returning a fallback.
    # Style rows are a SIBLING corpus (raw developer sentences from Discord), fed
    # only to the style pre-training phase inside the SFT+DPO child. They are NOT
    # part of `rows`/the held-out split: they carry no ChatML turns and would be
    # meaningless to DPO/RL.
    style_rows = config.get("style_rows", [])
    # No separately-captured style corpus (the common case for a twin whose only
    # data is training_rows -- the OSS/demo twin and j2 both lack a style-capture
    # sibling corpus): derive style rows from each row's ACCEPTED developer prose
    # (feedback.free_text) so the style pre-training phase -- and thus the base+style
    # KL reference (TWIN_STYLE_KL_REF) -- actually engages instead of silently
    # no-opping (style_saved=False). See runbook base-style-kl-voice-defer-restraint.md
    # ("the no-op trap"). Gated on the KL ref being on so disabling it restores the
    # prior behavior exactly.
    if not style_rows and _env_bool("TWIN_STYLE_KL_REF", True):
        _derived_style = []
        for _row in train_rows:
            _txt = ((_row.get("feedback") or {}).get("free_text") or "").strip()
            if _txt:
                _derived_style.append({"text": _txt})
        if _derived_style:
            style_rows = _derived_style
            print(f"[local_pipeline] derived {len(style_rows)} style rows from "
                  f"feedback.free_text (no captured style corpus)", flush=True)
    # Previous adapter for TWIN_WARM_START; the router resolves it (it owns the
    # store), so this orchestrator stays store-free.
    warm_start_path = config.get("warm_start_path")
    # Persistent style snapshot: resume from it, and write the updated one back to
    # the same place. Resolved by the router (it owns the store).
    style_adapter_path = config.get("style_adapter_path")
    style_adapter_save_dir = config.get("style_adapter_save_dir") or style_adapter_path

    sft_dpo_result = _spawn_sft_dpo_subprocess(
        dev_id, output_dir, version, train_rows, heldout_rows, style_rows, warm_start_path,
        style_adapter_path, style_adapter_save_dir
    )

    metrics: dict[str, Any] = {
        "sft_loss": sft_dpo_result.get("sft_loss"),
        "dpo_loss": sft_dpo_result.get("dpo_loss"),
        "heldout_n": sft_dpo_result.get("heldout_n"),
        "style_loss": sft_dpo_result.get("style_loss"),
        "style_rows_n": sft_dpo_result.get("style_rows_n", 0),
        "style_ppl_before": sft_dpo_result.get("style_ppl_before"),
        "style_ppl_after": sft_dpo_result.get("style_ppl_after"),
        "style_ppl_delta": sft_dpo_result.get("style_ppl_delta"),
        "warm_started_from": sft_dpo_result.get("warm_started_from"),
        "style_resumed_from": sft_dpo_result.get("style_resumed_from"),
        "style_snapshot_saved": sft_dpo_result.get("style_snapshot_saved"),
        "stage": "dpo",
    }
    dpo_save_path = sft_dpo_result["dpo_save_path"]
    adapter_path = dpo_save_path
    stage = "dpo"

    # Training provenance (quick 261020-axq): what this run actually trained on, held
    # out, and manually skipped. Written into result["adapter_path"] on EVERY return
    # path below -- the TWIN_SKIP_PPO early return AND the final return -- via the
    # SAME helper. adapter_path is output_dir/dpo unless PPO/GRPO succeeds.
    _manifest = _build_train_manifest(
        dev_id, version, train_rows, heldout_rows,
        [r for r, _ in _manual_skipped], _input_rows,
        windowed_out_rows=_windowed_out if _window > 0 else None,
    )

    if _env_bool("TWIN_SKIP_PPO", False):
        # Experimental PPO disabled by config: return the checkpointed DPO adapter.
        metrics["ppo_skipped"] = True
        _write_train_manifest(adapter_path, _manifest)
        return {"adapter_path": adapter_path, "stage": stage, "version": version, "metrics": metrics}

    # --- Stage 3: RL (PPO/RLPF) — run in a SUBPROCESS for a clean GPU -------
    # The SFT+DPO subprocess above has fully EXITED, releasing all of its ~10GB
    # of accelerate/optimizer residual, so this orchestrator (parent) now holds
    # ~0 GPU. The RL child therefore gets a clean, nearly-full card — this is
    # the fix that lets the RL stage run at larger context/group sizes that
    # previously OOM'd against the co-resident SFT+DPO residual. A failing/absent
    # child leaves the DPO checkpoint (stage stays "dpo").
    # RL reuses the SAME style snapshot the SFT+DPO child resumed/updated, so its
    # KL reference (base+style) matches the accumulated voice in the policy.
    ppo_result = _spawn_ppo_subprocess(dpo_save_path, output_dir, version, train_rows,
                                       style_adapter_save_dir)
    # Symmetric two-key wiring (TWIN_RL_ALGO=grpo prototype): _ppo_stage returns
    # ppo_metrics, _grpo_stage returns grpo_metrics -- fall back to grpo_metrics
    # only when there is no ppo_metrics, so PPO's merge is unchanged.
    metrics.update(ppo_result.get("ppo_metrics", ppo_result.get("grpo_metrics", {})))
    if ppo_result.get("stage") in ("ppo", "grpo"):
        stage = ppo_result.get("stage")
        adapter_path = ppo_result.get("adapter_path", adapter_path)
    metrics["stage"] = stage
    _write_train_manifest(adapter_path, _manifest)
    return {"adapter_path": adapter_path, "stage": stage, "version": version, "metrics": metrics}


def _style_heldout_ppl(model, tokenizer, rows: list, device) -> float | None:
    """Mean token-level PERPLEXITY of `model` on the developer's own held-out
    sentences — our style metric.

    Why perplexity and not the cosine reward the RL stages use: style IS the
    marginal distribution P(text) of the developer's writing, and perplexity is
    exactly the (exponentiated) negative log-likelihood the twin assigns to
    unseen text they wrote. Lower => the twin finds their phrasing more natural.
    The held-out cosine reward, by contrast, scores CONTENT match against a
    target answer and is blind to voice.

    Measured on sentences held OUT of the style training slice, so it reports
    generalization to the developer's voice rather than memorization. Returns
    None when there is nothing scoreable.
    """
    import math

    import torch

    if not rows:
        return None
    was_training = model.training
    model.eval()
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for row in rows:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            if ids.shape[1] < 2:
                continue  # need >=2 tokens for a single next-token prediction
            loss = model(ids, labels=ids).loss
            n_pred = ids.shape[1] - 1  # labels are shifted internally
            total_nll += float(loss) * n_pred
            total_tokens += n_pred
    if was_training:
        model.train()
    if not total_tokens:
        return None
    return math.exp(total_nll / total_tokens)


def _style_pretrain_stage(model, tokenizer, style_rows: list, output_dir: str,
                          bf16_flag: bool, version: int = 1) -> dict:
    """Style PRE-TRAINING phase: plain next-token prediction on the developer's
    OWN sentences (captured from Discord), run BEFORE the task SFT so the twin
    absorbs the developer's voice first and the task SFT then shapes behavior on
    top of it.

    Deliberately a distinct phase (own knobs, own metrics, independently
    skippable) but it trains the SAME PeftModel object the caller then hands to
    SFT -> DPO -- exactly as SFT and DPO already share one model object. That
    avoids a second base-model load and an adapter save/reload round-trip, which
    a separate process would force for no memory benefit (this stage is the same
    size as SFT).

    The key difference from `build_sft_dataset`'s conversational mode: this uses
    trl's TEXT mode (`dataset_text_field="text"`), so NO chat template is applied
    and the loss is plain next-token over the raw sentence. That is the point --
    we want the developer's phrasing, not an instruction-following format.

    Returns {"style_loss", "style_rows_n"}; a no-op ({} with style_rows_n 0) when
    there are no style rows or TWIN_SKIP_STYLE is set, so a corpus without style
    data leaves the existing SFT->DPO->RL behavior byte-identical.
    """
    from trl import SFTConfig, SFTTrainer

    from dataset_builder import build_style_dataset

    if _env_bool("TWIN_SKIP_STYLE", False):
        return {"style_skipped": True, "style_rows_n": 0}
    if not style_rows:
        return {"style_rows_n": 0}

    # Bound per-run cost as the style corpus grows: train on a random SAMPLE of
    # at most TWIN_STYLE_SAMPLE_N sentences (0 = use everything, the default).
    #
    # Random — not a rotating window — is deliberate. Every run rebuilds the LoRA
    # from base (`get_peft_model` above), so nothing carries over between runs:
    # a run only ever learns the slice it just saw. Style therefore cannot be
    # "accumulated" across runs by walking a cursor; what a slice CAN do is
    # ESTIMATE the developer's style distribution, and a uniform random sample is
    # the unbiased estimator of it. A rotating window would instead train each
    # version on one biased contiguous chunk (e.g. only last month's messages).
    #
    # Seeded by `version` (not the global set_seed(42) above, which would pin the
    # same sample forever) so each run draws a DIFFERENT slice, while any given
    # version stays reproducible.
    sample_n = _env_int("TWIN_STYLE_SAMPLE_N", 0)
    style_total = len(style_rows)
    style_sampled = False
    if sample_n > 0 and style_total > sample_n:
        import random as _random

        style_rows = _random.Random(version).sample(style_rows, sample_n)
        style_sampled = True
        print(f"[local_pipeline] style corpus sampled: {sample_n}/{style_total} "
              f"rows (seed=version={version})")

    # Hold out a slice of the developer's OWN sentences to measure style on
    # (TWIN_STYLE_HELDOUT_N, 0 = no measurement). Held out BEFORE training so the
    # perplexity below reports generalization to their voice, not memorization.
    # Skipped when it would leave too little to train on.
    heldout_n = _env_int("TWIN_STYLE_HELDOUT_N", 8)
    style_heldout: list = []
    if heldout_n > 0 and len(style_rows) >= heldout_n * 2:
        style_heldout = style_rows[-heldout_n:]
        style_rows = style_rows[:-heldout_n]

    # Style BEFORE: the LoRA is freshly zero-init'd (lora_B == 0), so this is the
    # BASE model's perplexity on the developer's voice — the baseline the style
    # phase has to beat.
    style_device = next(model.parameters()).device
    ppl_before = _style_heldout_ppl(model, tokenizer, style_heldout, style_device)

    cloze_ratio = _env_float("TWIN_STYLE_CLOZE_RATIO", 0.0)
    style_dataset = build_style_dataset(style_rows, cloze_ratio=cloze_ratio, seed=version)
    n_style = len(style_dataset) if hasattr(style_dataset, "__len__") else 0
    if not n_style:
        return {"style_rows_n": 0}

    style_kwargs: dict[str, Any] = dict(
        output_dir=os.path.join(output_dir, "_style_trainer_scratch"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=_env_int("TWIN_STYLE_GRAD_ACCUM", 4),
        save_strategy="no",
        eval_strategy="no",
        logging_steps=5,
        learning_rate=_env_float("TWIN_STYLE_LR", 1e-4),
        max_grad_norm=1.0,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        report_to="none",
        push_to_hub=False,
        num_train_epochs=_env_int("TWIN_STYLE_EPOCHS", 1),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()},
        # Packing concatenates short messages into full-length sequences — most
        # chat messages are far shorter than max_length, so this is what makes a
        # corpus of one-liners trainable at reasonable step counts.
        packing=_env_bool("TWIN_STYLE_PACKING", True),
        max_length=_env_int("TWIN_STYLE_MAX_LEN", 1024),
        # TEXT mode: no chat template, plain next-token over row["text"].
        dataset_text_field="text",
        seed=42,
    )
    if bf16_flag:
        style_kwargs["bf16"] = True

    style_trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**style_kwargs),
        train_dataset=style_dataset,
        processing_class=tokenizer,
    )
    style_train_result = style_trainer.train()
    style_loss = (
        float(style_train_result.training_loss)
        if getattr(style_train_result, "training_loss", None) is not None
        else None
    )
    # Style AFTER: same held-out sentences, now post-style-training. The DELTA
    # (before - after) is the actual "did the twin pick up their voice" signal;
    # a positive delta means their unseen sentences got more probable.
    ppl_after = _style_heldout_ppl(model, tokenizer, style_heldout, style_device)
    ppl_delta = (ppl_before - ppl_after) if (ppl_before and ppl_after) else None

    print(f"[local_pipeline] style pre-training done: rows={n_style} "
          f"(cloze_ratio={cloze_ratio}) loss={style_loss} "
          f"style_ppl {ppl_before} -> {ppl_after} (delta {ppl_delta})")
    return {
        "style_loss": style_loss,
        "style_rows_n": n_style,
        "style_corpus_n": style_total,
        "style_sampled": style_sampled,
        "style_cloze_ratio": cloze_ratio,
        "style_heldout_n": len(style_heldout),
        "style_ppl_before": ppl_before,
        "style_ppl_after": ppl_after,
        "style_ppl_delta": ppl_delta,
    }



def _dus_train_grafts() -> list[int] | None:
    """TWIN_DUS_TRAIN_GRAFTS -- which grafted layers this phase trains, by
    POSITION in TWIN_DUS_SOURCES ("0" is the first graft, G1). Unset trains all
    of them, which is what every DUS run before the per-layer regime did."""
    raw = os.environ.get("TWIN_DUS_TRAIN_GRAFTS", "").strip()
    if not raw:
        return None
    return [int(x) for x in raw.split(",") if x.strip()]


def _dus_train_base_layers() -> list[int] | None:
    """TWIN_DUS_TRAIN_BASE_LAYERS -- ORIGINAL layers to train alongside the
    grafts, by absolute index. Setting this DELIBERATELY BREAKS the frozen-base
    guarantee; unset (the default) keeps every prior DUS run's behaviour."""
    raw = os.environ.get("TWIN_DUS_TRAIN_BASE_LAYERS", "").strip()
    if not raw:
        return None
    return [int(x) for x in raw.split(",") if x.strip()]


def _dus_optimizer(model, base_lr: float, weight_decay: float):
    """AdamW with the DUS gates in their OWN param group.

    A gate is ONE scalar that scales an entire grafted layer, and AdamW's step
    is ~lr regardless of gradient magnitude. At the SFT LR (1e-4) a gate travels
    ~0.005 over a 55-step epoch -- measured, and indistinguishable from the zero
    it started at, which left the graft contributing ~0.3% of its output while
    the run logged perfectly ordinary losses. The gates also get weight_decay=0:
    decay pulls a parameter toward zero, and zero is exactly the value that
    switches the graft off.
    """
    import torch

    from dus_graft import GATE_ATTR

    gates, rest = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (gates if GATE_ATTR in name else rest).append(param)
    gate_lr = _env_float("TWIN_DUS_GATE_LR", 1e-2)
    print(f"[local_pipeline] DUS optimizer: {len(rest)} LoRA tensors @ lr={base_lr}, "
          f"{len(gates)} gates @ lr={gate_lr} (no weight decay)", flush=True)
    return torch.optim.AdamW(
        [{"params": rest, "lr": base_lr, "weight_decay": weight_decay},
         {"params": gates, "lr": gate_lr, "weight_decay": 0.0}],
        lr=base_lr,
    )


def _make_kl_sft_trainer(base_cls, peft_model, beta: float, exclude_id: int, stats: dict):
    """SFTTrainer whose loss adds beta * KL(ref || policy) on NON-excluded rows.

    TWIN_SFT_KL_REF (quick task 260907-hmb). Rehearsal rows (stock tool calls
    mixed into the voice corpus) restore restraint but cost ~40% of the voice
    gain, and more steps do not buy it back. This anchors the VOICE rows to a
    frozen voice-only reference adapter ("klref") while the rehearsal rows keep
    plain cross-entropy -- the reference's distribution on rehearsal rows is the
    damaged one, so anchoring those would undo the rehearsal.

    ROW RESOLUTION INSIDE PACKED SEQUENCES. bfd packing concatenates rows;
    `position_ids` restart at 0 at each row, so a row is a segment of
    cumsum(position_ids == 0). A segment containing `exclude_id` (the
    `<tool_call>` special token -- present in every rehearsal row and in no
    voice row, measured 80/80 vs 0/446) is excluded. KL is taken at positions
    whose NEXT token lies in the same non-excluded segment and has a label.

    Loss scaling follows HF Trainer: when the CE is already normalised across
    gradient accumulation (model_accepts_loss_kwargs + num_items_in_batch), the
    per-micro-batch KL mean is divided by the accumulation steps so beta means
    the same thing either way.
    """
    import torch
    import torch.nn.functional as F

    # TRL's default loss_type "chunked_nll" computes CE from hidden states in
    # chunks and returns outputs.logits = None. Rather than switch the KL arms to
    # a different CE path than the arms they are compared with, capture the final
    # (post-norm) hidden state and project ONLY the anchored positions through the
    # frozen lm_head -- same CE as every other arm, bounded memory.
    _inner = peft_model.get_base_model()
    _final_norm = _inner.model.norm
    _lm_head = _inner.lm_head

    class _KLSFTTrainer(base_cls):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            _cap = {}
            _h = _final_norm.register_forward_hook(lambda _m, _i, o: _cap.__setitem__("h", o))
            try:
                loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                                     num_items_in_batch=num_items_in_batch)
            finally:
                _h.remove()
            ids = inputs["input_ids"]
            pos = inputs.get("position_ids")
            labels = inputs.get("labels")
            if pos is not None:
                seg = torch.cumsum((pos == 0).long(), dim=-1)
                stats["packed_batches"] += 1
            else:
                seg = torch.ones_like(ids)
            B, T = ids.shape
            mask = torch.zeros(B, T - 1, dtype=torch.bool, device=ids.device)
            for b in range(B):
                hit = ids[b] == exclude_id
                ex = torch.isin(seg[b], torch.unique(seg[b][hit])) if bool(hit.any()) \
                    else torch.zeros_like(hit)
                ok = (seg[b, :-1] == seg[b, 1:]) & ~ex[:-1]
                if labels is not None:
                    ok &= labels[b, 1:] != -100
                mask[b] = ok
                stats["excluded_tokens"] += int(ex.sum())
            n = int(mask.sum())
            stats["kl_positions"] += n
            stats["calls"] += 1
            if n:
                fwd = {k: inputs[k] for k in ("input_ids", "attention_mask", "position_ids") if k in inputs}
                _tcap = {}
                with torch.no_grad():
                    peft_model.set_adapter("klref")
                    _th = _final_norm.register_forward_hook(lambda _m, _i, o: _tcap.__setitem__("h", o))
                    try:
                        model(**fwd)
                    finally:
                        _th.remove()
                        peft_model.set_adapter("default")
                    t = _lm_head(_tcap["h"][:, :-1][mask]).float()
                if getattr(outputs, "logits", None) is not None:
                    s = outputs.logits[:, :-1][mask].float()
                    stats["student_logits_from"] = "outputs"
                else:
                    assert "h" in _cap, "final-norm hook did not fire on the policy forward"
                    s = _lm_head(_cap["h"][:, :-1][mask]).float()
                    stats["student_logits_from"] = "final_norm_hook"
                kl = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1),
                              log_target=True, reduction="batchmean")
                term = beta * kl
                if (getattr(self, "model_accepts_loss_kwargs", False) and num_items_in_batch is not None
                        and getattr(self, "compute_loss_func", None) is None):
                    term = term / max(1, int(getattr(self, "current_gradient_accumulation_steps",
                                                     self.args.gradient_accumulation_steps)))
                loss = loss + term
                kv = float(kl.detach())
                stats["kl_sum"] += kv
                stats["kl_n"] += 1
                if stats["kl_first"] is None:
                    stats["kl_first"] = kv
                stats["kl_last"] = kv
                if stats["kl_n"] % 50 == 1:
                    print(f"[sft-kl] micro-batch {stats['calls']}: KL(ref||policy)={kv:.4f} "
                          f"on {n} voice positions, {stats['excluded_tokens']} rehearsal tokens "
                          f"excluded so far", flush=True)
            return (loss, outputs) if return_outputs else loss

    return _KLSFTTrainer


def _make_routed_sft_trainer(base_cls, peft_model, exclude_id: int, stats: dict):
    """SFTTrainer that ROUTES gradients by row type between two adapters.

    TWIN_SFT_ROUTE (quick task 260907-hmb). Two LoRA adapters sit on the same
    modules and are BOTH active in every forward: "default" (voice) and
    "rehearsal". Voice-row tokens update only "default"; rehearsal-row tokens
    update only "rehearsal". Neither row type can push on the other's weights,
    which removes interference through shared parameters by construction.

    The objective is arm E's CE exactly: TRL's CE covers positions t with
    labels[t+1] != -100 (the collator already masks each packed row's first
    token); those positions are PARTITIONED by whether the target token lies in
    a segment containing `exclude_id` (<tool_call>: every rehearsal row, no
    voice row), and each part is normalised by the same token count TRL uses,
    so voice CE + rehearsal CE == the plain CE. Only the gradient routing
    differs. Costs two forward/backward passes per micro-batch.
    """
    import torch
    import torch.nn.functional as F

    _inner = peft_model.get_base_model()
    _final_norm = _inner.model.norm
    _lm_head = _inner.lm_head
    P_voice = [p for n, p in peft_model.named_parameters() if "lora_" in n and ".default." in n]
    P_reh = [p for n, p in peft_model.named_parameters() if "lora_" in n and ".rehearsal." in n]
    assert P_voice and P_reh, "routing needs both a 'default' and a 'rehearsal' adapter"

    def _masks(inputs):
        ids, labels = inputs["input_ids"], inputs["labels"]
        pos = inputs.get("position_ids")
        seg = torch.cumsum((pos == 0).long(), dim=-1) if pos is not None else torch.ones_like(ids)
        reh_tok = torch.zeros_like(ids, dtype=torch.bool)
        for b in range(ids.shape[0]):
            hit = ids[b] == exclude_id
            if bool(hit.any()):
                reh_tok[b] = torch.isin(seg[b], torch.unique(seg[b][hit]))
        valid = labels[:, 1:] != -100                     # exactly TRL's CE positions
        reh = valid & reh_tok[:, 1:]                      # classified by the TARGET token
        return valid & ~reh, reh

    def _masked_ce_sum(model, inputs, mask):
        cap = {}
        h = _final_norm.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
        try:
            fwd = {k: inputs[k] for k in ("input_ids", "attention_mask", "position_ids") if k in inputs}
            model(**fwd)
        finally:
            h.remove()
        logits = _lm_head(cap["h"][:, :-1][mask]).float()
        return F.cross_entropy(logits, inputs["labels"][:, 1:][mask], reduction="sum")

    class _RoutedSFTTrainer(base_cls):
        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            inputs = self._prepare_inputs(inputs)
            m_voice, m_reh = _masks(inputs)
            if num_items_in_batch is None:
                denom = float(max(1, int((inputs["labels"][:, 1:] != -100).sum()))
                              * self.args.gradient_accumulation_steps)
            else:
                denom = float(num_items_in_batch)
            total = torch.zeros((), device=inputs["input_ids"].device)
            for name, mask, on, off in (("voice", m_voice, P_voice, P_reh),
                                        ("rehearsal", m_reh, P_reh, P_voice)):
                n = int(mask.sum())
                if n == 0:
                    continue
                for p in off:
                    p.requires_grad_(False)
                for p in on:
                    p.requires_grad_(True)
                try:
                    with self.compute_loss_context_manager():
                        loss = _masked_ce_sum(model, inputs, mask) / denom
                    self.accelerator.backward(loss)
                finally:
                    for p in P_voice + P_reh:
                        p.requires_grad_(True)
                total = total + loss.detach()
                stats[f"{name}_positions"] += n
                stats[f"{name}_ce_sum"] += float(loss.detach()) * denom
            stats["steps"] += 1
            if stats["steps"] % 200 == 1:
                print(f"[sft-route] micro-batch {stats['steps']}: voice positions "
                      f"{stats['voice_positions']}, rehearsal positions {stats['rehearsal_positions']}",
                      flush=True)
            return total

    return _RoutedSFTTrainer


def _save_routed_adapters(model, tokenizer, sft_dir: str, voice_dir: str) -> dict:
    """Save routed adapters: the voice adapter alone (diagnostic) to `voice_dir`,
    and default+rehearsal as ONE rank-2r LoRA to `sft_dir`, so every eval tool
    loads it unchanged. Two LoRAs on the same module, B1A1*s + B2A2*s, equal one
    LoRA with A = [A1; A2], B = [B1 B2] and the same scale s = alpha/r -- so r and
    alpha both double."""
    import copy
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    import torch

    cfg = model.peft_config["default"]
    assert not getattr(cfg, "use_rslora", False), "rank-concat assumes alpha/r scaling"
    model.save_pretrained(voice_dir, selected_adapters=["default"])
    sd_v = get_peft_model_state_dict(model, adapter_name="default")
    sd_r = get_peft_model_state_dict(model, adapter_name="rehearsal")
    assert set(sd_v) == set(sd_r), "adapters cover different modules"
    out = {}
    for k in sd_v:
        if k.endswith("lora_A.weight"):
            out[k] = torch.cat([sd_v[k], sd_r[k]], dim=0).contiguous()
        elif k.endswith("lora_B.weight"):
            out[k] = torch.cat([sd_v[k], sd_r[k]], dim=1).contiguous()
        else:
            raise ValueError(f"unexpected adapter tensor {k}")
    os.makedirs(sft_dir, exist_ok=True)
    save_file({k: v.detach().cpu() for k, v in out.items()}, os.path.join(sft_dir, "adapter_model.safetensors"))
    comb = copy.deepcopy(cfg)
    comb.r = cfg.r * 2
    comb.lora_alpha = cfg.lora_alpha * 2
    comb.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)
    nz = lambda sd: float(sum(float(v.abs().sum()) for k, v in sd.items() if k.endswith("lora_B.weight")))
    return {"combined_rank": comb.r, "combined_alpha": comb.lora_alpha,
            "voice_B_abs": nz(sd_v), "rehearsal_B_abs": nz(sd_r), "n_tensors": len(out)}


# 07-04: the reason trl's construction-time bf16 cast is neutralised on the warm-start branches.
# Evidence: dpo_warmstart_probe record 07-04-PROBE-cell-4bit.json (trl 1.8.0, peft 0.17.1, L4,
# style adapter from tsuin-k2, sha256 b07c633f...): all 504 trainable adapter tensors
# (30,228,480 params) went float32 -> bfloat16 at DPOTrainer construction with
# TWIN_TRAIN_4BIT=true. Mechanism only -- the subject was a single-episode adapter, so the record
# says nothing about per-episode COMPOUNDING, in either direction. trl's cast
# (dpo_trainer.py `if _is_quantized_model:`) is unconditional and sits AFTER the ref_model branch,
# so passing an explicit `ref_model=` would NOT avoid it; the fix is snapshot-and-restore.
WARMSTART_BF16_GUARD = (
    "restore-fp32-after-construction (trl==1.8.0 dpo_trainer.py casts every trainable param to "
    "bf16 when the model is quantized; probe 07-04-PROBE-cell-4bit.json confirmed 504/504 tensors "
    "fp32->bf16; mechanism only, not compounding)"
)


def _dpo_trainer_for_warm_start(model, dpo_args, dpo_dataset, tokenizer, dpo_extra,
                                warm_started_from, style_resumed_from, four_bit=None,
                                trainer_cls=None):
    """The single place a DPOTrainer is constructed for `_sft_dpo_stage`.

    On a WARM-STARTED model (style-snapshot resume or TWIN_WARM_START) trl==1.8.0's
    unconditional in-place bf16 cast of every trainable parameter (quantized models only)
    would silently re-round the accumulated adapter. So snapshot every trainable
    non-bf16 parameter before construction and put back exactly those whose dtype the
    construction changed -- values are bit-identical to what was loaded, not re-rounded.

    The fresh-LoRA and DUS branches pass neither warm-start path, get no snapshot, and
    construct exactly as before (nothing to protect there).
    """
    import torch

    if trainer_cls is None:
        from trl import DPOTrainer as trainer_cls  # noqa: N813

    warm = bool(warm_started_from or style_resumed_from)
    snapshot = {}
    if warm:
        snapshot = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and param.dtype != torch.bfloat16
        }
    trainer = trainer_cls(
        model=model,
        args=dpo_args,
        train_dataset=dpo_dataset,
        processing_class=tokenizer,
        **dpo_extra,
    )
    if warm:
        restored = 0
        for name, param in model.named_parameters():
            saved = snapshot.get(name)
            if saved is not None and param.dtype != saved.dtype:
                param.data = saved.to(param.device)
                restored += 1
        print(f"[local_pipeline] WARMSTART_BF16_GUARD: {WARMSTART_BF16_GUARD}; "
              f"four_bit={four_bit}; restored {restored}/{len(snapshot)} adapter tensors",
              flush=True)
    return trainer


# The three LoRA STRUCTURE knobs that a RESUME branch silently inherits instead
# of honoring (quick 261101-qty): PeftModel.from_pretrained reuses the resumed
# adapter's rank / target_modules / layers_to_transform, so these have NO effect
# on a resumed run's adapter structure. Only a fresh LoRA consults them.
_RESUME_INHERITED_LORA_ENV = ("TWIN_LORA_RANK", "TWIN_LORA_LAYERS", "TWIN_LORA_ALPHA")


def _warn_resumed_lora_knobs_ignored(resumed_path: str) -> None:
    """One loud WARNING when a LoRA STRUCTURE knob is set while a RESUME branch is
    taken, so the previously-silent inheritance is auditable (quick 261101-qty).

    Computes the subset of `_RESUME_INHERITED_LORA_ENV` present in os.environ. If
    none is set it returns immediately and prints NOTHING (the default path stays
    byte-identical). Otherwise it prints ONE line naming the resumed path and the
    set vars, stating they are IGNORED and that TWIN_LORA_FORCE_FRESH builds a
    fresh LoRA that honors them instead.
    """
    set_vars = [name for name in _RESUME_INHERITED_LORA_ENV if name in os.environ]
    if not set_vars:
        return
    print(f"[local_pipeline] WARNING: resuming LoRA from {resumed_path} -- the "
          f"resumed adapter's rank/target_modules/layers are in effect and "
          f"{', '.join(set_vars)} are IGNORED for this run; set "
          f"TWIN_LORA_FORCE_FRESH=1 to build a fresh LoRA that honors "
          f"TWIN_LORA_* instead", flush=True)


def _build_or_resume_model(base_model, style_adapter_path, warm_start_path):
    """Build the LoRA/DUS model for `_sft_dpo_stage`, returning the 4-tuple
    `(model, style_resumed_from, warm_started_from, dus_info)`.

    WARM START (TWIN_WARM_START + a resolvable previous adapter): continue from
    the last version's adapter instead of a fresh LoRA. This is what makes the
    per-run style slice ACCUMULATE — with the default fresh LoRA, every run
    rebuilds from base and a run only ever knows the slice it just saw.

    Off by default, and deliberately so: warm starting changes the semantics of
    EVERY stage below (SFT/DPO/RL all inherit the previous adapter), so drift
    and over-fitting compound across versions and a version is no longer
    reproducible from base alone. An unresolvable path falls back to a fresh
    LoRA rather than failing the run.
    STYLE ACCUMULATION. The style SNAPSHOT is the accumulation vehicle: it is
    saved right after the style phase (in `_sft_dpo_stage`, before any task
    training) and resumed here on the next run. That is what lets each run's
    fresh slice of the developer's sentences ADD UP over time, while the
    SFT/DPO/RL adaptation that follows is thrown away every run and never
    contaminates it.

    Deliberately preferred over TWIN_WARM_START (which resumes from the previous
    SERVING adapter and therefore compounds task drift across versions). The
    snapshot accumulates style ONLY.

    Still ONE adapter here: `_grpo_stage` loads `dpo_save_path` as a single
    adapter dir, and PEFT saves *named* adapters into subdirs, so emitting two
    adapters would break RL/serving. The two-adapter split (and with it the
    KL-reference fix, so RL stops treating accumulated style as drift-from-base
    to penalize) is a separate, GPU-verified change.

    NOTE (quick 261101-qty): the two RESUME branches below INHERIT the resumed
    adapter's LoRA structure and silently ignore TWIN_LORA_RANK / TWIN_LORA_LAYERS
    / TWIN_LORA_ALPHA. `_warn_resumed_lora_knobs_ignored` makes that visible, and
    the ships-off `TWIN_LORA_FORCE_FRESH` flag bypasses the RESUME branches (NOT
    the DUS branch) to build a fresh LoRA that honors those knobs, leaving
    style_resumed_from / warm_started_from None so the DPO bf16 guard treats the
    run as fresh.
    """
    style_resumed_from = None
    warm_started_from = None
    dus_info = None

    force_fresh = _env_bool("TWIN_LORA_FORCE_FRESH", False)
    want_resume = (
        (style_adapter_path and os.path.isdir(style_adapter_path))
        or (_env_bool("TWIN_WARM_START", False) and warm_start_path
            and os.path.isdir(warm_start_path))
    )
    if force_fresh and want_resume:
        from peft import get_peft_model

        bypassed = (style_adapter_path
                    if (style_adapter_path and os.path.isdir(style_adapter_path))
                    else warm_start_path)
        print(f"[local_pipeline] TWIN_LORA_FORCE_FRESH=1: BYPASSING resume of "
              f"{bypassed} and building a FRESH LoRA so TWIN_LORA_* apply; "
              f"style_resumed_from/warm_started_from stay None", flush=True)
        model = get_peft_model(base_model, _lora_config())
        return model, None, None, None

    if style_adapter_path and os.path.isdir(style_adapter_path):
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_model, style_adapter_path, is_trainable=True)
        style_resumed_from = style_adapter_path
        print(f"[local_pipeline] STYLE resumed from snapshot: {style_adapter_path} "
              f"(bf16 guard: {WARMSTART_BF16_GUARD})")
        _warn_resumed_lora_knobs_ignored(style_adapter_path)
    elif _env_bool("TWIN_WARM_START", False) and warm_start_path and os.path.isdir(warm_start_path):
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_model, warm_start_path, is_trainable=True)
        warm_started_from = warm_start_path
        print(f"[local_pipeline] WARM START from previous adapter: {warm_start_path} "
              f"(bf16 guard: {WARMSTART_BF16_GUARD})")
        _warn_resumed_lora_knobs_ignored(warm_start_path)
    elif os.environ.get("TWIN_DUS_SOURCES", "").strip():
        # DEPTH UP-SCALING FOR THE VOICE (quick task 260824-tlv). The bare base
        # already HAS the tool-call envelope (20/24 natural strict, 15/24 false);
        # v6 destroyed it because the voice update is smeared across the same
        # weights that carry the calling behaviour. So freeze the base
        # bit-exactly, graft zero-gated duplicate layers, and put the voice in
        # THOSE -- the envelope then survives by construction rather than by
        # hoping the update spares it.
        #
        # Measured with GRPO alone the envelope did survive (17/24 strict, 15/24
        # false = base's behaviour) but no voice arrived, because GRPO is not
        # what installs voice. Hence this hook: SFT and DPO now train the graft
        # too, which is the pipeline that actually produced v6's voice.
        from dus_graft import apply_dus, gate_values

        _srcs = [int(x) for x in os.environ["TWIN_DUS_SOURCES"].split(",") if x.strip()]
        model, dus_info = apply_dus(
            base_model, _srcs,
            rank=int(os.environ.get("TWIN_DUS_LORA_R", "16")),
            alpha=int(os.environ.get("TWIN_DUS_LORA_ALPHA", "32")),
            target_modules=_lora_target_modules(),
            gate_init=float(os.environ.get("TWIN_DUS_GATE_INIT", "0.0")),
            placement=os.environ.get("TWIN_DUS_PLACEMENT", "after_source"),
            tie_weights=_env_bool("TWIN_DUS_TIE_WEIGHTS", False),
            gate_trainable=_env_bool("TWIN_DUS_GATE_TRAINABLE", True),
            gate_mode=os.environ.get("TWIN_DUS_GATE_MODE", "scalar"),
            train_grafts=_dus_train_grafts(),
            train_base_layers=_dus_train_base_layers(),
        )
        dus_info["gates_at_init"] = gate_values(model)
        print(f"[local_pipeline] SFT/DPO train the DUS GRAFT ONLY "
              f"(base frozen, {dus_info['num_hidden_layers']} layers)", flush=True)
    else:
        from peft import get_peft_model

        model = get_peft_model(base_model, _lora_config())

    return model, style_resumed_from, warm_started_from, dus_info


# Generic fallback system line for the multi-turn SFT stage when the store has no
# well-formed 4-turn row to copy the served system prompt from. Deliberately
# generic: no secrets, no developer PII.
_DEFAULT_MT_SYSTEM = (
    "You are the AI twin of a software developer. Answer as the developer would, "
    "in their own voice, grounded in the conversation so far."
)


def _multiturn_enabled() -> bool:
    """True when the parallel multi-turn SFT recipe is selected
    (TWIN_SFT_MULTITURN truthy, or TWIN_TRAIN_RECIPE=multiturn). Unset => the
    default 4-turn SFT->DPO->RL path, byte-identical to before."""
    return _env_bool("TWIN_SFT_MULTITURN", False) or (
        os.environ.get("TWIN_TRAIN_RECIPE", "").strip().lower() == "multiturn")


def _thread_session_id(thread: list) -> str:
    """The session_id carried by a reconstructed thread's exchanges ('' when none)."""
    return next((e.get("session_id") for e in thread if e.get("session_id")), "")


def _filter_threads_by_session(threads: list, session_filter) -> list:
    """Keep only threads whose session_id is in `session_filter`."""
    wanted = set(session_filter)
    return [t for t in threads if _thread_session_id(t) in wanted]


def _drop_pruned_correction_events(events, skipped_row_ids):
    """Drop `correction_given` raw events whose payload row_id was manually pruned
    (/prune-rs sets skipped=True on the training row only; raw events are
    append-only). reconstruct_threads discards any exchange left without a
    correction, so a pruned turn stops training via the multi-turn recipe.
    Everything else passes through untouched. Never raises: on any error the
    events are returned unchanged."""
    if not skipped_row_ids:
        return events
    try:
        out = []
        for e in events:
            if isinstance(e, dict) and e.get("event_kind") == "correction_given":
                p = e.get("payload")
                if isinstance(p, dict):
                    rid = p.get("row_id")
                    try:
                        if rid in skipped_row_ids:
                            continue
                    except TypeError:
                        pass  # unhashable row_id -> not a match
            out.append(e)
        return out
    except Exception:
        return events


def _skipped_row_ids(store, dev_id: str) -> set:
    """row_ids of training rows marked skipped=True (manual prune). Empty set on
    ANY failure so a prune lookup can never crash a training run."""
    try:
        return {r["row_id"] for r in store.list_training_rows(dev_id)
                if isinstance(r, dict) and r.get("skipped") is True and r.get("row_id")}
    except Exception:
        return set()


def _untrained_multiturn_sessions(dev_id: str) -> list[str]:
    """Session_ids of multi-turn threads (>= TWIN_MT_MIN_TURNS exchanges, with a
    session_id) that are NOT yet in the KV trained-set. Order-stable, de-duped."""
    from storage.provider import get_store
    try:
        from training.multiturn import reconstruct_threads
    except ImportError:
        from multiturn import reconstruct_threads
    store = get_store()
    try:
        events = store.list_raw_events(dev_id)
        events = _drop_pruned_correction_events(events, _skipped_row_ids(store, dev_id))
    except Exception:
        return []
    min_turns = max(1, _env_int("TWIN_MT_MIN_TURNS", 2))
    threads = reconstruct_threads(events)
    trained = set((store.get_kv(dev_id) or {}).get("multiturn_trained_sessions", []))
    out, seen = [], set()
    for th in threads:
        if len(th) < min_turns:
            continue
        sid = _thread_session_id(th)
        if sid and sid not in trained and sid not in seen:
            out.append(sid)
            seen.add(sid)
    return out


def _mark_multiturn_trained(dev_id: str, session_ids: list[str]) -> None:
    """Merge `session_ids` into the KV `multiturn_trained_sessions` list (no dups)."""
    from storage.provider import get_store
    store = get_store()
    prev = list((store.get_kv(dev_id) or {}).get("multiturn_trained_sessions", []))
    merged = prev + [s for s in dict.fromkeys(session_ids) if s and s not in prev]
    store.set_kv(dev_id, {"multiturn_trained_sessions": merged})


def _multiturn_warm_start_source(dev_id: str, config: dict) -> "str | None":
    """Adapter the multi-turn pre-stage CONTINUES from (continual learning): the
    router-supplied config warm_start_path if present, else the dev's live active
    adapter (store.get_active_adapter). NOT gated on TWIN_WARM_START — the twin is
    continual by design. None only when no adapter exists yet (first-ever train),
    where the pre-stage trains a fresh canonical r8/[8-19] LoRA."""
    cand = config.get("warm_start_path")
    if not cand:
        try:
            from storage.provider import get_store
            cand = get_store().get_active_adapter(dev_id)
        except Exception:
            cand = None
    return cand if (cand and isinstance(cand, str) and os.path.isdir(cand)) else None


def _adapter_geometry(adapter_dir: str) -> "tuple[int | None, list | None]":
    """(r, layers_to_transform) read from a PEFT adapter_config.json; (None, None) on any failure."""
    try:
        with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg.get("r"), cfg.get("layers_to_transform")
    except Exception:
        return None, None


def _multiturn_sft_stage(dev_id: str, output_dir: str, version: int, *,
                         device: str | None = None, adapter_out: str | None = None,
                         session_filter: list | None = None,
                         warm_start_path: str | None = None) -> dict:
    """PARALLEL multi-turn SFT recipe (quick 261118-x87), reached only via
    TWIN_SFT_MULTITURN=1 / TWIN_TRAIN_RECIPE=multiturn from `run()`.

    Reads the developer's raw events through the store (so it runs on the J2
    CUDA box as well as locally on MPS), reconstructs session-clustered
    multi-turn threads, tokenizes each to input_ids + an ASSISTANT-ONLY label
    mask (the developer's corrections are the targets; system/user tokens are
    -100), and trains a fresh LoRA with a plain transformers Trainer: packing is
    inherently off (one thread per example) and DataCollatorForSeq2Seq pads
    labels with -100 so the mask is honored. Writes the adapter to
    <output_dir>/v<version> and does NOT activate serving.

    Knobs: TWIN_MT_MAX_LEN (1500), TWIN_MT_MIN_TURNS (2), TWIN_MT_GAP_MIN (10),
    plus the usual TWIN_SFT_EPOCHS/LR/GRAD_ACCUM/MAX_STEPS/SEED and TWIN_LORA_*.
    Returns {"stage":"multiturn","trained":False,"reason":...} (no error) when
    no thread qualifies.
    """
    try:
        from training.multiturn import (
            build_multiturn_messages, reconstruct_threads, tokenize_multiturn_example)
    except ImportError:
        from multiturn import (
            build_multiturn_messages, reconstruct_threads, tokenize_multiturn_example)
    from dataset_builder import is_wellformed_row
    from storage.provider import get_store

    store = get_store()
    events = store.list_raw_events(dev_id)
    _n_before = len(events)
    events = _drop_pruned_correction_events(events, _skipped_row_ids(store, dev_id))
    _n_dropped = _n_before - len(events)
    if _n_dropped > 0:
        print(f"[multiturn] dropped {_n_dropped} pruned correction events (manual /prune-rs)",
              flush=True)
    threads = reconstruct_threads(events)
    min_turns = max(1, _env_int("TWIN_MT_MIN_TURNS", 2))
    max_len = _env_int("TWIN_MT_MAX_LEN", 1500)
    kept = [t for t in threads if len(t) >= min_turns]
    if session_filter is not None:
        kept = _filter_threads_by_session(kept, session_filter)
        if not kept:
            return {"stage": "multiturn", "trained": False,
                    "reason": "no filtered threads", "n_examples": 0}
    print(f"[multiturn] raw_events={len(events)} sessions={len(threads)} "
          f"kept(>= {min_turns} exchanges)={len(kept)} max_len={max_len}", flush=True)
    if not kept:
        return {"stage": "multiturn", "trained": False, "reason": "no multi-turn threads",
                "n_threads": 0, "n_examples": 0}

    # Same served system text the 4-turn rows carry: latest well-formed row's
    # messages[0]; generic fallback when there is none.
    system_text = _DEFAULT_MT_SYSTEM
    for row in reversed(store.list_training_rows(dev_id)):
        if is_wellformed_row(row) and isinstance(row["messages"][0].get("content"), str) \
                and row["messages"][0]["content"].strip():
            system_text = row["messages"][0]["content"]
            break

    from transformers import (
        AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)
    from peft import get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = []
    for thread in kept:
        msgs = build_multiturn_messages(thread, system_text)
        ex = tokenize_multiturn_example(msgs, tokenizer, max_len, min_turns=1)
        if ex is not None:
            examples.append(ex)
    print(f"[multiturn] tokenized {len(examples)}/{len(kept)} threads", flush=True)
    if not examples:
        return {"stage": "multiturn", "trained": False,
                "reason": "no multi-turn threads fit the token budget",
                "n_threads": len(kept), "n_examples": 0}

    # assert-the-mechanism-ran: report supervised vs total tokens and show the
    # decoded supervised span of the first example.
    _sup = sum(1 for lab in examples[0]["labels"] if lab != -100)
    print(f"[multiturn] example0: {len(examples[0]['input_ids'])} tokens, {_sup} supervised "
          f"(assistant-only); supervised text="
          f"{tokenizer.decode([t for t, lab in zip(examples[0]['input_ids'], examples[0]['labels']) if lab != -100])[:160]!r}",
          flush=True)

    from datasets import Dataset

    dataset = Dataset.from_list(
        [{"input_ids": e["input_ids"], "attention_mask": [1] * len(e["input_ids"]),
          "labels": e["labels"]} for e in examples])

    seed = _env_int("TWIN_SFT_SEED", 42)
    set_seed(seed)
    device = device or _resolve_device()
    bf16_flag = _bf16_flag_accepted()

    base_model = _load_base_model(device)
    if warm_start_path and os.path.isdir(warm_start_path):
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, warm_start_path, is_trainable=True)
        print(f"[multiturn] WARM START from {warm_start_path}", flush=True)
        _g_r, _g_layers = _adapter_geometry(warm_start_path)
        print(f"[multiturn] LoRA geometry (continued from accumulated adapter): "
              f"r={_g_r} layers={_g_layers}", flush=True)
        if _g_r is not None and (_g_r != LORA_RANK or (
                _g_layers is not None and set(_g_layers) != set(DEFAULT_LORA_LAYERS))):
            print(f"[multiturn] WARN: continued adapter geometry r={_g_r}/layers differs from "
                  f"canonical r{LORA_RANK}/[8-19]; continual training keeps the adapter's own "
                  f"geometry (expected if a custom recipe is in use).", flush=True)
    else:
        model = get_peft_model(base_model, _lora_config())
        _fresh_layers = _lora_layers()
        print(f"[multiturn] LoRA geometry (fresh): r={_env_int('TWIN_LORA_RANK', LORA_RANK)} "
              f"layers={_fresh_layers if _fresh_layers is not None else 'all'}", flush=True)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()  # needed for grad checkpointing through a frozen base

    adapter_path = adapter_out or (
        output_dir if os.path.basename(output_dir.rstrip("/")) == f"v{version}"
        else os.path.join(output_dir, f"v{version}"))
    os.makedirs(adapter_path, exist_ok=True)
    args_kwargs: dict[str, Any] = dict(
        output_dir=os.path.join(output_dir, "_multiturn_trainer_scratch"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=_env_int("TWIN_SFT_GRAD_ACCUM", 4),
        save_strategy="no",
        eval_strategy="no",
        logging_steps=5,
        learning_rate=_env_float("TWIN_SFT_LR", SFT_DEFAULT_LR),
        max_grad_norm=1.0,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        report_to="none",
        push_to_hub=False,
        num_train_epochs=_env_int("TWIN_SFT_EPOCHS", SFT_DEFAULT_EPOCHS),
        max_steps=_env_int("TWIN_SFT_MAX_STEPS", -1),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()},
        remove_unused_columns=False,  # keep the explicit assistant-only `labels`
        seed=seed,
    )
    if bf16_flag:
        args_kwargs["bf16"] = True
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**args_kwargs),
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=None, label_pad_token_id=-100,
                                             padding=True),
    )
    train_result = trainer.train()
    sft_loss = (float(train_result.training_loss)
                if getattr(train_result, "training_loss", None) is not None else None)
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"[multiturn] adapter saved: {adapter_path} (serving NOT activated)", flush=True)
    return {
        "stage": "multiturn",
        "trained": True,
        "n_threads": len(kept),
        "n_examples": len(examples),
        "sft_loss": sft_loss,
        "adapter_path": adapter_path,
    }


def _sft_dpo_stage(dev_id: str, output_dir: str, version: int, train_rows: list,
                   heldout_rows: list, style_rows: list | None = None,
                   warm_start_path: str | None = None,
                   style_adapter_path: str | None = None,
                   style_adapter_save_dir: str | None = None) -> dict:
    """SFT (Behavioral Cloning) -> DPO (preference alignment) stages, isolated
    so they run in their OWN process and fully EXIT before the RL subprocess
    starts (this is what releases the ~10GB of accelerate/optimizer residual
    that SFT+DPO leave behind -- process exit is the only reliable release of
    that memory). Loads the base model, LoRA-wraps it, trains SFT then DPO in
    sequence on the SAME model object (no reload between stages -- the DPO
    reference log-probs come from disabling the LoRA adapter on this same
    PeftModel), and checkpoints both stages to disk. Invoked out-of-process by
    _spawn_sft_dpo_subprocess via `python -m training.sft_dpo_worker`.

    Unlike `_ppo_stage`/`_grpo_stage`, this stage does NOT catch exceptions:
    there is no adapter below DPO, so a failure here must propagate (surfacing
    as a non-zero worker exit) rather than silently falling back.

    dev_id and version are accepted for symmetry with the RL stage / worker
    config even though this body does not branch on them.
    """
    from transformers import AutoTokenizer, set_seed
    from peft import get_peft_model
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    from dataset_builder import build_dpo_dataset, build_sft_dataset

    # TWIN_SFT_SEED, default 42 -- the historical value, so every prior run is
    # unchanged. It has to be VARIABLE to replicate: `set_seed` runs BEFORE
    # get_peft_model/apply_dus here, so the LoRA init is pinned by it, and a
    # re-run at the same seed reproduces the same init and measures nothing.
    # (The GRPO tool-call path is the opposite problem -- it never seeds at all;
    # see lora-init-is-unseeded. Same lesson, opposite failure.)
    _sft_seed = _env_int("TWIN_SFT_SEED", 42)
    set_seed(_sft_seed)
    print(f"[local_pipeline] SFT seed={_sft_seed} (TWIN_SFT_SEED), set BEFORE "
          f"the adapter is built so it pins the LoRA init", flush=True)

    os.makedirs(output_dir, exist_ok=True)

    device = _resolve_device()
    bf16_flag = _bf16_flag_accepted()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Stage 0: STYLE PRE-TRAINING (plain next-token on the developer's own
    # sentences) — runs BEFORE the task SFT on this same freshly-LoRA'd model, so
    # the twin absorbs the developer's voice first and SFT then shapes behavior on
    # top. No-op (byte-identical to the previous behavior) when there are no style
    # rows or TWIN_SKIP_STYLE is set.
    base_model = _load_base_model(device)
    model, style_resumed_from, warm_started_from, dus_info = _build_or_resume_model(
        base_model, style_adapter_path, warm_start_path
    )

    style_metrics = _style_pretrain_stage(
        model, tokenizer, style_rows or [], output_dir, bf16_flag, version
    )

    # Persist the accumulated style adapter NOW — before SFT/DPO touch the
    # weights — so the snapshot contains style ONLY. This is precisely what keeps
    # task drift from compounding across runs while style still accumulates.
    style_snapshot_saved = None
    if style_adapter_save_dir and style_metrics.get("style_rows_n"):
        try:
            os.makedirs(style_adapter_save_dir, exist_ok=True)
            model.save_pretrained(style_adapter_save_dir)
            style_snapshot_saved = style_adapter_save_dir
            print(f"[local_pipeline] STYLE snapshot saved: {style_adapter_save_dir}")
        except Exception as exc:  # never fail the run over the snapshot
            print(f"[local_pipeline] style snapshot save failed: {type(exc).__name__}: {exc}")

    # --- Stage 1: SFT (Behavioral Cloning, TRN-03) --------------------------
    _anchor_kw = _sft_anchor_kwargs()
    # get_dev_display_name falls back to dev_id when no display name is configured;
    # {dev_name} then substitutes to dev_id -- never a guessed human name.
    _dev_name = get_dev_display_name(dev_id)
    _harddefer_kw = _sft_harddefer_kwargs(_dev_name)
    _emit_kw = _sft_emit_kwargs(_dev_name)
    _defer_kw = _sft_defer_kwargs(_dev_name)
    sft_dataset = build_sft_dataset(train_rows, **_anchor_kw, **_harddefer_kw, **_emit_kw,
                                    **_defer_kw)
    if _anchor_kw or _harddefer_kw or _emit_kw or _defer_kw:
        print(f"[sft-mix] SFT dataset: {len(sft_dataset)} rows "
              f"(corpus {len(train_rows)} + anchors/harddefer/emit/defer pools)", flush=True)

    if _emit_kw or _defer_kw:
        # emit8 render seam (quick 261114-h3e). TRL 1.8.0's SFTTrainer._prepare_dataset
        # honors a per-example formatter only for NON-conversational rows; conversational
        # rows are re-rendered from example["messages"] WITHOUT xml_tools, silently dropping the served tool
        # header. So pre-tokenize to an input_ids-only dataset (trl treats it as
        # is_processed and skips re-rendering): emit rows (render_with_tools) render
        # WITH the full served header under enable_thinking=False (matching serving);
        # every other row renders plain, byte-identical to today's conversational
        # tokenization. No eos is added on either path. Pre-truncated to the trainer's
        # max_length (1500, see sft_kwargs below).
        _sft_max_len = 1500
        _pretok_src = sft_dataset

        def _sft_row_ids(row):
            if row.get("render_with_tools"):
                ids = tokenizer.apply_chat_template(
                    row["messages"], tokenize=True, enable_thinking=False,
                    xml_tools=SERVED_TOOLS_SCHEMA)
            else:
                ids = tokenizer.apply_chat_template(row["messages"], tokenize=True)
            if hasattr(ids, "keys") and "input_ids" in ids:
                ids = ids["input_ids"]
            return {"input_ids": list(ids)[:_sft_max_len]}

        sft_dataset = _pretok_src.map(
            _sft_row_ids, remove_columns=list(_pretok_src.column_names))

        # assert-the-mechanism-ran: decode the first emit / non-emit rows' TRAINING
        # tokens. "user_memory_save" is a served-header-only tool name (the emit
        # assistant target is just the get_weather call), so its presence proves
        # the xml_tools header reached the tokens, not merely the target.
        _emit_i = next((i for i, r in enumerate(_pretok_src) if r.get("render_with_tools")), None)
        _plain_i = next((i for i, r in enumerate(_pretok_src) if not r.get("render_with_tools")), None)
        if _emit_i is None:
            raise RuntimeError("emit rows requested but no render_with_tools row in the SFT dataset")
        _emit_txt = tokenizer.decode(sft_dataset[_emit_i]["input_ids"])
        if "get_weather" not in _emit_txt or "user_memory_save" not in _emit_txt:
            raise RuntimeError(
                "train/serve skew: the served tool header is ABSENT from the emit "
                "rows' training tokens (get_weather/user_memory_save not found after "
                "pre-tokenization); refusing to train skewed emit exemplars. Set "
                "TWIN_SFT_EMIT_FRAC=0 to bypass.")
        if _plain_i is not None:
            _plain_txt = tokenizer.decode(sft_dataset[_plain_i]["input_ids"])
            if "user_memory_save" in _plain_txt:
                raise RuntimeError(
                    "non-emit SFT row unexpectedly carries the served tool header "
                    "after pre-tokenization; refusing to train.")
        print("[sft-emit] pre-tokenized SFT dataset to input_ids: emit rows carry the "
              f"{len(SERVED_TOOLS_SCHEMA)}-tool served header (guard passed), "
              f"{len(sft_dataset)} rows", flush=True)

    sft_kwargs: dict[str, Any] = dict(
        output_dir=os.path.join(output_dir, "_sft_trainer_scratch"),
        per_device_train_batch_size=1,
        # Effective optimizer-step count on a tiny corpus is throttled by
        # gradient accumulation and packing, so both are env-tunable. To hard-
        # fit a handful of corrections, run TWIN_SFT_GRAD_ACCUM=1 and
        # TWIN_SFT_PACKING=false (each example becomes its own step) alongside a
        # higher TWIN_SFT_EPOCHS/TWIN_SFT_LR/TWIN_LORA_RANK.
        gradient_accumulation_steps=_env_int("TWIN_SFT_GRAD_ACCUM", 4),
        save_strategy="no",
        eval_strategy="no",
        logging_steps=5,
        learning_rate=_env_float("TWIN_SFT_LR", SFT_DEFAULT_LR),
        max_grad_norm=1.0,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        report_to="none",
        push_to_hub=False,
        # SFT (Behavioral Cloning) epochs are env-tunable (TWIN_SFT_EPOCHS,
        # default 15 — ltc recipe, was 1): a small single-developer corpus needs several passes to
        # actually absorb the developer's corrections — for a recall-the-
        # developer's-reasoning twin, intentional over-fitting of the captured
        # feedback is desirable, not a bug.
        num_train_epochs=_env_int("TWIN_SFT_EPOCHS", SFT_DEFAULT_EPOCHS),
        # TWIN_SFT_MAX_STEPS overrides the epoch count when >= 0. A budget LADDER
        # has to be expressed in STEPS: epochs mean different amounts of gradient
        # depending on corpus size, so "60/180/540 epochs-worth" is not a budget
        # that can be compared across phases or corpora. -1 is HF's sentinel for
        # "use epochs", so the default changes nothing.
        max_steps=_env_int("TWIN_SFT_MAX_STEPS", -1),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()},
        packing=_env_bool("TWIN_SFT_PACKING", True),
        max_length=1500,
        seed=42,
    )
    if bf16_flag:
        sft_kwargs["bf16"] = True

    sft_args = SFTConfig(**sft_kwargs)
    sft_extra = {}
    if dus_info is not None:
        # Hand the Trainer an optimizer whose gate group can actually move;
        # passing None for the scheduler lets it build the usual one.
        sft_extra["optimizers"] = (
            _dus_optimizer(model, sft_args.learning_rate, sft_args.weight_decay), None)
    # TWIN_SFT_KL_REF / TWIN_SFT_KL_BETA: optional KL anchor of the VOICE rows to
    # a frozen reference adapter (see _make_kl_sft_trainer). Unset => unchanged.
    _kl_ref = os.environ.get("TWIN_SFT_KL_REF", "").strip()
    _kl_beta = _env_float("TWIN_SFT_KL_BETA", 0.0)
    kl_stats = None
    _trainer_cls = SFTTrainer
    if _kl_ref and _kl_beta > 0:
        if dus_info is not None:
            raise RuntimeError("TWIN_SFT_KL_REF is not supported together with DUS grafts")
        if not os.path.isdir(_kl_ref):
            raise FileNotFoundError(f"TWIN_SFT_KL_REF adapter not found: {_kl_ref}")
        model.load_adapter(_kl_ref, adapter_name="klref", is_trainable=False)
        model.set_adapter("default")          # policy stays the active, trainable adapter
        _ref_params = [p for n_, p in model.named_parameters() if ".klref." in n_]
        assert _ref_params, "klref adapter loaded but no klref parameters found"
        for p_ in _ref_params:
            p_.requires_grad_(False)
        _excl_tok = os.environ.get("TWIN_SFT_KL_EXCLUDE_TOKEN", "<tool_call>")
        _excl = tokenizer.convert_tokens_to_ids(_excl_tok)
        assert isinstance(_excl, int) and _excl != tokenizer.unk_token_id, \
            f"exclude token {_excl_tok!r} is not a single vocabulary token"
        kl_stats = {"ref": _kl_ref, "beta": _kl_beta, "exclude_token": _excl_tok,
                    "exclude_id": _excl, "calls": 0, "packed_batches": 0,
                    "kl_positions": 0, "excluded_tokens": 0, "kl_sum": 0.0, "kl_n": 0,
                    "kl_first": None, "kl_last": None,
                    "ref_checksum_before": float(sum(float(p_.detach().double().abs().sum())
                                                     for p_ in _ref_params))}
        _trainer_cls = _make_kl_sft_trainer(SFTTrainer, model, _kl_beta, _excl, kl_stats)
        print(f"[sft-kl] KL anchor ON: ref={_kl_ref} beta={_kl_beta} "
              f"exclude={_excl_tok}({_excl}) ref_params={len(_ref_params)}", flush=True)
    # TWIN_SFT_ROUTE: route voice-row gradients to "default" and rehearsal-row
    # gradients to a second, co-active "rehearsal" adapter (_make_routed_sft_trainer).
    route_stats = None
    if _env_bool("TWIN_SFT_ROUTE", False):
        if kl_stats is not None:
            raise RuntimeError("TWIN_SFT_ROUTE and TWIN_SFT_KL_REF are mutually exclusive")
        if dus_info is not None or not _env_bool("TWIN_SFT_ONLY", False):
            raise RuntimeError("TWIN_SFT_ROUTE supports plain-LoRA, SFT-only runs")
        model.add_adapter("rehearsal", _lora_config())
        model.base_model.set_adapter(["default", "rehearsal"])   # BOTH active in every forward
        _excl = tokenizer.convert_tokens_to_ids(os.environ.get("TWIN_SFT_KL_EXCLUDE_TOKEN", "<tool_call>"))
        assert isinstance(_excl, int) and _excl != tokenizer.unk_token_id
        route_stats = {"exclude_id": _excl, "steps": 0, "voice_positions": 0,
                       "rehearsal_positions": 0, "voice_ce_sum": 0.0, "rehearsal_ce_sum": 0.0}
        _trainer_cls = _make_routed_sft_trainer(SFTTrainer, model, _excl, route_stats)
        _nv = sum(p.numel() for n_, p in model.named_parameters() if ".default." in n_ and p.requires_grad)
        _nr = sum(p.numel() for n_, p in model.named_parameters() if ".rehearsal." in n_ and p.requires_grad)
        print(f"[sft-route] ROUTING ON: voice adapter {_nv} params, rehearsal adapter {_nr} params, "
              f"both active; exclude token id {_excl}", flush=True)
    sft_trainer = _trainer_cls(
        model=model,
        args=sft_args,
        train_dataset=sft_dataset,
        processing_class=tokenizer,
        **sft_extra,
    )
    sft_train_result = sft_trainer.train()
    if kl_stats is not None:
        _ref_after = [p_ for n_, p_ in model.named_parameters() if ".klref." in n_]
        kl_stats["ref_checksum_after"] = float(sum(float(p_.detach().double().abs().sum())
                                                   for p_ in _ref_after))
        kl_stats["kl_mean"] = kl_stats["kl_sum"] / max(1, kl_stats["kl_n"])
        model.set_adapter("default")
        model.delete_adapter("klref")          # save ONLY the policy adapter
        with open(os.path.join(output_dir, "sft_kl_stats.json"), "w") as _fh:
            json.dump(kl_stats, _fh, indent=2)
        print(f"[sft-kl] done: KL first {kl_stats['kl_first']} last {kl_stats['kl_last']} "
              f"mean {kl_stats['kl_mean']:.4f} over {kl_stats['kl_n']} micro-batches, "
              f"{kl_stats['kl_positions']} voice positions, {kl_stats['excluded_tokens']} "
              f"rehearsal tokens excluded; ref checksum {kl_stats['ref_checksum_before']:.6f} -> "
              f"{kl_stats['ref_checksum_after']:.6f}", flush=True)
    sft_loss = (
        float(sft_train_result.training_loss)
        if sft_train_result is not None and getattr(sft_train_result, "training_loss", None) is not None
        else None
    )

    sft_save_path = os.path.join(output_dir, "sft")
    if route_stats is not None:
        route_stats.update(_save_routed_adapters(model, tokenizer, sft_save_path,
                                                 os.path.join(output_dir, "sft_voice")))
        with open(os.path.join(output_dir, "sft_route_stats.json"), "w") as _fh:
            json.dump(route_stats, _fh, indent=2)
        print(f"[sft-route] saved combined rank-{route_stats['combined_rank']} adapter to "
              f"{sft_save_path} and the voice adapter alone to sft_voice/; "
              f"voice positions {route_stats['voice_positions']}, rehearsal positions "
              f"{route_stats['rehearsal_positions']}", flush=True)
    else:
        sft_trainer.save_model(sft_save_path)  # checkpoint #1 (RESEARCH §6)
    if dus_info is not None:
        from dus_graft import save_dus_state

        save_dus_state(model, sft_save_path, dus_info)

    if _env_bool("TWIN_SFT_ONLY", False):
        # A per-layer regime assigns DPO to its OWN phase and its OWN graft
        # layer. Letting DPO run here would train the SFT phase's layer on a
        # second objective -- the sft/ checkpoint would still be clean, but the
        # in-memory model handed to any later stage would not be, and the run
        # would cost a DPO pass nobody asked for.
        print("[local_pipeline] TWIN_SFT_ONLY: stopping after the SFT checkpoint "
              "(DPO skipped)", flush=True)
        return {
            "stage": "sft",
            "sft_save_path": sft_save_path,
            # The caller's checkpoint IS the SFT one here. Reporting it as
            # dpo_save_path would be a lie; leaving it absent breaks callers that
            # index it, so it is present and explicitly None.
            "dpo_save_path": None,
            "sft_loss": sft_loss,
            "sft_only": True,
            "heldout_n": len(heldout_rows),
            "warm_started_from": warm_started_from,
            # Carried over from main's 8256990 in the 260925-io9 merge: the
            # campaign branch's copy of this early return dropped all three of
            # the entries below. They are all computed above on this path too,
            # so an SFT-only run reported a style resume that HAD happened as
            # None and returned none of the style metrics -- silently, because
            # the consumer at the top of this module reads them with .get().
            # The non-SFT-only return has always reported them; this makes the
            # two paths agree.
            "style_resumed_from": style_resumed_from,
            "style_snapshot_saved": style_snapshot_saved,
            **style_metrics,
            "dus": dus_info,
        }

    # --- Stage 2: DPO (preference alignment, D-07) --------------------------
    # Corpus-derived {prompt, chosen, rejected} triples -- no self-sampling
    # (D-07 locked). `model` continues training in-place from the SFT stage
    # (no reload needed); the DPOTrainer computes the reference log-probs
    # by disabling the LoRA adapter on this same PeftModel (no ref_model=
    # kwarg needed -- RESEARCH §1).
    dpo_dataset = build_dpo_dataset(train_rows)

    _dpo_hp = _dpo_hparams()
    print(f"[local_pipeline] DPO hparams: {_dpo_hp}", flush=True)
    dpo_kwargs: dict[str, Any] = dict(
        output_dir=os.path.join(output_dir, "_dpo_trainer_scratch"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=5,
        learning_rate=_dpo_hp["learning_rate"],
        max_grad_norm=1.0,
        num_train_epochs=_dpo_hp["num_train_epochs"],
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()},
        max_length=1500,
        # Gentle DPO (deck recipe, quick 261031-rmz): beta 0.5 / lr 1e-5 / 1 epoch,
        # each env-tunable (TWIN_DPO_BETA / TWIN_DPO_LR / TWIN_DPO_EPOCHS). beta
        # was a hardcoded 0.1 (the legacy `config.get("dpo_beta", 0.1)` default,
        # which no caller ever set); 0.5 is MORE gentle -- a stronger anchor to
        # the reference, so less policy drift per step.
        beta=_dpo_hp["beta"],
        seed=42,
    )
    if bf16_flag:
        dpo_kwargs["bf16"] = True

    dpo_args = DPOConfig(**dpo_kwargs)
    dpo_extra = {}
    if dus_info is not None:
        dpo_extra["optimizers"] = (
            _dus_optimizer(model, dpo_args.learning_rate, dpo_args.weight_decay), None)
    dpo_trainer = _dpo_trainer_for_warm_start(
        model, dpo_args, dpo_dataset, tokenizer, dpo_extra,
        warm_started_from, style_resumed_from,
        four_bit=bool(getattr(model, "is_loaded_in_4bit", False)),
    )
    dpo_train_result = dpo_trainer.train()
    dpo_loss = (
        float(dpo_train_result.training_loss)
        if dpo_train_result is not None and getattr(dpo_train_result, "training_loss", None) is not None
        else None
    )

    dpo_save_path = os.path.join(output_dir, "dpo")
    dpo_trainer.save_model(dpo_save_path)  # checkpoint #2 -- the BC/DPO fallback adapter (RESEARCH §6)
    # The gates live OUTSIDE the LoRA, so save_model does not write them.
    # Without this the checkpoint reloads as the FROZEN BASE -- it would
    # evaluate as "training did nothing" rather than as a bug.
    if dus_info is not None:
        from dus_graft import gate_values, save_dus_state

        dus_info["gates_final"] = gate_values(model)
        save_dus_state(model, dpo_save_path, dus_info)
        print(f"[local_pipeline] DUS gates {dus_info['gates_at_init']} -> "
              f"{dus_info['gates_final']}", flush=True)

    return {
        "stage": "dpo",
        "dpo_save_path": dpo_save_path,
        "sft_loss": sft_loss,
        "dpo_loss": dpo_loss,
        "heldout_n": len(heldout_rows),
        "warm_started_from": warm_started_from,
        "style_resumed_from": style_resumed_from,
        "style_snapshot_saved": style_snapshot_saved,
        **style_metrics,
    }


def _ppo_stage(dpo_save_path: str, output_dir: str, version: int, train_rows: list) -> dict:
    """PPO (RLPF) stage, isolated so it runs in its OWN process with a clean GPU.

    Loads the DPO-checkpoint adapter with a value head and runs the PPO loop;
    returns {"stage","adapter_path","ppo_metrics"}. On any failure returns
    stage="dpo" so the caller keeps the DPO checkpoint. Invoked out-of-process by
    _spawn_ppo_subprocess via `python -m training.ppo_worker` — running it inline
    after SFT/DPO OOMs, because those stages' unreclaimable in-process residual
    leaves no contiguous VRAM for PPO even though PPO's own footprint is ~3GB.
    """
    import torch
    from transformers import AutoTokenizer

    device = _resolve_device()
    bf16_flag = _bf16_flag_accepted()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    result = {"stage": "dpo", "adapter_path": dpo_save_path, "ppo_metrics": {}}
    try:
        from trl_0_11_4.trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
        from trl_0_11_4.trl.core import LengthSampler
        from dataset_builder import build_ppo_dataset
        from reward import SimilarityReward
        from reward_validate import block_if_invalid

        # Keep the reward model off the GPU during CUDA PPO (small; CPU is fast).
        reward = SimilarityReward(device="cpu" if device == "cuda" else None)
        reward_validation = block_if_invalid(reward, train_rows)

        # Value-head model load, following the working reference PPO script
        # (training_smollm_3b_cuda_..._rlpf_only.py): on CUDA/QLoRA load the
        # 4-bit base with `device_map="auto"` + bf16 so accelerate places it
        # (bitsandbytes forbids a later .to()); "auto" also lets accelerate
        # offload rather than hard-OOM if the GPU is tight. Off CUDA, keep the
        # explicit half-precision placement (never from_pretrained's fp32 default).
        _bnb = _bnb_4bit_config()
        if _bnb is not None:
            ppo_model = AutoModelForCausalLMWithValueHead.from_pretrained(
                dpo_save_path,
                is_trainable=True,
                quantization_config=_bnb,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        else:
            # MPS follows bf16_flag with eager attention: bf16+eager is now
            # live-verified crash-free AND byte-identical to fp32 greedy on MPS
            # (only bf16+SDPA stays unsafe, which is why eager remains wired);
            # fp16 is used only when bf16_flag is False. CPU/CUDA unchanged.
            _ppo_dtype = torch.bfloat16 if bf16_flag else torch.float16
            ppo_model = AutoModelForCausalLMWithValueHead.from_pretrained(
                dpo_save_path,
                is_trainable=True,
                torch_dtype=_ppo_dtype,
                attn_implementation=attn_impl_for_device(device),
            )
            ppo_model = ppo_model.to(device)

        # Value-head WARM-START (TWIN_PPO_WARMSTART_VALUE_HEAD, default off): the
        # v_head is otherwise randomly re-initialized every PPO run (the DPO
        # checkpoint has no v_head), so the critic starts useless and the
        # advantage baseline is noise until it (barely) trains on the tiny corpus.
        # When enabled, load the previously-trained v_head so the baseline is
        # meaningful (correlated with returns) from step 0. Persisted at a stable
        # per-dev path so it survives across versions. load_state_dict copies
        # in-place, preserving the head's device placement.
        _vhead_warmstart = _env_bool("TWIN_PPO_WARMSTART_VALUE_HEAD", False)
        _vhead_path = os.path.join(output_dir, "value_head_latest.pt")
        if _vhead_warmstart and os.path.exists(_vhead_path):
            try:
                ppo_model.v_head.load_state_dict(torch.load(_vhead_path, map_location="cpu"))
                print(f"[local_pipeline] PPO value head WARM-STARTED from {_vhead_path}")
            except Exception as _vh_err:  # non-fatal: fall back to random init
                print(f"[local_pipeline] value-head warm-start failed ({_vh_err!r}); using random init")
        elif _vhead_warmstart:
            print(f"[local_pipeline] value-head warm-start on, but no saved head at {_vhead_path}; random init (first run)")

        # Gradient-checkpoint the PPO policy: recompute activations in the
        # backward pass instead of storing them. The PPO step's stored
        # activations are what push a 3B policy just over a 24GB GPU (the
        # reference PPO script ran on a larger card); checkpointing brings the
        # step's peak down by several GB so it fits (and fits even alongside a
        # resident serving model). enable_input_require_grads() lets grads flow
        # through the frozen 4-bit base into the LoRA params under checkpointing.
        if _resolve_device() == "cuda" and _env_bool("TWIN_PPO_GRAD_CKPT", True):
            try:
                ppo_model.pretrained_model.enable_input_require_grads()
                ppo_model.pretrained_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()}
                )
            except Exception as _gc_err:  # non-fatal: fall back to no checkpointing
                print(f"[local_pipeline] PPO gradient checkpointing not enabled: {_gc_err}")

        # PPO step activations scale with batch size and dominate memory (a full
        # 3B forward+backward, not checkpointed) — this, not the 4-bit weights,
        # is the OOM driver on a shared GPU. Env-tunable so a memory-constrained
        # box can drop it (TWIN_PPO_BATCH_SIZE=1 fits comfortably alongside a
        # resident serving model); default 4 preserves the original behavior.
        batch_size = min(len(train_rows), _env_int("TWIN_PPO_BATCH_SIZE", 4))
        # mini_batch_size drives PEAK VRAM (samples share one forward/backward),
        # UNLIKE batch_size (rollouts processed sequentially). Env-tunable, default
        # 1 preserves original behavior. Clamp to batch_size: TRL requires
        # mini_batch_size <= batch_size AND batch_size % mini_batch_size == 0, so
        # when raising this knob the caller must keep batch_size an integer
        # multiple of it (e.g. batch_size=2 with mini_batch_size=2).
        mini_batch_size = min(_env_int("TWIN_PPO_MINI_BATCH_SIZE", 1), batch_size)
        ppo_config = PPOConfig(
            model_name=BASE_MODEL_NAME,
            learning_rate=_env_float("TWIN_PPO_LEARNING_RATE", 1e-6),
            batch_size=batch_size,
            mini_batch_size=mini_batch_size,
            is_peft_model=True,
            gradient_accumulation_steps=1,
            init_kl_coef=0.2,
            adap_kl_ctrl=True,
            target=6.0,
            log_with=None,
        )
        ppo_trainer = PPOTrainer(config=ppo_config, model=ppo_model, ref_model=None, tokenizer=tokenizer)

        # Derive the working device from the trainer's accelerator (as the
        # reference script does) rather than a hardcoded string, so query /
        # response / reward tensors land on the same device the device_map="auto"
        # model actually sits on.
        ppo_device = ppo_trainer.accelerator.device
        if ppo_trainer.accelerator.num_processes == 1:
            ppo_device = torch.device(
                "cuda:0"
                if torch.cuda.is_available()
                else "mps"
                if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
                else "cpu"
            )

        ppo_rows = list(build_ppo_dataset(train_rows))
        # Cap the PPO query length: the step computes logits of shape
        # (seq_len x vocab), and SmolLM3's vocab is ~128k, so a long
        # full-context query makes that tensor (which the final projection does
        # NOT gradient-checkpoint) blow past the GPU. Keep the most-recent
        # _max_q tokens — enough prompt for the RLPF rollout at a bounded cost.
        _max_q = _env_int("TWIN_PPO_MAX_QUERY_TOKENS", 256)
        query_tensors = []
        labels = []
        for item in ppo_rows:
            tokens = tokenizer.apply_chat_template(
                item["query"],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            )[0]
            if tokens.shape[0] > _max_q:
                tokens = tokens[-_max_q:]
            query_tensors.append(tokens.to(ppo_device))
            labels.append(item["label"])

        num_rows = len(query_tensors)
        gmin, gmax = _gen_length_bounds()
        length_sampler = LengthSampler(gmin, gmax)
        if (gmin, gmax) != (_PPO_GENERATION_MIN_LENGTH, _PPO_GENERATION_MAX_LENGTH):
            print(
                f"[local_pipeline] generation length bounds: min={gmin} max={gmax} "
                f"(TWIN_PPO_GEN_*_LENGTH)",
                flush=True,
            )
        generation_kwargs = {
            "min_length": -1,
            "top_k": 0.0,
            "top_p": 1.0,
            "do_sample": True,
            "pad_token_id": tokenizer.pad_token_id,
        }

        max_steps = _env_int("TWIN_PPO_MAX_STEPS", _DEFAULT_PPO_MAX_STEPS)
        reward_threshold = _env_float("TWIN_PPO_REWARD_THRESHOLD", _DEFAULT_PPO_REWARD_THRESHOLD)

        kl_series: list[float] = []
        reward_series: list[float] = []

        for step in range(max_steps):
            batch_indices = [(step * batch_size + j) % num_rows for j in range(batch_size)]
            query_batch = [query_tensors[i] for i in batch_indices]
            label_batch = [labels[i] for i in batch_indices]

            response_tensors = []
            for query in query_batch:
                gen_len = length_sampler()
                response = ppo_trainer.generate(
                    query, return_prompt=False, max_new_tokens=gen_len, **generation_kwargs
                )
                response_tensors.append(response.squeeze())

            response_texts = [tokenizer.decode(r, skip_special_tokens=True) for r in response_tensors]
            scores = [
                torch.tensor(reward.score(text, label)).to(ppo_device)
                for text, label in zip(response_texts, label_batch)
            ]

            stats = ppo_trainer.step(query_batch, response_tensors, scores)
            ppo_trainer.log_stats(stats, {"query": query_batch, "response": response_tensors}, scores)

            kl_value = stats.get("objective/kl")
            kl_series.append(float(kl_value) if kl_value is not None else None)
            mean_reward = float(sum(s.item() for s in scores) / len(scores))
            reward_series.append(mean_reward)

            if mean_reward >= reward_threshold:
                break

        ppo_save_path = os.path.join(output_dir, f"v{version}")
        os.makedirs(ppo_save_path, exist_ok=True)  # trl's value-head save_pretrained won't create it
        ppo_trainer.model.save_pretrained(ppo_save_path)

        # Persist the TRAINED value head so the NEXT run can warm-start from it
        # (only when the knob is on). Saved separately because save_pretrained on
        # the PEFT adapter does not carry the v_head weights.
        if _vhead_warmstart:
            try:
                torch.save(ppo_model.v_head.state_dict(), _vhead_path)
                print(f"[local_pipeline] PPO value head saved to {_vhead_path}")
            except Exception as _vh_err:  # non-fatal: warm-start is best-effort
                print(f"[local_pipeline] value-head save failed: {_vh_err!r}")

        result = {
            "stage": "ppo",
            "adapter_path": ppo_save_path,
            "ppo_metrics": {
                "kl_series": kl_series,
                "mean_reward": reward_series[-1] if reward_series else None,
                "reward_validation": reward_validation,
            },
        }
    except Exception as exc:  # noqa: BLE001 - PPO is experimental; keep the DPO checkpoint
        tb = traceback.format_exc()
        result["ppo_metrics"] = {
            "ppo_error": f"{type(exc).__name__}: {exc}",
            "ppo_traceback": tb,
        }
        print(f"[local_pipeline] PPO stage failed, keeping the DPO checkpoint: {exc!r}")
        print(f"[local_pipeline] PPO stage traceback:\n{tb}", flush=True)

    return result


# k3 KL estimator (Schulman; the form GRPO/DeepSeekMath specifies).
# Clamp bound for the log-ratio before exponentiating. `logp` here is a
# SEQUENCE-summed log-prob, not per-token, so r is a sum over ~100 positions and
# exp(r) would overflow unclamped. 10 keeps exp(r) at ~2.2e4 -- large enough to
# dominate the policy-gradient term and shove the policy back, small enough to
# stay finite in fp32. Overridable, and clamp events are counted so a run that
# spends its time pinned at the bound is visible rather than silent.
_KL_K3_CLAMP = _env_float("TWIN_GRPO_KL_CLAMP", 10.0)


def _kl_k3(logp_policy, logp_ref):
    """Non-negative, low-variance KL estimator with a real gradient.

    With r = logp_ref - logp_policy:  k3 = exp(r) - r - 1.

    Replaces the k1 form `logp_policy - logp_ref` used until quick task
    260902-sjs. k1 is unbiased for KL but unbounded below -- it was logged
    negative on 22-29 of 60 steps across three runs (mean -0.53 on grz1024) --
    and, decisively, its gradient w.r.t. theta is `grad log p_theta`, whose
    expectation under the sampling policy is ZERO. So the k1 term applied NO KL
    constraint while injecting zero-mean noise into every update.

    k3 is >= 0 for all r (equality iff r == 0), has E_p[k3] = KL(p||q), and has
    d k3 / d logp = 1 - exp(r) -- a restoring force toward the reference in both
    directions, which k1 (constant derivative 1) does not have.
    """
    import torch  # module-wide convention: torch is imported lazily per function

    r = torch.clamp(logp_ref - logp_policy, min=-_KL_K3_CLAMP, max=_KL_K3_CLAMP)
    return torch.exp(r) - r - 1.0


def _step_is_dead(adv) -> bool:
    """True when a step contributes no gradient.

    A step is dead if its ADVANTAGE is uniformly zero, not if its rewards
    happened to be equal. Under group normalisation those coincide, so every
    run banked before quick task 260903-jgb is unaffected. Under
    TWIN_GRPO_ADV_BASELINE=batch they diverge: a group whose rollouts all score
    -1.0 has zero reward spread but a real negative advantage against the
    rolling window, and it trains. Counting it dead reported the batchadv arm as
    25/60 against a 10/60 baseline -- the metric being blind to exactly the
    change the arm was testing.
    """
    if adv is None or adv.numel() == 0:
        return True
    return bool(adv.abs().max().item() <= 1e-9)


class LrEpsilon:
    """Epsilon-greedy learning rate: with probability eps, take ONE step at
    `spike` x the base lr, otherwise the base lr.

    The idea is exploration -- an occasional large step to leave a basin 60
    small steps cannot. Two things about THIS setup make it a real gamble
    rather than a free option, and both are measured, so state them:

      * Outcome tracks TOTAL UPDATE MAGNITUDE more than any structural knob.
        At window 4-7 strict went 8 -> 16 -> 23 as ||B|| grew 0.089 -> 0.19 ->
        0.68. A spike is that lever pulled at random.
      * lr 1e-4 is the noisiest regime measured, sigma(no_tool) 6.81 vs 1.89 at
        3e-5. A 10x spike off 3e-5 lands there.

    So a spike can be unrecoverable within a 60-step budget: there is no
    accept/reject here, and GRPO will not undo a bad step for free. `eps=0`
    (the default) is byte-identical to the fixed-lr path.

    Deterministic by construction -- its own Random(seed), never the global RNG
    -- so a run is reproducible and two arms can be compared step for step.
    Every spike is RECORDED (`spikes`, `spike_steps`) because a knob that
    silently never fires would produce a plausible null, which is the failure
    mode this codebase keeps rediscovering.
    """

    def __init__(self, base_lr: float, eps: float = 0.0, spike: float = 10.0,
                 seed: int = 0, warmup: int = 0):
        if not 0.0 <= eps <= 1.0:
            raise ValueError(f"lr_epsilon must be in [0, 1], got {eps}")
        if spike <= 0.0:
            raise ValueError(f"lr_spike must be > 0, got {spike}")
        import random as _random

        self.base_lr = base_lr
        self.eps = eps
        self.spike = spike
        self.warmup = warmup          # never spike before this step
        self._rng = _random.Random(seed)
        self.spikes = 0
        self.spike_steps: list[int] = []

    def lr_for_step(self, step: int) -> float:
        """The lr for THIS step. Draws once per call, so callers must call it
        exactly once per optimizer step or the schedule is not what it says."""
        if self.eps <= 0.0 or step < self.warmup:
            return self.base_lr
        if self._rng.random() < self.eps:
            self.spikes += 1
            self.spike_steps.append(step)
            return self.base_lr * self.spike
        return self.base_lr

    def apply(self, optimizer, step: int) -> float:
        lr = self.lr_for_step(step)
        for group in optimizer.param_groups:
            # Preserve any per-group ratio (the DUS path runs gates at their own
            # lr); scale relative to that group's own base, not a global one.
            base = group.setdefault("_base_lr", group["lr"])
            group["lr"] = base * (lr / self.base_lr)
        return lr


def _grpo_advantage(r, mode: str = "group", history=None):
    """Critic-free advantage for one group of rollouts.

    `group` (default, and what every run before quick task 260903-jgb used)
    normalises within the prompt's own group: (r - mean) / (std + eps).

    That has a measured blind spot. A step whose G rollouts all score the same
    has std 0, so every advantage is 0 and the step contributes no gradient --
    and the worst case is exactly the case we care about: when the model calls a
    tool on EVERY rollout of a no-tool prompt it earns the maximum penalty and
    learns nothing from it. Dead-step fractions measured at window 0-35, lr
    1e-4: natural-only 44/60, --both-arms 22-24/60, stratified 10/60.

    `batch` normalises against a rolling window of recent rewards instead, so a
    uniformly-penalised group still gets a (negative) advantage. It falls back
    to `group` whenever the window is too short or has no spread, so the run
    stays well-defined at the start and cannot divide by a degenerate std.

    NOTE the scale-invariance this makes explicit: under `group`, multiplying
    every reward by k leaves the advantage unchanged, so the ABSOLUTE size of a
    reward ladder is inert -- only relative spacing between rungs matters.
    """
    import torch

    eps = 1e-8
    if mode == "group":
        return ((r - r.mean()) / (r.std(unbiased=False) + eps)).detach()
    if mode != "batch":
        raise ValueError(
            f"TWIN_GRPO_ADV_BASELINE must be 'group' or 'batch', got {mode!r}. "
            "Failing loudly: a silent fallback would report a plausible number "
            "for a different algorithm."
        )

    hist = list(history or [])
    if len(hist) < 8:
        return ((r - r.mean()) / (r.std(unbiased=False) + eps)).detach()
    h = torch.tensor(hist, dtype=r.dtype)
    h_std = float(h.std(unbiased=False))
    if h_std < 1e-6:
        return ((r - r.mean()) / (r.std(unbiased=False) + eps)).detach()
    return ((r - h.mean()) / (h_std + eps)).detach()


def _completion_logprob(logits, full_input, query_len, total_len):
    """Summed per-token log-prob of the completion span, computed over the
    completion positions ONLY.

    Predict-next shift: the logits at positions [query_len-1, total_len-1) score
    the target tokens at [query_len, total_len) -- position pos predicts token
    pos+1. We slice the logits on the position dim to exactly that span, then
    take the vocab-softmax on the small slice.

    Why the slice-before-softmax is exact: the softmax is over dim=-1 (vocab) and
    is independent per position, so restricting the position dim before the
    softmax leaves every scored value unchanged. Memory win: the full-sequence
    [1, T, V] softmax copy (~262 MiB at 1024 ctx on SmolLM3's ~128k vocab) is
    never allocated -- only the [1, comp_len, V] span is.

    Defensive shape branch: the caller now asks the forward to compute the LM
    head over only the last (comp_len+1) positions via logits_to_keep, so this
    helper is usually handed a REDUCED [1, comp_len+1, V] tensor covering
    positions [query_len-1 .. total_len-1]; dropping its final row lands on the
    prediction span [query_len-1 .. total_len-2]. But a deploy-box transformers
    that does NOT honor the kwarg would still return the FULL [1, total_len, V]
    tensor -- so we branch on logits.shape[1]: when it equals the sequence length
    we keep the original absolute slice, otherwise we take the reduced-window
    slice. Both branches must land on the same prediction positions and MUST
    return identical values for equivalent inputs; correctness never depends on
    the kwarg being honored (only the memory saving does).

    Tensor methods only (no torch import) so training.local_pipeline stays
    importable without the training stack. No .detach(): the policy path needs
    the grad graph attached.

    Args:
        logits: model output logits, shape [1, total_len, V] (kwarg ignored) or
            [1, comp_len+1, V] (kwarg honored; last comp_len+1 positions).
        full_input: token ids, shape [1, total_len] (query then completion).
        query_len: number of query (prompt) tokens.
        total_len: query_len + completion length.
    Returns:
        Scalar tensor: sum of completion-token log-probs (grad-attached).
    """
    comp_targets = full_input[:, query_len:total_len]
    seq_len = full_input.shape[1]
    if logits.shape[1] == seq_len:
        # Full tensor (kwarg not passed or ignored): absolute predict-next slice.
        comp_logits = logits[:, query_len - 1 : total_len - 1, :]
    else:
        # Reduced [1, comp_len+1, V] window [query_len-1 .. total_len-1]:
        # drop the final row to land on [query_len-1 .. total_len-2].
        comp_logits = logits[:, :-1, :]
    comp_logp = comp_logits.log_softmax(dim=-1)
    return comp_logp.gather(2, comp_targets.unsqueeze(-1)).squeeze(-1).sum()


def _grpo_ce_chunk() -> int:
    """Chunk size (in completion POSITIONS) for the CHUNKED cross-entropy
    path (quick-260724-do5).

    Default 0 means OFF: `_grpo_stage` runs the existing `logits_to_keep`
    forward plus `_completion_logprob` at all four forward sites, with zero
    behavioral change. A positive N caps how many completion positions the LM
    head is applied to at once (via `_chunked_completion_logprob`), bounding
    peak logits memory to [1, N, V] instead of [1, comp_len, V]. Reuses the
    existing `_env_int` helper (already does the try/except int-with-safe-
    fallback) rather than hand-rolling a second parser."""
    return _env_int("TWIN_GRPO_CE_CHUNK", _DEFAULT_GRPO_CE_CHUNK)


def _lm_head(model):
    """PEFT-aware unwrap to the frozen LM head.

    `lm_head` is deliberately excluded from `LORA_TARGET_MODULES` (see the
    module-level comment above it), so it carries no LoRA weights and is
    identical whether or not an adapter is enabled -- the module this returns
    is adapter-state-INDEPENDENT and may safely be applied outside a
    disable_adapter()/set_adapter() scope. Only the hidden-state forward that
    feeds it (`_hidden_states`) is adapter-sensitive."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.lm_head


def _hidden_states(model, full_input):
    """PEFT-aware forward that stops BEFORE the LM head, returning raw hidden
    states of shape [1, total_len, H] instead of logits.

    This deliberately BYPASSES the LM head in the forward, so no logits
    tensor of any size is produced by the forward itself -- the caller applies
    `_lm_head(model)` to at most a chunk of positions at a time via
    `_chunked_completion_logprob`.

    ADAPTER-SENSITIVE: the CALLER is responsible for adapter scope. For a KL
    reference, this function MUST be invoked inside the
    disable_adapter()/set_adapter("styleref") scope -- getting this wrong
    silently corrupts the KL term with no crash (see `_ref_hidden`)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model(full_input).last_hidden_state


def _chunk_lp(h_c, t_c, lm_head):
    """Apply the LM head to one small chunk of hidden states and gather the
    per-position target log-prob, returning a [1, C] tensor.

    This is the ONLY place a [1, C, V] logits tensor exists, and it is the
    function handed to `torch.utils.checkpoint.checkpoint` so that tensor is
    freed after the forward and recomputed in backward rather than retained.
    Tensor methods only -- no torch import needed here."""
    logp = lm_head(h_c).log_softmax(-1)
    return logp.gather(2, t_c.unsqueeze(-1)).squeeze(-1)


def _chunked_completion_logprob(hidden, lm_head, full_input, query_len, total_len, chunk):
    """Summed per-token completion log-prob, computed by applying `lm_head` to
    a sliding window of at most `chunk` completion POSITIONS at a time, so the
    [1, comp_len, V] logits family `_completion_logprob` materializes (the
    span slice, its log_softmax copy, and -- on the policy path -- autograd's
    retained output plus a same-shape grad tensor) is never built here; only
    [1, min(chunk, comp_len), V] is live at once.

    Exactness: log_softmax is over dim=-1 (vocab) and independent PER
    POSITION, so restricting the position dim before the softmax -- to a
    chunk, exactly like `_completion_logprob` already does for its whole span
    -- leaves every scored value unchanged.

    Memory: peak logits memory becomes O(chunk*V) instead of O(comp_len*V),
    which at SmolLM3's ~128k vocab and comp_len~256 removes roughly 200-330 MB
    of the completion-span family.

    Why the checkpoint wrapper is mandatory on the policy path: without
    recompute, autograd retains every chunk's log_softmax output plus a
    same-shape grad tensor, so naive chunking saves NOTHING on the policy
    path -- the memory win only materializes if each chunk's logits are freed
    after the forward and recomputed in backward. The reference path runs
    under `torch.no_grad()` and therefore needs no checkpoint, which is why
    the wrapper below is conditional on `torch.is_grad_enabled() and
    h_c.requires_grad`. Reusing `_grad_ckpt_use_reentrant()` keeps the
    existing T4 reentrant workaround applying to this new checkpoint site.

    Same predict-next shift as `_completion_logprob`: position pos scores the
    target token at pos+1, so the hidden-state window is
    [query_len-1, total_len-1) against targets [query_len, total_len).

    A non-positive `chunk` is clamped to a single chunk covering the whole
    span (`max(1, comp_len)`, so a zero-length span cannot produce a zero
    step). `chunk >= comp_len` (single chunk) and `comp_len` not divisible by
    `chunk` (final short chunk) are both handled purely by the range/min
    arithmetic below -- no special-casing.

    Args:
        hidden: hidden states, shape [1, total_len, H] (from `_hidden_states`).
        lm_head: the frozen LM head module (from `_lm_head`).
        full_input: token ids, shape [1, total_len] (query then completion).
        query_len: number of query (prompt) tokens.
        total_len: query_len + completion length.
        chunk: max completion positions scored per LM-head application.
    Returns:
        Scalar tensor: sum of completion-token log-probs (grad-attached).
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    h = hidden[:, query_len - 1 : total_len - 1, :]
    targets = full_input[:, query_len:total_len]
    comp_len = h.shape[1]
    step = chunk if chunk > 0 else max(1, comp_len)

    outs = []
    for s in range(0, comp_len, step):
        e = min(s + step, comp_len)
        h_c = h[:, s:e, :]
        t_c = targets[:, s:e]
        if torch.is_grad_enabled() and h_c.requires_grad:
            out_c = checkpoint(_chunk_lp, h_c, t_c, lm_head, use_reentrant=_grad_ckpt_use_reentrant())
        else:
            out_c = _chunk_lp(h_c, t_c, lm_head)
        outs.append(out_c)
    return torch.cat(outs, dim=1).sum()


def _grpo_stage(dpo_save_path: str, output_dir: str, version: int, train_rows: list,
                style_adapter_path: str | None = None) -> dict:
    """GRPO (Group Relative Policy Optimization) stage, a sibling of `_ppo_stage`
    with the SAME signature and SAME-shape return dict. Hand-rolled because the
    vendored `trl_0_11_4` has NO GRPOTrainer: reuses the existing PPO-stage
    infrastructure (`_bnb_4bit_config`, `_resolve_device`, the query-cap logic,
    `SimilarityReward`, `build_ppo_dataset`, `block_if_invalid`) but loads a
    value-head-FREE policy (AutoModelForCausalLM + trainable PeftModel), computes
    KL via LoRA adapter-disable (`model.disable_adapter()` — no separate ref
    model), and trains a group of G>=2 completions sequentially (one
    forward/backward per completion, grad-accumulated, a single optimizer.step
    per group) so peak VRAM stays ~one sequence, not G. Invoked out-of-process by
    _spawn_ppo_subprocess via `python -m training.ppo_worker` when
    TWIN_RL_ALGO=grpo. On any failure returns stage="dpo" so the caller keeps
    the DPO checkpoint (identical fallback discipline to `_ppo_stage`).
    """
    import torch
    from transformers import AutoTokenizer

    device = _resolve_device()
    bf16_flag = _bf16_flag_accepted()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    result = {"stage": "dpo", "adapter_path": dpo_save_path, "grpo_metrics": {}}
    try:
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        from trl_0_11_4.trl.core import LengthSampler
        from dataset_builder import build_ppo_dataset
        from reward import CodeExecutionReward, SimilarityReward, ToolCallReward
        from reward_validate import block_if_invalid

        # TWIN_GRPO_REWARD selects the GRPO Reward implementation: "similarity"
        # (default, D-05's single-term embedding-cosine reward -- unchanged
        # when unset) or "code_exec" (rlvr_reward_harness's graded execution
        # ladder, quick task 260726-ufk). Additive: leaving the knob unset
        # keeps this exact SimilarityReward construction byte-for-byte.
        reward_kind = os.environ.get("TWIN_GRPO_REWARD", "similarity").strip().lower()
        if reward_kind == "code_exec":
            reward = CodeExecutionReward()
        elif reward_kind == "tool_call":
            # quick task 260824-tlv: the graded tool-call ladder. `accepted`
            # carries the OFFERED TOOL NAMES for the row, not a target string.
            reward = ToolCallReward()
        else:
            # Keep the reward model off the GPU during CUDA GRPO (small; CPU is fast).
            reward = SimilarityReward(device="cpu" if device == "cuda" else None)
        # block_if_invalid's identity/twin-vs-truth sanity checks (reward_validate.py)
        # assume TWIN-corpus rows shaped {"feedback": {"free_text": ...}, "messages": [...]}
        # -- CorpusStore.list_training_rows' contract. The code corpus
        # (rlvr_code_corpus.build_code_rows) emits {"query", "label"} rows instead, so
        # calling block_if_invalid on the code_exec path raises KeyError('feedback')
        # (quick task 260727-6yv). The pre-flight gate is meaningless there anyway --
        # CodeExecutionReward.score executes code and compares to `accepted`, it has no
        # identity/embedding-similarity notion for validate_reward to sanity-check --
        # so skip it entirely for code_exec and keep the twin/similarity path
        # (default, unset knob) byte-for-byte unchanged.
        # tool_call is skipped for the same reason as code_exec, one step further:
        # it scores the SHAPE of an action, so it has no identity/similarity
        # notion at all -- reward.score(truth, truth) is not ~1.0 for it and
        # never should be. Running the gate would block dispatch on a reward
        # that is working exactly as designed.
        _skip_validation = reward_kind in ("code_exec", "tool_call")
        reward_validation = None if _skip_validation else block_if_invalid(reward, train_rows)

        # Value-head-FREE policy load (the core divergence from PPO): a plain
        # causal-LM base with the DPO LoRA adapter loaded on top as a TRAINABLE
        # policy. The 4-bit base stays frozen (requires_grad=False); only the
        # LoRA params are trainable. No trl value-head wrapper class anywhere in
        # this function.
        _bnb = _bnb_4bit_config()
        # SDPA (scaled-dot-product) attention is the memory-efficient attention
        # backend that buys the GRPO@1024 stage the VRAM margin it needs on the
        # 16GB T4 -- the @1024 peak sits at the card's ceiling after the span-only
        # logprob fix (260722-g13), and SDPA trims the attention working set. We
        # deliberately do NOT ask for Flash-Attention-2 here: FA2 requires sm_80+
        # and the T4 is sm_75, so it is simply unavailable on this box. SDPA is
        # the correct PORTABLE choice on CUDA/CPU -- it falls back gracefully on
        # any device, so the same code path stays valid on the dev machine and on
        # larger cards -- EXCEPT on MPS, where fp16/bf16 SDPA corrupts the cached-
        # decode path for sampled generation, so MPS uses eager instead (via
        # attn_impl_for_device). Scope is the GRPO stage only (the memory-critical,
        # live-validated one); SFT/DPO/PPO/RLOO loads are intentionally untouched.
        if _bnb is not None:
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME,
                quantization_config=_bnb,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
        else:
            # MPS follows bf16_flag with eager attention: bf16+eager is now
            # live-verified crash-free AND byte-identical to fp32 greedy on MPS
            # (only bf16+SDPA stays unsafe, which is why eager remains wired);
            # fp16 only when bf16_flag is False; CPU keeps SDPA. CUDA unchanged.
            _dtype = torch.bfloat16 if bf16_flag else torch.float16
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME, torch_dtype=_dtype, attn_implementation=attn_impl_for_device(device) or "sdpa"
            ).to(device)

        model = PeftModel.from_pretrained(base_model, dpo_save_path, is_trainable=True)

        # DEPTH UP-SCALING (TWIN_DUS_SOURCES, quick task 260824-tlv). Every other
        # anti-interference avenue tried to make an UPDATE to the twin's weights
        # less damaging; four of them failed. This one refuses to update those
        # weights at all: the incoming adapter is merged into the base and frozen,
        # duplicated layers are grafted in behind a gate that is ZERO at init (so
        # the policy starts BIT-IDENTICAL to the adapter it came from -- proved by
        # training.dus_identity_check), and the only trainable parameters are those
        # gates plus a LoRA that exists solely on the grafted layers.
        #
        # Unset knob => this whole block is skipped and the stage is unchanged.
        dus_info = None
        _dus_sources = os.environ.get("TWIN_DUS_SOURCES", "").strip()
        if _dus_sources:
            from dus_graft import apply_dus, gate_values, save_dus_state
            from dus_graft import GATE_ATTR as GATE_ATTR_NAME
            _srcs = [int(x) for x in _dus_sources.split(",") if x.strip()]
            model, dus_info = apply_dus(
                model, _srcs,
                rank=int(os.environ.get("TWIN_DUS_LORA_R", "16")),
                alpha=int(os.environ.get("TWIN_DUS_LORA_ALPHA", "32")),
                target_modules=_lora_target_modules(),
                gate_init=float(os.environ.get("TWIN_DUS_GATE_INIT", "0.0")),
                placement=os.environ.get("TWIN_DUS_PLACEMENT", "after_source"),
                tie_weights=_env_bool("TWIN_DUS_TIE_WEIGHTS", False),
                gate_trainable=_env_bool("TWIN_DUS_GATE_TRAINABLE", True),
                gate_mode=os.environ.get("TWIN_DUS_GATE_MODE", "scalar"),
                train_grafts=_dus_train_grafts(),
                train_base_layers=_dus_train_base_layers(),
            )
            dus_info["gates_at_init"] = gate_values(model)

        # STYLE-AWARE KL REFERENCE (TWIN_STYLE_KL_REF). The policy adapter was
        # warm-started from the developer's accumulated style snapshot, so it is
        # base+style+task. By default RL takes its KL reference from
        # `model.disable_adapter()` == the PURE BASE, which means the KL penalty
        # `beta*(logp_policy - logp_ref)` treats the accumulated STYLE as
        # drift-from-base to be pulled back — RL erodes the very voice we
        # accumulate. Loading the style snapshot as a SECOND, FROZEN adapter and
        # taking the reference from it instead makes the reference base+style, so
        # KL measures only TASK-induced drift and leaves style alone.
        #
        # ON by default (ltc recipe, GPU-verified 2026-12-12: voice 0.296->0.399,
        # above the pre-GRPO 0.379 -- base+style KL stops GRPO eroding the installed
        # voice). Falls back to the base reference when there is no style snapshot to
        # load. Restore the bare-base KL anchor with TWIN_STYLE_KL_REF=0.
        kl_ref_style = False
        if _env_bool("TWIN_STYLE_KL_REF", True) and style_adapter_path and os.path.isdir(style_adapter_path):
            try:
                model.load_adapter(style_adapter_path, adapter_name="styleref", is_trainable=False)
                model.set_adapter("default")  # keep the policy adapter active/trainable
                kl_ref_style = True
                print(f"[local_pipeline] GRPO KL reference = base+style (styleref from {style_adapter_path})")
            except Exception as _kl_err:  # non-fatal: fall back to the base reference
                print(f"[local_pipeline] styleref load failed, KL ref stays base: {_kl_err}")

        # KL-reference logits for one input. With a style reference active, toggle
        # to the frozen 'styleref' adapter (base+style) and back; otherwise use the
        # adapter-disable path (base) unchanged. Callers wrap this in no_grad.
        def _ref_logits(full_input, keep):
            if kl_ref_style:
                model.set_adapter("styleref")
                try:
                    return model(full_input, logits_to_keep=keep).logits
                finally:
                    model.set_adapter("default")
            with model.disable_adapter():
                return model(full_input, logits_to_keep=keep).logits

        # KL-reference HIDDEN STATES for one input (quick-260724-do5, chunked
        # path sibling of `_ref_logits` -- mirrors its adapter handling
        # EXACTLY, but returns hidden states instead of logits since the LM
        # head is skipped entirely here, so `logits_to_keep` is moot on this
        # path). Callers wrap this in no_grad.
        #
        # CRITICAL TRAP: the hidden-state forward MUST be evaluated INSIDE the
        # disable_adapter()/set_adapter("styleref") scope -- if it were
        # evaluated outside (e.g. captured before entering or after leaving
        # the context), the reference would silently run with the POLICY LoRA
        # still enabled and the KL term would be wrong with no crash and no
        # error. The frozen `lm_head` is applied by the CALLER OUTSIDE this
        # scope -- safe only because lm_head is excluded from
        # LORA_TARGET_MODULES (see `_lm_head`'s docstring).
        def _ref_hidden(full_input):
            if kl_ref_style:
                model.set_adapter("styleref")
                try:
                    return _hidden_states(model, full_input)
                finally:
                    model.set_adapter("default")
            with model.disable_adapter():
                return _hidden_states(model, full_input)

        # Gradient-checkpoint the GRPO policy (mirrors _ppo_stage's rationale):
        # recompute activations in the backward pass instead of storing them.
        if _resolve_device() == "cuda" and _env_bool("TWIN_PPO_GRAD_CKPT", True):
            try:
                model.enable_input_require_grads()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()})
            except Exception as _gc_err:  # non-fatal: fall back to no checkpointing
                print(f"[local_pipeline] GRPO gradient checkpointing not enabled: {_gc_err}")

        # LoRA params only — the frozen 4-bit base has requires_grad=False.
        # Default LR 3e-6: the KL-probe (travel/ptx_results/KL-PROBE.md) found the
        # KL-vs-LR tradeoff is non-linear — KL is flat 1e-6→3e-6 (2nd-half ~9.5→9.2
        # on the real-gradient corpus) then jumps ~2.6x at 6e-6. So 3e-6 gives a
        # small reward gain over the old 1e-6 default with NO extra reference drift
        # (best for a voice-preserving twin), and sits ~3x below the ~9e-6
        # alignment-tax onset (LR onset scan, PTX-RESULTS.md; skill robust <=8e-6).
        # env-override TWIN_GRPO_LEARNING_RATE=6e-6 to trade ~2.6x KL drift for more
        # reward, or 1e-6 to restore the most conservative setting.
        _base_lr = _env_float("TWIN_GRPO_LEARNING_RATE", 3e-6)
        if dus_info is None:
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=_base_lr,
            )
        else:
            # A DUS gate is ONE scalar that scales a whole grafted layer, so it
            # needs its own step size. AdamW's step is ~lr regardless of gradient
            # magnitude, and at the stage default (3e-6) a gate travels ~2e-4 over
            # a 60-step run -- indistinguishable from the zero it started at. The
            # graft would contribute nothing, its LoRA would stay gradient-locked
            # (the gate multiplies the layer's entire contribution), and the run
            # would report an orderly null result produced by machinery that never
            # moved. Gate LR is therefore decoupled and much larger.
            _gate_params, _lora_params = [], []
            for _n, _p in model.named_parameters():
                if not _p.requires_grad:
                    continue
                (_gate_params if GATE_ATTR_NAME in _n else _lora_params).append(_p)
            _gate_lr = _env_float("TWIN_DUS_GATE_LR", 1e-2)
            optimizer = torch.optim.AdamW(
                [{"params": _lora_params, "lr": _base_lr},
                 {"params": _gate_params, "lr": _gate_lr}],
                lr=_base_lr,
            )
            dus_info["gate_lr"] = _gate_lr
            dus_info["lora_lr"] = _base_lr
            print(f"[dus] optimizer: {len(_lora_params)} LoRA tensors @ lr={_base_lr}, "
                  f"{len(_gate_params)} gates @ lr={_gate_lr}")

        ppo_rows = list(build_ppo_dataset(train_rows))
        # Cap the query length exactly like PPO — keep the most-recent
        # _max_q tokens (see _ppo_stage's identical comment for the rationale).
        _max_q = _env_int("TWIN_PPO_MAX_QUERY_TOKENS", 256)
        _truncated: list[int] = []
        _gt = os.environ.get("TWIN_GRPO_ENABLE_THINKING")
        _think_kw = ({} if _gt is None
                     else {"enable_thinking": _gt.strip().lower()
                           not in ("0", "false", "no", "off")})
        print(f"[local_pipeline] GRPO query render: "
              f"{'template default (/think)' if _gt is None else _think_kw}", flush=True)
        grpo_device = torch.device(
            "cuda:0"
            if torch.cuda.is_available()
            else "mps"
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
            else "cpu"
        )
        # BRIEF-REASON (quick 260728-ab2, default OFF). Forcing reasoning INTO
        # <think> (think-prefill) makes SmolLM3 OVER-reason (~1000+ tokens) and,
        # at the trainable context (<=1024), the block never closes -> no code ->
        # reward collapses to 0 -> GRPO has no gradient -> the policy degenerates
        # (measured: run A mean_reward 0.0, garbage completions). Appending a
        # brevity instruction to the system turn makes the reasoning SHORT enough
        # to close and reach code (non-zero reward), which also gives the
        # overthink penalty a real target instead of a dead 0-floor.
        brief_reason = _env_bool("TWIN_GRPO_BRIEF_REASON", False)
        _BRIEF_CLAUSE = (
            " Reason in AT MOST 2-3 short sentences inside <think>, then immediately "
            "close </think> and output the single code block -- do not keep thinking."
        )
        query_tensors = []
        labels = []
        for item in ppo_rows:
            query_msgs = item["query"]
            if brief_reason and query_msgs and query_msgs[0].get("role") == "system":
                query_msgs = [
                    {**query_msgs[0], "content": query_msgs[0]["content"] + _BRIEF_CLAUSE},
                    *query_msgs[1:],
                ]
            tokens = tokenizer.apply_chat_template(
                query_msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                # TRAINING MUST MATCH SERVING (quick task 260824-tlv).
                # chat_template01.jinja defaults `enable_thinking` to TRUE when
                # the kwarg is absent, so omitting it renders "/think" -- while
                # the eval harness AND the live serving path both pass False and
                # render "/no_think", which additionally PRE-FILLS a closed
                # <think></think> into the generation prompt. Measured: /no_think
                # is far better for tool calling (base 20/24 vs 7/24 strict), so
                # the disagreement should be closed by moving TRAINING, not eval.
                # Unset knob keeps the historical render byte-for-byte.
                **_think_kw,
            )[0]
            if tokens.shape[0] > _max_q:
                # Keeps the most-recent _max_q tokens, so what is DROPPED is the
                # HEAD of the prompt -- the system turn. For a tools-bearing
                # corpus that head is the <tools> block, so the model trains on a
                # prompt that never shows it what it may call while the eval
                # harness renders the full one. Silent when it happens, and
                # indistinguishable from the model simply refusing to call.
                _truncated.append(int(tokens.shape[0] - _max_q))
                tokens = tokens[-_max_q:]
            query_tensors.append(tokens.to(grpo_device))
            labels.append(item["label"])

        num_rows = len(query_tensors)
        if _truncated:
            print(
                f"[local_pipeline] WARNING: {len(_truncated)}/{num_rows} queries "
                f"exceeded TWIN_PPO_MAX_QUERY_TOKENS={_max_q} and lost up to "
                f"{max(_truncated)} LEADING tokens (the system turn goes first). "
                f"Raise TWIN_PPO_MAX_QUERY_TOKENS if the head of the prompt "
                f"carries anything the model needs -- e.g. a tools header.",
                flush=True,
            )

        # Group size must be >= 2: the group-normalized advantage baseline
        # ((r_i - mean) / (std + eps)) needs at least two completions for a
        # defined std.
        G = max(2, _env_int("TWIN_GRPO_GROUP_SIZE", 2))
        beta = _env_float("TWIN_GRPO_BETA", 0.04)
        _lr_sched = LrEpsilon(
            _base_lr,
            eps=_env_float("TWIN_GRPO_LR_EPSILON", 0.0),
            spike=_env_float("TWIN_GRPO_LR_SPIKE", 10.0),
            seed=_env_int("TWIN_SEED", 0),
            warmup=_env_int("TWIN_GRPO_LR_WARMUP", 0),
        )
        if _lr_sched.eps > 0:
            print(f"[grpo] lr-epsilon ACTIVE: eps={_lr_sched.eps} spike={_lr_sched.spike}x "
                  f"base_lr={_base_lr} warmup={_lr_sched.warmup}", flush=True)
        max_steps = _env_int("TWIN_GRPO_MAX_STEPS", _DEFAULT_PPO_MAX_STEPS)

        # CHECKPOINT/RESUME + PRE-CRASH REPRO LOGGING (quick task 260727-lji).
        # Both default off (0 / False), so the step loop below is byte-for-byte
        # unchanged unless a caller opts in.
        #
        # TWIN_GRPO_CHECKPOINT_EVERY: when > 0, the trainable adapter is
        # snapshotted to <output_dir>/checkpoint every N completed steps (plus
        # the completed step count in _grpo_step.txt), so a crash/OOM mid-run
        # loses at most N-1 steps of progress -- rlvr_grpo_code.run() resumes
        # from this checkpoint on the next invocation.
        ckpt_every = _env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0)
        # TWIN_GRPO_DEBUG_COMPLETIONS: when on, prints a phase marker
        # (generate/reward/backward) per step and, right before each
        # completion is scored (the suspected segfault site --
        # CodeExecutionReward executes untrusted generated code), the
        # completion's text (repr'd, first ~400 chars) AND appends the full
        # completion to completions.jsonl -- so the last printed line before a
        # SIGSEGV pinpoints the crashing phase/completion for replay.
        debug_completions = _env_bool("TWIN_GRPO_DEBUG_COMPLETIONS", False)
        completions_log_path = os.path.join(output_dir, "completions.jsonl")

        # PTX MIX (TWIN_GRPO_PTX_COEF, default 0.0 = OFF). InstructGPT's PPO-ptx
        # anchor: mix a supervised next-token CE gradient over the SFT rows into
        # every optimizer step. Where the KL term only PENALIZES distance from a
        # reference distribution, ptx ACTIVELY reinforces the developer's own gold
        # answers — the stronger anchor against RL eroding the SFT-learned voice /
        # skill (the "alignment tax"). The objective gains gamma*E[log pi(gold)];
        # as a minimized loss that is +coef*CE(gold), added once per optimizer
        # step (== per group single-epoch, per epoch multi-epoch), INDEPENDENT of
        # group_size. Coef 0.0 leaves the loop bit-identical to the pre-ptx path
        # (no extra forward). Off by default until GPU-verified, exactly like
        # TWIN_STYLE_KL_REF — it is a heavier sibling of the KL anchor, gated
        # behind evidence that KL alone doesn't hold the voice.
        ptx_coef = _env_float("TWIN_GRPO_PTX_COEF", 0.0)
        ptx_examples: list[tuple] = []  # (full_ids[1,T], ce_labels[1,T] with -100 on the prompt)
        if ptx_coef > 0:
            # Bound each ptx sequence's VRAM: cap the CE-target span and (for an
            # external SFT corpus) the prompt span independently.
            ptx_max_label = _env_int("TWIN_GRPO_PTX_MAX_LABEL_TOKENS", 256)

            # PTX SOURCE. The alignment tax is about RL eroding a PRE-EXISTING
            # supervised skill/voice, so ptx should reinforce the ORIGINAL SFT
            # corpus that taught it — not the RL rows RL is already optimizing.
            # TWIN_GRPO_PTX_SFT_PATH points at that behavioral-cloning corpus, a
            # jsonl of {"messages": [...]} rows whose FINAL message is the
            # assistant target (render_sft_rows / build_sft_dataset shape); the CE
            # target is that final turn, the prompt is everything before it. When
            # the knob is unset, ptx falls back to anchoring the RL rows themselves
            # (query + gold label) — a weaker, self-referential anchor kept only so
            # the term is usable without a separate corpus.
            ptx_sft_path = os.environ.get("TWIN_GRPO_PTX_SFT_PATH", "").strip()
            if ptx_sft_path and os.path.isfile(ptx_sft_path):
                import json as _json
                ptx_max_prompt = _env_int("TWIN_GRPO_PTX_MAX_PROMPT_TOKENS", _max_q)
                with open(ptx_sft_path) as _pf:
                    for _line in _pf:
                        _line = _line.strip()
                        if not _line:
                            continue
                        _row = _json.loads(_line)
                        _msgs = _row.get("messages")
                        if not _msgs or len(_msgs) < 2 or not _msgs[-1].get("content"):
                            continue
                        _p_ids = tokenizer.apply_chat_template(
                            _msgs[:-1], add_generation_prompt=True, tokenize=True, return_tensors="pt",
                        )[0]
                        if _p_ids.shape[0] > ptx_max_prompt:
                            _p_ids = _p_ids[-ptx_max_prompt:]
                        _p_ids = _p_ids.to(grpo_device)
                        _lab_ids = tokenizer(_msgs[-1]["content"], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                        _lab_ids = _lab_ids[:ptx_max_label].to(grpo_device)
                        if _lab_ids.shape[0] == 0:
                            continue
                        _full = torch.cat([_p_ids, _lab_ids]).unsqueeze(0)
                        _ce_labels = torch.full_like(_full, -100)
                        _ce_labels[:, _p_ids.shape[0]:] = _full[:, _p_ids.shape[0]:]
                        ptx_examples.append((_full, _ce_labels))
                print(f"[local_pipeline] GRPO ptx-mix ON: coef={ptx_coef} over {len(ptx_examples)} SFT rows from {ptx_sft_path}")
            else:
                # Fallback: anchor the RL rows (capped query + gold label).
                for _q_tokens, _label_text in zip(query_tensors, labels):
                    _lab_ids = tokenizer(_label_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    _lab_ids = _lab_ids[:ptx_max_label].to(grpo_device)
                    if _lab_ids.shape[0] == 0:
                        continue
                    _full = torch.cat([_q_tokens, _lab_ids]).unsqueeze(0)
                    _ce_labels = torch.full_like(_full, -100)
                    _ce_labels[:, _q_tokens.shape[0]:] = _full[:, _q_tokens.shape[0]:]
                    ptx_examples.append((_full, _ce_labels))
                print(f"[local_pipeline] GRPO ptx-mix ON: coef={ptx_coef} over {len(ptx_examples)} RL rows (no SFT path)")

        # One ptx forward/backward (accumulates into the same LoRA .grad as the PG
        # backwards) just before an optimizer.step. Returns the raw CE for logging,
        # or None when ptx is off / has no usable rows. Sequential-after-the-group,
        # so peak VRAM stays ~one sequence (mirrors the completion micro-batching).
        def _ptx_backward(step_i: int):
            if ptx_coef <= 0 or not ptx_examples:
                return None
            _full, _ce_labels = ptx_examples[step_i % len(ptx_examples)]
            _out = model(_full, labels=_ce_labels)
            _ce = _out.loss
            (ptx_coef * _ce).backward()
            _val = float(_ce.detach())
            del _out
            return _val

        # Multi-PPO-epoch reuse: with K>1 each group's sampled completions are
        # reused for K clipped-surrogate gradient passes, amortizing the expensive
        # generation over K updates. Epoch 0 has ratio==1, so K=1 (default) reduces
        # EXACTLY to the plain single-pass policy-gradient update below.
        ppo_epochs = max(1, _env_int("TWIN_GRPO_PPO_EPOCHS", 1))
        cliprange = _env_float("TWIN_GRPO_CLIPRANGE", 0.2)
        # Chunked cross-entropy knob (quick-260724-do5, default OFF). Read
        # once here so the flag-off path performs no new work at all: when
        # ce_chunk is 0, lm_head stays None and the four forward sites below
        # take the byte-for-byte existing logits_to_keep + _completion_logprob
        # branch.
        ce_chunk = _grpo_ce_chunk()
        lm_head = _lm_head(model) if ce_chunk > 0 else None
        ce_announced = False
        # Advantage estimator (critic-free; all share this stage, only step-c
        # differs). Selected by TWIN_RL_ALGO:
        #   "grpo"      group-mean baseline + std-normalize
        #   "rloo"      leave-one-out baseline, UNnormalized
        #   "rloo_norm" leave-one-out baseline + std-normalize
        # "grpo_loo" is an alias for rloo_norm: GRPO's std-normalization with a
        # leave-one-out baseline is algebraically the same estimator (== (n/(n-1))
        # * the GRPO advantage), so both names map here.
        # This default ("grpo") must match the ROUTE default in
        # ppo_worker.main() -- otherwise, with TWIN_RL_ALGO unset, the route
        # would never dispatch here in the first place. The two are pinned
        # together by tests/test_rl_algo_default.py.
        estimator = os.environ.get("TWIN_RL_ALGO", "grpo").strip().lower()
        if estimator == "grpo_loo":
            estimator = "rloo_norm"
        if estimator not in ("grpo", "rloo", "rloo_norm"):
            estimator = "grpo"
        gmin, gmax = _gen_length_bounds()
        length_sampler = LengthSampler(gmin, gmax)
        if (gmin, gmax) != (_PPO_GENERATION_MIN_LENGTH, _PPO_GENERATION_MAX_LENGTH):
            print(
                f"[local_pipeline] generation length bounds: min={gmin} max={gmax} "
                f"(TWIN_PPO_GEN_*_LENGTH)",
                flush=True,
            )
        # GRADIENT HEALTH. A step whose group has std==0 contributes NOTHING:
        # the group-normalised advantage is degenerate. Counting them turns
        # "the run looked flat" into a number that says whether the run was an
        # experiment at all.
        _grpo_step_count = 0
        _grpo_dead_steps = 0
        _grpo_flat_reward_steps = 0  # legacy measure: groups with zero REWARD spread
        # PEAK VRAM. The stage reported dead-step counts and reward series but
        # never the one number that decides whether a config FITS, so every
        # sizing question was being answered from a stray nvidia-smi sample --
        # which reads the whole device (co-resident serving included) at one
        # instant, not this process's peak. Reset here so the figure covers the
        # training loop rather than model load.
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        generation_kwargs = _grpo_generation_kwargs(tokenizer.pad_token_id)

        # ROLLOUT TEMPERATURE (TWIN_GRPO_ROLLOUT_TEMP, quick task 260824-tlv).
        # Unset leaves the key absent, so generation inherits the model's own
        # generation_config exactly as before -- every existing run is
        # byte-identical.
        #
        # It exists because GRPO's advantage is normalised WITHIN a group: if
        # all G completions land on the same reward, std is 0 and that step
        # contributes no gradient at all. MEASURED on a run continuing from a
        # converged adapter at G=4: 39 of 60 steps had std=0.000, i.e. 65% of
        # the run was dead, and the result was reported as inconclusive rather
        # than as a null -- a null from a dead sampler is a broken experiment,
        # not a finding. More rollout entropy is the direct lever on that.
        # ADVANTAGE BASELINE (quick task 260903-jgb, default "group" = unchanged).
        _adv_baseline_mode = os.environ.get("TWIN_GRPO_ADV_BASELINE", "group")
        _adv_window = _env_int("TWIN_GRPO_ADV_WINDOW", 60)
        _adv_history: list[float] = []
        if _adv_baseline_mode != "group":
            print(f"[grpo] advantage baseline={_adv_baseline_mode} "
                  f"window={_adv_window} (TWIN_GRPO_ADV_BASELINE)", flush=True)

        _rollout_temp = _env_float("TWIN_GRPO_ROLLOUT_TEMP", 0.0)
        if _rollout_temp > 0:
            generation_kwargs["temperature"] = _rollout_temp
            print(f"[grpo] rollout temperature={_rollout_temp} "
                  "(TWIN_GRPO_ROLLOUT_TEMP)", flush=True)

        # THINK-PREFILL (quick 260728-ab, default OFF). SmolLM3's default /think
        # is stochastic -- the model usually emits an EMPTY <think></think> on
        # these coding tasks (measured), so the overthink penalty has nothing to
        # bite. Prefilling an OPEN "<think>\n" onto each rollout prompt forces the
        # model to CONTINUE inside the reasoning block until it emits </think>
        # (measured: <think> then reliably full, median ~3255 chars, never empty),
        # giving the penalty a consistent target. The prefill tokens are appended
        # to `query` (the prompt), so query_len counts them and they are NOT
        # scored as the completion -- only the model's own generation is. The
        # decoded completion text is re-prefixed with the same "<think>\n" so the
        # reward/penalty and repro log see the WHOLE block.
        think_prefill = _env_bool("TWIN_GRPO_THINK_PREFILL", False)
        _prefill_text = "<think>\n"
        prefill_ids = None
        if think_prefill:
            prefill_ids = tokenizer(
                _prefill_text, add_special_tokens=False, return_tensors="pt"
            ).input_ids[0].to(grpo_device)
            print(
                f"[local_pipeline] GRPO think-prefill ON: prepending {_prefill_text!r} "
                f"({prefill_ids.shape[0]} tokens) to each rollout (TWIN_GRPO_THINK_PREFILL)",
                flush=True,
            )

        reward_series: list[float] = []
        kl_series: list[float] = []
        ptx_series: list[float] = []
        steps_run = 0

        for step in range(max_steps):
            idx = step % num_rows
            query = query_tensors[idx]
            label = labels[idx]

            # Extend the prompt with the open <think> so generation continues
            # INSIDE the reasoning block. torch.cat makes a new tensor, so
            # query_tensors[idx] is unchanged for later steps.
            if prefill_ids is not None:
                query = torch.cat([query, prefill_ids])

            if debug_completions:
                print(f"[grpo-dbg] step {step} phase=generate", flush=True)

            # a. Generate G completions under no_grad.
            completions = []  # list of (comp_ids, text)
            with torch.no_grad():
                for _ in range(G):
                    gen_len = length_sampler()
                    out = model.generate(query.unsqueeze(0), max_new_tokens=gen_len, **generation_kwargs)
                    comp_ids = out[0][query.shape[0]:]
                    if comp_ids.shape[0] == 0:
                        continue
                    text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    # Re-prefix the forced-open block so the reward's code
                    # extraction + overthink penalty (and the repro log) see the
                    # complete <think>...</think> the model actually produced.
                    if prefill_ids is not None:
                        text = _prefill_text + text
                    completions.append((comp_ids, text))

            if len(completions) < 2:
                # Not enough completions this step to define a group std;
                # skip the step rather than divide by an undefined baseline.
                continue

            # b. Reward each completion.
            if debug_completions:
                print(f"[grpo-dbg] step {step} phase=reward", flush=True)
                _scores = []
                for _i, (_comp_ids, _text) in enumerate(completions):
                    # Logged/flushed BEFORE reward.score() executes this
                    # completion's code (the suspected segfault site), and the
                    # FULL text is appended to completions.jsonl so a crash
                    # right after this line still leaves the exact code that
                    # triggered it on disk for replay.
                    print(
                        f"[grpo-dbg] step {step} idx {_i} code_len={len(_text)} "
                        f"code={_text[:400]!r}",
                        flush=True,
                    )
                    try:
                        with open(completions_log_path, "a", encoding="utf-8") as _cf:
                            _cf.write(json.dumps({"step": step, "idx": _i, "text": _text}) + "\n")
                            _cf.flush()
                    except Exception as _log_err:  # never fail training over the repro log
                        print(f"[grpo-dbg] completions.jsonl write failed: {_log_err}", flush=True)
                    _scores.append(reward.score(_text, label))
                r = torch.tensor(_scores)
            else:
                r = torch.tensor([reward.score(text, label) for _, text in completions])

            # OBSERVABILITY (quick task 260727-6r9): within-group reward mean/std
            # is the go/no-go signal for whether GRPO has anything to learn from
            # (std==0 across a group means every completion scored identically,
            # so the group-normalized advantage is degenerate). Additive print,
            # no control-flow change; guarded so an empty group (shouldn't
            # happen post the `len(completions) < 2` skip above) can't crash it.
            if len(completions) >= 1:
                _std = float(r.std(unbiased=False))
                _grpo_step_count += 1
                if _std == 0.0:
                    _grpo_flat_reward_steps += 1
                print(
                    f"[grpo] step {step} G={len(completions)} reward mean={float(r.mean()):.3f} "
                    f"std={_std:.3f}",
                    flush=True,
                )

            # c. Critic-free advantage (no value head, no GAE). Detached: it is
            # a constant w.r.t. the policy parameters.
            if estimator == "rloo":
                # REINFORCE Leave-One-Out: the baseline for completion i is the
                # MEAN OF THE OTHER completions' rewards, so
                #   adv_i = r_i - mean_{j!=i}(r_j) = (n*r_i - sum(r)) / (n-1).
                # Unbiased (the baseline for i never sees r_i) and it PRESERVES
                # the reward-gap magnitude, unlike GRPO's std-normalize which at
                # n=2 collapses the advantage to +/-1 (the sign only). n>=2 is
                # guaranteed by the `len(completions) < 2: continue` guard above.
                n = r.shape[0]
                adv = ((n * r - r.sum()) / (n - 1)).detach().to(grpo_device)
            elif estimator == "rloo_norm":
                # Leave-one-out baseline + GRPO-style std-normalization. Both
                # "normalized RLOO" and "GRPO with a leave-one-out baseline"
                # reduce to this. Identity: (r_i - mean_{-i}) = (n/(n-1))*(r_i -
                # mean), so dividing by std(r) gives (n/(n-1)) * the GRPO
                # advantage -- GRPO with a G/(G-1) larger effective step. The
                # std-normalize is the stability control pure rloo lacks.
                n = r.shape[0]
                loo = (n * r - r.sum()) / (n - 1)
                adv = (loo / (r.std(unbiased=False) + 1e-8)).detach().to(grpo_device)
            else:
                # GRPO: group-normalized by default; `batch` normalises against
                # a rolling window so a uniform group still carries gradient
                # (quick task 260903-jgb). Default keeps every prior run
                # byte-identical.
                adv = _grpo_advantage(
                    r, mode=_adv_baseline_mode, history=_adv_history
                ).to(grpo_device)
            # DEAD-STEP ACCOUNTING (moved here from the reward block): a step
            # is dead when its ADVANTAGE is zero, which is what "contributes no
            # gradient" actually means. Identical to the old reward-spread test
            # under group mode, so historical numbers are unchanged.
            if _step_is_dead(adv):
                _grpo_dead_steps += 1

            _adv_history.extend(float(x) for x in r.tolist())
            if len(_adv_history) > _adv_window:
                del _adv_history[: len(_adv_history) - _adv_window]

            # d. Policy update, MICRO-BATCHED — one completion at a time, each
            # doing its own forward/backward with grad accumulation. Do NOT stack
            # all completions into one forward; sequential training is what keeps
            # peak VRAM at ~one sequence instead of G.
            group_size = len(completions)
            step_kl = []
            step_ptx = []
            if debug_completions:
                print(f"[grpo-dbg] step {step} phase=backward", flush=True)
            if ppo_epochs == 1:
                # Single pass: plain policy-gradient + KL (the well-tested default).
                for i, (comp_ids, _text) in enumerate(completions):
                    full_input = torch.cat([query, comp_ids]).unsqueeze(0).to(grpo_device)
                    query_len = query.shape[0]
                    total_len = full_input.shape[1]
                    comp_len = total_len - query_len
                    hidden = None
                    ref_hidden = None

                    if ce_chunk > 0:
                        # CHUNKED (quick-260724-do5): skip the LM head in the
                        # forward entirely (_hidden_states), then score at
                        # most ce_chunk completion positions per LM-head
                        # application, checkpointed so the memory win holds.
                        hidden = _hidden_states(model, full_input)
                        logp_policy_i = _chunked_completion_logprob(
                            hidden, lm_head, full_input, query_len, total_len, ce_chunk
                        )
                        logits = None
                        if not ce_announced:
                            print(f"[local_pipeline] GRPO chunked-CE ON: chunk={ce_chunk} comp_len={comp_len}")
                            ce_announced = True
                    else:
                        # POLICY forward, LoRA adapter enabled (default). Keep only the
                        # completion tail (last comp_len+1 positions) from the LM head.
                        logits = model(full_input, logits_to_keep=comp_len + 1).logits
                        logp_policy_i = _completion_logprob(logits, full_input, query_len, total_len)

                    # REFERENCE forward — base (adapter-off) by default, or
                    # base+style when TWIN_STYLE_KL_REF is on (see _ref_logits /
                    # _ref_hidden).
                    with torch.no_grad():
                        if ce_chunk > 0:
                            ref_hidden = _ref_hidden(full_input)
                            logp_ref_i = _chunked_completion_logprob(
                                ref_hidden, lm_head, full_input, query_len, total_len, ce_chunk
                            )
                            ref_logits = None
                        else:
                            ref_logits = _ref_logits(full_input, comp_len + 1)
                            logp_ref_i = _completion_logprob(ref_logits, full_input, query_len, total_len)

                    loss = (-(adv[i] * logp_policy_i) + beta * _kl_k3(logp_policy_i, logp_ref_i)) / group_size
                    loss.backward()

                    step_kl.append(_kl_k3(logp_policy_i, logp_ref_i).item())
                    del full_input, logits, ref_logits, hidden, ref_hidden

                _ptx_val = _ptx_backward(step)
                if _ptx_val is not None:
                    step_ptx.append(_ptx_val)
                _step_lr = _lr_sched.apply(optimizer, step)
                optimizer.step()
                optimizer.zero_grad()
            else:
                # Multi-epoch PPO-clip reuse. Cache the OLD (sampling) policy's
                # summed log-prob (epoch 0) and the ref log-prob (epoch 0, reused —
                # the frozen base doesn't change) per completion; then run K epochs,
                # each bounding the reuse step with a PPO ratio clip. One
                # optimizer.step per epoch → K steps per group. Backward-per-
                # completion keeps peak VRAM at ~one sequence (unchanged).
                logp_old = [None] * len(completions)
                logp_ref = [None] * len(completions)
                for epoch in range(ppo_epochs):
                    for i, (comp_ids, _text) in enumerate(completions):
                        full_input = torch.cat([query, comp_ids]).unsqueeze(0).to(grpo_device)
                        query_len = query.shape[0]
                        total_len = full_input.shape[1]
                        comp_len = total_len - query_len
                        hidden = None

                        if ce_chunk > 0:
                            # CHUNKED (quick-260724-do5), same treatment as the
                            # single-pass branch above.
                            hidden = _hidden_states(model, full_input)
                            logp_policy_i = _chunked_completion_logprob(
                                hidden, lm_head, full_input, query_len, total_len, ce_chunk
                            )
                            logits = None
                            if not ce_announced:
                                print(f"[local_pipeline] GRPO chunked-CE ON: chunk={ce_chunk} comp_len={comp_len}")
                                ce_announced = True
                        else:
                            logits = model(full_input, logits_to_keep=comp_len + 1).logits
                            logp_policy_i = _completion_logprob(logits, full_input, query_len, total_len)

                        if epoch == 0:
                            logp_old[i] = logp_policy_i.detach()
                            with torch.no_grad():
                                if ce_chunk > 0:
                                    ref_hidden = _ref_hidden(full_input)
                                    logp_ref[i] = _chunked_completion_logprob(
                                        ref_hidden, lm_head, full_input, query_len, total_len, ce_chunk
                                    )
                                    del ref_hidden
                                else:
                                    ref_logits = _ref_logits(full_input, comp_len + 1)
                                    logp_ref[i] = _completion_logprob(ref_logits, full_input, query_len, total_len)
                                    del ref_logits

                        # Sequence-level PPO ratio (our advantage is one scalar per
                        # completion, so the whole-sequence ratio is the consistent
                        # weighting). Epoch 0: ratio==exp(0)==1 → clip inactive →
                        # gradient equals the plain PG update.
                        ratio = torch.exp(logp_policy_i - logp_old[i])
                        surr1 = ratio * adv[i]
                        surr2 = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange) * adv[i]
                        pg_loss = -torch.min(surr1, surr2)
                        loss = (pg_loss + beta * _kl_k3(logp_policy_i, logp_ref[i])) / group_size
                        loss.backward()

                        if epoch == ppo_epochs - 1:
                            step_kl.append(_kl_k3(logp_policy_i, logp_ref[i]).item())
                        del full_input, logits, hidden

                    # ptx anchor once per gradient step (each epoch is one step).
                    # Log only the last epoch's CE so ptx_series stays one-per-group.
                    _ptx_val = _ptx_backward(step)
                    if _ptx_val is not None and epoch == ppo_epochs - 1:
                        step_ptx.append(_ptx_val)
                    optimizer.step()
                    optimizer.zero_grad()

            reward_series.append(float(r.mean()))
            kl_series.append(sum(step_kl) / len(step_kl) if step_kl else None)
            ptx_series.append(sum(step_ptx) / len(step_ptx) if step_ptx else None)
            steps_run += 1

            # PERIODIC CHECKPOINT (quick task 260727-lji). A save failure must
            # NOT kill training -- log and continue, exactly like the style
            # snapshot save above.
            if ckpt_every and (step + 1) % ckpt_every == 0:
                try:
                    # TWIN_GRPO_CHECKPOINT_KEEP_ALL keeps EVERY snapshot in its
                    # own step-named directory instead of overwriting one.
                    # Needed to evaluate a TRAJECTORY rather than an endpoint:
                    # plain runs of an identical config landed at strict 19, 21
                    # (seed 0) and 8, 6 (seeds 1, 2) with near-identical ||B||
                    # (0.547 vs 0.539), so the endpoint may be a sample from a
                    # wandering walk rather than a converged state. One run with
                    # this on answers that; between-run comparisons cannot.
                    # Default off -- the overwrite behaviour is unchanged.
                    if _env_bool("TWIN_GRPO_CHECKPOINT_KEEP_ALL", False):
                        ckpt_dir = os.path.join(output_dir, f"checkpoint-{step + 1:04d}")
                    else:
                        ckpt_dir = os.path.join(output_dir, "checkpoint")
                    os.makedirs(ckpt_dir, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    with open(os.path.join(ckpt_dir, "_grpo_step.txt"), "w", encoding="utf-8") as _step_f:
                        _step_f.write(str(step + 1))
                    print(f"[local_pipeline] GRPO checkpoint saved at step {step + 1} -> {ckpt_dir}", flush=True)
                except Exception as _ckpt_err:  # never fail training over a checkpoint
                    print(f"[local_pipeline] GRPO checkpoint save failed at step {step + 1}: {_ckpt_err}", flush=True)

        # Drop the frozen style reference before saving so the served artifact is
        # exactly the single policy adapter (base+style+task in one LoRA) — serving
        # stays unchanged, no merge step needed.
        if kl_ref_style:
            try:
                model.set_adapter("default")
                model.delete_adapter("styleref")
            except Exception as _del_err:
                print(f"[local_pipeline] styleref cleanup before save failed: {_del_err}")

        grpo_save_path = os.path.join(output_dir, f"v{version}")
        os.makedirs(grpo_save_path, exist_ok=True)  # same versioned location _ppo_stage uses
        model.save_pretrained(grpo_save_path)

        # The gates live OUTSIDE the LoRA, so save_pretrained does not write them.
        # Without this the reloaded model is the frozen adapter again -- it would
        # evaluate as "no change" and look like a null result rather than a bug.
        if dus_info is not None:
            from dus_graft import gate_values, save_dus_state
            dus_info["gates_final"] = gate_values(model)
            dus_info["gates_moved"] = [
                round(b - a, 6)
                for a, b in zip(dus_info["gates_at_init"], dus_info["gates_final"])
            ]
            save_dus_state(model, grpo_save_path, dus_info)
            print(f"[dus] gates {dus_info['gates_at_init']} -> {dus_info['gates_final']}")

        result = {
            "stage": "grpo",
            "adapter_path": grpo_save_path,
            "grpo_metrics": {
                "estimator": estimator,
                "kl_ref_style": kl_ref_style,
                "reward_series": reward_series,
                "kl_series": kl_series,
                "ptx_series": ptx_series,
                "ptx_coef": ptx_coef,
                "ptx_rows_n": len(ptx_examples),
                "ptx_sft_path": os.environ.get("TWIN_GRPO_PTX_SFT_PATH", "") if ptx_coef > 0 else "",
                "mean_reward": reward_series[-1] if reward_series else None,
                "group_size": G,
                # GRADIENT HEALTH, in the metrics rather than only the log: a
                # run with a high dead fraction cannot support a null result,
                # and whoever reads this dict later will not have the log.
                "dead_steps": _grpo_dead_steps,
                # The pre-260903-jgb measure, kept so the two are separable
                # under batch mode. Identical to dead_steps under group mode.
                "flat_reward_steps": _grpo_flat_reward_steps,
                "steps_counted": _grpo_step_count,
                "enable_thinking": _think_kw.get("enable_thinking"),
                "max_query_tokens": _max_q,
                "queries_truncated": len(_truncated),
                "peak_vram_bytes": (
                    int(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available() else None),
                "peak_vram_reserved_bytes": (
                    int(torch.cuda.max_memory_reserved())
                    if torch.cuda.is_available() else None),
                "dead_step_fraction": (
                    round(_grpo_dead_steps / _grpo_step_count, 4) if _grpo_step_count else None
                ),
                "dus": dus_info,
            "rollout_temperature": _rollout_temp or None,
                "beta": beta,
                # Record what the schedule ACTUALLY did. A knob that silently
                # never fires returns a plausible null indistinguishable from
                # "the idea does not work".
                "lr_epsilon": _lr_sched.eps,
                "lr_spike": _lr_sched.spike,
                "lr_spikes_taken": _lr_sched.spikes,
                "lr_spike_steps": list(_lr_sched.spike_steps),
                "ppo_epochs": ppo_epochs,
                "cliprange": cliprange,
                "steps_run": steps_run,
                "reward_validation": reward_validation,
                # Snapshot taken HERE (result-assembly time), not at
                # _grpo_generation_kwargs()'s return, so the rollout
                # temperature mutation applied above is included -- a reader
                # sees exactly what model.generate() was called with,
                # without re-deriving it from env (quick task 260902-jxh).
                "generation_kwargs_resolved": dict(generation_kwargs),
                "inherit_sampling": _env_bool("TWIN_GRPO_INHERIT_SAMPLING", False),
            },
        }
    except Exception as exc:  # noqa: BLE001 - GRPO is a prototype; keep the DPO checkpoint
        tb = traceback.format_exc()
        result["grpo_metrics"] = {
            "grpo_error": f"{type(exc).__name__}: {exc}",
            "grpo_traceback": tb,
        }
        print(f"[local_pipeline] GRPO stage failed, keeping the DPO checkpoint: {exc!r}")
        print(f"[local_pipeline] GRPO stage traceback:\n{tb}", flush=True)

    return result


def _trl_rloo_stage(dpo_save_path: str, output_dir: str, version: int, train_rows: list) -> dict:
    """CROSS-CHECK stage that drives TRL 0.11.4's ACTUAL `RLOOTrainer` — not our
    hand-rolled loop. Same signature / return-dict shape as `_grpo_stage`.

    Purpose: an independent check of whether pure-RLOO's held-out collapse (our
    `rloo` estimator) is an artifact of our micro-batched REINFORCE+KL loop or is
    intrinsic to the unnormalized leave-one-out advantage. TRL's RLOOTrainer uses
    the SAME `(k*r_i - Σr)/(k-1)` advantage but a genuinely different optimizer:
    PPO-clip inner epochs + token-level KL folded INTO the reward (not a separate
    KL loss term). If TRL RLOO also collapses, the fragility is the advantage; if
    it stays coherent, the optimizer/clipping matters.

    Bridge: TRL's reward interface (`get_reward`) is a reward-MODEL forward with no
    access to the row label, but our reward is label-based cosine. We monkeypatch
    `rloo_trainer.get_reward` with a shim that maps each query prefix back to its
    row label (exact-match dict; the dataloader yields ONE unique prompt per step,
    repeated rloo_k times, so the key is unambiguous and pad-free) and scores
    cosine. The `reward_model` passed to the trainer is a dummy nn.Module the shim
    ignores. Selected by TWIN_RL_ALGO=trl_rloo.
    """
    import torch
    import torch.nn as nn
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        DataCollatorWithPadding,
        TrainerCallback,
    )
    from datasets import Dataset

    device = _resolve_device()
    bf16_flag = _bf16_flag_accepted()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    result = {"stage": "dpo", "adapter_path": dpo_save_path, "grpo_metrics": {}}
    try:
        from peft import PeftModel
        from dataset_builder import build_ppo_dataset
        from reward import SimilarityReward
        from reward_validate import block_if_invalid
        from trl_0_11_4.trl.trainer import rloo_trainer as _rloo_mod
        from trl_0_11_4.trl.trainer.rloo_trainer import RLOOTrainer
        from trl_0_11_4.trl.trainer.rloo_config import RLOOConfig
        from trl_0_11_4.trl.trainer.utils import first_true_indices

        seed = _env_int("TWIN_SEED", 0)
        torch.manual_seed(seed)

        reward = SimilarityReward(device="cpu" if device == "cuda" else None)
        reward_validation = block_if_invalid(reward, train_rows)

        # --- policy: 4-bit base + trainable DPO LoRA (identical load to _grpo_stage) ---
        _bnb = _bnb_4bit_config()
        if _bnb is not None:
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME, quantization_config=_bnb, device_map="auto", torch_dtype=torch.bfloat16,
            )
        else:
            # MPS follows bf16_flag with eager attention: bf16+eager is now
            # live-verified crash-free AND byte-identical to fp32 greedy on MPS
            # (only bf16+SDPA stays unsafe, which is why eager remains wired);
            # fp16 only when bf16_flag is False. Reused below for ref_policy.
            _dtype = torch.bfloat16 if bf16_flag else torch.float16
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME, torch_dtype=_dtype, attn_implementation=attn_impl_for_device(device)
            ).to(device)
        policy = PeftModel.from_pretrained(base_model, dpo_save_path, is_trainable=True)
        if _resolve_device() == "cuda" and _env_bool("TWIN_PPO_GRAD_CKPT", True):
            try:
                policy.enable_input_require_grads()
                policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": _grad_ckpt_use_reentrant()})
            except Exception as _gc_err:  # non-fatal
                print(f"[local_pipeline] TRL-RLOO gradient checkpointing not enabled: {_gc_err}")

        # --- ref_policy: a SECOND frozen base (no adapter). Vendored TRL 0.11.4
        # RLOOTrainer has no internal adapter-disable, so KL needs an explicit ref. ---
        if _bnb is not None:
            ref_policy = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME, quantization_config=_bnb, device_map="auto", torch_dtype=torch.bfloat16,
            )
        else:
            ref_policy = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME, torch_dtype=_dtype, attn_implementation=attn_impl_for_device(device)
            ).to(device)
        for _p in ref_policy.parameters():
            _p.requires_grad = False

        # --- dummy reward model: get_reward is monkeypatched below, so this is
        # never really consulted, but it must be a valid nn.Module the trainer can
        # iterate (disable_dropout_in_model) and move to device. ---
        class _DummyRM(nn.Module):
            base_model_prefix = "backbone"

            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(1, 1)
                self.score = nn.Linear(1, 1)

        reward_model = _DummyRM()

        # --- dataset: tokenized queries (same cap as _grpo_stage) + query->label map ---
        ppo_rows = list(build_ppo_dataset(train_rows))
        _max_q = _env_int("TWIN_PPO_MAX_QUERY_TOKENS", 256)
        qtext_to_label: dict[str, str] = {}
        input_ids_list: list[list[int]] = []
        for item in ppo_rows:
            toks = tokenizer.apply_chat_template(
                item["query"], add_generation_prompt=True, tokenize=True, return_tensors="pt",
            )[0]
            if toks.shape[0] > _max_q:
                toks = toks[-_max_q:]
            ids = toks.tolist()
            input_ids_list.append(ids)
            q_text = tokenizer.decode(
                [t for t in ids if t != tokenizer.pad_token_id], skip_special_tokens=True
            )
            qtext_to_label[q_text] = item["label"]
        train_ds = Dataset.from_dict({"input_ids": input_ids_list})

        # --- reward shim: replaces get_reward. Returns (dummy_logits, rewards,
        # sequence_lengths) exactly like the real util, but rewards are our
        # label-based cosine rather than a reward-model score. ---
        def _reward_shim(model, query_responses, pad_token_id, context_length):
            scores = []
            for r_i in range(query_responses.shape[0]):
                seq = query_responses[r_i]
                q_ids = seq[:context_length]
                q_ids = q_ids[q_ids != pad_token_id]
                q_text = tokenizer.decode(q_ids, skip_special_tokens=True)
                resp_ids = seq[context_length:]
                resp_ids = resp_ids[resp_ids != pad_token_id]
                resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
                label = qtext_to_label.get(q_text)
                scores.append(float(reward.score(resp_text, label)) if label is not None else 0.0)
            scores_t = torch.tensor(scores, dtype=torch.float32, device=query_responses.device)
            seq_lengths = (
                first_true_indices(query_responses[:, context_length:] == pad_token_id) - 1 + context_length
            )
            return scores_t.unsqueeze(-1), scores_t, seq_lengths

        _rloo_mod.get_reward = _reward_shim  # bare `get_reward(...)` call sites resolve from module globals

        # --- capture the per-log mean reward trajectory (objective/scores) ---
        reward_series: list[float] = []

        class _RewardTrace(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "objective/scores" in logs:
                    reward_series.append(float(logs["objective/scores"]))

        # --- config: rloo_k=G, ONE unique prompt/update (local_batch_size==rloo_k
        # so local_dataloader_batch_size==1), TRL-default PPO-clip machinery. ---
        G = max(2, _env_int("TWIN_GRPO_GROUP_SIZE", 2))
        episodes = _env_int("TWIN_TRL_RLOO_EPISODES", G * 120)
        cfg = RLOOConfig(
            output_dir=os.path.join(output_dir, "trl_rloo_ckpt"),
            rloo_k=G,
            per_device_train_batch_size=G,
            gradient_accumulation_steps=1,
            num_mini_batches=1,
            num_ppo_epochs=_env_int("TWIN_TRL_RLOO_PPO_EPOCHS", 4),
            total_episodes=episodes,
            learning_rate=_env_float("TWIN_GRPO_LEARNING_RATE", 1e-6),
            kl_coef=_env_float("TWIN_GRPO_BETA", 0.04),
            cliprange=_env_float("TWIN_TRL_RLOO_CLIPRANGE", 0.2),
            whiten_rewards=_env_bool("TWIN_TRL_RLOO_WHITEN", False),
            response_length=_env_int("TWIN_TRL_RLOO_RESP_LEN", 96),
            temperature=_env_float("TWIN_TRL_RLOO_TEMP", 0.7),
            stop_token="eos",
            num_sample_generations=0,
            seed=seed,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            bf16=bool(bf16_flag),
        )

        # Explicit optimizer over the LoRA params. Passing it via `optimizers`
        # makes transformers' create_optimizer short-circuit (its `if self.optimizer
        # is None` guard), sidestepping vendored-TRL-0.11.4-vs-newer-transformers
        # incompatibility: RLOOTrainer.__init__ calls create_optimizer_and_scheduler
        # before the newer Trainer sets self.optimizer_cls_and_kwargs.
        rloo_optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=_env_float("TWIN_GRPO_LEARNING_RATE", 1e-6),
        )

        trainer = RLOOTrainer(
            config=cfg,
            tokenizer=tokenizer,
            policy=policy,
            ref_policy=ref_policy,
            reward_model=reward_model,
            train_dataset=train_ds,
            data_collator=DataCollatorWithPadding(tokenizer),
            callbacks=[_RewardTrace()],
            optimizers=(rloo_optimizer, None),
        )
        trainer.train()

        save_path = os.path.join(output_dir, f"v{version}")
        os.makedirs(save_path, exist_ok=True)
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        unwrapped.save_pretrained(save_path)

        result = {
            "stage": "trl_rloo",
            "adapter_path": save_path,
            "grpo_metrics": {
                "estimator": "trl_rloo",
                "reward_series": reward_series,
                "mean_reward": reward_series[-1] if reward_series else None,
                "group_size": G,
                "total_episodes": episodes,
                "num_ppo_epochs": cfg.num_ppo_epochs,
                "whiten_rewards": cfg.whiten_rewards,
                "reward_validation": reward_validation,
            },
        }
    except Exception as exc:  # noqa: BLE001 - cross-check is a prototype; keep the DPO checkpoint
        tb = traceback.format_exc()
        result["grpo_metrics"] = {
            "grpo_error": f"{type(exc).__name__}: {exc}",
            "grpo_traceback": tb,
        }
        print(f"[local_pipeline] TRL-RLOO stage failed, keeping the DPO checkpoint: {exc!r}")
        print(f"[local_pipeline] TRL-RLOO stage traceback:\n{tb}", flush=True)

    return result


def _spawn_ppo_subprocess(dpo_save_path: str, output_dir: str, version: int, train_rows: list,
                          style_adapter_path: str | None = None) -> dict:
    """Run _ppo_stage in a fresh child process (clean CUDA context) via
    `python -m training.ppo_worker`. Passes the DPO checkpoint + rows through a
    temp JSON config and reads back the JSON result. Returns a dpo-fallback dict
    if the child dies without writing a result (e.g. an uncatchable OOM SIGKILL).
    """
    import subprocess
    import sys
    import tempfile

    cfg = {"dpo_save_path": dpo_save_path, "output_dir": output_dir, "version": version, "rows": train_rows,
           "style_adapter_path": style_adapter_path}
    fd, cfg_path = tempfile.mkstemp(suffix=".ppocfg.json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    res_path = cfg_path + ".result"
    try:
        subprocess.run(
            [sys.executable, "-m", "training.ppo_worker", "--config-file", cfg_path, "--result-file", res_path],
            env={**os.environ},
            check=False,
        )
        with open(res_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001 - never let PPO isolation lose the DPO run
        return {
            "stage": "dpo",
            "adapter_path": dpo_save_path,
            "ppo_metrics": {"ppo_error": f"PPO subprocess produced no result: {exc}"},
        }
    finally:
        for _p in (cfg_path, res_path):
            try:
                os.remove(_p)
            except OSError:
                pass


def _spawn_sft_dpo_subprocess(
    dev_id: str, output_dir: str, version: int, train_rows: list, heldout_rows: list,
    style_rows: list | None = None, warm_start_path: str | None = None,
    style_adapter_path: str | None = None, style_adapter_save_dir: str | None = None
) -> dict:
    """Run _sft_dpo_stage in a fresh child process (clean CUDA context, and
    critically: a process that fully EXITS afterward) via
    `python -m training.sft_dpo_worker`. Passes dev_id/output_dir/version/
    train_rows/heldout_rows through a temp JSON config and reads back the
    JSON result. Mirrors _spawn_ppo_subprocess's temp-file handling exactly,
    EXCEPT failure semantics: there is no adapter below DPO, so a child
    failure here is FATAL and must RAISE, not silently fall back.
    """
    import subprocess
    import sys
    import tempfile

    cfg = {
        "dev_id": dev_id,
        "output_dir": output_dir,
        "version": version,
        "train_rows": train_rows,
        "heldout_rows": heldout_rows,
        "style_rows": style_rows or [],
        "warm_start_path": warm_start_path,
        "style_adapter_path": style_adapter_path,
        "style_adapter_save_dir": style_adapter_save_dir,
    }
    fd, cfg_path = tempfile.mkstemp(suffix=".sftdpocfg.json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    res_path = cfg_path + ".result"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "training.sft_dpo_worker",
                "--config-file",
                cfg_path,
                "--result-file",
                res_path,
            ],
            env={**os.environ},
            check=False,
        )
        if proc.returncode != 0 or not os.path.exists(res_path):
            raise RuntimeError(
                "training.local_pipeline._spawn_sft_dpo_subprocess: SFT+DPO child "
                f"process exited with code {proc.returncode} and produced no result "
                "file. This is fatal -- there is no adapter below DPO to fall back "
                "to, so the whole run fails."
            )
        with open(res_path, encoding="utf-8") as f:
            return json.load(f)
    finally:
        for _p in (cfg_path, res_path):
            try:
                os.remove(_p)
            except OSError:
                pass


def _spawn_multiturn_subprocess(
    dev_id: str, output_dir: str, version: int, adapter_out: str,
    session_filter: list, warm_start_path: str | None = None,
) -> dict:
    """Run the multi-turn pre-stage (`_multiturn_sft_stage`) in a fresh child
    process via `python -m training.multiturn_worker` (quick 261119-0wt), so it
    fully EXITS (releasing GPU memory) before the standard SFT child starts.
    Mirrors _spawn_sft_dpo_subprocess EXCEPT it is NON-FATAL: a child failure
    is logged and returns {"trained": False} so the standard recipe proceeds.
    """
    import subprocess
    import sys
    import tempfile

    cfg = {
        "dev_id": dev_id,
        "output_dir": output_dir,
        "version": version,
        "adapter_out": adapter_out,
        "session_filter": list(session_filter),
        "warm_start_path": warm_start_path,
    }
    fd, cfg_path = tempfile.mkstemp(suffix=".mtcfg.json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    res_path = cfg_path + ".result"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "training.multiturn_worker",
                "--config-file",
                cfg_path,
                "--result-file",
                res_path,
            ],
            env={**os.environ},
            check=False,
        )
        if proc.returncode != 0 or not os.path.exists(res_path):
            print(f"[multiturn] pre-stage child exited with code {proc.returncode} and "
                  "produced no result; non-fatal, standard recipe proceeds", flush=True)
            return {"stage": "multiturn", "trained": False, "reason": "subprocess failed"}
        with open(res_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # never let the pre-stage break a standard run
        print(f"[multiturn] pre-stage spawn failed: {type(exc).__name__}: {exc}", flush=True)
        return {"stage": "multiturn", "trained": False, "reason": "subprocess failed"}
    finally:
        for _p in (cfg_path, res_path):
            try:
                os.remove(_p)
            except OSError:
                pass


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-id", required=True, help="Developer id whose corpus is being trained on")
    parser.add_argument("--config-file", required=True, help="Path to the JSON config file (rows, version, ...)")
    parser.add_argument("--result-file", required=True, help="Path to write the JSON result to")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    with open(args.config_file, encoding="utf-8") as f:
        config = json.load(f)

    result = run(args.dev_id, config)

    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(result, f)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
