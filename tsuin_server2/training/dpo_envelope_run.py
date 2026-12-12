"""DPO envelope-fix training driver (quick task 260831-j7f, extended by
260831-mag for the merge + fresh-rank retry).

A DEDICATED experiment driver -- IMPORTS the shared pieces
(`local_pipeline._load_base_model`, `_bf16_flag_accepted`,
`_grad_ckpt_use_reentrant`, `_resolve_device`, `_lora_config`, `LORA_RANK`,
`LORA_TARGET_MODULES`, `dataset_builder.build_dpo_dataset`,
`rlvr_toolcall_baseline._parse_layer_index`) so they cannot drift, and
MODIFIES none of them.

Two modes, selected by `--merge-adapter`:

WARM-START (j7f's original mode, default, UNCHANGED). Warm-starts DPO on top
of v6 (`--adapter`), restricted to two layers (`--layers`, default `20-21`)
by FREEZING `requires_grad` on every LoRA parameter outside the window --
blocker B6: `local_pipeline._lora_config` (the only place `layers_to_transform`
is set) is called ONLY on the fresh-LoRA branch. Warm-starting a saved adapter
goes through `PeftModel.from_pretrained`, which inherits v6's own all-36-layer
config, so `TWIN_LORA_LAYERS` would be SILENTLY IGNORED on that path. The
restriction is proved after training by a WEIGHT DIFF against v6's own saved
tensors (step 7), not only by the freeze report at setup -- the diff proves
the restriction held THROUGH TRAINING, which the freeze report alone cannot.

Order of operations -- every gate fires before the one after it, and a
failure at any gate makes everything later meaningless:

  1. TEMPLATE GATE (B4), before any GPU work.
  2. Base model load (`local_pipeline._load_base_model`, QLoRA-aware).
  3. Adapter warm-start.
  4. Dataset: `build_dpo_dataset(rows, think_symmetry=False)` (B1),
     passed EXPLICITLY.
  5. DPOConfig + `DPOTrainer(...)` construction, mirroring
     `_sft_dpo_stage`'s shape, `--epochs`/`--lr` overridden from the
     pipeline defaults (see the epochs/lr rationale below).
  5.5. DEPTH FREEZE (B6) -- MUST run AFTER `DPOTrainer(...)` is
     constructed, not as part of step 3. FOUND WHILE RUNNING (verified
     live, not in the plan): when `model` is already a `PeftModel` and no
     `ref_model=` is passed, trl==1.8.0's `DPOTrainer.__init__` calls
     `model.add_adapter("ref", default_config)` to build a frozen
     reference copy -- and that call re-marks EVERY "default"-adapter LoRA
     parameter trainable=True again, silently UNDOING a freeze applied
     before construction. The first full run (see 260831-j7f-SUMMARY.md)
     trained the full 36-layer adapter as a direct result, and its own
     weight-diff gate caught it (`max_abs_delta_outside=0.0011`, correctly
     HARD FAILING) -- see `freeze_outside_window`'s docstring for the
     measured before/after trainable-parameter counts that pinned the
     mechanism.
  6. Train, then save DIRECTLY into `<out-dir>/envelope/` (not nested).
  7. WEIGHT DIFF, post-save -- the depth-restriction proof.
  8. Write `<out-dir>/<run-name>-train-run.json` (default run-name "j7f",
     so this is `j7f-train-run.json` -- ALWAYS written, even on a
     hard-fail, so a failed mechanism check still leaves a debuggable
     artifact on disk; the hard-fail is signalled by a non-zero exit AFTER
     the write, never by silently losing the run's evidence.

MERGE + FRESH-RANK (260831-mag, ADDITIVE, `--merge-adapter`). Coordinator-
verified reason a merge is REQUIRED rather than optional: `TWIN_LORA_RANK`
is read inside `local_pipeline._lora_config()`, which is called at exactly
ONE site -- the fresh-LoRA branch. Warm-start paths use
`PeftModel.from_pretrained`, which inherits the saved adapter's OWN config,
so setting `TWIN_LORA_RANK` while warm-starting from v6 would be SILENTLY
IGNORED and would train r=16 again -- precisely blocker B6's silent-failure
class. So v6 is merged into the frozen base first
(`PeftModel.from_pretrained(base, v6).merge_and_unload()`, the same pattern
`dus_graft.py:341` already uses), and a FRESH r=`--fresh-rank` LoRA is
trained on top of the merged weights via `local_pipeline._lora_config()`'s
normal fresh-LoRA path -- which means `TWIN_LORA_LAYERS` (and the resulting
`layers_to_transform`) apply exactly as they do in production, with NO
freeze hack needed: a fresh LoRA with `layers_to_transform` set has no
parameters outside the window AT ALL, so trl's ref-adapter side effect (the
5.5 freeze problem above) has nothing to re-enable. `assert_trainable_window`
(a PURE, mutation-free assertion) verifies that invariant held rather than
assuming it.

Merge-mode order of operations, inserted between step 1 (template gate) and
step 4 (dataset) above, leaving the warm-start branch completely untouched:

  2m. Base model load (bf16 -- `--merge-adapter` HARD FAILS if 4-bit is
      active; merging a LoRA into 4-bit quantized weights is not faithful,
      and it is also what lets trl's QLoRA in-place bf16 cast fire at all,
      see TWIN_TRAIN_4BIT below).
  3m. Load v6 as a `PeftModel`, clone 5 sampled base-weight tensors
      (`.layers.{0,5,20,21,35}.self_attn.q_proj.weight`), `merge_and_unload()`,
      recompute the same 5 deltas post-merge and HARD FAIL if ANY is exactly
      0.0 (`merge_check`) -- a silently no-op merge would make this a
      train-from-BASE run wearing v6's name and would look entirely normal
      otherwise. Save the merged model AND a FRESH stock tokenizer (NOT this
      driver's own tokenizer object, whose `chat_template` has already been
      overwritten) to `--merged-out`. Two short greedy sanity generations are
      stored verbatim (`merged_sanity_generations`).
  3.5m. `TWIN_LORA_RANK`/`TWIN_LORA_LAYERS` are set in THIS PROCESS'S OWN
      environment only (never a profile or service unit), `_lora_config()`'s
      resolved `LoraConfig` is asserted against the request (r, alpha,
      layers_to_transform, layers_pattern, target_modules -- any mismatch is
      a hard abort, the exact silent-ignore class the merge exists to avoid),
      and `get_peft_model(merged, cfg)` builds the fresh adapter. An INIT
      SNAPSHOT is saved before training -- a fresh LoRA has no v6 tensors to
      diff against, and an r=N tensor cannot be subtracted from an r=16 one,
      so the eventual weight diff is init-vs-trained, not new-vs-v6.
  5.5m. `assert_trainable_window` (pure, no `requires_grad` writes) runs
      AFTER `DPOTrainer(...)` construction, in the same slot the warm-start
      path's freeze occupies -- proving trl's ref-adapter side effect is
      harmless here (there is nothing outside the window for it to
      re-enable), rather than assuming it.
  7m. `compute_fresh_weight_diff` (init vs trained, plus the STRUCTURAL
      `keys_outside_window == []` check -- stronger than the warm-start
      path's "delta is exactly 0.0 outside", because outside the window no
      parameters exist AT ALL) replaces `compute_weight_diff` on this path
      only; the warm-start function is untouched.

`--verify-only` runs ONLY the weight-diff step (pure tensor arithmetic over
two saved `adapter_model.safetensors` files, no model/GPU/training needed)
so a later session can re-check the depth-restriction proof against the
box's saved adapter without spending GPU time -- on EITHER path, selected by
whether `--merge-adapter` is also passed.

EPOCHS/LR RATIONALE (recorded here so the run JSON's `config` block can cite
it verbatim; UNCHANGED for both modes -- 260831-mag holds this fixed
deliberately so a difference cannot be attributed to an LR-schedule change):
only 2 of 36 layers are trainable after the depth restriction, so the
pipeline's own default (1 epoch at 1e-5) would give roughly 30 optimiser
steps on a tiny trainable surface -- a NULL result from that config could not
be distinguished from "did not train long enough to move anything". 3 epochs
at 5e-5 is roughly 100 steps and still sits below the SFT stage's default LR
(1e-4), so it is not an aggressive setting relative to what this pipeline
already runs elsewhere.

    # j7f (warm-start, unchanged):
    cd tsuin_server2 && ./.venv310/bin/python -m training.dpo_envelope_run \\
        --pairs ../.planning/quick/260831-j7f-.../j7f-pairs.json \\
        --adapter /opt/tsuin/data/S2/adapters/v6/v6 \\
        --out-dir ~/out/j7f/adapter --layers 20-21 \\
        --chat-template ../chat_template01.jinja --epochs 3 --lr 5e-5

    # mag (merge + fresh r=4):
    cd tsuin_server2 && ./.venv310/bin/python -m training.dpo_envelope_run \\
        --pairs ../.planning/quick/260831-j7f-.../j7f-pairs.json \\
        --adapter /opt/tsuin/data/S2/adapters/v6/v6 --merge-adapter --fresh-rank 4 \\
        --merged-out ~/out/mag/merged-v6 --out-dir ~/out/mag/adapter --layers 20-21 \\
        --chat-template ../chat_template01.jinja --epochs 3 --lr 5e-5 --run-name mag
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import local_pipeline as _lp  # noqa: E402 - lightweight; heavy ML imports stay inside its functions
from rlvr_toolcall_baseline import _parse_layer_index  # noqa: E402

DEFAULT_LAYERS = "20-21"
DEFAULT_EPOCHS = 3
DEFAULT_LR = 5e-5
DEFAULT_BETA = 0.1

# The five sampled projections used to verify the v6 merge actually changed
# the base weights (260831-mag). All seven LORA_TARGET_MODULES projections
# were adapted by v6 (layers_to_transform: null == all 36 layers), so
# self_attn.q_proj at these five depths is a representative, cheap sample.
MERGE_CHECK_LAYERS = (0, 5, 20, 21, 35)

REFERENCE_MODEL_CAVEAT = (
    "B2: reference log-probs come from disabling the LoRA adapter on this same "
    "PeftModel (local_pipeline.py's DPO stage never passes ref_model=), and this "
    "run warm-starts from v6 -- so 'adapter disabled' means bare base, not v6. "
    "DPO therefore pulls toward base and AWAY from the voice v6 carries. "
    "Deliberately not fixed in this run; voice is scored as a MANDATORY success "
    "criterion in T3 for exactly this reason."
)

MERGE_REFERENCE_CAVEAT = (
    "The DPO reference here is MERGED-V6, not bare base as in j7f: reference "
    "log-probs come from disabling the (fresh) adapter on this same PeftModel, "
    "and the adapter now sits on top of v6's weights merged into the base -- so "
    "'adapter disabled' means merged-v6, not bare base. This is arguably MORE "
    "correct for 'keep the voice, fix the envelope' (j7f's B2 caveat -- DPO "
    "pulling toward base and away from v6's voice -- no longer applies), but "
    "the KL term is NOT the same quantity j7f optimised, so the two runs are "
    "NOT perfectly comparable on that axis. The single-variable claim made by "
    "this run is on RANK ONLY, and explicitly NOT on the reference."
)


def _parse_layers(raw: str) -> list[int]:
    """Same two syntaxes `local_pipeline._lora_layers` accepts: '20-21'
    (inclusive range) or '20,21' (explicit list). Notation parity matters --
    T3 re-verifies against this exact window."""
    raw = raw.strip()
    if "-" in raw and "," not in raw:
        lo, hi = (int(x) for x in raw.split("-", 1))
        if lo > hi:
            raise ValueError(f"--layers={raw!r} is inverted")
        return list(range(lo, hi + 1))
    return [int(x) for x in raw.split(",") if x.strip()]


def _sha256_of(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- 1. template gate (B4) --------------------------------------------------


def template_gate(tokenizer, first_pair: dict) -> str:
    """Render `messages[0:2]` two ways and ABORT on any byte difference:

    (a) as TRL's DPOTrainer._prepare_dataset.tokenize_fn actually renders it
        -- `apply_chat_template(..., add_generation_prompt=True,
        tokenize=False)`, no `enable_thinking` kwarg (TRL never passes one),
        on the pair's OWN prompt (which carries `NO_THINK_MARKER` appended
        to the system turn -- see `dpo_envelope_pairs.py`).
    (b) as the eval harness renders it -- the SAME task's marker-FREE corpus
        prompt (`rlvr_toolcall_corpus.build_prompt`), with
        `enable_thinking=False` passed explicitly.

    Returns render (a) so the caller can store it verbatim in the run JSON.
    """
    from rlvr_toolcall_corpus import ALL_TASKS, build_prompt

    task = next(t for t in ALL_TASKS if t.id == first_pair["task_id"])

    marker_prompt = first_pair["messages"][0:2]
    render_a = tokenizer.apply_chat_template(
        marker_prompt, tokenize=False, add_generation_prompt=True)

    eval_prompt = build_prompt(task)
    render_b = tokenizer.apply_chat_template(
        eval_prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    if render_a != render_b:
        print("[dpo-envelope] TEMPLATE GATE FAILED -- renders differ", flush=True)
        print("--- render (a): TRL path (pair's own prompt, no enable_thinking kwarg) ---")
        print(render_a)
        print("--- render (b): eval-harness path (marker-free prompt, enable_thinking=False) ---")
        print(render_b)
        raise SystemExit(
            "[dpo-envelope] ABORT: training would render a DIFFERENT prompt than eval scores. "
            "No GPU work has been touched."
        )
    print("[dpo-envelope] template gate PASSED (byte-identical render, "
          f"task_id={first_pair['task_id']})", flush=True)
    return render_a


# --- 3. depth freeze (B6, warm-start path only) -----------------------------
#
# FOUND WHILE RUNNING (not in the plan, verified live on tsuin-s2 before
# trusting it): freezing BEFORE `DPOTrainer(...)` is constructed is NOT
# enough. When `model` is already a `PeftModel` and no `ref_model=` is
# passed, trl==1.8.0's `DPOTrainer.__init__` calls
# `model.add_adapter("ref", default_config)` to create a frozen reference
# copy of the adapter -- and that call re-runs PEFT's trainable-marking
# logic, which sets `requires_grad=True` on EVERY "default"-adapter LoRA
# parameter again, silently undoing a freeze applied beforehand. Measured
# live: `trainable_lora_params` went from 1,679,360 (the 20-21 window) to
# 30,228,480 (the FULL 36-layer "default" adapter) the instant
# `DPOTrainer(...)` was constructed, with zero code between the two
# measurements other than that one call. The first full training run (see
# 260831-j7f-SUMMARY.md) trained the whole adapter as a result and its
# weight diff caught it (`max_abs_delta_outside=0.0011`, correctly HARD
# FAILING per this module's own gate) -- the mechanism-verification design
# did exactly its job.
#
# FIX: freeze AFTER `DPOTrainer(...)` is constructed, immediately before
# `.train()`, and SCOPE it to the "default" adapter's parameters only.
# `model.named_parameters()` carries every parameter under EVERY adapter
# name once "ref" exists (`...lora_A.default.weight` AND
# `...lora_A.ref.weight`), and an adapter-unscoped freeze that matches on
# `"lora_" in name` alone would ALSO flip "ref"'s window-layer parameters to
# trainable -- corrupting the one thing DPO's reference log-probs must
# never move. `_lora_adapter_of` recovers the adapter-name segment so this
# function only ever touches "default"'s parameters, leaving "ref" (or any
# other non-"default" adapter) exactly as trl set it.
#
# 260831-mag's MERGE path does not need this hack at all: a FRESH LoRA
# built with `layers_to_transform` has no parameters outside the window in
# the first place, so there is nothing for trl's ref-adapter creation to
# re-enable. `assert_trainable_window` below verifies that invariant rather
# than assuming it.


def _lora_adapter_of(name: str) -> str | None:
    """The PEFT adapter-name segment of a LoRA parameter name (the part
    between `lora_A`/`lora_B` and the trailing `weight`/`bias`), or None if
    the name has no such segment at all (defensive -- not observed in
    practice; PEFT names even a single/original adapter "default")."""
    parts = name.split(".")
    for marker in ("lora_A", "lora_B"):
        if marker in parts:
            i = parts.index(marker)
            if i + 1 < len(parts):
                candidate = parts[i + 1]
                if candidate not in ("weight", "bias"):
                    return candidate
    return None


def freeze_outside_window(model, layers: list[int]) -> dict:
    """Freeze `requires_grad` on every "default"-adapter `lora_` parameter
    whose layer index is NOT in `layers`. Parameters under any OTHER
    adapter name (e.g. trl's "ref" reference copy) are never touched --
    see the module-level note above for why that scoping is load-bearing,
    not incidental. HARD FAILS (raises) if zero parameters end up
    trainable, if any trainable parameter sits outside the window, or if
    any parameter with an unparseable layer index is left trainable --
    each of these would silently produce a plausible-looking run that
    trained nothing, or trained the wrong thing.

    MUST be called AFTER the `DPOTrainer` that will train `model` has
    already been constructed -- see the module-level note. WARM-START PATH
    ONLY -- the merge path uses `assert_trainable_window` instead, which
    mutates nothing because a fresh depth-restricted LoRA needs no freeze."""
    window = set(layers)
    trainable_params = 0
    frozen_params = 0
    skipped_non_default = 0
    outside_but_trainable: list[str] = []
    unparseable_but_trainable: list[str] = []

    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        adapter_name = _lora_adapter_of(name)
        if adapter_name is not None and adapter_name != "default":
            skipped_non_default += 1
            continue

        idx = _parse_layer_index(name)
        param.requires_grad = idx is not None and idx in window

        if param.requires_grad:
            trainable_params += param.numel()
            if idx is None:
                unparseable_but_trainable.append(name)
            elif idx not in window:
                outside_but_trainable.append(name)
        else:
            frozen_params += param.numel()

    if trainable_params == 0:
        raise RuntimeError(
            f"[dpo-envelope] depth freeze produced ZERO trainable LoRA parameters for "
            f"window {sorted(window)} -- this run would train nothing while logging normally."
        )
    if outside_but_trainable:
        raise RuntimeError(
            f"[dpo-envelope] {len(outside_but_trainable)} trainable LoRA parameter(s) sit "
            f"OUTSIDE window {sorted(window)}: {outside_but_trainable[:5]}"
        )
    if unparseable_but_trainable:
        raise RuntimeError(
            f"[dpo-envelope] {len(unparseable_but_trainable)} trainable LoRA parameter(s) "
            f"have no parseable '.layers.<N>.' index: {unparseable_but_trainable[:5]}"
        )

    print(f"[dpo-envelope] trainable_lora_layers={sorted(window)} "
          f"trainable_lora_params={trainable_params} frozen_lora_params={frozen_params} "
          f"skipped_non_default_adapter_params={skipped_non_default}",
          flush=True)
    return {
        "trainable_lora_layers": sorted(window),
        "trainable_lora_params": trainable_params,
        "frozen_lora_params": frozen_params,
        "skipped_non_default_adapter_params": skipped_non_default,
    }


def assert_trainable_window(model, layers: list[int]) -> dict:
    """PURE ASSERTION -- mutates NO `requires_grad` anywhere (unlike
    `freeze_outside_window`, this function never assigns to
    `param.requires_grad`). MERGE PATH ONLY.

    A fresh LoRA built with `layers_to_transform=layers` has, by
    construction, no parameters outside the window at all -- there is
    nothing for trl==1.8.0's ref-adapter creation (see
    `freeze_outside_window`'s docstring: measured 1,679,360 -> 30,228,480
    trainable params on the WARM-START path) to re-enable here. This
    function VERIFIES that invariant held through `DPOTrainer(...)`
    construction rather than assuming it.

    Scopes to "default"-adapter LoRA parameters via `_lora_adapter_of`, same
    as `freeze_outside_window`. RAISES if zero are trainable, if any
    trainable parameter's layer index is outside `layers`, or if any
    trainable parameter has an unparseable index. Returns the SAME report
    shape `freeze_outside_window` returns so the run-JSON schema stays
    identical between the warm-start and merge paths.

    MUST be called AFTER the `DPOTrainer` that will train `model` has
    already been constructed -- the same slot `freeze_outside_window`
    occupies on the warm-start path -- so this proves trl's ref-adapter
    side effect is harmless here rather than assuming it."""
    window = set(layers)
    trainable_params = 0
    frozen_params = 0
    skipped_non_default = 0
    outside_but_trainable: list[str] = []
    unparseable_but_trainable: list[str] = []

    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        adapter_name = _lora_adapter_of(name)
        if adapter_name is not None and adapter_name != "default":
            skipped_non_default += 1
            continue

        idx = _parse_layer_index(name)
        if param.requires_grad:
            trainable_params += param.numel()
            if idx is None:
                unparseable_but_trainable.append(name)
            elif idx not in window:
                outside_but_trainable.append(name)
        else:
            frozen_params += param.numel()

    if trainable_params == 0:
        raise RuntimeError(
            f"[dpo-envelope] assert_trainable_window: ZERO trainable LoRA parameters for "
            f"window {sorted(window)} -- this run would train nothing while logging normally."
        )
    if outside_but_trainable:
        raise RuntimeError(
            f"[dpo-envelope] assert_trainable_window: {len(outside_but_trainable)} trainable "
            f"LoRA parameter(s) sit OUTSIDE window {sorted(window)}: {outside_but_trainable[:5]}"
        )
    if unparseable_but_trainable:
        raise RuntimeError(
            f"[dpo-envelope] assert_trainable_window: {len(unparseable_but_trainable)} trainable "
            f"LoRA parameter(s) have no parseable '.layers.<N>.' index: "
            f"{unparseable_but_trainable[:5]}"
        )

    print(f"[dpo-envelope] assert_trainable_window OK (pure, no mutation): "
          f"trainable_lora_layers={sorted(window)} trainable_lora_params={trainable_params} "
          f"frozen_lora_params={frozen_params} "
          f"skipped_non_default_adapter_params={skipped_non_default}", flush=True)
    return {
        "trainable_lora_layers": sorted(window),
        "trainable_lora_params": trainable_params,
        "frozen_lora_params": frozen_params,
        "skipped_non_default_adapter_params": skipped_non_default,
    }


# --- 7. weight diff (the depth-restriction proof) --------------------------


def compute_weight_diff(v6_adapter_dir: str, new_adapter_dir: str, layers: list[int]) -> dict:
    """Pure tensor arithmetic over the two saved `adapter_model.safetensors`
    files -- no model, no GPU. This is what makes `--verify-only` possible.
    WARM-START PATH ONLY -- diffs the new adapter against v6's OWN tensors,
    which only makes sense when both are the same rank (inherited via
    warm-start). See `compute_fresh_weight_diff` for the merge path."""
    import torch
    from safetensors import safe_open

    def _load_tensors(directory: str) -> dict:
        path = Path(directory) / "adapter_model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(
                f"[dpo-envelope] {path} does not exist -- adapter not saved where expected "
                "(the v6-vs-v6/v6 nesting trap: check the adapter files land DIRECTLY in "
                "the given directory, not a subdirectory of it)."
            )
        tensors = {}
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors

    v6_tensors = _load_tensors(v6_adapter_dir)
    new_tensors = _load_tensors(new_adapter_dir)

    window = set(layers)
    common_keys = sorted(set(v6_tensors) & set(new_tensors))
    lora_keys = [k for k in common_keys if "lora_" in k]

    max_in_window = 0.0
    max_outside = 0.0
    for key in lora_keys:
        idx = _parse_layer_index(key)
        delta = (new_tensors[key].float() - v6_tensors[key].float()).abs().max().item()
        if idx is not None and idx in window:
            max_in_window = max(max_in_window, delta)
        else:
            max_outside = max(max_outside, delta)

    result = {
        "weight_diff_layers": sorted(window),
        "max_abs_delta_in_window": max_in_window,
        "max_abs_delta_outside": max_outside,
        "compared_lora_keys": len(lora_keys),
        "missing_in_new_adapter": sorted(set(v6_tensors) - set(new_tensors)),
        "missing_in_v6_adapter": sorted(set(new_tensors) - set(v6_tensors)),
    }
    print(f"[dpo-envelope] weight_diff_layers={sorted(window)} "
          f"max_abs_delta={max_in_window:.6g} max_abs_delta_outside={max_outside:.6g}", flush=True)
    return result


def _assert_weight_diff_ok(diff: dict) -> list[str]:
    """Returns a list of hard-fail messages (empty == OK). Never raises --
    the caller decides when/whether to abort so the diagnostic can still be
    written to disk first. WARM-START PATH ONLY."""
    failures = []
    if diff["max_abs_delta_in_window"] == 0.0:
        failures.append(
            f"max_abs_delta_in_window=0.0 at layers {diff['weight_diff_layers']} -- "
            "DID-NOT-TRAIN: the depth-restricted window never moved"
        )
    if diff["max_abs_delta_outside"] != 0.0:
        failures.append(
            f"max_abs_delta_outside={diff['max_abs_delta_outside']} (must be exactly 0.0) -- "
            "the depth restriction LEAKED outside the trained window"
        )
    return failures


def compute_fresh_weight_diff(init_dir: str, trained_dir: str, layers: list[int]) -> dict:
    """Pure tensor arithmetic over two saved `adapter_model.safetensors`
    files -- an INIT snapshot (the fresh LoRA, pre-training) vs the TRAINED
    adapter. No model, no GPU, so `--verify-only --merge-adapter` can
    re-check this without spending GPU time. MERGE PATH ONLY.

    Unlike `compute_weight_diff` (which diffs a NEW adapter's tensors
    against v6's saved ones -- impossible here, since v6 is r=16 and this
    adapter is r=`--fresh-rank`, and an r=4 tensor cannot be subtracted from
    an r=16 one), this function diffs a fresh adapter against its OWN
    pre-training snapshot, and adds a STRUCTURAL check
    (`keys_outside_window`) that is STRONGER than `compute_weight_diff`'s
    "delta is exactly 0.0 outside": a fresh LoRA built with
    `layers_to_transform` has NO PARAMETERS AT ALL outside the window, so
    `keys_outside_window` must be an EMPTY list, not merely a list of
    zero-delta keys."""
    from safetensors import safe_open

    def _load_tensors(directory: str) -> dict:
        path = Path(directory) / "adapter_model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(
                f"[dpo-envelope] {path} does not exist -- adapter not saved where expected "
                "(the v6-vs-v6/v6 nesting trap: check the adapter files land DIRECTLY in "
                "the given directory, not a subdirectory of it)."
            )
        tensors = {}
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors

    init_tensors = _load_tensors(init_dir)
    trained_tensors = _load_tensors(trained_dir)

    window = set(layers)
    init_keys = set(init_tensors)
    trained_keys = set(trained_tensors)
    common_keys = sorted(init_keys & trained_keys)
    lora_keys = [k for k in common_keys if "lora_" in k]

    keys_outside_window: list[str] = []
    keys_unparseable: list[str] = []
    max_in_window = 0.0
    for key in lora_keys:
        idx = _parse_layer_index(key)
        if idx is None:
            keys_unparseable.append(key)
            continue
        if idx not in window:
            keys_outside_window.append(key)
            continue
        delta = (trained_tensors[key].float() - init_tensors[key].float()).abs().max().item()
        max_in_window = max(max_in_window, delta)

    result = {
        "weight_diff_layers": sorted(window),
        "max_abs_delta_in_window": max_in_window,
        "keys_outside_window": keys_outside_window,
        "keys_unparseable": keys_unparseable,
        "compared_lora_keys": len(lora_keys),
        "missing_in_trained": sorted(init_keys - trained_keys),
        "missing_in_init": sorted(trained_keys - init_keys),
    }
    print(f"[dpo-envelope] fresh weight_diff_layers={sorted(window)} "
          f"max_abs_delta_in_window={max_in_window:.6g} "
          f"keys_outside_window={len(keys_outside_window)} "
          f"keys_unparseable={len(keys_unparseable)}", flush=True)
    return result


def _assert_fresh_weight_diff_ok(diff: dict) -> list[str]:
    """Returns a list of hard-fail messages (empty == OK). Never raises.
    MERGE PATH ONLY."""
    failures = []
    if diff["max_abs_delta_in_window"] == 0.0:
        failures.append(
            f"max_abs_delta_in_window=0.0 at layers {diff['weight_diff_layers']} -- "
            "DID-NOT-TRAIN: the depth-restricted window never moved"
        )
    if diff["keys_outside_window"]:
        failures.append(
            f"keys_outside_window is non-empty ({len(diff['keys_outside_window'])} keys) -- "
            "a fresh LoRA with layers_to_transform should have NO parameters outside the "
            f"window at all: {diff['keys_outside_window'][:5]}"
        )
    return failures


# --- merge helpers (260831-mag) ---------------------------------------------


def _find_module(model, name_suffix: str):
    """The single submodule whose fully-qualified name ends with
    `name_suffix` (e.g. 'layers.20.self_attn.q_proj'). Raises if the match
    is not exactly one -- an ambiguous or missing match would silently
    sample the wrong tensor for the merge-verification check."""
    matches = [(n, m) for n, m in model.named_modules() if n.endswith(name_suffix)]
    if len(matches) != 1:
        raise RuntimeError(
            f"[dpo-envelope] expected exactly one module ending with {name_suffix!r}, "
            f"found {len(matches)}: {[n for n, _ in matches]}"
        )
    return matches[0][1]


def _zero_delta_layers(merge_check: dict) -> list[int]:
    """Pure helper: the sampled layer indices (from `MERGE_CHECK_LAYERS`)
    whose `merge_check` delta is exactly 0.0. Split out from
    `merge_v6_into_base` so the no-op detector is testable without a real
    model -- a synthetic `merge_check` dict is enough."""
    return [idx for idx in MERGE_CHECK_LAYERS
            if merge_check.get(f"layer_{idx}_max_abs_delta") == 0.0]


def merge_v6_into_base(base_model, v6_adapter_dir: str):
    """`PeftModel.from_pretrained(base, v6).merge_and_unload()` -- the same
    pattern `dus_graft.py:341` already uses. Verifies the merge actually
    changed weights (not a silent no-op) by sampling
    `.layers.{N}.self_attn.q_proj.weight` at `MERGE_CHECK_LAYERS` before and
    after: all seven LORA_TARGET_MODULES projections were adapted by v6
    (`layers_to_transform: null` == all 36 layers), so q_proj at five
    spread-out depths is a representative, cheap sample. HARD FAILS if ANY
    sampled delta is exactly 0.0 -- a no-op merge would make this a
    train-from-BASE run wearing v6's name, and would look entirely normal
    in the rest of the log.

    Returns `(merged_model, merge_check)`."""
    from peft import PeftModel

    print(f"[dpo-envelope] merge mode: loading v6 adapter from {v6_adapter_dir} to merge "
          "into base", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, v6_adapter_dir)

    pre_merge_clones = {}
    for idx in MERGE_CHECK_LAYERS:
        module = _find_module(peft_model, f"layers.{idx}.self_attn.q_proj")
        base_layer = getattr(module, "base_layer", module)
        pre_merge_clones[idx] = base_layer.weight.detach().clone().to("cpu")

    merged = peft_model.merge_and_unload()

    merge_check: dict = {"v6_adapter": v6_adapter_dir, "sampled_layers": list(MERGE_CHECK_LAYERS)}
    for idx in MERGE_CHECK_LAYERS:
        module = _find_module(merged, f"layers.{idx}.self_attn.q_proj")
        post_weight = module.weight.detach().clone().to("cpu")
        delta = (post_weight.float() - pre_merge_clones[idx].float()).abs().max().item()
        merge_check[f"layer_{idx}_max_abs_delta"] = delta
        print(f"[dpo-envelope] merge_check layer_{idx}_max_abs_delta={delta:.6g}", flush=True)

    zero_deltas = _zero_delta_layers(merge_check)
    if zero_deltas:
        raise SystemExit(
            f"[dpo-envelope] ABORT: MERGE NO-OP DETECTED at sampled layer(s) {zero_deltas} -- "
            "delta is exactly 0.0, meaning the base weights did not change. A silently "
            "no-opping merge would make this a train-from-BASE run wearing v6's name and "
            "would look entirely normal otherwise. No GPU training time has been spent."
        )

    print("[dpo-envelope] merge verified: all sampled layers show nonzero delta.", flush=True)
    return merged, merge_check


def generate_sanity_completions(model, tokenizer, rows: list[dict], n: int = 2) -> list[dict]:
    """2 short greedy completions from `model` on prompts taken from the
    pairs file's own rendered prompts (`rows[i]["messages"][0:2]`), so a
    human can see the merged model still sounds like the twin. Stored
    verbatim under `merged_sanity_generations`."""
    import torch

    model.eval()
    generations = []
    for row in rows[:n]:
        messages = row["messages"][0:2]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        completion = tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        generations.append({
            "task_id": row["task_id"],
            "prompt": rendered,
            "completion": completion,
        })
        print(f"[dpo-envelope] sanity generation task_id={row['task_id']} "
              f"completion={completion[:200]!r}", flush=True)
    return generations


def build_fresh_lora_model(merged_model, fresh_rank: int, layers_arg: str, layers: list[int]):
    """Sets `TWIN_LORA_RANK`/`TWIN_LORA_LAYERS` in THIS PROCESS'S OWN
    environment (never a profile or service unit -- printed so that's
    auditable), calls `local_pipeline._lora_config()` (the fresh-LoRA
    branch, the only place `layers_to_transform` is honoured), and asserts
    the resolved config matches the request EXACTLY. Any mismatch is a hard
    abort -- this is the exact silent-ignore class (TWIN_LORA_RANK/LAYERS
    inherited or ignored) that made the merge necessary in the first place,
    and it must not survive into the run designed to avoid it.

    Returns `(model, lora_config_log_line)`."""
    from peft import get_peft_model

    os.environ["TWIN_LORA_RANK"] = str(fresh_rank)
    os.environ["TWIN_LORA_LAYERS"] = layers_arg
    print(f"[dpo-envelope] set TWIN_LORA_RANK={fresh_rank} TWIN_LORA_LAYERS={layers_arg} "
          "(this driver process's own environment only)", flush=True)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lora_cfg = _lp._lora_config()
    captured = buf.getvalue()
    for line in captured.splitlines():
        print(line, flush=True)

    lora_config_log_line = next(
        (line for line in captured.splitlines() if line.startswith("[lora] layers_to_transform=")),
        None,
    )
    if lora_config_log_line is None:
        raise SystemExit(
            "[dpo-envelope] ABORT: _lora_config() did not emit a "
            "'[lora] layers_to_transform=' line -- TWIN_LORA_LAYERS did not take. This is "
            "exactly the silent-ignore class the merge exists to avoid."
        )

    expected_alpha = 2 * fresh_rank
    expected_targets = set(_lp.LORA_TARGET_MODULES)
    mismatches = []
    if lora_cfg.r != fresh_rank:
        mismatches.append(f"r={lora_cfg.r} expected {fresh_rank}")
    if lora_cfg.lora_alpha != expected_alpha:
        mismatches.append(f"lora_alpha={lora_cfg.lora_alpha} expected {expected_alpha}")
    if sorted(lora_cfg.layers_to_transform or []) != sorted(layers):
        mismatches.append(
            f"layers_to_transform={lora_cfg.layers_to_transform} expected {sorted(layers)}")
    if lora_cfg.layers_pattern != "layers":
        mismatches.append(f"layers_pattern={lora_cfg.layers_pattern!r} expected 'layers'")
    if set(lora_cfg.target_modules) != expected_targets:
        mismatches.append(
            f"target_modules={sorted(lora_cfg.target_modules)} expected {sorted(expected_targets)}")
    if mismatches:
        raise SystemExit(
            "[dpo-envelope] ABORT: _lora_config() did not resolve as requested -- "
            + "; ".join(mismatches)
            + ". This is the exact silent-ignore class (rank/layers inherited or ignored) "
              "that made the merge necessary in the first place, and it must not survive "
              "into the run designed to avoid it."
        )

    model = get_peft_model(merged_model, lora_cfg)
    return model, lora_config_log_line


# --- schedule wiring + provenance (260831-ora, ADDITIVE) -------------------
#
# T-ora-01: three things this sweep depends on that nothing previously
# proved: that the schedule (--epochs/--lr) actually reaches DPOConfig, that
# a requested rank produces the expected trainable surface (BEFORE train()
# is called, not read back after), and that two arms on two different boxes
# started from the same merged weights. All three are additive -- j7f's and
# mag's own command lines and defaults are unchanged (see the regression
# test in test_dpo_envelope_schedule.py).


def _build_dpo_kwargs(args, out_dir: Path, bf16_flag: bool, use_reentrant: bool) -> dict:
    """Pure extraction of the dict `main()` builds for `DPOConfig(**...)` --
    NO behaviour change from what main() constructed inline before this task.
    Its only purpose is to let a GPU-free test prove `--epochs`/`--lr` reach
    `num_train_epochs`/`learning_rate` without touching a model, a dataset or
    a GPU. `out_dir`, `bf16_flag` and `use_reentrant` are passed in explicitly
    (rather than re-derived here) so the function has no hidden dependency on
    process state a test would otherwise have to fake."""
    dpo_kwargs: dict = dict(
        output_dir=str(Path(out_dir) / "_dpo_trainer_scratch"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        learning_rate=args.lr,
        max_grad_norm=1.0,
        num_train_epochs=args.epochs,
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant},
        max_length=1500,
        beta=args.beta,
        seed=42,
    )
    if bf16_flag:
        dpo_kwargs["bf16"] = True
    return dpo_kwargs


# The measured, per-rank trainable-parameter constant for a fresh LoRA at
# EXACTLY the [20, 21] window over local_pipeline.LORA_TARGET_MODULES's seven
# projections: j7f's r=16 run reported trainable_lora_params=1,679,360 and
# mag's r=4 run reported 419,840 -- both divide by rank to exactly 104,960.
# LoRA params are linear in rank (each projection contributes
# rank * (in_features + out_features)), so this constant is MEASURED for this
# specific shape, not a general formula -- callers passing a different window
# or target-module set get None (skip the check, print why) rather than a
# silently wrong number.
_MEASURED_PARAMS_PER_RANK_AT_20_21 = 104_960


def expected_trainable_lora_params(
    rank: int, layers: list[int], target_modules,
) -> int | None:
    """Returns `rank * 104_960` ONLY when `layers` is exactly `[20, 21]` and
    `target_modules` is exactly `local_pipeline.LORA_TARGET_MODULES`'s set --
    the shape this constant was measured from (j7f r=16 -> 1,679,360; mag
    r=4 -> 419,840). Returns None (skip the check, print why) for any other
    window or narrowed target set, so this never asserts a number that was
    not actually measured for that shape."""
    if sorted(layers) != [20, 21]:
        return None
    if set(target_modules) != set(_lp.LORA_TARGET_MODULES):
        return None
    return rank * _MEASURED_PARAMS_PER_RANK_AT_20_21


def hash_merged_dir(path: str | Path) -> dict:
    """sha256 of every `*.safetensors` shard and `*.index.json` in a saved
    merged-model directory, PLUS a `combined_sha256` over the sorted
    `name:sha256` lines -- what makes "both arms started from the same
    merged-v6" a CHECKED fact across two machines rather than an assumption
    about bf16-merge determinism. Independent of directory-listing order
    (files are sorted by name before hashing). Never a gate -- a mismatch
    across boxes is reported, not failed."""
    directory = Path(path)
    candidates = sorted(directory.glob("*.safetensors")) + sorted(directory.glob("*.index.json"))
    files = []
    for f in candidates:
        files.append({
            "name": f.name,
            "size": f.stat().st_size,
            "sha256": _sha256_of(str(f)),
        })
    files.sort(key=lambda entry: entry["name"])
    lines = "\n".join(f"{entry['name']}:{entry['sha256']}" for entry in files)
    combined = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    return {"files": files, "combined_sha256": combined}


def _resolve_local_source_sha() -> str:
    """Fallback chain: `DPO_ENVELOPE_LOCAL_SOURCE_SHA` (the generic name both
    ora drivers export) first, then `J7F_LOCAL_SOURCE_SHA` (j7f's original,
    still exported by that run-script) for backward compatibility, then
    `UNKNOWN`. Fixes mag's provenance miss: mag's driver exported
    `MAG_LOCAL_SOURCE_SHA`, which neither name here recognises -- so mag's
    own recorded `local_source_sha` correctly STAYS `UNKNOWN` (mag's failure
    mode is pinned as understood, not silently papered over by this fix)."""
    for env_name in ("DPO_ENVELOPE_LOCAL_SOURCE_SHA", "J7F_LOCAL_SOURCE_SHA"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return "UNKNOWN"


# --- top level ---------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    """Factored out so tests can parse a fixed argv (e.g. j7f's own exact
    command line) and assert on the resolved defaults without running
    `main()`'s file/model I/O."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", help="j7f-pairs.json (required unless --verify-only)")
    ap.add_argument("--adapter", required=True,
                    help="v6 adapter dir -- warm-started from directly, or merged into base "
                         "first when --merge-adapter is set")
    ap.add_argument("--out-dir", required=True,
                    help="adapter files saved DIRECTLY into <out-dir>/envelope/")
    ap.add_argument("--layers", default=DEFAULT_LAYERS)
    ap.add_argument("--chat-template", help="path to chat_template01.jinja (required unless "
                                            "--verify-only)")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--beta", type=float, default=DEFAULT_BETA)
    ap.add_argument("--verify-only", action="store_true",
                    help="run ONLY the post-save weight diff against an already-trained "
                         "<out-dir>/envelope -- no GPU, no model, no training")
    # 260831-mag additions -- ALL default to j7f's existing warm-start behaviour.
    ap.add_argument("--merge-adapter", action="store_true",
                    help="merge --adapter into the base and train a FRESH LoRA instead of "
                         "warm-starting (260831-mag)")
    ap.add_argument("--fresh-rank", type=int, default=None,
                    help="LoRA rank for the fresh adapter; only valid with --merge-adapter; "
                         "default local_pipeline.LORA_RANK")
    ap.add_argument("--merged-out", default=None,
                    help="dir to save the merged base model + stock tokenizer; REQUIRED with "
                         "--merge-adapter")
    ap.add_argument("--run-name", default="j7f",
                    help="run JSON is written as <out-dir>/<run-name>-train-run.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    if args.fresh_rank is not None and not args.merge_adapter:
        ap.error("--fresh-rank is only valid with --merge-adapter")
    if args.merge_adapter and not args.merged_out:
        ap.error("--merged-out is required with --merge-adapter")

    fresh_rank = args.fresh_rank if args.fresh_rank is not None else _lp.LORA_RANK

    layers = _parse_layers(args.layers)
    out_dir = Path(args.out_dir)
    adapter_out = out_dir / "envelope"
    init_dir = out_dir / "init"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    if args.verify_only:
        if args.merge_adapter:
            diff = compute_fresh_weight_diff(str(init_dir), str(adapter_out), layers)
            print(json.dumps(diff, indent=2))
            failures = _assert_fresh_weight_diff_ok(diff)
        else:
            diff = compute_weight_diff(args.adapter, str(adapter_out), layers)
            print(json.dumps(diff, indent=2))
            failures = _assert_weight_diff_ok(diff)
        if failures:
            print("\n[dpo-envelope] HARD FAIL (verify-only):")
            for msg in failures:
                print(f"  - {msg}")
            return 1
        print("\n[dpo-envelope] verify-only: weight diff OK.")
        return 0

    if not args.pairs or not args.chat_template:
        ap.error("--pairs and --chat-template are required unless --verify-only")

    if args.merge_adapter:
        # HARD FAIL before any model load if 4-bit is active: merging a LoRA
        # into 4-bit quantized weights is not faithful, AND it is what lets
        # trl's QLoRA in-place bf16 cast (j7f's bug 3) fire in the first
        # place -- see the module docstring and TWIN_TRAIN_4BIT's own use
        # below.
        if _lp._bnb_4bit_config() is not None:
            raise SystemExit(
                "[dpo-envelope] ABORT: --merge-adapter requires TWIN_TRAIN_4BIT=false. "
                "Merging a LoRA into 4-bit quantized weights is not faithful, and trl's "
                "QLoRA in-place bf16 cast (j7f's bug 3) fires on any quantized model -- "
                "both would corrupt the merge this run depends on. No GPU work has been "
                "touched."
            )
        # HARD FAIL if TWIN_LORA_TARGET_MODULES is set -- a silently narrowed
        # target set would confound the rank comparison this run exists to
        # make cleanly.
        if os.environ.get("TWIN_LORA_TARGET_MODULES", "").strip():
            raise SystemExit(
                "[dpo-envelope] ABORT: TWIN_LORA_TARGET_MODULES is set in the environment -- "
                "a narrowed target-module set would confound the rank comparison this run "
                "is designed to make cleanly. Unset it before running with --merge-adapter."
            )

    pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    rows = pairs_data["pairs"]
    manifest = pairs_data["manifest"]
    if not rows:
        raise RuntimeError(f"[dpo-envelope] {args.pairs} carries zero pairs -- nothing to train on")
    pairs_sha256 = _sha256_of(args.pairs)

    from transformers import AutoTokenizer, set_seed

    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = Path(args.chat_template).read_text(encoding="utf-8")
    print(f"[dpo-envelope] chat template: {args.chat_template}", flush=True)

    # 1. TEMPLATE GATE -- before any GPU work.
    rendered_first_prompt = template_gate(tokenizer, rows[0])

    # 2. base model.
    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[dpo-envelope] device={device} bf16={bf16_flag} "
          f"TWIN_TRAIN_4BIT={os.environ.get('TWIN_TRAIN_4BIT', '1 (default)')} "
          f"mode={'merge_fresh_lora' if args.merge_adapter else 'warm_start'}", flush=True)
    base_model = _lp._load_base_model(device)

    merge_check = None
    merged_sanity_generations = None
    lora_config_log_line = None
    merged_out_dir = None

    if args.merge_adapter:
        # 3m. merge v6 into base, verified.
        merged, merge_check = merge_v6_into_base(base_model, args.adapter)

        # save merged model + a FRESH stock tokenizer (not this driver's own
        # tokenizer object, whose chat_template has already been overwritten
        # with chat_template01.jinja -- both eval harnesses call
        # AutoTokenizer.from_pretrained(<base-model>) and apply
        # --chat-template themselves).
        merged_out_dir = Path(args.merged_out)
        merged_out_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_out_dir))
        stock_tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
        stock_tokenizer.save_pretrained(str(merged_out_dir))
        print(f"[dpo-envelope] merged model + stock tokenizer saved to {merged_out_dir}",
              flush=True)

        merged_sanity_generations = generate_sanity_completions(merged, tokenizer, rows, n=2)

        # 3.5m. fresh r=--fresh-rank LoRA at the requested layers, config
        # asserted against the request.
        model, lora_config_log_line = build_fresh_lora_model(
            merged, fresh_rank, args.layers, layers)

        # INIT SNAPSHOT, pre-training -- what makes a fresh-adapter weight
        # diff possible at all.
        init_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(init_dir))
        print(f"[dpo-envelope] init snapshot saved to {init_dir}", flush=True)
    else:
        # 3. adapter warm-start (UNCHANGED).
        from peft import PeftModel

        print(f"[dpo-envelope] warm-starting from {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.adapter, is_trainable=True)

    # 4. dataset -- think_symmetry=False passed EXPLICITLY (B1).
    from dataset_builder import build_dpo_dataset

    dpo_dataset = build_dpo_dataset(rows, think_symmetry=False)
    print(f"[dpo-envelope] think_symmetry=False pairs={len(rows)} "
          f"envelope={manifest['pairs_envelope']} counter={manifest['pairs_counter']}", flush=True)

    # 5. DPOConfig, mirroring _sft_dpo_stage's shape.
    from trl import DPOConfig, DPOTrainer

    dpo_kwargs = _build_dpo_kwargs(args, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant())
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_dataset,
                         processing_class=tokenizer)

    # DEPTH restriction proof -- MUST run AFTER DPOTrainer's __init__, not
    # before (see the module-level notes on both functions). Warm-start:
    # FREEZES (there is something outside the window to freeze). Merge:
    # pure ASSERTION (there is nothing outside the window to freeze at all).
    if args.merge_adapter:
        freeze_report = assert_trainable_window(model, layers)
    else:
        freeze_report = freeze_outside_window(model, layers)

    # T-ora-01: hard-fail on a wrong rank BEFORE train() -- a wrong rank then
    # costs a model load plus a merge, not a training run. Merge path only:
    # the constant is measured only for a fresh LoRA at exactly [20, 21].
    expected_params = None
    if args.merge_adapter:
        expected_params = expected_trainable_lora_params(fresh_rank, layers, _lp.LORA_TARGET_MODULES)
        if expected_params is not None:
            actual_params = freeze_report["trainable_lora_params"]
            if actual_params != expected_params:
                raise SystemExit(
                    f"[dpo-envelope] ABORT: trainable_lora_params={actual_params}, expected "
                    f"{expected_params} (= fresh_rank {fresh_rank} * 104,960, measured at "
                    "layers=[20, 21] over LORA_TARGET_MODULES) -- the requested rank did NOT "
                    "produce the expected trainable surface. No training time has been spent."
                )
            print(f"[dpo-envelope] expected_trainable_lora_params={expected_params} matches "
                  f"freeze_report.trainable_lora_params={actual_params} -- rank arithmetic OK", flush=True)
        else:
            print("[dpo-envelope] expected_trainable_lora_params: skipped (window/target-module "
                  "shape does not match the measured [20,21]-over-LORA_TARGET_MODULES constant)",
                  flush=True)

    # 6. train + save DIRECTLY into <out-dir>/envelope/ (not nested).
    train_result = trainer.train()
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))
    print(f"[dpo-envelope] adapter saved to {adapter_out}", flush=True)

    # 7. WEIGHT DIFF.
    if args.merge_adapter:
        diff = compute_fresh_weight_diff(str(init_dir), str(adapter_out), layers)
        diff_failures = _assert_fresh_weight_diff_ok(diff)
    else:
        diff = compute_weight_diff(args.adapter, str(adapter_out), layers)
        diff_failures = _assert_weight_diff_ok(diff)

    adapter_config_readback = None
    if args.merge_adapter:
        adapter_config_readback = json.loads(
            (adapter_out / "adapter_config.json").read_text(encoding="utf-8"))

    log_history = trainer.state.log_history
    final_metrics: dict = {}
    for entry in reversed(log_history):
        if any(k in entry for k in ("loss", "rewards/accuracies")):
            final_metrics = {
                k: entry[k] for k in
                ("loss", "rewards/accuracies", "rewards/margins",
                 "rewards/chosen", "rewards/rejected", "epoch", "step")
                if k in entry
            }
            break

    training_loss = (
        float(train_result.training_loss)
        if train_result is not None and getattr(train_result, "training_loss", None) is not None
        else None
    )

    # 8. write the run JSON -- ALWAYS, even on a hard-fail (see module docstring).
    config_block: dict = {
        "adapter": args.adapter,
        "layers": layers,
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "think_symmetry": False,
        "chat_template": args.chat_template,
        "twin_train_4bit_env": os.environ.get("TWIN_TRAIN_4BIT", "1 (default)"),
        "device": device,
        "bf16": bf16_flag,
        "local_source_sha": _resolve_local_source_sha(),
        "mode": "merge_fresh_lora" if args.merge_adapter else "warm_start",
    }
    if args.merge_adapter:
        config_block.update({
            "fresh_rank": fresh_rank,
            "lora_alpha": 2 * fresh_rank,
            "alpha_over_rank": (2 * fresh_rank) / fresh_rank,
            "merged_out": str(merged_out_dir),
            "pairs_sha256": pairs_sha256,
            "reference_model": "merged_v6_via_disable_adapter",
            "caveat": MERGE_REFERENCE_CAVEAT,
        })
    else:
        config_block.update({
            "reference_model": "bare_base_via_disable_adapter",
            "caveat": REFERENCE_MODEL_CAVEAT,
        })

    run_json = {
        "config": config_block,
        "pairs": {
            "pairs_total": manifest["pairs_total"],
            "pairs_envelope": manifest["pairs_envelope"],
            "pairs_counter": manifest["pairs_counter"],
            "dropped_truncated": manifest["dropped_truncated"],
            "dropped_wrap_failed": manifest["dropped_wrap_failed"],
            "dropped_holdout": manifest["dropped_holdout"],
            "dropped_contract": manifest["dropped_contract"],
        },
        "rendered_first_prompt": rendered_first_prompt,
        "freeze_report": freeze_report,
        "weight_diff": diff,
        "metrics": {"training_loss": training_loss, **final_metrics},
        "log_history": log_history,
    }
    if args.merge_adapter:
        run_json["merge_check"] = merge_check
        run_json["merged_sanity_generations"] = merged_sanity_generations
        run_json["lora_config_log_line"] = lora_config_log_line
        run_json["adapter_config"] = adapter_config_readback
        run_json["freeze_report"]["expected_trainable_lora_params"] = expected_params
        print(f"[dpo-envelope] hashing merged dir {merged_out_dir} for merged_model_sha256 "
              "(sorted per-shard sha256, cross-box reproducibility check)...", flush=True)
        run_json["merged_model_sha256"] = hash_merged_dir(merged_out_dir)

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
    print(f"[dpo-envelope] wrote {out_json_path}", flush=True)

    if diff_failures:
        print("\n[dpo-envelope] HARD FAIL:")
        for msg in diff_failures:
            print(f"  - {msg}")
        return 1

    print("\n[dpo-envelope] mechanism observables OK: depth restriction held through training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
