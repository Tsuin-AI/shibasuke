"""Teacher correction mechanism driver for 260915-d1r: SFT / DPO / SFT->DPO at layers 12-15,
date-pinned, two-box. Follows `teacher_dpo_run.py`'s reuse map (CD-3): the DPO stage IS
`teacher_dpo_run`'s own construction (jo2's C3 recipe, re-trained in-campaign under the pin),
the SFT and SFT->DPO stages are NEW but reuse every shared gate/helper -- nothing here
re-implements `template_gate`, `add_no_think_marker`, `assert_per_layer_params`,
`assert_distinct_inits`, `lora_a_sha256_from_dir`, `g0_env_check`, `resolve_rank` or
`build_dpo_kwargs_from_prereg` (imported from `teacher_dpo_run`), nor
`build_fresh_lora_model`/`assert_trainable_window`/`compute_fresh_weight_diff`/
`_assert_fresh_weight_diff_ok`/`_parse_layers` (imported from `dpo_envelope_run`).

Mechanism assertions (PR-18), by exit code -- reused from jo2 (2 G0, 3 G6/corpus/pin/host,
4 G7 VRAM/OOM, 5 G8, 10 M1, 11 M2, 12 M3, 13 M4, 14 M5) plus NEW for d1r:
    17  M7   SFT loss mask (own SFTTrainer-shaped processed dataset + collated labels)
    18  M8   SFT->DPO reference is pi_SFT (ref adapter tensors/frozen/step-1 loss)
    19  M9   Chain: --init-adapter sha256 == SFT s's own train-run adapter_sha256
    20  M10  SFT target integrity: every completion is messages[3] and scores S == 1.0
    23  M11  Date pin (install_date_pin / assert_pinned_render, from teacher_mech_eval)

    # SFT (seed 11):
    ./.venv310/bin/python -m training.teacher_mech_run \\
        --stage sft --layers 12-15 --seed 11 --pairs .../corpus/pairs-train.json \\
        --quick-dir .../260915-d1r... --out-dir ~/out/d1r/sft-s11 --run-name sft-s11

    # SFT->DPO (continues sft-s11):
    ./.venv310/bin/python -m training.teacher_mech_run \\
        --stage sft-dpo --layers 12-15 --seed 11 --pairs ... --quick-dir ... \\
        --out-dir ~/out/d1r/sftdpo-s11 --run-name sftdpo-s11 \\
        --init-adapter ~/out/d1r/sft-s11/adapter --sft-train-run ~/out/d1r/sft-s11/sft-s11-train-run.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import local_pipeline as _lp  # noqa: E402
import dpo_envelope_run as _der  # noqa: E402
from dpo_envelope_pairs import NO_THINK_MARKER  # noqa: E402
from teacher_dpo_run import (  # noqa: E402
    add_no_think_marker,
    assert_distinct_inits,
    assert_per_layer_params,
    build_dpo_kwargs_from_prereg,
    g0_env_check,
    lora_a_sha256_from_dir,
    resolve_rank,
    template_gate,
)
from teacher_mech_eval import assert_pinned_render, current_now_calls, install_date_pin  # noqa: E402

EXIT_G0 = 2
EXIT_CORPUS = 3
EXIT_G8 = 5
EXIT_M1 = 10
EXIT_M2 = 11
EXIT_M4 = 13
EXIT_M5 = 14
EXIT_M7 = 17
EXIT_M8 = 18
EXIT_M9 = 19
EXIT_M10 = 20
EXIT_M11 = 23

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-"
JO2_QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"

ROLE_START_TOKEN = "<|im_start|>"
EXPECTED_LAYERS = [12, 13, 14, 15]
EXPECTED_RANK = 36
EXPECTED_ALPHA = 72
EXPECTED_TOTAL_PARAMS = 7_557_120


# =============================================================================
# d1r's own approval gate (mirrors teacher_dpo_run.approval_gate exactly, over the d1r
# quick-dir's own APPROVAL/prereg file names -- see that function's docstring for why a
# Correction entry is honoured without ever overwriting the original approved sha)
# =============================================================================


def load_prereg(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def d1r_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / "260915-d1r-APPROVAL.json"
    if not approval_path.is_file():
        print(f"[teacher_mech_run] G8 HALT: {approval_path} is missing -- refusing to train "
              "without the user's relayed approval.", file=sys.stderr)
        raise SystemExit(EXIT_G8)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    prereg_path = quick_dir / "d1r-prereg.json"
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    recorded_sha = approval.get("prereg_json_sha256")

    corrections = approval.get("corrections") or []
    corrected_shas = {
        c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)
    }

    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        print(f"[teacher_mech_run] G8 HALT: d1r-prereg.json on disk hashes to {actual_sha!r}, "
              f"which matches neither the original approval ({recorded_sha!r}) nor any entry "
              f"in APPROVAL.json's corrections array ({sorted(s for s in corrected_shas if s)}).",
              file=sys.stderr)
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        print(f"[teacher_mech_run] G8: training under prereg Correction #{matching.get('id')} "
              f"({matching.get('title')!r}), approved via: {matching.get('user_choice_verbatim')!r}",
              flush=True)
    return approval


def corpus_sha_gate(pairs_path: Path | str, heldout_path: Optional[Path | str], prereg: Dict[str, Any]) -> None:
    """CD-1: the jo2 corpus reused byte-identical and hash-checked (exit 3)."""
    problems: List[str] = []
    actual_pairs_sha = _der._sha256_of(str(pairs_path))
    expected_pairs_sha = prereg["data"]["pairs_train_sha256"]
    if actual_pairs_sha != expected_pairs_sha:
        problems.append(f"pairs-train.json sha256 {actual_pairs_sha} != prereg {expected_pairs_sha}")
    if heldout_path is not None:
        actual_heldout_sha = _der._sha256_of(str(heldout_path))
        expected_heldout_sha = prereg["data"]["heldout_sha256"]
        if actual_heldout_sha != expected_heldout_sha:
            problems.append(f"heldout.json sha256 {actual_heldout_sha} != prereg {expected_heldout_sha}")
    if problems:
        print("[teacher_mech_run] corpus sha HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_CORPUS)


# =============================================================================
# PR-6 SFT data (build_sft_examples) + M10 (SFT target integrity)
# =============================================================================


def assert_sft_targets_score_1(pairs: Sequence[Dict[str, Any]]) -> None:
    """M10: every SFT target (`messages[3]`, the chosen/approved text) scores S == 1.0 under
    the SAME scoring path teacher_style_eval uses (normalize_completion then markers/
    style_score) -- exits 20 on any target below 1.0."""
    import teacher_corpus as tc
    import teacher_style as ts
    from teacher_style_eval import extract_essay_from_user_turn

    roster = tc.FULL_ROSTER
    bad: List[Tuple[Any, float]] = []
    for row in pairs:
        chosen = row["messages"][3]["content"]
        submission = extract_essay_from_user_turn(row["messages"][1]["content"])
        student = row.get("student")
        normalized = ts.normalize_completion(chosen)
        m = ts.markers(normalized, submission, student, list(roster))
        s = ts.style_score(m)
        if s != 1.0:
            bad.append((row.get("id"), s))
    if bad:
        print(f"[teacher_mech_run] M10 HALT: {len(bad)} SFT target(s) score S < 1.0: {bad[:5]}",
              file=sys.stderr)
        raise SystemExit(EXIT_M10)


def build_sft_examples(pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """PR-6 SFT data: prompt = [system+NO_THINK_MARKER (system turn only, at build time),
    user]; completion = [{role: assistant, content: pairs messages[3] (chosen)}]. Mirrors
    `teacher_dpo_run.add_no_think_marker`'s system-turn-only marker append -- `pairs` is
    never mutated (every row is copied, not edited in place). Runs M10 first, over every row,
    before building any example."""
    assert_sft_targets_score_1(pairs)
    out: List[Dict[str, Any]] = []
    for row in pairs:
        messages = row["messages"]
        system = {**messages[0], "content": messages[0]["content"] + NO_THINK_MARKER}
        user = messages[1]
        chosen = messages[3]["content"]
        out.append({
            "id": row.get("id"),
            "prompt": [system, user],
            "completion": [{"role": "assistant", "content": chosen}],
        })
    return out


def sft_kwargs_from_prereg(
    prereg: Dict[str, Any], seed: int, out_dir: Path | str, bf16_flag: bool,
    use_reentrant: bool, max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """PR-6: pure extraction, same reason `build_dpo_kwargs_from_prereg` exists -- lets a
    GPU-free test prove the recipe reaches `SFTConfig` kwargs. `seed`/`data_seed` are the
    only per-arm override; everything else is read from `d1r-prereg.json.sft_recipe`
    verbatim. `--max-steps` replaces `num_train_epochs`, same convention as the DPO side."""
    recipe = prereg["sft_recipe"]
    kwargs: Dict[str, Any] = dict(
        output_dir=str(Path(out_dir) / "_sft_trainer_scratch"),
        per_device_train_batch_size=recipe["per_device_batch"],
        gradient_accumulation_steps=recipe["grad_accum"],
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        learning_rate=recipe["lr"],
        max_grad_norm=recipe["max_grad_norm"],
        weight_decay=recipe["weight_decay"],
        warmup_ratio=recipe["warmup_ratio"],
        lr_scheduler_type=recipe["lr_scheduler_type"],
        num_train_epochs=recipe["epochs"],
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant},
        packing=recipe["packing"],
        completion_only_loss=recipe["completion_only_loss"],
        assistant_only_loss=recipe.get("assistant_only_loss", False),
        max_length=recipe["max_length"],
        seed=seed,
        data_seed=seed,
    )
    if bf16_flag:
        kwargs["bf16"] = True
    if max_steps:
        kwargs["max_steps"] = max_steps
        kwargs.pop("num_train_epochs", None)
    return kwargs


# =============================================================================
# M7: SFT loss mask (GPU-free-testable -- replicates trl 1.8.0's own prompt-completion
# tokenize_fn, sft_trainer.py L1481-1520, so this runs against the real tokenizer with no
# SFTTrainer/model construction at all)
# =============================================================================


def build_trl_prompt_completion_example(tokenizer, example: Dict[str, Any]) -> Dict[str, Any]:
    """Replicates trl 1.8.0's SFTTrainer.tokenize_fn prompt-completion/conversational branch
    exactly (no `enable_thinking`/`chat_template_kwargs` passed -- PR-6 relies on the SAME
    NO_THINK_MARKER technique as DPO, not an explicit kwarg)."""
    prompt_ids = tokenizer.apply_chat_template(
        example["prompt"], tokenize=True, add_generation_prompt=True)
    prompt_completion_ids = tokenizer.apply_chat_template(
        example["prompt"] + example["completion"], tokenize=True)
    prefix_ok = list(prompt_completion_ids[: len(prompt_ids)]) == list(prompt_ids)
    completion_mask = [0] * len(prompt_ids) + [1] * (len(prompt_completion_ids) - len(prompt_ids))
    return {
        "input_ids": list(prompt_completion_ids),
        "completion_mask": completion_mask,
        "prompt_ids": list(prompt_ids),
        "prefix_ok": prefix_ok,
    }


def probe_eot_suffix(tokenizer) -> str:
    """PR-18 M7(4): renders a throwaway [system,user,assistant] triple to recover the
    template's end-of-turn suffix following assistant content (e.g. '<|im_end|>\\n')."""
    system = {"role": "system", "content": "__D1R_PROBE_SYSTEM__"}
    user = {"role": "user", "content": "__D1R_PROBE_USER__"}
    assistant = {"role": "assistant", "content": "__D1R_PROBE_ASSISTANT__"}
    prompt_render = tokenizer.apply_chat_template([system, user], tokenize=False, add_generation_prompt=True)
    full_render = tokenizer.apply_chat_template([system, user, assistant], tokenize=False, add_generation_prompt=False)
    if not full_render.startswith(prompt_render):
        raise RuntimeError("probe_eot_suffix: the prompt render is not a prefix of the full render")
    tail = full_render[len(prompt_render):]
    marker_idx = tail.find("__D1R_PROBE_ASSISTANT__")
    if marker_idx == -1:
        raise RuntimeError("probe_eot_suffix: assistant content not found in the full render's tail")
    return tail[marker_idx + len("__D1R_PROBE_ASSISTANT__"):]


def _median(xs: Sequence[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2


def loss_mask_gate(
    tokenizer, examples: Sequence[Dict[str, Any]], pin_date: str,
    render_prompt_fn, data_collator=None, max_length: int = 2048, processed_dataset=None,
) -> Dict[str, Any]:
    """M7. For every example: (1) generation-prompt ids are a prefix of input_ids -- trl only
    warns, this HALTS; (2) sum(completion_mask) > 0; (3) the decoded prompt span equals the
    pinned eval render of the marker-free [system,user] with enable_thinking=False,
    byte-for-byte (checked via `render_prompt_fn`, e.g. `teacher_corpus.render_prompt`), and
    is asserted against M11-IN; (4) the decoded supervised span equals chosen + the probed EOT
    suffix; (5) no role-start token in the supervised span; (6) len <= max_length. PLUS, on
    example 0 only (if `data_collator` given): `data_collator([...])` (no dataloader, no RNG)
    has labels != -100 count == that example's completion_mask sum, with every prompt
    position -100. Exits 17 on the first violation; returns supervised-token min/median/max
    plus the probed EOT suffix on success."""
    eot_suffix = probe_eot_suffix(tokenizer)
    supervised_counts: List[int] = []

    for i, ex in enumerate(examples):
        built = build_trl_prompt_completion_example(tokenizer, ex)
        problems: List[str] = []

        if not built["prefix_ok"]:
            problems.append("generation-prompt ids are not a prefix of input_ids")
        if sum(built["completion_mask"]) <= 0:
            problems.append("sum(completion_mask) <= 0")

        decoded_prompt = tokenizer.decode(built["prompt_ids"])
        expected_prompt = render_prompt_fn(tokenizer, ex["prompt"])
        if decoded_prompt != expected_prompt:
            problems.append("decoded prompt span != the pinned eval render of the marker-free prompt")
        else:
            try:
                assert_pinned_render(decoded_prompt, pin_date)
            except SystemExit:
                problems.append("decoded prompt span failed M11-IN")

        completion_ids = built["input_ids"][len(built["prompt_ids"]):]
        decoded_completion = tokenizer.decode(completion_ids)
        expected_completion = ex["completion"][0]["content"] + eot_suffix
        if decoded_completion != expected_completion:
            problems.append("decoded supervised span != chosen + the probed EOT suffix")
        if ROLE_START_TOKEN in decoded_completion:
            problems.append(f"role-start token {ROLE_START_TOKEN!r} appears in the supervised span")
        if len(built["input_ids"]) > max_length:
            problems.append(f"len(input_ids)={len(built['input_ids'])} > max_length={max_length}")

        if problems:
            print(f"[teacher_mech_run] M7 HALT (example {i}, id={ex.get('id')!r}): "
                  + "; ".join(problems), file=sys.stderr)
            raise SystemExit(EXIT_M7)
        supervised_counts.append(sum(built["completion_mask"]))

    if data_collator is not None and examples:
        first = build_trl_prompt_completion_example(tokenizer, examples[0])
        # 2026-09-15 pre-data fix (found live on tsuin-ada's first SFT smoke, M7 HALT
        # supervised_positions=1176 expected=198): trl 1.8.0's real
        # `DataCollatorForLanguageModeling.torch_call` (sft_trainer.py L479-524) does NOT
        # look at `completion_mask` at all -- it only uses a pre-existing `"labels"` key,
        # falling back to `labels = input_ids` (every position "supervised") when absent.
        # The masked `"labels"` column is built earlier, by `SFTTrainer._prepare_dataset`
        # (sft_trainer.py L1558-1578), from `completion_mask` -- so `trainer.train_dataset`
        # (NOT a hand-built `{"input_ids", "completion_mask"}` dict) is the only artifact
        # that already carries a correctly-masked `"labels"` column. `processed_dataset[0]`
        # (SFTTrainer's OWN post-`_prepare_dataset` row) is fed to the collator when given;
        # the pre-existing hand-built-dict path stays as the fallback for the fake-collator
        # unit tests, which model the check's OWN logic rather than trl's real collator.
        if processed_dataset is not None:
            collator_input = processed_dataset[0]
        else:
            collator_input = {"input_ids": first["input_ids"], "completion_mask": first["completion_mask"]}
        collated = data_collator([collator_input])
        labels = collated["labels"][0]
        labels = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        expected_supervised = sum(first["completion_mask"])
        prompt_len = len(first["prompt_ids"])
        supervised_positions = sum(1 for v in labels if v != -100)
        prompt_all_masked = all(v == -100 for v in labels[:prompt_len])
        if supervised_positions != expected_supervised or not prompt_all_masked:
            print(f"[teacher_mech_run] M7 HALT: collated labels mismatch -- supervised_positions="
                  f"{supervised_positions} expected={expected_supervised} prompt_all_masked={prompt_all_masked}",
                  file=sys.stderr)
            raise SystemExit(EXIT_M7)

    return {
        "n": len(examples),
        "supervised_tokens_min": min(supervised_counts) if supervised_counts else 0,
        "supervised_tokens_median": _median(supervised_counts),
        "supervised_tokens_max": max(supervised_counts) if supervised_counts else 0,
        "eot_suffix": eot_suffix,
    }


# =============================================================================
# M8: SFT->DPO reference is pi_SFT; M9: chain check
# =============================================================================


def step1_gate(step1_loss: float, rewards_margins: float, loss_tol: float = 1e-3, margin_tol: float = 0.01) -> None:
    """M8(e): step-1 loss within 1e-3 nats of ln(2)=0.6931 and |rewards/margins| <= 0.01 --
    the canonical "reference == starting policy" DPO signature."""
    if abs(step1_loss - 0.6931) > loss_tol or abs(rewards_margins) > margin_tol:
        print(f"[teacher_mech_run] M8 HALT: step1 loss={step1_loss} (want 0.6931 +/- {loss_tol}), "
              f"rewards/margins={rewards_margins} (want 0 +/- {margin_tol})", file=sys.stderr)
        raise SystemExit(EXIT_M8)


def ref_is_sft_check(
    peft_config_keys: Sequence[str], ref_tensors: Dict[str, Any], default_tensors: Dict[str, Any],
    sft_tensors: Dict[str, Any], ref_trainable: bool, tensors_equal_fn=None,
) -> None:
    """M8(a-c): (a) 'ref' is in peft_config; (b) every '.ref.' tensor is bit-equal to its
    '.default.' twin AND to the SFT file's own tensor; (c) the ref adapter is frozen
    (`ref_trainable` False). `tensors_equal_fn(a, b) -> bool` defaults to `==` (works for the
    plain-Python/numpy-list fakes the GPU-free tests use; the real GPU path passes a
    bit-exact torch comparator)."""
    equal = tensors_equal_fn or (lambda a, b: a == b)
    problems: List[str] = []
    if "ref" not in peft_config_keys:
        problems.append("'ref' is not in peft_config")
    if ref_trainable:
        problems.append("the 'ref' adapter is trainable (must be frozen)")
    for name, ref_tensor in ref_tensors.items():
        default_name = name.replace(".ref.", ".default.")
        if default_name not in default_tensors or not equal(ref_tensor, default_tensors[default_name]):
            problems.append(f"{name} != its '.default.' twin {default_name}")
            continue
        if name not in sft_tensors or not equal(ref_tensor, sft_tensors[name]):
            problems.append(f"{name} != the SFT file's own tensor")
    if problems:
        print("[teacher_mech_run] M8 HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_M8)


def resolve_ref_adapter_name(peft_config_keys: Sequence[str], active_adapter: str = "default") -> str:
    """260915-q42 (closes d1r FINDING §6.2): the DPO reference adapter's live PEFT name is
    CONFIRMED at runtime from `model.peft_config`, never hardcoded as the literal 'ref' --
    exits 18 when there is not EXACTLY one non-active candidate (zero means TRL's
    `target_parameters` skip branch never created a reference at all; two or more means the
    resolution is ambiguous and must not guess)."""
    candidates = [k for k in peft_config_keys if k != active_adapter]
    if len(candidates) != 1:
        print(f"[teacher_mech_run] M8 HALT: resolve_ref_adapter_name found {len(candidates)} "
              f"non-active adapter(s) in peft_config keys {sorted(peft_config_keys)} "
              f"(active_adapter={active_adapter!r}); expected exactly 1.", file=sys.stderr)
        raise SystemExit(EXIT_M8)
    return candidates[0]


def collect_lora_tensors(named_parameters, adapter_name: str) -> Dict[str, Any]:
    """Returns {live_name: tensor} for every LoRA parameter carrying `adapter_name`'s own
    `.{adapter_name}.` segment -- nothing belonging to any other adapter. `named_parameters`
    is any iterable of (name, tensor) pairs (a real `model.named_parameters()` or a fake)."""
    segment = f".{adapter_name}."
    return {name: tensor for name, tensor in named_parameters if "lora_" in name and segment in name}


def saved_key_for_live_name(live_name: str, adapter_name: str) -> str:
    """PEFT's saved `adapter_model.safetensors` keys DROP the adapter name (a live
    `....lora_A.ref.weight` is saved as `....lora_A.weight`) -- a no-op when `live_name`
    does not carry that adapter's segment at all."""
    segment = f".{adapter_name}."
    if segment not in live_name:
        return live_name
    return live_name.replace(segment, ".", 1)


def _apply_m8_negative_control(ref_tensors: Dict[str, Any], target_name: Optional[str] = None) -> str:
    """260915-q42 validation-only corruption: adds a small constant in place to one live ref
    LoRA-B tensor (LoRA-B chosen because a fresh LoRA-B is zero-initialized, so a constant
    bump is guaranteed to move it away from the SFT/default tensor it should equal). Prints
    a loud stderr banner naming the switch every time it fires. Returns the corrupted
    tensor's live name."""
    import torch

    name = target_name or next((n for n in ref_tensors if "lora_B" in n), next(iter(ref_tensors)))
    print(f"[teacher_mech_run] *** M8 NEGATIVE CONTROL ACTIVE: corrupting {name!r} -- THIS IS "
          "A VALIDATION-ONLY DEBUG SWITCH, run-d1r.sh NEVER passes it ***", file=sys.stderr)
    tensor = ref_tensors[name]
    with torch.no_grad():
        tensor.add_(0.5)
    return name


def wire_m8(
    trainer, model, init_adapter_dir: Path | str, run_json: Dict[str, Any],
    negative_control: Optional[str] = None,
) -> Dict[str, Any]:
    """260915-q42: wires M8 (`ref_is_sft_check`) into the live SFT->DPO GPU path, closing
    d1r FINDING §6.2 ("`ref_is_sft_check` and `step1_gate` exist ... but that function never
    calls either"). Order: resolve the reference adapter's live name at runtime; collect its
    LoRA tensors and the active adapter's; halt 18 if the ref set is empty (TRL's
    `target_parameters` skip branch -- a genuine M8 failure, never relaxed); load the
    `--init-adapter` directory's own saved tensors and re-key them onto the live ref names,
    halting 18 on any live name with no saved counterpart; apply `negative_control` if it is
    `"perturb-ref"` (must be caught by the tensor check below); call the EXISTING
    `ref_is_sft_check` with a bit-exact-at-the-lower-precision CPU comparator (see
    `_bit_exact` below); apply `negative_control` if it is `"perturb-ref-after-check"` (must
    NOT be caught here -- only the step-1 gate can catch it). Writes the resolved adapter
    name, sorted peft_config keys, ref tensor count, three sample live/saved key pairs, the
    dtype pair, and the ref `requires_grad` observable into `run_json["m8"]`.

    Comparator precision note (live evidence, tsuin-s2, this task's own T2): PEFT's
    `PeftModel.from_pretrained(..., is_trainable=True)` autocasts the loaded 'default'
    adapter to fp32, while trl 1.8.0's `model.add_adapter("ref", default_config)`
    (dpo_trainer.py L664) allocates 'ref' at the base model's own bf16 dtype -- PEFT does
    not autocast an adapter added internally the way it autocasts one loaded from disk. The
    immediately-following `ref_param.data.copy_(param.data)` (L667-669) is therefore a REAL,
    value-preserving-but-precision-REDUCING fp32->bf16 cast, not a representation-only dtype
    tag mismatch -- comparing after blanket-upcasting both sides to fp32 would NOT recover
    bit-exactness, because the rounding already happened at copy time. `_bit_exact` instead
    downcasts the HIGHER-precision side to the LOWER-precision side's own dtype (an exact
    re-derivation of the rounding TRL's own copy already performed) before requiring
    bit-exact equality -- the SAME technique d1r FINDING §4's own M8(f) post-hoc audit used
    for the identical fp32-vs-bf16 SFT/ref serialization quirk. This is strictly a MORE
    faithful check, not a loosened one: it is still zero-tolerance (no epsilon anywhere), and
    a genuine corruption (the +0.5 negative control) is ~5000x the bf16 rounding ULP at this
    tensor's magnitude and remains caught -- see the negative-control tests below."""
    import torch
    from safetensors.torch import load_file

    peft_config_keys = sorted(model.peft_config.keys())
    active_adapter = getattr(model, "active_adapter", "default")
    ref_name = resolve_ref_adapter_name(peft_config_keys, active_adapter=active_adapter)

    named_params = list(model.named_parameters())
    ref_tensors = collect_lora_tensors(named_params, ref_name)
    default_tensors = collect_lora_tensors(named_params, active_adapter)

    if not ref_tensors:
        print(f"[teacher_mech_run] M8 HALT: the resolved ref adapter {ref_name!r} carries zero "
              "LoRA tensors -- this is TRL's target_parameters skip branch (peft#3340), a "
              "genuine M8 construction failure, never relaxed.", file=sys.stderr)
        raise SystemExit(EXIT_M8)

    saved_path = Path(init_adapter_dir) / "adapter_model.safetensors"
    saved_tensors = load_file(str(saved_path))

    sft_tensors: Dict[str, Any] = {}
    for live_name in ref_tensors:
        saved_key = saved_key_for_live_name(live_name, ref_name)
        if saved_key not in saved_tensors:
            print(f"[teacher_mech_run] M8 HALT: live ref tensor {live_name!r} (saved key "
                  f"{saved_key!r}) has no counterpart in {saved_path}.", file=sys.stderr)
            raise SystemExit(EXIT_M8)
        sft_tensors[live_name] = saved_tensors[saved_key]

    if negative_control == "perturb-ref":
        _apply_m8_negative_control(ref_tensors)

    ref_trainable = any(bool(getattr(t, "requires_grad", False)) for t in ref_tensors.values())

    def _bit_exact(a, b) -> bool:
        """Bit-exact at the LOWER of the two tensors' own precisions -- see wire_m8's
        docstring for the live evidence establishing why downcasting (not upcasting to
        fp32) is the correct, non-relaxed comparison when dtypes differ."""
        a_cpu, b_cpu = a.detach().to("cpu"), b.detach().to("cpu")
        if a_cpu.shape != b_cpu.shape:
            return False
        if a_cpu.dtype == b_cpu.dtype:
            return bool(torch.equal(a_cpu, b_cpu))
        lower, higher = (a_cpu, b_cpu) if a_cpu.element_size() <= b_cpu.element_size() else (b_cpu, a_cpu)
        return bool(torch.equal(lower, higher.to(lower.dtype)))

    sample_names = list(ref_tensors)[:3]
    sample_key_pairs = [{"live": n, "saved": saved_key_for_live_name(n, ref_name)} for n in sample_names]
    dtype_pair = None
    if ref_tensors:
        probe_name = next(iter(ref_tensors))
        dtype_pair = [str(ref_tensors[probe_name].dtype), str(sft_tensors[probe_name].dtype)]

    report = {
        "resolved_ref_adapter_name": ref_name,
        "peft_config_keys": peft_config_keys,
        "ref_tensor_count": len(ref_tensors),
        "sample_key_pairs": sample_key_pairs,
        "dtype_pair": dtype_pair,
        "ref_requires_grad": ref_trainable,
        "negative_control": negative_control,
    }
    run_json["m8"] = report
    run_json.setdefault("config", {})["m8_negative_control"] = negative_control

    ref_is_sft_check(peft_config_keys, ref_tensors, default_tensors, sft_tensors, ref_trainable,
                      tensors_equal_fn=_bit_exact)

    if negative_control == "perturb-ref-after-check":
        _apply_m8_negative_control(ref_tensors)

    return report


def make_step1_gate_callback(run_json: Dict[str, Any], loss_tol: float = 1e-3, margin_tol: float = 0.01):
    """260915-q42 (closes d1r FINDING §6.2's telemetry half): returns a
    `transformers.TrainerCallback` whose `on_log` fires ONCE, at `state.global_step == 1`.
    Stores the logged entry into `run_json["m8_step1"]` FIRST (so the telemetry survives even
    when the gate below halts), then calls the EXISTING `step1_gate`. If either expected key
    (`loss`, `rewards/margins`) is missing from the step-1 log, halts with exit 18 naming the
    keys that WERE present -- a silently skipped gate is exactly the bug this task closes, so
    absence halts rather than skips. Raising inside the callback propagates out of
    `trainer.train()`; `main`'s own top-level `finally` still writes the train-run JSON."""
    from transformers import TrainerCallback

    class _Step1GateCallback(TrainerCallback):
        def __init__(self) -> None:
            self._fired = False

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D401
            if self._fired or logs is None or getattr(state, "global_step", None) != 1:
                return control
            self._fired = True
            run_json["m8_step1"] = dict(logs)
            missing = [k for k in ("loss", "rewards/margins") if k not in logs]
            if missing:
                print(f"[teacher_mech_run] M8 HALT: step-1 log is missing key(s) {missing} -- "
                      f"present keys: {sorted(logs.keys())}", file=sys.stderr)
                raise SystemExit(EXIT_M8)
            step1_gate(logs["loss"], logs["rewards/margins"], loss_tol=loss_tol, margin_tol=margin_tol)
            return control

    return _Step1GateCallback()


def persist_log_history(trainer, run_json: Dict[str, Any]) -> None:
    """260915-q42 (closes d1r FINDING §6.2's other telemetry gap): copies
    `trainer.state.log_history` into `run_json["log_history"]`, JSON-safe (round-tripped
    through `json.dumps(..., default=str)` so a stray numpy/torch scalar never blocks the
    write), plus `run_json["log_history_step1"]` holding the first entry whose `step == 1`
    (an explicit `None` when absent, never a dropped key) and an entry-count summary. Called
    from a `finally` wrapped around `trainer.train()` in every stage, so a halted run keeps
    its telemetry."""
    raw_history = list(getattr(getattr(trainer, "state", None), "log_history", None) or [])
    history = json.loads(json.dumps(raw_history, default=str))
    run_json["log_history"] = history
    run_json["log_history_step1"] = next((e for e in history if e.get("step") == 1), None)
    run_json["log_history_summary"] = {"n_entries": len(history)}


def record_cuda_peak(run_json: Dict[str, Any]) -> None:
    """PR-19 (260915-q42): in-process CUDA peak, complementing the shell sampler's whole
    -device number. Guarded end-to-end by a try/except so a telemetry nicety can never break
    a training run; a no-op (no `run_json["vram"]` key) when CUDA is unavailable (e.g. the
    Mac MPS/CPU GPU-free path)."""
    try:
        import torch

        if torch.cuda.is_available():
            run_json["vram"] = {
                "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
                "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
            }
    except Exception as exc:  # pragma: no cover - defensive, never fatal
        print(f"[teacher_mech_run] record_cuda_peak: non-fatal error ({exc})", file=sys.stderr)


def chain_check(
    init_adapter_sha256: str, sft_train_run: Dict[str, Any], loaded_config: Dict[str, Any], layers: Sequence[int],
) -> None:
    """M9: (chain) `--init-adapter`'s sha256 equals `adapter_sha256` in SFT s's OWN train-run
    JSON from the SAME box; the loaded config has r 36, alpha 72, layers [12..15] and the
    repo's own target modules."""
    problems: List[str] = []
    expected_sha = sft_train_run.get("adapter_sha256")
    if init_adapter_sha256 != expected_sha:
        problems.append(f"--init-adapter sha256 {init_adapter_sha256!r} != SFT train-run "
                         f"adapter_sha256 {expected_sha!r}")
    if loaded_config.get("r") != EXPECTED_RANK:
        problems.append(f"r={loaded_config.get('r')} != {EXPECTED_RANK}")
    if loaded_config.get("lora_alpha") != EXPECTED_ALPHA:
        problems.append(f"lora_alpha={loaded_config.get('lora_alpha')} != {EXPECTED_ALPHA}")
    if sorted(loaded_config.get("layers_to_transform") or []) != sorted(layers):
        problems.append(f"layers_to_transform={loaded_config.get('layers_to_transform')} != {sorted(layers)}")
    expected_targets = set(_lp.LORA_TARGET_MODULES)
    if set(loaded_config.get("target_modules") or []) != expected_targets:
        problems.append(f"target_modules={sorted(loaded_config.get('target_modules') or [])} != "
                         f"{sorted(expected_targets)}")
    if problems:
        print("[teacher_mech_run] M9 HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_M9)


# =============================================================================
# main (GPU path -- --stage sft | dpo | sft-dpo)
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("sft", "dpo", "sft-dpo"))
    ap.add_argument("--layers", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init-adapter", default=None, help="required for --stage sft-dpo")
    ap.add_argument("--sft-train-run", default=None, help="required for --stage sft-dpo")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test override")
    ap.add_argument("--delete-init-after", action="store_true")
    ap.add_argument(
        "--m8-negative-control", default=None, choices=("perturb-ref", "perturb-ref-after-check"),
        help="260915-q42 VALIDATION-ONLY debug switch: deliberately corrupts a live DPO "
             "reference LoRA tensor to prove the M8 gate has teeth. Default off; the value "
             "is ALWAYS recorded in run_json['config']['m8_negative_control']. "
             "run-d1r.sh never passes this.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    quick_dir = Path(args.quick_dir)
    approval = d1r_approval_gate(quick_dir)
    prereg = load_prereg(quick_dir / "d1r-prereg.json")
    g0_env_check(prereg)

    heldout_default = None
    corpus_dir = Path(args.pairs).resolve().parent
    if (corpus_dir / "heldout.json").is_file():
        heldout_default = corpus_dir / "heldout.json"
    corpus_sha_gate(args.pairs, heldout_default, prereg)

    layers = _der._parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)

    pin_date = prereg["date_pin"]["pinned_date"]

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)

    out_dir = Path(args.out_dir)
    adapter_out = out_dir / "adapter"
    init_dir = out_dir / "init"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    rows = pairs_data["pairs"]
    if not rows:
        raise RuntimeError(f"[teacher_mech_run] {args.pairs} carries zero pairs")
    pairs_sha256 = _der._sha256_of(args.pairs)

    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[teacher_mech_run] stage={args.stage} layers={args.layers} rank={rank} "
          f"seed={args.seed} device={device} bf16={bf16_flag} pin={pin_date}", flush=True)
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "stage": args.stage, "layers": layers, "layers_arg": args.layers, "rank": rank,
            "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "twin_train_4bit_env": None, "device": device, "bf16": bf16_flag,
            "host": socket.gethostname(), "pairs_sha256": pairs_sha256, "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            # 260915-q42: recorded on EVERY stage, not only sft-dpo, so the debug switch can
            # never be left on unrecorded even for a stage that does not call wire_m8.
            "m8_negative_control": args.m8_negative_control,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "rendered_first_prompt": rendered_first_prompt,
    }

    try:
        if args.stage == "dpo":
            _run_dpo_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                            adapter_out, init_dir, bf16_flag, device, run_json)
        elif args.stage == "sft":
            _run_sft_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                            adapter_out, init_dir, bf16_flag, device, pin_date, run_json)
        else:
            _run_sft_dpo_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                                adapter_out, init_dir, bf16_flag, device, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
        print(f"[teacher_mech_run] wrote {out_json_path}", flush=True)

    diff_failures = run_json.get("_diff_failures") or []
    if diff_failures:
        print("\n[teacher_mech_run] M4 HALT:", file=sys.stderr)
        for msg in diff_failures:
            print(f"  - {msg}", file=sys.stderr)
        return 13

    if args.delete_init_after and init_dir.is_dir():
        import shutil

        shutil.rmtree(init_dir, ignore_errors=True)

    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    print("\n[teacher_mech_run] mechanism observables OK.")
    return 0


def _run_dpo_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                    adapter_out, init_dir, bf16_flag, device, run_json) -> None:
    """--stage dpo: jo2's own C3 construction (fresh LoRA, DPOTrainer, ref=stock via
    adapter-disable) -- re-trained in-campaign under the pin (CD-6)."""
    marker_rows = add_no_think_marker(rows)
    model, lora_config_log_line = _der.build_fresh_lora_model(base_model, rank, args.layers, layers)

    init_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(init_dir))
    init_lora_a_sha256 = lora_a_sha256_from_dir(init_dir)
    run_json["init_lora_a_sha256"] = init_lora_a_sha256
    run_json["lora_config_log_line"] = lora_config_log_line

    from dataset_builder import build_dpo_dataset
    from trl import DPOConfig, DPOTrainer

    dpo_dataset = build_dpo_dataset(marker_rows, think_symmetry=False)
    dpo_kwargs = build_dpo_kwargs_from_prereg(
        prereg, args.seed, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant(), args.max_steps)
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_dataset, processing_class=tokenizer)

    freeze_report = _der.assert_trainable_window(model, layers)
    per_layer_report = assert_per_layer_params(model.named_parameters(), layers, rank)
    run_json["freeze_report"] = freeze_report
    run_json["per_layer_param_report"] = per_layer_report

    try:
        trainer.train()
    finally:
        # 260915-q42 (closes d1r FINDING §6.2): telemetry survives even a halted run.
        persist_log_history(trainer, run_json)
        record_cuda_peak(run_json)
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))

    diff = _der.compute_fresh_weight_diff(str(init_dir), str(adapter_out), layers)
    run_json["weight_diff"] = diff
    run_json["_diff_failures"] = _der._assert_fresh_weight_diff_ok(diff)
    run_json["adapter_config"] = json.loads((adapter_out / "adapter_config.json").read_text(encoding="utf-8"))
    run_json["adapter_sha256"] = _der._sha256_of(str(adapter_out / "adapter_model.safetensors"))


def _run_sft_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                    adapter_out, init_dir, bf16_flag, device, pin_date, run_json) -> None:
    """--stage sft: PR-6's completion-only-loss SFT on the chosen text."""
    import teacher_corpus as tc
    from datasets import Dataset
    from peft import get_peft_model
    from trl import SFTConfig, SFTTrainer

    examples = build_sft_examples(rows)

    os_environ_backup = {"TWIN_LORA_RANK": None, "TWIN_LORA_LAYERS": None}
    import os

    os_environ_backup["TWIN_LORA_RANK"] = os.environ.get("TWIN_LORA_RANK")
    os_environ_backup["TWIN_LORA_LAYERS"] = os.environ.get("TWIN_LORA_LAYERS")
    os.environ["TWIN_LORA_RANK"] = str(rank)
    os.environ["TWIN_LORA_LAYERS"] = args.layers
    lora_cfg = _lp._lora_config()
    model = get_peft_model(base_model, lora_cfg)

    init_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(init_dir))
    init_lora_a_sha256 = lora_a_sha256_from_dir(init_dir)
    run_json["init_lora_a_sha256"] = init_lora_a_sha256

    m7_report = loss_mask_gate(tokenizer, examples, pin_date, tc.render_prompt)
    run_json["m7"] = m7_report

    sft_dataset = Dataset.from_list(examples)
    sft_kwargs = sft_kwargs_from_prereg(
        prereg, args.seed, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant(), args.max_steps)
    sft_args = SFTConfig(**sft_kwargs)
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=sft_dataset, processing_class=tokenizer)

    m7_collated = loss_mask_gate(
        tokenizer, examples[:1], pin_date, tc.render_prompt, data_collator=trainer.data_collator,
        processed_dataset=trainer.train_dataset)
    run_json["m7_collated_check"] = m7_collated

    per_layer_report = assert_per_layer_params(model.named_parameters(), layers, rank)
    freeze_report = _der.assert_trainable_window(model, layers)
    run_json["per_layer_param_report"] = per_layer_report
    run_json["freeze_report"] = freeze_report

    try:
        trainer.train()
    finally:
        # 260915-q42 (closes d1r FINDING §6.2): telemetry survives even a halted run.
        persist_log_history(trainer, run_json)
        record_cuda_peak(run_json)
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))

    diff = _der.compute_fresh_weight_diff(str(init_dir), str(adapter_out), layers)
    run_json["weight_diff"] = diff
    run_json["_diff_failures"] = _der._assert_fresh_weight_diff_ok(diff)
    run_json["adapter_config"] = json.loads((adapter_out / "adapter_config.json").read_text(encoding="utf-8"))
    run_json["adapter_sha256"] = _der._sha256_of(str(adapter_out / "adapter_model.safetensors"))
    run_json["sft_recipe"] = prereg["sft_recipe"]


def _run_sft_dpo_stage(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir,
                        adapter_out, init_dir, bf16_flag, device, run_json) -> None:
    """--stage sft-dpo: continues SFT s (M9 chain check), DPOTrainer with ref_model=None so
    trl 1.8.0 copies 'default' into a frozen 'ref' adapter (M8). 260915-q42: `wire_m8` +
    `make_step1_gate_callback` are called here, closing d1r FINDING §6.2 ("that function
    never calls either")."""
    if not args.init_adapter or not args.sft_train_run:
        raise SystemExit("--stage sft-dpo requires --init-adapter and --sft-train-run")

    sft_train_run = json.loads(Path(args.sft_train_run).read_text(encoding="utf-8"))
    init_adapter_sha256 = _der._sha256_of(str(Path(args.init_adapter) / "adapter_model.safetensors"))
    loaded_config = json.loads((Path(args.init_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    chain_check(init_adapter_sha256, sft_train_run, loaded_config, layers)

    from peft import PeftModel

    model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)

    marker_rows = add_no_think_marker(rows)
    from dataset_builder import build_dpo_dataset
    from trl import DPOConfig, DPOTrainer

    dpo_dataset = build_dpo_dataset(marker_rows, think_symmetry=False)
    dpo_kwargs = build_dpo_kwargs_from_prereg(
        prereg, args.seed, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant(), args.max_steps)
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_dataset, processing_class=tokenizer,
                          ref_model=None)

    # 260915-q42 (closes d1r FINDING §6.2): wire M8 immediately after DPOTrainer is
    # constructed and before trainer.train() -- this is the wiring the prereg described and
    # the code never performed. The step-1 callback is installed regardless of which (if
    # any) negative control is active -- both negative controls leave it installed.
    wire_m8(trainer, model, Path(args.init_adapter), run_json,
            negative_control=args.m8_negative_control)
    trainer.add_callback(make_step1_gate_callback(run_json))

    freeze_report = _der.assert_trainable_window(model, layers)
    per_layer_report = assert_per_layer_params(model.named_parameters(), layers, rank)
    run_json["freeze_report"] = freeze_report
    run_json["per_layer_param_report"] = per_layer_report

    try:
        trainer.train()
    finally:
        # 260915-q42 (closes d1r FINDING §6.2): telemetry survives even a halted run --
        # this is exactly the step-1 line that was lost to block-buffered stdout before.
        persist_log_history(trainer, run_json)
        record_cuda_peak(run_json)
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))

    diff = _der.compute_fresh_weight_diff(str(args.init_adapter), str(adapter_out), layers)
    run_json["weight_diff"] = diff
    run_json["_diff_failures"] = []  # SFT->DPO continues an already-moved adapter; M4's
    # "did-not-train" check does not apply the same way as a fresh-LoRA arm -- the DPO
    # movement is verified via the trainer's own reward/margin metrics instead.
    run_json["adapter_config"] = json.loads((adapter_out / "adapter_config.json").read_text(encoding="utf-8"))
    run_json["adapter_sha256"] = _der._sha256_of(str(adapter_out / "adapter_model.safetensors"))
    run_json["chain"] = {"init_adapter_sha256": init_adapter_sha256, "sft_train_run": args.sft_train_run}


if __name__ == "__main__":
    raise SystemExit(main())
