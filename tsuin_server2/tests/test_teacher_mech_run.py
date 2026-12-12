"""GPU-free tests for teacher_mech_run.py (260915-d1r driver: SFT / DPO / SFT->DPO pure
helpers and gates -- no model, no GPU)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_mech_eval as tme  # noqa: E402
import teacher_mech_run as tmr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
JO2_QUICK_DIR = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"
PAIRS_TRAIN_PATH = JO2_QUICK_DIR / "corpus" / "pairs-train.json"
PIN_DATE = "14 September 2026"


def _load_pairs():
    return json.loads(PAIRS_TRAIN_PATH.read_text(encoding="utf-8"))["pairs"]


@pytest.fixture(scope="module")
def real_pairs():
    return _load_pairs()


@pytest.fixture(scope="module")
def real_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")


@pytest.fixture(autouse=True)
def _pin_installed():
    tme.install_date_pin(PIN_DATE)
    yield


# =============================================================================
# build_sft_examples / M10
# =============================================================================














# =============================================================================
# sft_kwargs_from_prereg
# =============================================================================


_SFT_RECIPE = {
    "per_device_batch": 1, "grad_accum": 4, "lr": 1e-4, "max_grad_norm": 1.0,
    "weight_decay": 0.1, "warmup_ratio": 0.1, "lr_scheduler_type": "cosine",
    "epochs": 3, "packing": False, "completion_only_loss": True,
    "assistant_only_loss": False, "max_length": 2048,
}


def test_sft_kwargs_from_prereg_yields_pr6_values(tmp_path):
    prereg = {"sft_recipe": _SFT_RECIPE}
    kwargs = tmr.sft_kwargs_from_prereg(prereg, seed=11, out_dir=tmp_path, bf16_flag=True, use_reentrant=False)
    assert kwargs["seed"] == 11
    assert kwargs["data_seed"] == 11
    assert kwargs["seed"] == kwargs["data_seed"]
    assert kwargs["learning_rate"] == 1e-4
    assert kwargs["num_train_epochs"] == 3
    assert kwargs["packing"] is False
    assert kwargs["completion_only_loss"] is True
    assert kwargs["assistant_only_loss"] is False
    assert kwargs["max_length"] == 2048
    assert kwargs["per_device_train_batch_size"] == 1
    assert kwargs["gradient_accumulation_steps"] == 4
    assert kwargs["weight_decay"] == 0.1
    assert kwargs["warmup_ratio"] == 0.1
    assert kwargs["lr_scheduler_type"] == "cosine"
    assert kwargs["max_grad_norm"] == 1.0
    assert kwargs["bf16"] is True
    assert "max_steps" not in kwargs


def test_sft_kwargs_from_prereg_max_steps_replaces_epochs(tmp_path):
    prereg = {"sft_recipe": _SFT_RECIPE}
    kwargs = tmr.sft_kwargs_from_prereg(prereg, seed=12, out_dir=tmp_path, bf16_flag=False, use_reentrant=False, max_steps=8)
    assert kwargs["max_steps"] == 8
    assert "num_train_epochs" not in kwargs


# =============================================================================
# loss_mask_gate -- fake tokenizer, each M7 failure mode
# =============================================================================


class _HappyFakeTokenizer:
    """Reconstructs the real chat template's load-bearing property: the generation-prompt
    render is an exact character-level PREFIX of the full prompt+completion render, and
    decode() exactly inverts apply_chat_template(tokenize=True, ...)."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        parts = [f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in messages]
        text = "".join(parts)
        if add_generation_prompt:
            text += "<assistant>\n"
        return list(text) if tokenize else text

    def decode(self, ids, **kwargs):
        return "".join(ids)


def _happy_example():
    return {
        "id": "row-0",
        "prompt": [
            {"role": "system", "content": f"Today Date: {PIN_DATE}\nSYS BODY"},
            {"role": "user", "content": "USER BODY"},
        ],
        "completion": [{"role": "assistant", "content": "CHOSEN TEXT"}],
    }


def _happy_render_prompt_fn(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def test_loss_mask_gate_passes_on_happy_fake_tokenizer():
    tok = _HappyFakeTokenizer()
    report = tmr.loss_mask_gate(tok, [_happy_example()], PIN_DATE, _happy_render_prompt_fn)
    assert report["n"] == 1
    assert report["supervised_tokens_min"] > 0
    assert report["eot_suffix"]


def test_loss_mask_gate_exits_17_on_prefix_mismatch():
    class BadPrefixTokenizer(_HappyFakeTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            if not add_generation_prompt and tokenize:
                # full prompt+completion call: prepend garbage so it is NOT a prefix match.
                text = "XXX" + "".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in messages)
                return list(text)
            return super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)

    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(BadPrefixTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_zero_completion_mask():
    class EmptyCompletionTokenizer(_HappyFakeTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            if not add_generation_prompt and tokenize:
                # full call returns EXACTLY the prompt-only render -- no completion tokens.
                prompt_msgs = messages[:-1]
                text = "".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in prompt_msgs) + "<assistant>\n"
                return list(text)
            return super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)

    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(EmptyCompletionTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_prompt_span_mismatch():
    def wrong_render_prompt_fn(tokenizer, messages):
        return "THIS DOES NOT MATCH THE DECODED PROMPT AT ALL"

    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(_HappyFakeTokenizer(), [_happy_example()], PIN_DATE, wrong_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_prompt_span_failing_m11(real_pairs_unused=None):
    example = _happy_example()
    example["prompt"][0]["content"] = "SYS BODY WITHOUT ANY DATE LINE"  # M11-IN: no Today Date: line
    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(_HappyFakeTokenizer(), [example], PIN_DATE, _happy_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_supervised_span_mismatch():
    class MismatchedCompletionTokenizer(_HappyFakeTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            if not add_generation_prompt and tokenize:
                prompt_msgs, completion_msgs = messages[:-1], messages[-1:]
                prompt_text = "".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in prompt_msgs) + "<assistant>\n"
                # supervised span is garbage, not the actual chosen content + suffix.
                return list(prompt_text + "GARBAGE\n</assistant>\n")
            return super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)

    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(MismatchedCompletionTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_role_start_token_in_supervised_span():
    example = _happy_example()
    example["completion"][0]["content"] = "CHOSEN <|im_start|> LEAKED ROLE TOKEN"
    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(_HappyFakeTokenizer(), [example], PIN_DATE, _happy_render_prompt_fn)
    assert exc_info.value.code == 17


def test_loss_mask_gate_exits_17_on_max_length_exceeded():
    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(_HappyFakeTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn, max_length=5)
    assert exc_info.value.code == 17


def test_loss_mask_gate_collated_labels_check_exits_17_on_mismatch():
    def bad_collator(features):
        # labels never mask the prompt at all -- violates "every prompt position -100".
        ids = features[0]["input_ids"]
        return {"labels": [ids]}

    with pytest.raises(SystemExit) as exc_info:
        tmr.loss_mask_gate(_HappyFakeTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn, data_collator=bad_collator)
    assert exc_info.value.code == 17


def test_loss_mask_gate_collated_labels_check_passes_on_correct_collator():
    def good_collator(features):
        ids = features[0]["input_ids"]
        mask = features[0]["completion_mask"]
        labels = [tok_id if m else -100 for tok_id, m in zip(ids, mask)]
        return {"labels": [labels]}

    report = tmr.loss_mask_gate(_HappyFakeTokenizer(), [_happy_example()], PIN_DATE, _happy_render_prompt_fn, data_collator=good_collator)
    assert report["n"] == 1


# =============================================================================
# loss_mask_gate on the REAL tokenizer, all 253 real pairs, under the pin
# =============================================================================










# =============================================================================
# M8: ref_is_sft_check / step1_gate
# =============================================================================


def test_ref_is_sft_check_passes_on_matching_tensors():
    tensors = {"a.lora_A.default.weight": [1, 2, 3]}
    ref_tensors = {"a.lora_A.ref.weight": [1, 2, 3]}
    sft_tensors = {"a.lora_A.ref.weight": [1, 2, 3]}
    tmr.ref_is_sft_check(["default", "ref"], ref_tensors, tensors, sft_tensors, ref_trainable=False)


def test_ref_is_sft_check_exits_18_on_missing_ref():
    with pytest.raises(SystemExit) as exc_info:
        tmr.ref_is_sft_check(["default"], {}, {}, {}, ref_trainable=False)
    assert exc_info.value.code == 18


def test_ref_is_sft_check_exits_18_on_differing_tensor():
    tensors = {"a.lora_A.default.weight": [1, 2, 3]}
    ref_tensors = {"a.lora_A.ref.weight": [9, 9, 9]}
    sft_tensors = {"a.lora_A.ref.weight": [9, 9, 9]}
    with pytest.raises(SystemExit) as exc_info:
        tmr.ref_is_sft_check(["default", "ref"], ref_tensors, tensors, sft_tensors, ref_trainable=False)
    assert exc_info.value.code == 18


def test_ref_is_sft_check_exits_18_on_trainable_ref():
    tensors = {"a.lora_A.default.weight": [1, 2, 3]}
    ref_tensors = {"a.lora_A.ref.weight": [1, 2, 3]}
    sft_tensors = {"a.lora_A.ref.weight": [1, 2, 3]}
    with pytest.raises(SystemExit) as exc_info:
        tmr.ref_is_sft_check(["default", "ref"], ref_tensors, tensors, sft_tensors, ref_trainable=True)
    assert exc_info.value.code == 18


def test_step1_gate_passes_on_ln2_and_zero_margin():
    tmr.step1_gate(0.6931, 0.0)


def test_step1_gate_exits_18_on_bad_loss():
    with pytest.raises(SystemExit) as exc_info:
        tmr.step1_gate(0.05, 0.0)
    assert exc_info.value.code == 18


# =============================================================================
# M9: chain_check
# =============================================================================


def test_chain_check_passes_on_matching_chain():
    sft_train_run = {"adapter_sha256": "abc123"}
    loaded_config = {
        "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
        "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
    }
    tmr.chain_check("abc123", sft_train_run, loaded_config, [12, 13, 14, 15])


def test_chain_check_exits_19_on_sha_mismatch():
    sft_train_run = {"adapter_sha256": "abc123"}
    loaded_config = {
        "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
        "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
    }
    with pytest.raises(SystemExit) as exc_info:
        tmr.chain_check("DIFFERENT_SHA", sft_train_run, loaded_config, [12, 13, 14, 15])
    assert exc_info.value.code == 19


# =============================================================================
# 260915-q42: M8 wiring -- resolve_ref_adapter_name / collect_lora_tensors /
# saved_key_for_live_name / wire_m8 / make_step1_gate_callback / persist_log_history /
# record_cuda_peak, plus the wiring test itself (closes d1r FINDING §6.2)
# =============================================================================


def test_resolve_ref_adapter_name_returns_single_non_active():
    assert tmr.resolve_ref_adapter_name(["default", "ref"]) == "ref"


def test_resolve_ref_adapter_name_exits_18_on_zero_candidates():
    with pytest.raises(SystemExit) as exc_info:
        tmr.resolve_ref_adapter_name(["default"])
    assert exc_info.value.code == 18


def test_resolve_ref_adapter_name_exits_18_on_multiple_candidates():
    with pytest.raises(SystemExit) as exc_info:
        tmr.resolve_ref_adapter_name(["default", "ref", "another"])
    assert exc_info.value.code == 18


def test_collect_lora_tensors_filters_by_adapter_segment():
    params = [
        ("a.lora_A.ref.weight", 1), ("a.lora_B.ref.weight", 2),
        ("a.lora_A.default.weight", 3), ("a.embed.weight", 4),
    ]
    ref = tmr.collect_lora_tensors(params, "ref")
    assert set(ref) == {"a.lora_A.ref.weight", "a.lora_B.ref.weight"}
    default = tmr.collect_lora_tensors(params, "default")
    assert set(default) == {"a.lora_A.default.weight"}


def test_saved_key_for_live_name_drops_adapter_segment_lora_a_and_b():
    assert tmr.saved_key_for_live_name(
        "base_model.model.model.layers.12.self_attn.q_proj.lora_A.ref.weight", "ref",
    ) == "base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight"
    assert tmr.saved_key_for_live_name(
        "base_model.model.model.layers.12.self_attn.q_proj.lora_B.ref.weight", "ref",
    ) == "base_model.model.model.layers.12.self_attn.q_proj.lora_B.weight"


def test_saved_key_for_live_name_is_noop_without_the_adapter_segment():
    name = "base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight"
    assert tmr.saved_key_for_live_name(name, "ref") == name


_LIVE_REF_KEY = "base.layers.12.self_attn.q_proj.lora_A.ref.weight"
_LIVE_DEFAULT_KEY = "base.layers.12.self_attn.q_proj.lora_A.default.weight"
_SAVED_KEY = "base.layers.12.self_attn.q_proj.lora_A.weight"


def _make_matching_model_and_saved_dir(tmp_path, ref_trainable: bool = False):
    """A fake trainer/model/state-dict triple whose ref/default/saved tensors all match --
    the M8 chain that must PASS -- plus a real (small) `adapter_model.safetensors` +
    `adapter_config.json` on disk, reusable by both the wire_m8-direct tests and the
    _run_sft_dpo_stage wiring test."""
    tensor_val = torch.tensor([1.0, 2.0, 3.0])
    ref_tensor = tensor_val.clone()
    if ref_trainable:
        ref_tensor.requires_grad_(True)
    default_tensor = tensor_val.clone()

    class _FakeModel:
        peft_config = {"default": object(), "ref": object()}
        active_adapter = "default"

        def named_parameters(self):
            return [(_LIVE_REF_KEY, ref_tensor), (_LIVE_DEFAULT_KEY, default_tensor)]

    saved_dir = tmp_path / "init-adapter"
    saved_dir.mkdir()
    save_file({_SAVED_KEY: tensor_val.clone()}, str(saved_dir / "adapter_model.safetensors"))
    (saved_dir / "adapter_config.json").write_text(json.dumps({
        "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
        "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
    }))
    return _FakeModel(), saved_dir


def test_wire_m8_passes_on_matching_chain(tmp_path):
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path)
    run_json = {}
    report = tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json=run_json)
    assert report["resolved_ref_adapter_name"] == "ref"
    assert report["ref_tensor_count"] == 1
    assert report["sample_key_pairs"] == [{"live": _LIVE_REF_KEY, "saved": _SAVED_KEY}]
    assert report["ref_requires_grad"] is False
    assert run_json["m8"] is report
    assert run_json["config"]["m8_negative_control"] is None


def test_wire_m8_exits_18_on_differing_tensor(tmp_path):
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path)
    save_file({_SAVED_KEY: torch.tensor([9.0, 9.0, 9.0])}, str(saved_dir / "adapter_model.safetensors"))
    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json={})
    assert exc_info.value.code == 18


def test_wire_m8_exits_18_on_trainable_ref(tmp_path):
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path, ref_trainable=True)
    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json={})
    assert exc_info.value.code == 18


def test_wire_m8_exits_18_on_zero_ref_tensors(tmp_path):
    tensor_val = torch.tensor([1.0])

    class _NoRefModel:
        peft_config = {"default": object(), "ref": object()}
        active_adapter = "default"

        def named_parameters(self):
            return [("base.lora_A.default.weight", tensor_val)]

    saved_dir = tmp_path / "init-adapter"
    saved_dir.mkdir()
    save_file({"base.lora_A.weight": tensor_val.clone()}, str(saved_dir / "adapter_model.safetensors"))
    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=_NoRefModel(), init_adapter_dir=saved_dir, run_json={})
    assert exc_info.value.code == 18


def test_wire_m8_exits_18_on_missing_saved_counterpart(tmp_path):
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path)
    save_file({"totally.unrelated.key": torch.tensor([1.0, 2.0, 3.0])}, str(saved_dir / "adapter_model.safetensors"))
    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json={})
    assert exc_info.value.code == 18


def test_wire_m8_perturb_ref_negative_control_is_caught(tmp_path):
    """The fake-level proof the negative control is a real corruption, not a no-op: a chain
    that would otherwise PASS now exits 18."""
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path)
    run_json = {}
    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json=run_json,
                    negative_control="perturb-ref")
    assert exc_info.value.code == 18
    assert run_json["m8"]["negative_control"] == "perturb-ref"


def test_wire_m8_passes_across_mixed_precision_default_fp32_ref_bf16(tmp_path):
    """260915-q42 live evidence (tsuin-s2, q42-diag.py): PEFT's `from_pretrained(...,
    is_trainable=True)` autocasts the loaded 'default' adapter to fp32, while trl's
    `add_adapter("ref", ...)` allocates 'ref' at the base model's own bf16 and then copies
    default's VALUE into it -- a real, precision-reducing (but NOT corrupting) fp32->bf16
    cast. This must PASS, not HALT: the values are the same number at two precisions."""
    default_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ref_tensor = default_tensor.to(torch.bfloat16)  # exactly what TRL's copy_() produces

    class _MixedPrecisionModel:
        peft_config = {"default": object(), "ref": object()}
        active_adapter = "default"

        def named_parameters(self):
            return [(_LIVE_REF_KEY, ref_tensor), (_LIVE_DEFAULT_KEY, default_tensor)]

    saved_dir = tmp_path / "init-adapter"
    saved_dir.mkdir()
    # The saved SFT file matches 'default' at ITS OWN (fp32) precision -- same as the real
    # box: SFTTrainer.save_model saves fp32, trl's ref copy lands in bf16.
    save_file({_SAVED_KEY: default_tensor.clone()}, str(saved_dir / "adapter_model.safetensors"))
    (saved_dir / "adapter_config.json").write_text(json.dumps({
        "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
        "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
    }))

    run_json = {}
    report = tmr.wire_m8(trainer=object(), model=_MixedPrecisionModel(), init_adapter_dir=saved_dir,
                          run_json=run_json)
    assert report["dtype_pair"] == ["torch.bfloat16", "torch.float32"]
    assert run_json["m8"] is report


def test_wire_m8_still_catches_perturb_ref_across_mixed_precision(tmp_path):
    """The fix must not blunt the negative control: a +0.5 corruption on the bf16 ref
    tensor is ~5000x the bf16 rounding ULP at this magnitude and must still HALT."""
    default_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ref_tensor = default_tensor.to(torch.bfloat16)

    class _MixedPrecisionModel:
        peft_config = {"default": object(), "ref": object()}
        active_adapter = "default"

        def named_parameters(self):
            return [(_LIVE_REF_KEY, ref_tensor), (_LIVE_DEFAULT_KEY, default_tensor)]

    saved_dir = tmp_path / "init-adapter"
    saved_dir.mkdir()
    save_file({_SAVED_KEY: default_tensor.clone()}, str(saved_dir / "adapter_model.safetensors"))
    (saved_dir / "adapter_config.json").write_text(json.dumps({
        "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
        "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
    }))

    with pytest.raises(SystemExit) as exc_info:
        tmr.wire_m8(trainer=object(), model=_MixedPrecisionModel(), init_adapter_dir=saved_dir, run_json={},
                    negative_control="perturb-ref")
    assert exc_info.value.code == 18


def test_wire_m8_perturb_ref_after_check_is_not_caught_here(tmp_path):
    """The drift scenario M8(e) exists for: this variant corrupts AFTER ref_is_sft_check has
    already passed, so wire_m8 itself must NOT raise -- only the step-1 gate can catch it."""
    model, saved_dir = _make_matching_model_and_saved_dir(tmp_path)
    run_json = {}
    report = tmr.wire_m8(trainer=object(), model=model, init_adapter_dir=saved_dir, run_json=run_json,
                          negative_control="perturb-ref-after-check")
    assert report["negative_control"] == "perturb-ref-after-check"
    live_ref_tensor = dict(model.named_parameters())[_LIVE_REF_KEY]
    assert not torch.equal(live_ref_tensor, torch.tensor([1.0, 2.0, 3.0]))  # corruption DID happen


def test_arg_parser_m8_negative_control_default_none():
    ap = tmr._build_arg_parser()
    args = ap.parse_args([
        "--stage", "sft", "--layers", "12-15", "--seed", "11", "--pairs", "x.json",
        "--out-dir", "out", "--run-name", "r",
    ])
    assert args.m8_negative_control is None


def test_arg_parser_m8_negative_control_accepts_choices():
    ap = tmr._build_arg_parser()
    args = ap.parse_args([
        "--stage", "sft-dpo", "--layers", "12-15", "--seed", "11", "--pairs", "x.json",
        "--out-dir", "out", "--run-name", "r", "--m8-negative-control", "perturb-ref",
    ])
    assert args.m8_negative_control == "perturb-ref"


def test_arg_parser_m8_negative_control_rejects_bad_choice():
    ap = tmr._build_arg_parser()
    with pytest.raises(SystemExit):
        ap.parse_args([
            "--stage", "sft", "--layers", "12-15", "--seed", "11", "--pairs", "x.json",
            "--out-dir", "out", "--run-name", "r", "--m8-negative-control", "bogus",
        ])


def test_make_step1_gate_callback_passes_at_ln2_zero_margin():
    run_json = {}
    cb = tmr.make_step1_gate_callback(run_json)
    state = types.SimpleNamespace(global_step=1)
    control = object()
    result = cb.on_log(args=None, state=state, control=control, logs={"loss": 0.6931, "rewards/margins": 0.0})
    assert result is control
    assert run_json["m8_step1"] == {"loss": 0.6931, "rewards/margins": 0.0}


def test_make_step1_gate_callback_exits_18_on_drifted_loss():
    run_json = {}
    cb = tmr.make_step1_gate_callback(run_json)
    state = types.SimpleNamespace(global_step=1)
    with pytest.raises(SystemExit) as exc_info:
        cb.on_log(args=None, state=state, control=object(), logs={"loss": 0.05, "rewards/margins": 0.0})
    assert exc_info.value.code == 18
    assert run_json["m8_step1"]["loss"] == 0.05  # telemetry survives the halt


def test_make_step1_gate_callback_exits_18_on_missing_keys():
    run_json = {}
    cb = tmr.make_step1_gate_callback(run_json)
    state = types.SimpleNamespace(global_step=1)
    with pytest.raises(SystemExit) as exc_info:
        cb.on_log(args=None, state=state, control=object(), logs={"loss": 0.6931})
    assert exc_info.value.code == 18


def test_make_step1_gate_callback_fires_exactly_once():
    run_json = {}
    cb = tmr.make_step1_gate_callback(run_json)
    state = types.SimpleNamespace(global_step=1)
    cb.on_log(args=None, state=state, control=object(), logs={"loss": 0.6931, "rewards/margins": 0.0})
    result = cb.on_log(args=None, state=state, control="marker", logs={"loss": 999.0, "rewards/margins": 999.0})
    assert result == "marker"  # returned unchanged, no re-raise despite garbage values
    assert run_json["m8_step1"]["loss"] == 0.6931  # untouched by the second on_log at step 1


def test_make_step1_gate_callback_ignores_other_steps():
    run_json = {}
    cb = tmr.make_step1_gate_callback(run_json)
    state = types.SimpleNamespace(global_step=2)
    result = cb.on_log(args=None, state=state, control="marker", logs={"loss": 999.0, "rewards/margins": 999.0})
    assert result == "marker"
    assert "m8_step1" not in run_json


def test_persist_log_history_copies_json_safe_and_step1():
    class _FakeState:
        log_history = [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.3}]

    class _FakeTrainer:
        state = _FakeState()

    run_json = {}
    tmr.persist_log_history(_FakeTrainer(), run_json)
    assert run_json["log_history"] == [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.3}]
    assert run_json["log_history_step1"] == {"step": 1, "loss": 0.5}
    assert run_json["log_history_summary"] == {"n_entries": 2}


def test_persist_log_history_null_step1_marker_when_absent():
    class _FakeState:
        log_history = [{"step": 2, "loss": 0.3}]

    class _FakeTrainer:
        state = _FakeState()

    run_json = {}
    tmr.persist_log_history(_FakeTrainer(), run_json)
    assert "log_history_step1" in run_json
    assert run_json["log_history_step1"] is None


def test_persist_log_history_survives_a_raising_train_call():
    """The scenario the fix exists for: train() raises, but the telemetry captured before the
    raise must still land in run_json via the caller's own finally block."""
    class _FakeState:
        log_history = [{"step": 1, "loss": 0.6931, "rewards/margins": 0.0}]

    class _FakeTrainer:
        state = _FakeState()

        def train(self):
            raise SystemExit(18)

    run_json = {}
    trainer = _FakeTrainer()
    with pytest.raises(SystemExit) as exc_info:
        try:
            trainer.train()
        finally:
            tmr.persist_log_history(trainer, run_json)
    assert exc_info.value.code == 18
    assert run_json["log_history_step1"] == {"step": 1, "loss": 0.6931, "rewards/margins": 0.0}


def test_record_cuda_peak_is_noop_without_cuda():
    run_json = {}
    tmr.record_cuda_peak(run_json)  # must never raise -- CI/Mac has no CUDA
    assert "vram" not in run_json or isinstance(run_json.get("vram"), dict)


def test_run_sft_dpo_stage_wires_m8_and_step1_callback_before_train(tmp_path, monkeypatch):
    """The wiring test itself (this is the test the gap would have tripped): with peft, trl
    and dataset_builder replaced by fakes in sys.modules, calling `_run_sft_dpo_stage` must
    show that the REAL `ref_is_sft_check` was invoked (via `wire_m8`) and that the step-1
    callback object was handed to the trainer, BOTH before `trainer.train()` -- and that the
    resulting run_json carries the M8 report."""
    calls: list = []
    model, init_adapter_dir = _make_matching_model_and_saved_dir(tmp_path)

    original_ref_is_sft_check = tmr.ref_is_sft_check

    def spy_ref_is_sft_check(*a, **kw):
        calls.append("ref_is_sft_check")
        return original_ref_is_sft_check(*a, **kw)

    original_make_cb = tmr.make_step1_gate_callback

    def spy_make_cb(*a, **kw):
        calls.append("make_step1_gate_callback")
        return original_make_cb(*a, **kw)

    class FakeTrainer:
        def __init__(self, *a, **kw):
            pass

        def add_callback(self, cb):
            calls.append(("add_callback", cb))

        def train(self):
            calls.append("train")

        def save_model(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            save_file({"w": torch.tensor([1.0])}, str(Path(path) / "adapter_model.safetensors"))
            (Path(path) / "adapter_config.json").write_text(json.dumps({
                "r": 36, "lora_alpha": 72, "layers_to_transform": [12, 13, 14, 15],
                "target_modules": list(tmr._lp.LORA_TARGET_MODULES),
            }))

    monkeypatch.setattr(tmr, "ref_is_sft_check", spy_ref_is_sft_check)
    monkeypatch.setattr(tmr, "make_step1_gate_callback", spy_make_cb)
    monkeypatch.setattr(tmr, "chain_check", lambda *a, **kw: calls.append("chain_check"))
    monkeypatch.setattr(tmr, "add_no_think_marker", lambda rows: rows)
    monkeypatch.setattr(tmr, "build_dpo_kwargs_from_prereg", lambda *a, **kw: {})
    monkeypatch.setattr(tmr, "assert_per_layer_params", lambda *a, **kw: {})
    monkeypatch.setattr(tmr._der, "assert_trainable_window", lambda *a, **kw: {})
    monkeypatch.setattr(tmr._der, "compute_fresh_weight_diff", lambda *a, **kw: {})

    fake_peft = types.SimpleNamespace(PeftModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: model))
    fake_trl = types.SimpleNamespace(DPOConfig=lambda **kw: object(), DPOTrainer=FakeTrainer)
    fake_dataset_builder = types.SimpleNamespace(build_dpo_dataset=lambda *a, **kw: [])
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "dataset_builder", fake_dataset_builder)

    sft_train_run_path = tmp_path / "sft-train-run.json"
    sft_train_run_path.write_text(json.dumps({"adapter_sha256": "unused-because-chain-check-is-patched"}))

    out_dir = tmp_path / "out"
    args = argparse.Namespace(
        init_adapter=str(init_adapter_dir), sft_train_run=str(sft_train_run_path),
        layers="12-15", seed=11, max_steps=2, m8_negative_control=None,
    )
    run_json: dict = {}
    tmr._run_sft_dpo_stage(
        args, prereg={}, rows=[], tokenizer=object(), base_model=object(),
        layers=[12, 13, 14, 15], rank=36, out_dir=out_dir, adapter_out=out_dir / "adapter",
        init_dir=out_dir / "init", bf16_flag=False, device="cpu", run_json=run_json,
    )

    assert "ref_is_sft_check" in calls
    assert "make_step1_gate_callback" in calls
    assert calls.index("ref_is_sft_check") < calls.index("train")
    assert calls.index("make_step1_gate_callback") < calls.index("train")
    add_callback_entries = [c for c in calls if isinstance(c, tuple) and c[0] == "add_callback"]
    assert len(add_callback_entries) == 1
    assert calls.index(add_callback_entries[0]) < calls.index("train")
    assert run_json["m8"]["resolved_ref_adapter_name"] == "ref"
    assert run_json["config"]["m8_negative_control"] is None


# =============================================================================
# 260915-q42 Fix 2: run-d1r.sh is unbuffered on EVERY `python3 -m training...` invocation,
# and exports the unbuffered-stdout env var before any of them run (parse the file -- no
# shell execution needed for this one).
# =============================================================================

_RUN_D1R_SH = (
    REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-" / "run-d1r.sh"
)


def _run_d1r_lines():
    return _RUN_D1R_SH.read_text(encoding="utf-8").splitlines()






# =============================================================================
# d1r_approval_gate
# =============================================================================


def _write_prereg(path: Path, content: bytes = b'{"k": "v"}') -> str:
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_d1r_approval_gate_exits_5_on_missing_file(tmp_path):
    _write_prereg(tmp_path / "d1r-prereg.json")
    with pytest.raises(SystemExit) as exc_info:
        tmr.d1r_approval_gate(tmp_path)
    assert exc_info.value.code == 5


def test_d1r_approval_gate_exits_5_on_sha_mismatch_no_corrections(tmp_path):
    _write_prereg(tmp_path / "d1r-prereg.json")
    (tmp_path / "260915-d1r-APPROVAL.json").write_text(
        json.dumps({"prereg_json_sha256": "not-the-real-sha", "corrections": []}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        tmr.d1r_approval_gate(tmp_path)
    assert exc_info.value.code == 5


def test_d1r_approval_gate_passes_on_matching_sha(tmp_path):
    sha = _write_prereg(tmp_path / "d1r-prereg.json")
    (tmp_path / "260915-d1r-APPROVAL.json").write_text(
        json.dumps({"prereg_json_sha256": sha, "corrections": []}), encoding="utf-8")
    approval = tmr.d1r_approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == sha


def test_d1r_approval_gate_passes_on_corrections_match(tmp_path):
    original_sha = _write_prereg(tmp_path / "d1r-prereg.json", b'{"k": "v1"}')
    (tmp_path / "260915-d1r-APPROVAL.json").write_text(json.dumps({
        "prereg_json_sha256": original_sha,
        "corrections": [{"id": 1, "title": "x", "user_choice_verbatim": "approved",
                          "corrected_prereg_json_sha256": None}],
    }), encoding="utf-8")
    # Now rewrite the prereg (a Correction), and register its new sha in `corrections`.
    new_sha = _write_prereg(tmp_path / "d1r-prereg.json", b'{"k": "v2-corrected"}')
    approval_data = json.loads((tmp_path / "260915-d1r-APPROVAL.json").read_text(encoding="utf-8"))
    approval_data["corrections"][0]["corrected_prereg_json_sha256"] = new_sha
    (tmp_path / "260915-d1r-APPROVAL.json").write_text(json.dumps(approval_data), encoding="utf-8")

    approval = tmr.d1r_approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == original_sha
