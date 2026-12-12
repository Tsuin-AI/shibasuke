"""GPU-free tests for teacher_polish_run.py (260915-q8i 4-arm DPO-from-SFT driver -- no
model, no GPU)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

import teacher_polish_run as tpr  # noqa: E402

D1R_BASE_RECIPE = {
    "epochs": 3, "lr": 5e-5, "beta": 0.1, "per_device_batch": 1, "grad_accum": 4,
    "max_grad_norm": 1.0, "gradient_checkpointing": True,
    "overrides": {"max_length": 2048},
}


def _prereg(overrides_by_arm=None):
    q8i_recipes = {
        "onpolicy": {"overrides": {}},
        "targeted": {"overrides": {}},
        "anchor": {"overrides": {"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, 1.0]}},
        "gentle": {"overrides": {"beta": 0.5, "learning_rate": 1e-5, "num_train_epochs": 1}},
    }
    if overrides_by_arm:
        for arm, ov in overrides_by_arm.items():
            q8i_recipes[arm]["overrides"] = ov
    return {"dpo_recipe": D1R_BASE_RECIPE, "q8i_recipes": q8i_recipes}


# =============================================================================
# q8i_approval_gate (exit 5)
# =============================================================================


def test_q8i_approval_gate_exits_5_when_missing(tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        tpr.q8i_approval_gate(tmp_path)
    assert exc_info.value.code == 5


def test_q8i_approval_gate_exits_5_on_sha_mismatch(tmp_path):
    (tmp_path / "q8i-prereg.json").write_text(json.dumps({"a": 1}))
    (tmp_path / "260915-q8i-APPROVAL.json").write_text(json.dumps({
        "prereg_json_sha256": "deadbeef", "corrections": [],
    }))
    with pytest.raises(SystemExit) as exc_info:
        tpr.q8i_approval_gate(tmp_path)
    assert exc_info.value.code == 5


def test_q8i_approval_gate_passes_on_matching_sha(tmp_path):
    prereg_path = tmp_path / "q8i-prereg.json"
    prereg_path.write_text(json.dumps({"a": 1}))
    sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    (tmp_path / "260915-q8i-APPROVAL.json").write_text(json.dumps({
        "prereg_json_sha256": sha, "corrections": [],
    }))
    approval = tpr.q8i_approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == sha


def test_q8i_approval_gate_passes_on_matching_correction(tmp_path):
    prereg_path = tmp_path / "q8i-prereg.json"
    prereg_path.write_text(json.dumps({"a": 2}))
    sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    (tmp_path / "260915-q8i-APPROVAL.json").write_text(json.dumps({
        "prereg_json_sha256": "original-sha",
        "corrections": [{"id": 1, "title": "fix", "corrected_prereg_json_sha256": sha, "user_choice_verbatim": "ok"}],
    }))
    approval = tpr.q8i_approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == "original-sha"


# =============================================================================
# assert_sft_adapter_pin (M14, exit 3)
# =============================================================================


def test_assert_sft_adapter_pin_exits_3_on_mismatch(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    save_file({"w": torch.tensor([1.0])}, str(adapter_dir / "adapter_model.safetensors"))
    prereg = {"sft_adapter_pins": {"11": {"adapter_sha256": "not-the-real-sha"}}}
    with pytest.raises(SystemExit) as exc_info:
        tpr.assert_sft_adapter_pin(adapter_dir, 11, prereg)
    assert exc_info.value.code == 3


def test_assert_sft_adapter_pin_passes_on_match(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    save_file({"w": torch.tensor([1.0])}, str(adapter_dir / "adapter_model.safetensors"))
    actual_sha = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
    prereg = {"sft_adapter_pins": {"11": {"adapter_sha256": actual_sha}}}
    returned = tpr.assert_sft_adapter_pin(adapter_dir, 11, prereg)
    assert returned == actual_sha


def test_assert_sft_adapter_pin_exits_3_when_seed_absent(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    save_file({"w": torch.tensor([1.0])}, str(adapter_dir / "adapter_model.safetensors"))
    prereg = {"sft_adapter_pins": {}}
    with pytest.raises(SystemExit) as exc_info:
        tpr.assert_sft_adapter_pin(adapter_dir, 99, prereg)
    assert exc_info.value.code == 3


# =============================================================================
# build_q8i_dpo_kwargs / assert_recipe_exact (M16, exit 27)
# =============================================================================


def _fake_build_dpo_kwargs_from_prereg(monkeypatch):
    def fake(prereg, seed, out_dir, bf16_flag, use_reentrant, max_steps=None):
        kwargs = dict(
            output_dir=str(Path(out_dir) / "_dpo_trainer_scratch"),
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            learning_rate=5e-5, beta=0.1, num_train_epochs=3, max_length=2048,
            seed=seed, data_seed=seed,
        )
        if max_steps:
            kwargs["max_steps"] = max_steps
            kwargs.pop("num_train_epochs", None)
        return kwargs

    monkeypatch.setattr(tpr, "build_dpo_kwargs_from_prereg", fake)


def test_build_q8i_dpo_kwargs_onpolicy_equals_base(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "onpolicy", 11, tmp_path, True, False)
    assert kwargs["beta"] == 0.1
    assert kwargs["learning_rate"] == 5e-5
    assert "loss_type" not in kwargs


def test_build_q8i_dpo_kwargs_targeted_equals_base(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "targeted", 12, tmp_path, True, False)
    assert kwargs["num_train_epochs"] == 3


def test_build_q8i_dpo_kwargs_anchor_applies_exactly_loss_type_and_weights(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "anchor", 11, tmp_path, True, False)
    assert kwargs["loss_type"] == ["sigmoid", "sft"]
    assert kwargs["loss_weights"] == [1.0, 1.0]
    assert kwargs["beta"] == 0.1  # unchanged from base


def test_build_q8i_dpo_kwargs_gentle_applies_exactly_beta_lr_epochs(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "gentle", 11, tmp_path, True, False)
    assert kwargs["beta"] == 0.5
    assert kwargs["learning_rate"] == 1e-5
    assert kwargs["num_train_epochs"] == 1
    assert "loss_type" not in kwargs


def test_build_q8i_dpo_kwargs_sets_seed_equals_data_seed(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "onpolicy", 13, tmp_path, True, False)
    assert kwargs["seed"] == 13 == kwargs["data_seed"]


def test_build_q8i_dpo_kwargs_max_steps_replaces_epochs(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg()
    kwargs = tpr.build_q8i_dpo_kwargs(prereg, "gentle", 11, tmp_path, True, False, max_steps=8)
    assert kwargs["max_steps"] == 8
    assert "num_train_epochs" not in kwargs


def test_build_q8i_dpo_kwargs_exits_27_on_undeclared_override_key(monkeypatch, tmp_path):
    _fake_build_dpo_kwargs_from_prereg(monkeypatch)
    prereg = _prereg(overrides_by_arm={"onpolicy": {"beta": 0.9}})  # onpolicy allows NOTHING
    with pytest.raises(SystemExit) as exc_info:
        tpr.build_q8i_dpo_kwargs(prereg, "onpolicy", 11, tmp_path, True, False)
    assert exc_info.value.code == 27


def test_assert_recipe_exact_exits_27_on_realised_kwarg_diverging_outside_overrides():
    base = {"beta": 0.1, "learning_rate": 5e-5, "seed": 11}
    realised = {"beta": 0.1, "learning_rate": 9e-5, "seed": 11}  # lr changed but NOT declared
    with pytest.raises(SystemExit) as exc_info:
        tpr.assert_recipe_exact(realised, base, allowed_keys=frozenset())
    assert exc_info.value.code == 27


def test_assert_recipe_exact_passes_when_only_declared_keys_differ():
    base = {"beta": 0.1, "learning_rate": 5e-5, "seed": 11}
    realised = {"beta": 0.5, "learning_rate": 5e-5, "seed": 11}
    tpr.assert_recipe_exact(realised, base, allowed_keys=frozenset({"beta"}))  # must not raise


# =============================================================================
# anchor_step1_gate (M15, exit 27) / d1r's step1_gate reused unchanged
# =============================================================================


def test_anchor_step1_gate_passes_at_active_nll_term_and_zero_rewards():
    ln2 = math.log(2)
    tpr.anchor_step1_gate(loss=ln2 + 1.08, rewards_chosen=0.0, rewards_rejected=0.0, rewards_margins=0.0)


def test_anchor_step1_gate_exits_27_when_sft_term_looks_inert():
    ln2 = math.log(2)
    with pytest.raises(SystemExit) as exc_info:
        tpr.anchor_step1_gate(loss=ln2, rewards_chosen=0.0, rewards_rejected=0.0, rewards_margins=0.0)
    assert exc_info.value.code == 27


def test_anchor_step1_gate_exits_27_when_loss_outside_band():
    with pytest.raises(SystemExit) as exc_info:
        tpr.anchor_step1_gate(loss=4.0, rewards_chosen=0.0, rewards_rejected=0.0, rewards_margins=0.0)
    assert exc_info.value.code == 27


def test_anchor_step1_gate_exits_27_when_a_reward_is_nonzero():
    ln2 = math.log(2)
    with pytest.raises(SystemExit) as exc_info:
        tpr.anchor_step1_gate(loss=ln2 + 1.08, rewards_chosen=0.5, rewards_rejected=0.0, rewards_margins=0.0)
    assert exc_info.value.code == 27


def test_make_q8i_step1_callback_anchor_dispatches_to_anchor_gate():
    ln2 = math.log(2)
    run_json = {}
    cb = tpr.make_q8i_step1_callback(run_json, "anchor")
    state = types.SimpleNamespace(global_step=1)
    logs = {"loss": ln2 + 1.08, "rewards/chosen": 0.0, "rewards/rejected": 0.0, "rewards/margins": 0.0}
    result = cb.on_log(args=None, state=state, control="ok", logs=logs)
    assert result == "ok"
    assert run_json["m8_step1"] == logs


def test_make_q8i_step1_callback_anchor_exits_27_on_bad_loss():
    run_json = {}
    cb = tpr.make_q8i_step1_callback(run_json, "anchor")
    state = types.SimpleNamespace(global_step=1)
    logs = {"loss": 4.0, "rewards/chosen": 0.0, "rewards/rejected": 0.0, "rewards/margins": 0.0}
    with pytest.raises(SystemExit) as exc_info:
        cb.on_log(args=None, state=state, control="ok", logs=logs)
    assert exc_info.value.code == 27
    assert run_json["m8_step1"] == logs  # telemetry survives the halt


def test_make_q8i_step1_callback_non_anchor_uses_d1r_step1_gate_and_exits_18():
    run_json = {}
    cb = tpr.make_q8i_step1_callback(run_json, "onpolicy")
    state = types.SimpleNamespace(global_step=1)
    with pytest.raises(SystemExit) as exc_info:
        cb.on_log(args=None, state=state, control="ok", logs={"loss": 0.05, "rewards/margins": 0.0})
    assert exc_info.value.code == 18


def test_make_q8i_step1_callback_non_anchor_passes_at_ln2_zero_margin():
    run_json = {}
    cb = tpr.make_q8i_step1_callback(run_json, "gentle")
    state = types.SimpleNamespace(global_step=1)
    result = cb.on_log(args=None, state=state, control="ok", logs={"loss": 0.6931, "rewards/margins": 0.0})
    assert result == "ok"


def test_make_q8i_step1_callback_fires_once_and_ignores_other_steps():
    run_json = {}
    cb = tpr.make_q8i_step1_callback(run_json, "gentle")
    state1 = types.SimpleNamespace(global_step=1)
    cb.on_log(args=None, state=state1, control="ok", logs={"loss": 0.6931, "rewards/margins": 0.0})
    state2 = types.SimpleNamespace(global_step=2)
    result = cb.on_log(args=None, state=state2, control="marker", logs={"loss": 999.0, "rewards/margins": 999.0})
    assert result == "marker"
    assert run_json["m8_step1"]["loss"] == 0.6931  # untouched


# =============================================================================
# compute_movement / assert_moved (M12, exit 13)
# =============================================================================


def _adapter_dir(tmp_path, name, weight_a, weight_b, layer=12):
    d = tmp_path / name
    d.mkdir()
    key_a = f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_A.weight"
    key_b = f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_B.weight"
    save_file({key_a: weight_a, key_b: weight_b}, str(d / "adapter_model.safetensors"))
    return d


def test_assert_moved_exits_13_on_zero_delta(tmp_path):
    w = torch.tensor([1.0, 2.0, 3.0])
    init_dir = _adapter_dir(tmp_path, "init", w, w.clone())
    trained_dir = _adapter_dir(tmp_path, "trained", w.clone(), w.clone())  # identical -> no movement
    diff = tpr.compute_movement(init_dir, trained_dir, [12, 13, 14, 15])
    with pytest.raises(SystemExit) as exc_info:
        tpr.assert_moved(diff)
    assert exc_info.value.code == 13


def test_assert_moved_records_mean_abs_delta_when_moved(tmp_path):
    w_init = torch.tensor([1.0, 2.0, 3.0])
    w_trained = torch.tensor([1.5, 2.5, 3.5])
    init_dir = _adapter_dir(tmp_path, "init", w_init, w_init.clone())
    trained_dir = _adapter_dir(tmp_path, "trained", w_trained, w_trained.clone())
    diff = tpr.compute_movement(init_dir, trained_dir, [12, 13, 14, 15])
    result = tpr.assert_moved(diff)
    assert result["max_abs_delta"] == pytest.approx(0.5)
    assert result["mean_abs_delta"] == pytest.approx(0.5)


# =============================================================================
# _run_arm: wiring proof (fake trainer/model/peft/trl/dataset_builder, per q42's own pattern)
# =============================================================================


_LIVE_REF_KEY = "base.layers.12.self_attn.q_proj.lora_A.ref.weight"
_LIVE_DEFAULT_KEY = "base.layers.12.self_attn.q_proj.lora_A.default.weight"
_SAVED_KEY = "base.layers.12.self_attn.q_proj.lora_A.weight"


def _make_matching_model_and_saved_dir(tmp_path):
    from local_pipeline import LORA_TARGET_MODULES

    tensor_val = torch.tensor([1.0, 2.0, 3.0])
    ref_tensor = tensor_val.clone()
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
        "target_modules": list(LORA_TARGET_MODULES),
    }))
    return _FakeModel(), saved_dir


def test_run_arm_wires_m8_and_step1_callback_before_train_and_survives_a_raise(tmp_path, monkeypatch):
    """Mirrors 260915-q42's own wiring proof for `_run_sft_dpo_stage`: with peft, trl and
    dataset_builder replaced by fakes, `_run_arm` must wire M8 + the step-1 callback BEFORE
    `trainer.train()`, and telemetry (`persist_log_history`/`record_cuda_peak`) must survive
    even when `trainer.train()` raises."""
    calls: list = []
    model, init_adapter_dir = _make_matching_model_and_saved_dir(tmp_path)

    class FakeTrainer:
        def __init__(self, *a, **kw):
            pass

        def add_callback(self, cb):
            calls.append(("add_callback", cb))

        def train(self):
            calls.append("train")
            raise RuntimeError("boom")

        def save_model(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

        state = types.SimpleNamespace(log_history=[{"step": 1, "loss": 0.05}])

    monkeypatch.setattr(tpr, "chain_check", lambda *a, **kw: calls.append("chain_check"))
    monkeypatch.setattr(tpr, "add_no_think_marker", lambda rows: rows)
    monkeypatch.setattr(tpr, "assert_per_layer_params", lambda *a, **kw: {})
    monkeypatch.setattr(tpr, "assert_trainable_window", lambda *a, **kw: {})

    original_wire_m8 = tpr.wire_m8

    def spy_wire_m8(*a, **kw):
        calls.append("wire_m8")
        return original_wire_m8(*a, **kw)

    monkeypatch.setattr(tpr, "wire_m8", spy_wire_m8)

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
        arm="onpolicy", seed=11, max_steps=2, m8_negative_control=None,
    )
    prereg = _prereg()
    run_json: dict = {}

    with pytest.raises(RuntimeError):
        tpr._run_arm(
            args, prereg, [{"messages": [{"role": "system", "content": "s"},
                                          {"role": "user", "content": "u"},
                                          {"role": "assistant", "content": "r"},
                                          {"role": "assistant", "content": "c"}]}],
            tokenizer=object(), base_model=object(), layers=[12, 13, 14, 15], rank=36,
            out_dir=out_dir, adapter_out=out_dir / "adapter", bf16_flag=True, device="cpu",
            run_json=run_json,
        )

    assert calls.index("chain_check") < calls.index("wire_m8")
    assert calls.index("wire_m8") < calls.index("train")
    assert any(isinstance(c, tuple) and c[0] == "add_callback" for c in calls)
    add_callback_index = next(i for i, c in enumerate(calls) if isinstance(c, tuple) and c[0] == "add_callback")
    assert add_callback_index < calls.index("train")
    assert run_json["m8"]["resolved_ref_adapter_name"] == "ref"
    # telemetry survives the raise (persist_log_history ran in the finally block)
    assert run_json["log_history"] == [{"step": 1, "loss": 0.05}]


# =============================================================================
# arg parser
# =============================================================================


def test_arg_parser_requires_arm_from_allowed_set():
    ap = tpr._build_arg_parser()
    with pytest.raises(SystemExit):
        ap.parse_args([
            "--arm", "bogus", "--layers", "12-15", "--seed", "11", "--pairs", "x.json",
            "--out-dir", "out", "--run-name", "r", "--init-adapter", "a", "--sft-train-run", "s",
        ])


def test_arg_parser_accepts_valid_arm():
    ap = tpr._build_arg_parser()
    args = ap.parse_args([
        "--arm", "gentle", "--layers", "12-15", "--seed", "11", "--pairs", "x.json",
        "--out-dir", "out", "--run-name", "r", "--init-adapter", "a", "--sft-train-run", "s",
    ])
    assert args.arm == "gentle"
    assert args.m8_negative_control is None
