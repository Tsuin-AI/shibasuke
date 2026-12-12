"""GPU-free tests for teacher_dpo_run.py (260913-jo2 T2). No model, no GPU, no network --
every function under test is pure over dicts, argv-shaped values, or tiny synthetic
safetensors files."""
from __future__ import annotations

import hashlib
import json
import os
import sys

os.environ.setdefault("TT_FAKE_LLM", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(os.path.dirname(HERE), "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

import pytest
import torch
from safetensors.torch import save_file

import teacher_dpo_run as tdr  # noqa: E402


PREREG = {
    "model": {"base_model": "HuggingFaceTB/SmolLM3-3B"},
    "capacity": {"num_layers": 36, "params_per_layer_per_rank": 52480, "full_r": 4,
                 "window_r": 36, "window_layers": 4, "trainable_lora_params": 7557120},
    "dpo_recipe": {
        "epochs": 3, "lr": 5e-05, "beta": 0.1, "per_device_batch": 1, "grad_accum": 4,
        "max_grad_norm": 1.0, "overrides": {"max_length": 2048},
    },
}


# ---------------------------------------------------------------------------
# approval gate (G8)
# ---------------------------------------------------------------------------
def test_approval_gate_exits_5_when_missing(tmp_path):
    with pytest.raises(SystemExit) as exc:
        tdr.approval_gate(tmp_path)
    assert exc.value.code == 5


def test_approval_gate_exits_5_on_sha_mismatch(tmp_path):
    prereg_path = tmp_path / "jo2-prereg.json"
    prereg_path.write_text(json.dumps(PREREG), encoding="utf-8")
    approval_path = tmp_path / "260913-jo2-APPROVAL.json"
    approval_path.write_text(json.dumps({"prereg_json_sha256": "deadbeef", "approval_text": "yes"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        tdr.approval_gate(tmp_path)
    assert exc.value.code == 5


def test_approval_gate_passes_on_matching_sha(tmp_path):
    prereg_path = tmp_path / "jo2-prereg.json"
    prereg_path.write_text(json.dumps(PREREG), encoding="utf-8")
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    approval_path = tmp_path / "260913-jo2-APPROVAL.json"
    approval_path.write_text(json.dumps({"prereg_json_sha256": actual_sha, "approval_text": "yes"}), encoding="utf-8")
    approval = tdr.approval_gate(tmp_path)
    assert approval["prereg_json_sha256"] == actual_sha


def test_approval_gate_accepts_corrected_prereg_via_corrections_record(tmp_path):
    """A post-approval prereg Correction (PR-18) is accepted ONLY via an explicit
    corrections[].corrected_prereg_json_sha256 entry -- the original prereg_json_sha256
    field is never silently overwritten to match the new file."""
    original = dict(PREREG)
    original_path = tmp_path / "jo2-prereg.json"
    original_path.write_text(json.dumps(original), encoding="utf-8")
    original_sha = hashlib.sha256(original_path.read_bytes()).hexdigest()

    # Now the prereg is corrected (e.g. a VRAM Correction) -- the file on disk changes.
    corrected = {**original, "corrections": [{"id": 1, "title": "VRAM Correction"}]}
    original_path.write_text(json.dumps(corrected), encoding="utf-8")
    corrected_sha = hashlib.sha256(original_path.read_bytes()).hexdigest()
    assert corrected_sha != original_sha

    approval_path = tmp_path / "260913-jo2-APPROVAL.json"
    approval_path.write_text(json.dumps({
        "prereg_json_sha256": original_sha,  # UNCHANGED -- still the original approval
        "approval_text": "Let's do it",
        "corrections": [{
            "id": 1, "corrected_prereg_json_sha256": corrected_sha,
            "user_choice_verbatim": "Allocator first, then stop backend (Recommended)",
            "title": "VRAM headroom Correction",
        }],
    }), encoding="utf-8")

    approval = tdr.approval_gate(tmp_path)
    # the original field is still exactly what was approved -- untouched.
    assert approval["prereg_json_sha256"] == original_sha


def test_approval_gate_still_rejects_a_prereg_with_no_corrections_record_at_all(tmp_path):
    prereg_path = tmp_path / "jo2-prereg.json"
    prereg_path.write_text(json.dumps(PREREG), encoding="utf-8")
    original_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()

    approval_path = tmp_path / "260913-jo2-APPROVAL.json"
    approval_path.write_text(json.dumps({
        "prereg_json_sha256": original_sha, "approval_text": "yes", "corrections": [],
    }), encoding="utf-8")

    # Now edit the prereg WITHOUT any corrections record for the new hash.
    prereg_path.write_text(json.dumps({**PREREG, "unrecorded_edit": True}), encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        tdr.approval_gate(tmp_path)
    assert exc.value.code == 5


# ---------------------------------------------------------------------------
# G0 env check
# ---------------------------------------------------------------------------
def test_g0_env_check_passes(monkeypatch):
    monkeypatch.setenv("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")
    monkeypatch.setenv("TWIN_TRAIN_4BIT", "false")
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)
    report = tdr.g0_env_check(PREREG)
    assert report["TWIN_BASE_MODEL"] == "HuggingFaceTB/SmolLM3-3B"


def test_g0_env_check_exits_2_on_wrong_base_model(monkeypatch):
    monkeypatch.setenv("TWIN_BASE_MODEL", "some/other-model")
    monkeypatch.setenv("TWIN_TRAIN_4BIT", "false")
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)
    with pytest.raises(SystemExit) as exc:
        tdr.g0_env_check(PREREG)
    assert exc.value.code == 2


def test_g0_env_check_exits_2_on_4bit_true(monkeypatch):
    monkeypatch.setenv("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")
    monkeypatch.setenv("TWIN_TRAIN_4BIT", "true")
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)
    with pytest.raises(SystemExit) as exc:
        tdr.g0_env_check(PREREG)
    assert exc.value.code == 2


def test_g0_env_check_exits_2_when_target_modules_set(monkeypatch):
    monkeypatch.setenv("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")
    monkeypatch.setenv("TWIN_TRAIN_4BIT", "false")
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", "attn")
    with pytest.raises(SystemExit) as exc:
        tdr.g0_env_check(PREREG)
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# resolve_rank
# ---------------------------------------------------------------------------
def test_resolve_rank_full():
    assert tdr.resolve_rank(list(range(36)), PREREG) == 4


def test_resolve_rank_window():
    assert tdr.resolve_rank([8, 9, 10, 11], PREREG) == 36


def test_resolve_rank_raises_on_odd_window():
    with pytest.raises(ValueError):
        tdr.resolve_rank([8, 9, 10], PREREG)


# ---------------------------------------------------------------------------
# NO_THINK marker
# ---------------------------------------------------------------------------
def test_add_no_think_marker_touches_system_only():
    rows = [{
        "id": "p1",
        "messages": [
            {"role": "system", "content": "You are a teacher."},
            {"role": "user", "content": "essay here"},
            {"role": "assistant", "content": "rejected"},
            {"role": "assistant", "content": "chosen"},
        ],
    }]
    out = tdr.add_no_think_marker(rows)
    assert out[0]["messages"][0]["content"] == "You are a teacher." + tdr.NO_THINK_MARKER
    assert out[0]["messages"][1]["content"] == "essay here"
    assert out[0]["messages"][2]["content"] == "rejected"
    assert out[0]["messages"][3]["content"] == "chosen"
    # the original row is untouched -- the stored pairs file stays marker-free.
    assert rows[0]["messages"][0]["content"] == "You are a teacher."


# ---------------------------------------------------------------------------
# DPO kwargs from prereg
# ---------------------------------------------------------------------------
def test_build_dpo_kwargs_from_prereg_values(tmp_path):
    kwargs = tdr.build_dpo_kwargs_from_prereg(PREREG, seed=12, out_dir=tmp_path, bf16_flag=True, use_reentrant=False)
    assert kwargs["learning_rate"] == 5e-05
    assert kwargs["num_train_epochs"] == 3
    assert kwargs["beta"] == 0.1
    assert kwargs["max_length"] == 2048
    assert kwargs["seed"] == 12
    assert kwargs["data_seed"] == 12
    assert kwargs["bf16"] is True
    assert kwargs["per_device_train_batch_size"] == 1
    assert kwargs["gradient_accumulation_steps"] == 4


def test_build_dpo_kwargs_max_steps_overrides_epochs(tmp_path):
    kwargs = tdr.build_dpo_kwargs_from_prereg(PREREG, seed=11, out_dir=tmp_path, bf16_flag=False, use_reentrant=True, max_steps=8)
    assert kwargs["max_steps"] == 8
    assert "num_train_epochs" not in kwargs


# ---------------------------------------------------------------------------
# per-layer param assertion (M2)
# ---------------------------------------------------------------------------
class _FakeParam:
    def __init__(self, n, requires_grad=True):
        self._n = n
        self.requires_grad = requires_grad

    def numel(self):
        return self._n


def test_assert_per_layer_params_window_r36():
    window = [8, 9, 10, 11]
    named = [(f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.default.weight",
              _FakeParam(1_889_280)) for i in window]
    report = tdr.assert_per_layer_params(named, window, rank=36)
    assert report["expected_per_layer_in_window"] == 1_889_280
    assert report["total"] == 7_557_120


def test_assert_per_layer_params_full_r4():
    window = list(range(36))
    named = [(f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.default.weight",
              _FakeParam(209_920)) for i in window]
    report = tdr.assert_per_layer_params(named, window, rank=4)
    assert report["expected_per_layer_in_window"] == 209_920
    assert report["total"] == 7_557_120


def test_assert_per_layer_params_raises_on_param_outside_window():
    window = [8, 9, 10, 11]
    named = [(f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.default.weight",
              _FakeParam(1_889_280)) for i in window]
    named.append(("base_model.model.model.layers.20.self_attn.q_proj.lora_A.default.weight", _FakeParam(100)))
    with pytest.raises(SystemExit) as exc:
        tdr.assert_per_layer_params(named, window, rank=36)
    assert exc.value.code == 11


def test_assert_per_layer_params_raises_on_wrong_total():
    window = [8, 9, 10, 11]
    named = [(f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.default.weight",
              _FakeParam(1_889_280 - 1)) for i in window]
    with pytest.raises(SystemExit) as exc:
        tdr.assert_per_layer_params(named, window, rank=36)
    assert exc.value.code == 11


# ---------------------------------------------------------------------------
# distinct init hashes (M5)
# ---------------------------------------------------------------------------
def test_assert_distinct_inits_passes_on_all_distinct():
    tdr.assert_distinct_inits(["a", "b", "c", "d"])  # no raise


def test_assert_distinct_inits_raises_on_duplicate():
    with pytest.raises(SystemExit) as exc:
        tdr.assert_distinct_inits(["a", "b", "a", "d"])
    assert exc.value.code == 14


# ---------------------------------------------------------------------------
# lora_A sha256 (pure tensor arithmetic over a tiny safetensors file)
# ---------------------------------------------------------------------------
def test_lora_a_sha256_from_dir_deterministic_and_ignores_lora_b(tmp_path):
    torch.manual_seed(0)
    tensors_1 = {
        "layers.0.q_proj.lora_A.default.weight": torch.randn(4, 8),
        "layers.0.q_proj.lora_B.default.weight": torch.zeros(8, 4),
    }
    d1 = tmp_path / "init1"
    d1.mkdir()
    save_file(tensors_1, str(d1 / "adapter_model.safetensors"))

    tensors_2 = dict(tensors_1)
    tensors_2["layers.0.q_proj.lora_B.default.weight"] = torch.ones(8, 4)  # only B differs
    d2 = tmp_path / "init2"
    d2.mkdir()
    save_file(tensors_2, str(d2 / "adapter_model.safetensors"))

    h1 = tdr.lora_a_sha256_from_dir(d1)
    h2 = tdr.lora_a_sha256_from_dir(d2)
    assert len(h1) == 64
    assert h1 == h2  # lora_A unchanged -> same hash even though lora_B differs

    tensors_3 = dict(tensors_1)
    tensors_3["layers.0.q_proj.lora_A.default.weight"] = torch.randn(4, 8) + 100.0
    d3 = tmp_path / "init3"
    d3.mkdir()
    save_file(tensors_3, str(d3 / "adapter_model.safetensors"))
    h3 = tdr.lora_a_sha256_from_dir(d3)
    assert h3 != h1


# ---------------------------------------------------------------------------
# template gate (M1) -- injected trl helper, no real trl/model dependency
# ---------------------------------------------------------------------------
class _FakeTokenizer:
    """Mirrors the one real behavior this gate depends on (verified live on tsuin-s2,
    see template_gate's docstring): a literal NO_THINK_MARKER in the system content
    renders IDENTICALLY to the marker-free content rendered with an explicit
    enable_thinking=False kwarg. Real SmolLM3 achieves this by parsing the marker out
    of the content and rewriting a metadata line; this fake just strips the marker
    before serializing, which is enough to exercise template_gate's own wiring without
    needing the real tokenizer."""

    def apply_chat_template(self, messages, **kwargs):  # noqa: ARG002
        normalized = [{**m, "content": m["content"].replace(tdr.NO_THINK_MARKER, "")} for m in messages]
        return "RENDER:" + json.dumps(normalized, sort_keys=True)


def test_template_gate_passes_when_renders_match():
    tok = _FakeTokenizer()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

    def fake_trl(example, tokenizer):
        return {"prompt": tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True)}

    result = tdr.template_gate(tok, messages, trl_chat_template_fn=fake_trl)
    assert result.startswith("RENDER:")
    assert tdr.NO_THINK_MARKER not in result


def test_template_gate_passes_marker_appended_system_to_trl_fn():
    """Regression test for the bug caught live on tsuin-s2's first Stage-1 smoke run:
    an earlier version of this gate passed the marker-FREE system content to the trl
    function, which can never match the eval's enable_thinking=False render (trl's own
    default enable_thinking is True). The trl callable MUST receive the marker-appended
    system content."""
    tok = _FakeTokenizer()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    captured = {}

    def fake_trl(example, tokenizer):
        captured["system_content"] = example["prompt"][0]["content"]
        return {"prompt": tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True)}

    tdr.template_gate(tok, messages, trl_chat_template_fn=fake_trl)
    assert captured["system_content"] == "sys" + tdr.NO_THINK_MARKER


def test_template_gate_exits_10_on_mismatch():
    tok = _FakeTokenizer()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

    def fake_trl_mismatched(example, tokenizer):  # noqa: ARG001
        return {"prompt": "SOMETHING ELSE ENTIRELY"}

    with pytest.raises(SystemExit) as exc:
        tdr.template_gate(tok, messages, trl_chat_template_fn=fake_trl_mismatched)
    assert exc.value.code == 10
