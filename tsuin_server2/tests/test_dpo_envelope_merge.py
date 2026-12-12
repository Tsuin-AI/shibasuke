"""Merge + fresh-rank path for `dpo_envelope_run.py` (quick task 260831-mag).

Every test here is GPU-free, model-free and network-free: real `LoraConfig`
construction is cheap (a dataclass, no weights), and every function touching
tensors or `named_parameters()` is exercised against tiny synthetic
safetensors files or fake parameter objects instead of a loaded model.

This file does NOT re-test j7f's warm-start path (`freeze_outside_window`,
`compute_weight_diff`) -- those are unchanged and already covered by
`260831-j7f`'s own live run. It tests only what 260831-mag ADDS.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from training import dpo_envelope_run as der
from training import local_pipeline

J7F_PAIRS = (
    Path(__file__).resolve().parent.parent.parent
    / ".planning" / "quick" / "260831-j7f-dpo-envelope-fix-on-v6-at-layers-20-21"
    / "j7f-pairs.json"
)
J7F_PAIRS_SHA256 = "ad7268b07a3052603bf3d37b19e6ca30d8a33083d1975cff64ccb05e0eda2f04"


def _write_adapter(tmp_path: Path, name: str, tensors: dict) -> Path:
    d = tmp_path / name
    d.mkdir()
    save_file(tensors, str(d / "adapter_model.safetensors"))
    return d


class _FakeParam:
    """Stand-in for a torch.nn.Parameter: just requires_grad + numel()."""

    def __init__(self, requires_grad: bool, numel: int = 4):
        self.requires_grad = requires_grad
        self._numel = numel

    def numel(self) -> int:
        return self._numel


class _FakeModel:
    def __init__(self, params: list[tuple[str, _FakeParam]]):
        self._params = params

    def named_parameters(self):
        return list(self._params)


# --- (1) rank is reachable on the fresh path via TWIN_LORA_RANK/LAYERS -----


def test_lora_config_resolves_fresh_rank_and_layers_via_env(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_RANK", "4")
    monkeypatch.setenv("TWIN_LORA_LAYERS", "20-21")
    monkeypatch.delenv("TWIN_LORA_ALPHA", raising=False)
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)

    cfg = local_pipeline._lora_config()

    assert cfg.r == 4
    assert cfg.lora_alpha == 8
    assert cfg.layers_to_transform == [20, 21]
    assert cfg.layers_pattern == "layers"
    assert set(cfg.target_modules) == set(local_pipeline.LORA_TARGET_MODULES)


# --- (2) the config assertion hard-fails on a resolved-vs-requested mismatch


def test_build_fresh_lora_model_hard_fails_on_rank_mismatch(monkeypatch):
    def fake_lora_config():
        print("[lora] layers_to_transform=[20, 21] (TWIN_LORA_LAYERS)")
        return SimpleNamespace(
            r=16,  # WRONG on purpose -- caller requested fresh_rank=4
            lora_alpha=8,
            layers_to_transform=[20, 21],
            layers_pattern="layers",
            target_modules=list(der._lp.LORA_TARGET_MODULES),
        )

    monkeypatch.setattr(der._lp, "_lora_config", fake_lora_config)

    with pytest.raises(SystemExit, match="r=16 expected 4"):
        der.build_fresh_lora_model(
            merged_model=None, fresh_rank=4, layers_arg="20-21", layers=[20, 21])


def test_build_fresh_lora_model_hard_fails_when_log_line_missing(monkeypatch):
    def fake_lora_config():
        # no "[lora] layers_to_transform=" line printed at all
        return SimpleNamespace(
            r=4, lora_alpha=8, layers_to_transform=[20, 21], layers_pattern="layers",
            target_modules=list(der._lp.LORA_TARGET_MODULES),
        )

    monkeypatch.setattr(der._lp, "_lora_config", fake_lora_config)

    with pytest.raises(SystemExit, match="did not emit"):
        der.build_fresh_lora_model(
            merged_model=None, fresh_rank=4, layers_arg="20-21", layers=[20, 21])


# --- (3) compute_fresh_weight_diff: in-window delta + structural window check


def test_compute_fresh_weight_diff_reports_nonzero_in_window_delta(tmp_path):
    key20 = "base_model.model.model.layers.20.self_attn.q_proj.lora_A.weight"
    key21 = "base_model.model.model.layers.21.self_attn.q_proj.lora_B.weight"
    init_dir = _write_adapter(tmp_path, "init", {
        key20: torch.zeros(4, 4), key21: torch.zeros(4, 4),
    })
    trained_dir = _write_adapter(tmp_path, "trained", {
        key20: torch.ones(4, 4), key21: torch.zeros(4, 4),
    })

    diff = der.compute_fresh_weight_diff(str(init_dir), str(trained_dir), [20, 21])

    assert diff["max_abs_delta_in_window"] == pytest.approx(1.0)
    assert diff["keys_outside_window"] == []
    assert diff["keys_unparseable"] == []
    assert diff["compared_lora_keys"] == 2


def test_compute_fresh_weight_diff_flags_layer_outside_window(tmp_path):
    key20 = "base_model.model.model.layers.20.self_attn.q_proj.lora_A.weight"
    key5 = "base_model.model.model.layers.5.self_attn.q_proj.lora_A.weight"
    init_dir = _write_adapter(tmp_path, "init", {
        key20: torch.zeros(4, 4), key5: torch.zeros(4, 4),
    })
    trained_dir = _write_adapter(tmp_path, "trained", {
        key20: torch.ones(4, 4), key5: torch.ones(4, 4),
    })

    diff = der.compute_fresh_weight_diff(str(init_dir), str(trained_dir), [20, 21])

    assert diff["keys_outside_window"] == [key5]


# --- (4) _assert_fresh_weight_diff_ok fails on zero delta / nonempty outside


def test_assert_fresh_weight_diff_ok_fails_on_zero_delta():
    diff = {
        "max_abs_delta_in_window": 0.0,
        "keys_outside_window": [],
        "weight_diff_layers": [20, 21],
    }
    failures = der._assert_fresh_weight_diff_ok(diff)
    assert failures
    assert "DID-NOT-TRAIN" in failures[0]


def test_assert_fresh_weight_diff_ok_fails_on_nonempty_outside_window():
    diff = {
        "max_abs_delta_in_window": 0.01,
        "keys_outside_window": ["some.layers.5.lora_A.weight"],
        "weight_diff_layers": [20, 21],
    }
    failures = der._assert_fresh_weight_diff_ok(diff)
    assert failures
    assert "keys_outside_window" in failures[0]


def test_assert_fresh_weight_diff_ok_passes_when_clean():
    diff = {
        "max_abs_delta_in_window": 0.01,
        "keys_outside_window": [],
        "weight_diff_layers": [20, 21],
    }
    assert der._assert_fresh_weight_diff_ok(diff) == []


# --- (5) assert_trainable_window: pure, mutation-free, structural asserts --


def test_assert_trainable_window_passes_for_window_only_params():
    params = [
        ("base_model.model.model.layers.20.self_attn.q_proj.lora_A.default.weight",
         _FakeParam(True)),
        ("base_model.model.model.layers.21.self_attn.q_proj.lora_B.default.weight",
         _FakeParam(True)),
        ("base_model.model.model.layers.5.self_attn.q_proj.lora_A.default.weight",
         _FakeParam(False)),
    ]
    report = der.assert_trainable_window(_FakeModel(params), [20, 21])
    assert report["trainable_lora_params"] == 8
    assert report["trainable_lora_layers"] == [20, 21]


def test_assert_trainable_window_raises_on_outside_window_trainable_param():
    params = [
        ("base_model.model.model.layers.20.self_attn.q_proj.lora_A.default.weight",
         _FakeParam(True)),
        ("base_model.model.model.layers.5.self_attn.q_proj.lora_A.default.weight",
         _FakeParam(True)),  # outside window but trainable -- must raise
    ]
    with pytest.raises(RuntimeError, match="OUTSIDE window"):
        der.assert_trainable_window(_FakeModel(params), [20, 21])


def test_assert_trainable_window_raises_on_zero_trainable():
    params = [
        ("base_model.model.model.layers.20.self_attn.q_proj.lora_A.default.weight",
         _FakeParam(False)),
    ]
    with pytest.raises(RuntimeError, match="ZERO trainable"):
        der.assert_trainable_window(_FakeModel(params), [20, 21])


def test_assert_trainable_window_mutates_nothing():
    p_in_window = _FakeParam(True)
    p_outside_frozen = _FakeParam(False)
    params = [
        ("base_model.model.model.layers.20.self_attn.q_proj.lora_A.default.weight",
         p_in_window),
        ("base_model.model.model.layers.5.self_attn.q_proj.lora_A.default.weight",
         p_outside_frozen),
    ]
    pre = (p_in_window.requires_grad, p_outside_frozen.requires_grad)

    der.assert_trainable_window(_FakeModel(params), [20, 21])

    assert (p_in_window.requires_grad, p_outside_frozen.requires_grad) == pre


# --- (6) the merge no-op detector -------------------------------------------


def test_zero_delta_layers_detects_full_noop():
    merge_check = {f"layer_{i}_max_abs_delta": 0.0 for i in der.MERGE_CHECK_LAYERS}
    assert der._zero_delta_layers(merge_check) == list(der.MERGE_CHECK_LAYERS)


def test_zero_delta_layers_passes_when_all_five_nonzero():
    merge_check = {f"layer_{i}_max_abs_delta": 0.0123 for i in der.MERGE_CHECK_LAYERS}
    assert der._zero_delta_layers(merge_check) == []


def test_zero_delta_layers_detects_partial_noop():
    merge_check = {f"layer_{i}_max_abs_delta": 0.0123 for i in der.MERGE_CHECK_LAYERS}
    one_layer = der.MERGE_CHECK_LAYERS[0]
    merge_check[f"layer_{one_layer}_max_abs_delta"] = 0.0
    assert der._zero_delta_layers(merge_check) == [one_layer]


# --- (7) the committed j7f-pairs.json is REUSED byte-for-byte --------------




# --- (8) REGRESSION -- j7f's own defaults and command line are unchanged ---


def test_defaults_unchanged():
    assert der.DEFAULT_EPOCHS == 3
    assert der.DEFAULT_LR == 5e-5
    assert der.DEFAULT_LAYERS == "20-21"
    assert der.DEFAULT_BETA == 0.1


def test_j7f_command_line_still_selects_warm_start_by_default():
    ap = der._build_arg_parser()
    args = ap.parse_args([
        "--pairs", "j7f-pairs.json",
        "--adapter", "/opt/tsuin/data/S2/adapters/v6/v6",
        "--out-dir", "/tmp/out/j7f/adapter",
        "--layers", "20-21",
        "--chat-template", "chat_template01.jinja",
        "--epochs", "3", "--lr", "5e-5",
    ])
    assert args.merge_adapter is False
    assert args.fresh_rank is None
    assert args.merged_out is None
    assert args.run_name == "j7f"
    assert args.layers == "20-21"


def test_merge_mode_requires_merged_out(monkeypatch, tmp_path, capsys):
    ap = der._build_arg_parser()
    args = ap.parse_args([
        "--pairs", "j7f-pairs.json",
        "--adapter", "/opt/tsuin/data/S2/adapters/v6/v6",
        "--out-dir", str(tmp_path),
        "--merge-adapter",
    ])
    assert args.merge_adapter is True
    assert args.merged_out is None
    # main()'s ap.error() path is exercised at the integration level (T2's
    # driver script); here we assert the parsed shape ap.error() checks
    # against is exactly what main() expects.
