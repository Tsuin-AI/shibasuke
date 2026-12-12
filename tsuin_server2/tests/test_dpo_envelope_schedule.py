"""Schedule wiring + provenance tests for `dpo_envelope_run.py` (quick task
260831-ora, T-ora-01). Every test here is GPU-free, model-free and
network-free -- `_build_arg_parser()`, `_build_dpo_kwargs`,
`expected_trainable_lora_params` and `hash_merged_dir` are all pure
functions/dataclasses over argv, dicts and tiny synthetic files.

This file does NOT re-test j7f's warm-start path or mag's merge-path
mechanics already covered by `test_dpo_envelope_merge.py` -- it tests only
what 260831-ora ADDS: that the schedule (--epochs/--lr) reaches DPOConfig,
that a requested rank's expected trainable-param count is derivable and
checked, that a merged directory hashes stably, and that the local-source-SHA
provenance miss (mag's `UNKNOWN` regression) is fixed with a documented
fallback chain.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from training import dpo_envelope_run as der
from training import local_pipeline

J7F_PAIRS = (
    Path(__file__).resolve().parent.parent.parent
    / ".planning" / "quick" / "260831-j7f-dpo-envelope-fix-on-v6-at-layers-20-21"
    / "j7f-pairs.json"
)
J7F_PAIRS_SHA256 = "ad7268b07a3052603bf3d37b19e6ca30d8a33083d1975cff64ccb05e0eda2f04"

ARM_A_ARGV = [
    "--pairs", "j7f-pairs.json",
    "--adapter", "/opt/tsuin/data/S2/adapters/v6/v6",
    "--merge-adapter", "--fresh-rank", "16",
    "--merged-out", "/tmp/out/ora/merged-v6",
    "--out-dir", "/tmp/out/ora/adapter-r16",
    "--layers", "20-21",
    "--chat-template", "chat_template01.jinja",
    "--epochs", "1", "--lr", "5e-6",
    "--run-name", "ora-r16",
]
ARM_B_ARGV = [
    "--pairs", "j7f-pairs.json",
    "--adapter", "/tmp/adapters/v6",
    "--merge-adapter", "--fresh-rank", "4",
    "--merged-out", "/tmp/out/ora/merged-v6",
    "--out-dir", "/tmp/out/ora/adapter-r4",
    "--layers", "20-21",
    "--chat-template", "chat_template01.jinja",
    "--epochs", "1", "--lr", "5e-6",
    "--run-name", "ora-r4",
]
MAG_ARGV = [
    "--pairs", "j7f-pairs.json",
    "--adapter", "/opt/tsuin/data/S2/adapters/v6/v6",
    "--merge-adapter", "--fresh-rank", "4",
    "--merged-out", "/tmp/out/mag/merged-v6",
    "--out-dir", "/tmp/out/mag/adapter",
    "--layers", "20-21",
    "--chat-template", "chat_template01.jinja",
    "--epochs", "3", "--lr", "5e-5",
    "--run-name", "mag",
]


# --- (1) argv parsing for both arms ------------------------------------


def test_arm_a_argv_parses_as_expected():
    ap = der._build_arg_parser()
    args = ap.parse_args(ARM_A_ARGV)
    assert args.epochs == 1
    assert args.lr == 5e-6
    assert args.fresh_rank == 16
    assert args.merge_adapter is True
    assert args.layers == "20-21"
    assert args.beta == der.DEFAULT_BETA == 0.1
    assert args.run_name == "ora-r16"


def test_arm_b_argv_parses_as_expected():
    ap = der._build_arg_parser()
    args = ap.parse_args(ARM_B_ARGV)
    assert args.epochs == 1
    assert args.lr == 5e-6
    assert args.fresh_rank == 4
    assert args.merge_adapter is True
    assert args.layers == "20-21"
    assert args.beta == der.DEFAULT_BETA == 0.1
    assert args.run_name == "ora-r4"


# --- (2) _build_dpo_kwargs carries the schedule through, and only the
#         schedule differs from mag's own args at the same call site --------


def test_build_dpo_kwargs_carries_ora_schedule():
    ap = der._build_arg_parser()
    args = ap.parse_args(ARM_A_ARGV)
    kwargs = der._build_dpo_kwargs(args, Path("/tmp/out/ora/adapter-r16"), bf16_flag=True,
                                    use_reentrant=True)
    assert kwargs["num_train_epochs"] == 1
    assert kwargs["learning_rate"] == 5e-6
    assert kwargs["beta"] == 0.1
    assert kwargs["seed"] == 42
    assert kwargs["per_device_train_batch_size"] == 1
    assert kwargs["gradient_accumulation_steps"] == 4
    assert kwargs["max_length"] == 1500
    assert kwargs["max_grad_norm"] == 1.0
    assert kwargs["bf16"] is True
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": True}


def test_build_dpo_kwargs_carries_mags_schedule_unchanged():
    """Proves the extraction changed nothing: mag's own argv (3 epochs,
    5e-5) still resolves to mag's own DPOConfig kwargs through the SAME
    extracted function."""
    ap = der._build_arg_parser()
    args = ap.parse_args(MAG_ARGV)
    kwargs = der._build_dpo_kwargs(args, Path("/tmp/out/mag/adapter"), bf16_flag=True,
                                    use_reentrant=True)
    assert kwargs["num_train_epochs"] == 3
    assert kwargs["learning_rate"] == 5e-5


def test_build_dpo_kwargs_omits_bf16_when_flag_false():
    ap = der._build_arg_parser()
    args = ap.parse_args(ARM_A_ARGV)
    kwargs = der._build_dpo_kwargs(args, Path("/tmp/out"), bf16_flag=False, use_reentrant=False)
    assert "bf16" not in kwargs
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}


# --- (3) TWIN_LORA_RANK=16 resolves r=16, alpha=32 (the r=16 analogue of
#         mag's own r=4 test) -- alpha/r stays 2.0 at BOTH ranks -----------


def test_lora_config_resolves_r16_via_env(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_RANK", "16")
    monkeypatch.setenv("TWIN_LORA_LAYERS", "20-21")
    monkeypatch.delenv("TWIN_LORA_ALPHA", raising=False)
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)

    cfg = local_pipeline._lora_config()

    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_alpha / cfg.r == 2.0
    assert cfg.layers_to_transform == [20, 21]
    assert cfg.layers_pattern == "layers"
    assert set(cfg.target_modules) == set(local_pipeline.LORA_TARGET_MODULES)
    assert len(cfg.target_modules) == 7


def test_lora_config_resolves_r4_via_env_alpha_over_rank_also_2(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_RANK", "4")
    monkeypatch.setenv("TWIN_LORA_LAYERS", "20-21")
    monkeypatch.delenv("TWIN_LORA_ALPHA", raising=False)
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)

    cfg = local_pipeline._lora_config()

    assert cfg.r == 4
    assert cfg.lora_alpha == 8
    assert cfg.lora_alpha / cfg.r == 2.0


# --- (4) expected_trainable_lora_params: measured constant, shape-gated ----


def test_expected_trainable_lora_params_r16():
    n = der.expected_trainable_lora_params(16, [20, 21], local_pipeline.LORA_TARGET_MODULES)
    assert n == 1_679_360


def test_expected_trainable_lora_params_r4():
    n = der.expected_trainable_lora_params(4, [20, 21], local_pipeline.LORA_TARGET_MODULES)
    assert n == 419_840


def test_expected_trainable_lora_params_none_for_different_window():
    n = der.expected_trainable_lora_params(16, [9, 10], local_pipeline.LORA_TARGET_MODULES)
    assert n is None


def test_expected_trainable_lora_params_none_for_narrowed_target_set():
    narrowed = [m for m in local_pipeline.LORA_TARGET_MODULES if m != "gate_proj"]
    n = der.expected_trainable_lora_params(16, [20, 21], narrowed)
    assert n is None


def test_expected_trainable_lora_params_layer_order_independent():
    n = der.expected_trainable_lora_params(4, [21, 20], local_pipeline.LORA_TARGET_MODULES)
    assert n == 419_840


# --- (5) the trainable-count hard check (integration-shaped, no GPU) -------


def test_trainable_count_mismatch_is_detectable_before_train():
    """Mirrors main()'s own comparison: expected vs freeze_report's actual
    count. This is the GPU-free proof that a wrong rank would be caught --
    main()'s own SystemExit wiring is exercised at the integration level
    (T-ora-02's driver scripts), not re-invoked here without a GPU."""
    expected = der.expected_trainable_lora_params(16, [20, 21], local_pipeline.LORA_TARGET_MODULES)
    wrong_freeze_report = {"trainable_lora_params": 419_840}  # r=4's count, not r=16's
    assert expected != wrong_freeze_report["trainable_lora_params"]

    right_freeze_report = {"trainable_lora_params": 1_679_360}
    assert expected == right_freeze_report["trainable_lora_params"]


# --- (6) hash_merged_dir: stable, order-independent, sensitive to bytes ----


def _write_shard(directory: Path, name: str, tensor: torch.Tensor) -> None:
    save_file({"w": tensor}, str(directory / name))


def test_hash_merged_dir_stable_across_two_calls(tmp_path):
    d = tmp_path / "merged"
    d.mkdir()
    _write_shard(d, "model-00001-of-00002.safetensors", torch.zeros(4, 4))
    _write_shard(d, "model-00002-of-00002.safetensors", torch.ones(4, 4))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")

    h1 = der.hash_merged_dir(d)
    h2 = der.hash_merged_dir(d)

    assert h1["combined_sha256"] == h2["combined_sha256"]
    assert len(h1["files"]) == 3


def test_hash_merged_dir_changes_when_a_shard_changes(tmp_path):
    d = tmp_path / "merged"
    d.mkdir()
    _write_shard(d, "model-00001-of-00001.safetensors", torch.zeros(4, 4))
    h1 = der.hash_merged_dir(d)

    _write_shard(d, "model-00001-of-00001.safetensors", torch.ones(4, 4))
    h2 = der.hash_merged_dir(d)

    assert h1["combined_sha256"] != h2["combined_sha256"]


def test_hash_merged_dir_independent_of_listing_order(tmp_path):
    d1 = tmp_path / "merged1"
    d1.mkdir()
    _write_shard(d1, "b-shard.safetensors", torch.ones(2, 2))
    _write_shard(d1, "a-shard.safetensors", torch.zeros(2, 2))

    d2 = tmp_path / "merged2"
    d2.mkdir()
    _write_shard(d2, "a-shard.safetensors", torch.zeros(2, 2))
    _write_shard(d2, "b-shard.safetensors", torch.ones(2, 2))

    assert der.hash_merged_dir(d1)["combined_sha256"] == der.hash_merged_dir(d2)["combined_sha256"]


# --- (7) source-SHA fallback chain ------------------------------------


def test_source_sha_fallback_prefers_generic_name(monkeypatch):
    monkeypatch.setenv("DPO_ENVELOPE_LOCAL_SOURCE_SHA", "abc123")
    monkeypatch.setenv("J7F_LOCAL_SOURCE_SHA", "def456")
    assert der._resolve_local_source_sha() == "abc123"


def test_source_sha_fallback_falls_back_to_j7f_name(monkeypatch):
    monkeypatch.delenv("DPO_ENVELOPE_LOCAL_SOURCE_SHA", raising=False)
    monkeypatch.setenv("J7F_LOCAL_SOURCE_SHA", "def456")
    assert der._resolve_local_source_sha() == "def456"


def test_source_sha_fallback_yields_unknown_when_neither_set(monkeypatch):
    monkeypatch.delenv("DPO_ENVELOPE_LOCAL_SOURCE_SHA", raising=False)
    monkeypatch.delenv("J7F_LOCAL_SOURCE_SHA", raising=False)
    assert der._resolve_local_source_sha() == "UNKNOWN"


def test_mags_exact_failure_mode_still_yields_unknown(monkeypatch):
    """Pins the regression as UNDERSTOOD rather than silently fixed: mag's
    driver exported ONLY `MAG_LOCAL_SOURCE_SHA`, which neither fallback name
    recognises, so mag's own run correctly still reads UNKNOWN under this
    fix -- the fix targets FUTURE drivers exporting the generic name, not a
    retroactive rewrite of mag's already-committed result."""
    monkeypatch.delenv("DPO_ENVELOPE_LOCAL_SOURCE_SHA", raising=False)
    monkeypatch.delenv("J7F_LOCAL_SOURCE_SHA", raising=False)
    monkeypatch.setenv("MAG_LOCAL_SOURCE_SHA", "3c53261+dpo_envelope_run.py(T-mag-01, committed)")
    assert der._resolve_local_source_sha() == "UNKNOWN"


# --- (8) REGRESSION -- j7f's and mag's own defaults/command lines hold -----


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


def test_mag_command_line_still_resolves_r4_3ep_5e5():
    ap = der._build_arg_parser()
    args = ap.parse_args(MAG_ARGV)
    assert args.merge_adapter is True
    assert args.fresh_rank == 4
    assert args.epochs == 3
    assert args.lr == 5e-5
    assert args.run_name == "mag"


# --- (9) the committed j7f-pairs.json: reused byte-for-byte, and the
#         pairs-diversity figure (12 distinct nat-* prompts, NOT 14) --------




