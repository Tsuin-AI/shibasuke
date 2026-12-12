"""Tests for training/local_pipeline.py (03-06 Task 2, D-01b/D-07/D-05/TRN-03/TRN-04).

Per this plan's environment_notes: NO GPU/model execution here -- these are
STATIC source assertions (parsed module + py_compile) proving the module's
CLI wiring, dataset-builder reuse, and the MPS-safety/discipline
requirements the plan's <acceptance_criteria> spell out. The real
BC->DPO->PPO run (loading the actual 3B model, executing PPO steps) is
03-07's live-run job, not this unit suite's.
"""

from __future__ import annotations

import os
import py_compile
from pathlib import Path

_MODULE_PATH = Path(__file__).resolve().parent.parent / "training" / "local_pipeline.py"
_SOURCE = _MODULE_PATH.read_text(encoding="utf-8")


def test_module_compiles():
    py_compile.compile(str(_MODULE_PATH), doraise=True)


def test_module_imports_without_the_training_stack_installed():
    # All heavy ML imports must be deferred inside run()/its helpers, not
    # at module top-level, so this module stays importable (and its CLI/
    # argparse wiring testable) in an environment without torch/transformers/
    # peft/trl/trl_0_11_4 installed -- mirrors modal_app.py's convention.
    import training.local_pipeline as local_pipeline  # noqa: F401


def test_argparse_exposes_dev_id_config_file_result_file():
    import training.local_pipeline as local_pipeline

    args = local_pipeline._parse_args(
        ["--dev-id", "demo-dev", "--config-file", "/tmp/config.json", "--result-file", "/tmp/result.json"]
    )
    assert args.dev_id == "demo-dev"
    assert args.config_file == "/tmp/config.json"
    assert args.result_file == "/tmp/result.json"


def test_reuses_dataset_builder_functions():
    assert "split_heldout" in _SOURCE
    assert "build_sft_dataset" in _SOURCE
    assert "build_dpo_dataset" in _SOURCE
    assert "build_ppo_dataset" in _SOURCE


def test_reuses_reward_and_validation_gate():
    assert "SimilarityReward" in _SOURCE
    assert "block_if_invalid" in _SOURCE

    block_if_invalid_pos = _SOURCE.index("block_if_invalid(reward")
    ppo_step_pos = _SOURCE.index("ppo_trainer.step(")
    assert block_if_invalid_pos < ppo_step_pos, (
        "block_if_invalid must be called BEFORE the PPO step loop (pre-flight gate, TRN-04)"
    )


def test_adaptive_kl_control_and_kl_logging_present():
    assert "adap_kl_ctrl" in _SOURCE
    assert "objective/kl" in _SOURCE
    assert "log_stats" in _SOURCE


def test_ppo_max_steps_is_env_tunable():
    assert "TWIN_PPO_MAX_STEPS" in _SOURCE


def test_sft_epochs_is_env_tunable():
    assert "TWIN_SFT_EPOCHS" in _SOURCE
    assert '_env_int("TWIN_SFT_EPOCHS"' in _SOURCE


def test_sft_overfit_knobs_are_env_tunable():
    # levers to hard-fit a tiny corpus (effective step count + adapter capacity)
    assert '_env_int("TWIN_SFT_GRAD_ACCUM"' in _SOURCE
    assert '_env_float("TWIN_SFT_LR"' in _SOURCE
    assert '_env_bool("TWIN_SFT_PACKING"' in _SOURCE
    assert '_env_int("TWIN_LORA_RANK"' in _SOURCE


def test_stage_checkpointing_saves_sft_and_dpo_before_final_ppo_save():
    sft_save_pos = _SOURCE.index("sft_trainer.save_model(")
    dpo_save_pos = _SOURCE.index("dpo_trainer.save_model(")
    final_save_pos = _SOURCE.index("ppo_trainer.model.save_pretrained(")
    assert sft_save_pos < final_save_pos
    assert dpo_save_pos < final_save_pos




def test_no_multi_term_reward_shaping_reintroduced():
    non_comment_lines = [line for line in _SOURCE.splitlines() if not line.strip().startswith("#")]
    joined = "\n".join(non_comment_lines).lower()
    assert "jaccard" not in joined


def test_device_resolution_mirrors_mps_or_cpu_not_cuda():
    import training.local_pipeline as local_pipeline

    assert hasattr(local_pipeline, "_resolve_device")
    assert '"mps"' in _SOURCE
    assert '.to(' in _SOURCE


def test_ppo_can_be_skipped_via_env():
    assert '_env_bool("TWIN_SKIP_PPO"' in _SOURCE


# --- flag-gated dataset pruning (quick-260724-8vi) -------------------------------

def test_prune_wiring_references_prune_rows_and_prune_style_rows():
    assert "prune_rows" in _SOURCE
    assert "prune_style_rows" in _SOURCE


def test_prune_dataset_guard_defaults_off():
    assert '_env_bool("TWIN_PRUNE_DATASET", False)' in _SOURCE


def test_prune_judge_guard_defaults_off():
    assert '_env_bool("TWIN_PRUNE_JUDGE", False)' in _SOURCE


def test_prune_wiring_lands_after_split_heldout_and_before_sft_dpo_spawn():
    split_heldout_pos = _SOURCE.index("split_heldout(rows, n=config.get(\"heldout_n\"))")
    prune_guard_pos = _SOURCE.index('_env_bool("TWIN_PRUNE_DATASET", False)')
    judge_guard_pos = _SOURCE.index('_env_bool("TWIN_PRUNE_JUDGE", False)')
    spawn_sft_dpo_pos = _SOURCE.index("_spawn_sft_dpo_subprocess(")
    assert split_heldout_pos < prune_guard_pos < spawn_sft_dpo_pos, (
        "the TWIN_PRUNE_DATASET guard must be wired AFTER split_heldout and "
        "BEFORE the SFT+DPO subprocess spawn"
    )
    assert split_heldout_pos < judge_guard_pos < spawn_sft_dpo_pos, (
        "the TWIN_PRUNE_JUDGE guard must be wired AFTER split_heldout and "
        "BEFORE the SFT+DPO subprocess spawn"
    )


def test_prune_judge_hook_never_loads_a_model():
    non_comment_lines = [line for line in _SOURCE.splitlines() if not line.strip().startswith("#")]
    joined = "\n".join(non_comment_lines)
    # The judge hook itself must not introduce a fresh torch/transformers
    # import at the TWIN_PRUNE_JUDGE guard site (module already imports both
    # deferred inside other stage functions for the real training stages --
    # this asserts the judge block specifically stays free of them).
    judge_guard_pos = joined.index('_env_bool("TWIN_PRUNE_JUDGE", False)')
    spawn_sft_dpo_pos = joined.index("_spawn_sft_dpo_subprocess(")
    judge_block = joined[judge_guard_pos:spawn_sft_dpo_pos]
    assert "import torch" not in judge_block
    assert "import transformers" not in judge_block


def test_prune_dataset_default_off_leaves_run_source_path_unchanged_shape():
    # Byte-for-byte-unchanged-by-default is a runtime guarantee (both flags
    # unset skip both blocks entirely), not a static one -- this asserts the
    # static contract that makes it true: both guards are real `if` blocks
    # keyed on the literal False default, not unconditional code.
    assert 'if _env_bool("TWIN_PRUNE_DATASET", False):' in _SOURCE
    assert 'if _env_bool("TWIN_PRUNE_JUDGE", False):' in _SOURCE


# --- env-tunable generation-length bounds (quick-260724-jh8) ----------------------

def _clear_gen_length_env(monkeypatch):
    monkeypatch.delenv("TWIN_PPO_GEN_MIN_LENGTH", raising=False)
    monkeypatch.delenv("TWIN_PPO_GEN_MAX_LENGTH", raising=False)


def test_gen_length_bounds_default_is_32_1024_and_silent(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    result = local_pipeline._gen_length_bounds()
    assert result == (32, 1024)
    assert capsys.readouterr().out == ""


def test_gen_length_bounds_default_path_produces_no_stdout(monkeypatch, capsys):
    # Explicit, standalone assertion of the "silence on default" behaviour
    # (folded conceptually into the DEFAULT case above, stated separately per
    # the plan's <behavior> spec).
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    local_pipeline._gen_length_bounds()
    captured = capsys.readouterr()
    assert captured.out == ""


def test_gen_length_bounds_both_overrides_valid_and_silent(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    monkeypatch.setenv("TWIN_PPO_GEN_MIN_LENGTH", "384")
    monkeypatch.setenv("TWIN_PPO_GEN_MAX_LENGTH", "512")
    result = local_pipeline._gen_length_bounds()
    assert result == (384, 512)
    assert capsys.readouterr().out == ""


def test_gen_length_bounds_inverted_range_clamps_and_guards(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    monkeypatch.setenv("TWIN_PPO_GEN_MIN_LENGTH", "100")
    monkeypatch.setenv("TWIN_PPO_GEN_MAX_LENGTH", "10")
    result = local_pipeline._gen_length_bounds()
    assert result == (100, 100)
    assert "generation length bounds guard" in capsys.readouterr().out


def test_gen_length_bounds_sub_one_clamps_to_one_and_guards(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    monkeypatch.setenv("TWIN_PPO_GEN_MIN_LENGTH", "0")
    result = local_pipeline._gen_length_bounds()
    assert result[0] == 1
    assert "generation length bounds guard" in capsys.readouterr().out


def test_gen_length_bounds_negative_value_clamps_to_one_and_guards(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    monkeypatch.setenv("TWIN_PPO_GEN_MIN_LENGTH", "-5")
    result = local_pipeline._gen_length_bounds()
    assert result[0] == 1
    assert "generation length bounds guard" in capsys.readouterr().out


def test_gen_length_bounds_non_integer_falls_back_to_default_and_silent(monkeypatch, capsys):
    import training.local_pipeline as local_pipeline

    _clear_gen_length_env(monkeypatch)
    monkeypatch.setenv("TWIN_PPO_GEN_MAX_LENGTH", "not-an-int")
    result = local_pipeline._gen_length_bounds()
    assert result == (32, 1024)
    assert capsys.readouterr().out == ""


# --- GRPO rollout sampling inherit knob (quick task 260902-jxh) -------------------

def _clear_inherit_sampling_env(monkeypatch):
    monkeypatch.delenv("TWIN_GRPO_INHERIT_SAMPLING", raising=False)


def test_grpo_generation_kwargs_unset_is_byte_identical_to_today(monkeypatch, capsys):
    # THE LOAD-BEARING TEST: with the knob absent, the helper must return a
    # dict EQUAL (full equality, not a subset check) to the four-key literal
    # this call site has always constructed -- so every committed run stays
    # byte-identical.
    import training.local_pipeline as local_pipeline

    _clear_inherit_sampling_env(monkeypatch)
    result = local_pipeline._grpo_generation_kwargs(7)
    assert result == {"do_sample": True, "top_p": 1.0, "top_k": 0, "pad_token_id": 7}
    assert capsys.readouterr().out == ""


def test_grpo_generation_kwargs_set_omits_top_p_and_top_k_by_absence(monkeypatch, capsys):
    # THE KNOB OMITS, IT DOES NOT HARDCODE: assert by absence (`not in`),
    # never by comparing to the model card's current 0.95/50.
    import training.local_pipeline as local_pipeline

    _clear_inherit_sampling_env(monkeypatch)
    monkeypatch.setenv("TWIN_GRPO_INHERIT_SAMPLING", "1")
    result = local_pipeline._grpo_generation_kwargs(7)
    assert "top_p" not in result
    assert "top_k" not in result
    assert result == {"do_sample": True, "pad_token_id": 7}
    assert "[grpo] rollout sampling:" in capsys.readouterr().out


def test_grpo_generation_kwargs_falsy_values_do_not_engage(monkeypatch, capsys):
    # _env_bool's existing truth table pinned for this knob specifically.
    import training.local_pipeline as local_pipeline

    for falsy in ("0", "false", ""):
        _clear_inherit_sampling_env(monkeypatch)
        monkeypatch.setenv("TWIN_GRPO_INHERIT_SAMPLING", falsy)
        result = local_pipeline._grpo_generation_kwargs(7)
        assert result == {"do_sample": True, "top_p": 1.0, "top_k": 0, "pad_token_id": 7}
        assert capsys.readouterr().out == ""


def test_grpo_generation_kwargs_read_at_call_time(monkeypatch, capsys):
    # Mirrors the _gen_length_bounds call-time-read tests directly above:
    # setting the env AFTER importing the module still changes the result.
    import training.local_pipeline as local_pipeline

    _clear_inherit_sampling_env(monkeypatch)
    assert local_pipeline._grpo_generation_kwargs(7) == {
        "do_sample": True, "top_p": 1.0, "top_k": 0, "pad_token_id": 7,
    }
    monkeypatch.setenv("TWIN_GRPO_INHERIT_SAMPLING", "1")
    result = local_pipeline._grpo_generation_kwargs(7)
    assert "top_p" not in result
    assert "top_k" not in result


# --- train_manifest.json training provenance (quick-261020-axq) -------------------
# GPU-free: the pure builder, the defensive writer, and run() itself with both child
# spawns stubbed (run() is a GPU-free orchestrator by design).

def _mrow(rid, skipped=False):
    return {
        "row_id": rid,
        "messages": [{"role": r, "content": f"{r}-{rid}"} for r in ("system", "user", "twin", "dev")],
        **({"skipped": True} if skipped else {}),
    }


def test_build_train_manifest_partitions_every_input_row_exactly_once():
    import training.local_pipeline as lp

    trained = [_mrow("a"), _mrow("b"), _mrow("c")]
    heldout = [_mrow("d")]
    skipped = [_mrow("e", skipped=True)]
    inputs = [*trained, *heldout, *skipped]

    m = lp._build_train_manifest("demo-dev", 7, trained, heldout, skipped, inputs)

    assert m["manifest_version"] == 1 and m["dev_id"] == "demo-dev" and m["version"] == 7
    assert m["written_at"]
    assert m["trained_row_ids"] == ["a", "b", "c"]
    assert m["heldout_row_ids"] == ["d"]
    assert m["manual_skip_row_ids"] == ["e"]
    assert m["dropped_malformed"] == 0
    lists = [m["trained_row_ids"], m["heldout_row_ids"], m["manual_skip_row_ids"]]
    flat = [i for lst in lists for i in lst]
    assert len(flat) == len(set(flat))  # pairwise disjoint
    assert len(flat) + m["dropped_malformed"] == len(inputs)


def test_build_train_manifest_counts_rows_with_no_usable_row_id_as_dropped():
    import training.local_pipeline as lp

    trained = [_mrow("a")]
    inputs = [*trained, {"messages": []}, {"row_id": ""}, "not-a-dict"]
    m = lp._build_train_manifest("demo-dev", 1, trained, [], [], inputs)
    assert m["trained_row_ids"] == ["a"]
    assert m["dropped_malformed"] == 3
    assert len(m["trained_row_ids"]) + m["dropped_malformed"] == len(inputs)


def test_write_train_manifest_lands_in_the_given_adapter_dir_v_and_dpo_named(tmp_path):
    import json
    import training.local_pipeline as lp

    manifest = lp._build_train_manifest("demo-dev", 3, [_mrow("a")], [], [], [_mrow("a")])
    # PPO/GRPO success names the dir v{version}; a DPO-only / RL-failed run keeps `dpo`.
    for name in ("v3", "dpo"):
        adapter = tmp_path / name
        adapter.mkdir()
        lp._write_train_manifest(str(adapter), manifest)
        written = adapter / "train_manifest.json"
        assert written.is_file(), name
        assert json.loads(written.read_text(encoding="utf-8")) == manifest
    # never the parent
    assert not (tmp_path / "train_manifest.json").exists()


def test_write_train_manifest_swallows_a_disk_error(tmp_path, capsys):
    import training.local_pipeline as lp

    blocker = tmp_path / "file-not-dir"
    blocker.write_text("x")
    lp._write_train_manifest(str(blocker / "sub"), {"manifest_version": 1})  # must not raise
    assert "train_manifest write failed" in capsys.readouterr().out


def _run_with_stubbed_children(monkeypatch, tmp_path, *, skip_ppo, ppo_stage):
    """Drive the REAL run() with both child spawns stubbed. Returns (result, rows)."""
    import training.local_pipeline as lp

    out = tmp_path / "out"
    rows = [_mrow("r1"), _mrow("r2"), _mrow("r3"), _mrow("r4"), _mrow("r5", skipped=True)]

    def fake_sft_dpo(dev_id, output_dir, version, train_rows, heldout_rows, *a, **k):
        d = os.path.join(output_dir, "dpo")
        os.makedirs(d, exist_ok=True)
        return {"dpo_save_path": d, "heldout_n": len(heldout_rows)}

    def fake_ppo(dpo_save_path, output_dir, version, train_rows, *a, **k):
        if ppo_stage == "dpo":  # RL child failed: DPO adapter stays
            return {"stage": "dpo", "adapter_path": dpo_save_path}
        d = os.path.join(output_dir, f"v{version}")
        os.makedirs(d, exist_ok=True)
        return {"stage": ppo_stage, "adapter_path": d}

    monkeypatch.setattr(lp, "_spawn_sft_dpo_subprocess", fake_sft_dpo)
    monkeypatch.setattr(lp, "_spawn_ppo_subprocess", fake_ppo)
    monkeypatch.delenv("TWIN_PRUNE_DATASET", raising=False)
    monkeypatch.delenv("TWIN_PRUNE_JUDGE", raising=False)
    if skip_ppo:
        monkeypatch.setenv("TWIN_SKIP_PPO", "1")
    else:
        monkeypatch.delenv("TWIN_SKIP_PPO", raising=False)
    result = lp.run("demo-dev", {"rows": rows, "version": 9, "output_dir": str(out), "heldout_n": 1})
    return result, rows


def _assert_manifest_partitions(result, rows):
    import json

    path = os.path.join(result["adapter_path"], "train_manifest.json")
    assert os.path.isfile(path), f"manifest missing at {path}"
    m = json.loads(open(path, encoding="utf-8").read())
    assert m["manual_skip_row_ids"] == ["r5"]
    assert m["heldout_row_ids"] == ["r4"]
    assert m["trained_row_ids"] == ["r1", "r2", "r3"]
    flat = m["trained_row_ids"] + m["heldout_row_ids"] + m["manual_skip_row_ids"]
    assert len(flat) == len(set(flat)) and len(flat) + m["dropped_malformed"] == len(rows)
    return m


def test_run_writes_manifest_into_adapter_path_on_the_twin_skip_ppo_early_return(monkeypatch, tmp_path):
    """The break point: the TWIN_SKIP_PPO early return precedes the PPO spawn, so a
    write only before the final return would MISS it. Adapter dir is output_dir/dpo."""
    result, rows = _run_with_stubbed_children(monkeypatch, tmp_path, skip_ppo=True, ppo_stage="ppo")
    assert os.path.basename(result["adapter_path"]) == "dpo"
    _assert_manifest_partitions(result, rows)


def test_run_writes_manifest_into_dpo_dir_when_the_rl_child_fails(monkeypatch, tmp_path):
    """DPO fallback: stage stays "dpo" on the FINAL return, adapter_path is `dpo`."""
    result, rows = _run_with_stubbed_children(monkeypatch, tmp_path, skip_ppo=False, ppo_stage="dpo")
    assert result["stage"] == "dpo" and os.path.basename(result["adapter_path"]) == "dpo"
    _assert_manifest_partitions(result, rows)


def test_run_writes_manifest_into_v_version_dir_on_a_successful_rl_stage(monkeypatch, tmp_path):
    result, rows = _run_with_stubbed_children(monkeypatch, tmp_path, skip_ppo=False, ppo_stage="grpo")
    assert result["stage"] == "grpo" and os.path.basename(result["adapter_path"]) == "v9"
    m = _assert_manifest_partitions(result, rows)
    assert m["version"] == 9
