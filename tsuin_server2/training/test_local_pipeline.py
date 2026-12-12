"""GPU-free pytest coverage of `local_pipeline._grpo_stage`'s checkpoint/
resume + pre-crash repro logging additions (quick task 260727-lji).

`_grpo_stage` itself requires the full GRPO stack (real base-model load,
tokenizer, PEFT, trl_0_11_4) to drive end-to-end, which is out of scope for
GPU-free CI (mirrors `test_reward_code_exec.py`'s
`test_grpo_stage_default_reward_path_unchanged_when_env_unset` precedent).
This module instead:

  1. Unit-tests the env-reading helpers (`_env_int`/`_env_bool`) against the
     exact env var names/defaults `_grpo_stage` uses for the two new knobs
     (TWIN_GRPO_CHECKPOINT_EVERY default 0, TWIN_GRPO_DEBUG_COMPLETIONS
     default False) -- both must default OFF so an unset env leaves the
     step loop byte-for-byte unchanged.
  2. Source-level assertions (`inspect.getsource`) on `_grpo_stage` proving
     the checkpoint-save guard, the resume-friendly step-count file write,
     the try/except around the checkpoint save (a save failure must not
     kill training), and the three debug-mode phase markers +
     completions.jsonl logging are all present and correctly gated.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import local_pipeline  # noqa: E402


# --- Part A: checkpoint-every env reading -----------------------------------


def test_env_int_checkpoint_every_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("TWIN_GRPO_CHECKPOINT_EVERY", raising=False)
    assert local_pipeline._env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0) == 0


def test_env_int_checkpoint_every_reads_override(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_CHECKPOINT_EVERY", "10")
    assert local_pipeline._env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0) == 10


def test_env_int_checkpoint_every_bad_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_CHECKPOINT_EVERY", "not-an-int")
    assert local_pipeline._env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0) == 0


# --- Part B: debug-completions env reading ----------------------------------


def test_env_bool_debug_completions_defaults_to_false(monkeypatch):
    monkeypatch.delenv("TWIN_GRPO_DEBUG_COMPLETIONS", raising=False)
    assert local_pipeline._env_bool("TWIN_GRPO_DEBUG_COMPLETIONS", False) is False


def test_env_bool_debug_completions_reads_override(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_DEBUG_COMPLETIONS", "true")
    assert local_pipeline._env_bool("TWIN_GRPO_DEBUG_COMPLETIONS", False) is True


def test_env_bool_debug_completions_accepts_1(monkeypatch):
    monkeypatch.setenv("TWIN_GRPO_DEBUG_COMPLETIONS", "1")
    assert local_pipeline._env_bool("TWIN_GRPO_DEBUG_COMPLETIONS", False) is True


# --- Source-level checks on _grpo_stage's checkpoint-save guard ------------


def test_grpo_stage_reads_checkpoint_every_and_debug_completions_knobs():
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert 'ckpt_every = _env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0)' in source
    assert 'debug_completions = _env_bool("TWIN_GRPO_DEBUG_COMPLETIONS", False)' in source


def test_grpo_stage_checkpoint_save_guard_present_and_wrapped_in_try_except():
    """The periodic checkpoint save must be gated on `ckpt_every and
    (step + 1) % ckpt_every == 0`, save the adapter under
    <output_dir>/checkpoint, persist the completed step count to
    _grpo_step.txt, and be wrapped in try/except so a save failure cannot
    kill training."""
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert "if ckpt_every and (step + 1) % ckpt_every == 0:" in source
    assert 'ckpt_dir = os.path.join(output_dir, "checkpoint")' in source
    assert "model.save_pretrained(ckpt_dir)" in source
    assert '_grpo_step.txt' in source
    assert "_step_f.write(str(step + 1))" in source
    # The save block is inside a try/except that only logs -- never re-raises
    # or otherwise aborts the training loop.
    checkpoint_block_start = source.index("if ckpt_every and (step + 1) % ckpt_every == 0:")
    checkpoint_block = source[checkpoint_block_start : checkpoint_block_start + 800]
    assert "try:" in checkpoint_block
    assert "except Exception as _ckpt_err:" in checkpoint_block
    assert "GRPO checkpoint save failed" in checkpoint_block


def test_grpo_stage_checkpoint_save_is_default_off_when_env_unset(monkeypatch):
    """ckpt_every defaults to 0 (falsy), so the `if ckpt_every and ...` guard
    is unconditionally False for every step when the env var is unset --
    i.e. the default path never attempts a checkpoint save."""
    monkeypatch.delenv("TWIN_GRPO_CHECKPOINT_EVERY", raising=False)
    ckpt_every = local_pipeline._env_int("TWIN_GRPO_CHECKPOINT_EVERY", 0)
    for step in range(50):
        assert not (ckpt_every and (step + 1) % ckpt_every == 0)


# --- Source-level checks on _grpo_stage's pre-crash repro logging ----------


def test_grpo_stage_debug_mode_emits_three_phase_markers():
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert '"[grpo-dbg] step {step} phase=generate"' in source
    assert '"[grpo-dbg] step {step} phase=reward"' in source
    assert '"[grpo-dbg] step {step} phase=backward"' in source


def test_grpo_stage_debug_mode_flushes_phase_markers():
    """Every `[grpo-dbg]` print call in _grpo_stage must pass flush=True so
    the last line before a SIGSEGV is guaranteed to actually be on disk/
    terminal, not stuck in a stdout buffer."""
    source = inspect.getsource(local_pipeline._grpo_stage)
    for line in source.splitlines():
        if "[grpo-dbg]" in line and "print(" in line:
            assert "flush=True" in line


def test_grpo_stage_debug_mode_logs_completion_before_scoring():
    """The per-completion debug print (code_len/code repr) and the
    completions.jsonl append must both happen BEFORE reward.score() is
    called on that completion -- this is the pre-crash repro guarantee."""
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert "code_len={len(_text)}" in source
    assert "code={_text[:400]!r}" in source
    reward_block_start = source.index("# b. Reward each completion.")
    reward_block = source[reward_block_start : reward_block_start + 1400]
    debug_print_pos = reward_block.index("code_len={len(_text)}")
    score_call_pos = reward_block.index("reward.score(_text, label)")
    assert debug_print_pos < score_call_pos


def test_grpo_stage_debug_mode_appends_full_completion_to_jsonl():
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert 'completions_log_path = os.path.join(output_dir, "completions.jsonl")' in source
    assert 'json.dumps({"step": step, "idx": _i, "text": _text})' in source
    # Append mode + explicit flush so a crash right after the write still
    # preserves the record on disk.
    assert 'open(completions_log_path, "a", encoding="utf-8")' in source
    assert "_cf.flush()" in source


def test_grpo_stage_debug_completions_jsonl_write_is_non_fatal():
    """A completions.jsonl write failure must not kill training -- it is
    caught and logged, same discipline as the checkpoint save."""
    source = inspect.getsource(local_pipeline._grpo_stage)
    jsonl_write_pos = source.index('_cf.write(json.dumps')
    surrounding = source[max(0, jsonl_write_pos - 300) : jsonl_write_pos + 300]
    assert "except Exception as _log_err:" in surrounding
    assert "completions.jsonl write failed" in surrounding


def test_grpo_stage_default_path_reward_computation_unchanged_when_debug_off():
    """The non-debug branch must still be the exact original one-line list
    comprehension -- proves the debug-mode addition is purely additive."""
    source = inspect.getsource(local_pipeline._grpo_stage)
    assert "r = torch.tensor([reward.score(text, label) for _, text in completions])" in source
