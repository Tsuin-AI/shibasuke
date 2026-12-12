"""GPU-free pytest coverage of reward.CodeExecutionReward (quick task
260726-ufk) -- runs rlvr_reward_harness.score_code via smolagents'
LocalPythonExecutor (fast, no GPU/model/network), same as
rlvr_baseline_density's own --mock self-check.

Also asserts the TWIN_GRPO_REWARD knob in local_pipeline.py's _grpo_stage
leaves the default (unset) reward-selection path -- SimilarityReward,
unchanged -- via a source-level check, since exercising _grpo_stage itself
requires the full GRPO stack (GPU/model), out of scope for this test.

Quick task 260727-6yv adds behavioral (not just source-level) coverage of
the `block_if_invalid` pre-flight guard added around the reward-selection
block: the code corpus's `{query, label}` rows have no "feedback" key, so
calling `block_if_invalid` (reward_validate.py, twin-corpus-shaped rows
only) on the code_exec path used to raise `KeyError('feedback')`. Those
tests drive the REAL `local_pipeline._grpo_stage` far enough to reach that
guard by stubbing only the heavy model-loading calls it makes (tokenizer
load, SimilarityReward's SentenceTransformer construction, and the base
model load, which is forced to raise a sentinel exception immediately
after the guard so the training loop itself never runs) -- no GPU, no
network, no real weights.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

import local_pipeline  # noqa: E402
import reward  # noqa: E402
import reward_validate  # noqa: E402


def test_no_fence_scores_zero():
    result = reward.CodeExecutionReward().score(
        "I think the answer is 42, but let me just tell you in plain prose "
        "without writing any code.",
        None,
    )
    assert result == 0.0


def test_fenced_syntax_error_scores_zero_does_not_parse():
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\nx = =\nfinal_answer(x)\n```",
        None,
    )
    assert result == 0.0


def test_fenced_executes_no_final_answer_scores_half():
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\ntotal = 1 + 1\nprint(total)\n```",
        None,
    )
    assert result == 0.5


def test_fenced_wrong_final_answer_scores_three_quarters():
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```",
        999,
    )
    assert result == 0.75


def test_fenced_correct_final_answer_scores_one():
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```",
        42,
    )
    assert result == 1.0


def test_fenced_correct_final_answer_scores_one_with_string_expected():
    """Regression for quick task 260726-uk9: a STRING `accepted` label
    (the real corpus shape) must still hit the 'passes' rung against an
    int executor output, not get stuck at 'final_answer' (0.75)."""
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\nfinal_answer(720)\n```",
        "720",
    )
    assert result == 1.0


def test_fenced_wrong_final_answer_scores_three_quarters_with_string_expected():
    """Companion to the above: a wrong answer against a STRING `accepted`
    must still be distinguished from the correct-answer case (0.75, not
    1.0)."""
    result = reward.CodeExecutionReward().score(
        "Thoughts: compute it.\n```py\nfinal_answer(999)\n```",
        "720",
    )
    assert result == 0.75


def test_code_execution_reward_is_a_reward_subclass():
    assert issubclass(reward.CodeExecutionReward, reward.Reward)


def test_grpo_stage_default_reward_path_unchanged_when_env_unset():
    """Source-level check (no GPU/model needed): _grpo_stage's reward
    selection must read TWIN_GRPO_REWARD with default "similarity", and the
    non-code_exec branch must still construct SimilarityReward exactly as
    before this quick task (device="cpu" if device == "cuda" else None) --
    additive, byte-for-byte-unchanged default path.
    """
    import local_pipeline

    source = inspect.getsource(local_pipeline._grpo_stage)
    assert 'os.environ.get("TWIN_GRPO_REWARD", "similarity")' in source
    assert 'reward = SimilarityReward(device="cpu" if device == "cuda" else None)' in source
    assert "CodeExecutionReward" in source


class _StopBeforeRealModelLoad(Exception):
    """Sentinel raised by the stubbed AutoModelForCausalLM.from_pretrained
    below -- lets a test drive _grpo_stage past the reward-selection /
    block_if_invalid guard without ever touching real weights. _grpo_stage
    wraps its body in a broad `except Exception` (GRPO is a prototype that
    falls back to the DPO checkpoint on any failure), so this is caught
    there and folds into the normal stage="dpo" fallback result -- it is
    never re-raised out of _grpo_stage."""


def _stub_grpo_model_loading(monkeypatch):
    """Stub the pieces of _grpo_stage's model-loading path that would
    otherwise need real weights/network, WITHOUT touching the
    reward-selection / block_if_invalid guard under test:

      - AutoTokenizer.from_pretrained -> a minimal fake tokenizer (only
        `pad_token_id`/`eos_token` are read before the guard runs).
      - reward.SimilarityReward -> a fake Reward subclass (skips
        constructing a real SentenceTransformer, which would try to
        download a model).
      - AutoModelForCausalLM.from_pretrained -> raises
        _StopBeforeRealModelLoad immediately after the guard runs (both
        the 4-bit and non-4-bit branches call this), so the function
        returns via its own except-Exception fallback before any real
        model load, generation, or training happens.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token = "<eos>"

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: _FakeTokenizer())

    class _FakeSimilarityReward(reward.Reward):
        def __init__(self, *a, **k):
            pass

        def score(self, hypothesis, accepted):
            return 1.0

    monkeypatch.setattr(reward, "SimilarityReward", _FakeSimilarityReward)

    def _raise(*a, **k):
        raise _StopBeforeRealModelLoad("stop before real model load")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", _raise)


def _record_block_if_invalid(monkeypatch):
    """Monkeypatch reward_validate.block_if_invalid with a recorder --
    local_pipeline._grpo_stage does `from reward_validate import
    block_if_invalid` fresh on every call, so patching the module
    attribute here is picked up correctly."""
    calls = []

    def _fake(reward_obj, rows, identity_threshold=0.95):
        calls.append((reward_obj, rows))
        return {"passed": True, "pass_rate": {}}

    monkeypatch.setattr(reward_validate, "block_if_invalid", _fake)
    return calls


def test_grpo_stage_skips_block_if_invalid_for_code_exec_reward(monkeypatch, tmp_path):
    """Regression for quick task 260727-6yv: TWIN_GRPO_REWARD=code_exec
    rows have no "feedback" key (the code corpus's {query, label} shape),
    so block_if_invalid must be SKIPPED on that path, not called."""
    monkeypatch.setenv("TWIN_GRPO_REWARD", "code_exec")
    _stub_grpo_model_loading(monkeypatch)
    calls = _record_block_if_invalid(monkeypatch)

    result = local_pipeline._grpo_stage(
        dpo_save_path=str(tmp_path / "dpo"),
        output_dir=str(tmp_path / "out"),
        version=1,
        train_rows=[{"query": [{"role": "user", "content": "task"}], "label": "42"}],
    )

    assert calls == []
    # _grpo_stage's own except-Exception fallback caught _StopBeforeRealModelLoad
    # (raised right after the guard) -- proves execution reached past the guard.
    assert result["stage"] == "dpo"
    assert "_StopBeforeRealModelLoad" in result["grpo_metrics"]["grpo_error"]


def _wrap_think(body: str, reasoning: str) -> str:
    """Prefix `body` (a valid code-fence completion) with a <think> block
    containing `reasoning` -- used by the overthink-penalty tests below."""
    return f"<think>{reasoning}</think>\n{body}"


def test_overthink_penalty_disabled_by_default_is_byte_for_byte_unchanged(monkeypatch):
    """Quick task 260727-bsy: with TWIN_GRPO_OVERTHINK_COEF unset (default
    0.0), a completion with a HUGE <think> block must score identically to
    the base reward -- proving the off-path never even runs the penalty
    regex/formula."""
    monkeypatch.delenv("TWIN_GRPO_OVERTHINK_COEF", raising=False)
    monkeypatch.delenv("TWIN_GRPO_OVERTHINK_BUDGET", raising=False)

    body = "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```"
    huge_think = "x" * 5000

    base = reward.CodeExecutionReward().score(body, 42)
    with_huge_think = reward.CodeExecutionReward().score(
        _wrap_think(body, huge_think), 42
    )
    assert with_huge_think == base == 1.0


def test_overthink_penalty_verbose_think_scores_less_than_short(monkeypatch):
    """coef>0: a passing completion with a <think> block far over budget
    must score strictly less than the same passing completion with a
    short/no <think> block; both stay within [0.0, 1.0]."""
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_COEF", "0.3")
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_BUDGET", "600")

    body = "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```"
    short_think_score = reward.CodeExecutionReward().score(
        _wrap_think(body, "brief reasoning"), 42
    )
    verbose_think_score = reward.CodeExecutionReward().score(
        _wrap_think(body, "y" * 5000), 42
    )

    assert verbose_think_score < short_think_score
    for value in (short_think_score, verbose_think_score):
        assert 0.0 <= value <= 1.0


def test_overthink_penalty_no_think_block_means_no_penalty(monkeypatch):
    """No <think> block + coef>0 => no penalty (== base reward)."""
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_COEF", "0.3")
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_BUDGET", "600")

    body = "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```"
    with_penalty_env = reward.CodeExecutionReward().score(body, 42)

    monkeypatch.delenv("TWIN_GRPO_OVERTHINK_COEF", raising=False)
    without_penalty_env = reward.CodeExecutionReward().score(body, 42)

    assert with_penalty_env == without_penalty_env == 1.0


def test_overthink_penalty_never_goes_below_zero(monkeypatch):
    """A base 0.0 (e.g. no extractable code) with max overthink must stay
    at 0.0, never negative."""
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_COEF", "1.0")
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_BUDGET", "10")

    result = reward.CodeExecutionReward().score(
        _wrap_think(
            "I think the answer is 42, but let me just tell you in plain "
            "prose without writing any code.",
            "z" * 5000,
        ),
        None,
    )
    assert result == 0.0


def test_overthink_penalty_bounded_by_coef_when_correctness_dominates(monkeypatch):
    """Correctness still dominates: a correct+verbose completion's penalty
    must be bounded by coef (base_reward - reward <= coef + epsilon)."""
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_COEF", "0.3")
    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_BUDGET", "600")

    body = "Thoughts: compute it.\n```py\nfinal_answer(6 * 7)\n```"
    monkeypatch.delenv("TWIN_GRPO_OVERTHINK_COEF", raising=False)
    base_reward = reward.CodeExecutionReward().score(body, 42)

    monkeypatch.setenv("TWIN_GRPO_OVERTHINK_COEF", "0.3")
    penalized = reward.CodeExecutionReward().score(
        _wrap_think(body, "w" * 50000), 42
    )

    assert base_reward - penalized <= 0.3 + 1e-9


def test_grpo_stage_calls_block_if_invalid_for_default_similarity_reward(monkeypatch, tmp_path):
    """Companion: the default (unset TWIN_GRPO_REWARD) similarity path must
    still call block_if_invalid exactly as before this quick task."""
    monkeypatch.delenv("TWIN_GRPO_REWARD", raising=False)
    _stub_grpo_model_loading(monkeypatch)
    calls = _record_block_if_invalid(monkeypatch)

    result = local_pipeline._grpo_stage(
        dpo_save_path=str(tmp_path / "dpo"),
        output_dir=str(tmp_path / "out"),
        version=1,
        train_rows=[{"query": [{"role": "user", "content": "task"}], "label": "42"}],
    )

    assert len(calls) == 1
    assert result["stage"] == "dpo"
    assert "_StopBeforeRealModelLoad" in result["grpo_metrics"]["grpo_error"]
