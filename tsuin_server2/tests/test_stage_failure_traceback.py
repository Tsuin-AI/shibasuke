"""GPU-free, model-free regression + behaviour tests for the RL stage failure
handlers (quick-260724-iek) in training/local_pipeline.py.

Covers all three stages (`_ppo_stage`, `_grpo_stage`, `_trl_rloo_stage`),
each driven down its failure path with NO model load and NO GPU: a stub
`reward.SimilarityReward` whose `__init__` raises a sentinel exception is
the FIRST call inside every stage's `try` block, so the failure fires before
any `from_pretrained` model load. Proves:

  - REGRESSION GUARD (pre-existing behaviour, must have passed before this
    plan too): the returned dict falls back to stage="dpo" with the given
    dpo_save_path, and its metrics dict carries both `<p>_error` and
    `<p>_traceback` referencing the sentinel.
  - NEW BEHAVIOUR (quick-260724-iek): the full traceback now reaches stdout,
    the pre-existing one-line failure message stays byte-for-byte, and the
    persisted `<p>_traceback` string is a substring of what was printed
    (printed == persisted, from the SAME `traceback.format_exc()` capture).
  - NO MODEL LOAD: a tripwire recorder wrapped around
    `AutoModelForCausalLM.from_pretrained` records nothing, proving the
    sentinel fires before any base-model load and the test stays GPU-free.

Runs from the tsuin_server2/ dir (`import training.local_pipeline` puts
`training/` onto sys.path so the sibling `reward` module resolves).
"""

from __future__ import annotations

import pytest

import training.local_pipeline as local_pipeline
import reward as reward_module


SENTINEL_MESSAGE = "sentinel-iek-boom"


class SentinelStageBoom(Exception):
    """Distinctive exception raised by the stub reward model's __init__."""


class _StubTokenizer:
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = None


class _ExplodingSimilarityReward:
    def __init__(self, *args, **kwargs):
        raise SentinelStageBoom(SENTINEL_MESSAGE)


@pytest.fixture
def gpu_free_stage(monkeypatch):
    """Applies the four GPU-free monkeypatches from the plan's
    <environment_notes>, plus a tripwire on AutoModelForCausalLM.from_pretrained
    that records (but never legitimately reaches) a call."""
    model_load_calls: list = []

    def _stub_tokenizer_from_pretrained(*args, **kwargs):
        return _StubTokenizer()

    def _tripwire_model_from_pretrained(*args, **kwargs):
        model_load_calls.append((args, kwargs))
        raise AssertionError("model load must not be reached -- sentinel should fire first")

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", _stub_tokenizer_from_pretrained
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", _tripwire_model_from_pretrained
    )
    monkeypatch.setattr(local_pipeline, "_bf16_flag_accepted", lambda: False)
    monkeypatch.setattr(local_pipeline, "_resolve_device", lambda: "cpu")
    monkeypatch.setattr(reward_module, "SimilarityReward", _ExplodingSimilarityReward)

    return model_load_calls


_STAGE_CASES = [
    pytest.param(
        lambda: local_pipeline._ppo_stage,
        "ppo_metrics",
        "ppo",
        "PPO",
        id="ppo_stage",
    ),
    pytest.param(
        lambda: local_pipeline._grpo_stage,
        "grpo_metrics",
        "grpo",
        "GRPO",
        id="grpo_stage",
    ),
    pytest.param(
        lambda: local_pipeline._trl_rloo_stage,
        "grpo_metrics",
        "grpo",
        "TRL-RLOO",
        id="trl_rloo_stage",
    ),
]


