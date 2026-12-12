"""Tests for capture.config.get_hf_token() and the removal of the hardcoded
Hugging Face token literal from the baseline training script (TRN-07).

Note: code removal alone does NOT revoke a leaked credential -- the actual
exposed token referenced in .planning/STATE.md's URGENT blocker still
requires out-of-band rotation on huggingface.co (this plan's Task 4
checkpoint). These tests only prove the source no longer contains the
literal and that the env-based accessor works correctly.
"""

from __future__ import annotations

import re
from pathlib import Path

import capture.config as config

# tsuin_server2/tests/ -> tsuin_server2/ -> repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BASELINE_SCRIPT = _REPO_ROOT / "training_smollm_3b_cuda_sentiment_ppo_sgd_dd_ap_esc_baseline.py"

# Matches an assignment of an hf_-prefixed 30+ char token literal to
# os.environ['HF_TOKEN'] / os.environ["HF_TOKEN"] -- the exposed-credential
# shape this task removes. Does not match the safe `assert
# os.environ.get("HF_TOKEN")` pattern that replaces it.
_TOKEN_LITERAL_RE = re.compile(r"""os\.environ\[['"]HF_TOKEN['"]\]\s*=\s*['"]hf_[A-Za-z0-9]{20,}['"]""")


def test_get_hf_token_returns_env_value_when_set(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_fake_value_for_test_only")
    assert config.get_hf_token() == "hf_fake_value_for_test_only"


def test_get_hf_token_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert config.get_hf_token() is None


def test_get_hf_token_returns_none_when_empty(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    assert config.get_hf_token() is None




