"""Tests for training.reward -- Reward ABC + SimilarityReward (D-05, TRN-04).

Monkeypatches training.reward.SentenceTransformer with a deterministic fake
encoder (mirrors the test_harness.py stub convention: patch the class name
imported into the module under test, then let the real constructor/score
path run against the fake) so no real sentence-transformers model download
or network call is ever needed in CI/local test runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from training import reward


class _FakeSentenceTransformer:
    """Deterministic stand-in for SentenceTransformer -- maps known strings
    to fixed vectors (near-identical pair close in direction, dissimilar
    pair orthogonal) so score() behavior is fully predictable."""

    _VECTORS = {
        "hello world": [1.0, 0.0, 0.0],
        "hello world!": [0.98, 0.2, 0.0],
        "completely unrelated text about deep space missions": [0.0, 1.0, 0.0],
    }

    def __init__(self, model_name):
        self.model_name = model_name

    def encode(self, texts):
        return np.array([self._VECTORS.get(t, [0.5, 0.5, 0.0]) for t in texts])


@pytest.fixture(autouse=True)
def _patch_model(monkeypatch):
    monkeypatch.setattr(reward, "SentenceTransformer", _FakeSentenceTransformer)


def test_reward_is_abstract():
    with pytest.raises(TypeError):
        reward.Reward()










def test_missing_sentence_transformers_raises_informative_error(monkeypatch):
    monkeypatch.setattr(reward, "SentenceTransformer", None)
    with pytest.raises(RuntimeError):
        reward.SimilarityReward()
