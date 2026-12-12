"""Gentle-DPO defaults: beta 0.5 / lr 1e-5 / 1 epoch, env-tunable
(quick 261031-rmz A2).

beta used to be a hardcoded 0.1. 0.5 is the deck recipe ("gentle DPO") and is
MORE gentle: a stronger anchor to the reference, so less policy drift.
"""

from __future__ import annotations

import inspect

import pytest

from training import local_pipeline
from training.local_pipeline import _dpo_hparams


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TWIN_DPO_BETA", "TWIN_DPO_LR", "TWIN_DPO_EPOCHS"):
        monkeypatch.delenv(k, raising=False)


def test_unset_is_the_gentle_recipe():
    assert _dpo_hparams() == {"beta": 0.5, "learning_rate": 1e-5, "num_train_epochs": 1}


def test_each_knob_overrides_independently(monkeypatch):
    monkeypatch.setenv("TWIN_DPO_BETA", "0.1")
    assert _dpo_hparams() == {"beta": 0.1, "learning_rate": 1e-5, "num_train_epochs": 1}
    monkeypatch.setenv("TWIN_DPO_LR", "5e-6")
    assert _dpo_hparams()["learning_rate"] == 5e-6
    monkeypatch.setenv("TWIN_DPO_EPOCHS", "3")
    assert _dpo_hparams() == {"beta": 0.1, "learning_rate": 5e-6, "num_train_epochs": 3}


@pytest.mark.parametrize("name", ["TWIN_DPO_BETA", "TWIN_DPO_LR", "TWIN_DPO_EPOCHS"])
def test_malformed_value_falls_back_to_default(monkeypatch, name):
    monkeypatch.setenv(name, "not-a-number")
    assert _dpo_hparams() == {"beta": 0.5, "learning_rate": 1e-5, "num_train_epochs": 1}


def test_dpo_stage_reads_the_resolved_hparams_not_hardcoded_literals():
    """Pins the wiring: the DPOConfig kwargs in _sft_dpo_stage must come from
    _dpo_hparams(), so a future edit cannot quietly re-hardcode beta=0.1."""
    src = inspect.getsource(local_pipeline._sft_dpo_stage)
    assert "_dpo_hparams()" in src
    assert 'beta=_dpo_hp["beta"]' in src
    assert 'learning_rate=_dpo_hp["learning_rate"]' in src
    assert 'num_train_epochs=_dpo_hp["num_train_epochs"]' in src
    assert "beta=0.1" not in src
