"""Tests for the Fast-Weight Memory config surface (FW-06, FW-07).

Covers capture.config's eight `get_fastweights_*` getters: default values
when the corresponding TWIN_FASTWEIGHTS_* env var is unset, the kill-switch
truthy set, and the fail-safe fallthrough for a garbage value on each knob
(see 05-01-PLAN.md Task 1). Task 2 adds the FW-07 config-boundary proof that
importing capture.config never pulls torch/sentence_transformers into
sys.modules.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from capture import config


# --- get_fastweights_enabled() (kill-switch) ------------------------------

def test_enabled_defaults_off_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_ENABLED", raising=False)
    assert config.get_fastweights_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "TRUE", "On", "YES"])
def test_enabled_truthy_values(monkeypatch, value):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_ENABLED", value)
    assert config.get_fastweights_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "nonsense", "", "off", "no"])
def test_enabled_falsy_values(monkeypatch, value):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_ENABLED", value)
    assert config.get_fastweights_enabled() is False


# --- get_fastweights_embedder() -------------------------------------------

def test_embedder_defaults_to_sentence_transformer_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_EMBEDDER", raising=False)
    assert config.get_fastweights_embedder() == "sentence_transformer"


def test_embedder_accepts_hidden_state(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_EMBEDDER", "hidden_state")
    assert config.get_fastweights_embedder() == "hidden_state"


def test_embedder_accepts_sentence_transformer_explicit(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_EMBEDDER", "sentence_transformer")
    assert config.get_fastweights_embedder() == "sentence_transformer"


def test_embedder_garbage_falls_back_to_sentence_transformer(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_EMBEDDER", "typo_value")
    assert config.get_fastweights_embedder() == "sentence_transformer"


# --- get_fastweights_form() -----------------------------------------------

def test_form_defaults_to_kv_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_FORM", raising=False)
    assert config.get_fastweights_form() == "kv"


def test_form_accepts_matrix(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "matrix")
    assert config.get_fastweights_form() == "matrix"


def test_form_garbage_falls_back_to_kv(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "typo_value")
    assert config.get_fastweights_form() == "kv"


# --- get_fastweights_decay() ------------------------------------------------

def test_decay_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_DECAY", raising=False)
    assert config.get_fastweights_decay() == 0.98


def test_decay_parses_valid_float(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_DECAY", "0.5")
    assert config.get_fastweights_decay() == 0.5


def test_decay_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_DECAY", "not-a-float")
    assert config.get_fastweights_decay() == 0.98


# --- get_fastweights_write_rate() ------------------------------------------

def test_write_rate_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_WRITE_RATE", raising=False)
    assert config.get_fastweights_write_rate() == 0.2


def test_write_rate_parses_valid_float(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_WRITE_RATE", "0.7")
    assert config.get_fastweights_write_rate() == 0.7


def test_write_rate_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_WRITE_RATE", "not-a-float")
    assert config.get_fastweights_write_rate() == 0.2


# --- get_fastweights_top_k() -------------------------------------------------

def test_top_k_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_TOP_K", raising=False)
    assert config.get_fastweights_top_k() == 3


def test_top_k_parses_valid_int(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_TOP_K", "5")
    assert config.get_fastweights_top_k() == 5


def test_top_k_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_TOP_K", "not-an-int")
    assert config.get_fastweights_top_k() == 3


# --- get_fastweights_capacity() ---------------------------------------------

def test_capacity_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_CAPACITY", raising=False)
    assert config.get_fastweights_capacity() == 200


def test_capacity_parses_valid_int(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_CAPACITY", "50")
    assert config.get_fastweights_capacity() == 50


def test_capacity_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_CAPACITY", "not-an-int")
    assert config.get_fastweights_capacity() == 200


# --- get_fastweights_hidden_device() -----------------------------------------

def test_hidden_device_defaults_to_cpu_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_HIDDEN_DEVICE", raising=False)
    assert config.get_fastweights_hidden_device() == "cpu"


def test_hidden_device_returns_stripped_lowercased_value(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_HIDDEN_DEVICE", "  MPS  ")
    assert config.get_fastweights_hidden_device() == "mps"


# --- FW-07 config-boundary guarantee ----------------------------------------

def test_config_import_pulls_no_torch_or_sentence_transformers():
    """Importing capture.config must never drag torch or sentence_transformers
    into sys.modules -- the FW-07 "kill-switch OFF loads nothing new" contract
    begins at this config-module boundary. Run in a subprocess because the
    parent pytest process has almost certainly already imported torch via
    other test modules; the subprocess proves capture.config itself introduces
    no such import."""
    script = (
        "import sys\n"
        "import capture.config as config\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
        "assert config.get_fastweights_enabled() is False, "
        "'kill-switch must read OFF when TWIN_FASTWEIGHTS_ENABLED is unset'\n"
        "print('OK')\n"
    )
    child_env = dict(os.environ)
    child_env.pop("TWIN_FASTWEIGHTS_ENABLED", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=child_env,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert result.returncode == 0, (
        f"subprocess import check failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "OK" in result.stdout
