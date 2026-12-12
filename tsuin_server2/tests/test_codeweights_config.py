"""Tests for the CodeWeights config surface (Phase 6, CW-02):

capture.config's get_codeweights_snapshot_key/get_codeweights_chunk_budget_chars,
plus the extended get_fastweights_form() "code_chunks" enum value. Mirrors
test_fastweights_config.py's monkeypatch/delenv conventions and its FW-07
subprocess-isolated import-light check.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from capture import config


# --- get_fastweights_form() extension (code_chunks) -------------------------

def test_form_defaults_to_kv_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_FASTWEIGHTS_FORM", raising=False)
    assert config.get_fastweights_form() == "kv"


def test_form_accepts_matrix(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "matrix")
    assert config.get_fastweights_form() == "matrix"


def test_form_accepts_code_chunks(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "code_chunks")
    assert config.get_fastweights_form() == "code_chunks"


@pytest.mark.parametrize("value", ["Code_Chunks", "  code_chunks  ", "CODE_CHUNKS"])
def test_form_accepts_code_chunks_mixed_case_and_whitespace(monkeypatch, value):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", value)
    assert config.get_fastweights_form() == "code_chunks"


def test_form_garbage_falls_back_to_kv(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "typo_value")
    assert config.get_fastweights_form() == "kv"


def test_form_accepts_code_chunks_hybrid(monkeypatch):
    monkeypatch.setenv("TWIN_FASTWEIGHTS_FORM", "code_chunks_hybrid")
    assert config.get_fastweights_form() == "code_chunks_hybrid"


def test_no_parallel_codeweights_form_knob_exists():
    # CW-02 explicitly forbids a second form-selection function -- the
    # extended get_fastweights_form() is the single source of truth.
    assert not hasattr(config, "get_codeweights_form")


# --- get_codeweights_snapshot_key() ------------------------------------------

def test_snapshot_key_defaults_to_empty_string_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CODEWEIGHTS_SNAPSHOT", raising=False)
    assert config.get_codeweights_snapshot_key() == ""


def test_snapshot_key_returns_stripped_value(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_SNAPSHOT", "  abc1234  ")
    assert config.get_codeweights_snapshot_key() == "abc1234"


# --- get_codeweights_chunk_budget_chars() ------------------------------------

def test_chunk_budget_defaults_to_1500_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS", raising=False)
    assert config.get_codeweights_chunk_budget_chars() == 1500


def test_chunk_budget_parses_valid_int(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS", "800")
    assert config.get_codeweights_chunk_budget_chars() == 800


def test_chunk_budget_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS", "not-an-int")
    assert config.get_codeweights_chunk_budget_chars() == 1500


# --- get_codeweights_hybrid_alpha() ------------------------------------------

def test_hybrid_alpha_defaults_to_point_six_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CODEWEIGHTS_HYBRID_ALPHA", raising=False)
    assert config.get_codeweights_hybrid_alpha() == 0.6


def test_hybrid_alpha_parses_valid_float(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_HYBRID_ALPHA", "0.2")
    assert config.get_codeweights_hybrid_alpha() == 0.2


def test_hybrid_alpha_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_HYBRID_ALPHA", "not-a-float")
    assert config.get_codeweights_hybrid_alpha() == 0.6


# --- get_codeweights_hybrid_floor_override() ---------------------------------

def test_hybrid_floor_override_defaults_to_none_when_unset(monkeypatch):
    monkeypatch.delenv("TWIN_CODEWEIGHTS_HYBRID_FLOOR", raising=False)
    assert config.get_codeweights_hybrid_floor_override() is None


def test_hybrid_floor_override_parses_valid_float(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_HYBRID_FLOOR", "0.5")
    assert config.get_codeweights_hybrid_floor_override() == 0.5


def test_hybrid_floor_override_garbage_falls_back_to_none(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_HYBRID_FLOOR", "not-a-float")
    assert config.get_codeweights_hybrid_floor_override() is None


def test_hybrid_floor_override_blank_falls_back_to_none(monkeypatch):
    monkeypatch.setenv("TWIN_CODEWEIGHTS_HYBRID_FLOOR", "   ")
    assert config.get_codeweights_hybrid_floor_override() is None


# --- get_codeweights_hybrid_path_matching / _symbol_matching / _abstention ----
# (quick task 260808-ues introduced these three toggles; quick task
# 260808-v62 flipped the symbol rung's shipped default to OFF. The
# governing invariant is that each toggle fails safe to ITS OWN SHIPPED
# DEFAULT, not uniformly to ON: path and abstention ship ON and keep
# failing safe to ON -- the danger on a live serving path is silently
# REMOVING a shipped component. The symbol rung ships OFF as of this task
# and fails safe to OFF -- the danger inverted: it is now silently ADDING
# BACK a component measured to contribute nothing when path matching is
# on. See the dedicated fail-safe-to-OFF block below for the symbol rung.)

_HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS = [
    ("get_codeweights_hybrid_path_matching", "TWIN_CODEWEIGHTS_HYBRID_PATH_MATCHING"),
    ("get_codeweights_hybrid_abstention", "TWIN_CODEWEIGHTS_HYBRID_ABSTENTION"),
]


@pytest.mark.parametrize("getter_name,envvar", _HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS)
def test_hybrid_toggle_defaults_true_when_unset(monkeypatch, getter_name, envvar):
    monkeypatch.delenv(envvar, raising=False)
    assert getattr(config, getter_name)() is True


@pytest.mark.parametrize("getter_name,envvar", _HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS)
def test_hybrid_toggle_defaults_true_when_blank_or_whitespace(monkeypatch, getter_name, envvar):
    monkeypatch.setenv(envvar, "   ")
    assert getattr(config, getter_name)() is True


@pytest.mark.parametrize("getter_name,envvar", _HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS)
@pytest.mark.parametrize("value", ["0", "false", "no", "off", "OFF", " False "])
def test_hybrid_toggle_false_for_falsy_set_case_and_whitespace_tolerant(monkeypatch, getter_name, envvar, value):
    monkeypatch.setenv(envvar, value)
    assert getattr(config, getter_name)() is False


@pytest.mark.parametrize("getter_name,envvar", _HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS)
def test_hybrid_toggle_true_for_garbage_fails_safe_to_on(monkeypatch, getter_name, envvar):
    monkeypatch.setenv(envvar, "typo_value")
    assert getattr(config, getter_name)() is True


@pytest.mark.parametrize("getter_name,envvar", _HYBRID_FAIL_SAFE_ON_GETTERS_AND_ENVVARS)
@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_hybrid_toggle_true_for_explicit_truthy(monkeypatch, getter_name, envvar, value):
    monkeypatch.setenv(envvar, value)
    assert getattr(config, getter_name)() is True


# --- get_codeweights_hybrid_symbol_matching -- fails safe to OFF -------------
# (quick task 260808-v62: the ablation showed the symbol rung contributes
# nothing when path matching is on, so its shipped default flipped to OFF
# and its fail-safe direction inverted to match -- a typo must not silently
# re-add a component measured to be worth nothing.)

_SYMBOL_MATCHING_ENVVAR = "TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING"


def test_symbol_matching_defaults_false_when_unset(monkeypatch):
    monkeypatch.delenv(_SYMBOL_MATCHING_ENVVAR, raising=False)
    assert config.get_codeweights_hybrid_symbol_matching() is False


def test_symbol_matching_defaults_false_when_blank_or_whitespace(monkeypatch):
    monkeypatch.setenv(_SYMBOL_MATCHING_ENVVAR, "   ")
    assert config.get_codeweights_hybrid_symbol_matching() is False


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "OFF", " False "])
def test_symbol_matching_false_for_falsy_set_case_and_whitespace_tolerant(monkeypatch, value):
    monkeypatch.setenv(_SYMBOL_MATCHING_ENVVAR, value)
    assert config.get_codeweights_hybrid_symbol_matching() is False


def test_symbol_matching_false_for_garbage_fails_safe_to_off(monkeypatch):
    monkeypatch.setenv(_SYMBOL_MATCHING_ENVVAR, "typo_value")
    assert config.get_codeweights_hybrid_symbol_matching() is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "ON", " True "])
def test_symbol_matching_true_for_explicit_truthy_still_reachable(monkeypatch, value):
    monkeypatch.setenv(_SYMBOL_MATCHING_ENVVAR, value)
    assert config.get_codeweights_hybrid_symbol_matching() is True


# --- import-light guarantee ---------------------------------------------------

def test_config_import_pulls_no_torch_or_sentence_transformers():
    """Importing capture.config must never drag torch or sentence_transformers
    into sys.modules -- same FW-07 boundary proof as
    test_fastweights_config.py's equivalent check, extended to also assert
    the new codeweights knobs read their fail-safe defaults. Run in a
    subprocess for the same reason: the parent pytest process has almost
    certainly already imported torch via other test modules."""
    script = (
        "import sys\n"
        "import capture.config as config\n"
        "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'\n"
        "assert 'sentence_transformers' not in sys.modules, "
        "'sentence_transformers leaked into sys.modules'\n"
        "assert config.get_fastweights_form() == 'kv', "
        "'form must fail safe to kv when unset'\n"
        "assert config.get_codeweights_snapshot_key() == '', "
        "'snapshot key must default to empty string'\n"
        "assert config.get_codeweights_chunk_budget_chars() == 1500, "
        "'chunk budget must default to 1500'\n"
        "assert config.get_codeweights_hybrid_symbol_matching() is False, "
        "'symbol-matching rung must default OFF (quick task 260808-v62)'\n"
        "print('OK')\n"
    )
    child_env = dict(os.environ)
    child_env.pop("TWIN_FASTWEIGHTS_FORM", None)
    child_env.pop("TWIN_CODEWEIGHTS_SNAPSHOT", None)
    child_env.pop("TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS", None)
    child_env.pop("TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING", None)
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
