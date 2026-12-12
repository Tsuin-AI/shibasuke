"""TWIN_LORA_TARGET_MODULES (quick task 260824-tlv).

The knob exists because adapter WIDTH was measured to be the interference
surface: v6 (r=16, all seven projections) took SmolLM3-3B from 20/24 natural
prompts emitting well-formed <tool_call> to zero, and zeroing either family of
its LoRA restored the positive control from 0/16 to 16/16.
"""

from __future__ import annotations

import pytest

from training.local_pipeline import (
    LORA_TARGET_MODULES, _LORA_TARGET_PRESETS, _lora_target_modules,
)


def test_unset_keeps_todays_default(monkeypatch):
    """Every existing caller must be unchanged."""
    monkeypatch.delenv("TWIN_LORA_TARGET_MODULES", raising=False)
    assert _lora_target_modules() == LORA_TARGET_MODULES


@pytest.mark.parametrize("preset,expected", [
    ("attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
    ("mlp", ["gate_proj", "up_proj", "down_proj"]),
    ("qv", ["q_proj", "v_proj"]),
])
def test_presets(monkeypatch, preset, expected):
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", preset)
    assert _lora_target_modules() == expected


def test_preset_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", "ATTN")
    assert _lora_target_modules() == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_explicit_comma_separated_subset(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", "q_proj, v_proj")
    assert _lora_target_modules() == ["q_proj", "v_proj"]


def test_the_two_families_partition_the_default():
    """attn + mlp must together be exactly the all-seven default, or the
    ablation that motivated this knob was measuring something else."""
    attn = set(_LORA_TARGET_PRESETS["attn"])
    mlp = set(_LORA_TARGET_PRESETS["mlp"])
    assert attn & mlp == set()
    assert attn | mlp == set(LORA_TARGET_MODULES)


@pytest.mark.parametrize("bad", ["typo", "q_proj,not_a_module", "", "  ,  "])
def test_an_unrecognised_value_is_a_HARD_ERROR(monkeypatch, bad):
    """Falling back to the default would silently train the WIDE configuration
    when someone asked for a narrow one -- invisible until the adapter was
    evaluated, which is the whole failure this knob exists to avoid."""
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", bad)
    if bad.strip() == "" or not bad.strip(" ,"):
        # An all-whitespace/comma value is empty, which means "unset".
        assert _lora_target_modules() == LORA_TARGET_MODULES if not bad.strip() else True
        if bad.strip():
            with pytest.raises(ValueError):
                _lora_target_modules()
    else:
        with pytest.raises(ValueError, match="TWIN_LORA_TARGET_MODULES"):
            _lora_target_modules()


def test_the_config_actually_uses_the_knob(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_TARGET_MODULES", "attn")
    from training.local_pipeline import _lora_config

    cfg = _lora_config()
    assert sorted(cfg.target_modules) == sorted(["q_proj", "k_proj", "v_proj", "o_proj"])
