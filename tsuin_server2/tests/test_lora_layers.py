"""TWIN_LORA_LAYERS default = layers 12-15 (ltc recipe, base-style-kl runbook 2026-12-12).

History: the default was the deck recipe layers 12-15 (quick 261031-rmz A1): SFT@12-15
carried 98.8% of the full-depth effect and was the only trade-table arm that kept
restraint; all-layers FAILS restraint. On 2026-11-15 it briefly moved to r8/[8-19] (best
deferral point, voice cost unmeasured); on 2026-12-12 it returned to [12-15] as the ltc
recipe (r32/[12-15], voice 0.399, impI 29/30). A fresh twin trains 12-15 with NO env
tweak; 8-19 stays reproducible via TWIN_LORA_LAYERS=8-19 and the all-layers "overfit arm"
via TWIN_LORA_LAYERS=all.
"""

from __future__ import annotations

import pytest

from training.local_pipeline import DEFAULT_LORA_LAYERS, _lora_layers


def test_unset_defaults_to_12_to_15(monkeypatch):
    monkeypatch.delenv("TWIN_LORA_LAYERS", raising=False)
    assert _lora_layers() == [12, 13, 14, 15]


def test_default_constant_is_the_recipe_and_not_aliased(monkeypatch):
    monkeypatch.delenv("TWIN_LORA_LAYERS", raising=False)
    assert DEFAULT_LORA_LAYERS == [12, 13, 14, 15]
    got = _lora_layers()
    got.append(99)  # a caller mutating its copy must not corrupt the default
    assert _lora_layers() == [12, 13, 14, 15]


@pytest.mark.parametrize("blank", ["", "   "])
def test_empty_or_blank_is_treated_as_unset(monkeypatch, blank):
    monkeypatch.setenv("TWIN_LORA_LAYERS", blank)
    assert _lora_layers() == [12, 13, 14, 15]


@pytest.mark.parametrize("token", ["all", "ALL", " All "])
def test_all_escape_hatch_restores_every_layer(monkeypatch, token):
    """None is what _lora_config reads as 'do not pass layers_to_transform',
    i.e. the old all-36-layers behaviour (Stage C overfit arm)."""
    monkeypatch.setenv("TWIN_LORA_LAYERS", token)
    assert _lora_layers() is None


def test_range_override_unchanged(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_LAYERS", "8-19")
    assert _lora_layers() == list(range(8, 20))


def test_list_override_unchanged(monkeypatch):
    monkeypatch.setenv("TWIN_LORA_LAYERS", "8,9,10")
    assert _lora_layers() == [8, 9, 10]


@pytest.mark.parametrize("bad", ["typo", "19-8", "a-b", "1,two,3", "everything"])
def test_unparseable_value_is_a_hard_error(monkeypatch, bad):
    """Never silently fall back to the default (or to all layers): a typo must
    not masquerade as the run that was asked for."""
    monkeypatch.setenv("TWIN_LORA_LAYERS", bad)
    with pytest.raises(ValueError, match="TWIN_LORA_LAYERS"):
        _lora_layers()
