"""GPU-free tests for `local_pipeline._build_or_resume_model` and
`_warn_resumed_lora_knobs_ignored` (quick 261101-qty).

No model is built and nothing is downloaded: the two PEFT seams
(`PeftModel.from_pretrained` and `peft.get_peft_model`) are monkeypatched to
sentinels, and the resume paths are plain tmp dirs so `os.path.isdir` is True.
These pin:
  * a resolvable snapshot RESUMES and silently inherits structure (knobs inert);
  * `TWIN_LORA_FORCE_FRESH=1` BYPASSES the resume and builds a fresh LoRA that
    honors TWIN_LORA_* (r / layers), leaving style_resumed_from/warm_started_from
    None;
  * the new WARNING fires on BOTH resume branches when a knob is set, and is
    silent (default path byte-identical) when none is set.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

peft = pytest.importorskip("peft")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import local_pipeline as lp  # noqa: E402

_LORA_ENV = ("TWIN_LORA_FORCE_FRESH", "TWIN_WARM_START", "TWIN_LORA_RANK",
             "TWIN_LORA_LAYERS", "TWIN_LORA_ALPHA")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Hermetic: no TWIN_LORA_* / warm-start env leaks between tests."""
    for name in _LORA_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def seams(monkeypatch):
    """Patch the two PEFT seams so no real model is built; record every call.

    The helper does `from peft import get_peft_model` / `from peft import PeftModel`
    at call time, so patching the `peft` module attributes is picked up.
    """
    rec = {"from_pretrained": [], "get_peft_model": []}

    def fake_from_pretrained(model, path, **kw):
        rec["from_pretrained"].append((model, path, kw))
        return "RESUMED-MODEL"

    def fake_get_peft_model(model, config):
        rec["get_peft_model"].append((model, config))
        return "FRESH-MODEL"

    monkeypatch.setattr(peft.PeftModel, "from_pretrained", staticmethod(fake_from_pretrained))
    monkeypatch.setattr(peft, "get_peft_model", fake_get_peft_model)
    return rec


# --- (a) RESUME wins; the knobs are silently inherited (no effect) -------------------------------
def test_resume_wins_and_structure_knobs_are_ignored(seams, monkeypatch, tmp_path):
    monkeypatch.setenv("TWIN_LORA_RANK", "8")
    monkeypatch.setenv("TWIN_LORA_LAYERS", "8-11")
    style_dir = str(tmp_path)

    model, style_from, warm_from, dus = lp._build_or_resume_model("BASE", style_dir, None)

    assert model == "RESUMED-MODEL"
    assert style_from == style_dir
    assert warm_from is None
    assert dus is None
    assert len(seams["from_pretrained"]) == 1
    base, path, kw = seams["from_pretrained"][0]
    assert base == "BASE" and path == style_dir and kw.get("is_trainable") is True
    # the knobs had NO effect on structure: a fresh LoRA was never built
    assert seams["get_peft_model"] == []


# --- (b) FORCE_FRESH bypasses resume and honors r / layers ---------------------------------------
def test_force_fresh_bypasses_resume_and_honors_knobs(seams, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TWIN_LORA_FORCE_FRESH", "1")
    monkeypatch.setenv("TWIN_LORA_RANK", "8")
    monkeypatch.setenv("TWIN_LORA_LAYERS", "8-11")
    style_dir = str(tmp_path)

    model, style_from, warm_from, dus = lp._build_or_resume_model("BASE", style_dir, None)

    assert seams["from_pretrained"] == []            # the snapshot was NOT resumed
    assert len(seams["get_peft_model"]) == 1         # a fresh LoRA WAS built
    assert model == "FRESH-MODEL"
    assert style_from is None and warm_from is None and dus is None

    _, config = seams["get_peft_model"][0]
    assert config.r == 8
    assert config.layers_to_transform == [8, 9, 10, 11]

    out = capsys.readouterr().out
    assert "TWIN_LORA_FORCE_FRESH" in out and style_dir in out


# --- (c) the WARNING fires on BOTH resume branches when a knob is set -----------------------------
def test_warning_fires_on_style_resume_when_knob_set(seams, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TWIN_LORA_RANK", "8")
    style_dir = str(tmp_path)

    lp._build_or_resume_model("BASE", style_dir, None)

    out = capsys.readouterr().out
    assert "WARNING" in out and "IGNORED" in out
    assert style_dir in out and "TWIN_LORA_RANK" in out


def test_warning_fires_on_warm_resume_when_knob_set(seams, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TWIN_WARM_START", "1")
    monkeypatch.setenv("TWIN_LORA_ALPHA", "16")
    warm_dir = tmp_path / "warm"
    warm_dir.mkdir()

    model, style_from, warm_from, _ = lp._build_or_resume_model("BASE", None, str(warm_dir))

    assert model == "RESUMED-MODEL" and warm_from == str(warm_dir) and style_from is None
    out = capsys.readouterr().out
    assert "WARNING" in out and "IGNORED" in out
    assert str(warm_dir) in out and "TWIN_LORA_ALPHA" in out


def test_no_warning_when_no_knob_set_but_resume_still_happens(seams, monkeypatch, tmp_path, capsys):
    # default path: a snapshot still resumes, the existing line still prints, and
    # NO warning is emitted -- i.e. stdout is byte-identical to before this change.
    style_dir = str(tmp_path)

    model, style_from, _, _ = lp._build_or_resume_model("BASE", style_dir, None)

    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert "STYLE resumed from snapshot" in out and style_dir in out
    assert model == "RESUMED-MODEL" and style_from == style_dir
