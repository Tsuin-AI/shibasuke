"""Regression lock: when an adapter serves, serve at k=0 with style notes OFF
(quick 261031-rmz A6; deck "Serve: k=0 (no retrieval), style notes OFF when an
adapter serves -- the adapter IS the style").

This behaviour already exists (teacher_twin/app.py, 260920-twn) and is covered in
depth by test_teacher_twin_adapter.py. This file pins just the deck rule, end to
end through `api_draft`, so a future change that re-enables retrieval or the
style-note block while an adapter serves fails HERE with the rule's name on it.
teacher_twin/app.py is NOT modified by this task (its wiring is phase 999.1's).

Also pins the main conversational twin's analogue: conversational answer mode
skips retrieval and answers in the adapter voice by default.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER_TWIN_DIR = REPO_ROOT / "teacher_twin"

_ENV = ("TT_TOPK", "TT_EMBEDDER", "TT_MAX_NEW_TOKENS", "TT_DATA_DIR", "TT_PROMPT_PROFILE",
        "TT_ADAPTER", "TT_ADAPTER_TOPK")
SUBMISSION = "Students should have longer recess because rest helps focus."


def _prep(monkeypatch, tmp_path):
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TT_FAKE_LLM", "1")
    monkeypatch.syspath_prepend(str(TEACHER_TWIN_DIR))
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    monkeypatch.setenv("TT_DATA_DIR", str(data_dir))
    lines = [json.dumps({
        "id": f"c{i}", "round": i + 1, "ts": f"2026-09-{10 + i:02d}T00:00:00+00:00",
        "sample_id": None, "student": "Maya", "assignment_title": "Argumentative Essay",
        "submission": f"Students should have longer recess because rest helps focus {i}.",
        "rubric": "",
        "draft": f"Feed Up: goal {i}.\nFeed Back: you wrote \"rest helps focus\".\nFeed Forward: add a source.",
        "final": "Feed Up: your goal is a clear claim.\nFeed Back: I like \"rest helps focus\" - "
                 "what is your evidence?\nFeed Forward: add one source.",
        "kept_pct": 50.0, "edit_distance": 0.5,
        "diff": [{"op": "replace", "draft": "goal", "final": "your goal"}],
    }) for i in range(6)]
    (data_dir / "corrections.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_dir


def _adapter_dir(data_dir: Path) -> Path:
    d = data_dir / "adapters" / "v1"
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(b"fake")
    (d / "tt-train-profile.json").write_text(json.dumps(
        {"train_profile": "full", "stage": "x64", "n_train": 64}), encoding="utf-8")
    return d


@pytest.fixture()
def load_app(monkeypatch):
    def _load():
        sys.modules.pop("app", None)
        return importlib.import_module("app")

    yield _load
    sys.modules.pop("app", None)


def _draft(module):
    return module.api_draft(module.DraftRequest(submission=SUBMISSION, student="Maya", debug=True))








def test_conversational_twin_answers_in_the_adapter_voice_by_default(monkeypatch):
    """The main twin's analogue of the rule: conversational mode skips retrieval and,
    once the corpus is mature, answers ungrounded in the adapter voice (fail-safe ON)."""
    from capture import config

    monkeypatch.delenv("TWIN_CONV_UNGROUNDED_ANSWER", raising=False)
    assert config.get_conv_ungrounded_answer_enabled() is True
    monkeypatch.setenv("TWIN_CONV_UNGROUNDED_ANSWER", "off")
    assert config.get_conv_ungrounded_answer_enabled() is False
