"""Tests for capture.conversation_feedback — turning a corrected conversation
turn into a stored ChatML training row (CAP-04, D-07), the second Personal-
Feedback source alongside commits.
"""
from __future__ import annotations

import capture.conversation_feedback as cf
from capture.chatml import assert_row_shape


class _FakeStore:
    def __init__(self):
        self.rows = []

    def append_training_row(self, dev_id, row):
        self.rows.append((dev_id, row))


def test_capture_appends_one_valid_conversation_row(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(cf, "get_store", lambda: store)

    row = cf.capture_conversation_feedback(
        dev_id="demo-dev",
        question="why the auth refactor?",
        twin_answer="for cleanliness",
        correction="no, it was the refresh-token race",
        source_ref="555",
    )

    assert len(store.rows) == 1
    dev_id, appended = store.rows[0]
    assert dev_id == "demo-dev"
    assert appended is row
    assert_row_shape(row)  # never write a shape-drifted row
    assert row["source"] == "discord"
    assert row["feedback"]["free_text"] == "no, it was the refresh-token race"
    assert row["messages"][3]["content"] == "no, it was the refresh-token race"
    assert "for cleanliness" in row["messages"][2]["content"]
    assert row["commit_sha"] == "555"


def test_conversation_row_feeds_the_dpo_builder_like_a_commit_row(monkeypatch):
    """A Discord-captured row must flow into SFT/DPO/PPO identically to a commit
    row — same well-formedness gate, same {prompt, chosen, rejected} mapping."""
    from training.dataset_builder import build_dpo_dataset, is_wellformed_row

    store = _FakeStore()
    monkeypatch.setattr(cf, "get_store", lambda: store)
    row = cf.capture_conversation_feedback(
        dev_id="demo-dev", question="q?", twin_answer="the twin answer", correction="the correction", source_ref="1",
    )

    assert is_wellformed_row(row) is True
    dpo = list(build_dpo_dataset([row]))
    assert len(dpo) == 1
    # twin's answer becomes the rejected turn; developer correction becomes chosen
    assert "the twin answer" in dpo[0]["rejected"][0]["content"]
    assert "the correction" in dpo[0]["chosen"][0]["content"]
