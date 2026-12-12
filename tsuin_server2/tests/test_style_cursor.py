"""Style cursor + snapshot: 'what has already been trained on'.

style_rows.jsonl is append-only and read in order, so the cursor is an integer
offset into it. Paired with the style SNAPSHOT (which accumulates style across
runs), training each new sentence exactly once is what "acquire the style over
time" means.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routers.training import (  # noqa: E402
    STYLE_CURSOR_KEY,
    _advance_style_cursor,
    _style_plan,
)


class _Store:
    def __init__(self, style_rows=None, kv=None, adapters="/tmp/fake-adapters/demo-dev"):
        self._style = style_rows if style_rows is not None else []
        self.kv = dict(kv or {})
        self._adapters = adapters

    def list_style_rows(self, dev_id):
        return self._style

    def get_kv(self, dev_id):
        return dict(self.kv)

    def set_kv(self, dev_id, patch):
        self.kv.update(patch)
        return dict(self.kv)

    def adapters_dir(self, dev_id):
        return self._adapters


def _rows(n):
    return [{"text": f"sentence {i}"} for i in range(n)]


def test_first_run_trains_every_sentence():
    plan = _style_plan(_Store(_rows(5)), "demo-dev")
    assert plan["style_rows"] == _rows(5)
    assert plan["_style_cursor_end"] == 5


def test_next_run_trains_only_the_unseen_tail():
    # 5 already trained, 3 new messages arrived since
    store = _Store(_rows(8), kv={STYLE_CURSOR_KEY: 5})
    plan = _style_plan(store, "demo-dev")
    assert [r["text"] for r in plan["style_rows"]] == ["sentence 5", "sentence 6", "sentence 7"]
    assert plan["_style_cursor_end"] == 8


def test_no_new_messages_means_nothing_to_train():
    plan = _style_plan(_Store(_rows(5), kv={STYLE_CURSOR_KEY: 5}), "demo-dev")
    assert plan["style_rows"] == []
    assert plan["_style_cursor_end"] == 5


def test_cursor_beyond_corpus_is_clamped_not_negative_slice():
    # A corpus that shrank (or a corrupt cursor) must not resurrect old rows via
    # a negative/oversized slice.
    plan = _style_plan(_Store(_rows(3), kv={STYLE_CURSOR_KEY: 99}), "demo-dev")
    assert plan["style_rows"] == []
    assert plan["_style_cursor_end"] == 3


def test_corrupt_cursor_values_do_not_crash():
    for bad in (None, 0, "", -4):
        plan = _style_plan(_Store(_rows(3), kv={STYLE_CURSOR_KEY: bad}), "demo-dev")
        assert plan["style_rows"] == _rows(3)


def test_snapshot_path_is_none_until_one_exists_then_resumed(tmp_path):
    snap = tmp_path / "adapters" / "demo-dev"
    store = _Store(_rows(2), adapters=str(snap))
    # no snapshot yet -> start clean, but still save to the canonical place
    plan = _style_plan(store, "demo-dev")
    assert plan["style_adapter_path"] is None
    assert plan["style_adapter_save_dir"] == os.path.join(str(snap), "style")
    # once it exists -> resume from it
    os.makedirs(os.path.join(str(snap), "style"))
    assert _style_plan(store, "demo-dev")["style_adapter_path"] == os.path.join(str(snap), "style")


def test_cursor_only_advances_on_success():
    # The whole point of committing in complete_job: a failed run must re-train
    # its slice next time rather than silently lose those sentences forever.
    store = _Store(_rows(8), kv={STYLE_CURSOR_KEY: 5})
    plan = _style_plan(store, "demo-dev")
    assert store.kv[STYLE_CURSOR_KEY] == 5          # dispatch alone changes nothing
    _advance_style_cursor(store, "demo-dev", plan["_style_cursor_end"])
    assert store.kv[STYLE_CURSOR_KEY] == 8          # committed only after success
    assert _style_plan(store, "demo-dev")["style_rows"] == []   # nothing re-trained
