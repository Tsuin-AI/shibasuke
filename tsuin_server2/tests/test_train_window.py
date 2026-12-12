"""TWIN_TRAIN_WINDOW -- the sliding training window (quick 261031-rmz A4).

Deck: "above 64 corrections, slide the training window (track the current voice,
not the first 80)". Ships INERT (default 0 = off = every row). Applied after the
manual-skip filter and BEFORE split_heldout, so held-out is carved from inside the
window. GPU-free: run() is driven with both child spawns stubbed.
"""

from __future__ import annotations

import json
import os

import pytest

from capture.config import get_train_window
from training.dataset_builder import apply_train_window


def _row(rid, *, skipped=False):
    return {
        "row_id": rid,
        "messages": [{"role": r, "content": f"{r}-{rid}"} for r in ("system", "tool", "twin", "user")],
        **({"skipped": True} if skipped else {}),
    }


def _malformed(rid):
    return {"row_id": rid, "commit_sha": "c", "feedback": {"free_text": "x"}}


# --- config knob -----------------------------------------------------------------

def test_window_defaults_to_zero_off(monkeypatch):
    monkeypatch.delenv("TWIN_TRAIN_WINDOW", raising=False)
    assert get_train_window() == 0


@pytest.mark.parametrize("raw,expected", [("64", 64), ("0", 0), ("-3", 0), ("x", 0), ("", 0)])
def test_window_parse_and_fail_safe(monkeypatch, raw, expected):
    monkeypatch.setenv("TWIN_TRAIN_WINDOW", raw)
    assert get_train_window() == expected


# --- apply_train_window (pure) -------------------------------------------------------

def test_window_zero_returns_the_rows_object_untouched():
    rows = [_row("a"), _malformed("m"), _row("b")]
    kept, out = apply_train_window(rows, 0)
    assert kept is rows  # byte-identical: not even filtered
    assert out == []


def test_window_keeps_most_recent_n_wellformed_in_order():
    rows = [_row(f"r{i}") for i in range(120)]
    kept, out = apply_train_window(rows, 64)
    assert [r["row_id"] for r in kept] == [f"r{i}" for i in range(56, 120)]
    assert [r["row_id"] for r in out] == [f"r{i}" for i in range(56)]


def test_window_counts_real_corrections_not_malformed_rows():
    rows = [_row("a"), _malformed("m1"), _row("b"), _malformed("m2"), _row("c")]
    kept, out = apply_train_window(rows, 2)
    assert [r["row_id"] for r in kept] == ["b", "c"]
    assert [r["row_id"] for r in out] == ["a"]


def test_window_larger_than_corpus_keeps_everything_wellformed():
    rows = [_row("a"), _malformed("m"), _row("b")]
    kept, out = apply_train_window(rows, 64)
    assert [r["row_id"] for r in kept] == ["a", "b"]
    assert out == []


def test_window_does_not_mutate_input():
    rows = [_row(f"r{i}") for i in range(10)]
    snapshot = list(rows)
    apply_train_window(rows, 3)
    assert rows == snapshot


# --- through the REAL run() (children stubbed) -----------------------------------------

def _drive_run(monkeypatch, tmp_path, rows, window=None, heldout_n=5):
    import training.local_pipeline as lp

    seen = {}

    def fake_sft_dpo(dev_id, output_dir, version, train_rows, heldout_rows, *a, **k):
        seen["train"] = [r["row_id"] for r in train_rows]
        seen["heldout"] = [r["row_id"] for r in heldout_rows]
        d = os.path.join(output_dir, "dpo")
        os.makedirs(d, exist_ok=True)
        return {"dpo_save_path": d, "heldout_n": len(heldout_rows)}

    monkeypatch.setattr(lp, "_spawn_sft_dpo_subprocess", fake_sft_dpo)
    monkeypatch.setattr(lp, "_spawn_ppo_subprocess", lambda *a, **k: {"stage": "dpo", "adapter_path": a[0]})
    monkeypatch.setenv("TWIN_SKIP_PPO", "1")
    monkeypatch.delenv("TWIN_PRUNE_DATASET", raising=False)
    monkeypatch.delenv("TWIN_PRUNE_JUDGE", raising=False)
    if window is None:
        monkeypatch.delenv("TWIN_TRAIN_WINDOW", raising=False)
    else:
        monkeypatch.setenv("TWIN_TRAIN_WINDOW", str(window))
    result = lp.run("demo-dev", {"rows": rows, "version": 1, "output_dir": str(tmp_path / "out"),
                                 "heldout_n": heldout_n})
    manifest = json.loads(open(os.path.join(result["adapter_path"], "train_manifest.json"),
                               encoding="utf-8").read())
    return seen, manifest


def test_run_default_trains_on_every_row(monkeypatch, tmp_path):
    rows = [_row(f"r{i}") for i in range(30)]
    seen, manifest = _drive_run(monkeypatch, tmp_path, rows, window=None)
    assert seen["train"] == [f"r{i}" for i in range(25)]
    assert seen["heldout"] == [f"r{i}" for i in range(25, 30)]
    assert "windowed_out_row_ids" not in manifest  # byte-identical manifest keys


def test_run_window_trains_on_most_recent_n_and_holds_out_from_inside_it(monkeypatch, tmp_path):
    rows = [_row(f"r{i}") for i in range(120)]
    seen, manifest = _drive_run(monkeypatch, tmp_path, rows, window=64, heldout_n=5)
    in_window = [f"r{i}" for i in range(56, 120)]
    assert seen["train"] + seen["heldout"] == in_window
    assert seen["heldout"] == [f"r{i}" for i in range(115, 120)]  # last 5 OF THE WINDOW
    assert len(seen["train"]) == 59
    # provenance: windowed-out rows are named, and the partition identity still holds
    assert manifest["windowed_out_row_ids"] == [f"r{i}" for i in range(56)]
    flat = manifest["trained_row_ids"] + manifest["heldout_row_ids"] + manifest["manual_skip_row_ids"]
    assert len(flat) + manifest["dropped_malformed"] == 120
    assert set(manifest["windowed_out_row_ids"]).isdisjoint(flat)


def test_run_window_is_applied_after_the_manual_skip_filter(monkeypatch, tmp_path):
    """A pruned row must not occupy a window slot."""
    rows = [_row(f"r{i}") for i in range(10)]
    rows[9] = _row("r9", skipped=True)
    seen, _ = _drive_run(monkeypatch, tmp_path, rows, window=4, heldout_n=1)
    assert seen["train"] + seen["heldout"] == ["r5", "r6", "r7", "r8"]
