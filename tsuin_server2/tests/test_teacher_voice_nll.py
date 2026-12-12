"""Phase 7 (07-02): the voice leg of the triad promotion gate.

GPU-free and torch-free throughout: `_FakeModel`/`_FakeTokenizer` below never import torch, and
none of these tests import it either. Where a negative control exists, its clean positive is
asserted in the SAME test (the convention `tests/test_teacher_ship_gates.py`'s docstring
records), so a gate that rejects everything is distinguishable from a gate that discriminates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "tsuin_server2" / "training"
for _p in (str(TRAINING_DIR), str(TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_voice_nll as tvn  # noqa: E402
import routers.training as training_router  # noqa: E402


class _FakeStore:
    """Models the same `get_kv`/`set_kv`/`list_style_rows` shape as
    `tests/test_training_router.py`'s `_FakeStore`, plus a `set_kv` call counter."""

    def __init__(self, style_rows=None, kv=None):
        self._style_rows = list(style_rows or [])
        self.kv = dict(kv or {})
        self.set_kv_calls = 0

    def list_style_rows(self, dev_id):
        return list(self._style_rows)

    def get_kv(self, dev_id):
        return dict(self.kv)

    def set_kv(self, dev_id, patch):
        self.set_kv_calls += 1
        self.kv.update(patch)
        return dict(self.kv)


def _style_rows(n):
    return [{"row_id": f"r{i}", "text": f"sentence {i}"} for i in range(n)]


# --- Task 1: reservation ------------------------------------------------------------------

def test_style_cursor_key_matches_the_router():
    assert tvn.STYLE_CURSOR_KEY == training_router.STYLE_CURSOR_KEY


def test_reserve_from_zero_cursor_sets_cursor_to_h_and_records_ids_and_sha():
    store = _FakeStore(style_rows=_style_rows(40))
    report = tvn.reserve_voice_heldout(store, "dev", h=16)

    assert report["state"] == "RESERVED"
    assert report["reserved_range"] == [0, 16]
    assert report["row_ids"] == [f"r{i}" for i in range(16)]
    assert store.kv[tvn.STYLE_CURSOR_KEY] == 16
    assert store.kv[tvn.VOICE_HELDOUT_N_KEY] == 16
    assert store.kv[tvn.VOICE_HELDOUT_IDS_KEY] == [f"r{i}" for i in range(16)]
    import hashlib
    expected_sha = hashlib.sha256(
        "\n".join(f"sentence {i}" for i in range(16)).encode("utf-8")
    ).hexdigest()
    assert store.kv[tvn.VOICE_HELDOUT_SHA_KEY] == expected_sha

    # Reserved rows can never re-enter all_style[cursor:] (the same slicing expression
    # `_style_plan` uses).
    cursor = store.kv[tvn.STYLE_CURSOR_KEY]
    all_style = store.list_style_rows("dev")
    remaining = all_style[cursor:]
    assert not any(r["row_id"] in report["row_ids"] for r in remaining)


def test_second_reservation_is_idempotent_and_does_not_move_the_cursor():
    store = _FakeStore(style_rows=_style_rows(40))
    first = tvn.reserve_voice_heldout(store, "dev", h=16)
    assert first["state"] == "RESERVED"
    kv_after_first = dict(store.kv)

    second = tvn.reserve_voice_heldout(store, "dev", h=16)
    assert second["state"] == "ALREADY_RESERVED"
    assert store.kv == kv_after_first  # no rewrite, no cursor move


def test_reserve_at_nonzero_cursor_reserves_the_next_h_not_a_prefix():
    # Rows 0..9 already trained; reserving must take rows 10..25, NOT 0..15.
    store = _FakeStore(style_rows=_style_rows(40), kv={tvn.STYLE_CURSOR_KEY: 10})
    report = tvn.reserve_voice_heldout(store, "dev", h=16)

    assert report["state"] == "RESERVED"
    assert report["reserved_range"] == [10, 26]
    assert report["row_ids"] == [f"r{i}" for i in range(10, 26)]
    assert store.kv[tvn.STYLE_CURSOR_KEY] == 26

    # Unreachable for both the cursor-at-0 and cursor-at-10 cases (test name 2 of Task 3).
    all_style = store.list_style_rows("dev")
    remaining = all_style[store.kv[tvn.STYLE_CURSOR_KEY]:]
    assert not any(r["row_id"] in report["row_ids"] for r in remaining)


def test_reserved_slice_is_unreachable_by_the_cursor_slice():
    for cursor_before in (0, 10):
        kv = {} if cursor_before == 0 else {tvn.STYLE_CURSOR_KEY: cursor_before}
        store = _FakeStore(style_rows=_style_rows(40), kv=kv)
        report = tvn.reserve_voice_heldout(store, "dev", h=16)
        assert report["state"] == "RESERVED"

        cursor = int(store.get_kv("dev").get(tvn.STYLE_CURSOR_KEY, 0) or 0)
        all_style = store.list_style_rows("dev")
        cursor = max(0, min(cursor, len(all_style)))
        fresh = all_style[cursor:]  # `_style_plan`'s own slicing expression
        assert not any(r["row_id"] in report["row_ids"] for r in fresh)


def test_per_run_heldout_is_not_the_reserved_slice():
    """Documentation test: `local_pipeline`'s TWIN_STYLE_HELDOUT_N tail slice of a per-run
    RANDOM SAMPLE is a within-run generalization probe, not a never-trained slice -- it is a
    DIFFERENT mechanism from the reservation this module performs, and must not be deleted as
    redundant with it. Reserving 16 of 40 rows here leaves the remaining 24 fully trainable,
    including by a per-run heldout tail drawn from a random sample of them.
    """
    store = _FakeStore(style_rows=_style_rows(40))
    report = tvn.reserve_voice_heldout(store, "dev", h=16)
    assert report["state"] == "RESERVED"

    cursor = store.kv[tvn.STYLE_CURSOR_KEY]
    all_style = store.list_style_rows("dev")
    trainable = all_style[cursor:]
    assert len(trainable) == 24
    assert not any(r["row_id"] in report["row_ids"] for r in trainable)

    # A per-run random sample + tail heldout drawn from `trainable` can include ANY of these
    # 24 rows across runs -- none of them is permanently reserved the way the voice slice is.
    import random
    sample = random.Random(1).sample(trainable, 8)
    per_run_heldout = sample[-4:]
    assert all(r["row_id"] not in report["row_ids"] for r in per_run_heldout)


def test_reserve_refuses_when_not_enough_rows_and_writes_nothing():
    store = _FakeStore(style_rows=_style_rows(20))
    kv_before = dict(store.get_kv("dev"))

    report = tvn.reserve_voice_heldout(store, "dev", h=16)

    assert report["state"] == "REFUSED"
    assert "available - cursor >= h * 2" in report["reason"]
    kv_after = store.get_kv("dev")
    assert tvn.VOICE_HELDOUT_N_KEY not in kv_after
    assert tvn.VOICE_HELDOUT_IDS_KEY not in kv_after
    assert tvn.VOICE_HELDOUT_SHA_KEY not in kv_after
    assert kv_after.get(tvn.STYLE_CURSOR_KEY, 0) == kv_before.get(tvn.STYLE_CURSOR_KEY, 0)
    assert store.set_kv_calls == 0


def test_reserve_performs_exactly_one_set_kv_call():
    store = _FakeStore(style_rows=_style_rows(40))
    tvn.reserve_voice_heldout(store, "dev", h=16)
    assert store.set_kv_calls == 1


def test_load_voice_heldout_returns_rows_in_recorded_order_even_if_store_order_differs():
    rows = _style_rows(40)
    store = _FakeStore(style_rows=rows)
    report = tvn.reserve_voice_heldout(store, "dev", h=16)
    assert report["state"] == "RESERVED"

    # Shuffle the underlying store's row order after reservation.
    shuffled = list(reversed(rows))
    store._style_rows = shuffled

    loaded_rows, load_report = tvn.load_voice_heldout(store, "dev")
    assert load_report["state"] == "LOADED"
    assert load_report["sha256_matches"] is True
    assert [r["row_id"] for r in loaded_rows] == report["row_ids"]


def test_load_voice_heldout_detects_drift_when_text_is_mutated():
    store = _FakeStore(style_rows=_style_rows(40))
    report = tvn.reserve_voice_heldout(store, "dev", h=16)
    assert report["state"] == "RESERVED"

    # Mutate one reserved row's text in place.
    for row in store._style_rows:
        if row["row_id"] == report["row_ids"][0]:
            row["text"] = "a completely different sentence"
            break

    _, load_report = tvn.load_voice_heldout(store, "dev")
    assert load_report["state"] == "DRIFTED"
    assert load_report["sha256_matches"] is False


def test_load_voice_heldout_on_unreserved_dev_returns_empty_and_unreserved():
    store = _FakeStore(style_rows=_style_rows(10))
    rows, report = tvn.load_voice_heldout(store, "dev")
    assert rows == []
    assert report["state"] == "UNRESERVED"


def test_dumps_matches_the_house_serializer_convention():
    import json
    assert tvn._dumps({"a": 1}) == json.dumps({"a": 1}, indent=2, ensure_ascii=False) + "\n"


# --- Task 2: the scorer, the floor, and the two-comparison verdict --------------------------

class _FakeLoss:
    def __init__(self, value):
        self._value = value

    def __float__(self):
        return float(self._value)


class _FakeOutput:
    def __init__(self, loss):
        self.loss = loss


class _FakeModel:
    """`__call__(input_ids=..., labels=...)` returns an object with a scripted `.loss`, keyed by
    call order. Never imports torch."""

    def __init__(self, losses, training=True):
        self._losses = list(losses)
        self._i = 0
        self.training = training

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def __call__(self, input_ids=None, labels=None):
        loss_value = self._losses[self._i]
        self._i += 1
        return _FakeOutput(_FakeLoss(loss_value))


class _FakeIds:
    def __init__(self, n_tokens):
        self.shape = (1, n_tokens)

    def to(self, device):
        return self


class _FakeTokOutput:
    def __init__(self, n_tokens):
        self.input_ids = _FakeIds(n_tokens)


class _FakeTokenizer:
    """`__call__(text, return_tensors=...)` returns a fixed token count per call, scripted by
    text. Never imports torch."""

    def __init__(self, token_counts):
        self._token_counts = dict(token_counts)

    def __call__(self, text, return_tensors=None):
        return _FakeTokOutput(self._token_counts[text])


def test_voice_nll_token_weighted_mean_over_three_equal_length_rows():
    rows = [
        {"row_id": "a", "text": "aaa"},
        {"row_id": "b", "text": "bbb"},
        {"row_id": "c", "text": "ccc"},
    ]
    model = _FakeModel(losses=[1.0, 2.0, 3.0])
    tok = _FakeTokenizer(token_counts={"aaa": 9, "bbb": 9, "ccc": 9})

    result = tvn.voice_nll(model, tok, rows, device="cpu")

    assert result["mean_nll"] == 2.0
    assert result["total_target_tokens"] == 24
    assert result["n_rows"] == 3
    assert result["n_skipped"] == 0
    assert len(result["per_row"]) == 3
    for entry in result["per_row"]:
        assert set(entry.keys()) == {"row_id", "nll", "n_target_tokens"}
        assert "text" not in entry


def test_voice_nll_token_weighting_is_real_not_a_plain_mean():
    rows = [{"row_id": "a", "text": "short"}, {"row_id": "b", "text": "long"}]
    model = _FakeModel(losses=[1.0, 3.0])
    tok = _FakeTokenizer(token_counts={"short": 3, "long": 11})

    result = tvn.voice_nll(model, tok, rows, device="cpu")

    expected = (1.0 * 2 + 3.0 * 10) / 12
    assert result["mean_nll"] == pytest.approx(expected)
    assert result["mean_nll"] != 2.0


def test_voice_nll_skips_a_one_token_row_and_still_scores_the_rest():
    rows = [{"row_id": "a", "text": "x"}, {"row_id": "b", "text": "normal"}]
    model = _FakeModel(losses=[5.0])  # only ONE scoreable row -> ONE model call
    tok = _FakeTokenizer(token_counts={"x": 1, "normal": 10})

    result = tvn.voice_nll(model, tok, rows, device="cpu")

    assert result["n_skipped"] == 1
    assert result["n_rows"] == 1
    assert result["mean_nll"] == 5.0


def test_voice_nll_halts_with_exit_58_when_every_row_is_unscoreable():
    rows = [{"row_id": "a", "text": ""}, {"row_id": "b", "text": "x"}]
    model = _FakeModel(losses=[])
    tok = _FakeTokenizer(token_counts={"x": 1})

    with pytest.raises(SystemExit) as excinfo:
        tvn.voice_nll(model, tok, rows, device="cpu")
    assert excinfo.value.code == tvn.EXIT_VOICE_INSTRUMENT
    assert tvn.EXIT_VOICE_INSTRUMENT == 58


@pytest.mark.parametrize("starting_training", [True, False])
def test_voice_nll_restores_the_models_starting_training_mode(starting_training):
    rows = [{"row_id": "a", "text": "aaa"}]
    model = _FakeModel(losses=[1.0], training=starting_training)
    tok = _FakeTokenizer(token_counts={"aaa": 9})

    tvn.voice_nll(model, tok, rows, device="cpu")

    assert model.training is starting_training


def test_repeat_spread_floor_measured_three_repeats():
    floor = tvn.repeat_spread_floor([0.90, 0.95, 1.00])
    assert floor["n_repeats"] == 3
    assert floor["mean"] == pytest.approx(0.95)
    assert floor["sd"] == pytest.approx(0.05)
    assert floor["tolerance"] == pytest.approx(0.10)
    assert floor["state"] == "MEASURED"


def test_repeat_spread_floor_unknown_below_min_repeats():
    floor = tvn.repeat_spread_floor([0.90, 0.95])
    assert floor["state"] == "UNKNOWN"
    assert floor["tolerance"] is None
    assert "MIN_VOICE_REPEATS" in floor["reason"]


def test_repeat_spread_floor_unknown_on_empty_list():
    floor = tvn.repeat_spread_floor([])
    assert floor["state"] == "UNKNOWN"
    assert floor["tolerance"] is None


def test_repeat_spread_floor_degenerate_on_zero_spread():
    floor = tvn.repeat_spread_floor([0.9, 0.9, 0.9])
    assert floor["state"] == "DEGENERATE"
    assert floor["sd"] == 0.0
    assert floor["tolerance"] is None


def _loaded_heldout_report():
    return {"state": "LOADED", "dev_id": "dev", "total_target_tokens": 1234}


def _measured_floor(tolerance=0.10):
    return {"n_repeats": 3, "mean": 0.95, "sd": tolerance / 2, "sem": None,
            "tolerance": tolerance, "rule": "x", "state": "MEASURED", "reason": None}


def test_voice_leg_passes_both_comparisons():
    result = tvn.voice_leg(candidate=0.90, incumbent=0.95, stock=1.40,
                           floor=_measured_floor(0.10), heldout_report=_loaded_heldout_report())
    assert result["state"] == "PASS"
    assert result["vs_incumbent"]["passed"] is True
    assert result["vs_stock"]["passed"] is True
    assert result["failing_comparisons"] == []


def test_voice_leg_fails_vs_incumbent_lost_voice():
    result = tvn.voice_leg(candidate=1.10, incumbent=0.95, stock=1.40,
                           floor=_measured_floor(0.10), heldout_report=_loaded_heldout_report())
    assert result["state"] == "FAIL"
    assert result["failing_comparisons"] == ["vs_incumbent"]


def test_voice_leg_fails_vs_stock_the_silent_slide_case():
    """The case an incumbent-only check would have passed: candidate barely beats incumbent but
    has slid almost all the way back to stock."""
    result = tvn.voice_leg(candidate=1.35, incumbent=1.36, stock=1.40,
                           floor=_measured_floor(0.10), heldout_report=_loaded_heldout_report())
    assert result["vs_incumbent"]["passed"] is True
    assert result["state"] == "FAIL"
    assert result["failing_comparisons"] == ["vs_stock"]


@pytest.mark.parametrize("candidate,incumbent,stock", [
    (None, 0.95, 1.40), (0.90, None, 1.40), (0.90, 0.95, None),
])
def test_voice_leg_unknown_when_any_score_missing(candidate, incumbent, stock):
    result = tvn.voice_leg(candidate=candidate, incumbent=incumbent, stock=stock,
                           floor=_measured_floor(0.10), heldout_report=_loaded_heldout_report())
    assert result["state"] == "UNKNOWN"


def test_voice_leg_unknown_when_floor_not_measured():
    result = tvn.voice_leg(candidate=0.90, incumbent=0.95, stock=1.40,
                           floor={"state": "UNKNOWN", "tolerance": None},
                           heldout_report=_loaded_heldout_report())
    assert result["state"] == "UNKNOWN"


def test_voice_leg_unknown_when_heldout_not_loaded():
    result = tvn.voice_leg(candidate=0.90, incumbent=0.95, stock=1.40,
                           floor=_measured_floor(0.10),
                           heldout_report={"state": "UNRESERVED"})
    assert result["state"] == "UNKNOWN"


def test_voice_leg_tolerance_is_never_a_hardcoded_literal():
    """The SAME scores under two different floor tolerances must produce different verdicts --
    proof that `voice_leg` reads `floor['tolerance']` rather than a baked-in constant. Stock is
    set far away so only the incumbent comparison is in play: tight (0.10) fails it, loose
    (0.40) passes it."""
    tight = tvn.voice_leg(candidate=1.20, incumbent=0.95, stock=2.0,
                          floor=_measured_floor(0.10), heldout_report=_loaded_heldout_report())
    loose = tvn.voice_leg(candidate=1.20, incumbent=0.95, stock=2.0,
                          floor=_measured_floor(0.40), heldout_report=_loaded_heldout_report())
    assert tight["state"] != loose["state"]
    assert tight["vs_incumbent"]["passed"] is False
    assert loose["vs_incumbent"]["passed"] is True


def test_voice_leg_state_is_one_of_three():
    cases = [
        tvn.voice_leg(0.90, 0.95, 1.40, _measured_floor(0.10), _loaded_heldout_report()),
        tvn.voice_leg(1.10, 0.95, 1.40, _measured_floor(0.10), _loaded_heldout_report()),
        tvn.voice_leg(1.35, 1.36, 1.40, _measured_floor(0.10), _loaded_heldout_report()),
        tvn.voice_leg(None, 0.95, 1.40, _measured_floor(0.10), _loaded_heldout_report()),
        tvn.voice_leg(0.90, 0.95, 1.40, {"state": "UNKNOWN", "tolerance": None},
                      _loaded_heldout_report()),
        tvn.voice_leg(0.90, 0.95, 1.40, _measured_floor(0.10), {"state": "UNRESERVED"}),
    ]
    for result in cases:
        assert result["state"] in {"PASS", "FAIL", "UNKNOWN"}
        assert result["state"] is not True and result["state"] is not False


def test_import_teacher_voice_nll_never_imports_torch_at_module_level():
    import subprocess
    code = (
        "import sys; "
        "sys.path.insert(0, %r); "
        "import teacher_voice_nll; "
        "assert 'torch' not in sys.modules, 'torch imported at module level'; "
        "print('OK')" % str(TRAINING_DIR)
    )
    env = {"PYTHONPATH": str(TRAINING_DIR)}
    import os
    full_env = dict(os.environ)
    full_env.update(env)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=full_env,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
