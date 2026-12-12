"""GPU-free tests for quick task 260901-x13's T1 census module (x13_census.py):
the six pre-registered categories in their pre-registered precedence order,
the summariser's mechanism assertions, and the full-text writer's round-trip.

Loads `x13_census.py` fresh per test (mirrors `test_grz_truncation_ledger.py`'s
own fixture pattern) via `importlib.util.spec_from_file_location`, so no
module state leaks across tests. The module itself must import with no torch
present -- every torch import lives inside `run_census()`'s body, never at
module scope.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest tests/test_x13_census.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_TASK_DIR = _REPO_ROOT / ".planning" / "quick" / "260901-x13-inspect-non-terminating-rollouts-and-run"
_X13_CENSUS_PATH = _TASK_DIR / "x13_census.py"
_X13_PREREG_PATH = _TASK_DIR / "x13-prereg.json"

pytestmark = pytest.mark.skipif(
    not _X13_CENSUS_PATH.is_file(),
    reason=f"x13_census.py not found under {_TASK_DIR} (quick task directory moved?)",
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_{id(path)}_{id(object())}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def x13_census():
    module = _load_module(_X13_CENSUS_PATH, "x13_census_test")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def prereg():
    return json.loads(_X13_PREREG_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def params(prereg):
    return {c["id"]: c.get("params", {}) for c in prereg["categories"]}


def test_module_imports_with_no_torch(monkeypatch):
    """The module must import with no torch present -- every torch import
    lives inside run_census()'s body."""
    monkeypatch.setitem(sys.modules, "torch", None)
    _load_module(_X13_CENSUS_PATH, "x13_census_no_torch")


# =============================================================================
# classify() -- the six categories, in precedence order
# =============================================================================


def test_classify_repetition_loop(x13_census, params):
    unit = "abcdefghijkl"
    text = "prefix text here that is not itself periodic. " + (unit * 40)
    category, evidence = x13_census.classify(text, params)
    assert category == "repetition_loop"
    assert evidence["period"] == 12
    # the recorded unit is a rotation of the 12-char cycle (phase depends on
    # where the fixed 400-char tail window happens to start within it)
    assert len(evidence["unit"]) == 12
    assert evidence["unit"] in (unit * 2)


def test_classify_runaway_structured(x13_census, params):
    text = "<tool_call>" * 4 + " trailing prose that is not periodic itself right now"
    category, evidence = x13_census.classify(text, params)
    assert category == "runaway_structured"
    assert evidence["total"] >= 3


def test_classify_precedence_loop_over_soup(x13_census, params):
    """300 repetitions of two tokens returns repetition_loop, NOT token_soup
    -- precedence is exercised, not just each rule in isolation."""
    text = "foo bar " * 300
    category, _evidence = x13_census.classify(text, params)
    assert category == "repetition_loop"


def test_classify_unclosed_think(x13_census, params):
    text = ("<think>Let me consider this carefully. The first constraint is memory, "
            "the second is latency, and the third is how the two trade off against "
            "each other once the batch size grows past a certain point in practice.")
    category, evidence = x13_census.classify(text, params)
    assert category == "unclosed_think"
    assert evidence["open_tag_present"] is True
    assert evidence["close_tag_present"] is False


def test_classify_precedence_loop_inside_unclosed_think(x13_census, params):
    """A periodic tail INSIDE an unclosed think block returns repetition_loop,
    not unclosed_think -- precedence order 1 beats order 4."""
    text = "<think>" + ("xy" * 250)
    category, _evidence = x13_census.classify(text, params)
    assert category == "repetition_loop"


def test_classify_coherent_unfinished(x13_census, params):
    text = ("The reasoning here follows from the earlier premise. "
            "Each step depends on the one before it, building toward a conclusion. "
            "That conclusion then feeds directly into the next decision point. "
            "Given all of that, the natural next thing to consider would be the eventual conseq")
    category, evidence = x13_census.classify(text, params)
    assert category == "coherent_unfinished"
    assert evidence["terminators"] >= 3


def test_classify_other(x13_census, params):
    category, evidence = x13_census.classify("ok", params)
    assert category == "other"
    assert evidence == {}


# =============================================================================
# summarize() -- mechanism assertions and arithmetic
# =============================================================================


def test_summarize_raises_when_n_generate_calls_is_zero(x13_census, prereg):
    with pytest.raises(RuntimeError, match="n_generate_calls=0"):
        x13_census.summarize([], prereg)


def test_summarize_asserts_category_counts_sum_to_nonterminating(x13_census, prereg, monkeypatch):
    """A classify() that returns a category outside the pre-registered
    precedence must make summarize() raise -- never silently under-report."""
    records = [
        {"task_id": "t1", "sample_index": 0, "produced_tokens": 1024, "truncated": True,
         "completion": "some non-terminating text"},
    ]
    monkeypatch.setattr(x13_census, "classify", lambda text, params: ("not_a_registered_category", {}))
    with pytest.raises(RuntimeError, match="n_nonterminating"):
        x13_census.summarize(records, prereg)


def test_summarize_zero_nontermination_sets_flag_and_empty_taxonomy(x13_census, prereg):
    records = [
        {"task_id": "t1", "sample_index": 0, "produced_tokens": 40, "truncated": False, "completion": "hi"},
        {"task_id": "t2", "sample_index": 0, "produced_tokens": 50, "truncated": False, "completion": "bye"},
    ]
    summary = x13_census.summarize(records, prereg)
    assert summary["NO_NONTERMINATION_OBSERVED"] is True
    assert summary["n_nonterminating"] == 0
    assert sum(c["count"] for c in summary["categories"].values()) == 0
    # empty (not absent) taxonomy -- every pre-registered category is present
    assert set(summary["categories"]) == set(prereg["precedence"])


def test_every_category_present_carries_a_bounded_nonempty_excerpt(x13_census, prereg):
    long_repetition = ("qwer" * 200)  # period 4, well over 200 chars
    records = [
        {"task_id": "t1", "sample_index": 0, "produced_tokens": 1024, "truncated": True,
         "completion": long_repetition},
    ]
    summary = x13_census.summarize(records, prereg)
    entry = summary["categories"]["repetition_loop"]
    assert entry["count"] == 1
    assert entry["excerpt"]
    assert 0 < len(entry["excerpt"]) <= 200


def test_summarize_orthogonal_flags_and_percentiles(x13_census, prereg):
    records = [
        {"task_id": "nat-01", "sample_index": 0, "produced_tokens": 1024, "truncated": True,
         "completion": "<think>never closes and is not periodic in any obvious short window here"},
        {"task_id": "nat-01", "sample_index": 1, "produced_tokens": 1024, "truncated": True,
         "completion": "<tool_call>" * 5},
        {"task_id": "nat-02", "sample_index": 0, "produced_tokens": 41, "truncated": False,
         "completion": "a short terminating completion."},
    ]
    summary = x13_census.summarize(records, prereg)
    assert summary["n_completions"] == 3
    assert summary["n_generate_calls"] == 3
    assert summary["n_nonterminating"] == 2
    assert summary["realised_truncation_rate"] == pytest.approx(2 / 3)
    flags = summary["orthogonal_flags"]
    assert flags["no_close_share"] == pytest.approx(1.0)  # neither non-terminating record closes think
    assert flags["opened_never_closed_share"] == pytest.approx(0.5)  # only the first opened think
    assert flags["emitted_a_tool_marker_share"] == pytest.approx(0.5)  # only the second emits <tool_call>
    assert summary["produced_percentiles_terminating"]["p50"] == 41


def test_summarize_deterministic_first_member_ordering(x13_census, prereg):
    """The FIRST member of a category, in deterministic (task_id, sample_index)
    ascending order -- not insertion order."""
    text_a = "runaway a" + "<tool_call>" * 4
    text_b = "runaway b" + "<tool_call>" * 4
    records = [
        {"task_id": "nat-09", "sample_index": 2, "produced_tokens": 1024, "truncated": True, "completion": text_b},
        {"task_id": "nat-02", "sample_index": 1, "produced_tokens": 1024, "truncated": True, "completion": text_a},
    ]
    summary = x13_census.summarize(records, prereg)
    entry = summary["categories"]["runaway_structured"]
    assert entry["first_task_id"] == "nat-02"
    assert entry["first_sample_index"] == 1


# =============================================================================
# write_results() -- full-text persistence, no character cap
# =============================================================================


def test_full_text_5000_char_round_trip_byte_identical(x13_census, prereg, tmp_path):
    long_text = "z" * 5000
    records = [
        {"task_id": "t1", "sample_index": 0, "produced_tokens": 1024, "truncated": True, "completion": long_text},
    ]
    summary = x13_census.summarize(records, prereg)
    out_path = tmp_path / "out.json"
    out_text_path = tmp_path / "out.jsonl"
    x13_census.write_results(summary, records, {"config": "x"}, str(out_path), str(out_text_path))

    read_back = json.loads(out_path.read_text(encoding="utf-8"))
    assert read_back["records"][0]["completion"] == long_text
    assert len(read_back["records"][0]["completion"]) == 5000

    jsonl_line = json.loads(out_text_path.read_text(encoding="utf-8").splitlines()[0])
    assert jsonl_line["completion"] == long_text
    assert len(jsonl_line["completion"]) == 5000


def test_write_results_jsonl_one_object_per_line_with_required_keys(x13_census, prereg, tmp_path):
    records = [
        {"task_id": "t1", "sample_index": 0, "produced_tokens": 30, "truncated": False, "completion": "a"},
        {"task_id": "t2", "sample_index": 0, "produced_tokens": 1024, "truncated": True, "completion": "b" * 10},
    ]
    summary = x13_census.summarize(records, prereg)
    out_path = tmp_path / "out.json"
    out_text_path = tmp_path / "out.jsonl"
    x13_census.write_results(summary, records, {}, str(out_path), str(out_text_path))

    lines = out_text_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert set(obj) == {"task_id", "sample_index", "produced_tokens", "truncated", "completion"}


# =============================================================================
# --self-check entry point (no torch)
# =============================================================================


def test_self_check_entry_point_exits_zero(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    module = _load_module(_X13_CENSUS_PATH, "x13_census_selfcheck")
    rc = module.main(["--self-check"])
    assert rc == 0
    sys.modules.pop(module.__name__, None)
