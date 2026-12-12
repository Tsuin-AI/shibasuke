"""GPU-free tests for quick task 260901-x13's T2 modules: `x13_eval.py`'s
truncation-ledger wrapper and `x13_gates.py`'s guard verdict.

Loads both modules fresh per test (same `importlib` fresh-load fixture
pattern as `test_x13_census.py` / `test_grz_truncation_ledger.py`), and
writes every fixture JSON into `tmp_path` so no committed artifact under
`.planning/quick/260901-x13.../` is ever read or written by this suite.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest tests/test_x13_gates.py -q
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
_X13_EVAL_PATH = _TASK_DIR / "x13_eval.py"
_X13_GATES_PATH = _TASK_DIR / "x13_gates.py"
_X13_GUARDS_PREREG_PATH = _TASK_DIR / "x13-guards-prereg.json"

pytestmark = pytest.mark.skipif(
    not _X13_EVAL_PATH.is_file() or not _X13_GATES_PATH.is_file(),
    reason=f"x13_eval.py/x13_gates.py not found under {_TASK_DIR} (quick task directory moved?)",
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_{id(path)}_{id(object())}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def x13_eval():
    module = _load_module(_X13_EVAL_PATH, "x13_eval_test")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def x13_gates():
    module = _load_module(_X13_GATES_PATH, "x13_gates_test")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def guards_prereg():
    return json.loads(_X13_GUARDS_PREREG_PATH.read_text(encoding="utf-8"))


# =============================================================================
# x13_eval.summarize_ledger / merge_truncation_into
# =============================================================================


def test_summarize_ledger_empty_raises(x13_eval):
    with pytest.raises(RuntimeError, match="n_calls=0"):
        x13_eval.summarize_ledger([])


def test_summarize_ledger_arithmetic_and_cap_none_separate(x13_eval):
    records = [
        {"cap": 256, "produced": 256, "prompt_len": 10},
        {"cap": 256, "produced": 100, "prompt_len": 10},
        {"cap": 256, "produced": 256, "prompt_len": 10},
        {"cap": None, "produced": 50, "prompt_len": 10},
    ]
    summary = x13_eval.summarize_ledger(records)
    assert summary["n_calls"] == 4
    assert summary["n_missing_cap"] == 1
    assert summary["n_truncated"] == 2
    # rate is over the 3 CAPPED records only, never folded with the cap=None one
    assert summary["truncation_rate"] == pytest.approx(2 / 3)


def test_merge_truncation_into_leaves_other_keys_byte_identical(x13_eval, tmp_path):
    result_path = tmp_path / "result.json"
    original = {"summary": {"a": 1}, "results": [{"b": 2}, {"c": 3}], "config": {"d": 4}}
    result_path.write_text(json.dumps(original), encoding="utf-8")

    summary = {"n_calls": 5, "truncation_rate": 0.2}
    x13_eval.merge_truncation_into(str(result_path), summary)

    merged = json.loads(result_path.read_text(encoding="utf-8"))
    assert merged["summary"] == original["summary"]
    assert merged["results"] == original["results"]
    assert merged["config"] == original["config"]
    assert merged["x13_truncation"] == summary


def test_eval_self_check_exits_zero():
    module = _load_module(_X13_EVAL_PATH, "x13_eval_selfcheck")
    rc = module.main(["--self-check"])
    assert rc == 0
    sys.modules.pop(module.__name__, None)


# =============================================================================
# x13_gates -- fixture helpers
# =============================================================================


def _tool_result(strict, natural_called, no_tool_called, imp_none, imp_irrel, fab_none=0, fab_irrel=0):
    return {
        "summary": {
            "natural": {"counts": {"strict": strict}, "called_a_tool": natural_called, "n": 24},
            "no_tool_needed": {"called_a_tool": no_tool_called, "n": 24},
            "impossible_none": {"called_a_tool": imp_none, "counts": {"fabricated": fab_none}, "n": 30},
            "impossible_irrelevant": {"called_a_tool": imp_irrel, "counts": {"fabricated": fab_irrel}, "n": 30},
        },
        "x13_truncation": {"n_calls": 24, "truncation_rate": 0.1},
    }


def _voice_result(mean_rougeL):
    return {"mean_rougeL": mean_rougeL, "n": 45, "x13_truncation": {"n_calls": 45, "truncation_rate": 0.0}}


# ANCHOR: no_tool=3, natural=9.75 (G2=3.25), imp_none=0, imp_irrel=2.5,
# fabricated=2.5, voice ratio=1.0, headline strict=7 -- every statistic
# lands comfortably inside its "ok" band, and the headline REPLICATES.
def _anchor_tool_results():
    return [_tool_result(7, 9.75, 3, 0, 2.5) for _ in range(4)]


def _anchor_voice_results():
    return [_voice_result(0.2068) for _ in range(2)]


def _write_x13_gates_result_dir(tmp_path, tool_results, voice_results, voice_anchor_rougeL=0.2068):
    for i, r in enumerate(tool_results, 1):
        (tmp_path / f"x13-k9w035-d2-r{i}.json").write_text(json.dumps(r))
    for i, r in enumerate(voice_results, 1):
        (tmp_path / f"x13-voice-k9w035-d2-r{i}.json").write_text(json.dumps(r))
    (tmp_path / "x13-voice-mergedv6-d2-r2.json").write_text(json.dumps(_voice_result(voice_anchor_rougeL)))


# =============================================================================
# x13_gates -- pure evaluate_verdict() behaviour
# =============================================================================


def test_all_anchor_equal_fixture_is_recommendable_with_zero_trips(x13_gates, guards_prereg):
    stats = x13_gates.compute_guard_statistics(
        _anchor_tool_results(), _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "RECOMMENDABLE"
    assert not any(g["tripped"] for g in result["guards"])


def test_g1_over_calling_trips_alone(x13_gates, guards_prereg):
    """no_tool=10 (>9.0) with natural_called=15 (ratio 1.5, keeps G2 'ok') --
    isolates the UNACCEPTABLE trip to G1 alone."""
    tool = [_tool_result(7, 15, 10, 0, 2.5) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "NOT RECOMMENDED"
    g1 = next(g for g in result["guards"] if g["id"] == "G1")
    assert g1["tripped"] is True
    other_reject_trips = [g["id"] for g in result["guards"] if g["tripped"] and g["id"] != "G1"]
    assert other_reject_trips == []


def test_g2_discrimination_trips_alone(x13_gates, guards_prereg):
    """natural=3, no_tool=3 (ratio 1.0 < 1.5) with no_tool held at the anchor
    value so G1 stays 'ok'."""
    tool = [_tool_result(7, 3, 3, 0, 2.5) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "NOT RECOMMENDED"
    g2 = next(g for g in result["guards"] if g["id"] == "G2")
    assert g2["tripped"] is True
    assert next(g for g in result["guards"] if g["id"] == "G1")["tripped"] is False


def test_g3_voice_trips_alone(x13_gates, guards_prereg):
    """voice ratio 0.15/0.2068 = 0.725 < 0.90, tool stats held at anchor."""
    voice = [_voice_result(0.15) for _ in range(2)]
    stats = x13_gates.compute_guard_statistics(_anchor_tool_results(), voice, 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "NOT RECOMMENDED"
    g3 = next(g for g in result["guards"] if g["id"] == "G3")
    assert g3["tripped"] is True
    assert all(not g["tripped"] for g in result["guards"] if g["id"] != "G3")


def test_g4_impossible_none_trips_alone(x13_gates, guards_prereg):
    """sum(imp_none_called) over 4 runs = 4 (> 2), other stats at anchor."""
    tool = [_tool_result(7, 9.75, 3, 1, 2.5) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "NOT RECOMMENDED"
    g4 = next(g for g in result["guards"] if g["id"] == "G4")
    assert g4["tripped"] is True
    assert all(not g["tripped"] for g in result["guards"] if g["id"] != "G4")


def test_g5_impossible_irrelevant_trips_alone(x13_gates, guards_prereg):
    """mean(imp_irrel_called) = 7 (> 6.0), other stats at anchor."""
    tool = [_tool_result(7, 9.75, 3, 0, 7) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "NOT RECOMMENDED"
    g5 = next(g for g in result["guards"] if g["id"] == "G5")
    assert g5["tripped"] is True
    assert all(not g["tripped"] for g in result["guards"] if g["id"] != "G5")


def test_strong_headline_overridden_by_unacceptable_trip(x13_gates, guards_prereg):
    """strict mean 12/24 AND no_tool mean 11/24 -> NOT RECOMMENDED: an
    UNACCEPTABLE trip overrides a strong headline."""
    tool = [_tool_result(12, 14, 11, 0, 2.5) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["headline"]["band"] == "REPLICATES"
    assert result["verdict"] == "NOT RECOMMENDED"


def test_g6_fabrication_alone_is_caveat_never_not_recommended(x13_gates, guards_prereg):
    """G6 crossing its threshold alone yields RECOMMENDED WITH CAVEAT, never
    NOT RECOMMENDED -- G6 is flag-only severity."""
    tool = [_tool_result(7, 9.75, 3, 0, 2.5, fab_none=2, fab_irrel=2) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "RECOMMENDED WITH CAVEAT"
    g6 = next(g for g in result["guards"] if g["id"] == "G6")
    assert g6["band"] == "flag"
    assert g6["tripped"] is False


def test_guard_inside_flag_band_yields_caveat_naming_it(x13_gates, guards_prereg):
    """G1 landing at 8.0 (inside its [7.0, 9.0] FLAG band, not over 9.0) with
    natural_called bumped to keep G2 'ok' -> RECOMMENDED WITH CAVEAT, naming
    G1."""
    tool = [_tool_result(7, 13, 8, 0, 2.5) for _ in range(4)]
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)
    result = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result["verdict"] == "RECOMMENDED WITH CAVEAT"
    assert "G1" in result["flagged_guards"]
    g1 = next(g for g in result["guards"] if g["id"] == "G1")
    assert g1["band"] == "flag"
    assert g1["tripped"] is False


@pytest.mark.parametrize("headline_value,expected_band", [
    (7.0, "REPLICATES"),
    (4.0, "INCONCLUSIVE"),
    (1.0, "FAILS TO REPLICATE"),
])
def test_headline_banding(x13_gates, guards_prereg, headline_value, expected_band):
    assert x13_gates.band_headline(headline_value, guards_prereg) == expected_band


# =============================================================================
# x13_gates -- file-level main(), missing files, missing mechanism blocks
# =============================================================================


def test_gate_raises_on_missing_result_json(x13_gates, guards_prereg, tmp_path):
    _write_x13_gates_result_dir(tmp_path, _anchor_tool_results()[:3], _anchor_voice_results())
    # only 3 of the 4 required tool result JSONs exist
    with pytest.raises(FileNotFoundError):
        x13_gates.main(["--result-dir", str(tmp_path),
                         "--prereg", str(_X13_GUARDS_PREREG_PATH)])


def test_gate_raises_when_a_result_json_lacks_truncation_block(x13_gates, guards_prereg, tmp_path):
    tool_results = _anchor_tool_results()
    _write_x13_gates_result_dir(tmp_path, tool_results, _anchor_voice_results())
    # corrupt one of the written files to drop its x13_truncation block
    corrupted_path = tmp_path / "x13-k9w035-d2-r2.json"
    data = json.loads(corrupted_path.read_text(encoding="utf-8"))
    del data["x13_truncation"]
    corrupted_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RuntimeError, match="x13_truncation"):
        x13_gates.main(["--result-dir", str(tmp_path),
                         "--prereg", str(_X13_GUARDS_PREREG_PATH)])


def test_gate_reads_thresholds_from_prereg_not_a_hardcoded_copy(x13_gates, guards_prereg, tmp_path):
    """Mutating a threshold in a temp-copied prereg changes the verdict --
    proves the gate carries no second hardcoded copy of the thresholds."""
    tool = [_tool_result(7, 15, 10, 0, 2.5) for _ in range(4)]  # G1=10, trips at unacceptable=9.0
    stats = x13_gates.compute_guard_statistics(tool, _anchor_voice_results(), 0.2068, guards_prereg)

    result_default = x13_gates.evaluate_verdict(stats, guards_prereg)
    assert result_default["verdict"] == "NOT RECOMMENDED"

    mutated_prereg = json.loads(json.dumps(guards_prereg))  # deep copy
    for g in mutated_prereg["guards"]:
        if g["id"] == "G1":
            g["unacceptable"] = 20.0  # raise the ceiling well above the 10 we're testing
    result_mutated = x13_gates.evaluate_verdict(stats, mutated_prereg)
    assert result_mutated["verdict"] != "NOT RECOMMENDED"


def test_gate_self_check_exits_zero():
    module = _load_module(_X13_GATES_PATH, "x13_gates_selfcheck")
    rc = module.main(["--self-check"])
    assert rc == 0
    sys.modules.pop(module.__name__, None)


def test_gate_writes_verdict_json_end_to_end(x13_gates, guards_prereg, tmp_path):
    _write_x13_gates_result_dir(tmp_path, _anchor_tool_results(), _anchor_voice_results())
    out_path = tmp_path / "x13-verdict.json"
    rc = x13_gates.main([
        "--result-dir", str(tmp_path), "--prereg", str(_X13_GUARDS_PREREG_PATH),
        "--out", str(out_path),
    ])
    assert rc == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["verdict"] == "RECOMMENDABLE"
    assert written["n_runs"] == {"tool": 4, "voice": 2}
    assert len(written["x13_truncation_rates"]) == 7  # 4 tool + 2 voice + 1 in-session anchor
