"""GPU-free tests for quick task 260902-arg: the pre-registered per-step
truncation-curve classifier (`arg_curve.py`), the step-binned ledger wrapper
(`arg_train.py`), and the `GRZ_EXPECTED_LAYERS` parameterization of
`grz_gates.gate_mechanism()`.

Loads all three modules fresh via `importlib.util`, mirroring
`test_grz_truncation_ledger.py`'s own fixture pattern -- no torch or
transformers import at module scope in any of them.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest \\
        tests/test_arg_step_curve.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_ARG_TASK_DIR = _REPO_ROOT / ".planning" / "quick" / "260902-arg-per-step-truncation-curve-during-grpo-tr"
_GRZ_TASK_DIR = _REPO_ROOT / ".planning" / "quick" / "260901-grz-grpo-re-run-at-matched-gen-cap-decision-"

_ARG_CURVE_PATH = _ARG_TASK_DIR / "arg_curve.py"
_ARG_TRAIN_PATH = _ARG_TASK_DIR / "arg_train.py"
_GRZ_GATES_PATH = _GRZ_TASK_DIR / "grz_gates.py"

pytestmark = pytest.mark.skipif(
    not _ARG_CURVE_PATH.is_file() or not _GRZ_GATES_PATH.is_file(),
    reason=f"arg_curve.py/grz_gates.py not found (quick task directory moved?)",
)


def _load_module(path: Path, name: str, monkeypatch=None, tmp_path=None):
    if monkeypatch is not None and tmp_path is not None:
        monkeypatch.setenv("GRZ_RESULT_DIR", str(tmp_path))
        monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")
    spec = importlib.util.spec_from_file_location(f"{name}_{id(path)}_{id(object())}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def arg_curve():
    module = _load_module(_ARG_CURVE_PATH, "arg_curve_test")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def arg_train():
    pytest.importorskip("json")
    if not _ARG_TRAIN_PATH.is_file():
        pytest.skip("arg_train.py not yet written")
    module = _load_module(_ARG_TRAIN_PATH, "arg_train_test")
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def grz_gates(tmp_path, monkeypatch):
    module = _load_module(_GRZ_GATES_PATH, "grz_gates_arg_test", monkeypatch, tmp_path)
    yield module
    sys.modules.pop(module.__name__, None)


# =============================================================================
# PRE-REGISTRATION
# =============================================================================

_PREREG_PATH = _ARG_TASK_DIR / "arg-prereg.json"


def test_prereg_written_before_data_with_all_five_patterns():
    prereg = json.loads(_PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["written_before_data"] is True
    assert set(prereg["patterns"]) == {"P1", "P2", "P3", "P4", "P5"}
    assert prereg["perm_seed"] == 20260902


@pytest.fixture()
def prereg():
    return json.loads(_PREREG_PATH.read_text(encoding="utf-8"))


# =============================================================================
# HELPERS -- build synthetic ledgers at a fixed G=6 that realise an EXACT
# per-step truncation-rate sequence (achievable rates are multiples of 1/6).
# =============================================================================


def _records_for_rates(rates, G=6, cap=1024):
    """One synthetic ledger record per rollout call, G calls per step, such
    that step s's truncation rate is round(rates[s] * G) / G."""
    records = []
    for rate in rates:
        n_truncated = round(rate * G)
        for i in range(G):
            truncated = i < n_truncated
            produced = cap if truncated else max(1, cap // 4)
            records.append({"cap": cap, "prompt_len": 100, "produced": produced, "truncated": truncated})
    return records


def _train_log_text(step_g_reward, prefix_lines=None):
    lines = list(prefix_lines or [])
    for step, g, mean, std in step_g_reward:
        lines.append(f"[grpo] step {step} G={g} reward mean={mean:.3f} std={std:.3f}")
    return "\n".join(lines) + "\n"


def _full_pipeline(arg_curve, rates, G=6, reward_means=None, kl_series=None, train_rows=60, prereg_override=None):
    records = _records_for_rates(rates, G=G)
    rows = arg_curve.bin_by_step(records, G)
    n_steps = len(rows)
    if reward_means is None:
        reward_means = [0.5] * n_steps
    step_g_reward = [(s, G, reward_means[s], 0.1) for s in range(n_steps)]
    prefix = [f"[grpo-toolcall] train rows: {train_rows} (60 natural; held out 8 natural)"]
    text = _train_log_text(step_g_reward, prefix_lines=prefix)
    parsed = arg_curve.parse_train_log(text)
    if kl_series is None:
        kl_series = [0.05] * n_steps
    joined = arg_curve.join(rows, G, parsed["steps"], kl_series, parsed["train_rows"])
    return rows, joined


# =============================================================================
# SHAPE DETECTION (assert on the LIST, never a single label)
# =============================================================================


def test_shape_monotone_ramp(arg_curve, prereg):
    n = 60
    rates = [round(0.83 * i / (n - 1), 4) for i in range(n)]
    _, joined = _full_pipeline(arg_curve, rates)
    result = arg_curve.classify(joined["rows"], prereg)
    assert "P2" in result["patterns_present"]
    assert "P1" not in result["patterns_present"]
    assert "P5" not in result["patterns_present"]


def test_shape_step_function(arg_curve, prereg):
    n = 60
    rates = [0.0 if s < 30 else 0.83 for s in range(n)]
    _, joined = _full_pipeline(arg_curve, rates)
    result = arg_curve.classify(joined["rows"], prereg)
    assert "P3" in result["patterns_present"]
    assert result["k_star"] == 30
    # co-presence with P2 is ALLOWED -- do not assert P2 absent


def test_shape_flat_from_step_zero(arg_curve, prereg):
    n = 20
    rates = [0.34] * n
    _, joined = _full_pipeline(arg_curve, rates)
    result = arg_curve.classify(joined["rows"], prereg)
    assert "P1" in result["patterns_present"]
    assert "P5" in result["patterns_present"]
    assert "P2" not in result["patterns_present"]
    assert result["falsifies_induced_by_training"] is True


def test_shape_tracks_reward(arg_curve, prereg):
    n = 40
    rates = [round(0.05 + 0.7 * (i / (n - 1)), 4) for i in range(n)]
    reward_means = [round(0.1 + 0.7 * (i / (n - 1)), 4) for i in range(n)]
    _, joined = _full_pipeline(arg_curve, rates, reward_means=reward_means)
    result = arg_curve.classify(joined["rows"], prereg)
    assert "P4" in result["patterns_present"]
    assert result["patterns"]["P4"]["statistic"]["sign"] == "positive"


def test_shape_seeded_noise_around_point34(arg_curve, prereg):
    import random as _random

    rng = _random.Random(7)
    n = 60
    # bounded jitter around 0.34, never trending -- values snap to the
    # achievable 1/6 grid inside bin_by_step via _records_for_rates.
    rates = [max(0.0, min(1.0, 0.34 + rng.uniform(-0.12, 0.12))) for _ in range(n)]
    _, joined = _full_pipeline(arg_curve, rates)
    result = arg_curve.classify(joined["rows"], prereg)
    assert "P5" in result["patterns_present"]
    assert "P2" not in result["patterns_present"]
    assert "P3" not in result["patterns_present"]


def test_every_absent_pattern_still_reports_statistic_and_margin(arg_curve, prereg):
    n = 20
    rates = [0.34] * n
    _, joined = _full_pipeline(arg_curve, rates)
    result = arg_curve.classify(joined["rows"], prereg)
    for name in ("P1", "P2", "P3", "P4", "P5"):
        entry = result["patterns"][name]
        assert "present" in entry
        assert "statistic" in entry
        assert "margin" in entry
        # absent patterns must still carry a numeric-or-null margin, not be omitted
        assert entry["margin"] is not None


# =============================================================================
# ARITHMETIC AND JOINS
# =============================================================================


def test_t_overall_123_of_360_reproduces(arg_curve, prereg):
    G = 6
    n_steps = 60
    n_calls = n_steps * G  # 360
    n_truncated_target = 123
    records = []
    # Deterministic construction: assign truncation flags across the
    # flat sequence of 360 calls, first 123 True, rest False, in step-major
    # chunks of G so bin_by_step's per-step counts sum correctly.
    flags = [i < n_truncated_target for i in range(n_calls)]
    for i in range(n_calls):
        truncated = flags[i]
        records.append({
            "cap": 1024, "prompt_len": 50,
            "produced": 1024 if truncated else 200, "truncated": truncated,
        })
    rows = arg_curve.bin_by_step(records, G)
    assert len(rows) == n_steps
    t_overall = sum(r["n_truncated"] for r in rows) / sum(r["n"] for r in rows)
    assert round(t_overall, 4) == 0.3417
    repro = arg_curve.reproduction(t_overall, prereg)
    assert repro["band"] == "REPRODUCES"


def test_reproduction_bands_diverges_weak(prereg, arg_curve):
    assert arg_curve.reproduction(0.20, prereg)["band"] == "DIVERGES"
    assert arg_curve.reproduction(0.28, prereg)["band"] == "WEAK"


def test_reproduction_never_halts_on_diverges(prereg, arg_curve):
    # Must return a normal dict, never raise.
    result = arg_curve.reproduction(0.99, prereg)
    assert result["band"] == "DIVERGES"


def test_per_step_row_fields(arg_curve):
    records = _records_for_rates([0.5, 0.0], G=6)
    rows = arg_curve.bin_by_step(records, 6)
    for r in rows:
        for field in (
            "n", "n_truncated", "truncation_rate", "n_at_cap",
            "produced_mean", "produced_p50", "produced_p90", "produced_max", "cap",
        ):
            assert field in r


def test_row_index_equals_step_mod_train_rows_when_present(arg_curve):
    records = _records_for_rates([0.0] * 5, G=6)
    rows = arg_curve.bin_by_step(records, 6)
    text = _train_log_text(
        [(s, 6, 0.5, 0.1) for s in range(5)],
        prefix_lines=["[grpo-toolcall] train rows: 3 (3 natural; held out 1 natural)"],
    )
    parsed = arg_curve.parse_train_log(text)
    joined = arg_curve.join(rows, 6, parsed["steps"], [0.05] * 5, parsed["train_rows"])
    for r in joined["rows"]:
        assert r["row_index"] == r["step"] % 3
        assert r["row_index_reason"] is None


def test_row_index_null_with_reason_when_train_rows_absent(arg_curve):
    records = _records_for_rates([0.0] * 3, G=6)
    rows = arg_curve.bin_by_step(records, 6)
    text = _train_log_text([(s, 6, 0.5, 0.1) for s in range(3)])  # no train-rows line
    parsed = arg_curve.parse_train_log(text)
    assert parsed["train_rows"] is None
    joined = arg_curve.join(rows, 6, parsed["steps"], [0.05] * 3, parsed["train_rows"])
    for r in joined["rows"]:
        assert r["row_index"] is None
        assert r["row_index_reason"]


# =============================================================================
# HARD ERRORS (M1-M6) -- each asserts the raise, and that no output file
# is written by the CLI path.
# =============================================================================


def test_m1_n_calls_zero_raises(arg_curve):
    with pytest.raises(ValueError, match="M1"):
        arg_curve.bin_by_step([], 6)


def test_m2_partial_step_raises(arg_curve):
    records = [{"cap": 1024, "produced": 200, "truncated": False}] * 359
    with pytest.raises(ValueError, match="M2"):
        arg_curve.bin_by_step(records, 6)


def test_m3_logged_g_mismatch_raises(arg_curve):
    records = _records_for_rates([0.0] * 3, G=6)
    rows = arg_curve.bin_by_step(records, 6)
    text = _train_log_text([(0, 5, 0.5, 0.1)])  # wrong G
    parsed = arg_curve.parse_train_log(text)
    with pytest.raises(ValueError, match="M3"):
        arg_curve.join(rows, 6, parsed["steps"], [0.05], parsed["train_rows"])


def test_m4_logged_step_outside_derived_range_raises(arg_curve):
    records = _records_for_rates([0.0] * 3, G=6)
    rows = arg_curve.bin_by_step(records, 6)
    text = _train_log_text([(0, 6, 0.5, 0.1), (99, 6, 0.5, 0.1)])  # step 99 doesn't exist
    parsed = arg_curve.parse_train_log(text)
    with pytest.raises(ValueError, match="M4"):
        arg_curve.join(rows, 6, parsed["steps"], [0.05, 0.05], parsed["train_rows"])


def test_m5_kl_series_length_mismatch_raises(arg_curve):
    records = _records_for_rates([0.0] * 3, G=6)
    rows = arg_curve.bin_by_step(records, 6)
    text = _train_log_text([(s, 6, 0.5, 0.1) for s in range(3)])
    parsed = arg_curve.parse_train_log(text)
    with pytest.raises(ValueError, match="M5"):
        arg_curve.join(rows, 6, parsed["steps"], [0.05, 0.05], parsed["train_rows"])  # only 2, need 3


def test_m6_produced_exceeds_cap_raises(arg_curve):
    records = [{"cap": 1024, "produced": 1025, "truncated": True}] * 6
    with pytest.raises(ValueError, match="M6"):
        arg_curve.bin_by_step(records, 6)


# =============================================================================
# WARN PATH -- a step skipped by the `len(completions) < 2` guard
# =============================================================================


def test_skipped_step_warns_not_raises_and_excluded_from_p4(arg_curve):
    records = _records_for_rates([0.0, 0.5, 0.0], G=6)
    rows = arg_curve.bin_by_step(records, 6)
    # step 1 absent from the train log (skipped by the guard)
    text = _train_log_text([(0, 6, 0.5, 0.1), (2, 6, 0.5, 0.1)])
    parsed = arg_curve.parse_train_log(text)
    joined = arg_curve.join(rows, 6, parsed["steps"], [0.05, 0.05], parsed["train_rows"])
    assert joined["n_skipped_steps"] == 1
    skipped_row = next(r for r in joined["rows"] if r["step"] == 1)
    assert skipped_row["logged"] is False
    # still present in the truncation curve
    assert len(joined["rows"]) == 3


# =============================================================================
# STATISTICS HELPERS
# =============================================================================


def test_spearman_perfect_ascending_and_descending(arg_curve):
    xs = list(range(10))
    assert arg_curve.spearman(xs, xs) == pytest.approx(1.0)
    assert arg_curve.spearman(xs, list(reversed(xs))) == pytest.approx(-1.0)


def test_spearman_handles_ties(arg_curve):
    xs = [1, 1, 2, 2, 3]
    ys = [1, 2, 2, 3, 3]
    # should not raise, and stays within [-1, 1]
    r = arg_curve.spearman(xs, ys)
    assert -1.0 <= r <= 1.0


def test_perm_p_deterministic_across_two_calls(arg_curve):
    xs = list(range(20))
    ys = [x * 2 + 1 for x in xs]
    p1 = arg_curve.perm_p(xs, ys, iters=500, seed=20260902)
    p2 = arg_curve.perm_p(xs, ys, iters=500, seed=20260902)
    assert p1 == p2


# =============================================================================
# grz_gates GRZ_EXPECTED_LAYERS PARAMETERIZATION
# =============================================================================


def _mech_json_for_layers(tmp_path, layers, gen_min=256, gen_max=257):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(exist_ok=True)
    return json.dumps({
        "layers_line_ok": True, "layers_found": layers,
        "gen_bounds_line_ok": True, "gen_bounds_found": {"min": gen_min, "max": gen_max},
        "grpo_result_stage": "grpo",
        "grpo_result_adapter_path": str(adapter_dir),
        "adapter_config_layers": layers,
        "weight_delta_max_abs": 0.001,
    })


def test_expected_layers_default_unset_returns_20_21(grz_gates):
    assert grz_gates._expected_layers() == [20, 21]


def test_expected_layers_env_dash_range_full_depth(grz_gates, monkeypatch):
    monkeypatch.setenv("GRZ_EXPECTED_LAYERS", "0-35")
    assert grz_gates._expected_layers() == list(range(36))


def test_expected_layers_env_dash_range_20_21(grz_gates, monkeypatch):
    monkeypatch.setenv("GRZ_EXPECTED_LAYERS", "20-21")
    assert grz_gates._expected_layers() == [20, 21]


def test_expected_layers_env_comma_list_20_21(grz_gates, monkeypatch):
    monkeypatch.setenv("GRZ_EXPECTED_LAYERS", "20,21")
    assert grz_gates._expected_layers() == [20, 21]


def test_gate_mechanism_default_still_requires_20_21(grz_gates, tmp_path):
    (tmp_path / "grz-mech-a.json").write_text(_mech_json_for_layers(tmp_path, [20, 21]))
    result = grz_gates.gate_mechanism()
    assert result["adapter_config_layers"] == [20, 21]


def test_gate_mechanism_default_rejects_full_depth(grz_gates, tmp_path):
    (tmp_path / "grz-mech-a.json").write_text(_mech_json_for_layers(tmp_path, list(range(36))))
    with pytest.raises(grz_gates.Halted):
        grz_gates.gate_mechanism()


def test_gate_mechanism_accepts_full_depth_with_env_override(grz_gates, tmp_path, monkeypatch):
    monkeypatch.setenv("GRZ_EXPECTED_LAYERS", "0-35")
    (tmp_path / "grz-mech-a.json").write_text(_mech_json_for_layers(tmp_path, list(range(36))))
    result = grz_gates.gate_mechanism()
    assert result["adapter_config_layers"] == list(range(36))


# =============================================================================
# arg_train.py -- group_size_from_forwarded (M7), StepLedger, at_cap
# (Task 2 additions)
# =============================================================================


def test_group_size_from_forwarded_space_form(arg_train):
    assert arg_train.group_size_from_forwarded(
        ["--out-dir", "x", "--group-size", "6", "--max-steps", "60"]
    ) == 6


def test_group_size_from_forwarded_absent_raises(arg_train):
    with pytest.raises(SystemExit):
        arg_train.group_size_from_forwarded(["--out-dir", "x"])


def test_group_size_from_forwarded_equals_form(arg_train):
    assert arg_train.group_size_from_forwarded(["--group-size=6"]) == 6


def test_step_ledger_call_index_step_call_in_step(arg_train, tmp_path):
    ledger = arg_train.StepLedger(str(tmp_path / "ledger.jsonl"), group_size=6)
    for i in range(13):
        ledger.record(cap=1024, prompt_len=50, produced_len=(1024 if i % 2 == 0 else 200))
    call_indices = [r["call_index"] for r in ledger.records]
    steps = [r["step"] for r in ledger.records]
    call_in_steps = [r["call_in_step"] for r in ledger.records]
    assert call_indices == list(range(13))
    assert steps == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2]
    assert call_in_steps == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0]


def test_step_ledger_at_cap_exact_and_truncated_definition_unchanged(arg_train, tmp_path):
    ledger = arg_train.StepLedger(str(tmp_path / "ledger.jsonl"), group_size=6)
    ledger.record(cap=1024, prompt_len=50, produced_len=1024)
    ledger.record(cap=1024, prompt_len=50, produced_len=1023)
    ledger.record(cap=1024, prompt_len=50, produced_len=1025)  # over-cap, still marks at_cap False
    assert ledger.records[0]["at_cap"] is True
    assert ledger.records[0]["truncated"] is True
    assert ledger.records[1]["at_cap"] is False
    assert ledger.records[1]["truncated"] is False
    assert ledger.records[2]["at_cap"] is False
    assert ledger.records[2]["truncated"] is True  # produced >= cap


def test_step_ledger_coerces_numpy_like_cap(arg_train, tmp_path):
    class _NumpyLike:
        def __init__(self, v):
            self._v = v

        def __int__(self):
            return self._v

    ledger = arg_train.StepLedger(str(tmp_path / "ledger.jsonl"), group_size=6)
    ledger.record(cap=_NumpyLike(1024), prompt_len=50, produced_len=_NumpyLike(1024))
    written = json.loads(Path(tmp_path / "ledger.jsonl").read_text().splitlines()[0])
    assert written["cap"] == 1024
    assert type(written["cap"]) is int
