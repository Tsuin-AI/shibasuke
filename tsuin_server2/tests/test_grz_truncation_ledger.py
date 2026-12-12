"""GPU-free tests for quick task 260901-grz: the pre-registered cap
assertion, the two `LengthSampler` traps, the truncation-ledger arithmetic,
and the d45 both-arms correction pinned from the committed train log.

Loads `grz_gates.py` and `grz_train.py` fresh (mirrors
`test_9jq_gate_stage_order.py`'s own fixture pattern) so neither module's
state leaks across tests, and neither import touches torch or transformers
at module scope -- only inside functions this test suite never calls
(`_install_generate_wrapper`, `gate_mechanism`'s adapter-config reads, etc).

    cd tsuin_server2 && ./.venv310/bin/python -m pytest \\
        tests/test_grz_truncation_ledger.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_TASK_DIR = _REPO_ROOT / ".planning" / "quick" / "260901-grz-grpo-re-run-at-matched-gen-cap-decision-"
_GRZ_GATES_PATH = _TASK_DIR / "grz_gates.py"
_GRZ_TRAIN_PATH = _TASK_DIR / "grz_train.py"
_D45_TRAIN_LOG = (
    _REPO_ROOT / ".planning" / "quick" / "260901-d45-sft-wrapper-warm-start-before-grpo"
    / "d45-t4-train.log"
)

pytestmark = pytest.mark.skipif(
    not _GRZ_GATES_PATH.is_file() or not _GRZ_TRAIN_PATH.is_file(),
    reason=f"grz_gates.py/grz_train.py not found under {_TASK_DIR} (quick task directory moved?)",
)


def _load_module(path: Path, name: str, monkeypatch, tmp_path):
    """Import a module fresh under an isolated result dir, mirroring
    test_9jq_gate_stage_order.py's own fixture: never reuse a cached module
    (each test may patch module-level state) and never write into the real
    quick-task result directory."""
    monkeypatch.setenv("GRZ_RESULT_DIR", str(tmp_path))
    monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")

    spec = importlib.util.spec_from_file_location(f"{name}_{id(tmp_path)}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def grz_gates(tmp_path, monkeypatch):
    module = _load_module(_GRZ_GATES_PATH, "grz_gates_test", monkeypatch, tmp_path)
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture()
def grz_train(tmp_path, monkeypatch):
    module = _load_module(_GRZ_TRAIN_PATH, "grz_train_test", monkeypatch, tmp_path)
    yield module
    sys.modules.pop(module.__name__, None)


# =============================================================================
# CAP ASSERTION (grz_gates.gate_cap_assertion)
# =============================================================================


def _preflight(sampler_values, eval_cap=256, train_gen_min=256, train_gen_max=257):
    return {
        "train_gen_min": train_gen_min,
        "train_gen_max": train_gen_max,
        "sampler_values": sampler_values,
        "sampler_values_min": (min(sampler_values) if sampler_values else None),
        "sampler_values_max": (max(sampler_values) if sampler_values else None),
        "eval_max_new_tokens": eval_cap,
    }


def test_cap_assertion_passes_at_matched_256(grz_gates):
    """sampler_values_min=256 == eval_max_new_tokens=256 -- the matched-cap
    condition this task exists to reach."""
    result = grz_gates.gate_cap_assertion(_preflight([256], eval_cap=256))
    assert result["sampler_values_min"] == 256
    assert result["eval_max_new_tokens"] == 256


def test_cap_assertion_fails_on_d45s_real_condition(grz_gates):
    """sampler_values_min=95, the value <behavior> names ("d45's real
    condition") -- must HARD FAIL against a 256-token eval budget. (d45's
    T4 itself drew from LengthSampler(32, 96) = [32, 95], whose MINIMUM is
    32; 95 is that range's own maximum, used here as the fixture value per
    the plan's own <behavior> wording -- either value is far below 256 and
    fails identically.)"""
    with pytest.raises(grz_gates.Halted) as exc_info:
        grz_gates.gate_cap_assertion(_preflight(list(range(95, 256)), eval_cap=256))
    assert exc_info.value.stage == "cap_assertion"
    assert "95" in exc_info.value.reason


def test_cap_assertion_fails_on_empty_sampler_value_list(grz_gates):
    """gmin == gmax (e.g. both set to 256 with no +1) yields an EMPTY
    LengthSampler value list -- must HARD FAIL before any GPU time, not
    silently proceed to a first-call crash."""
    with pytest.raises(grz_gates.Halted) as exc_info:
        grz_gates.gate_cap_assertion(_preflight([], eval_cap=256, train_gen_min=256, train_gen_max=256))
    assert exc_info.value.stage == "cap_assertion"
    assert "EMPTY" in exc_info.value.reason


def test_cap_assertion_never_reads_a_later_stage_file(grz_gates, tmp_path):
    """`--arm a --stop-after cap_assertion` must succeed reading ONLY
    grz-preflight-a.json -- no train log, result JSON, adapter directory or
    eval JSON exists yet at this checkpoint (the bug class that has hit
    ora/9jq/d45)."""
    preflight = _preflight([256], eval_cap=256)
    preflight.update({
        "source_sha256": {"grz_gates.py": "a" * 64},
        "free_disk_gb": 17,
        "base_dir": "/home/x/out/d45/base-d45-sft",
    })
    (tmp_path / "grz-preflight-a.json").write_text(__import__("json").dumps(preflight))
    rc = grz_gates.main(["--arm", "a", "--stop-after", "cap_assertion"])
    assert rc == 0
    # No other grz-*.json should have been read/required -- the only file
    # this invocation may touch besides the preflight is its own verdict
    # output.
    written = {p.name for p in tmp_path.glob("grz-*.json")}
    assert written == {"grz-preflight-a.json", "grz-a-verdict.json"}


def test_arm_b_stop_after_anchors_never_reads_halves_files(grz_gates, tmp_path, monkeypatch):
    """`--arm b --stop-after anchors` must succeed without ever reading the
    8 half-window eval JSONs (grz-keep-*-ada-r*.json) -- those do not exist
    until the interleaved eval phase completes further into the box script."""
    import json as _json

    (tmp_path / "grz-preflight-b.json").write_text(_json.dumps({
        "source_sha256": {"x": "a" * 64},
        "free_disk_gb": 20,
        "v6_path": "/tmp/adapters/v6",
        "v6_adapter_sha256": "b" * 64,
    }))
    for name, called in (
        ("grz-anchor-zeroed-ada-r1.json", 22),
        ("grz-anchor-zeroed-ada-r2.json", 21),
    ):
        (tmp_path / name).write_text(_json.dumps({
            "summary": {"natural": {"called_a_tool": called}},
            "config": {"lesion_touched": 252},
        }))
    for name, called in (
        ("grz-anchor-v6-ada-r1.json", 12),
        ("grz-anchor-v6-ada-r2.json", 11),
    ):
        (tmp_path / name).write_text(_json.dumps({
            "summary": {"natural": {"called_a_tool": called}},
            "config": {"lesion_touched": None},
        }))

    def _halves_must_not_be_called(*_a, **_k):
        raise AssertionError(
            "gate_halves() was called during --stop-after anchors -- the 8 half-window eval "
            "JSONs do not exist yet at this checkpoint."
        )

    monkeypatch.setattr(grz_gates, "gate_halves", _halves_must_not_be_called)
    rc = grz_gates.main(["--arm", "b", "--stop-after", "anchors"])
    assert rc == 0


# =============================================================================
# GRZ_MATCHED_TAG / GRZ_EXPECTED_GEN_MIN/MAX PARAMETERIZATION (quick task
# 260901-qo3 -- both hardcoded-256 sites in grz_gates.py made env-overridable;
# defaults preserve the committed 260901-grz replay byte-for-byte)
# =============================================================================


def _write_trunc_ledger(tmp_path, name, n_calls, truncation_rate):
    (tmp_path / name).write_text(json.dumps({
        "n_calls": n_calls,
        "truncation_rate": truncation_rate,
    }))


def _mech_json(tmp_path, adapter_dir, gen_min, gen_max):
    return json.dumps({
        "layers_line_ok": True, "layers_found": [20, 21],
        "gen_bounds_line_ok": True, "gen_bounds_found": {"min": gen_min, "max": gen_max},
        "grpo_result_stage": "grpo",
        "grpo_result_adapter_path": str(adapter_dir),
        "adapter_config_layers": [20, 21],
        "weight_delta_max_abs": 0.001,
    })


def test_gate_truncation_default_tag_reads_grz_trunc_256(grz_gates, tmp_path):
    """No env override -- `gate_truncation()` must load grz-trunc-96ctl.json
    and grz-trunc-256.json exactly as the committed 260901-grz task did."""
    _write_trunc_ledger(tmp_path, "grz-trunc-96ctl.json", 40, 0.75)
    _write_trunc_ledger(tmp_path, "grz-trunc-256.json", 360, 0.408)
    result = grz_gates.gate_truncation()
    assert result["matched"]["n_calls"] == 360
    assert result["matched_rate"] == pytest.approx(0.408)


def test_gate_truncation_with_matched_tag_1024_reads_grz_trunc_1024(grz_gates, tmp_path, monkeypatch):
    """GRZ_MATCHED_TAG=1024 -- must load grz-trunc-1024.json, NOT
    grz-trunc-256.json, and must not be fooled by a 256 ledger present
    alongside it (a decoy that would prove the tag was ignored)."""
    _write_trunc_ledger(tmp_path, "grz-trunc-96ctl.json", 40, 0.75)
    _write_trunc_ledger(tmp_path, "grz-trunc-256.json", 360, 0.999)  # decoy -- must not be read
    _write_trunc_ledger(tmp_path, "grz-trunc-1024.json", 360, 0.02)
    monkeypatch.setenv("GRZ_MATCHED_TAG", "1024")
    result = grz_gates.gate_truncation()
    assert result["matched"]["n_calls"] == 360
    assert result["matched_rate"] == pytest.approx(0.02)


def test_gate_truncation_matched_ledger_n_calls_zero_halts_under_any_tag(grz_gates, tmp_path, monkeypatch):
    _write_trunc_ledger(tmp_path, "grz-trunc-96ctl.json", 40, 0.75)
    _write_trunc_ledger(tmp_path, "grz-trunc-1024.json", 0, None)
    monkeypatch.setenv("GRZ_MATCHED_TAG", "1024")
    with pytest.raises(grz_gates.Halted) as exc_info:
        grz_gates.gate_truncation()
    assert exc_info.value.stage == "truncation"
    assert "n_calls=0" in exc_info.value.reason


def test_gate_truncation_thresholds_unchanged_under_1024_tag(grz_gates, tmp_path, monkeypatch):
    """Control >= 0.30 and matched <= 0.10 stay byte-identical regardless of
    tag -- a missed expectation is still REPORTED (not suppressed, not a
    halt)."""
    _write_trunc_ledger(tmp_path, "grz-trunc-96ctl.json", 40, 0.10)   # below 0.30 -- not held
    _write_trunc_ledger(tmp_path, "grz-trunc-1024.json", 360, 0.15)  # above 0.10 -- not held
    monkeypatch.setenv("GRZ_MATCHED_TAG", "1024")
    result = grz_gates.gate_truncation()
    assert result["control_expectation_held"] is False
    assert result["matched_expectation_held"] is False


def test_gate_mechanism_default_requires_256_257(grz_gates, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (tmp_path / "grz-mech-a.json").write_text(_mech_json(tmp_path, adapter_dir, 256, 257))
    result = grz_gates.gate_mechanism()
    assert result["gen_bounds_found"] == {"min": 256, "max": 257}


def test_gate_mechanism_rejects_1024_under_default_env(grz_gates, tmp_path):
    """The blocking-correction case: an unmodified `gate_mechanism()` must
    reject a 1024 train log under the committed 256/257 default."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (tmp_path / "grz-mech-a.json").write_text(_mech_json(tmp_path, adapter_dir, 1024, 1025))
    with pytest.raises(grz_gates.Halted) as exc_info:
        grz_gates.gate_mechanism()
    assert "expected min=256 max=257" in exc_info.value.reason


def test_gate_mechanism_accepts_1024_with_env_override(grz_gates, tmp_path, monkeypatch):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (tmp_path / "grz-mech-a.json").write_text(_mech_json(tmp_path, adapter_dir, 1024, 1025))
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MIN", "1024")
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MAX", "1025")
    result = grz_gates.gate_mechanism()
    assert result["gen_bounds_found"] == {"min": 1024, "max": 1025}


def test_gate_mechanism_still_rejects_mismatch_under_1024_env(grz_gates, tmp_path, monkeypatch):
    """With GRZ_EXPECTED_GEN_MIN/MAX=1024/1025, a train log that actually
    printed 256/257 (e.g. a launcher regression) must still HARD FAIL."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (tmp_path / "grz-mech-a.json").write_text(_mech_json(tmp_path, adapter_dir, 256, 257))
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MIN", "1024")
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MAX", "1025")
    with pytest.raises(grz_gates.Halted) as exc_info:
        grz_gates.gate_mechanism()
    assert "expected min=1024 max=1025" in exc_info.value.reason


def test_readers_resolve_env_at_call_time_not_import_time(grz_gates, monkeypatch):
    """Both `_matched_tag()` and `_expected_gen_bounds()` must read the
    environment at CALL time -- a test (or a re-run) can set the env AFTER
    the module is already imported and still see the new value."""
    assert grz_gates._matched_tag() == "256"
    assert grz_gates._expected_gen_bounds() == (256, 257)
    monkeypatch.setenv("GRZ_MATCHED_TAG", "1024")
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MIN", "1024")
    monkeypatch.setenv("GRZ_EXPECTED_GEN_MAX", "1025")
    assert grz_gates._matched_tag() == "1024"
    assert grz_gates._expected_gen_bounds() == (1024, 1025)


# =============================================================================
# LengthSampler TRAPS (grz_train.sampler_value_list)
# =============================================================================


def test_sampler_value_list_upper_bound_is_exclusive(grz_train):
    """256 is NOT reachable from (256, 256) -- and IS reachable from
    (256, 257), which is exactly why the box script sets
    TWIN_PPO_GEN_MAX_LENGTH=257, not 256."""
    assert grz_train.sampler_value_list(256, 257) == [256]
    assert 256 not in grz_train.sampler_value_list(200, 256)


def test_sampler_value_list_gmin_equals_gmax_is_empty(grz_train):
    """`local_pipeline._gen_length_bounds`'s inversion guard clamps gmax UP
    to gmin only when gmax < gmin -- it does NOT guard equality. So a naive
    min=max=256 configuration (forgetting the +1) yields an EMPTY value
    list, exactly the crash this task's preflight must catch before any GPU
    time."""
    assert grz_train.sampler_value_list(256, 256) == []


def test_sampler_value_list_matches_d45s_actual_32_96_condition(grz_train):
    """d45's T4 never set TWIN_PPO_GEN_MIN/MAX_LENGTH, so LengthSampler(32,
    96) drew UNIFORMLY from [32, 95] -- the mean rollout budget was ~64
    tokens, not 96, per <sizing_argument>."""
    values = grz_train.sampler_value_list(32, 96)
    assert values == list(range(32, 96))
    assert min(values) == 32
    assert max(values) == 95
    assert 96 not in values


# =============================================================================
# TruncationLedger.record -- numpy.int64 coercion (found live on tsuin-s2,
# T-grz-02's first launch: TRL 0.11.4's LengthSampler.__call__ returns
# `np.random.choice(self.values)`, a numpy.int64, and json.dumps has no
# default() installed -- every rollout crashed this line before the fix)
# =============================================================================


def test_ledger_record_coerces_numpy_int64_to_native_int(grz_train, tmp_path):
    numpy = pytest.importorskip("numpy")

    ledger = grz_train.TruncationLedger(str(tmp_path / "ledger.jsonl"))
    cap = numpy.int64(256)
    produced = numpy.int64(256)
    ledger.record(cap, numpy.int64(120), produced)

    assert ledger.records[0]["cap"] == 256
    assert type(ledger.records[0]["cap"]) is int
    assert type(ledger.records[0]["produced"]) is int
    # the write itself must not raise -- this is the exact call that crashed
    # with "Object of type int64 is not JSON serializable" before the fix
    written = json.loads(Path(tmp_path / "ledger.jsonl").read_text().splitlines()[0])
    assert written["cap"] == 256


# =============================================================================
# TRUNCATION LEDGER ARITHMETIC (grz_train.summarize_ledger)
# =============================================================================


def test_summarize_ledger_truncation_rate_arithmetic(grz_train):
    records = [
        {"cap": 256, "produced": 256, "prompt_len": 100, "truncated": True},
        {"cap": 256, "produced": 200, "prompt_len": 100, "truncated": False},
        {"cap": 256, "produced": 256, "prompt_len": 100, "truncated": True},
        {"cap": 256, "produced": 100, "prompt_len": 100, "truncated": False},
    ]
    summary = grz_train.summarize_ledger(records)
    assert summary["n_calls"] == 4
    assert summary["n_missing_cap"] == 0
    assert summary["n_truncated"] == 2
    assert summary["truncation_rate"] == pytest.approx(0.5)
    assert summary["cap_min"] == 256
    assert summary["cap_max"] == 256


def test_summarize_ledger_cap_none_counted_separately_never_folded_into_rate(grz_train):
    records = [
        {"cap": 96, "produced": 96, "prompt_len": 50, "truncated": True},
        {"cap": 96, "produced": 40, "prompt_len": 50, "truncated": False},
        {"cap": None, "produced": 20, "prompt_len": 50, "truncated": None},
    ]
    summary = grz_train.summarize_ledger(records)
    assert summary["n_calls"] == 3
    assert summary["n_missing_cap"] == 1
    # rate is over the 2 CAPPED records only -- the cap=None record is
    # counted (n_missing_cap) but never folded into the rate's denominator.
    assert summary["truncation_rate"] == pytest.approx(0.5)


def test_summarize_ledger_n_calls_zero_raises_not_zero_rate(grz_train):
    """A wrapper that never fired must be a hard error, never a plausible
    0% truncation rate."""
    with pytest.raises(RuntimeError, match="n_calls=0"):
        grz_train.summarize_ledger([])


# =============================================================================
# THE d45 BOTH-ARMS CORRECTION, PINNED FROM THE COMMITTED TRAIN LOG
# =============================================================================


@pytest.mark.skipif(not _D45_TRAIN_LOG.is_file(), reason="d45-t4-train.log not committed under 260901-d45")
def test_d45_t4_train_log_confirms_no_both_arms():
    """Pins <premise_corrections>'s Correction 1 as an executable fact:
    d45's T4 ran WITHOUT --both-arms, so the unexplained reward gap is the
    FULL 0.461 -> 0.147 (3.1x), not the 1.8x a --both-arms mixture would
    produce. The committed log's own first line is the evidence."""
    first_line = _D45_TRAIN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    assert first_line == "[grpo-toolcall] train rows: 16 (16 natural; held out 8 natural)"
    assert "no-tool" not in first_line
    assert "both" not in first_line.lower()
