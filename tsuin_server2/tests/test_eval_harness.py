"""Tests for training.eval_harness -- before/after held-out comparison with
a metric independent of the training reward (D-02, D-03, TRN-06, TRN-03).

Uses a fake async TwinAdapterServer.invoke and a stub score_fn so no real
model, `evaluate`, or `rouge_score` install is required for the core
aggregation/delta/memorization/blind-A-B logic. A separate test exercises
the real ROUGE-L path but is import-skipped when `evaluate`/`rouge_score`
are unavailable (training-env-only dependencies).
"""

from __future__ import annotations

import asyncio
import inspect
import statistics

import pytest

from capture.chatml import build_training_row
from training import eval_harness


class _FakeServer:
    """Stand-in for twin.adapter_server.TwinAdapterServer -- scripted
    per-adapter-id outputs, records calls for assertions."""

    def __init__(self, outputs: dict[str, str]):
        self.outputs = outputs
        self.calls: list[tuple[str, list]] = []

    async def invoke(self, adapter_id: str, messages: list) -> str:
        self.calls.append((adapter_id, messages))
        return self.outputs[adapter_id]


class _SequencedServer:
    """Stand-in for twin.adapter_server.TwinAdapterServer for the n_runs
    averaging tests (Task 1): per adapter id, a list of scripted outputs
    consumed in call order (FIFO), so each of N runs can be driven to an
    exact, independently-controlled score. Raises a clear AssertionError
    (not IndexError) when a script is exhausted -- a test author's bug
    should read as "which adapter ran out", not a bare index error."""

    def __init__(self, outputs: dict[str, list[str]]):
        self.outputs = {adapter_id: list(values) for adapter_id, values in outputs.items()}
        self.calls: list[tuple[str, list]] = []

    async def invoke(self, adapter_id: str, messages: list) -> str:
        self.calls.append((adapter_id, messages))
        queue = self.outputs.get(adapter_id)
        if not queue:
            raise AssertionError(
                f"_SequencedServer: no scripted output left for adapter {adapter_id!r}"
            )
        return queue.pop(0)


def _stub_score(prediction: str, reference: str) -> float:
    return 1.0 if prediction == reference else 0.0


def _numeric_score(prediction: str, reference: str) -> float:
    """Stub score_fn returning float(prediction) verbatim, so per-run means
    are exactly controllable with no scorer library -- used by the n_runs
    averaging tests (Task 1)."""
    return float(prediction)


def _sample_serving_config(**overrides) -> dict:
    """Built through build_serving_config (never a hand-typed dict), so
    tests exercise the normalizer rather than bypassing it."""
    base = dict(
        device="cuda:0",
        dtype="float16",
        load_4bit=True,
        engine="transformers",
        request_mode="serial",
        temperature=0.6,
        top_p=0.95,
        do_sample=True,
    )
    base.update(overrides)
    return eval_harness.build_serving_config(**base)


def _heldout_row(commit_sha: str, truth: str) -> dict:
    return build_training_row(
        dev_id="demo-dev",
        dev_name="Alex",
        repo="demo-repo",
        commit_sha=commit_sha,
        diff_or_summary=f"diff for {commit_sha}",
        twin_think="reasoning",
        twin_hypothesis="original hypothesis",
        developer_feedback=truth,
        structured_fields=None,
        diff_depth="truncated",
    )


# --- compare_adapters ----------------------------------------------------------------

def test_compare_adapters_computes_delta_and_improved_true_when_new_is_better():
    rows = [_heldout_row("sha1", "the right answer")]
    server = _FakeServer({"v1": "wrong guess", "v2": "the right answer"})

    result = asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score)
    )

    assert result["metric"] == "rougeL"
    assert result["prev_score"] == pytest.approx(0.0)
    assert result["new_score"] == pytest.approx(1.0)
    assert result["delta"] == pytest.approx(1.0)
    assert result["improved"] is True


def test_compare_adapters_improved_false_when_new_is_not_better():
    rows = [_heldout_row("sha1", "the right answer")]
    server = _FakeServer({"v1": "the right answer", "v2": "wrong guess"})

    result = asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score)
    )

    assert result["delta"] == pytest.approx(-1.0)
    assert result["improved"] is False


def test_compare_adapters_invokes_both_adapters_per_row_with_the_row_prompt():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "truth"})

    asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score)
    )

    called_ids = [adapter_id for adapter_id, _ in server.calls]
    assert called_ids == ["v1", "v2"]
    for _, prompt in server.calls:
        assert prompt == rows[0]["messages"][0:2]


def test_compare_adapters_empty_heldout_returns_zeroed_not_improved():
    server = _FakeServer({"v1": "x", "v2": "y"})

    result = asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", [], score_fn=_stub_score)
    )

    assert result == {
        "prev_score": 0.0,
        "new_score": 0.0,
        "delta": 0.0,
        "improved": False,
        "metric": "rougeL",
        "noise_floor": None,
        "noise_floor_detail": None,
        "verdict": "not-measured",
        "noise_floor_note": eval_harness.format_noise_floor_note(None),
        # Changed (Task 1): compare_adapters now always returns this key,
        # None in every non-refusal case (deviation-tracked in SUMMARY).
        "noise_floor_refused_reason": None,
        # New (Task 1): single-draw labelling + averaging keys, all their
        # empty/None values for the default (no n_runs) path.
        "n_runs": 1,
        "single_draw": True,
        "single_draw_warning": eval_harness.SINGLE_DRAW_WARNING,
        "se_delta": None,
        "se_delta_independent": None,
        "se_prev": None,
        "se_new": None,
        "run_deltas": None,
        "prev_run_means": None,
        "new_run_means": None,
        "yardstick": eval_harness.YARDSTICK_NONE,
    }


# --- compare_adapters noise-floor wiring (260816-x4p spec, Task 2) -------------------


# Changed (Task 1, deviation-tracked in SUMMARY): gains floor_statistic
# "stdev", a real floor_stdev, and a serving_config -- callers now pass a
# matching config so the floor is applied rather than refused.
def _sample_floor_dict(floor_range: float = 0.10, metric: str = "rougeL") -> dict:
    return {
        "baseline_id": "v1",
        "n_runs": 5,
        "run_scores": [0.4] * 5,
        "floor_range": floor_range,
        "floor_stdev": floor_range,
        "floor_statistic": "stdev",
        "floor_is_zero_reason": "all N run scores were identical",
        "metric": metric,
        "serving_config": _sample_serving_config(),
    }


def test_compare_adapters_without_floor_returns_not_measured_verdict():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "wrong", "v2": "truth"})

    result = asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score)
    )

    assert result["noise_floor"] is None
    assert result["noise_floor_detail"] is None
    assert result["verdict"] == "not-measured"
    assert result["noise_floor_note"] == eval_harness.format_noise_floor_note(None)


def test_compare_adapters_with_floor_delta_exceeding_floor_is_improved():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})

    def scorer(prediction, reference):
        return {"a": 0.10, "b": 0.40}[prediction]

    floor = _sample_floor_dict(floor_range=0.10)
    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=scorer, noise_floor=floor,
            serving_config=floor["serving_config"],
        )
    )

    assert result["delta"] == pytest.approx(0.30)
    assert result["noise_floor"] == pytest.approx(0.10)
    assert result["noise_floor_detail"] == floor
    assert result["verdict"] == "improved"
    assert result["noise_floor_note"] == eval_harness.format_noise_floor_note(floor)
    assert result["noise_floor_refused_reason"] is None


def test_compare_adapters_small_positive_delta_demoted_to_inconclusive():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})

    def scorer(prediction, reference):
        return {"a": 0.40, "b": 0.45}[prediction]

    floor = _sample_floor_dict(floor_range=0.10)
    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=scorer, noise_floor=floor,
            serving_config=floor["serving_config"],
        )
    )

    assert result["delta"] == pytest.approx(0.05)
    assert result["verdict"] == "inconclusive-within-noise"
    assert result["improved"] is True  # demoted, not overwritten


def test_compare_adapters_small_negative_delta_demoted_to_inconclusive():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})

    def scorer(prediction, reference):
        return {"a": 0.45, "b": 0.40}[prediction]

    floor = _sample_floor_dict(floor_range=0.10)
    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=scorer, noise_floor=floor,
            serving_config=floor["serving_config"],
        )
    )

    assert result["delta"] == pytest.approx(-0.05)
    assert result["verdict"] == "inconclusive-within-noise"
    assert result["improved"] is False


def test_compare_adapters_mismatched_floor_metric_raises_naming_both():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})
    floor = _sample_floor_dict(metric="rougeL_lcs_f1")

    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError) as exc_info:
        asyncio.run(
            eval_harness.compare_adapters(
                server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, noise_floor=floor,
                serving_config=floor["serving_config"],
            )
        )
    message = str(exc_info.value)
    assert "rougeL_lcs_f1" in message
    assert "rougeL" in message


def test_compare_adapters_both_foreign_metric_and_config_mismatched_still_raises():
    """A floor that is BOTH foreign-metric AND config-mismatched still
    RAISES NoiseFloorNotMeasuredError -- the metric check runs first and
    is unaffected by the config check being merely a downgrade."""
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})
    floor = _sample_floor_dict(metric="rougeL_lcs_f1")
    mismatched_config = _sample_serving_config(load_4bit=False)

    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError):
        asyncio.run(
            eval_harness.compare_adapters(
                server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, noise_floor=floor,
                serving_config=mismatched_config,
            )
        )


def test_compare_adapters_never_measures_its_own_floor():
    rows = [_heldout_row("sha1", "truth"), _heldout_row("sha2", "truth2")]
    server = _FakeServer({"v1": "a", "v2": "b"})
    floor = _sample_floor_dict()

    asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, noise_floor=floor,
            serving_config=floor["serving_config"],
        )
    )

    assert len(server.calls) == 2 * len(rows)


# --- detect_memorization (TRN-03/Pitfall 6) -------------------------------------------

def test_detect_memorization_flags_verbatim_generation():
    train_rows = [_heldout_row("sha-train", "irrelevant feedback")]
    train_rows[0]["messages"][2]["content"] = "<think>\nreasoning\n</think>\n\nthe exact original hypothesis text"

    assert eval_harness.detect_memorization("the exact original hypothesis text", train_rows) is True


def test_detect_memorization_false_for_novel_generation():
    train_rows = [_heldout_row("sha-train", "irrelevant feedback")]
    train_rows[0]["messages"][2]["content"] = "<think>\nreasoning\n</think>\n\nsome completely different stored text"

    assert eval_harness.detect_memorization("a brand new unrelated hypothesis about something else", train_rows) is False


# --- blind_ab (D-02 secondary check) --------------------------------------------------

def test_blind_ab_returns_both_outputs_unlabeled_with_a_reveal_mapping():
    result = eval_harness.blind_ab("prev output text", "new output text")

    assert set(result["options"].values()) == {"prev output text", "new output text"}
    assert set(result["options"].keys()) == {"A", "B"}
    assert set(result["mapping"].keys()) == set(result["options"].keys())
    assert set(result["mapping"].values()) == {"prev", "new"}
    # The label -> text and label -> origin mappings must agree.
    for label, origin in result["mapping"].items():
        expected_text = "prev output text" if origin == "prev" else "new output text"
        assert result["options"][label] == expected_text


# --- independence from training.reward (D-02/Pitfall 7) ------------------------------

def test_eval_harness_does_not_import_training_reward():
    source = inspect.getsource(eval_harness)
    assert "training.reward" not in source
    assert "from .reward" not in source


# --- real ROUGE-L path (skipped if the training-env deps aren't installed) -----------

def test_real_rouge_l_scores_identical_strings_near_1():
    pytest.importorskip("evaluate")
    pytest.importorskip("rouge_score")

    score = eval_harness._rouge_l("the cat sat on the mat", "the cat sat on the mat")

    assert score == pytest.approx(1.0, abs=1e-6)


# --- measure_noise_floor (260816-x4p noise-floor spec) --------------------------------


def test_measure_noise_floor_call_count_is_n_runs_times_rows():
    rows = [
        _heldout_row("sha1", "truth one"),
        _heldout_row("sha2", "truth two"),
        _heldout_row("sha3", "truth three"),
    ]
    server = _FakeServer({"v1": "some answer"})

    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=4, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )

    assert len(server.calls) == 12  # n_runs(4) * len(rows)(3)
    assert all(adapter_id == "v1" for adapter_id, _ in server.calls)
    for _, prompt in server.calls:
        assert prompt in (row["messages"][0:2] for row in rows)
    assert result["n_runs"] == 4


# Renamed + changed (Task 1, deviation-tracked in SUMMARY): the record now
# has NINE fields (serving_config added). Renamed + changed again (Task 3):
# ELEVEN fields (scope + process_key added).
def test_measure_noise_floor_returns_exactly_the_eleven_spec_fields():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})
    cfg = _sample_serving_config()

    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=3, score_fn=_stub_score,
            serving_config=cfg,
        )
    )

    assert set(result.keys()) == {
        "baseline_id",
        "n_runs",
        "run_scores",
        "floor_range",
        "floor_stdev",
        "floor_statistic",
        "floor_is_zero_reason",
        "metric",
        "serving_config",
        "scope",
        "process_key",
    }
    assert result["baseline_id"] == "v1"
    assert result["floor_statistic"] == "stdev"
    assert result["metric"] == "rougeL"
    assert result["serving_config"] == cfg
    assert result["serving_config"] is not cfg  # stored as a shallow copy
    assert result["scope"] == eval_harness.FLOOR_SCOPE_WITHIN_PROCESS
    assert result["process_key"] == eval_harness.PROCESS_KEY


def test_measure_noise_floor_run_scores_length_and_arithmetic():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=5, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )

    assert len(result["run_scores"]) == 5
    assert result["floor_range"] == pytest.approx(
        max(result["run_scores"]) - min(result["run_scores"])
    )
    import statistics as _stats

    assert result["floor_stdev"] == pytest.approx(_stats.pstdev(result["run_scores"]))


def test_measure_noise_floor_varying_scores_leaves_zero_reason_none():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    values = iter([0.1, 0.2, 0.3, 0.4])

    def varying_score(prediction, reference):
        return next(values)

    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=4, score_fn=varying_score,
            serving_config=_sample_serving_config(),
        )
    )

    assert result["floor_is_zero_reason"] is None
    assert result["floor_range"] > 0.0


def test_measure_noise_floor_identical_scores_flags_zero_reason():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=4, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )

    assert result["floor_range"] == 0.0
    assert isinstance(result["floor_is_zero_reason"], str)
    assert result["floor_is_zero_reason"]


@pytest.mark.parametrize("bad_n", [1, 0, -3])
def test_measure_noise_floor_n_runs_below_two_raises(bad_n):
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError):
        asyncio.run(
            eval_harness.measure_noise_floor(
                server, "demo-dev", "v1", rows, n_runs=bad_n, score_fn=_stub_score,
                serving_config=_sample_serving_config(),
            )
        )


def test_measure_noise_floor_env_knob_read_at_call_time(monkeypatch):
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "3")
    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )
    assert result["n_runs"] == 3


def test_measure_noise_floor_explicit_arg_overrides_env(monkeypatch):
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "3")
    result = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=6, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )
    assert result["n_runs"] == 6


# --- build_serving_config / compare_serving_config / select_floor_value ---------------


def test_build_serving_config_returns_exactly_the_eight_fields():
    cfg = _sample_serving_config()
    assert set(cfg) == set(eval_harness.SERVING_CONFIG_FIELDS)


def test_build_serving_config_normalizes_dtype_object_and_string_equal():
    class _FakeDtype:
        def __str__(self):
            return "torch.float16"

    from_object = _sample_serving_config(dtype=_FakeDtype())
    from_string = _sample_serving_config(dtype="float16")
    assert from_object["dtype"] == from_string["dtype"] == "float16"


def test_build_serving_config_normalizes_bare_cuda_to_cuda_zero():
    assert _sample_serving_config(device="cuda")["device"] == "cuda:0"
    assert _sample_serving_config(device="cuda:1")["device"] == "cuda:1"


def test_build_serving_config_coerces_load_4bit_and_lowercases_engine():
    cfg = eval_harness.build_serving_config(
        device="cuda:0", dtype="float16", load_4bit=1, engine="VLLM",
        request_mode="serial",
    )
    assert cfg["load_4bit"] is True
    assert cfg["engine"] == "vllm"


def test_build_serving_config_rejects_unknown_request_mode():
    with pytest.raises(ValueError) as exc_info:
        eval_harness.build_serving_config(
            device="cuda:0", dtype="float16", load_4bit=True, engine="vllm",
            request_mode="parallel",
        )
    message = str(exc_info.value)
    assert "serial" in message and "concurrent" in message


def test_build_serving_config_reads_generation_params_off_generation_config_object():
    class _GenConfig:
        temperature = 0.6
        top_p = 0.95
        do_sample = True

    cfg = eval_harness.build_serving_config(
        device="cuda:0", dtype="float16", load_4bit=True, engine="transformers",
        generation_config=_GenConfig(),
    )
    assert cfg["temperature"] == 0.6
    assert cfg["top_p"] == 0.95
    assert cfg["do_sample"] is True


def test_build_serving_config_generation_config_plus_explicit_raises_conflict():
    class _GenConfig:
        temperature = 0.6
        top_p = 0.95
        do_sample = True

    with pytest.raises(ValueError):
        eval_harness.build_serving_config(
            device="cuda:0", dtype="float16", load_4bit=True, engine="transformers",
            generation_config=_GenConfig(), temperature=0.9,
        )


def test_compare_serving_config_identical_returns_none():
    cfg = _sample_serving_config()
    assert eval_harness.compare_serving_config(cfg, cfg) is None


def test_compare_serving_config_load_4bit_mismatch_names_field_and_values():
    a = _sample_serving_config(load_4bit=True)
    b = _sample_serving_config(load_4bit=False)
    reason = eval_harness.compare_serving_config(a, b)
    assert reason is not None
    assert "load_4bit" in reason
    assert "True" in reason and "False" in reason


def test_compare_serving_config_request_mode_mismatch_names_field():
    a = _sample_serving_config(request_mode="serial")
    b = _sample_serving_config(request_mode="concurrent")
    reason = eval_harness.compare_serving_config(a, b)
    assert reason is not None
    assert "request_mode" in reason


def test_compare_serving_config_two_fields_differing_names_both_in_stable_order():
    a = _sample_serving_config(load_4bit=True, request_mode="serial")
    b = _sample_serving_config(load_4bit=False, request_mode="concurrent")
    reason = eval_harness.compare_serving_config(a, b)
    assert reason is not None
    assert "load_4bit" in reason and "request_mode" in reason
    # SERVING_CONFIG_FIELDS order: load_4bit precedes request_mode.
    assert reason.index("load_4bit") < reason.index("request_mode")


def test_compare_serving_config_floor_side_absent_names_floor():
    cfg = _sample_serving_config()
    reason = eval_harness.compare_serving_config(None, cfg)
    assert reason is not None and "floor" in reason.lower()


def test_compare_serving_config_current_side_absent_names_current():
    cfg = _sample_serving_config()
    reason = eval_harness.compare_serving_config(cfg, None)
    assert reason is not None and "serving config" in reason.lower()


def test_select_floor_value_stdev_record_returns_stdev():
    floor = _sample_floor_dict(floor_range=0.10)
    floor["floor_stdev"] = 0.045
    assert eval_harness.select_floor_value(floor) == 0.045


def test_select_floor_value_legacy_range_record_returns_range():
    floor = dict(_sample_floor_dict(floor_range=0.0158), floor_statistic="range")
    assert eval_harness.select_floor_value(floor) == 0.0158


def test_select_floor_value_discriminates_stdev_from_range_statistic():
    """The proof FIX 1 actually moved the decision statistic: identical
    floor_stdev/floor_range values, different floor_statistic, different
    resolved number."""
    floor = {
        "floor_statistic": "stdev",
        "floor_stdev": 0.0045,
        "floor_range": 0.0158,
    }
    assert eval_harness.select_floor_value(floor) == 0.0045
    # a delta of +0.010 would have been "inconclusive-within-noise" under
    # the old range-based statistic (0.010 < 0.0158) but is "improved"
    # under stdev (0.010 > 0.0045) -- see the dedicated classify test below.
    assert eval_harness.select_floor_value(dict(floor, floor_statistic="range")) == 0.0158


def test_stdev_floor_classifies_improved_where_range_floor_would_not():
    """FIX 1's discriminating case, by name: a floor whose stdev is below
    the delta and whose range is above it must classify "improved" -- it
    would have been "inconclusive-within-noise" under the old statistic."""
    floor_stdev = 0.0045
    floor_range = 0.0158
    delta = 0.010

    assert eval_harness.classify_delta(delta, floor_stdev) == "improved"
    assert (
        eval_harness.classify_delta(delta, floor_range) == "inconclusive-within-noise"
    )


# --- measure_noise_floor serving_config validation -------------------------------------


def test_measure_noise_floor_requires_serving_config_kwarg():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    with pytest.raises(TypeError):
        asyncio.run(
            eval_harness.measure_noise_floor(
                server, "demo-dev", "v1", rows, n_runs=3, score_fn=_stub_score
            )
        )


def test_measure_noise_floor_malformed_serving_config_raises_before_generating():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    with pytest.raises(ValueError):
        asyncio.run(
            eval_harness.measure_noise_floor(
                server, "demo-dev", "v1", rows, n_runs=3, score_fn=_stub_score,
                serving_config={"device": "cpu"},
            )
        )
    assert server.calls == []  # zero generation passes spent


def test_compare_adapters_config_mismatch_downgrades_without_raising():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "wrong", "v2": "truth"})
    floor = _sample_floor_dict()
    mismatched_config = _sample_serving_config(load_4bit=False)

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, noise_floor=floor,
            serving_config=mismatched_config,
        )
    )

    assert result["verdict"] == "not-measured"
    assert result["noise_floor"] is None
    assert result["noise_floor_detail"] is floor
    assert result["noise_floor_refused_reason"] is not None
    assert "load_4bit" in result["noise_floor_refused_reason"]


def test_compare_adapters_floor_without_serving_config_arg_is_refused():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "wrong", "v2": "truth"})
    floor = _sample_floor_dict()

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, noise_floor=floor,
        )
    )

    assert result["verdict"] == "not-measured"
    assert result["noise_floor"] is None
    assert result["noise_floor_refused_reason"] is not None


# --- resolve_n_runs -----------------------------------------------------------------


def test_resolve_n_runs_explicit_arg_wins(monkeypatch):
    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "9")
    assert eval_harness.resolve_n_runs(4) == 4


def test_resolve_n_runs_env_var_used_when_no_explicit_arg(monkeypatch):
    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "7")
    assert eval_harness.resolve_n_runs() == 7


def test_resolve_n_runs_falls_back_to_default(monkeypatch):
    monkeypatch.delenv("TWIN_EVAL_NOISE_FLOOR_N", raising=False)
    assert eval_harness.resolve_n_runs() == eval_harness.DEFAULT_NOISE_FLOOR_N


def test_resolve_n_runs_bad_env_value_raises_named_message(monkeypatch):
    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "not-a-number")
    with pytest.raises(ValueError) as exc_info:
        eval_harness.resolve_n_runs()
    assert "TWIN_EVAL_NOISE_FLOOR_N" in str(exc_info.value)
    assert "not-a-number" in str(exc_info.value)


# --- classify_delta -------------------------------------------------------------------


@pytest.mark.parametrize(
    "delta,floor,expected",
    [
        (0.5, 0.1, "improved"),
        (-0.5, 0.1, "regressed"),
        (0.05, 0.1, "inconclusive-within-noise"),
        (-0.05, 0.1, "inconclusive-within-noise"),
        (0.1, 0.1, "inconclusive-within-noise"),  # exact tie, positive
        (-0.1, 0.1, "inconclusive-within-noise"),  # exact tie, negative
        (0.0, 0.0, "inconclusive-within-noise"),
    ],
)
def test_classify_delta(delta, floor, expected):
    assert eval_harness.classify_delta(delta, floor) == expected


def test_classify_delta_is_pure_sync_two_floats_only():
    # No server, no async, no scorer -- just callable directly.
    assert not inspect.iscoroutinefunction(eval_harness.classify_delta)
    assert eval_harness.classify_delta(1.0, 0.0) == "improved"


# --- format_noise_floor_note -----------------------------------------------------------


def test_format_noise_floor_note_with_floor_dict():
    floor = {
        "baseline_id": "v1",
        "n_runs": 5,
        "run_scores": [0.1, 0.2],
        "floor_range": 0.1,
        "floor_stdev": 0.05,
        "floor_statistic": "range",
        "floor_is_zero_reason": None,
        "metric": "rougeL",
    }
    note = eval_harness.format_noise_floor_note(floor)
    assert note == "Noise floor sizes this effect; it does not calibrate a significance threshold."


def test_format_noise_floor_note_with_none_is_distinct_no_floor_sentence():
    note = eval_harness.format_noise_floor_note(None)
    assert "No noise floor was measured" in note
    assert note != eval_harness.format_noise_floor_note(
        {
            "baseline_id": "v1",
            "n_runs": 5,
            "run_scores": [0.1, 0.2],
            "floor_range": 0.1,
            "floor_stdev": 0.05,
            "floor_statistic": "range",
            "floor_is_zero_reason": None,
            "metric": "rougeL",
        }
    )


def test_format_noise_floor_note_refused_reason_states_not_applied_and_quotes_reason():
    reason = "serving config mismatch: load_4bit floor=True current=False"
    note = eval_harness.format_noise_floor_note({"metric": "rougeL"}, refused_reason=reason)
    assert "NOT applied" in note
    assert reason in note
    assert "not-measured" in note


# --- format_verdict_line ---------------------------------------------------------------


def test_format_verdict_line_includes_verdict_delta_floor_and_metric():
    result = {
        "delta": 0.0821,
        "verdict": "improved",
        "noise_floor": 0.014,
        "noise_floor_detail": {"floor_statistic": "range", "n_runs": 5},
        "metric": "rougeL",
    }
    line = eval_harness.format_verdict_line(result)
    assert "improved" in line
    assert "0.0821" in line
    assert "0.014" in line
    assert "rougeL" in line


def test_format_verdict_line_handles_not_measured_floor_as_none():
    result = {
        "delta": -0.45,
        "verdict": "not-measured",
        "noise_floor": None,
        "noise_floor_detail": None,
        "metric": "rougeL",
    }
    line = eval_harness.format_verdict_line(result)
    assert "not-measured" in line
    assert "none" in line


def test_format_verdict_line_appends_range_as_context_next_to_applied_floor():
    result = {
        "delta": 0.010,
        "verdict": "improved",
        "noise_floor": 0.0045,
        "noise_floor_detail": {
            "floor_statistic": "stdev", "n_runs": 10, "floor_range": 0.0158,
        },
        "metric": "rougeL",
    }
    line = eval_harness.format_verdict_line(result)
    assert "stdev" in line
    assert "0.0045" in line
    assert "0.0158" in line


def test_format_verdict_line_shows_refused_reason_when_floor_was_refused():
    result = {
        "delta": 0.010,
        "verdict": "not-measured",
        "noise_floor": None,
        "noise_floor_detail": {"floor_statistic": "stdev", "n_runs": 10},
        "noise_floor_refused_reason": "serving config mismatch: load_4bit floor=True current=False",
        "metric": "rougeL",
    }
    line = eval_harness.format_verdict_line(result)
    assert "refused" in line
    assert "load_4bit" in line


# --- n_runs averaging (FIX 1, Task 1) ---------------------------------------------------


def test_compare_adapters_n_runs_call_count_and_mean_of_means():
    rows = [_heldout_row("sha1", "truth1"), _heldout_row("sha2", "truth2")]
    # Consumed FIFO per adapter, across all its calls (run1 row1, run1 row2,
    # run2 row1, run2 row2, run3 row1, run3 row2).
    prev_vals = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    new_vals = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
    server = _SequencedServer(
        {"v1": [str(v) for v in prev_vals], "v2": [str(v) for v in new_vals]}
    )

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=3
        )
    )

    assert len(server.calls) == 12  # 2 arms x 2 rows x 3 runs

    expected_prev_run_means = [
        (prev_vals[0] + prev_vals[1]) / 2,
        (prev_vals[2] + prev_vals[3]) / 2,
        (prev_vals[4] + prev_vals[5]) / 2,
    ]
    expected_new_run_means = [
        (new_vals[0] + new_vals[1]) / 2,
        (new_vals[2] + new_vals[3]) / 2,
        (new_vals[4] + new_vals[5]) / 2,
    ]
    assert result["prev_run_means"] == pytest.approx(expected_prev_run_means)
    assert result["new_run_means"] == pytest.approx(expected_new_run_means)
    assert result["prev_score"] == pytest.approx(
        sum(expected_prev_run_means) / 3
    )
    assert result["new_score"] == pytest.approx(sum(expected_new_run_means) / 3)
    assert result["delta"] == pytest.approx(result["new_score"] - result["prev_score"])
    assert result["n_runs"] == 3
    assert result["single_draw"] is False


def test_compare_adapters_n_runs_interleave_order_is_prev_new_per_row():
    rows = [_heldout_row("sha1", "t1"), _heldout_row("sha2", "t2")]
    server = _SequencedServer(
        {"v1": ["1", "2", "3", "4"], "v2": ["5", "6", "7", "8"]}
    )

    asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=2
        )
    )

    called_ids = [adapter_id for adapter_id, _ in server.calls]
    # Both rows, both runs: within each run, prev then new on the SAME row
    # before moving to the next row -- never both rows of one arm first.
    assert called_ids == ["v1", "v2", "v1", "v2", "v1", "v2", "v1", "v2"]


def test_compare_adapters_se_delta_divides_by_sqrt_n():
    rows = [_heldout_row("sha1", "truth")]
    server = _SequencedServer(
        {"v1": ["0.40", "0.42", "0.44"], "v2": ["0.50", "0.56", "0.62"]}
    )

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=3
        )
    )

    run_deltas = [0.10, 0.14, 0.18]
    expected_se_delta = statistics.pstdev(run_deltas) / (3 ** 0.5)
    assert result["run_deltas"] == pytest.approx(run_deltas)
    assert result["se_delta"] == pytest.approx(expected_se_delta, abs=1e-6)
    # Strictly less than the plain (un-divided) pstdev of the same deltas.
    assert result["se_delta"] < statistics.pstdev(run_deltas)


def test_compare_adapters_discriminating_pairing_case_paired_improved_independent_inconclusive():
    """FIX 1's discriminating case, by name: on identical input the paired
    se_delta and the independent se_delta_independent give OPPOSITE
    verdicts -- proof the paired standard error, not the independent one,
    decides."""
    rows = [_heldout_row("sha1", "truth")]
    server = _SequencedServer(
        {"v1": ["0.30", "0.40", "0.50"], "v2": ["0.33", "0.43", "0.53"]}
    )

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=3
        )
    )

    assert result["delta"] == pytest.approx(0.03)
    assert result["se_delta"] == pytest.approx(0.0, abs=1e-9)
    assert result["se_delta_independent"] == pytest.approx(0.0666667, abs=1e-6)
    assert result["verdict"] == "improved"
    assert result["yardstick"] == eval_harness.YARDSTICK_SE_DELTA
    # Under the independent formula the SAME input is inconclusive-within-noise.
    assert (
        eval_harness.classify_delta(result["delta"], result["se_delta_independent"])
        == "inconclusive-within-noise"
    )


def test_compare_adapters_averaged_floor_n_runs_mismatch_refused_naming_both():
    rows = [_heldout_row("sha1", "truth")]
    server = _SequencedServer(
        {"v1": ["0.40", "0.42", "0.44"], "v2": ["0.50", "0.56", "0.62"]}
    )
    floor = _sample_floor_dict()  # n_runs=5

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=3,
            noise_floor=floor, serving_config=floor["serving_config"],
        )
    )

    assert result["noise_floor"] is None
    assert result["noise_floor_detail"] == floor
    assert result["noise_floor_refused_reason"] is not None
    assert "5" in result["noise_floor_refused_reason"]
    assert "3" in result["noise_floor_refused_reason"]
    # The refusal does not change the verdict -- the SEM still decides.
    assert result["verdict"] == eval_harness.classify_delta(result["delta"], result["se_delta"])
    assert result["yardstick"] == eval_harness.YARDSTICK_SE_DELTA


def test_compare_adapters_averaged_compatible_floor_does_not_override_sem_verdict():
    rows = [_heldout_row("sha1", "truth")]
    server = _SequencedServer(
        {"v1": ["0.30", "0.40", "0.50"], "v2": ["0.33", "0.43", "0.53"]}
    )
    # Matching serving config AND matching n_runs -- the floor is applied
    # (reported) but must NOT decide the verdict.
    floor = dict(_sample_floor_dict(floor_range=0.10), n_runs=3)

    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=_numeric_score, n_runs=3,
            noise_floor=floor, serving_config=floor["serving_config"],
        )
    )

    # The floor alone (0.10) would call delta=0.03 inconclusive; the paired
    # SEM (~0) calls it improved. The verdict must be the SEM's.
    assert (
        eval_harness.classify_delta(result["delta"], eval_harness.select_floor_value(floor))
        == "inconclusive-within-noise"
    )
    assert result["verdict"] == "improved"
    assert result["yardstick"] == eval_harness.YARDSTICK_SE_DELTA
    assert result["noise_floor"] == pytest.approx(0.10)
    assert result["noise_floor_refused_reason"] is None


def test_compare_adapters_single_draw_labelling_keys_present_when_no_n_runs():
    rows = [_heldout_row("sha1", "the right answer")]
    server = _FakeServer({"v1": "wrong guess", "v2": "the right answer"})

    result = asyncio.run(
        eval_harness.compare_adapters(server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score)
    )

    assert result["n_runs"] == 1
    assert result["single_draw"] is True
    assert result["single_draw_warning"] == eval_harness.SINGLE_DRAW_WARNING
    assert result["se_delta"] is None
    assert result["se_delta_independent"] is None
    assert result["se_prev"] is None
    assert result["se_new"] is None
    assert result["run_deltas"] is None
    assert result["prev_run_means"] is None
    assert result["new_run_means"] is None
    assert result["yardstick"] == eval_harness.YARDSTICK_NONE


def test_compare_adapters_single_draw_yardstick_is_noise_floor_when_floor_applied():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})

    def scorer(prediction, reference):
        return {"a": 0.10, "b": 0.40}[prediction]

    floor = _sample_floor_dict(floor_range=0.10)
    result = asyncio.run(
        eval_harness.compare_adapters(
            server, "demo-dev", "v1", "v2", rows, score_fn=scorer, noise_floor=floor,
            serving_config=floor["serving_config"],
        )
    )

    assert result["single_draw"] is True
    assert result["yardstick"] == eval_harness.YARDSTICK_NOISE_FLOOR


@pytest.mark.parametrize("bad_n", [0, -1])
def test_compare_adapters_n_runs_below_one_raises(bad_n):
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "a", "v2": "b"})

    with pytest.raises(ValueError):
        asyncio.run(
            eval_harness.compare_adapters(
                server, "demo-dev", "v1", "v2", rows, score_fn=_stub_score, n_runs=bad_n
            )
        )


def test_summarize_paired_runs_arithmetic_and_paired_se():
    result = eval_harness.summarize_paired_runs(
        [0.40, 0.42, 0.44], [0.50, 0.56, 0.62]
    )
    assert result["n_runs"] == 3
    assert result["prev_score"] == pytest.approx((0.40 + 0.42 + 0.44) / 3)
    assert result["new_score"] == pytest.approx((0.50 + 0.56 + 0.62) / 3)
    assert result["delta"] == pytest.approx(result["new_score"] - result["prev_score"])
    assert result["run_deltas"] == pytest.approx([0.10, 0.14, 0.18])
    assert result["paired"] is True


def test_summarize_paired_runs_raises_below_two_runs():
    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError):
        eval_harness.summarize_paired_runs([0.5], [0.6])


def test_summarize_paired_runs_raises_on_mismatched_lengths():
    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError):
        eval_harness.summarize_paired_runs([0.5, 0.6], [0.6])


# --- format_verdict_line: single-draw marker + se_delta yardstick (Task 1) ---------------


def test_format_verdict_line_single_draw_marker_prefix():
    result = {
        "delta": 0.03,
        "verdict": "improved",
        "noise_floor": None,
        "noise_floor_detail": None,
        "metric": "rougeL",
        "single_draw": True,
    }
    line = eval_harness.format_verdict_line(result)
    assert line.startswith("SINGLE-DRAW")


def test_format_verdict_line_no_marker_when_not_single_draw():
    result = {
        "delta": 0.03,
        "verdict": "improved",
        "noise_floor": None,
        "noise_floor_detail": None,
        "metric": "rougeL",
        "single_draw": False,
    }
    line = eval_harness.format_verdict_line(result)
    assert not line.startswith("SINGLE-DRAW")


def test_format_verdict_line_renders_se_delta_yardstick():
    result = {
        "delta": 0.03,
        "verdict": "improved",
        "noise_floor": None,
        "noise_floor_detail": None,
        "metric": "rougeL",
        "yardstick": eval_harness.YARDSTICK_SE_DELTA,
        "se_delta": 0.0021,
        "n_runs": 3,
    }
    line = eval_harness.format_verdict_line(result)
    assert "0.0021" in line
    assert "paired" in line.lower()
    assert "3" in line


# --- floor scope + combine_noise_floors (FIX 3, Task 3) ---------------------------------


def _within_process_floor(process_key: str, run_scores: list[float], **overrides) -> dict:
    base = dict(
        baseline_id="v4",
        n_runs=len(run_scores),
        run_scores=run_scores,
        floor_range=max(run_scores) - min(run_scores),
        floor_stdev=statistics.pstdev(run_scores),
        floor_statistic="stdev",
        floor_is_zero_reason=None,
        metric="rougeL",
        serving_config=_sample_serving_config(),
        scope=eval_harness.FLOOR_SCOPE_WITHIN_PROCESS,
        process_key=process_key,
    )
    base.update(overrides)
    return base


def test_measure_noise_floor_scope_and_process_key_stable_within_one_process():
    rows = [_heldout_row("sha1", "truth")]
    server = _FakeServer({"v1": "some answer"})

    first = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=2, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )
    second = asyncio.run(
        eval_harness.measure_noise_floor(
            server, "demo-dev", "v1", rows, n_runs=2, score_fn=_stub_score,
            serving_config=_sample_serving_config(),
        )
    )

    assert first["scope"] == eval_harness.FLOOR_SCOPE_WITHIN_PROCESS
    assert first["process_key"] == second["process_key"] == eval_harness.PROCESS_KEY


def test_combine_noise_floors_pools_run_scores_and_marks_cross_process():
    records = [
        _within_process_floor("p1", [0.0507, 0.0510]),
        _within_process_floor("p2", [0.0585, 0.0590]),
        _within_process_floor("p3", [0.0803, 0.0800]),
    ]

    combined = eval_harness.combine_noise_floors(records)

    assert combined["scope"] == eval_harness.FLOOR_SCOPE_CROSS_PROCESS
    assert combined["n_runs"] == 6
    assert combined["run_scores"] == [
        0.0507, 0.0510, 0.0585, 0.0590, 0.0803, 0.0800,
    ]
    assert combined["floor_range"] == pytest.approx(0.0296, abs=1e-6)
    assert combined["source_process_count"] == 3
    assert combined["process_key"] is None
    assert combined["baseline_id"] == "v4"
    assert combined["metric"] == "rougeL"

    max_per_record_stdev = max(r["floor_stdev"] for r in records)
    assert combined["floor_stdev"] > max_per_record_stdev


def test_combine_noise_floors_requires_at_least_two_records():
    with pytest.raises(ValueError):
        eval_harness.combine_noise_floors([_within_process_floor("p1", [0.05, 0.06])])


def test_combine_noise_floors_missing_process_key_refuses_naming_index():
    a = _within_process_floor("p1", [0.05, 0.06])
    b = _within_process_floor("p2", [0.07, 0.08])
    del b["process_key"]

    with pytest.raises(ValueError) as exc_info:
        eval_harness.combine_noise_floors([a, b])
    assert "1" in str(exc_info.value)


def test_combine_noise_floors_already_combined_record_refused():
    a = _within_process_floor("p1", [0.05, 0.06])
    b = _within_process_floor("p2", [0.07, 0.08])
    b["scope"] = eval_harness.FLOOR_SCOPE_CROSS_PROCESS

    with pytest.raises(ValueError):
        eval_harness.combine_noise_floors([a, b])


def test_combine_noise_floors_duplicate_process_key_refuses_naming_key():
    a = _within_process_floor("same-key", [0.05, 0.06])
    b = _within_process_floor("same-key", [0.07, 0.08])

    with pytest.raises(ValueError) as exc_info:
        eval_harness.combine_noise_floors([a, b])
    assert "same-key" in str(exc_info.value)


def test_combine_noise_floors_differing_baseline_refuses_naming_both():
    a = _within_process_floor("p1", [0.05, 0.06], baseline_id="v4")
    b = _within_process_floor("p2", [0.07, 0.08], baseline_id="v5")

    with pytest.raises(ValueError) as exc_info:
        eval_harness.combine_noise_floors([a, b])
    message = str(exc_info.value)
    assert "v4" in message and "v5" in message


def test_combine_noise_floors_differing_metric_raises_noise_floor_error():
    a = _within_process_floor("p1", [0.05, 0.06], metric="rougeL")
    b = _within_process_floor("p2", [0.07, 0.08], metric="rougeL_lcs_f1")

    with pytest.raises(eval_harness.NoiseFloorNotMeasuredError):
        eval_harness.combine_noise_floors([a, b])


def test_combine_noise_floors_serving_config_mismatch_refuses_naming_field():
    a = _within_process_floor("p1", [0.05, 0.06])
    b = _within_process_floor(
        "p2", [0.07, 0.08], serving_config=_sample_serving_config(load_4bit=False)
    )

    with pytest.raises(ValueError) as exc_info:
        eval_harness.combine_noise_floors([a, b])
    assert "load_4bit" in str(exc_info.value)


def test_combine_noise_floors_signature_has_exactly_one_records_parameter():
    assert list(inspect.signature(eval_harness.combine_noise_floors).parameters) == ["records"]


def test_combine_noise_floors_result_flows_through_select_and_classify_and_verdict_line():
    records = [
        _within_process_floor("p1", [0.0507, 0.0510]),
        _within_process_floor("p2", [0.0585, 0.0590]),
    ]
    combined = eval_harness.combine_noise_floors(records)

    value = eval_harness.select_floor_value(combined)
    assert value == combined["floor_stdev"]
    verdict = eval_harness.classify_delta(0.5, value)
    assert verdict == "improved"

    line = eval_harness.format_verdict_line(
        {
            "delta": 0.5,
            "verdict": verdict,
            "noise_floor": value,
            "noise_floor_detail": combined,
            "metric": "rougeL",
        }
    )
    assert "cross-process" in line


# --- independence gate for the new surface ---------------------------------------------


def test_measure_noise_floor_surface_imports_no_scorer_or_stats_layer():
    source = inspect.getsource(eval_harness)
    assert "training.dataset_builder" not in source
    assert "training.codeweights_stats" not in source
    assert "import numpy" not in source
