"""Tests for training/deterministic_eval.py (TRN-06, TRN-03, Phase 3 SC#5
eval-determinism fix).

All tests are mock-safe: no network, no model, no GPU. The real sidecar
call (_call_sidecar) lazy-imports `requests` and is never reached here or
in `--mock` -- run_eval always takes an injected completion_fn.
"""

from __future__ import annotations

import json

import pytest

from training import deterministic_eval as DE


def _sample_serving_config(**overrides) -> dict:
    """Built through DE.build_serving_config (the SAME object as
    eval_harness.build_serving_config), never a hand-typed dict."""
    base = dict(
        device="cuda:0",
        dtype="float16",
        load_4bit=True,
        engine="vllm",
        request_mode="serial",
        temperature=0,
        top_p=None,
        do_sample=False,
    )
    base.update(overrides)
    return DE.build_serving_config(**base)


def _row(commit_sha: str, tool_content: str, truth: str) -> dict:
    return {
        "commit_sha": commit_sha,
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is demo-dev."},
            {"role": "tool", "content": tool_content},
            {"role": "twin", "content": "<think>\n\n</think>\n\n"},
            {"role": "user", "content": truth},
        ],
        "feedback": {"free_text": truth},
    }


# --- rouge_l_f1 ------------------------------------------------------------------


def test_rouge_l_f1_identical_is_one():
    text = "fixed the null check bug in the parser"
    assert DE.rouge_l_f1(text, text) == pytest.approx(1.0)


def test_rouge_l_f1_disjoint_is_zero():
    assert DE.rouge_l_f1("alpha beta gamma", "delta epsilon zeta") == 0.0


def test_rouge_l_f1_empty_inputs_return_zero_no_crash():
    assert DE.rouge_l_f1("", "something") == 0.0
    assert DE.rouge_l_f1("something", "") == 0.0
    assert DE.rouge_l_f1("", "") == 0.0


def test_rouge_l_f1_monotonic_on_increasing_overlap():
    reference = "the quick brown fox jumps over the lazy dog"
    small_overlap = DE.rouge_l_f1("the cat sat", reference)
    partial_overlap = DE.rouge_l_f1("the quick brown fox", reference)
    assert 0.0 < small_overlap < partial_overlap < 1.0


# --- run_eval ----------------------------------------------------------------------


def test_run_eval_per_adapter_means_and_prev_new_delta_improved():
    rows = [
        _row("sha1", "diff1", "fixed the null check bug"),
        _row("sha2", "diff2", "added retry logic to client"),
    ]
    truth_by_tool = {
        "diff1": "fixed the null check bug",
        "diff2": "added retry logic to client",
    }

    def completion_fn(adapter_id, messages):
        tool_content = messages[1]["content"]
        truth = truth_by_tool[tool_content]
        if adapter_id == "v1":
            return "totally unrelated guess text"
        return truth

    result = DE.run_eval(rows, ["v1", "v2"], completion_fn)

    assert set(result["per_adapter"]) == {"v1", "v2"}
    assert result["prev"] == "v1"
    assert result["new"] == "v2"
    assert result["prev_score"] == result["per_adapter"]["v1"]
    assert result["new_score"] == result["per_adapter"]["v2"]
    assert result["delta"] == pytest.approx(result["new_score"] - result["prev_score"])
    assert result["improved"] is True
    assert result["per_adapter"]["v2"] == pytest.approx(1.0)
    assert result["metric"] == "rougeL_lcs_f1"


def test_run_eval_improved_false_when_new_is_not_better():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "fixed the null check bug" if adapter_id == "v1" else "unrelated"

    result = DE.run_eval(rows, ["v1", "v2"], completion_fn)
    assert result["improved"] is False
    assert result["delta"] <= 0


def test_run_eval_think_stripping_matches_bare_hypothesis():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn_bare(adapter_id, messages):
        return "fixed the null check bug"

    def completion_fn_think(adapter_id, messages):
        return "<think>\nsome internal reasoning about the parser\n</think>\n\nfixed the null check bug"

    bare = DE.run_eval(rows, ["v1"], completion_fn_bare)
    thinking = DE.run_eval(rows, ["v1"], completion_fn_think)
    assert bare["per_adapter"]["v1"] == pytest.approx(thinking["per_adapter"]["v1"])
    assert thinking["per_adapter"]["v1"] == pytest.approx(1.0)


def test_run_eval_no_coresidency_full_pass_per_adapter_before_next():
    rows = [_row("sha1", "diff1", "a"), _row("sha2", "diff2", "b")]
    calls: list[str] = []

    def completion_fn(adapter_id, messages):
        calls.append(adapter_id)
        return "x"

    DE.run_eval(rows, ["v1", "v2"], completion_fn)
    assert calls == ["v1", "v1", "v2", "v2"]


def test_run_eval_empty_heldout_returns_zeroed_scores_not_improved():
    result = DE.run_eval([], ["v1", "v2"], lambda a, m: "whatever")
    assert result["per_adapter"] == {"v1": 0.0, "v2": 0.0}
    assert result["prev_score"] == 0.0
    assert result["new_score"] == 0.0
    assert result["improved"] is False


# --- --mock CLI ----------------------------------------------------------------------


def test_mock_cli_prints_ok_line_and_returns_zero(capsys):
    rc = DE.main(["--mock"])
    assert rc == 0
    captured = capsys.readouterr()
    assert any(line.startswith("OK") for line in captured.out.splitlines())


def test_mock_cli_reports_improved_true(capsys):
    DE.main(["--mock"])
    captured = capsys.readouterr()
    ok_lines = [line for line in captured.out.splitlines() if line.startswith("OK")]
    assert ok_lines
    assert "improved=True" in ok_lines[0]


# --- measure_noise_floor_sync (260816-x4p noise-floor spec, Task 3) ------------------


def test_measure_noise_floor_sync_call_count_is_n_runs_times_rows():
    rows = [_row("sha1", "diff1", "truth one"), _row("sha2", "diff2", "truth two")]
    calls: list[str] = []

    def completion_fn(adapter_id, messages):
        calls.append(adapter_id)
        return "some completion text"

    result = DE.measure_noise_floor_sync(
        rows, "v1", completion_fn, n_runs=3, serving_config=_sample_serving_config()
    )

    assert len(calls) == 6  # n_runs(3) * len(rows)(2)
    assert all(a == "v1" for a in calls)
    assert result["n_runs"] == 3
    assert result["metric"] == "rougeL_lcs_f1"


# Renamed + changed (Task 2, deviation-tracked in SUMMARY): the record now
# has NINE fields (serving_config added). Renamed + changed again (Task 3):
# ELEVEN fields (scope + process_key added).
def test_measure_noise_floor_sync_returns_eleven_fields():
    rows = [_row("sha1", "diff1", "truth")]
    cfg = _sample_serving_config()

    def completion_fn(adapter_id, messages):
        return "some completion"

    result = DE.measure_noise_floor_sync(
        rows, "v1", completion_fn, n_runs=3, serving_config=cfg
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
    assert result["serving_config"] == cfg
    assert result["scope"] == DE.FLOOR_SCOPE_WITHIN_PROCESS
    assert result["process_key"] == DE.PROCESS_KEY


def test_measure_noise_floor_sync_shares_think_stripping_and_rouge_l_f1_path():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn_bare(adapter_id, messages):
        return "fixed the null check bug"

    def completion_fn_think(adapter_id, messages):
        return "<think>\nsome reasoning\n</think>\n\nfixed the null check bug"

    cfg = _sample_serving_config()
    bare = DE.measure_noise_floor_sync(rows, "v1", completion_fn_bare, n_runs=2, serving_config=cfg)
    thinking = DE.measure_noise_floor_sync(rows, "v1", completion_fn_think, n_runs=2, serving_config=cfg)

    assert bare["run_scores"] == pytest.approx(thinking["run_scores"])
    assert thinking["run_scores"][0] == pytest.approx(1.0)


def test_measure_noise_floor_sync_n_runs_below_two_raises_shared_exception():
    rows = [_row("sha1", "diff1", "truth")]

    def completion_fn(adapter_id, messages):
        return "whatever"

    with pytest.raises(DE.NoiseFloorNotMeasuredError):
        DE.measure_noise_floor_sync(
            rows, "v1", completion_fn, n_runs=1, serving_config=_sample_serving_config()
        )


def test_measure_noise_floor_sync_shared_exception_is_eval_harness_exception():
    from training import eval_harness

    assert DE.NoiseFloorNotMeasuredError is eval_harness.NoiseFloorNotMeasuredError


def test_measure_noise_floor_sync_identical_completions_flags_zero_reason():
    rows = [_row("sha1", "diff1", "truth")]

    def completion_fn(adapter_id, messages):
        return "always the same completion"

    result = DE.measure_noise_floor_sync(
        rows, "v1", completion_fn, n_runs=3, serving_config=_sample_serving_config()
    )

    assert result["floor_range"] == 0.0
    assert isinstance(result["floor_is_zero_reason"], str)
    assert result["floor_is_zero_reason"]
    assert len(result["run_scores"]) == 3


def test_measure_noise_floor_sync_requires_serving_config_kwarg():
    rows = [_row("sha1", "diff1", "truth")]

    def completion_fn(adapter_id, messages):
        return "whatever"

    with pytest.raises(TypeError):
        DE.measure_noise_floor_sync(rows, "v1", completion_fn, n_runs=3)


def test_measure_noise_floor_sync_malformed_serving_config_raises_zero_calls():
    rows = [_row("sha1", "diff1", "truth")]
    calls: list[str] = []

    def completion_fn(adapter_id, messages):
        calls.append(adapter_id)
        return "whatever"

    with pytest.raises(ValueError):
        DE.measure_noise_floor_sync(
            rows, "v1", completion_fn, n_runs=3, serving_config={"device": "cpu"}
        )
    assert calls == []  # zero completion_fn calls spent


# --- shared-object identity (Task 2, 260817-gjr) ---------------------------------------


def test_deterministic_eval_shares_serving_config_helpers_with_eval_harness():
    """The mechanical proof that the statistic-selection and config-match
    rules did not fork between the two modules."""
    from training import eval_harness

    assert DE.select_floor_value is eval_harness.select_floor_value
    assert DE.compare_serving_config is eval_harness.compare_serving_config
    assert DE.build_serving_config is eval_harness.build_serving_config


def test_deterministic_eval_shares_floor_scope_primitives_with_eval_harness():
    """The mechanical proof that scope tracking and combine_noise_floors
    did not fork between the two modules (Task 3)."""
    from training import eval_harness

    assert DE.FLOOR_SCOPE_WITHIN_PROCESS is eval_harness.FLOOR_SCOPE_WITHIN_PROCESS
    assert DE.FLOOR_SCOPE_CROSS_PROCESS is eval_harness.FLOOR_SCOPE_CROSS_PROCESS
    assert DE.PROCESS_KEY is eval_harness.PROCESS_KEY
    assert DE.combine_noise_floors is eval_harness.combine_noise_floors


# --- run_eval noise-floor wiring ------------------------------------------------------


# Changed (Task 2, deviation-tracked in SUMMARY): gains floor_statistic
# "stdev", a real floor_stdev, and a serving_config.
def _sync_floor_dict(floor_range: float = 0.0, metric: str = "rougeL_lcs_f1") -> dict:
    return {
        "baseline_id": "v1",
        "n_runs": 3,
        "run_scores": [0.5, 0.5, 0.5],
        "floor_range": floor_range,
        "floor_stdev": floor_range,
        "floor_statistic": "stdev",
        "floor_is_zero_reason": "all N run scores were identical",
        "metric": metric,
        "serving_config": _sample_serving_config(),
    }


def test_run_eval_without_noise_floor_param_is_purely_additive():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "fixed the null check bug" if adapter_id == "v2" else "unrelated"

    result = DE.run_eval(rows, ["v1", "v2"], completion_fn)

    assert result["noise_floor"] is None
    assert result["noise_floor_detail"] is None
    assert result["verdict"] == "not-measured"
    from training.eval_harness import format_noise_floor_note

    assert result["noise_floor_note"] == format_noise_floor_note(None)


def test_run_eval_with_matching_floor_metric_classifies_verdict():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "fixed the null check bug" if adapter_id == "v2" else "totally unrelated"

    floor = _sync_floor_dict(floor_range=0.0)
    result = DE.run_eval(
        rows, ["v1", "v2"], completion_fn, noise_floor=floor,
        serving_config=floor["serving_config"],
    )

    assert result["noise_floor"] == 0.0
    assert result["noise_floor_detail"] == floor
    assert result["verdict"] in {"improved", "regressed", "inconclusive-within-noise"}
    assert result["noise_floor_refused_reason"] is None


def test_run_eval_foreign_metric_floor_raises():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "fixed the null check bug"

    floor = _sync_floor_dict(metric="rougeL")  # the OTHER module's metric string
    with pytest.raises(DE.NoiseFloorNotMeasuredError):
        DE.run_eval(rows, ["v1", "v2"], completion_fn, noise_floor=floor)


def test_run_eval_config_mismatched_floor_downgrades_without_raising():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "fixed the null check bug" if adapter_id == "v2" else "totally unrelated"

    floor = _sync_floor_dict(floor_range=0.0)
    mismatched = _sample_serving_config(load_4bit=False)
    result = DE.run_eval(
        rows, ["v1", "v2"], completion_fn, noise_floor=floor, serving_config=mismatched
    )

    assert result["verdict"] == "not-measured"
    assert result["noise_floor"] is None
    assert result["noise_floor_detail"] is floor
    assert result["noise_floor_refused_reason"] is not None
    assert "load_4bit" in result["noise_floor_refused_reason"]
    assert result["improved"] is True


# --- --noise-floor CLI flag -----------------------------------------------------------


# Changed (Task 2, deviation-tracked in SUMMARY): floor_statistic assertion
# becomes "stdev"; also now checks the mock serving_config and the new
# noise_floor_refused_reason key.
def test_mock_cli_noise_floor_flag_measures_and_reports(capsys):
    rc = DE.main(["--mock", "--noise-floor", "3"])
    assert rc == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()

    d = json.loads(lines[0])
    det = d["noise_floor_detail"]
    assert len(det["run_scores"]) == 3
    assert det["floor_statistic"] == "stdev"
    assert det["metric"] == "rougeL_lcs_f1"
    assert isinstance(det["floor_is_zero_reason"], str) and det["floor_is_zero_reason"]
    assert set(det["serving_config"]) and det["serving_config"]["engine"] == "mock"
    assert d["verdict"] == "improved"
    assert d["noise_floor"] == 0.0
    assert d["noise_floor_refused_reason"] is None
    assert d["improved"] is True

    assert any(line.strip() == d["noise_floor_note"] for line in lines[1:])


def test_mock_cli_without_noise_floor_flag_is_not_measured(capsys):
    rc = DE.main(["--mock"])
    assert rc == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()

    d = json.loads(lines[0])
    assert d["verdict"] == "not-measured"
    assert d["noise_floor"] is None
    assert d["noise_floor_detail"] is None
    assert any(line.startswith("OK") for line in lines)
    assert any(line.strip() == d["noise_floor_note"] for line in lines[1:])


def test_mock_cli_env_var_measures_floor_without_flag(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "2")
    rc = DE.main(["--mock"])
    assert rc == 0
    captured = capsys.readouterr()
    d = json.loads(captured.out.splitlines()[0])
    assert d["noise_floor_detail"] is not None
    assert d["noise_floor_detail"]["n_runs"] == 2


def test_mock_cli_env_var_zero_disables_floor(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_EVAL_NOISE_FLOOR_N", "0")
    rc = DE.main(["--mock"])
    assert rc == 0
    captured = capsys.readouterr()
    d = json.loads(captured.out.splitlines()[0])
    assert d["verdict"] == "not-measured"
    assert d["noise_floor"] is None


# --- n_runs averaging (FIX 1, Task 1) ---------------------------------------------------


def test_run_eval_n_runs_averages_and_se_delta_verdict():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    # v1 (prev) answers wrong every run; v2 (new) answers exactly right every
    # run, so both arms' per-run scores are stable and se_delta collapses
    # toward 0 while delta stays a clean, large positive number.
    def completion_fn(adapter_id, messages):
        if adapter_id == "v1":
            return "totally unrelated guess text"
        return "fixed the null check bug"

    result = DE.run_eval(rows, ["v1", "v2"], completion_fn, n_runs=3)

    assert result["n_runs"] == 3
    assert result["single_draw"] is False
    assert result["se_delta"] is not None
    assert result["se_delta"] == pytest.approx(0.0, abs=1e-9)
    assert result["verdict"] == "improved"
    assert result["yardstick"] == DE.YARDSTICK_SE_DELTA
    assert result["per_adapter"]["v2"] == pytest.approx(1.0)


def test_run_eval_n_runs_call_order_full_pass_per_adapter_inside_each_run():
    rows = [_row("sha1", "diff1", "a"), _row("sha2", "diff2", "b")]
    calls: list[str] = []

    def completion_fn(adapter_id, messages):
        calls.append(adapter_id)
        return "x"

    DE.run_eval(rows, ["v1", "v2"], completion_fn, n_runs=2)

    # Within EACH run, adapter A finishes every row before adapter B starts
    # (the no-co-residency guarantee) -- never interleaved by row like
    # eval_harness.compare_adapters.
    assert calls == ["v1", "v1", "v2", "v2", "v1", "v1", "v2", "v2"]


def test_run_eval_single_draw_labelling_keys_present_when_no_n_runs():
    rows = [_row("sha1", "diff1", "fixed the null check bug")]

    def completion_fn(adapter_id, messages):
        return "totally unrelated" if adapter_id == "v1" else "fixed the null check bug"

    result = DE.run_eval(rows, ["v1", "v2"], completion_fn)

    assert result["n_runs"] == 1
    assert result["single_draw"] is True
    assert result["single_draw_warning"] == DE.SINGLE_DRAW_WARNING
    assert result["se_delta"] is None
    assert result["se_delta_independent"] is None
    assert result["run_deltas"] is None
    assert result["yardstick"] == DE.YARDSTICK_NONE


def test_deterministic_eval_shares_n_runs_primitives_with_eval_harness():
    """The mechanical proof that the pairing/SEM arithmetic did not fork
    between the two modules -- same pattern as
    test_deterministic_eval_shares_serving_config_helpers_with_eval_harness."""
    from training import eval_harness

    assert DE.summarize_paired_runs is eval_harness.summarize_paired_runs
    assert DE.YARDSTICK_SE_DELTA is eval_harness.YARDSTICK_SE_DELTA
    assert DE.YARDSTICK_NOISE_FLOOR is eval_harness.YARDSTICK_NOISE_FLOOR
    assert DE.YARDSTICK_NONE is eval_harness.YARDSTICK_NONE
    assert DE.SINGLE_DRAW_WARNING is eval_harness.SINGLE_DRAW_WARNING


# --- --n-runs CLI flag -------------------------------------------------------------------


def test_cli_n_runs_flag_averages_and_reports(capsys):
    rc = DE.main(["--mock", "--n-runs", "3"])
    assert rc == 0
    captured = capsys.readouterr()
    d = json.loads(captured.out.splitlines()[0])
    assert d["n_runs"] == 3
    assert d["single_draw"] is False
    assert d["se_delta"] is not None


def test_mock_cli_without_n_runs_prints_single_draw_warning(capsys):
    rc = DE.main(["--mock"])
    assert rc == 0
    captured = capsys.readouterr()
    assert DE.SINGLE_DRAW_WARNING in captured.out


# --- --serving-config CLI flag ----------------------------------------------------------


def test_cli_serving_config_accepted_reaches_record(capsys):
    rc = DE.main(
        [
            "--mock",
            "--noise-floor",
            "2",
            "--serving-config",
            '{"device":"cpu","dtype":"float32","load_4bit":false,"engine":"vllm"}',
        ]
    )
    assert rc == 0
    d = json.loads(capsys.readouterr().out.splitlines()[0])
    assert d["noise_floor_detail"]["serving_config"]["engine"] == "vllm"
    assert d["noise_floor_refused_reason"] is None
    assert d["verdict"] == "improved"


def test_cli_serving_config_unknown_key_exits_2_naming_key(capsys):
    rc = DE.main(
        [
            "--mock",
            "--noise-floor",
            "2",
            "--serving-config",
            '{"device":"cpu","dtype":"float32","load_4bit":false,'
            '"engine":"vllm","temperature":0.9}',
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "temperature" in (captured.out + captured.err)


def test_cli_serving_config_malformed_json_exits_2(capsys):
    rc = DE.main(["--mock", "--noise-floor", "2", "--serving-config", "not json"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "--serving-config" in (captured.out + captured.err)


def test_cli_serving_config_missing_required_key_exits_2_naming_key(capsys):
    rc = DE.main(
        [
            "--mock",
            "--noise-floor",
            "2",
            "--serving-config",
            '{"device":"cpu","dtype":"float32","load_4bit":false}',
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "engine" in (captured.out + captured.err)


def test_cli_non_mock_floor_without_serving_config_exits_2_before_generating(capsys):
    calls: list[str] = []
    import training.deterministic_eval as de_module

    original_call_sidecar = de_module._call_sidecar

    def spy_call_sidecar(*args, **kwargs):
        calls.append(args)
        return original_call_sidecar(*args, **kwargs)

    de_module._call_sidecar = spy_call_sidecar
    try:
        rc = DE.main(["--noise-floor", "3", "--prev", "a", "--new", "b"])
    finally:
        de_module._call_sidecar = original_call_sidecar

    assert rc == 2
    captured = capsys.readouterr()
    assert "--serving-config" in (captured.out + captured.err)
    assert calls == []  # never touched the network


# --- independence gate for this module -------------------------------------------------


def test_deterministic_eval_imports_no_scorer_or_stats_layer():
    # Source-based (not sys.modules-based): a sibling test module's real
    # ROUGE-L path (`test_eval_harness.py::test_real_rouge_l_scores_...`)
    # legitimately imports `evaluate` lazily when it IS installed, which
    # would poison a sys.modules snapshot taken later in the same pytest
    # process. Grepping this module's own source is immune to that
    # cross-test-file ordering effect and matches the existing
    # `test_eval_harness_does_not_import_training_reward` pattern.
    import inspect

    from training import deterministic_eval

    source = inspect.getsource(deterministic_eval)
    assert "import evaluate" not in source
    assert "import numpy" not in source
    assert "training.dataset_builder" not in source
    assert "training.codeweights_stats" not in source
