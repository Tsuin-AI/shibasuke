"""GPU-free tests for teacher_polish_gates.py (260915-q8i gates: pooling, I-6 SFT-REPRO, the
POLISH/NULL verdict ladder, per-check + word-count distribution, order, pin)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_polish_gates as tpg  # noqa: E402


# =============================================================================
# i6_sft_repro / worst_i6_state
# =============================================================================


def test_i6_sft_repro_pass_exact_on_identical_s_and_sha(monkeypatch):
    monkeypatch.setattr(tpg, "_completions_sha256", lambda result: "sha-a")
    local = {"aggregate": {"mean_s": 0.9274}}
    expected = {"mean_s": 0.9274, "completions_sha256": "sha-a"}
    result = tpg.i6_sft_repro(local, expected, sigma_eval_val=0.0163)
    assert result["state"] == "PASS-EXACT"


def test_i6_sft_repro_pass_drift_within_threshold(monkeypatch):
    monkeypatch.setattr(tpg, "_completions_sha256", lambda result: "different-sha")
    local = {"aggregate": {"mean_s": 0.9280}}
    expected = {"mean_s": 0.9274, "completions_sha256": "sha-a"}
    result = tpg.i6_sft_repro(local, expected, sigma_eval_val=0.0163)
    assert result["state"] == "PASS-DRIFT"


def test_i6_sft_repro_halts_outside_drift_band(monkeypatch):
    monkeypatch.setattr(tpg, "_completions_sha256", lambda result: "different-sha")
    local = {"aggregate": {"mean_s": 0.5}}
    expected = {"mean_s": 0.9274, "completions_sha256": "sha-a"}
    result = tpg.i6_sft_repro(local, expected, sigma_eval_val=0.0163)
    assert result["state"] == "HALT"


def test_worst_i6_state_prefers_halt_over_drift_over_exact():
    assert tpg.worst_i6_state(["PASS-EXACT", "HALT", "PASS-DRIFT"]) == "HALT"
    assert tpg.worst_i6_state(["PASS-EXACT", "PASS-DRIFT"]) == "PASS-DRIFT"
    assert tpg.worst_i6_state(["PASS-EXACT", "PASS-EXACT"]) == "PASS-EXACT"
    assert tpg.worst_i6_state([]) == "HALT"


# =============================================================================
# declare_arm_state
# =============================================================================


def test_declare_arm_state_polishes_when_arm_wins_and_guard_clear():
    scores = {"tsuin-s2": [0.97, 0.96], "tsuin-ada": [0.98, 0.97]}
    sftctl = {"tsuin-s2": [0.92, 0.91], "tsuin-ada": [0.93, 0.90]}
    state, res = tpg.declare_arm_state(
        "POOLED", "onpolicy", scores, rc_arm=0.99, sftctl_scores_by_box=sftctl, rc_sftctl=0.9896,
        se_pair_val=0.001, band_rc_val=0.05,
    )
    assert state == "POLISHES"
    assert res["winner"] == "onpolicy"


def test_declare_arm_state_polishes_trade_when_guard_breaks():
    scores = {"tsuin-s2": [0.97, 0.96], "tsuin-ada": [0.98, 0.97]}
    sftctl = {"tsuin-s2": [0.92, 0.91], "tsuin-ada": [0.93, 0.90]}
    state, _res = tpg.declare_arm_state(
        "POOLED", "onpolicy", scores, rc_arm=0.10, sftctl_scores_by_box=sftctl, rc_sftctl=0.9896,
        se_pair_val=0.001, band_rc_val=0.05,
    )
    assert state == "POLISHES-TRADE"


def test_declare_arm_state_degrades_when_sftctl_wins():
    scores = {"tsuin-s2": [0.10, 0.11], "tsuin-ada": [0.12, 0.13]}
    sftctl = {"tsuin-s2": [0.92, 0.91], "tsuin-ada": [0.93, 0.90]}
    state, res = tpg.declare_arm_state(
        "POOLED", "onpolicy", scores, rc_arm=0.99, sftctl_scores_by_box=sftctl, rc_sftctl=0.9896,
        se_pair_val=0.001, band_rc_val=0.05,
    )
    assert state == "DEGRADES"
    assert res["winner"] == "SFT-CONTROL"


def test_declare_arm_state_null_when_not_shown():
    scores = {"tsuin-s2": [0.921, 0.922], "tsuin-ada": [0.923, 0.924]}
    sftctl = {"tsuin-s2": [0.920, 0.921], "tsuin-ada": [0.922, 0.923]}
    state, _res = tpg.declare_arm_state(
        "POOLED", "onpolicy", scores, rc_arm=0.99, sftctl_scores_by_box=sftctl, rc_sftctl=0.9896,
        se_pair_val=0.05, band_rc_val=0.05,  # huge se_pair -> never reaches significance
    )
    assert state == "NULL"


# =============================================================================
# polish_verdict_from_declared (PR-15 ladder)
# =============================================================================


def test_verdict_halt_instrument_takes_precedence():
    arm_states = {"onpolicy": "POLISHES", "targeted": "DEGRADES", "anchor": "NULL", "gentle": "NULL"}
    v = tpg.polish_verdict_from_declared(arm_states, "[POOLED 4v4]", instrument_halted=True)
    assert v == "HALT-INSTRUMENT [POOLED 4v4]"


def test_verdict_single_polish():
    arm_states = {"onpolicy": "POLISHES", "targeted": "DEGRADES", "anchor": "NULL", "gentle": "NULL"}
    v = tpg.polish_verdict_from_declared(arm_states, "[POOLED 4v4]", instrument_halted=False)
    assert v == "onpolicy-POLISHES [POOLED 4v4]"


def test_verdict_multi_polish():
    arm_states = {"onpolicy": "POLISHES", "targeted": "POLISHES", "anchor": "NULL", "gentle": "DEGRADES"}
    v = tpg.polish_verdict_from_declared(arm_states, "[POOLED 4v4]", instrument_halted=False)
    assert v == "POLISH{onpolicy,targeted} [POOLED 4v4]"


def test_verdict_trades_when_no_polish():
    arm_states = {"onpolicy": "POLISHES-TRADE", "targeted": "DEGRADES", "anchor": "NULL", "gentle": "NULL"}
    v = tpg.polish_verdict_from_declared(arm_states, "[POOLED 4v4]", instrument_halted=False)
    assert v == "onpolicy-TRADES [POOLED 4v4]"


def test_verdict_null_is_pre_registered_default_with_census():
    arm_states = {"onpolicy": "DEGRADES", "targeted": "DEGRADES", "anchor": "DEGRADES", "gentle": "NULL"}
    v = tpg.polish_verdict_from_declared(arm_states, "[POOLED 4v4]", instrument_halted=False)
    assert v.startswith("NULL: SFT IS THE ENDPOINT")
    assert "[POOLED 4v4]" in v
    assert "3/4 DEGRADES" in v
    assert "1/4 NULL" in v


def test_verdict_stratified_mode_label_appears():
    arm_states = {"onpolicy": "NULL", "targeted": "NULL", "anchor": "NULL", "gentle": "NULL"}
    v = tpg.polish_verdict_from_declared(arm_states, "[STRATIFIED 2v2x2 -- lower power]", instrument_halted=False)
    assert "[STRATIFIED" in v


# =============================================================================
# compute_predictions (P1-P4)
# =============================================================================


def test_compute_predictions_returns_all_four_keys():
    lib_by_arm = {"onpolicy": 0.9, "targeted": 0.85, "anchor": 0.5, "gentle": 0.5, "sftctl": 0.66}
    scores_by_box = {
        "sftctl": {"tsuin-s2": [0.92, 0.91], "tsuin-ada": [0.93, 0.90]},
        "gentle": {"tsuin-s2": [0.92, 0.91], "tsuin-ada": [0.93, 0.90]},
        "onpolicy": {"tsuin-s2": [0.9], "tsuin-ada": [0.9]},
        "targeted": {"tsuin-s2": [0.9], "tsuin-ada": [0.9]},
        "anchor": {"tsuin-s2": [0.9], "tsuin-ada": [0.9]},
    }
    rc_mean = {"sftctl": 0.99, "onpolicy": 0.5, "targeted": 0.5, "anchor": 0.5, "gentle": 0.5}
    preds = tpg.compute_predictions(lib_by_arm, scores_by_box, rc_mean, band_rc_val=0.05, se_pair_val=0.01)
    assert set(preds) == {"P1", "P2", "P3", "P4"}
    assert preds["P1"] == "CONFIRMED"  # (0.9+0.85)/2=0.875 vs (0.5+0.5)/2=0.5, diff > band
    assert preds["P3"] == "CONFIRMED"  # gentle indistinguishable from sftctl
    assert preds["P4"] == "CONFIRMED"  # every arm's rc below sftctl's, all outside band


# =============================================================================
# word_count_distribution
# =============================================================================


def test_word_count_distribution_computes_mean_median_and_fractions():
    completions = [
        {"word_count": 100}, {"word_count": 150}, {"word_count": 165}, {"word_count": 210},
    ]
    dist = tpg.word_count_distribution(completions)
    assert dist["n"] == 4
    assert dist["mean_words"] == pytest.approx((100 + 150 + 165 + 210) / 4)
    assert dist["frac_under_120"] == pytest.approx(0.25)
    assert dist["frac_over_160"] == pytest.approx(0.5)
    assert dist["frac_over_200"] == pytest.approx(0.25)


def test_word_count_distribution_falls_back_to_counting_words_when_absent():
    completions = [{"processed": "one two three four"}]
    dist = tpg.word_count_distribution(completions)
    assert dist["n"] == 1
    assert dist["mean_words"] == 4.0


def test_word_count_distribution_empty():
    dist = tpg.word_count_distribution([])
    assert dist["n"] == 0
    assert dist["mean_words"] == 0.0


# =============================================================================
# check_order
# =============================================================================


def test_check_order_ok_when_sequence_correct():
    commits = [
        ("c1", "prereg(260915-q8i): first"),
        ("c2", "chore(260915-q8i): user approval of prereg abc"),
        ("c3", "result(260915-q8i): cross-box pooling decision -- POOLED"),
        ("c4", "result(260915-q8i): training result"),
    ]
    result = tpg.check_order(commits, training_result_shas=["c4"])
    assert result["ok"] is True
    assert result["violations"] == []


def test_check_order_fails_when_training_precedes_approval():
    commits = [
        ("c1", "prereg(260915-q8i): first"),
        ("c2", "result(260915-q8i): training result too early"),
        ("c3", "chore(260915-q8i): user approval of prereg abc"),
        ("c4", "result(260915-q8i): cross-box pooling decision -- POOLED"),
    ]
    result = tpg.check_order(commits, training_result_shas=["c2"])
    assert result["ok"] is False
    assert any("does not follow the approval commit" in v for v in result["violations"])


def test_check_order_fails_when_no_prereg_commit():
    commits = [("c1", "chore(260915-q8i): user approval of prereg abc")]
    result = tpg.check_order(commits, training_result_shas=[])
    assert result["ok"] is False
    assert any("no prereg" in v for v in result["violations"])


def test_check_order_fails_when_training_precedes_pooling():
    commits = [
        ("c1", "prereg(260915-q8i): first"),
        ("c2", "chore(260915-q8i): user approval of prereg abc"),
        ("c3", "result(260915-q8i): training result too early"),
        ("c4", "result(260915-q8i): cross-box pooling decision -- POOLED"),
    ]
    result = tpg.check_order(commits, training_result_shas=["c3"])
    assert result["ok"] is False
    assert any("does not follow the pooling-decision commit" in v for v in result["violations"])


def test_check_order_accepts_pooling_commit_identified_by_sha_alone():
    commits = [
        ("c1", "prereg(260915-q8i): first"),
        ("c2", "chore(260915-q8i): user approval of prereg abc"),
        ("c3", "result(260915-q8i): a differently-worded pooling commit"),
        ("c4", "result(260915-q8i): training result"),
    ]
    result = tpg.check_order(commits, training_result_shas=["c4"], pooling_commit_shas=["c3"])
    assert result["ok"] is True


# =============================================================================
# verdict --check / per-check --check reproduce a synthetic two-box results dir byte-identically
# =============================================================================


def _write_result(path: Path, host: str, mean_s: float, rc: float, lib: float, completions=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "config": {"host": host},
        "aggregate": {
            "mean_s": mean_s,
            "guard_rates": {"rewrites_clean": rc},
            "marker_rates": {"length_in_band": lib},
        },
        "completions": completions or [],
    }), encoding="utf-8")


def _build_synthetic_results_dir(tmp_path):
    results_dir = tmp_path / "results"
    boxes_seeds = {"tsuin-s2": [11, 12], "tsuin-ada": [13, 14]}
    names = {"sftctl": 0.92, "onpolicy": 0.99, "targeted": 0.5, "anchor": 0.5, "gentle": 0.5}
    for box, seeds in boxes_seeds.items():
        for seed in seeds:
            for name, base_s in names.items():
                _write_result(
                    results_dir / box / f"{name}-s{seed}-seed101.json", host=box,
                    mean_s=base_s, rc=0.99 if name != "onpolicy" else 0.99, lib=0.7,
                    completions=[{"word_count": 150}],
                )
        for eval_seed in ((101, 102, 103) if box == "tsuin-s2" else (104, 105, 106)):
            _write_result(results_dir / box / f"stock-seed{eval_seed}.json", host=box, mean_s=0.33, rc=0.9, lib=0.5)
            _write_result(results_dir / box / f"posctrl-seed{eval_seed}.json", host=box, mean_s=0.71, rc=0.9, lib=0.5)
    return results_dir


def _synthetic_prereg():
    return {
        "boxes": {"tsuin-s2": [11, 12], "tsuin-ada": [13, 14]},
        "anchor_eval_seeds": {"tsuin-s2": [101, 102, 103], "tsuin-ada": [104, 105, 106]},
    }


def test_verdict_check_reproduces_synthetic_results_byte_identically(tmp_path):
    results_dir = _build_synthetic_results_dir(tmp_path)
    prereg = _synthetic_prereg()
    prereg_path = tmp_path / "q8i-prereg.json"
    prereg_path.write_text(json.dumps(prereg))
    pooling = {"mode": "POOLED"}
    pooling_path = tmp_path / "q8i-pooling.json"
    pooling_path.write_text(json.dumps(pooling))

    gates_path = tmp_path / "q8i-gates.json"
    args = type("A", (), dict(
        prereg=str(prereg_path), results_dir=str(results_dir), pooling=str(pooling_path),
        gates=str(gates_path), check=False,
    ))()
    assert tpg.cmd_verdict(args) == 0
    report = json.loads(gates_path.read_text())
    assert report["verdict"].startswith("onpolicy-POLISHES") or "NULL" in report["verdict"] or "onpolicy" in report["verdict"]

    args_check = type("A", (), dict(
        prereg=str(prereg_path), results_dir=str(results_dir), pooling=str(pooling_path),
        gates=str(gates_path), check=True,
    ))()
    assert tpg.cmd_verdict(args_check) == 0


def test_per_check_check_reproduces_synthetic_dir_byte_identically(tmp_path):
    results_dir = tmp_path / "per-check-results"
    arm_dir = results_dir / "onpolicy"
    _write_result(arm_dir / "onpolicy-s11-seed101.json", host="tsuin-s2", mean_s=0.9, rc=0.99, lib=0.7,
                  completions=[{"word_count": 140}, {"word_count": 210}])
    out_path = tmp_path / "q8i-per-check.json"
    args = type("A", (), dict(results_dir=str(results_dir), out=str(out_path), check=False))()
    assert tpg.cmd_per_check(args) == 0
    report = json.loads(out_path.read_text())
    assert "onpolicy" in report
    assert report["onpolicy"]["word_count_distribution"]["n"] == 2

    args_check = type("A", (), dict(results_dir=str(results_dir), out=str(out_path), check=True))()
    assert tpg.cmd_per_check(args_check) == 0


# =============================================================================
# host assertions
# =============================================================================


def test_assert_train_result_host_exits_3_on_mismatch():
    with pytest.raises(SystemExit) as exc_info:
        tpg.assert_train_result_host(13, "tsuin-s2")  # 13 lives on ada
    assert exc_info.value.code == 3


def test_assert_anchor_host_exits_3_on_mismatch():
    with pytest.raises(SystemExit) as exc_info:
        tpg.assert_anchor_host(104, "tsuin-s2")  # 104 lives on ada
    assert exc_info.value.code == 3


def test_assert_train_result_host_passes_on_match():
    tpg.assert_train_result_host(11, "tsuin-s2")  # must not raise
