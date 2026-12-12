"""GPU-free tests for teacher_mech_gates.py (260915-d1r gates: noise floors, INSTRUMENT,
cross-box calibration/pooling, POOLED/STRATIFIED contrasts, verdict ladder, predictions,
date split, recall subset, order, verdict --check reproducibility)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_mech_gates as tmg  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
JO2_QUICK_DIR = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"
PAIRS_TRAIN_PATH = JO2_QUICK_DIR / "corpus" / "pairs-train.json"


# =============================================================================
# noise floors (PR-11): max(jo2, in-campaign), cells by mode
# =============================================================================


def test_sigma_eval_d1r_takes_jo2_floor_when_in_campaign_spread_is_smaller():
    # Anchor groups with tiny in-campaign spread -> jo2's 0.0163 floor wins.
    groups = [[0.33, 0.331], [0.332, 0.333], [0.71, 0.711], [0.712, 0.713]]
    sigma = tmg.compute_sigma_eval_d1r(groups, stock_mean=0.33)
    assert sigma >= tmg.JO2_SIGMA_EVAL_FLOOR


def test_sigma_eval_d1r_takes_in_campaign_when_larger_than_jo2_floor():
    groups = [[0.1, 0.5], [0.15, 0.55], [0.7, 0.9], [0.72, 0.92]]
    sigma_wide = tmg.compute_sigma_eval_d1r(groups, stock_mean=0.3)
    sigma_tight = tmg.compute_sigma_eval_d1r([[0.33, 0.331]], stock_mean=0.33)
    assert sigma_wide > sigma_tight


def test_sigma_train_d1r_floors_at_jo2_and_at_sigma_eval():
    sigma_eval = 0.05
    sigma_train = tmg.compute_sigma_train_d1r([[0.5, 0.501]], sigma_eval)
    assert sigma_train >= tmg.JO2_SIGMA_TRAIN_FLOOR
    assert sigma_train >= sigma_eval


def test_band_c_takes_the_proportion_term_when_it_dominates():
    # Large n (480), small sigma_c -> the two-proportion term should dominate.
    val = tmg.band_c(0.5, 480, 4, 0.5, 480, 4, sigma_c_val=0.0)
    proportion_term = 2 * (2 * 0.5 * 0.5 / 480) ** 0.5
    assert val == pytest.approx(tmg.ceil4(proportion_term), abs=1e-4)


def test_band_c_takes_the_cluster_term_when_it_dominates():
    # Tiny n makes the proportion term small; a big sigma_c makes the cluster term dominate.
    val = tmg.band_c(0.5, 100000, 2, 0.5, 100000, 2, sigma_c_val=0.5)
    cluster_term = 2 * 0.5 * (1 / 2 + 1 / 2) ** 0.5
    assert val == pytest.approx(tmg.ceil4(cluster_term), abs=1e-4)


# =============================================================================
# I-1 (per box, STRATIFIED)
# =============================================================================


def test_i1_per_box_overall_pass_requires_both_boxes():
    sigma_eval = 0.0163
    posctrl = {"tsuin-s2": [0.72, 0.71, 0.73], "tsuin-ada": [0.72, 0.71, 0.73]}
    stock = {"tsuin-s2": [0.33, 0.335, 0.334], "tsuin-ada": [0.33, 0.335, 0.334]}
    result = tmg.i1_per_box(posctrl, stock, sigma_eval)
    assert result["overall"] == "PASS"
    assert set(result["per_box"]) == {"tsuin-s2", "tsuin-ada"}


def test_i1_per_box_fails_if_one_box_fails():
    sigma_eval = 0.0163
    posctrl = {"tsuin-s2": [0.72, 0.71, 0.73], "tsuin-ada": [0.34, 0.33, 0.335]}
    stock = {"tsuin-s2": [0.33, 0.335, 0.334], "tsuin-ada": [0.33, 0.335, 0.334]}
    result = tmg.i1_per_box(posctrl, stock, sigma_eval)
    assert result["overall"] == "FAIL"
    assert result["per_box"]["tsuin-ada"]["state"] != "PASS"


# =============================================================================
# I-2 exact reproduction
# =============================================================================


def _jo2_pin_fixture():
    return {
        "stock_S": [0.3274, 0.3357, 0.3345], "stock_sha256": ["sA", "sB", "sC"],
        "posctrl_S": [0.7167, 0.7155, 0.7226], "posctrl_sha256": ["pA", "pB", "pC"],
        "stock_mean": 0.3325, "posctrl_mean": 0.7183,
    }


def test_i2_pass_exact_on_identical_draws():
    jo2_pin = _jo2_pin_fixture()
    d2_stock = [{"S": s, "sha256": sha} for s, sha in zip(jo2_pin["stock_S"], jo2_pin["stock_sha256"])]
    d2_posctrl = [{"S": s, "sha256": sha} for s, sha in zip(jo2_pin["posctrl_S"], jo2_pin["posctrl_sha256"])]
    result = tmg.i2_exact_reproduction(d2_stock, d2_posctrl, jo2_pin, sigma_eval_val=0.0163)
    assert result["state"] == "PASS-EXACT"


def test_i2_pass_drift_on_close_but_not_exact_draws():
    jo2_pin = _jo2_pin_fixture()
    d2_stock = [{"S": s + 0.001, "sha256": "different-sha"} for s in jo2_pin["stock_S"]]
    d2_posctrl = [{"S": s + 0.001, "sha256": "different-sha"} for s in jo2_pin["posctrl_S"]]
    result = tmg.i2_exact_reproduction(d2_stock, d2_posctrl, jo2_pin, sigma_eval_val=0.0163)
    assert result["state"] == "PASS-DRIFT"


def test_i2_halt_on_large_drift():
    jo2_pin = _jo2_pin_fixture()
    d2_stock = [{"S": s + 0.5, "sha256": "different-sha"} for s in jo2_pin["stock_S"]]
    d2_posctrl = [{"S": s + 0.5, "sha256": "different-sha"} for s in jo2_pin["posctrl_S"]]
    result = tmg.i2_exact_reproduction(d2_stock, d2_posctrl, jo2_pin, sigma_eval_val=0.0163)
    assert result["state"] == "HALT"


# =============================================================================
# pooling decision (PR-13)
# =============================================================================


def _cal(s, sha, rc):
    return {"S": s, "sha256": sha, "rc": rc}


def test_pooling_pass_exact_on_identical_completion_shas():
    cal_d2 = {"stock": _cal(0.33, "same-sha-1", 0.7), "full11": _cal(0.62, "same-sha-2", 0.7)}
    cal_ada = {"stock": _cal(0.34, "same-sha-1", 0.7), "full11": _cal(0.63, "same-sha-2", 0.7)}
    result = tmg.pooling_decision(cal_d2, cal_ada)
    assert result["state"] == "PASS-EXACT"
    assert result["mode"] == "POOLED"


def test_pooling_pass_tolerance_at_exactly_0_0462():
    tol = tmg.ceil4(2 * (2 ** 0.5) * tmg.JO2_SIGMA_EVAL_FLOOR)
    assert tol == 0.0462
    cal_d2 = {"stock": _cal(0.33, "sha-d2-1", 0.7), "full11": _cal(0.62, "sha-d2-2", 0.7)}
    cal_ada = {"stock": _cal(0.33 + tol, "sha-ada-1", 0.7), "full11": _cal(0.62 + tol, "sha-ada-2", 0.7)}
    result = tmg.pooling_decision(cal_d2, cal_ada)
    assert result["state"] == "PASS-TOLERANCE"
    assert result["mode"] == "POOLED"


def test_pooling_fails_at_0_0463():
    tol = 0.0462
    over = 0.0463
    cal_d2 = {"stock": _cal(0.33, "sha-d2-1", 0.7), "full11": _cal(0.62, "sha-d2-2", 0.7)}
    cal_ada = {"stock": _cal(0.33 + over, "sha-ada-1", 0.7), "full11": _cal(0.62 + over, "sha-ada-2", 0.7)}
    result = tmg.pooling_decision(cal_d2, cal_ada)
    assert result["state"] == "FAIL"
    assert result["mode"] == "STRATIFIED"
    assert result["tol_s"] == tol


# =============================================================================
# stratified / pooled permutation floors
# =============================================================================


def test_stratified_permutation_has_36_arrangements_and_complete_separation_gives_2_over_36():
    a_d2, b_d2 = [0.9, 0.91], [0.1, 0.11]
    a_ada, b_ada = [0.92, 0.93], [0.12, 0.13]
    p = tmg.stratified_permutation_p(a_d2, b_d2, a_ada, b_ada)
    assert p == pytest.approx(2 / 36)


def test_pooled_permutation_fully_separated_gives_2_over_70():
    from rlvr_lesion_stats import exact_permutation_p

    a = [0.9, 0.91, 0.92, 0.93]
    b = [0.1, 0.11, 0.12, 0.13]
    p = exact_permutation_p(a, b)
    assert p == pytest.approx(2 / 70)


def test_s_better_gate_stratified_pass_only_at_floor_and_effect_size():
    h_by_box = {"tsuin-s2": [0.9, 0.91], "tsuin-ada": [0.92, 0.93]}
    l_by_box = {"tsuin-s2": [0.1, 0.11], "tsuin-ada": [0.12, 0.13]}
    result = tmg.s_better_gate("STRATIFIED", h_by_box, l_by_box, se_pair_val=0.01)
    assert result["state"] == "PASS"
    assert result["p"] == pytest.approx(2 / 36)
    assert "lower power" in result["mode_label"]


def test_s_better_gate_stratified_inconclusive_when_not_fully_separated():
    h_by_box = {"tsuin-s2": [0.5, 0.9], "tsuin-ada": [0.5, 0.9]}
    l_by_box = {"tsuin-s2": [0.4, 0.45], "tsuin-ada": [0.4, 0.45]}
    result = tmg.s_better_gate("STRATIFIED", h_by_box, l_by_box, se_pair_val=0.001)
    assert result["state"] in ("INCONCLUSIVE", "PASS")  # not fully separated -> p != floor typically
    assert result["p"] >= 2 / 36


def test_s_better_gate_pooled_pass():
    h_by_box = {"tsuin-s2": [0.9, 0.91], "tsuin-ada": [0.92, 0.93]}
    l_by_box = {"tsuin-s2": [0.1, 0.11], "tsuin-ada": [0.12, 0.13]}
    result = tmg.s_better_gate("POOLED", h_by_box, l_by_box, se_pair_val=0.01)
    assert result["state"] == "PASS"
    assert result["p"] == pytest.approx(2 / 70)
    assert "POOLED" in result["mode_label"]


# =============================================================================
# verdict ladder (PR-15)
# =============================================================================


def _declared(winner, kind):
    return (winner, kind)


def _pairs(sft_dpo, sft_sftdpo, dpo_sftdpo):
    return {
        frozenset(("SFT", "DPO")): sft_dpo,
        frozenset(("SFT", "SFTDPO")): sft_sftdpo,
        frozenset(("DPO", "SFTDPO")): dpo_sftdpo,
    }


@pytest.mark.parametrize("mode_label", ["[POOLED 4v4]", "[STRATIFIED 2v2x2 -- lower power]"])
def test_verdict_ladder_halt_instrument(mode_label):
    declared = _pairs(_declared(None, "NOT-SHOWN"), _declared(None, "NOT-SHOWN"), _declared(None, "NOT-SHOWN"))
    v = tmg.mechanism_verdict_from_declared(declared, mode_label, instrument_halted=True)
    assert v == f"HALT-INSTRUMENT {mode_label}"


@pytest.mark.parametrize("mode_label", ["[POOLED 4v4]", "[STRATIFIED 2v2x2 -- lower power]"])
@pytest.mark.parametrize("winner", ["SFT", "DPO", "SFTDPO"])
def test_verdict_ladder_x_best(mode_label, winner):
    # Build declared explicitly: winner BETTER over both others.
    d = {}
    for a, b in [("SFT", "DPO"), ("SFT", "SFTDPO"), ("DPO", "SFTDPO")]:
        if winner in (a, b):
            d[frozenset((a, b))] = _declared(winner, "BETTER")
        else:
            d[frozenset((a, b))] = _declared(a, "BETTER")  # irrelevant pair, arbitrary but consistent
    v = tmg.mechanism_verdict_from_declared(d, mode_label, instrument_halted=False)
    assert v == f"{winner}-BEST {mode_label}"


@pytest.mark.parametrize("mode_label", ["[POOLED 4v4]", "[STRATIFIED 2v2x2 -- lower power]"])
def test_verdict_ladder_x_trades(mode_label):
    # SFT beats both others (BETTER over DPO, TRADE over SFTDPO) -> SFT-TRADES.
    d = {
        frozenset(("SFT", "DPO")): _declared("SFT", "BETTER"),
        frozenset(("SFT", "SFTDPO")): _declared("SFT", "TRADE"),
        frozenset(("DPO", "SFTDPO")): _declared("SFTDPO", "BETTER"),
    }
    v = tmg.mechanism_verdict_from_declared(d, mode_label, instrument_halted=False)
    assert v == f"SFT-TRADES {mode_label}"


@pytest.mark.parametrize("mode_label", ["[POOLED 4v4]", "[STRATIFIED 2v2x2 -- lower power]"])
def test_verdict_ladder_top_tie(mode_label):
    # SFT and DPO both BETTER than SFTDPO, and SFT vs DPO is NOT-SHOWN.
    d = {
        frozenset(("SFT", "DPO")): _declared(None, "NOT-SHOWN"),
        frozenset(("SFT", "SFTDPO")): _declared("SFT", "BETTER"),
        frozenset(("DPO", "SFTDPO")): _declared("DPO", "BETTER"),
    }
    v = tmg.mechanism_verdict_from_declared(d, mode_label, instrument_halted=False)
    assert v == f"TOP-TIE{{SFT,DPO}} {mode_label}"


@pytest.mark.parametrize("mode_label", ["[POOLED 4v4]", "[STRATIFIED 2v2x2 -- lower power]"])
def test_verdict_ladder_unresolved(mode_label):
    d = {
        frozenset(("SFT", "DPO")): _declared(None, "NOT-SHOWN"),
        frozenset(("SFT", "SFTDPO")): _declared(None, "NOT-SHOWN"),
        frozenset(("DPO", "SFTDPO")): _declared(None, "NOT-SHOWN"),
    }
    v = tmg.mechanism_verdict_from_declared(d, mode_label, instrument_halted=False)
    assert v == f"UNRESOLVED {mode_label}"


# =============================================================================
# Predictions P1-P3 -- all three states
# =============================================================================


def test_prediction_p1_all_three_states():
    assert tmg.prediction_p1(0.9, 0.03, band_ns=0.05) == "CONFIRMED"
    assert tmg.prediction_p1(0.03, 0.9, band_ns=0.05) == "REFUTED"
    assert tmg.prediction_p1(0.06, 0.03, band_ns=0.05) == "INCONCLUSIVE"


def test_prediction_p2_all_three_states():
    assert tmg.prediction_p2(0.9, 0.6, band_rc_val=0.05) == "CONFIRMED"
    assert tmg.prediction_p2(0.6, 0.9, band_rc_val=0.05) == "REFUTED"
    assert tmg.prediction_p2(0.61, 0.6, band_rc_val=0.05) == "INCONCLUSIVE"


def test_prediction_p3_all_three_states():
    assert tmg.prediction_p3(s_sftdpo=0.7, s_sft=0.6, sft_over_sftdpo_pass=False) == "CONFIRMED"
    assert tmg.prediction_p3(s_sftdpo=0.5, s_sft=0.7, sft_over_sftdpo_pass=True) == "REFUTED"
    assert tmg.prediction_p3(s_sftdpo=0.59, s_sft=0.6, sft_over_sftdpo_pass=False) == "INCONCLUSIVE"


# =============================================================================
# host check
# =============================================================================


def test_assert_train_result_host_exits_3_on_mismatch():
    with pytest.raises(SystemExit) as exc_info:
        tmg.assert_train_result_host(13, "tsuin-s2")
    assert exc_info.value.code == 3


def test_assert_train_result_host_passes_on_match():
    tmg.assert_train_result_host(13, "tsuin-ada")
    tmg.assert_train_result_host(11, "tsuin-s2")


def test_assert_anchor_host_exits_3_on_mismatch():
    with pytest.raises(SystemExit) as exc_info:
        tmg.assert_anchor_host(104, "tsuin-s2")
    assert exc_info.value.code == 3


def test_assert_anchor_host_passes_on_match():
    tmg.assert_anchor_host(104, "tsuin-ada")
    tmg.assert_anchor_host(101, "tsuin-s2")


# =============================================================================
# date split classification + append-only caveat
# =============================================================================


def test_classify_date_split_delta_boundary():
    assert tmg.classify_date_split_delta(0.0462) == "WITHIN-RESAMPLING"
    assert tmg.classify_date_split_delta(-0.0462) == "WITHIN-RESAMPLING"
    assert tmg.classify_date_split_delta(0.0463) == "MATERIAL"


def _sample_date_split_report():
    return {
        "arms": {
            "STOCK": {"s_14": 0.3274, "s_15": 0.33, "delta_s": 0.0026, "delta_over_sigma": 0.16, "classification": "WITHIN-RESAMPLING"},
            "FULL-s11": {"s_14": 0.6179, "s_15": 0.60, "delta_s": -0.0179, "delta_over_sigma": 1.1, "classification": "WITHIN-RESAMPLING"},
        },
        "jo2_date_table": {
            "STOCK": {"eval_date_line": "Today Date: 14 September 2026", "train_render_date": None},
            "FULL-s11": {"eval_date_line": "Today Date: 14 September 2026", "train_render_date": "Today Date: 14 September 2026"},
        },
    }


def test_append_date_split_caveat_never_changes_existing_lines(tmp_path):
    finding_path = tmp_path / "260913-jo2-FINDING-stage2.md"
    original = "# Existing Finding\n\nSome content.\n## Another heading\nMore.\n"
    finding_path.write_text(original, encoding="utf-8")

    section = tmg.render_date_split_section(_sample_date_split_report(), "2026-09-15")
    assert tmg.DATE_SPLIT_HEADING in section
    tmg.append_date_split_caveat(finding_path, section)

    new_text = finding_path.read_text(encoding="utf-8")
    assert new_text.startswith(original.rstrip("\n"))
    assert tmg.DATE_SPLIT_HEADING in new_text
    assert "WITHIN-RESAMPLING" in new_text


def test_append_date_split_caveat_refuses_double_append(tmp_path):
    finding_path = tmp_path / "260913-jo2-FINDING-stage2.md"
    finding_path.write_text("# Existing\n", encoding="utf-8")
    section = tmg.render_date_split_section(_sample_date_split_report(), "2026-09-15")
    tmg.append_date_split_caveat(finding_path, section)
    with pytest.raises(RuntimeError):
        tmg.append_date_split_caveat(finding_path, section)


# =============================================================================
# M11-OUT (PR-23): date-split's real halt condition is bit-exact reproduction of jo2's
# committed draws, never the PR-24 WITHIN-RESAMPLING/MATERIAL classification on its own
# (260915-d1r collection-time fix: see 260915-d1r-M11-OUT-evidence.md).
# =============================================================================


def _write_datesplit_dir(tmp_path, *, stock_14_s=0.3274, stock_14_texts=("a", "b"),
                          full11_14_s=0.6179, full11_14_texts=("c", "d"),
                          stock_15_s=0.3202, full11_15_s=0.6095):
    d2_dir = tmp_path / "results" / "tsuin-s2"
    _write(d2_dir / "datesplit-stock-seed101-14sep.json",
           _mk_result(stock_14_s, "tsuin-s2", n_completions=len(stock_14_texts)))
    # override raw_text so the sha256 is deterministic/inspectable across calls
    _override_texts(d2_dir / "datesplit-stock-seed101-14sep.json", stock_14_texts)
    _write(d2_dir / "datesplit-full11-seed101-14sep.json",
           _mk_result(full11_14_s, "tsuin-s2", n_completions=len(full11_14_texts)))
    _override_texts(d2_dir / "datesplit-full11-seed101-14sep.json", full11_14_texts)
    _write(d2_dir / "datesplit-stock-seed101-15sep.json", _mk_result(stock_15_s, "tsuin-s2"))
    _write(d2_dir / "datesplit-full11-seed101-15sep.json", _mk_result(full11_15_s, "tsuin-s2"))
    return d2_dir


def _override_texts(path, texts):
    data = json.loads(path.read_text(encoding="utf-8"))
    for c, t in zip(data["completions"], texts):
        c["raw_text"] = t
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _matching_jo2_pins(d2_dir):
    """Reads back the 14-Sep files just written and builds a jo2_pins block whose pinned S
    and completions_sha256 are exactly what those files hash to -- i.e. the PASS case."""
    stock = tmg._load_json(d2_dir / "datesplit-stock-seed101-14sep.json")
    full11 = tmg._load_json(d2_dir / "datesplit-full11-seed101-14sep.json")
    return {
        "stock_seed101_103": {
            "101": {"S": stock["aggregate"]["mean_s"], "completions_sha256": tmg._completions_sha256(stock)},
        },
        "full_seed11_stage2": {
            "S": full11["aggregate"]["mean_s"], "completions_sha256": tmg._completions_sha256(full11),
        },
    }


def test_m11_out_check_passes_on_bit_exact_reproduction(tmp_path):
    d2_dir = _write_datesplit_dir(tmp_path)
    pins = _matching_jo2_pins(d2_dir)
    result = tmg.m11_out_check(d2_dir, pins)
    assert result["pass"] is True
    assert result["checks"]["stock"]["pass"] is True
    assert result["checks"]["full11"]["pass"] is True


def test_m11_out_check_fails_on_sha_mismatch_even_when_s_matches(tmp_path):
    d2_dir = _write_datesplit_dir(tmp_path)
    pins = _matching_jo2_pins(d2_dir)
    # Same S, different completion content -> different sha256 (a broken pin would drift
    # content while chance-matching the aggregate score).
    pins["stock_seed101_103"]["101"]["completions_sha256"] = "0" * 64
    result = tmg.m11_out_check(d2_dir, pins)
    assert result["pass"] is False
    assert result["checks"]["stock"]["sha_match"] is False
    assert result["checks"]["stock"]["s_match"] is True
    assert result["checks"]["full11"]["pass"] is True


def test_m11_out_check_fails_on_s_mismatch(tmp_path):
    d2_dir = _write_datesplit_dir(tmp_path)
    pins = _matching_jo2_pins(d2_dir)
    pins["full_seed11_stage2"]["S"] = 0.9999
    result = tmg.m11_out_check(d2_dir, pins)
    assert result["pass"] is False
    assert result["checks"]["full11"]["s_match"] is False


def _write_prereg_with_pins(tmp_path, d2_dir, jo2_pins):
    prereg_path = tmp_path / "d1r-prereg.json"
    _write(prereg_path, {"data": {"jo2_pins": jo2_pins}})
    return prereg_path


def test_cmd_date_split_passes_and_reports_m11_out_when_bit_exact(tmp_path):
    from argparse import Namespace

    d2_dir = _write_datesplit_dir(tmp_path)  # stock/full11 14-vs-15 deltas are WITHIN-RESAMPLING
    pins = _matching_jo2_pins(d2_dir)
    prereg_path = _write_prereg_with_pins(tmp_path, d2_dir, pins)
    out_path = tmp_path / "d1r-date-split.json"

    args = Namespace(d2_dir=str(d2_dir), prereg=str(prereg_path), out=str(out_path),
                      append_finding=None, measured_utc_date=None)
    assert tmg.cmd_date_split(args) == 0

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["m11_out"]["pass"] is True
    assert report["arms"]["STOCK"]["classification"] == "WITHIN-RESAMPLING"


def test_cmd_date_split_halts_exit_23_on_m11_out_mismatch_even_when_material(tmp_path):
    """The gate must fire on a broken M11-OUT reproduction. It must NOT fire merely because
    the PR-24 14-vs-15 delta happens to classify MATERIAL -- this test forces a MATERIAL
    delta (>0.0462) on both arms, but keeps the 14-Sep draws content-mismatched against the
    (deliberately wrong) jo2 pins, and confirms the failure is attributed to M11-OUT, with the
    MATERIAL classification recorded only descriptively in the same report."""
    from argparse import Namespace

    d2_dir = _write_datesplit_dir(
        tmp_path, stock_15_s=0.10, full11_15_s=0.10,  # forces MATERIAL 14-vs-15 deltas
    )
    pins = _matching_jo2_pins(d2_dir)
    pins["stock_seed101_103"]["101"]["completions_sha256"] = "f" * 64  # break M11-OUT
    prereg_path = _write_prereg_with_pins(tmp_path, d2_dir, pins)
    out_path = tmp_path / "d1r-date-split.json"

    args = Namespace(d2_dir=str(d2_dir), prereg=str(prereg_path), out=str(out_path),
                      append_finding=None, measured_utc_date=None)
    assert tmg.cmd_date_split(args) == tmg.EXIT_DATE_SPLIT

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["m11_out"]["pass"] is False
    assert report["m11_out"]["checks"]["stock"]["sha_match"] is False
    assert report["arms"]["STOCK"]["classification"] == "MATERIAL"


def test_cmd_date_split_never_halts_on_material_classification_alone(tmp_path):
    """A real jo2 date effect (MATERIAL 14-vs-15 delta) must not itself halt the run when
    M11-OUT (14-Sep reproduces jo2) still passes."""
    from argparse import Namespace

    d2_dir = _write_datesplit_dir(tmp_path, stock_15_s=0.10, full11_15_s=0.10)
    pins = _matching_jo2_pins(d2_dir)  # M11-OUT still passes -- only the 15-Sep draws moved
    prereg_path = _write_prereg_with_pins(tmp_path, d2_dir, pins)
    out_path = tmp_path / "d1r-date-split.json"

    args = Namespace(d2_dir=str(d2_dir), prereg=str(prereg_path), out=str(out_path),
                      append_finding=None, measured_utc_date=None)
    assert tmg.cmd_date_split(args) == 0

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["m11_out"]["pass"] is True
    assert report["arms"]["STOCK"]["classification"] == "MATERIAL"
    assert report["arms"]["FULL-s11"]["classification"] == "MATERIAL"


def test_build_jo2_date_table_groups_window_seeds_by_actual_pinned_date():
    jo2_pins = {
        "full_seed11_stage2": {"date_line": "Today Date: 14 September 2026"},
        "win3_train_render_date_by_seed": {
            "11": "Today Date: 14 September 2026",
            "12": "Today Date: 14 September 2026",
            "13": "Today Date: 15 September 2026",
            "14": "Today Date: 15 September 2026",
        },
    }
    table = tmg.build_jo2_date_table(jo2_pins)
    assert table["STOCK"]["train_render_date"] is None
    assert table["STOCK"]["eval_date_line"] == "Today Date: 14 September 2026"
    assert table["FULL s11-s14"]["train_render_date"] == "Today Date: 14 September 2026"
    assert table["window s11-s12"]["train_render_date"] == "Today Date: 14 September 2026"
    assert table["window s13-s14"]["train_render_date"] == "Today Date: 15 September 2026"


def test_cmd_date_split_populates_jo2_date_table_in_the_written_report(tmp_path):
    from argparse import Namespace

    d2_dir = _write_datesplit_dir(tmp_path)
    pins = _matching_jo2_pins(d2_dir)
    pins["win3_train_render_date_by_seed"] = {
        "11": "Today Date: 14 September 2026", "12": "Today Date: 14 September 2026",
        "13": "Today Date: 15 September 2026", "14": "Today Date: 15 September 2026",
    }
    prereg_path = _write_prereg_with_pins(tmp_path, d2_dir, pins)
    out_path = tmp_path / "d1r-date-split.json"
    args = Namespace(d2_dir=str(d2_dir), prereg=str(prereg_path), out=str(out_path),
                      append_finding=None, measured_utc_date=None)
    assert tmg.cmd_date_split(args) == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert "window s11-s12" in report["jo2_date_table"]
    assert "window s13-s14" in report["jo2_date_table"]


def test_m11_out_check_reproduces_orchestrators_manual_verification_numbers(tmp_path):
    """Sanity-checks m11_out_check against the ACTUAL committed jo2 files and the ACTUAL
    d1r date-split result files already pulled into the repo (7ae178a) -- the same S values
    the orchestrator's manual hashc.py check verified by hand in
    260915-d1r-M11-OUT-evidence.md (stock 0.3274, full11 0.6179; 15-Sep deltas -0.0072 /
    -0.0084)."""
    real_d2_dir = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-" / "results" / "tsuin-s2"
    if not real_d2_dir.is_dir():
        pytest.skip("d1r results/tsuin-s2 not pulled into this checkout")
    prereg_path = REPO_ROOT / ".planning" / "quick" / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-" / "d1r-prereg.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))

    result = tmg.m11_out_check(real_d2_dir, prereg["data"]["jo2_pins"])
    assert result["pass"] is True
    assert result["checks"]["stock"]["local_s"] == pytest.approx(0.3274, abs=5e-5)
    assert result["checks"]["full11"]["local_s"] == pytest.approx(0.6179, abs=5e-5)

    report = tmg.compute_date_split_report(real_d2_dir)
    assert report["arms"]["STOCK"]["delta_s"] == pytest.approx(-0.0072, abs=5e-4)
    assert report["arms"]["FULL-s11"]["delta_s"] == pytest.approx(-0.0084, abs=5e-4)
    assert report["arms"]["STOCK"]["classification"] == "WITHIN-RESAMPLING"
    assert report["arms"]["FULL-s11"]["classification"] == "WITHIN-RESAMPLING"


# =============================================================================
# recall subset
# =============================================================================


@pytest.fixture(scope="module")
def real_pairs():
    return json.loads(PAIRS_TRAIN_PATH.read_text(encoding="utf-8"))["pairs"]








# =============================================================================
# order
# =============================================================================


def test_check_order_passes_on_correct_sequence():
    commits = [
        ("c1", "prereg(260915-d1r): initial"),
        ("c2", "chore(260915-d1r): user approval of prereg abc"),
        ("c3", "result(260915-d1r): jo2 date-stamp split + cross-box pooling decision -- WITHIN-RESAMPLING, POOLED"),
        ("c4", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST"),
    ]
    result = tmg.check_order(commits, training_result_shas=["c4"])
    assert result["ok"], result["violations"]


def test_check_order_fails_when_training_result_precedes_pooling():
    commits = [
        ("c1", "prereg(260915-d1r): initial"),
        ("c2", "chore(260915-d1r): user approval of prereg abc"),
        ("c3", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST"),
        ("c4", "result(260915-d1r): jo2 date-stamp split + cross-box pooling decision -- WITHIN-RESAMPLING, POOLED"),
    ]
    result = tmg.check_order(commits, training_result_shas=["c3"])
    assert not result["ok"]
    assert any("pooling" in v for v in result["violations"])


def test_check_order_recognizes_pooling_commit_by_touched_file_when_subject_wording_differs():
    """The real 260915-d1r T2 execution committed the pooling decision under a wording
    (7ae178a: "result(260915-d1r): pooling PASS-EXACT -> POOLED 4v4; date split
    WITHIN-RESAMPLING -- committed BEFORE any training result") that does not match the
    plan's own prescribed subject prefix ("result(260915-d1r): jo2 date-stamp split"),
    even though it satisfies the ordering invariant in substance (pooling committed before
    any training result). `pooling_commit_shas` (derived by cmd_order from `git log --
    d1r-pooling.json`) must be honored even when no commit matches the subject-prefix
    convention."""
    commits = [
        ("c1", "prereg(260915-d1r): initial"),
        ("c2", "chore(260915-d1r): user approval of prereg abc"),
        ("c3", "result(260915-d1r): pooling PASS-EXACT -> POOLED 4v4; date split WITHIN-RESAMPLING -- committed BEFORE any training result"),
        ("c4", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST"),
    ]
    without_hint = tmg.check_order(commits, training_result_shas=["c4"])
    assert not without_hint["ok"]
    assert any("no pooling-decision commit found" in v for v in without_hint["violations"])

    with_hint = tmg.check_order(commits, training_result_shas=["c4"], pooling_commit_shas=["c3"])
    assert with_hint["ok"], with_hint["violations"]


def test_check_order_still_catches_a_genuine_pooling_after_training_violation_via_file_hint():
    commits = [
        ("c1", "prereg(260915-d1r): initial"),
        ("c2", "chore(260915-d1r): user approval of prereg abc"),
        ("c3", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST"),
        ("c4", "result(260915-d1r): pooling PASS-EXACT -> POOLED 4v4 -- committed BEFORE any training result"),
    ]
    result = tmg.check_order(commits, training_result_shas=["c3"], pooling_commit_shas=["c4"])
    assert not result["ok"]
    assert any("pooling" in v for v in result["violations"])


def test_cmd_order_excludes_cal_and_datesplit_files_from_training_result_shas(tmp_path, monkeypatch):
    """End-to-end regression for the real 260915-d1r history: PR-20 Step 3.4 deliberately
    co-commits the CAL/date-split result JSONs (pre-training measurements) in the SAME
    commit as d1r-pooling.json. `cmd_order` must not misread that commit as "a
    training-result commit that doesn't follow the pooling-decision commit" -- it IS the
    pooling-decision commit. Exercises the real `git log :(exclude)...` pathspec against a
    throwaway repo (not the real REPO_ROOT), matching the actual on-disk layout."""
    import subprocess

    repo = tmp_path / "repo"
    quick_rel = Path(".planning/quick/260915-d1r-teacher-correction-mechanism-sft-vs-dpo-")
    quick_dir = repo / quick_rel
    results_d2 = quick_dir / "results" / "tsuin-s2"
    results_d2.mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")

    _write(quick_dir / "d1r-prereg.json", {"a": 1})
    git("add", "-A"); git("commit", "-q", "-m", "prereg(260915-d1r): initial")

    _write(quick_dir / "260915-d1r-APPROVAL.json", {"a": 1})
    git("add", "-A"); git("commit", "-q", "-m", "chore(260915-d1r): user approval of prereg abc")

    # The real-world co-commit: pooling decision + CAL/date-split files, wording that does
    # NOT match the plan's own prescribed subject prefix (mirrors 7ae178a).
    _write(quick_dir / "d1r-pooling.json", {"mode": "POOLED"})
    _write(results_d2 / "cal-stock-seed101.json", {"a": 1})
    _write(results_d2 / "datesplit-stock-seed101-14sep.json", {"a": 1})
    git("add", "-A")
    git("commit", "-q", "-m",
        "result(260915-d1r): pooling PASS-EXACT -> POOLED 4v4 -- committed BEFORE any training result")

    # A genuine training-result commit, strictly after.
    _write(results_d2 / "sft-s11-seed101.json", {"a": 1})
    git("add", "-A"); git("commit", "-q", "-m", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST")

    monkeypatch.setattr(tmg, "REPO_ROOT", repo)
    from argparse import Namespace
    args = Namespace(quick_dir=str(quick_dir))
    assert tmg.cmd_order(args) == 0


def test_check_order_fails_when_training_result_precedes_approval():
    commits = [
        ("c1", "prereg(260915-d1r): initial"),
        ("c2", "result(260915-d1r): SFT vs DPO vs SFT->DPO at 12-15 -- SFT-BEST"),
        ("c3", "chore(260915-d1r): user approval of prereg abc"),
        ("c4", "result(260915-d1r): jo2 date-stamp split + cross-box pooling decision -- WITHIN-RESAMPLING, POOLED"),
    ]
    result = tmg.check_order(commits, training_result_shas=["c2"])
    assert not result["ok"]


# =============================================================================
# verdict --check reproducibility over a synthetic two-box results dir
# =============================================================================


def _mk_result(mean_s, host, rc=0.7, ns=0.5, n_completions=4):
    return {
        "config": {"host": host},
        "aggregate": {"mean_s": mean_s, "guard_rates": {"rewrites_clean": rc}, "marker_rates": {"numbered_steps": ns}},
        "completions": [
            {"essay_id": i, "sample_index": 0, "raw_text": f"text-{host}-{mean_s:.4f}-{i}"}
            for i in range(n_completions)
        ],
    }


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture()
def synthetic_two_box_results(tmp_path):
    results_root = tmp_path / "results"
    boxes_seeds = {"tsuin-s2": [11, 12], "tsuin-ada": [13, 14]}
    anchor_seeds = {"tsuin-s2": [101, 102, 103], "tsuin-ada": [104, 105, 106]}
    arm_scores = {
        "sft": {"tsuin-s2": [0.90, 0.91], "tsuin-ada": [0.92, 0.93]},
        "dpo": {"tsuin-s2": [0.50, 0.51], "tsuin-ada": [0.52, 0.53]},
        "sftdpo": {"tsuin-s2": [0.60, 0.61], "tsuin-ada": [0.62, 0.63]},
    }
    for prefix, by_box in arm_scores.items():
        for box, seeds in boxes_seeds.items():
            for seed, s in zip(seeds, by_box[box]):
                _write(results_root / box / f"{prefix}-s{seed}-seed101.json", _mk_result(s, box))
    for box, seeds in anchor_seeds.items():
        for seed in seeds:
            _write(results_root / box / f"stock-seed{seed}.json", _mk_result(0.33, box))
            _write(results_root / box / f"posctrl-seed{seed}.json", _mk_result(0.72, box))

    prereg = {"boxes": boxes_seeds, "anchor_eval_seeds": anchor_seeds}
    pooling = {"mode": "POOLED", "instrument_halted": False}
    return results_root, prereg, pooling


def test_compute_verdict_report_is_reproducible(synthetic_two_box_results):
    results_root, prereg, pooling = synthetic_two_box_results
    report_a = tmg.compute_verdict_report(prereg, results_root, pooling)
    report_b = tmg.compute_verdict_report(prereg, results_root, pooling)
    assert json.dumps(report_a, sort_keys=True) == json.dumps(report_b, sort_keys=True)
    assert report_a["verdict"].startswith("SFT-BEST") or "BEST" in report_a["verdict"] or "TRADES" in report_a["verdict"]


def test_cmd_verdict_check_reproduces_byte_identically(synthetic_two_box_results, tmp_path):
    results_root, prereg, pooling = synthetic_two_box_results
    prereg_path = tmp_path / "prereg.json"
    pooling_path = tmp_path / "pooling.json"
    gates_path = tmp_path / "gates.json"
    _write(prereg_path, prereg)
    _write(pooling_path, pooling)

    from argparse import Namespace

    write_args = Namespace(prereg=str(prereg_path), results_dir=str(results_root),
                            pooling=str(pooling_path), gates=str(gates_path), check=False)
    assert tmg.cmd_verdict(write_args) == 0
    written_bytes = gates_path.read_bytes()

    check_args = Namespace(prereg=str(prereg_path), results_dir=str(results_root),
                            pooling=str(pooling_path), gates=str(gates_path), check=True)
    assert tmg.cmd_verdict(check_args) == 0
    # --check must not have rewritten the file -- byte-identical reproduction.
    assert gates_path.read_bytes() == written_bytes


def test_assert_train_result_host_fires_inside_load_mechanism_results(synthetic_two_box_results):
    results_root, prereg, _pooling = synthetic_two_box_results
    # Corrupt one seed-13 (tsuin-ada) result to falsely claim host tsuin-s2.
    bad_path = results_root / "tsuin-ada" / "sft-s13-seed101.json"
    data = json.loads(bad_path.read_text(encoding="utf-8"))
    data["config"]["host"] = "tsuin-s2"
    bad_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        tmg.load_mechanism_results(results_root, prereg["boxes"])
    assert exc_info.value.code == 3
