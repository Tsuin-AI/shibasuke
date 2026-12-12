"""260915-q8i: the 4-arm DPO-from-SFT driver. Continues d1r's own SFT adapters
(`~/out/d1r/sft-s{S}/adapter`, hash-pinned, NEVER retrained) with four recipes -- ON-POLICY,
TARGETED (data fixes, no recipe override at all), ANCHOR (RPO-style chosen-likelihood NLL
term), GENTLE (lower beta/lr/epochs) -- reusing q42's live-validated M8 wiring
(`wire_m8` / `make_step1_gate_callback` / `step1_gate` / `persist_log_history` /
`record_cuda_peak` / `chain_check` / `collect_lora_tensors` / `resolve_ref_adapter_name`) from
`teacher_mech_run`, never copied.

**No d1r or jo2 module is edited by this file.** Everything shared is imported and called.

Mechanism assertions (PR-21), by exit code -- NEW for q8i:
     3  M14  RECIPE-PIN: the `--init-adapter`'s (or `--sft-adapter`'s) on-box sha256 equals
              the pre-registered `sft_adapter_pins[seed]` value -- checked BEFORE any q8i GPU
              work touches the adapter.
    13  M12  MOVED: every arm's in-window `max_abs_delta` vs its `--init-adapter` is > 0.
    27  M15  ANCHOR-TERM: ANCHOR's step-1 rewards are all ~0 AND `loss - ln2` lands in the
              declared band, proving the `sft` cross-entropy term is ACTIVE (a
              silently-ignored `loss_weights` would log exactly ln2).
    27  M16  RECIPE-EXACT: the realised `DPOConfig` kwargs equal the d1r PR-7 base plus
              EXACTLY the pre-registered per-arm override keys -- no undeclared knob.

Reused unchanged from `teacher_mech_run`: `wire_m8`, `make_step1_gate_callback`, `step1_gate`,
`persist_log_history`, `record_cuda_peak`, `chain_check`, `collect_lora_tensors`,
`resolve_ref_adapter_name`, `corpus_sha_gate`, `load_prereg`. From `teacher_dpo_run`:
`build_dpo_kwargs_from_prereg`, `add_no_think_marker`, `assert_per_layer_params`,
`g0_env_check`, `resolve_rank`, `template_gate`. From `dpo_envelope_run`:
`assert_trainable_window`, `compute_fresh_weight_diff`, `_parse_layers`. From
`teacher_mech_eval`: `install_date_pin`, `assert_pinned_render`, `current_now_calls`.

    # ON-POLICY (continues sft-s11, generated corpus):
    ./.venv310/bin/python -m training.teacher_polish_run \\
        --arm onpolicy --layers 12-15 --seed 11 \\
        --pairs ~/out/q8i/pairs-s11/pairs-onpolicy-s11.json \\
        --quick-dir .../260915-q8i... --out-dir ~/out/q8i/onpolicy-s11 --run-name onpolicy-s11 \\
        --init-adapter ~/out/d1r/sft-s11/adapter \\
        --sft-train-run .../d1r/results/tsuin-s2/train-runs/sft-s11-train-run.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import local_pipeline as _lp  # noqa: E402
import dpo_envelope_run as _der  # noqa: E402
from teacher_mech_run import (  # noqa: E402
    chain_check,
    collect_lora_tensors,
    corpus_sha_gate,
    load_prereg,
    make_step1_gate_callback,
    persist_log_history,
    record_cuda_peak,
    resolve_ref_adapter_name,
    step1_gate,
    wire_m8,
)
from teacher_dpo_run import (  # noqa: E402
    add_no_think_marker,
    assert_per_layer_params,
    build_dpo_kwargs_from_prereg,
    g0_env_check,
    resolve_rank,
    template_gate,
)
from dpo_envelope_run import _parse_layers  # noqa: E402
from dpo_envelope_run import assert_trainable_window, compute_fresh_weight_diff  # noqa: E402
from teacher_mech_eval import assert_pinned_render, current_now_calls, install_date_pin  # noqa: E402

EXIT_G8 = 5
EXIT_M12 = 13
EXIT_M14 = 3
EXIT_M15 = 27
EXIT_M16 = 27

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260915-q8i-dpo-that-does-not-degrade-the-sft-adapte"

ARMS = ("onpolicy", "targeted", "anchor", "gentle")
ANCHOR_OVERRIDE_KEYS = frozenset({"loss_type", "loss_weights"})
GENTLE_OVERRIDE_KEYS = frozenset({"beta", "learning_rate", "num_train_epochs"})
ALLOWED_OVERRIDE_KEYS: Dict[str, frozenset] = {
    "onpolicy": frozenset(), "targeted": frozenset(),
    "anchor": ANCHOR_OVERRIDE_KEYS, "gentle": GENTLE_OVERRIDE_KEYS,
}
# Recipe-mechanics keys: legitimate smoke-test / resume plumbing (identical convention to
# every other driver in this repo -- `--max-steps` replaces `num_train_epochs`), never a
# per-arm "override" in the PR-7 sense and therefore exempt from the M16 undeclared-knob scan.
_RECIPE_MECHANICS_KEYS = frozenset({"max_steps", "num_train_epochs", "output_dir"})


# =============================================================================
# q8i's own approval gate (mirrors d1r_approval_gate exactly, over the q8i quick-dir's own
# APPROVAL/prereg file names)
# =============================================================================


def q8i_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / "260915-q8i-APPROVAL.json"
    if not approval_path.is_file():
        print(f"[teacher_polish_run] G8 HALT: {approval_path} is missing -- refusing to train "
              "without the user's relayed approval.", file=sys.stderr)
        raise SystemExit(EXIT_G8)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    prereg_path = quick_dir / "q8i-prereg.json"
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    recorded_sha = approval.get("prereg_json_sha256")

    corrections = approval.get("corrections") or []
    corrected_shas = {
        c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)
    }

    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        print(f"[teacher_polish_run] G8 HALT: q8i-prereg.json on disk hashes to {actual_sha!r}, "
              f"which matches neither the original approval ({recorded_sha!r}) nor any entry "
              f"in APPROVAL.json's corrections array ({sorted(s for s in corrected_shas if s)}).",
              file=sys.stderr)
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        print(f"[teacher_polish_run] G8: training under prereg Correction #{matching.get('id')} "
              f"({matching.get('title')!r}), approved via: {matching.get('user_choice_verbatim')!r}",
              flush=True)
    return approval


# =============================================================================
# M14 SFT adapter pin (exit 3) -- d1r's four SFT adapters are NEVER retrained; this is the
# gate that makes that a checked claim rather than an assumption.
# =============================================================================


def assert_sft_adapter_pin(adapter_dir: Path | str, seed: int, prereg: Dict[str, Any]) -> str:
    """M14: the on-box `adapter_model.safetensors` sha256 of `adapter_dir` must equal the
    pre-registered `sft_adapter_pins[str(seed)]["adapter_sha256"]` value BEFORE any q8i GPU
    work touches it. Returns the (matching) sha256 on success."""
    adapter_dir = Path(adapter_dir)
    actual_sha = _der._sha256_of(str(adapter_dir / "adapter_model.safetensors"))
    pin = prereg["sft_adapter_pins"].get(str(seed))
    expected_sha = pin.get("adapter_sha256") if pin else None
    if pin is None or actual_sha != expected_sha:
        print(f"[teacher_polish_run] M14 HALT: sft-s{seed} adapter sha256 {actual_sha!r} != "
              f"pre-registered pin {expected_sha!r}", file=sys.stderr)
        raise SystemExit(EXIT_M14)
    return actual_sha


# =============================================================================
# PR-7 per-arm recipe (M16, exit 27)
# =============================================================================


def assert_recipe_exact(realised: Dict[str, Any], base: Dict[str, Any], allowed_keys: Sequence[str]) -> None:
    """M16: `realised` must equal `base` for every key OUTSIDE `allowed_keys` (and outside
    the recipe-mechanics keys `max_steps`/`num_train_epochs`/`output_dir`, which are per-call
    plumbing, not a PR-7 override). Halts on ANY undeclared delta -- a silently different
    knob anywhere in the DPOConfig is exactly the failure mode this gate exists to catch."""
    allowed = set(allowed_keys) | _RECIPE_MECHANICS_KEYS
    problems: List[str] = []
    for key in sorted(set(realised) | set(base)):
        if key in allowed:
            continue
        if realised.get(key) != base.get(key):
            problems.append(f"undeclared knob {key!r}: realised={realised.get(key)!r} != base={base.get(key)!r}")
    if problems:
        print("[teacher_polish_run] M16 HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_M16)


def build_q8i_dpo_kwargs(
    prereg: Dict[str, Any], arm: str, seed: int, out_dir: Path | str, bf16_flag: bool,
    use_reentrant: bool, max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """PR-7: base = `build_dpo_kwargs_from_prereg` (d1r's own construction, JSON-equal to
    `d1r-prereg.json.dpo_recipe`), with `seed`/`data_seed` set to `seed` (same for every
    arm). Applies exactly `prereg["q8i_recipes"][arm]["overrides"]` on top -- ON-POLICY and
    TARGETED apply nothing at all. `--max-steps` (smoke tests / resumable seed blocks)
    replaces `num_train_epochs`, applied AFTER the arm override so a smoke run of GENTLE still
    exercises GENTLE's beta/lr. M16 (exit 27) if the prereg names an override key outside the
    arm's allowed set, or if the realised kwargs differ from base anywhere else."""
    if arm not in ARMS:
        raise ValueError(f"build_q8i_dpo_kwargs: unknown arm {arm!r}")
    base = build_dpo_kwargs_from_prereg(prereg, seed, out_dir, bf16_flag, use_reentrant, max_steps=None)
    overrides = dict(prereg["q8i_recipes"][arm]["overrides"])
    allowed = ALLOWED_OVERRIDE_KEYS[arm]

    undeclared = set(overrides) - allowed
    if undeclared:
        print(f"[teacher_polish_run] M16 HALT: arm {arm!r} prereg overrides {sorted(overrides)} "
              f"carry key(s) {sorted(undeclared)} outside the allowed set {sorted(allowed)}", file=sys.stderr)
        raise SystemExit(EXIT_M16)

    realised = dict(base)
    realised.update(overrides)
    if max_steps:
        realised["max_steps"] = max_steps
        realised.pop("num_train_epochs", None)

    assert_recipe_exact(realised, base, allowed)
    return realised


# =============================================================================
# PR-8 step-1 gates: d1r's step1_gate (ON-POLICY/TARGETED/GENTLE) vs the new M15 anchor gate
# =============================================================================


def anchor_step1_gate(
    loss: float, rewards_chosen: float, rewards_rejected: float, rewards_margins: float,
    reward_tol: float = 0.01, loss_band: Sequence[float] = (0.5, 2.5),
) -> None:
    """M15: ANCHOR cannot use d1r's `step1_gate` (its logged `loss` is
    `ln2 + alpha * CE(chosen)`, and trl 1.8.0 logs no separate key for the `sft` component).
    Instead: `|rewards/chosen| <= reward_tol`, `|rewards/rejected| <= reward_tol` and
    `|rewards/margins| <= reward_tol` (the true reference-equals-policy signature, all three
    being `beta * (log pi - log pi_ref)`), AND `loss - ln2` inside `loss_band` -- a positive
    assertion that the `sft` NLL term is ACTIVE (a silently-ignored `loss_weights` would log
    exactly ln2, landing at delta 0.0, outside the band)."""
    ln2 = math.log(2)
    problems: List[str] = []
    for name, val in (
        ("rewards/chosen", rewards_chosen), ("rewards/rejected", rewards_rejected),
        ("rewards/margins", rewards_margins),
    ):
        if abs(val) > reward_tol:
            problems.append(f"{name}={val} outside +/-{reward_tol}")
    lo, hi = loss_band
    delta = loss - ln2
    if not (lo <= delta <= hi):
        problems.append(f"loss - ln2 = {delta} outside [{lo},{hi}] (the sft NLL term looks inert)")
    if problems:
        print("[teacher_polish_run] M15 HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_M15)


def make_q8i_step1_callback(
    run_json: Dict[str, Any], arm: str, loss_tol: float = 1e-3, margin_tol: float = 0.01,
    reward_tol: float = 0.01, loss_band: Sequence[float] = (0.5, 2.5),
) -> Any:
    """Fires ONCE at `state.global_step == 1`. Stores the logged entry into
    `run_json["m8_step1"]` FIRST (telemetry survives a halting gate), then dispatches to
    `anchor_step1_gate` (arm == 'anchor') or d1r's own `step1_gate` (every other arm) --
    beta does not change d1r's gate (`-log sigmoid(beta * 0) == ln2` for any beta)."""
    from transformers import TrainerCallback

    class _Q8iStep1GateCallback(TrainerCallback):
        def __init__(self) -> None:
            self._fired = False

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D401
            if self._fired or logs is None or getattr(state, "global_step", None) != 1:
                return control
            self._fired = True
            run_json["m8_step1"] = dict(logs)

            if arm == "anchor":
                required = ("loss", "rewards/chosen", "rewards/rejected", "rewards/margins")
                missing = [k for k in required if k not in logs]
                if missing:
                    print(f"[teacher_polish_run] M15 HALT: step-1 log is missing key(s) {missing} "
                          f"-- present keys: {sorted(logs.keys())}", file=sys.stderr)
                    raise SystemExit(EXIT_M15)
                anchor_step1_gate(
                    logs["loss"], logs["rewards/chosen"], logs["rewards/rejected"], logs["rewards/margins"],
                    reward_tol=reward_tol, loss_band=loss_band,
                )
            else:
                missing = [k for k in ("loss", "rewards/margins") if k not in logs]
                if missing:
                    print(f"[teacher_polish_run] M8 HALT: step-1 log is missing key(s) {missing} "
                          f"-- present keys: {sorted(logs.keys())}", file=sys.stderr)
                    raise SystemExit(18)
                step1_gate(logs["loss"], logs["rewards/margins"], loss_tol=loss_tol, margin_tol=margin_tol)
            return control

    return _Q8iStep1GateCallback()


# =============================================================================
# M12 movement
# =============================================================================


def compute_movement(init_dir: Path | str, trained_dir: Path | str, layers: Sequence[int]) -> Dict[str, Any]:
    """Reuses `compute_fresh_weight_diff` unchanged for `max_abs_delta_in_window` and the
    structural checks (`keys_outside_window`/`keys_unparseable`), then ALSO computes
    `mean_abs_delta` over the same in-window lora keys (PR-17 asks for both) -- small,
    CPU-only, pure tensor arithmetic, no GPU."""
    diff = compute_fresh_weight_diff(str(init_dir), str(trained_dir), layers)

    from safetensors import safe_open

    def _load(directory: Path | str) -> Dict[str, Any]:
        tensors: Dict[str, Any] = {}
        with safe_open(str(Path(directory) / "adapter_model.safetensors"), framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors

    init_tensors = _load(init_dir)
    trained_tensors = _load(trained_dir)
    window = set(layers)
    deltas: List[float] = []
    for key in sorted(set(init_tensors) & set(trained_tensors)):
        if "lora_" not in key:
            continue
        idx = _der._parse_layer_index(key)
        if idx is None or idx not in window:
            continue
        deltas.append((trained_tensors[key].float() - init_tensors[key].float()).abs().mean().item())
    diff["mean_abs_delta"] = sum(deltas) / len(deltas) if deltas else 0.0
    return diff


def assert_moved(diff: Dict[str, Any]) -> Dict[str, Any]:
    """M12, exit 13: every arm's in-window `max_abs_delta` vs its `--init-adapter` must be
    > 0.0 -- a zero delta means the arm never trained at all (GENTLE's failure mode is real:
    the FINDING must distinguish "declined to move" from "moved and landed on SFT", and this
    gate is what stops the former from masquerading as the latter)."""
    max_delta = diff.get("max_abs_delta_in_window", 0.0)
    if max_delta == 0.0:
        print("[teacher_polish_run] M12 HALT: max_abs_delta_in_window=0.0 -- this arm never "
              "moved its init adapter at all.", file=sys.stderr)
        raise SystemExit(EXIT_M12)
    return {"max_abs_delta": max_delta, "mean_abs_delta": diff.get("mean_abs_delta", 0.0)}


# =============================================================================
# _run_arm: the GPU path (mirrors teacher_mech_run._run_sft_dpo_stage's construction)
# =============================================================================


def _run_arm(
    args: argparse.Namespace, prereg: Dict[str, Any], rows: Sequence[Dict[str, Any]], tokenizer,
    base_model, layers: Sequence[int], rank: int, out_dir: Path, adapter_out: Path,
    bf16_flag: bool, device: str, run_json: Dict[str, Any],
) -> None:
    """Loads `--init-adapter` (the pinned SFT adapter, M14 already checked in `main`),
    builds the DPO dataset from `rows` (jo2's own `pairs-train.json` for ANCHOR/GENTLE, a
    generated corpus of the SAME shape for ON-POLICY/TARGETED), constructs
    `DPOTrainer(ref_model=None)`, wires q42's `wire_m8` + the arm-aware step-1 callback,
    trains, then computes M12 movement against `--init-adapter`."""
    sft_train_run = json.loads(Path(args.sft_train_run).read_text(encoding="utf-8"))
    init_adapter_sha256 = _der._sha256_of(str(Path(args.init_adapter) / "adapter_model.safetensors"))
    loaded_config = json.loads((Path(args.init_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    chain_check(init_adapter_sha256, sft_train_run, loaded_config, layers)

    from peft import PeftModel

    model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)

    marker_rows = add_no_think_marker(rows)
    from dataset_builder import build_dpo_dataset
    from trl import DPOConfig, DPOTrainer

    dpo_dataset = build_dpo_dataset(marker_rows, think_symmetry=False)
    dpo_kwargs = build_q8i_dpo_kwargs(
        prereg, args.arm, args.seed, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant(), args.max_steps)
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_dataset, processing_class=tokenizer,
                          ref_model=None)

    wire_m8(trainer, model, Path(args.init_adapter), run_json, negative_control=args.m8_negative_control)
    trainer.add_callback(make_q8i_step1_callback(run_json, args.arm))

    freeze_report = assert_trainable_window(model, layers)
    per_layer_report = assert_per_layer_params(model.named_parameters(), layers, rank)
    run_json["freeze_report"] = freeze_report
    run_json["per_layer_param_report"] = per_layer_report

    try:
        trainer.train()
    finally:
        persist_log_history(trainer, run_json)
        record_cuda_peak(run_json)
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))

    diff = compute_movement(args.init_adapter, str(adapter_out), layers)
    run_json["movement"] = assert_moved(diff)
    run_json["weight_diff"] = diff
    run_json["adapter_config"] = json.loads((adapter_out / "adapter_config.json").read_text(encoding="utf-8"))
    run_json["adapter_sha256"] = _der._sha256_of(str(adapter_out / "adapter_model.safetensors"))
    run_json["chain"] = {"init_adapter_sha256": init_adapter_sha256, "sft_train_run": args.sft_train_run}
    declared_overrides = sorted(prereg["q8i_recipes"][args.arm]["overrides"])
    run_json["recipe"] = {
        "arm": args.arm, "realised": dpo_kwargs,
        "declared_overrides": declared_overrides, "overrides_applied": declared_overrides,
    }


# =============================================================================
# main
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--sft-train-run", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test / resume override")
    ap.add_argument("--delete-init-after", action="store_true")
    ap.add_argument(
        "--m8-negative-control", default=None, choices=("perturb-ref", "perturb-ref-after-check"),
        help="VALIDATION-ONLY debug switch, proving the M8 gate has teeth. Default off; the "
             "value is ALWAYS recorded in run_json['config']['m8_negative_control']. "
             "run-q8i.sh never passes this outside the dedicated negative-control step.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    quick_dir = Path(args.quick_dir)
    approval = q8i_approval_gate(quick_dir)
    prereg = load_prereg(quick_dir / "q8i-prereg.json")
    g0_env_check(prereg)

    heldout_default = None
    corpus_dir = Path(args.pairs).resolve().parent
    if (corpus_dir / "heldout.json").is_file():
        heldout_default = corpus_dir / "heldout.json"
    if args.arm in ("anchor", "gentle"):
        # ON-POLICY/TARGETED train on a GENERATED corpus (PR-10) -- the jo2 corpus_sha_gate
        # does not apply to it; ANCHOR/GENTLE train on jo2's own pairs-train.json unchanged.
        corpus_sha_gate(args.pairs, heldout_default, prereg)

    assert_sft_adapter_pin(args.init_adapter, args.seed, prereg)

    layers = _parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)
    pin_date = prereg["date_pin"]["pinned_date"]

    from transformers import AutoTokenizer, set_seed

    install_date_pin(pin_date)

    out_dir = Path(args.out_dir)
    adapter_out = out_dir / "adapter"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    rows = pairs_data["pairs"]
    if not rows:
        raise RuntimeError(f"[teacher_polish_run] {args.pairs} carries zero pairs")
    pairs_sha256 = _der._sha256_of(args.pairs)

    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[teacher_polish_run] arm={args.arm} layers={args.layers} rank={rank} "
          f"seed={args.seed} device={device} bf16={bf16_flag} pin={pin_date}", flush=True)
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "arm": args.arm, "layers": layers, "layers_arg": args.layers, "rank": rank,
            "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "device": device, "bf16": bf16_flag, "host": socket.gethostname(),
            "pairs_sha256": pairs_sha256, "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "sft_adapter_pin": prereg["sft_adapter_pins"][str(args.seed)]["adapter_sha256"],
        "rendered_first_prompt": rendered_first_prompt,
    }

    try:
        _run_arm(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir, adapter_out,
                 bf16_flag, device, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
        print(f"[teacher_polish_run] wrote {out_json_path}", flush=True)

    if args.delete_init_after:
        pass  # q8i never deletes --init-adapter: it is d1r's own SFT adapter, read-only.

    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    print("\n[teacher_polish_run] mechanism observables OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
