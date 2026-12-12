"""Teacher-DPO training driver: Stage-1 FULL adapter and Stage-2 window arms
(260913-jo2 T2/T3).

Follows `dpo_envelope_run.py`'s MERGE + FRESH-RANK path (`build_fresh_lora_model`,
`assert_trainable_window`, `compute_fresh_weight_diff`, `_build_dpo_kwargs` shape) with no
merge step at all -- the base here is ALREADY stock `HuggingFaceTB/SmolLM3-3B` (CD-8), so a
fresh LoRA is trained directly on top of `local_pipeline._load_base_model()`'s bf16 load.
Every shared piece is IMPORTED from `dpo_envelope_run`/`local_pipeline`/
`rlvr_toolcall_baseline`, never reimplemented (per the plan's reuse map).

Mechanism assertions (PR-14), by exit code:
    2  G0  env sourced/echoed; TWIN_BASE_MODEL/TWIN_TRAIN_4BIT/TWIN_LORA_TARGET_MODULES.
    5  G8  APPROVAL.json missing, or its recorded jo2-prereg.json sha256 mismatches.
   10  M1  template gate (see `template_gate`'s docstring for the exact comparison made).
   11  M2  per-layer trainable params exact (52,480*r inside window, 0 outside), 7,557,120
           total -- checked AFTER DPOTrainer construction, BEFORE .train().
   13  M4  compute_fresh_weight_diff: in-window delta > 0, keys_outside_window == [].
   14  M5  an arm's 4 lora_A init hashes are not all distinct.

G6 (module/data parity) and M3 (the `[lora] layers_to_transform=` line) are asserted by
`teacher_gates.py parity` and by `dpo_envelope_run.build_fresh_lora_model` respectively (the
latter already hard-fails via SystemExit if `_lora_config()` does not resolve exactly as
requested -- see that function's own docstring).

    # Stage-1 FULL adapter (seed 11):
    ./.venv310/bin/python -m training.teacher_dpo_run \\
        --arm-name FULL --layers 0-35 --seed 11 \\
        --pairs ../.planning/quick/260913-jo2.../corpus/pairs-train.json \\
        --quick-dir ../.planning/quick/260913-jo2... \\
        --out-dir ~/out/jo2/stage1/full-s11 --run-name full-s11
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from dpo_envelope_pairs import NO_THINK_MARKER  # noqa: E402
from rlvr_toolcall_baseline import _parse_layer_index  # noqa: E402

EXIT_G0 = 2
EXIT_G8 = 5
EXIT_M1 = 10
EXIT_M2 = 11
EXIT_M4 = 13
EXIT_M5 = 14

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260913-jo2-teacher-dpo-layer-localization-sweep"


# =============================================================================
# pure helpers (GPU-free, unit-tested)
# =============================================================================


def load_prereg(path: Path | str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    """G8: refuses (exit 5) unless 260913-jo2-APPROVAL.json exists AND its recorded
    jo2-prereg.json sha256 matches the file on disk. The user's relayed approval is the
    ONLY way this file exists (see 260913-jo2-PLAN.md's CHECKPOINT task) -- this function
    never writes it, only reads it."""
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / "260913-jo2-APPROVAL.json"
    if not approval_path.is_file():
        print(f"[teacher_dpo_run] G8 HALT: {approval_path} is missing -- refusing to train "
              "without the user's relayed approval.", file=sys.stderr)
        raise SystemExit(EXIT_G8)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    prereg_path = quick_dir / "jo2-prereg.json"
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    recorded_sha = approval.get("prereg_json_sha256")

    # A prereg Correction made AFTER the original approval (PR-18) is accepted ONLY via an
    # explicit entry in approval["corrections"] naming the corrected file's own sha256 --
    # this NEVER overwrites/edits the original prereg_json_sha256 above, which still records
    # exactly what the user's original "Let's do it" approved. Each corrections entry also
    # carries the user's own later choice verbatim (see the entry's user_choice_verbatim),
    # so an entry existing at all IS the record of that later approval.
    corrections = approval.get("corrections") or []
    corrected_shas = {
        c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)
    }

    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        print(f"[teacher_dpo_run] G8 HALT: jo2-prereg.json on disk hashes to {actual_sha!r}, "
              f"which matches neither the original approval ({recorded_sha!r}) nor any entry "
              f"in APPROVAL.json's corrections array ({sorted(s for s in corrected_shas if s)}).",
              file=sys.stderr)
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        print(f"[teacher_dpo_run] G8: training under prereg Correction #{matching.get('id')} "
              f"({matching.get('title')!r}), approved via: {matching.get('user_choice_verbatim')!r}",
              flush=True)
    return approval


def g0_env_check(prereg: Dict[str, Any]) -> Dict[str, Any]:
    """G0: TWIN_BASE_MODEL/TWIN_TRAIN_4BIT/TWIN_LORA_TARGET_MODULES must be exactly as
    the prereg requires. Prints every value it checked (the 'echoed' half of the gate;
    the launcher script is expected to echo the exports themselves too)."""
    base_model = os.environ.get("TWIN_BASE_MODEL", "")
    expected_base = prereg["model"]["base_model"]
    train_4bit_raw = os.environ.get("TWIN_TRAIN_4BIT", "")
    target_modules_env = os.environ.get("TWIN_LORA_TARGET_MODULES", "").strip()

    problems: List[str] = []
    if base_model != expected_base:
        problems.append(f"TWIN_BASE_MODEL={base_model!r} != prereg base_model {expected_base!r}")
    if train_4bit_raw.strip().lower() != "false":
        problems.append(f"TWIN_TRAIN_4BIT={train_4bit_raw!r} must be exactly 'false'")
    if target_modules_env:
        problems.append(f"TWIN_LORA_TARGET_MODULES={target_modules_env!r} must be unset")

    report = {
        "TWIN_BASE_MODEL": base_model, "TWIN_TRAIN_4BIT": train_4bit_raw,
        "TWIN_LORA_TARGET_MODULES_unset": not target_modules_env,
    }
    print(f"[teacher_dpo_run] G0: {report}", flush=True)
    if problems:
        print("[teacher_dpo_run] G0 HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_G0)
    return report


def resolve_rank(layers: Sequence[int], prereg: Dict[str, Any]) -> int:
    """FULL (36 layers) -> full_r; a 4-layer window -> window_r. Both give exactly
    7,557,120 trainable params (PR-5) -- anything else is a caller error, not a silent
    guess."""
    cap = prereg["capacity"]
    n = len(layers)
    if n == cap["num_layers"]:
        return int(cap["full_r"])
    if n == cap["window_layers"]:
        return int(cap["window_r"])
    raise ValueError(
        f"resolve_rank: {n} layers matches neither FULL ({cap['num_layers']}) nor a "
        f"{cap['window_layers']}-layer window"
    )


def add_no_think_marker(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Appends NO_THINK_MARKER to the system turn ONLY, at dataset-build time -- the
    stored pairs file (and `rows` as passed in) is never mutated; this returns NEW row
    dicts with a new system message."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        messages = row["messages"]
        system = {**messages[0], "content": messages[0]["content"] + NO_THINK_MARKER}
        out.append({**row, "messages": [system, *messages[1:]]})
    return out


def build_dpo_kwargs_from_prereg(
    prereg: Dict[str, Any], seed: int, out_dir: Path | str, bf16_flag: bool,
    use_reentrant: bool, max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Pure extraction (mirrors `dpo_envelope_run._build_dpo_kwargs`'s own reason for
    existing): lets a GPU-free test prove the recipe values reach `DPOConfig` kwargs
    without touching a model, dataset or GPU. `seed`/`data_seed` are the ONLY per-arm
    override (PR-6); every other value is read from `jo2-prereg.json.dpo_recipe`
    verbatim (PR-4)."""
    recipe = prereg["dpo_recipe"]
    kwargs: Dict[str, Any] = dict(
        output_dir=str(Path(out_dir) / "_dpo_trainer_scratch"),
        per_device_train_batch_size=recipe["per_device_batch"],
        gradient_accumulation_steps=recipe["grad_accum"],
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        learning_rate=recipe["lr"],
        max_grad_norm=recipe["max_grad_norm"],
        num_train_epochs=recipe["epochs"],
        report_to="none",
        push_to_hub=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": use_reentrant},
        max_length=recipe["overrides"]["max_length"],
        beta=recipe["beta"],
        seed=seed,
        data_seed=seed,
    )
    if bf16_flag:
        kwargs["bf16"] = True
    if max_steps:
        kwargs["max_steps"] = max_steps
        kwargs.pop("num_train_epochs", None)
    return kwargs


def per_layer_param_report(named_parameters) -> Dict[int, int]:
    """{layer: trainable_param_count} over every trainable `lora_` parameter in
    `named_parameters` (an iterable of (name, param) with `.requires_grad`/`.numel()`).
    Raises SystemExit(M2) if a trainable lora_ parameter has no parseable
    '.layers.<N>.' index -- an unindexable trainable parameter cannot be checked against
    any window at all."""
    counts: Dict[int, int] = {}
    for name, param in named_parameters:
        if "lora_" not in name or not getattr(param, "requires_grad", False):
            continue
        idx = _parse_layer_index(name)
        if idx is None:
            print(f"[teacher_dpo_run] M2 HALT: trainable lora_ parameter {name!r} has no "
                  "parseable '.layers.<N>.' index", file=sys.stderr)
            raise SystemExit(EXIT_M2)
        counts[idx] = counts.get(idx, 0) + int(param.numel())
    return counts


def assert_per_layer_params(
    named_parameters, window: Sequence[int], rank: int, params_per_layer_per_rank: int = 52480,
) -> Dict[str, Any]:
    """M2: every layer IN `window` has exactly `params_per_layer_per_rank * rank`
    trainable params; every layer OUTSIDE has exactly 0; the grand total is
    `params_per_layer_per_rank * rank * len(window)` (7,557,120 for every arm this sweep
    runs, PR-5). Raises SystemExit(11) on any violation -- returns the report otherwise."""
    counts = per_layer_param_report(named_parameters)
    window_set = set(window)
    expected_per_layer = params_per_layer_per_rank * rank
    expected_total = expected_per_layer * len(window_set)
    total = sum(counts.values())

    bad: List[str] = []
    for idx, cnt in counts.items():
        if idx in window_set:
            if cnt != expected_per_layer:
                bad.append(f"layer {idx} (in window): {cnt} != expected {expected_per_layer}")
        elif cnt != 0:
            bad.append(f"layer {idx} (OUTSIDE window {sorted(window_set)}): {cnt} trainable params, expected 0")
    if total != expected_total:
        bad.append(f"total={total} != expected {expected_total}")

    if bad:
        print("[teacher_dpo_run] M2 HALT: " + "; ".join(bad), file=sys.stderr)
        raise SystemExit(EXIT_M2)

    return {
        "per_layer": counts, "total": total,
        "expected_per_layer_in_window": expected_per_layer, "expected_total": expected_total,
        "window": sorted(window_set), "rank": rank,
    }


def assert_distinct_inits(hashes: Sequence[str]) -> None:
    """M5: an arm's 4 seeded lora_A init hashes must all be distinct -- 2 identical
    hashes means the seed did not take (2 'different' seeds produced the same init)."""
    hashes = list(hashes)
    if len(set(hashes)) != len(hashes):
        print(f"[teacher_dpo_run] M5 HALT: lora_A init hashes are not all distinct: {hashes}",
              file=sys.stderr)
        raise SystemExit(EXIT_M5)


def lora_a_sha256_from_dir(adapter_dir: Path | str) -> str:
    """sha256 over every lora_A tensor's (name, bytes) in a saved adapter dir, sorted by
    name for determinism -- what PR-6's 'lora_A sha256 recorded per init' means."""
    from safetensors import safe_open

    path = Path(adapter_dir) / "adapter_model.safetensors"
    hasher = hashlib.sha256()
    with safe_open(str(path), framework="pt") as f:
        for key in sorted(f.keys()):
            if "lora_A" in key:
                hasher.update(key.encode("utf-8"))
                hasher.update(f.get_tensor(key).contiguous().numpy().tobytes())
    return hasher.hexdigest()


def template_gate(
    tokenizer, first_row_messages: Sequence[Dict[str, str]], trl_chat_template_fn=None,
) -> str:
    """M1: proves training and eval render the SAME prompt, even though they reach it by
    two different mechanisms.

    - EVAL renders the marker-FREE [system, user] prompt with an EXPLICIT
      `enable_thinking=False` kwarg (`teacher_style_eval.py`'s `tc.render_prompt`, and
      `teacher_twin/app.py::_generate_real`).
    - TRAINING renders the SAME prompt with the NO_THINK_MARKER appended to the system
      turn (at dataset-build time, `add_no_think_marker`) and trl's DEFAULT chat-template
      kwargs (`DPOTrainer`'s dataset prep passes no `enable_thinking` at all).

    These are byte-identical for SmolLM3's chat template -- VERIFIED LIVE on tsuin-s2: a
    literal "/no_think" marker in the system content and an explicit
    `enable_thinking=False` kwarg both render the exact same
    "Reasoning Mode: /no_think" metadata line and the same trailing empty
    `<think>\\n\\n</think>` block. An EARLIER version of this gate compared the
    marker-free row against trl's DEFAULT-kwarg render of that SAME marker-free row --
    which can never pass, because trl's default `enable_thinking` is True (empty
    `<think></think>` vs the eval's "Reasoning Mode: /no_think" line) -- this was caught
    live on tsuin-s2's first Stage-1 smoke run, before any real training GPU-time was
    spent (see 260913-jo2 T2 SUMMARY deviations).

    `first_row_messages` is the RAW, marker-FREE `[system, user]` pair (as stored in
    pairs-train.json). This function builds the marker-appended copy for the trl side
    internally -- callers never need to pre-mark it.

    If trl's helper is not importable at the pinned trl/peft/transformers versions, this
    degrades to a direct-render self-consistency check (documented, not silent)."""
    system, user = first_row_messages[0], first_row_messages[1]
    render_direct = tokenizer.apply_chat_template(
        [system, user], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    marked_system = {**system, "content": system["content"] + NO_THINK_MARKER}

    maybe_apply_chat_template = trl_chat_template_fn
    if maybe_apply_chat_template is None:
        for modpath in ("trl.data_utils", "trl.trainer.utils", "trl"):
            try:
                mod = __import__(modpath, fromlist=["maybe_apply_chat_template"])
                maybe_apply_chat_template = getattr(mod, "maybe_apply_chat_template", None)
            except ImportError:
                maybe_apply_chat_template = None
            if maybe_apply_chat_template is not None:
                break

    if maybe_apply_chat_template is not None:
        rendered = maybe_apply_chat_template({"prompt": [marked_system, user]}, tokenizer)
        render_trl = rendered.get("prompt", rendered) if isinstance(rendered, dict) else rendered
    else:
        print("[teacher_dpo_run] M1: trl.maybe_apply_chat_template not importable at this "
              "trl version -- degrading to a direct-render self-consistency check "
              "(documented, not silent).", flush=True)
        render_trl = render_direct

    if render_trl != render_direct:
        print("[teacher_dpo_run] M1 TEMPLATE GATE FAILED -- renders differ", file=sys.stderr)
        print("--- trl render (marker-appended system, default kwargs) ---\n" + render_trl, file=sys.stderr)
        print("--- direct/eval render (marker-free, enable_thinking=False) ---\n" + render_direct, file=sys.stderr)
        raise SystemExit(EXIT_M1)
    print("[teacher_dpo_run] M1 template gate PASSED (byte-identical render)", flush=True)
    return render_direct


# =============================================================================
# main (GPU path)
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True, help="e.g. FULL, C1, C2, CTRL")
    ap.add_argument("--layers", required=True, help="'0-35' or '8-11' or '8,9,10,11'")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test override")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    quick_dir = Path(args.quick_dir)
    approval = approval_gate(quick_dir)
    prereg = load_prereg(quick_dir / "jo2-prereg.json")
    g0_env_check(prereg)

    layers = _der._parse_layers(args.layers)
    rank = resolve_rank(layers, prereg)

    out_dir = Path(args.out_dir)
    adapter_out = out_dir / "adapter"
    init_dir = out_dir / "init"
    out_json_path = out_dir / f"{args.run_name}-train-run.json"

    pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    rows = pairs_data["pairs"]
    if not rows:
        raise RuntimeError(f"[teacher_dpo_run] {args.pairs} carries zero pairs")
    pairs_sha256 = _der._sha256_of(args.pairs)

    from transformers import AutoTokenizer, set_seed

    # PR-6: set_seed IMMEDIATELY before get_peft_model (inside build_fresh_lora_model).
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # PR-2: SmolLM3's OWN stock chat template -- no override (unlike dpo_envelope_run,
    # which loads chat_template01.jinja for the twin's serving path).

    # template_gate takes the RAW, marker-FREE first row and builds its own single
    # marker-appended copy internally (see its docstring) -- passing the already-marked
    # `marker_rows` here would double-append the marker and never match training's own
    # single-marked render.
    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    marker_rows = add_no_think_marker(rows)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[teacher_dpo_run] arm={args.arm_name} layers={args.layers} rank={rank} "
          f"seed={args.seed} device={device} bf16={bf16_flag}", flush=True)
    base_model = _lp._load_base_model(device)

    model, lora_config_log_line = _der.build_fresh_lora_model(base_model, rank, args.layers, layers)

    init_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(init_dir))
    init_lora_a_sha256 = lora_a_sha256_from_dir(init_dir)
    print(f"[teacher_dpo_run] init snapshot saved to {init_dir} lora_A_sha256={init_lora_a_sha256}",
          flush=True)

    from dataset_builder import build_dpo_dataset

    dpo_dataset = build_dpo_dataset(marker_rows, think_symmetry=False)

    from trl import DPOConfig, DPOTrainer

    dpo_kwargs = build_dpo_kwargs_from_prereg(
        prereg, args.seed, out_dir, bf16_flag, _lp._grad_ckpt_use_reentrant(), args.max_steps)
    dpo_args = DPOConfig(**dpo_kwargs)
    trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=dpo_dataset, processing_class=tokenizer)

    # M2, AFTER DPOTrainer construction (trl's ref-adapter creation side effect -- see
    # dpo_envelope_run's module docstring) and BEFORE .train().
    freeze_report = _der.assert_trainable_window(model, layers)
    per_layer_report = assert_per_layer_params(model.named_parameters(), layers, rank)

    train_result = trainer.train()
    adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_out))

    diff = _der.compute_fresh_weight_diff(str(init_dir), str(adapter_out), layers)
    diff_failures = _der._assert_fresh_weight_diff_ok(diff)

    lora_config_readback = json.loads((adapter_out / "adapter_config.json").read_text(encoding="utf-8"))

    log_history = trainer.state.log_history
    final_metrics: Dict[str, Any] = {}
    for entry in reversed(log_history):
        if any(k in entry for k in ("loss", "rewards/accuracies")):
            final_metrics = {k: entry[k] for k in
                             ("loss", "rewards/accuracies", "rewards/margins",
                              "rewards/chosen", "rewards/rejected", "epoch", "step") if k in entry}
            break
    training_loss = (
        float(train_result.training_loss)
        if train_result is not None and getattr(train_result, "training_loss", None) is not None
        else None
    )

    peak_vram_reserved_bytes = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_vram_reserved_bytes = int(torch.cuda.max_memory_reserved())
    except Exception:  # noqa: BLE001 -- a missing figure must never fail a training run
        peak_vram_reserved_bytes = None

    run_json = {
        "config": {
            "arm_name": args.arm_name, "layers": layers, "layers_arg": args.layers,
            "rank": rank, "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "recipe": prereg["dpo_recipe"], "twin_train_4bit_env": os.environ.get("TWIN_TRAIN_4BIT"),
            "device": device, "bf16": bf16_flag, "host": socket.gethostname(),
            "pairs_sha256": pairs_sha256, "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "peak_vram_reserved_bytes": peak_vram_reserved_bytes,
        },
        "rendered_first_prompt": rendered_first_prompt,
        "lora_config_log_line": lora_config_log_line,
        "init_lora_a_sha256": init_lora_a_sha256,
        "freeze_report": freeze_report,
        "per_layer_param_report": per_layer_report,
        "weight_diff": diff,
        "adapter_config": lora_config_readback,
        "metrics": {"training_loss": training_loss, **final_metrics},
        "log_history": log_history,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
    print(f"[teacher_dpo_run] wrote {out_json_path}", flush=True)

    if diff_failures:
        print("\n[teacher_dpo_run] M4 HALT:", file=sys.stderr)
        for msg in diff_failures:
            print(f"  - {msg}", file=sys.stderr)
        return EXIT_M4

    print("\n[teacher_dpo_run] mechanism observables OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
