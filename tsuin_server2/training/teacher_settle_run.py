"""260916-mkg: settles the one question 260915-q8i could not resolve -- does GENTLE (beta 0.5,
lr 1e-5, 1 epoch, continuing a same-seed SFT adapter at layers 12-15) polish SFT-alone, at n=8?

Two arms only (SFT-CONTROL, GENTLE), eight seeds each. Seeds 11-14 of both arms are q8i's own
committed measurements, reused by hash-assert (`teacher_settle_gates reuse-assert`) and NEVER
recomputed here. Seeds 15-18 have no SFT adapter yet, so each is: SFT train (d1r's own
unmodified `teacher_mech_run --stage sft` stage, invoked directly by `run-mkg.sh` under d1r's
own approval -- NOT through this module) -> mint the pin (`mint_sft_pin`, M14-MINT) -> held-out
eval -> recall eval -> GENTLE train (this module) -> held-out eval.

This module is mkg's GENTLE-only driver. It imports and calls q8i's own DPO training path
(`_run_arm`, `build_q8i_dpo_kwargs`, `assert_recipe_exact`) UNCHANGED -- `teacher_polish_run.py`
is never edited. What this module adds, and only this: `mkg_approval_gate` (mkg's own
prereg/approval file names), `mint_sft_pin`/`resolve_sft_pin` (M14-MINT: the sha of a
freshly-minted seed-15..18 adapter is recorded the instant it is written and BEFORE any GENTLE
run can open it -- a GENTLE run can never be the first thing to see an adapter), and a `main()`
that accepts `--arm gentle` only (an argparse `choices` constraint, so this task cannot
silently grow a third arm) plus a `--mint` mode that mints a pin without training anything.

Mechanism assertions reused verbatim from `teacher_polish_run`/`teacher_mech_run` (G0, G8/5,
M1/M2/M4, M8/18, M9, M12/13, M16/27) apply exactly as they did in q8i. NEW here:
     3  M14-MINT: `resolve_sft_pin` exits 3 when a seed 15-18 GENTLE run finds no minted pin
              (a GENTLE run may never be the first consumer to open a new adapter), and
              `mint_sft_pin` exits 3 when an already-minted seed's on-disk adapter sha has
              changed since minting (refuses to silently re-mint over a moved target).

    # GENTLE, reused seed (11-14): identical shape to q8i's own invocation.
    ./.venv310/bin/python -m training.teacher_settle_run \\
        --arm gentle --layers 12-15 --seed 11 --pairs <jo2 pairs-train.json> \\
        --quick-dir .../260916-mkg... --out-dir ~/out/mkg/gentle-s11 --run-name gentle-s11 \\
        --init-adapter ~/out/d1r/sft-s11/adapter \\
        --sft-train-run .../d1r/results/tsuin-s2/train-runs/sft-s11-train-run.json

    # GENTLE, new seed (15-18): --init-adapter points at the freshly-minted seed-15 adapter,
    # --sft-train-run at its own sft-s15-train-run.json (both under ~/out/mkg/sft-s15/).

    # Mint mode (no training): records seed 15's freshly-trained adapter's sha before any
    # GENTLE run opens it.
    ./.venv310/bin/python -m training.teacher_settle_run \\
        --mint --seed 15 --init-adapter ~/out/mkg/sft-s15/adapter --quick-dir .../260916-mkg...
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from teacher_polish_run import (  # noqa: E402
    EXIT_G8,
    EXIT_M14,
    _der,
    _lp,
    _run_arm,
    assert_pinned_render,
    assert_recipe_exact,
    build_q8i_dpo_kwargs,
    corpus_sha_gate,
    current_now_calls,
    g0_env_check,
    install_date_pin,
    load_prereg,
    resolve_rank,
    template_gate,
)
from dpo_envelope_run import _parse_layers  # noqa: E402
from teacher_dpo_run import lora_a_sha256_from_dir  # noqa: E402

REPO_ROOT = _TRAINING_DIR.parents[1]
QUICK_DIR_DEFAULT = REPO_ROOT / ".planning" / "quick" / "260916-mkg-settle-gentle-vs-sft-at-n-8"

ARMS = ("gentle",)
REUSED_SEEDS = (11, 12, 13, 14)
NEW_SEEDS = (15, 16, 17, 18)


# =============================================================================
# mkg's own approval gate -- structurally identical to `q8i_approval_gate`, over
# 260916-mkg-APPROVAL.json / mkg-prereg.json, including the `corrections` array escape hatch.
# =============================================================================


def mkg_approval_gate(quick_dir: Path | str) -> Dict[str, Any]:
    quick_dir = Path(quick_dir)
    approval_path = quick_dir / "260916-mkg-APPROVAL.json"
    if not approval_path.is_file():
        print(f"[teacher_settle_run] G8 HALT: {approval_path} is missing -- refusing to train "
              "without the user's relayed approval.", file=sys.stderr)
        raise SystemExit(EXIT_G8)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    prereg_path = quick_dir / "mkg-prereg.json"
    import hashlib

    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    recorded_sha = approval.get("prereg_json_sha256")

    corrections = approval.get("corrections") or []
    corrected_shas = {
        c.get("corrected_prereg_json_sha256") for c in corrections if isinstance(c, dict)
    }

    if actual_sha != recorded_sha and actual_sha not in corrected_shas:
        print(f"[teacher_settle_run] G8 HALT: mkg-prereg.json on disk hashes to {actual_sha!r}, "
              f"which matches neither the original approval ({recorded_sha!r}) nor any entry "
              f"in APPROVAL.json's corrections array ({sorted(s for s in corrected_shas if s)}).",
              file=sys.stderr)
        raise SystemExit(EXIT_G8)
    if actual_sha != recorded_sha:
        matching = next(c for c in corrections if c.get("corrected_prereg_json_sha256") == actual_sha)
        print(f"[teacher_settle_run] G8: training under prereg Correction #{matching.get('id')} "
              f"({matching.get('title')!r}), approved via: {matching.get('user_choice_verbatim')!r}",
              flush=True)
    return approval


# =============================================================================
# M14-MINT: the four new SFT adapters have no PRE-registered sha (they do not exist yet), so
# the sha is recorded the instant the adapter is written and BEFORE any GENTLE run opens it.
# =============================================================================


def default_pins_path(quick_dir: Path | str, host: Optional[str] = None) -> Path:
    return Path(quick_dir) / f"mkg-sft-pins-{host or socket.gethostname()}.json"


def mint_sft_pin(adapter_dir: Path | str, seed: int, host: str, pins_path: Path | str) -> Dict[str, Any]:
    """Writes `{seed: {adapter_sha256, init_lora_a_sha256, box, minted_utc}}` into
    `pins_path` on first sight of `seed`; a no-op-plus-assert on every later call. Refuses to
    overwrite an existing entry: if the adapter's sha has changed since minting (e.g. the live
    M14-MINT negative control's byte-flipped copy), exits 3 -- this is the gate's teeth."""
    adapter_dir = Path(adapter_dir)
    actual_sha = _der._sha256_of(str(adapter_dir / "adapter_model.safetensors"))
    pins_path = Path(pins_path)
    pins: Dict[str, Any] = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.is_file() else {}
    key = str(seed)

    if key in pins:
        existing = pins[key]
        if existing.get("adapter_sha256") != actual_sha:
            print(f"[teacher_settle_run] M14-MINT HALT: seed {seed} was already minted with "
                  f"adapter sha256 {existing.get('adapter_sha256')!r}, but {adapter_dir} now "
                  f"hashes to {actual_sha!r} -- refusing to silently re-mint over a moved "
                  "target.", file=sys.stderr)
            raise SystemExit(EXIT_M14)
        return existing

    train_run_path = adapter_dir.parent / f"sft-s{seed}-train-run.json"
    init_lora_a_sha256 = None
    if train_run_path.is_file():
        train_run = json.loads(train_run_path.read_text(encoding="utf-8"))
        init_lora_a_sha256 = train_run.get("init_lora_a_sha256")
    if init_lora_a_sha256 is None:
        # Falls back to hashing the adapter's own lora_A tensors directly (e.g. when minting
        # against a copy that has no sibling train-run.json, as the live negative control
        # does) -- still a real, checkable value, never a placeholder.
        init_lora_a_sha256 = lora_a_sha256_from_dir(adapter_dir)

    entry = {
        "adapter_sha256": actual_sha,
        "init_lora_a_sha256": init_lora_a_sha256,
        "box": host,
        "minted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    pins[key] = entry
    pins_path.parent.mkdir(parents=True, exist_ok=True)
    pins_path.write_text(json.dumps(pins, indent=2), encoding="utf-8")
    return entry


def resolve_sft_pin(seed: int, prereg: Dict[str, Any], pins_path: Path | str) -> Dict[str, Any]:
    """Seeds 11-14 read the pre-registered pin from `prereg["sft_adapter_pins"]` (copied
    forward from q8i, unchanged). Seeds 15-18 read the minted pin from `pins_path`, which MUST
    already exist -- a seed 15-18 run that finds no minted pin exits 3: a GENTLE run can never
    be the thing that first sees an adapter."""
    key = str(seed)
    reused = prereg.get("sft_adapter_pins", {})
    if key in reused:
        return reused[key]
    pins_path = Path(pins_path)
    pins: Dict[str, Any] = json.loads(pins_path.read_text(encoding="utf-8")) if pins_path.is_file() else {}
    if key not in pins:
        print(f"[teacher_settle_run] M14-MINT HALT: seed {seed} has no minted SFT pin at "
              f"{pins_path} -- a GENTLE run can never be the first thing to see an adapter.",
              file=sys.stderr)
        raise SystemExit(EXIT_M14)
    return pins[key]


def assert_resolved_sft_pin(adapter_dir: Path | str, seed: int, prereg: Dict[str, Any], pins_path: Path | str) -> str:
    """M14 (resolved): the on-box `adapter_model.safetensors` sha256 of `adapter_dir` must
    equal `resolve_sft_pin(seed, ...)["adapter_sha256"]` BEFORE any GENTLE GPU work touches
    it. Returns the (matching) sha256 on success."""
    adapter_dir = Path(adapter_dir)
    actual_sha = _der._sha256_of(str(adapter_dir / "adapter_model.safetensors"))
    pin = resolve_sft_pin(seed, prereg, pins_path)
    expected_sha = pin.get("adapter_sha256") if pin else None
    if pin is None or actual_sha != expected_sha:
        print(f"[teacher_settle_run] M14 HALT: sft-s{seed} adapter sha256 {actual_sha!r} != "
              f"resolved pin {expected_sha!r}", file=sys.stderr)
        raise SystemExit(EXIT_M14)
    return actual_sha


# =============================================================================
# main
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None, choices=ARMS,
                     help="GENTLE only -- an argparse choices constraint, so this task cannot "
                          "silently grow a third arm.")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--quick-dir", default=str(QUICK_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--sft-train-run", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke-test / resume override")
    ap.add_argument("--delete-init-after", action="store_true")
    ap.add_argument(
        "--m8-negative-control", default=None, choices=("perturb-ref", "perturb-ref-after-check"),
        help="VALIDATION-ONLY debug switch, proving the M8 gate has teeth. Default off. "
             "run-mkg.sh never passes this outside the dedicated negative-control step.")
    ap.add_argument("--mint", action="store_true",
                     help="Mint mode: records --init-adapter's sha into mkg-sft-pins-{host}.json "
                          "and exits, without training anything.")
    ap.add_argument("--host", default=None, help="overrides socket.gethostname() (tests only)")
    ap.add_argument("--pins-path", default=None, help="overrides the default mkg-sft-pins-{host}.json path")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    host = args.host or socket.gethostname()
    quick_dir = Path(args.quick_dir)
    approval = mkg_approval_gate(quick_dir)
    prereg = load_prereg(quick_dir / "mkg-prereg.json")
    pins_path = Path(args.pins_path) if args.pins_path else default_pins_path(quick_dir, host)

    if args.mint:
        entry = mint_sft_pin(args.init_adapter, args.seed, host, pins_path)
        print(f"[teacher_settle_run] minted seed {args.seed}: {entry}", flush=True)
        return 0

    missing = [
        name for name, val in (
            ("--arm", args.arm), ("--layers", args.layers), ("--pairs", args.pairs),
            ("--out-dir", args.out_dir), ("--run-name", args.run_name),
            ("--sft-train-run", args.sft_train_run),
        ) if val is None
    ]
    if missing:
        ap.error(f"the following arguments are required for training: {', '.join(missing)}")

    g0_env_check(prereg)

    heldout_default = None
    corpus_dir = Path(args.pairs).resolve().parent
    if (corpus_dir / "heldout.json").is_file():
        heldout_default = corpus_dir / "heldout.json"
    corpus_sha_gate(args.pairs, heldout_default, prereg)

    assert_resolved_sft_pin(args.init_adapter, args.seed, prereg, pins_path)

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
        raise RuntimeError(f"[teacher_settle_run] {args.pairs} carries zero pairs")
    pairs_sha256 = _der._sha256_of(args.pairs)

    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(_lp.BASE_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered_first_prompt = template_gate(tokenizer, rows[0]["messages"])
    assert_pinned_render(rendered_first_prompt, pin_date)

    device = _lp._resolve_device()
    bf16_flag = _lp._bf16_flag_accepted()
    print(f"[teacher_settle_run] arm={args.arm} layers={args.layers} rank={rank} "
          f"seed={args.seed} device={device} bf16={bf16_flag} pin={pin_date}", flush=True)
    base_model = _lp._load_base_model(device)

    run_json: Dict[str, Any] = {
        "config": {
            "arm": args.arm, "layers": layers, "layers_arg": args.layers, "rank": rank,
            "alpha": 2 * rank, "seed": args.seed, "data_seed": args.seed,
            "device": device, "bf16": bf16_flag, "host": host,
            "pairs_sha256": pairs_sha256, "max_steps": args.max_steps,
            "approval_prereg_sha256": approval.get("prereg_json_sha256"),
            "m8_negative_control": args.m8_negative_control,
            "date_pin": {"pinned_date": pin_date, "now_calls_at_write": None},
        },
        "sft_adapter_pin": resolve_sft_pin(args.seed, prereg, pins_path)["adapter_sha256"],
        "rendered_first_prompt": rendered_first_prompt,
    }

    try:
        _run_arm(args, prereg, rows, tokenizer, base_model, layers, rank, out_dir, adapter_out,
                 bf16_flag, device, run_json)
    finally:
        run_json["config"]["date_pin"]["now_calls_at_write"] = current_now_calls()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(run_json, indent=2), encoding="utf-8")
        print(f"[teacher_settle_run] wrote {out_json_path}", flush=True)

    (out_dir / f"{args.run_name}.TRAINED").write_text("ok\n", encoding="utf-8")
    print("\n[teacher_settle_run] mechanism observables OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
