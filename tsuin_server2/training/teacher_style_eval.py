"""Teacher-style lesion eval harness (260913-jo2 T2). Loads stock SmolLM3-3B in bf16 ONCE,
optionally attaches the Stage-1 adapter, and runs a LIST of configs (STOCK/POSCTRL need no
adapter at all and run in a separate invocation; INTACT/ZEROED/keep-only/zero-only/drift all
share one loaded, adapter-attached model within a single invocation).

Reuses (never reimplements): `rlvr_toolcall_baseline.scale_adapter` for the keep-only/
zero-only/zeroed lesion masks, `teacher_corpus.generate_drafts_hf` for batched left-padded
generation (the SAME function that produced the corpus's rejected drafts, per CD-8/PR-2), and
`teacher_style.markers`/`style_score` for scoring.

    ./.venv310/bin/python -m training.teacher_style_eval model-configs \\
        --configs configs-lesion.json --heldout .../corpus/heldout.json \\
        --pairs .../corpus/pairs-train.json --adapter ~/out/jo2/stage1/full-s11/adapter \\
        --out-dir .../results/stage1

    ./.venv310/bin/python -m training.teacher_style_eval reference \\
        --field chosen --name oracle --heldout .../corpus/heldout.json \\
        --out .../results/stage1/oracle.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_style as ts  # noqa: E402
import teacher_corpus as tc  # noqa: E402
from rlvr_toolcall_baseline import scale_adapter, _validate_layer_flag_pairing  # noqa: E402

EXIT_M6 = 15
K_SAMPLES = 2
GENERATE_KWARGS: Dict[str, Any] = {
    "do_sample": True, "temperature": 0.4, "top_p": 0.9, "max_new_tokens": 350,
}

#: a completion is treated as "ran to the cap" at this fraction of `max_new_tokens`.
CAP_HIT_FRACTION = 0.95


def count_generated_tokens(raw_text: str, tokenizer) -> Optional[int]:
    """Length of a completion in the GENERATOR's own tokens, or None without a tokenizer.

    Measured on the RAW completion, because that is what `max_new_tokens` bounded --
    `normalize_completion` strips think blocks and would undercount.
    """
    if tokenizer is None:
        return None
    return len(tokenizer(raw_text or "", add_special_tokens=False)["input_ids"])


def cap_hit_from_tokens(raw_text: str, tokenizer, max_new_tokens: Optional[int] = None,
                        fraction: float = CAP_HIT_FRACTION) -> Optional[bool]:
    """Did this completion run to the generation cap? TOKENS against a TOKEN budget.

    Returns **None** -- explicitly unavailable -- when no tokenizer is supplied. It must never
    return False in that case: a truncation detector that cannot fire is worse than an absent
    one, and this project's own results (`truncation-is-non-termination`,
    `coding-ladder-is-a-truncation-detector`) turn on being able to see truncation.

    The defect this replaces (260922-qdr DEF-1) compared ``len(tokenize_words(text))`` -- a
    WORD count -- against ``max_new_tokens``. At 350 it demanded >= 332.5 WORDS when the
    longest completion on record is 215, so it read False on all 55,836 completions ever
    committed here, truncated or not.
    """
    n = count_generated_tokens(raw_text, tokenizer)
    if n is None:
        return None
    budget = GENERATE_KWARGS["max_new_tokens"] if max_new_tokens is None else max_new_tokens
    return n >= fraction * budget


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_heldout(path: Path | str) -> List[Dict[str, Any]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return sorted(records, key=lambda r: r["id"])


def extract_essay_from_user_turn(user_text: str) -> str:
    marker = "Student submission:\n"
    idx = user_text.find(marker)
    return user_text[idx + len(marker):] if idx != -1 else user_text


def first_train_example(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The first train pair by sorted id -- POSCTRL's one fixed in-context example
    (PR-8: 'the first train essay by sorted id, with its chosen as final')."""
    ordered = sorted(pairs, key=lambda p: p["id"])
    p = ordered[0]
    essay_text = extract_essay_from_user_turn(p["messages"][1]["content"])
    chosen_text = p["messages"][3]["content"]
    return {"id": p["id"], "student": p["student"], "submission": essay_text, "final": chosen_text}


def build_posctrl_messages(
    record: Dict[str, Any], example: Dict[str, Any],
    teacher_name: str = tc.TEACHER_NAME, rubric_text: str = None,
) -> List[Dict[str, str]]:
    """stock + ONE in-context correction, via `_build_messages`'s `examples` path -- no
    style notes (PR-8)."""
    rubric_text = rubric_text if rubric_text is not None else ts.GENERIC_RUBRIC_TEXT
    topic_text = tc.TOPIC_TEXT[record["topic_id"]]
    title = f"Argumentative Essay: {topic_text}"
    examples = [{"record": {
        "student": example["student"], "submission": example["submission"], "final": example["final"],
    }}]
    return ts.build_messages(teacher_name, rubric_text, title, record["submission"], examples, 0, [], record["student"])


def messages_for_config(record: Dict[str, Any], config: Dict[str, Any], example: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    if config.get("posctrl"):
        if example is None:
            raise ValueError("posctrl config requires an in-context example")
        return build_posctrl_messages(record, example)
    return record["eval_messages"]


def render_prompts(
    tokenizer, records: Sequence[Dict[str, Any]], config: Dict[str, Any],
    example: Optional[Dict[str, Any]] = None, k: int = K_SAMPLES,
) -> List[str]:
    """Batch composition fixed by sorted essay id (PR-2): essay-major, then sample --
    [(essay0,s0), (essay0,s1), (essay1,s0), ...]."""
    prompts: List[str] = []
    for record in records:
        messages = messages_for_config(record, config, example)
        rendered = tc.render_prompt(tokenizer, messages)
        prompts.extend([rendered] * k)
    return prompts


def clone_lora_b(model) -> Dict[str, Any]:
    return {name: param.detach().clone() for name, param in model.named_parameters() if "lora_B" in name}


def restore_lora_b(model, clones: Dict[str, Any]) -> float:
    """Restore every cloned lora_B tensor, then assert max |dB| == 0 (M6) -- before EVERY
    next mask, per PR-14."""
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in clones:
                param.copy_(clones[name])

    max_diff = 0.0
    for name, param in model.named_parameters():
        if name in clones:
            d = (param.detach() - clones[name]).abs().max().item()
            max_diff = max(max_diff, d)
    if max_diff != 0.0:
        print(f"[teacher_style_eval] M6 HALT: lora_B restore left max|dB|={max_diff} != 0", file=sys.stderr)
        raise SystemExit(EXIT_M6)
    return max_diff


def apply_lesion(model, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns the `scale_adapter` lesion record, or None when the config leaves the
    (already B-restored) adapter untouched -- INTACT and INTACT-drift (scale=1.0, no
    layer filter): a no-op scale by 1.0 over the whole adapter is not a lesion, and
    `scale_adapter` itself refuses scale=1.0 combined with a layer filter."""
    scale = config.get("scale")
    layers = config.get("layers")
    layer_mode = config.get("layer_mode")
    if scale is None:
        return None
    if scale == 1.0 and layers is None:
        return None
    _validate_layer_flag_pairing(layers, layer_mode)
    return scale_adapter(model, scale, "all", layers, layer_mode or "keep-only")


def normalize_and_score(raw_text: str, record: Dict[str, Any], roster: Sequence[str]) -> Dict[str, Any]:
    """PR-7: scoring runs on think-strip + _normalize_headers ONLY -- `_fix_student_name`
    and `_strip_rewrites` are NOT applied (they would hide exactly what the guards
    measure)."""
    normalized = ts.normalize_completion(raw_text)
    m = ts.markers(normalized, record["submission"], record["student"], list(roster))
    return {"text": normalized, "markers": m, "S": ts.style_score(m)}


def score_config_completions(
    records: Sequence[Dict[str, Any]], raw_completions: Sequence[str], k: int = K_SAMPLES,
    tokenizer=None, max_new_tokens: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """`cap_hit` is None unless a `tokenizer` is supplied -- see `cap_hit_from_tokens`."""
    roster = tc.FULL_ROSTER
    out: List[Dict[str, Any]] = []
    idx = 0
    for record in records:
        for sample_i in range(k):
            raw = raw_completions[idx]
            idx += 1
            scored = normalize_and_score(raw, record, roster)
            cap_hit = cap_hit_from_tokens(raw, tokenizer, max_new_tokens)
            out.append({
                "essay_id": record["id"], "topic_id": record["topic_id"], "sample_index": sample_i,
                "raw_text": raw, **scored, "words": scored["markers"]["word_count"], "cap_hit": cap_hit,
                "completion_tokens": count_generated_tokens(raw, tokenizer),
            })
    return out


def _rouge_l_safe(prediction: str, reference: str) -> Optional[float]:
    try:
        from eval_harness import _rouge_l

        return _rouge_l(prediction, reference)
    except Exception:  # noqa: BLE001 -- secondary metric only, never gates
        return None


def aggregate_completions(records: Sequence[Dict[str, Any]], scored: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(scored)
    mean_s = sum(c["S"] for c in scored) / n if n else 0.0
    guard_rates = {
        k: sum(1 for c in scored if c["markers"].get(k)) / n if n else 0.0
        for k in ts.GUARD_KEYS
    }
    marker_rates = {
        k: sum(1 for c in scored if c["markers"].get(k)) / n if n else 0.0
        for k in ts.STYLE_MARKER_KEYS
    }
    mean_words = sum(c["words"] for c in scored) / n if n else 0.0
    # None means UNAVAILABLE, never "no truncation": if any completion could not be measured
    # in tokens, the rate is not reported at all.
    cap_hits = [c.get("cap_hit") for c in scored]
    cap_hit_available = bool(n) and all(h is not None for h in cap_hits)
    cap_hit_rate = (sum(1 for h in cap_hits if h) / n) if cap_hit_available else None

    by_essay = {r["id"]: r for r in records}
    rouge_vals = []
    for c in scored:
        rec = by_essay.get(c["essay_id"])
        if rec and rec.get("chosen"):
            score = _rouge_l_safe(c["text"], rec["chosen"])
            if score is not None:
                rouge_vals.append(score)
    mean_rouge_l = (sum(rouge_vals) / len(rouge_vals)) if rouge_vals else None

    return {
        "n": n, "mean_s": mean_s, "guard_rates": guard_rates, "marker_rates": marker_rates,
        "mean_words": mean_words, "cap_hit_rate": cap_hit_rate,
        "cap_hit_available": cap_hit_available, "mean_rouge_l": mean_rouge_l,
    }


def run_config(
    model, tokenizer, clones: Optional[Dict[str, Any]], records: Sequence[Dict[str, Any]],
    config: Dict[str, Any], example: Optional[Dict[str, Any]], adapter_path: Optional[str],
    heldout_sha256: str,
) -> Dict[str, Any]:
    from transformers import set_seed

    if clones is not None:
        restore_lora_b(model, clones)
    lesion = apply_lesion(model, config) if clones is not None else None

    set_seed(config["eval_seed"])
    prompts = render_prompts(tokenizer, records, config, example)
    raw = tc.generate_drafts_hf(model, tokenizer, prompts, batch_size=min(16, len(prompts)), **GENERATE_KWARGS)
    scored = score_config_completions(records, raw, k=K_SAMPLES, tokenizer=tokenizer,
                                      max_new_tokens=GENERATE_KWARGS["max_new_tokens"])
    agg = aggregate_completions(records, scored)

    template_sha = sha256_text(tokenizer.chat_template or "")
    date_line_match = re.search(r"(?im)^today('?s)? date:? .*$", prompts[0]) if prompts else None

    return {
        "config": {
            "name": config["name"], "adapter": adapter_path, "adapter_scale": config.get("scale"),
            "adapter_layers": config.get("layers"), "adapter_layer_mode": config.get("layer_mode"),
            "lesion_touched": lesion["touched"] if lesion else None,
            "lesion_layers_touched": lesion["layers_touched"] if lesion else None,
            "host": socket.gethostname(), "eval_seed": config["eval_seed"],
            "template_sha256": template_sha, "resolved_generation_config": GENERATE_KWARGS,
            "date_line": date_line_match.group(0) if date_line_match else None,
            "posctrl": bool(config.get("posctrl")),
        },
        "heldout_sha256": heldout_sha256,
        "completions": scored,
        "aggregate": agg,
    }


def score_reference(records: Sequence[Dict[str, Any]], field: str, name: str, heldout_sha256: str) -> Dict[str, Any]:
    """ORACLE (`field='chosen'`, `has_valid_chosen` subset only) / REJECTED-REF
    (`field='rejected'`, full set) -- scored on CPU, no model at all."""
    roster = tc.FULL_ROSTER
    usable = [r for r in records if r.get(field)] if field == "chosen" else records
    scored = []
    for r in usable:
        text = r.get(field) or ""
        m = ts.markers(text, r["submission"], r["student"], list(roster))
        scored.append({
            "essay_id": r["id"], "topic_id": r["topic_id"], "sample_index": 0, "raw_text": text,
            "text": text, "markers": m, "S": ts.style_score(m), "words": m["word_count"],
            # a reference text was never GENERATED, so no cap applied to it. False here is a
            # measurement, not a missing one -- unlike an unmeasurable completion, which is None.
            "cap_hit": False, "completion_tokens": None,
        })
    agg = aggregate_completions(records, scored)
    return {
        "config": {"name": name, "adapter": None, "adapter_scale": None, "adapter_layers": None,
                    "adapter_layer_mode": None, "lesion_touched": None, "lesion_layers_touched": None,
                    "host": socket.gethostname(), "eval_seed": None, "field": field},
        "heldout_sha256": heldout_sha256,
        "completions": scored,
        "aggregate": agg,
    }


# =============================================================================
# CLI
# =============================================================================


def cmd_model_configs(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    heldout = load_heldout(args.heldout)
    heldout_sha256 = sha256_file(args.heldout)
    configs = json.loads(Path(args.configs).read_text(encoding="utf-8"))

    example = None
    if any(c.get("posctrl") for c in configs):
        pairs_data = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
        example = first_train_example(pairs_data["pairs"])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        device_map=({"": "cuda"} if torch.cuda.is_available() else None),
    )
    if not torch.cuda.is_available():
        model = model.to("cpu")

    clones = None
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        clones = clone_lora_b(model)
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for config in configs:
        result = run_config(model, tokenizer, clones, heldout, config, example, args.adapter, heldout_sha256)
        out_path = out_dir / f"{config['name']}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out_dir / f"{config['name']}.DONE").write_text("ok\n", encoding="utf-8")
        with open(out_dir / "progress.txt", "a", encoding="utf-8") as f:
            f.write(f"{config['name']} mean_s={result['aggregate']['mean_s']:.4f}\n")
        print(f"[teacher_style_eval] {config['name']}: mean_s={result['aggregate']['mean_s']:.4f}", flush=True)
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    heldout = load_heldout(args.heldout)
    heldout_sha256 = sha256_file(args.heldout)
    result = score_reference(heldout, args.field, args.name, heldout_sha256)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[teacher_style_eval] {args.name}: mean_s={result['aggregate']['mean_s']:.4f} n={result['aggregate']['n']}")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_style_eval: lesion eval harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("model-configs")
    p1.add_argument("--configs", required=True)
    p1.add_argument("--heldout", required=True)
    p1.add_argument("--pairs", default=None, help="required if any config has posctrl=true")
    p1.add_argument("--adapter", default=None)
    p1.add_argument("--model", default="HuggingFaceTB/SmolLM3-3B")
    p1.add_argument("--out-dir", required=True)
    p1.set_defaults(func=cmd_model_configs)

    p2 = sub.add_parser("reference")
    p2.add_argument("--heldout", required=True)
    p2.add_argument("--field", required=True, choices=("chosen", "rejected"))
    p2.add_argument("--name", required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_reference)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
