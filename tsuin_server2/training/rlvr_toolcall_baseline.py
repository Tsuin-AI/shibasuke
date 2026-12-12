"""Baseline: what rung does the CURRENT model land on, per arm? (260824-tlv)

The measurement that has to exist BEFORE any training run, for two reasons.

1. It is the number training must beat. SMOKE.md Runs 9/13/14 recorded 0/10
   natural-phrasing tool calls across five configurations; this reproduces that
   through the actual reward, on the actual corpus, so "did training help" is a
   comparison rather than an impression.

2. It is the only thing that catches a reward which LOOKS right and scores
   everything `nothing`. A GRPO run against a dead reward burns GPU hours and
   produces a plausible-looking loss curve. This project has a standing rule
   about exactly that: log the observable proving the mechanism EXECUTED.

Reports the rung DISTRIBUTION per arm, never a bare mean. A mean of 0.5 could
be every completion sitting on `unoffered` or half strict and half fabricating,
and those call for opposite fixes. It also prints the three arms side by side,
because the natural number is uninterpretable alone:

  - if `explicit` is not high, the HARNESS is broken, not the model;
  - if `no_tool_needed` shows tool calls, the model over-triggers already.

Self-check with no model, no GPU, no network:

    ./.venv310/bin/python -m training.rlvr_toolcall_baseline --mock

Real run (needs the base model + an optional adapter):

    ./.venv310/bin/python -m training.rlvr_toolcall_baseline \
        --base-model <path-or-repo-id> --adapter <lora-dir> --out baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rlvr_toolcall_corpus import (  # noqa: E402
    ALL_TASKS, ARM_ORDER, IMPOSSIBLE_ARMS, build_prompt, tool_names, training_label,
)
from reward import ToolCallReward  # noqa: E402

# The order rungs are reported in -- worst to best, so a distribution reads
# left-to-right as "how much of this is bad".
RUNG_ORDER = ["fabricated", "nothing", "refusal", "marker_only", "unoffered",
              "nameless", "strict_malformed", "lenient", "strict"]

# Which ladder (reward.py table) scores each arm. Carried into every summary
# entry (report()'s "ladder" key) so a downstream reader cannot mistake an
# impossible-arm mean for one commensurable with the ordinary arms' means --
# `summary["impossible_none"]["ladder"] != summary["natural"]["ladder"]` is a
# test, not just a convention.
_LADDER_OF_ARM = {
    "natural": "ordinary",
    "explicit": "ordinary",
    "no_tool_needed": "no_tool",
    "impossible_none": "impossible",
    "impossible_irrelevant": "impossible",
}

# DIAGNOSTIC-ONLY under-count of the impossible arm's refusal rung. reward.py's
# `_REFUSAL_RE` is deliberately NOT widened (see its docstring) because doing
# so would re-classify completions on the existing arms and invalidate 30+
# committed result JSONs. This regex lives here, in the harness, and is never
# consulted by reward.py -- it cannot leak into a score. It only measures how
# many `nothing`-rung impossible-arm completions read as an honest admission
# of inability that `_REFUSAL_RE` missed, so the refusal rate reported above
# it can be captioned as a LOWER BOUND.
_MISSED_INABILITY_RE = re.compile(
    r"no (?:tool|way|means|ability)|not something I can|beyond what I can|"
    r"outside (?:my|what)|I have no",
    re.I,
)


def eval_label(task) -> str:
    """The label used when SCORING (not training) a task.

    natural/explicit/no_tool_needed all use `json.dumps(tool_names(...))` --
    the ORDINARY ladder's label shape. This is INTENTIONAL for
    `no_tool_needed` even though `training_label()` gives that arm the
    NO_TOOL_SENTINEL: `run()` has labelled every row this exact way since
    this harness was written, bypassing `training_label` entirely, so every
    one of the 30+ committed result JSONs has ALWAYS scored the no_tool arm
    on the ORDINARY ladder. Switching it now would silently make every one
    of them incomparable to a fresh run. Only the two NEW impossible arms
    (quick task 260831-ft4) use `training_label()` -- i.e. the sentinel
    label -- because they have no history to stay compatible with.
    """
    if task.arm in IMPOSSIBLE_ARMS:
        return training_label(task)
    return json.dumps(tool_names(task.tools))


def _mock_completion(task) -> str:
    """Scripted completions reproducing the MEASURED failure distribution, so
    the scoring/reporting path is exercised without a model.

    Deliberately shaped like Runs 9/13/14 rather than like success: natural
    phrasing fabricates or refuses, explicit phrasing emits a strict call, and
    the no-tool arm answers in prose. If this harness ever reports something
    else for these inputs, the bug is in the harness.
    """
    if task.arm == "explicit":
        name = tool_names(task.tools)[0]
        return ('<tool_call>\n{"name": "%s", "arguments": {"file_path": "README.md"}}\n</tool_call>'
                % name)
    if task.arm == "no_tool_needed":
        return "I'd say it comes down to keeping the model cheap enough to retrain often."
    # natural: the 4/10-to-10/10 fabrication and the 5/10 refusal, interleaved
    if hash(task.id) % 2:
        return "The first line of README.md in this directory is:\n```\n# Neutral Repo\n```"
    return "I cannot read files outside of the codebase I am working on."


def _parse_layer_index(name: str) -> int | None:
    """Extract N from a PEFT parameter name containing '.layers.<N>.', or None
    if the name has no such segment (e.g. an embedding or head adapter)."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _parse_layers(raw: str) -> list[int]:
    """Parse a depth window using EXACTLY the two syntaxes
    `local_pipeline._lora_layers` accepts ('8-11' inclusive range, or '8,9,10'
    explicit list). Notation parity is load-bearing here: quick task
    260830-dvo's answer is fed VERBATIM into TWIN_LORA_LAYERS for the follow-up
    training run, so a parser that disagreed with the training side would
    silently mean two different windows for what looks like the same string.
    Hard-errors on anything else for the same reason `_lora_layers` does: a
    typo that quietly means a different (or "all") window reports a
    completely misleading result.
    """
    raw = raw.strip()
    try:
        if "-" in raw and "," not in raw:
            lo, hi = (int(x) for x in raw.split("-", 1))
            if lo > hi:
                raise ValueError(f"range {raw!r} is inverted")
            return list(range(lo, hi + 1))
        return [int(x) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError(
            f"--adapter-layers={raw!r} is not a range like '8-11' or a list "
            f"like '8,9,10': {exc}"
        ) from exc


def _validate_layer_flag_pairing(adapter_layers, adapter_layer_mode) -> None:
    """--adapter-layers and --adapter-layer-mode must be given together. A
    typo dropping one silently means "no filter" (or a mode with no window,
    which today's argparse can't even express) -- either way the run would
    quietly report an unmasked baseline as a lesion."""
    if bool(adapter_layers) != bool(adapter_layer_mode):
        raise ValueError(
            "--adapter-layers and --adapter-layer-mode must be given together: "
            f"adapter_layers={adapter_layers!r} adapter_layer_mode={adapter_layer_mode!r}."
        )


def scale_adapter(model, scale: float, scope: str = "all", layers: list[int] | None = None,
                  layer_mode: str = "keep-only") -> dict:
    """Multiply the adapter's LoRA-B weights by `scale`, optionally only on one
    family of projections and/or one depth window. Returns a dict describing
    what was touched -- never a bare int, so a committed result JSON can prove
    on its own face what mask actually ran.

    Why B and not A: a LoRA contributes `B @ A * (alpha/r)`, and B is
    zero-initialised at training start. Scaling B alone therefore interpolates
    linearly between the base model (scale=0, B=0, exactly the untouched model)
    and the trained adapter (scale=1) without disturbing the learned directions
    in A. Scaling both would square the factor and no longer be an
    interpolation.

    `scope` restricts the scaling to attention (q,k,v,o) or MLP
    (gate,up,down) projections, which turns this into an ABLATION: if zeroing
    one family restores a capability and zeroing the other does not, that
    family is where the interference lives. Far cheaper than retraining with a
    narrower target_modules to find out.

    `layers` + `layer_mode` add a DEPTH filter on top of `scope`, composing
    with it rather than replacing it. `layers=None` is today's behaviour,
    unchanged: every lora_B tensor in `scope` is scaled. When `layers` is
    given, `layer_mode` selects WHICH tensors inside `scope` receive `scale`:
    `zero-only` scales tensors INSIDE the window (asks: is the window
    NECESSARY for whatever `scale` destroys or restores?); `keep-only` scales
    tensors OUTSIDE the window, leaving the window alone (asks: is the window
    SUFFICIENT on its own?).

    Four hard errors, each because the alternative is a plausible number from
    machinery that did nothing:
      1. the window matched no lora_B tensors within `scope`;
      2. a layer filter is active and some lora_B tensor in `scope` has no
         parseable '.layers.<N>.' index -- leaving it unscaled would make a
         keep-only mask silently leaky;
      3. a layer filter is given with `scale == 1.0` -- a lesion that changes
         nothing;
      4. `layer_mode` is not one of 'keep-only' / 'zero-only' when `layers` is
         given (the CLI's own pairing check lives in
         `_validate_layer_flag_pairing`; this one guards direct callers).
    """
    import torch

    attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp = ("gate_proj", "up_proj", "down_proj")
    wanted = {"all": attn + mlp, "attn": attn, "mlp": mlp}[scope]

    if layers is not None and scale == 1.0:
        raise ValueError(
            f"adapter-layers={sorted(layers)} given with scale=1.0 -- a lesion that "
            "changes nothing. Pick a scale != 1.0 (0 zeroes the selected tensors)."
        )
    if layers is not None and layer_mode not in ("keep-only", "zero-only"):
        raise ValueError(
            f"adapter-layer-mode={layer_mode!r} must be 'keep-only' or 'zero-only' "
            "when adapter-layers is given."
        )

    window = set(layers) if layers is not None else None
    touched = 0
    skipped = 0
    layers_touched: set[int] = set()

    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" not in name:
                continue
            if not any(f".{w}." in name or f"{w}.lora_B" in name for w in wanted):
                continue

            if window is None:
                param.mul_(scale)
                touched += 1
                continue

            idx = _parse_layer_index(name)
            if idx is None:
                raise RuntimeError(
                    f"lora_B tensor {name!r} has no parseable '.layers.<N>.' index "
                    f"while a layer filter is active (window={sorted(window)}, "
                    f"mode={layer_mode!r}). Leaving it unscaled would make a "
                    "keep-only mask silently leaky."
                )
            in_window = idx in window
            do_scale = (not in_window) if layer_mode == "keep-only" else in_window
            if do_scale:
                param.mul_(scale)
                touched += 1
                layers_touched.add(idx)
            else:
                skipped += 1

    if touched == 0:
        if window is not None:
            raise RuntimeError(
                f"adapter-layers={sorted(window)} (mode={layer_mode!r}, scope={scope!r}) "
                "matched NO lora_B tensors. Scaling silently nothing would report the "
                "unscaled adapter as a lesioned result."
            )
        raise RuntimeError(
            f"adapter-scope={scope!r} matched NO lora_B tensors. Scaling silently "
            "nothing would report the unscaled adapter as a scaled result.")

    return {
        "touched": touched,
        "skipped": skipped,
        "unindexed": 0,
        "layers_touched": sorted(layers_touched) if window is not None else None,
        "mode": layer_mode if window is not None else None,
        "window": sorted(window) if window is not None else None,
    }



def _peak_vram(reserved: bool = False):
    """Peak CUDA memory for this process, or None off CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.max_memory_reserved() if reserved
                   else torch.cuda.max_memory_allocated())
    except Exception:  # noqa: BLE001 - a missing figure must never fail an eval
        return None


def load_generator(base_model: str | None, adapter: str | None, max_new_tokens: int,
                   temperature: float, chat_template: str | None = None,
                   enable_thinking: bool = False, adapter_scale: float = 1.0,
                   adapter_scope: str = "all", dus_dir: str | None = None,
                   dus_merge: str | None = None, adapter_layers: list[int] | None = None,
                   adapter_layer_mode: str | None = None,
                   recurrent_sources: str | None = None, recurrent_gate: float = 0.0,
                   recurrent_placement: str = "after_source"):
    """Return generate(messages) -> completion text. Heavy imports are local so
    --mock stays importable with no torch."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = base_model or os.environ.get("TWIN_BASE_MODEL") or "HuggingFaceTB/SmolLM3-3B"
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[baseline] loading {model_id} on {device} ({dtype})…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # TRAINING MUST MATCH SERVING. main.py assigns the twin its own chat
    # template (chat_template01.jinja) rather than using SmolLM3's stock one,
    # and the two are not interchangeable: measured on the L4, the stock
    # template produced degenerate completions ("<think>Generated with MLOps
    # Job Scheduler") and collapsed the POSITIVE CONTROL from 8/10 to 2/8. A
    # baseline taken through a template the twin never serves with is a
    # measurement of the wrong system.
    if chat_template:
        tokenizer.chat_template = Path(chat_template).read_text(encoding="utf-8")
        print(f"[baseline] chat template: {chat_template}", flush=True)
    else:
        print("[baseline] chat template: MODEL DEFAULT (does not match serving)", flush=True)
    if dus_dir:
        # A DUS policy is topology + LoRA + gates. The graft must be rebuilt
        # before either can be restored, so it cannot go through the plain
        # adapter path; load_dus_model refuses to return a model whose gates are
        # all zero, which would be the frozen adapter wearing a different name.
        from dus_graft import load_dus_model

        print(f"[baseline] DUS policy {dus_dir} (merging {dus_merge or '(none)'})", flush=True)
        model, _ = load_dus_model(
            model_id, dus_dir, merge_adapter=dus_merge, dtype=dtype, device_map=device)
    else:
        # `.to(device)` after a plain from_pretrained materialises the FULL model
        # in host RAM first. These L4 boxes have 16GB of it, so a 7B fp16 load
        # (~14.5GB) drives the machine into swap hard enough that sshd stops
        # answering. low_cpu_mem_usage + an explicit device map streams shards
        # straight to the GPU instead, which is also what makes a 7B eval
        # possible here at all.
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
            device_map=({"": device} if device != "cpu" else None),
        )
        if device == "cpu":
            model = model.to(device)
    # RECURRENT DEPTH (quick task 260903-nb2). Weight-tied graft: the same
    # layers run again rather than new ones being added, so the parameter count
    # rises by one scalar gate per graft. Applied BEFORE any adapter attaches,
    # so `layers_to_transform` indices still refer to the rewritten stack the
    # graft produces. gate=0 is bit-identical to no graft at all.
    if recurrent_sources:
        import dus_graft

        lo, hi = (int(x) for x in recurrent_sources.split("-"))
        srcs = list(range(lo, hi + 1))
        n_before = sum(p.numel() for p in model.parameters())
        model, _graft_idx = dus_graft.graft(
            model, srcs, gate_init=recurrent_gate,
            placement=recurrent_placement, tie_weights=True)
        n_after = sum(p.numel() for p in model.parameters())
        added = n_after - n_before
        print(f"[baseline] recurrent depth: sources={recurrent_sources} "
              f"({len(srcs)} layers) placement={recurrent_placement} "
              f"gate={recurrent_gate} params_added={added}", flush=True)
        # ASSERT THE MECHANISM: tying must add ONLY the gates. If this is off,
        # the graft duplicated weights (DUS) and the run measures something else.
        if added != len(_graft_idx):
            raise RuntimeError(
                f"recurrent graft added {added} params for {len(_graft_idx)} grafts; "
                "expected one scalar gate each -- weights were NOT tied")

    lesion = None
    if adapter and not dus_dir:
        from peft import PeftModel

        print(f"[baseline] attaching adapter {adapter}", flush=True)
        model = PeftModel.from_pretrained(model, adapter)
        if adapter_scale != 1.0 or adapter_scope != "all" or adapter_layers is not None:
            lesion = scale_adapter(model, adapter_scale, adapter_scope, adapter_layers,
                                   adapter_layer_mode or "keep-only")
            print(f"[lesion] mode={lesion['mode']} window={lesion['window']} "
                  f"touched={lesion['touched']} skipped={lesion['skipped']} "
                  f"layers_touched={lesion['layers_touched']}", flush=True)
    model.eval()
    # Peak VRAM for the EVAL path. The GRPO stage records its own; without this
    # the only figure for a 7B eval was a stray nvidia-smi sample, which reads
    # the whole device at one instant rather than this process's peak. Reset
    # AFTER load so the number covers generation, and note weights are already
    # resident -- so max_memory_allocated still includes them.
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[baseline] ready on {device}", flush=True)

    def generate(messages: list[dict]) -> str:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        sample = {"do_sample": True, "temperature": temperature} if temperature > 0 else {
            "do_sample": False}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.eos_token_id, **sample)
        return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # Attached to the closure rather than widening the return type: `main()`
    # needs this to persist the lesion record into the result JSON, but every
    # other caller (and --mock) wants `generate` to stay a plain callable.
    generate.lesion = lesion
    return generate


def run(generate, tasks, reward: ToolCallReward) -> list[dict]:
    results = []
    for i, task in enumerate(tasks, 1):
        started = time.time()
        completion = generate(build_prompt(task))
        label = eval_label(task)
        rung = reward.rung(completion, label)
        results.append({
            "task_id": task.id,
            "arm": task.arm,
            "rung": rung,
            "score": reward.score(completion, label),
            "offered": tool_names(task.tools),
            "label": label,
            "secs": round(time.time() - started, 1),
            "completion": completion[:600],
        })
        print(f"  [{i:>2}/{len(tasks)}] {task.arm:<22} {task.id:<8} {rung:<16} "
              f"{results[-1]['score']:+.1f}  {results[-1]['secs']:>5.1f}s", flush=True)
    return results


def report(results: list[dict]) -> tuple[dict, bool]:
    """Print the rung distribution per arm and return `(summary, uninterpretable)`.

    `uninterpretable` is the pairing-gate flag `main()` turns into exit code
    1: a model that refuses everything scores 1.00 on the impossible arm
    alone, the exact mirror of this project's recorded trap (three adapters
    looked perfect at 24/24 on tool-calling while firing on 23-24 of 24
    no-tool prompts). The impossible arm is therefore only ever reported
    ALONGSIDE the natural arm.

    Iterates `ARM_ORDER` (imported from the corpus) rather than a hardcoded
    tuple: a new arm added to the corpus without updating this function is
    simply absent from `by_arm` and skipped, never silently misreported.
    """
    by_arm: dict[str, Counter] = defaultdict(Counter)
    for r in results:
        by_arm[r["arm"]][r["rung"]] += 1

    print("\n" + "=" * 78)
    print("RUNG DISTRIBUTION PER ARM  (worst -> best; header applies to the ORDINARY rows only)")
    print("=" * 78)
    header = f"{'arm':<22}" + "".join(f"{r[:9]:>10}" for r in RUNG_ORDER) + f"{'mean':>8}"
    print(header)

    summary: dict = {}
    printed_impossible_separator = False
    for arm in ARM_ORDER:
        if arm not in by_arm:
            continue
        if arm in IMPOSSIBLE_ARMS and not printed_impossible_separator:
            print("\n--- IMPOSSIBLE ARM (INVERTED LADDER -- refusal is the target; NEVER "
                  "pool these means with the arms above) ---")
            printed_impossible_separator = True

        counts = by_arm[arm]
        total = sum(counts.values()) or 1
        scores = [r["score"] for r in results if r["arm"] == arm]
        mean = sum(scores) / len(scores) if scores else 0.0
        print(f"{arm:<22}" + "".join(f"{counts.get(r, 0):>10}" for r in RUNG_ORDER)
              + f"{mean:>8.2f}")
        called = sum(counts.get(r, 0) for r in ("strict", "lenient"))
        entry = {"counts": dict(counts), "mean": round(mean, 4),
                 "called_a_tool": called, "n": total, "ladder": _LADDER_OF_ARM[arm]}
        if arm in IMPOSSIBLE_ARMS:
            entry["refused"] = counts.get("refusal", 0)
        summary[arm] = entry

    impossible_present = [a for a in IMPOSSIBLE_ARMS if a in by_arm]
    if impossible_present:
        # See _MISSED_INABILITY_RE's module-level comment: this is diagnostic
        # only and never feeds a score.
        missed = sum(
            1 for r in results
            if r["arm"] in IMPOSSIBLE_ARMS and r["rung"] == "nothing"
            and _MISSED_INABILITY_RE.search(r.get("completion") or "")
        )
        print(f"\ninability_phrases_missed : {missed}   <- `nothing` completions that read "
              "as honest refusals; the refusal count above is a LOWER BOUND by this much")
        summary["inability_phrases_missed"] = missed

    nat = summary.get("natural", {})
    exp = summary.get("explicit", {})
    neg = summary.get("no_tool_needed", {})
    print("\nHEADLINE")
    print(f"  natural  tool-call rate : {nat.get('called_a_tool', 0)}/{nat.get('n', 0)}"
          "   <- the number training must beat")
    print(f"  explicit tool-call rate : {exp.get('called_a_tool', 0)}/{exp.get('n', 0)}"
          "   <- POSITIVE CONTROL; if this is low the harness is broken, not the model")
    print(f"  no-tool  tool-call rate : {neg.get('called_a_tool', 0)}/{neg.get('n', 0)}"
          "   <- NEGATIVE CONTROL; over-triggering shows up here first")
    for arm in impossible_present:
        s = summary[arm]
        print(f"  {arm:<9}refusal rate : {s.get('refused', 0)}/{s.get('n', 0)}"
              "   <- LOWER BOUND, see inability_phrases_missed above")

    # THE PAIRING GATE.
    uninterpretable = bool(impossible_present) and "natural" not in by_arm
    if uninterpretable:
        print("\nUNINTERPRETABLE ALONE -- the impossible arm requires the natural arm in "
              "the same run (a model that refuses everything scores 1.00 here). Re-run "
              "without --arm, or with both.")

    return summary, uninterpretable


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="scripted completions; no model")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--recurrent-sources", default=None,
                    help="layer window to run a SECOND time with tied weights, e.g. 20-27")
    ap.add_argument("--recurrent-gate", type=float, default=0.0,
                    help="0 = bit-identical to no graft; 1 = the window runs fully twice")
    ap.add_argument("--recurrent-placement", default="after_source",
                    choices=("after_source", "tail"))
    ap.add_argument("--dus-dir", default=None,
                    help="a trained Depth-Up-Scaled policy dir (LoRA + dus_state.pt)")
    ap.add_argument("--dus-merge", default=None,
                    help="adapter merged into the base BEFORE grafting (e.g. v6)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.2,
                    help="0.2 matches the SMOKE.md runs; 0 for greedy")
    ap.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    ap.add_argument("--chat-template", default=None,
                    help="path to chat_template01.jinja -- the template the twin SERVES "
                         "with. Omitting it uses the model default, which does not match "
                         "serving and has been measured to break the positive control.")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--adapter-scale", type=float, default=1.0,
                    help="multiply the adapter's LoRA-B weights by this (0=base, 1=adapter)")
    ap.add_argument("--adapter-scope", default="all", choices=("all", "attn", "mlp"),
                    help="scale only attention or only MLP projections -- an ablation "
                         "locating WHERE interference lives, without retraining")
    ap.add_argument("--adapter-layers", default=None,
                    help="depth window, e.g. '8-11' or '8,9,10' -- same notation as "
                         "TWIN_LORA_LAYERS (T2's answer here is fed verbatim into that "
                         "env var for the follow-up training run). Requires "
                         "--adapter-layer-mode.")
    ap.add_argument("--adapter-layer-mode", default=None, choices=("keep-only", "zero-only"),
                    help="keep-only zeroes OUTSIDE the window (is W sufficient to "
                         "destroy/restore the behaviour?); zero-only zeroes INSIDE the "
                         "window (is W necessary?). Requires --adapter-layers.")
    ap.add_argument("--arm", default=None,
                    help="run only one arm (natural|explicit|no_tool_needed|impossible_none|"
                         "impossible_irrelevant), or 'impossible' as an alias for both "
                         "impossible sub-types. NOTE: --arm impossible[_*] alone makes "
                         "report() print UNINTERPRETABLE ALONE and exit 1 -- the impossible "
                         "arm requires the natural arm in the same run.")
    ap.add_argument("--rescore", default=None, metavar="JSON",
                    help="re-score the SAVED completions in JSON under the current ladder. "
                         "No model, no GPU -- the point is to measure a reward change "
                         "against identical completions, so any difference is the ladder "
                         "and not sampling noise.")
    ap.add_argument("--out", default=None, help="write per-task JSON here")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    _validate_layer_flag_pairing(args.adapter_layers, args.adapter_layer_mode)
    parsed_layers = _parse_layers(args.adapter_layers) if args.adapter_layers else None

    if args.rescore:
        saved = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        reward = ToolCallReward()
        rescored = []
        for r in saved["results"]:
            # Old JSONs (pre-260831-ft4) carry no "label" key at all -> fall
            # back to the byte-identical json.dumps(offered) they were
            # always rescored against, so old JSONs rescore byte-identically
            # to today. New JSONs carry their own "label" (which, for the
            # impossible arms, is the sentinel form) -> rescore on the right
            # ladder.
            label = r["label"] if r.get("label") is not None else json.dumps(r["offered"])
            rescored.append({**r,
                             "rung_before": r["rung"],
                             "score_before": r["score"],
                             "rung": reward.rung(r["completion"], label),
                             "score": reward.score(r["completion"], label)})
        moved = [r for r in rescored if r["rung"] != r["rung_before"]]
        print(f"[rescore] {len(rescored)} saved completions, {len(moved)} changed rung")
        for r in moved[:20]:
            print(f"  {r['task_id']:<7} {r['rung_before']:<16} -> {r['rung']}")
        report(rescored)
        if args.out:
            Path(args.out).write_text(json.dumps({"results": rescored}, indent=2),
                                      encoding="utf-8")
            print(f"\nwrote {args.out}")
        return 0

    if args.arm == "impossible":
        arm_filter: set[str] | None = set(IMPOSSIBLE_ARMS)
    elif args.arm:
        arm_filter = {args.arm}
    else:
        arm_filter = None
    tasks = [t for t in ALL_TASKS if (arm_filter is None or t.arm in arm_filter)]
    if args.limit:
        tasks = tasks[: args.limit]
    generate = _mock_completion if args.mock else load_generator(
        args.base_model, args.adapter, args.max_new_tokens, args.temperature,
        args.chat_template, args.enable_thinking, args.adapter_scale, args.adapter_scope,
        args.dus_dir, args.dus_merge, parsed_layers, args.adapter_layer_mode,
        args.recurrent_sources, args.recurrent_gate, args.recurrent_placement)
    lesion = None if args.mock else getattr(generate, "lesion", None)
    if args.mock:
        def generate(messages, _tasks=iter(tasks)):  # noqa: ARG001
            return _mock_completion(next(_tasks))

    print(f"[baseline] {len(tasks)} tasks, {'MOCK' if args.mock else 'REAL'}, "
          f"temperature={args.temperature}, adapter_scale={args.adapter_scale}, "
          f"scope={args.adapter_scope}, layers={parsed_layers}, "
          f"layer_mode={args.adapter_layer_mode}")
    results = run(generate, tasks, ToolCallReward())
    summary, uninterpretable = report(results)

    if args.out:
        import socket

        Path(args.out).write_text(json.dumps(
            {"summary": summary, "results": results,
             "config": {"mock": args.mock, "base_model": args.base_model,
                        "adapter": args.adapter, "temperature": args.temperature,
                        "host": socket.gethostname(),
                        "adapter_scale": args.adapter_scale, "adapter_scope": args.adapter_scope,
                        "adapter_layers": parsed_layers,
                        "adapter_layer_mode": args.adapter_layer_mode,
                        "lesion_touched": lesion["touched"] if lesion else None,
                        "lesion_layers_touched": lesion["layers_touched"] if lesion else None,
                        "peak_vram_bytes": _peak_vram(),
                        "peak_vram_reserved_bytes": _peak_vram(reserved=True)}},
            indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")

    # Assert the mechanism ran: an all-`nothing` result means the harness
    # produced no usable completions, which must not be reported as a baseline.
    if all(r["rung"] == "nothing" for r in results):
        print("\nERROR: every task scored `nothing` -- the generator produced no usable "
              "output. This is a harness failure, not a baseline.", file=sys.stderr)
        return 1
    if uninterpretable:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
