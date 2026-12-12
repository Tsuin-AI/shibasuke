"""Prove the zero-gated DUS graft is a no-op at init -- forward AND cached decode.

A single forward pass does NOT exercise the KV cache, so it cannot catch a
duplicated `layer_idx` reading the wrong cache slot. That bug shows up only after
the second decoded token, and it produces fluent nonsense rather than an error.
So this check does both, and the generation arm is the one that matters.
"""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from training import dus_graft

BASE = "HuggingFaceTB/SmolLM3-3B"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=BASE)
    ap.add_argument("--adapter", default=None, help="merged into the base before grafting")
    ap.add_argument("--sources", default="20,24,28,32")
    ap.add_argument("--placement", default="after_source",
                    choices=("after_source", "tail"))
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sources = [int(s) for s in args.sources.split(",") if s.strip()]
    tok = AutoTokenizer.from_pretrained(args.base_model)

    def build():
        m = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.float16, device_map="cuda"
        )
        if args.adapter:
            from peft import PeftModel

            m = PeftModel.from_pretrained(m, args.adapter)
            m = m.merge_and_unload()   # bake the adapter in, then freeze forever
        m.eval()
        return m

    ids = tok("The capital of France is", return_tensors="pt").input_ids

    print(f"[dus] identity check: sources={sources} adapter={args.adapter or '(none)'}")
    fwd = dus_graft.assert_identity(build, sources, prompt_ids=ids, tol=0.0,
                                    placement=args.placement)
    print(f"[dus] forward   : max|dlogit|={fwd['max_abs_logit_diff']:.3e} "
          f"layers {fwd['layers_before']}->{fwd['layers_after']} "
          f"graft_at={fwd['graft_indices']}")

    # --- cached greedy decode: the arm that catches a bad layer_idx ---
    plain = build()
    dev = next(plain.parameters()).device
    gen_kw = dict(max_new_tokens=args.new_tokens, do_sample=False, use_cache=True,
                  pad_token_id=tok.eos_token_id)
    ref_ids = plain.generate(ids.to(dev), **gen_kw)[0].tolist()
    del plain
    torch.cuda.empty_cache()

    grafted, idx = dus_graft.graft(build(), sources, placement=args.placement)
    got_ids = grafted.generate(ids.to(dev), **gen_kw)[0].tolist()
    gates = dus_graft.gate_values(grafted)

    # the gates must actually exist and be zero, or the check proved nothing
    n_trainable = dus_graft.freeze_except_graft(grafted, idx)
    del grafted
    torch.cuda.empty_cache()

    same = ref_ids == got_ids
    print(f"[dus] generate  : {'IDENTICAL' if same else 'DIVERGED'} "
          f"({args.new_tokens} greedy tokens, cache on)")
    if not same:
        print(f"  ref: {tok.decode(ref_ids)!r}")
        print(f"  got: {tok.decode(got_ids)!r}")

    ok = fwd["identical"] and same and gates == [0.0] * len(sources)
    result = {
        "verdict": "IDENTITY_HOLDS" if ok else "GRAFT_CHANGED_THE_MODEL",
        "sources": sources,
        "graft_indices": idx,
        "layers_before": fwd["layers_before"],
        "layers_after": fwd["layers_after"],
        "forward_max_abs_logit_diff": fwd["max_abs_logit_diff"],
        "forward_identical": fwd["identical"],
        "generate_identical": same,
        "gates_at_init": gates,
        "trainable_params_gates": n_trainable,
        "adapter": args.adapter,
    }
    print(f"[dus] gates={gates} trainable(gates)={n_trainable}")
    print(f"[dus] VERDICT: {result['verdict']}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
