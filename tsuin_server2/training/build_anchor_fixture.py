"""One-time generator for the ~8% STOCK-COMPLETION ANCHOR fixture
(quick task 261031-rmz, Stage A5; user decision Q1 = "cached stock fixture").

WHAT IT DOES
    Loads the BASE model (no adapter), runs it over the eval-shaped prompts in
    `training/anchor_prompts.json` (identity / refusal / tool-call; each the exact
    system + tool[question] shape the twin trains and serves on) and writes the
    model's OWN stock completions to a jsonl fixture:

        <data dir>/_anchor/stock_fixture.jsonl      (override: --out)

    Each line is a training row whose assistant TARGET is the stock completion:

        {"id", "kind", "messages": [system, tool, {"role":"assistant","content":<stock>}],
         "source": "stock-base-model", "base_model", "generated_at", ...}

    At train time `local_pipeline._sft_anchor_kwargs` -> `dataset_builder.
    build_sft_dataset` mixes ~TWIN_SFT_ANCHOR_FRAC (default 0.08) of the SFT corpus
    from these rows. The targets MUST be the stock model's own completions: a
    shuffled-target control kept the refusal benefit but LOST the calling benefit.
    No per-run generation happens during training -- this is the only GPU step.

HOW TO RUN (NOT run in this repo's CI / on the dev Mac -- needs the base model and
    ideally a CUDA box; idle-guard it, never run it while training or serving
    holds the GPU):

        python tsuin_server2/training/build_anchor_fixture.py --dev-name "<Dev Name>"

    `--dev-name` fills `{dev_name}` in the system turn. Generation mirrors the
    serving path: `enable_thinking=False` (renders "/no_think"), greedy,
    `no_repeat_ngram_size` (default 6) to stop degenerate loops from becoming
    training targets, <= 350 new tokens (the CLAUDE.md context budget: prompt + 350).

    `data/` is gitignored, so the fixture is box-local: generate it on every box
    that trains (or pass --out / TWIN_SFT_ANCHOR_FIXTURE to point at a shared
    path). Re-running overwrites; completions that are empty, unterminated
    (hit the token cap without finishing) or degenerate are DROPPED and reported
    rather than written, so a bad row can never become an anchor target.

The pure helpers (`load_prompts`, `render_messages`, `split_think`, `make_fixture_row`,
`write_fixture`) import no torch/transformers so they are unit-tested on CPU;
only `generate_completions` / `main` load the model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

DEFAULT_PROMPTS_PATH = _THIS_DIR / "anchor_prompts.json"
DEFAULT_MAX_NEW_TOKENS = 350
DEFAULT_NO_REPEAT_NGRAM = 6
FIXTURE_SOURCE = "stock-base-model"


def load_prompts(path) -> list[dict]:
    """Read the committed prompt set. Raises on a malformed file -- this is a
    committed asset, not user input."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    prompts = doc["prompts"]
    seen: set = set()
    for p in prompts:
        pid = p["id"]
        if pid in seen:
            raise ValueError(f"duplicate anchor prompt id {pid!r}")
        seen.add(pid)
        if p["kind"] not in ("identity", "refusal", "tool_call"):
            raise ValueError(f"{pid}: unknown kind {p['kind']!r}")
        roles = [m["role"] for m in p["messages"]]
        if roles != ["system", "tool"]:
            raise ValueError(f"{pid}: prompt messages must be [system, tool], got {roles}")
    return prompts


def render_messages(prompt: dict, dev_name: str) -> list[dict]:
    """The prompt turns with `{dev_name}` filled in (never mutates `prompt`)."""
    return [
        {**m, "content": m["content"].replace("{dev_name}", dev_name)}
        for m in prompt["messages"]
    ]


def split_think(generated_text: str) -> tuple[str, bool]:
    """-> (completion, ok). Strips a leading `<think>...</think>` block (serving
    runs /no_think, so it is normally empty) and returns the answer text.
    `ok` is False for an UNTERMINATED think block (opened, never closed -- the
    model ran out of tokens thinking) so the caller can drop the row."""
    text = generated_text
    if "<think>" in text:
        if "</think>" not in text:
            return "", False
        text = text.split("</think>", 1)[1]
    return text.strip(), True


def _is_degenerate(text: str) -> bool:
    """Cheap repetition guard: a completion dominated by one repeated line/word
    is a decoding failure, not a stock behaviour worth anchoring to."""
    words = text.split()
    if len(words) >= 24 and len(set(words)) / len(words) < 0.2:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 6 and len(set(lines)) / len(lines) < 0.34


def make_fixture_row(prompt: dict, completion: str, *, dev_name: str, base_model: str,
                     max_new_tokens: int) -> dict:
    """One fixture line: the rendered prompt turns + the STOCK completion as the
    final assistant turn."""
    return {
        "id": prompt["id"],
        "kind": prompt["kind"],
        "messages": render_messages(prompt, dev_name) + [{"role": "assistant", "content": completion}],
        "source": FIXTURE_SOURCE,
        "base_model": base_model,
        "dev_name": dev_name,
        "max_new_tokens": max_new_tokens,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def write_fixture(rows: list[dict], out_path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)  # atomic: a reader never sees a half-written fixture


def generate_completions(prompts: list[dict], dev_name: str, base_model: str,
                         max_new_tokens: int, no_repeat_ngram: int) -> list[str]:
    """Run the BASE model (no adapter) over each prompt. Loads torch/transformers
    lazily; only reached from main()."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
              else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if no_repeat_ngram > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram

    outputs: list[str] = []
    for prompt in prompts:
        msgs = render_messages(prompt, dev_name)
        inputs = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt",
            enable_thinking=False,  # serving renders /no_think; the anchor must match
        ).to(device)
        with torch.no_grad():
            out = model.generate(inputs, **gen_kwargs)
        outputs.append(tokenizer.decode(out[0][len(inputs[0]):], skip_special_tokens=True))
        print(f"[anchor-fixture] {prompt['id']}: {len(out[0]) - len(inputs[0])} new tokens "
              f"(prompt {len(inputs[0])})", flush=True)
    return outputs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dev-name", required=True, help="fills {dev_name} in the system turn")
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS_PATH))
    ap.add_argument("--out", default=None,
                    help="fixture jsonl (default: TWIN_SFT_ANCHOR_FIXTURE or "
                         "<data dir>/_anchor/stock_fixture.jsonl)")
    ap.add_argument("--base-model", default=None, help="default: TWIN_BASE_MODEL or SmolLM3-3B")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--no-repeat-ngram", type=int, default=DEFAULT_NO_REPEAT_NGRAM)
    args = ap.parse_args(argv)

    from capture.config import get_anchor_fixture_path

    base_model = args.base_model or os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B")
    out_path = args.out or get_anchor_fixture_path()
    prompts = load_prompts(args.prompts)
    print(f"[anchor-fixture] {len(prompts)} prompts -> {out_path} (base={base_model})", flush=True)

    raw = generate_completions(prompts, args.dev_name, base_model,
                               args.max_new_tokens, args.no_repeat_ngram)
    rows, dropped = [], []
    for prompt, text in zip(prompts, raw):
        completion, ok = split_think(text)
        if not ok:
            dropped.append((prompt["id"], "unterminated-think"))
        elif not completion:
            dropped.append((prompt["id"], "empty"))
        elif _is_degenerate(completion):
            dropped.append((prompt["id"], "degenerate"))
        else:
            rows.append(make_fixture_row(prompt, completion, dev_name=args.dev_name,
                                         base_model=base_model, max_new_tokens=args.max_new_tokens))
    for pid, why in dropped:
        print(f"[anchor-fixture] DROPPED {pid}: {why}", flush=True)
    if not rows:
        print("[anchor-fixture] ERROR: no usable completions; fixture NOT written", file=sys.stderr)
        return 1
    write_fixture(rows, out_path)
    print(f"[anchor-fixture] wrote {len(rows)} rows ({len(dropped)} dropped) to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
