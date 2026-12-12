"""OpenAI-compatible endpoint serving Mistral-7B + the GRPO short-reasoner
adapter as the twin's 'max brain'. BigBrainStrandsModel POSTs /v1/chat/completions
here (TWIN_BRAIN_BASE_URL). Reasons inside <think>...</think> (prefill-induced),
then STRIPS the think block so the twin's answer to the user stays clean.
Runs alongside the S2 SmolLM3 twin on the A10G (4-bit, ~5GB).

Quick task 260823-m7z adds two additive measurement affordances that leave the
deployed path byte-identical when unused: `POST /v1/raw` (generate from an
already-rendered prompt, no template/SR/think-prefill/post-processing) and
`raw: true` + `tools: [...]` on /v1/chat/completions. Both endpoints also take
`use_adapter: false`, which serves the BASE model off the same loaded weights
(PEFT disable_adapter) so base-vs-adapter is a paired comparison."""
import contextlib, os, re, time
os.environ.setdefault("HF_HOME", "/opt/tsuin/hf_cache")
import torch
from fastapi import FastAPI, Request
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = os.environ.get("TWIN_BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
ADAPTER = os.environ.get("MISTRAL_SR_ADAPTER", "/opt/tsuin/data/mistral_sr/v1")
SR = ("Answer strictly in the identity, voice, and grammatical person set by the system "
      "message above — do NOT override it (if it tells you to speak in the first person as "
      "the developer, do so; if it tells you to be a distinct agent, do that). "
      "ANSWER THE USER'S ACTUAL QUESTION directly, in 1-3 short sentences. For small talk — a "
      "greeting, thanks, or an acknowledgement like \"great\", \"cool\", \"ok\", \"nice\" — reply "
      "naturally in ONE short friendly line and stop. "
      "TRUTHFULNESS COMES FIRST — this is a memorial twin, so a fabricated fact about the "
      "developer's life or work is the worst error. NEVER invent: class names, method names, "
      "file names, function names, code specifics, commit hashes, dates, meetings, events, or "
      "people the developer has met. If asked for implementation detail you don't have, say you "
      "have the high-level summary of that work but not the code itself — do NOT guess class or "
      "method names. "
      "CRITICAL: NEVER claim the developer created, built, invented, designed, or worked on any "
      "specific product, project, software, framework, or accomplishment UNLESS it appears in the "
      "provided context. Do not attribute famous or plausible-sounding work (e.g. well-known "
      "software, papers, or products) to them. If asked about a specific project/work you have no "
      "grounding for, say you don't have details on that (and can suggest \"let's talk about the "
      "code\") — do NOT fabricate a description. "
      "THREE HARD RULES. (1) DATES: when asked WHEN something happened, give a date ONLY if the "
      "user or context EXPLICITLY stated one; otherwise say they didn't mention when — NEVER use "
      "today's date, a timestamp, or a guessed date as the answer. (2) WHO: keep straight who "
      "did what. If the USER tells you THEY did or experienced something (e.g. \"I have met "
      "X\"), that is the USER's experience — reflect it back about the user (\"you mentioned you "
      "met X\"), and NEVER restate it as the developer's own experience. (3) ENTITY MATCH: "
      "before using any retrieved note or memory, check it is actually ABOUT the specific "
      "person, project, or thing the user asked about. If the user asks about X but your only "
      "note is about a DIFFERENT thing Y, do NOT answer as if they match — say you don't have "
      "anything on X (e.g. asked about \"Jeff Hinton\" when you only recall \"Rich Sutton\", say "
      "you don't recall them mentioning Hinton). "
      "That said, DO be helpful: you MAY freely describe the developer's projects, decisions, "
      "and work at the level given in the context or summaries — that is your whole purpose, so "
      "never refuse a legitimate project question or claim you 'have no memories' when the "
      "context covers it. "
      "You MAY use what the USER told you earlier in THIS conversation (the messages above) — "
      "e.g., if the user said they met someone, acknowledge it as something THEY told you. Just "
      "never convert the user's statement into the developer's own experience, and never invent "
      "a date or detail the user didn't give. "
      "For a general-knowledge question you're unsure of, hedge (\"I believe…\") rather than a "
      "confident guess. Credit any other contributor by name. Do NOT cite commit hashes unless "
      "asked, never invent one. "
      "Reason step-by-step INSIDE exactly one <think>...</think> block, kept BRIEF "
      "(2-3 sentences). Immediately after </think>, give ONLY the final answer. "
      "Do not repeat the reasoning. Do not overthink.")

print(f"[brain] loading {BASE} + adapter {ADAPTER} (4-bit)…", flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0})
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()
print("[brain] ready. GPU:", round(torch.cuda.memory_allocated()/1e9, 1), "GB", flush=True)

app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True, "model": "mistral-sr"}


def render(messages, *, tools=None, raw=False):
    """Render `messages` into a Mistral prompt string.

    `raw=True` (quick task 260823-m7z) suppresses BOTH the short-reasoner
    instruction and the `<think>` prefill. Neither belongs in a tool-call
    measurement: SR tells the model to answer in 1-3 sentences and to reason
    inside `<think>`, which is the opposite of emitting a tool call, and the
    prefill guarantees a think block the caller must then strip. Default
    False, so the deployed big-brain path renders byte-identically to before.

    `tools`, when given, is forwarded to Mistral's own chat template, which
    has native tool support and makes the model emit `[TOOL_CALLS] [{...}]`.
    """
    # Mistral requires strictly alternating user/assistant after the system
    # message. The twin sends system + user(grounding) + user(question) -> two
    # consecutive user turns. Coalesce consecutive same-role turns, and inject
    # the short-reasoner instruction into the system message.
    coalesced, sys_seen = [], False
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            if not raw:
                content += "\n\n" + SR
            sys_seen = True
        if coalesced and coalesced[-1]["role"] == role:
            coalesced[-1]["content"] += "\n\n" + content
        else:
            coalesced.append({"role": role, "content": content})
    msgs = coalesced
    if not sys_seen and not raw:
        msgs = [{"role": "system", "content": SR}] + msgs
    suffix = "" if raw else "<think>"
    kw = {} if tools is None else {"tools": tools}
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **kw
        ) + suffix
    except Exception:
        sysc = "".join(m["content"] + "\n\n" for m in msgs if m["role"] == "system")
        rest = [m for m in msgs if m["role"] != "system"]
        if rest and rest[0]["role"] == "user":
            rest[0] = {"role": "user", "content": sysc + rest[0]["content"]}
        return tok.apply_chat_template(
            rest, tokenize=False, add_generation_prompt=True, **kw
        ) + suffix


# Mistral-v0.3 signals a tool call with the SPECIAL token `[TOOL_CALLS]`
# (`[{"name": ..., "arguments": ...}]` follows it as ordinary text). Decoding
# with skip_special_tokens=True therefore deletes the only marker that says a
# tool call happened, leaving a bare JSON array -- i.e. it would silently
# convert every correct tool call into an unparseable answer and score the
# model at zero. The measurement paths keep special tokens and strip only the
# sentinels; the deployed big-brain path is left on the original behaviour.
_SENTINEL_RE = re.compile(r"</?s>|<pad>|<unk>")


@contextlib.contextmanager
def _maybe_adapter(use_adapter: bool):
    """Serve the BASE model when use_adapter is False (quick task 260823-m7z).

    PEFT's disable_adapter() zeroes the LoRA contribution in place, so the
    base and the short-reasoner arms are the SAME process, the same 4-bit
    quantisation of the same weights, and the same tokenizer -- the adapter is
    the only difference. Reloading a second copy of the base model instead
    would leave quantisation and load order free to vary between the arms of a
    comparison whose whole point is to attribute a difference to the adapter.
    """
    if use_adapter:
        yield
        return
    with model.disable_adapter():
        yield


def _generate(prompt: str, max_tokens: int, temperature: float,
              *, keep_special: bool = False, use_adapter: bool = True) -> str:
    """Tokenize `prompt` verbatim, generate, return ONLY the continuation."""
    ids = tok(prompt, return_tensors="pt").to("cuda")
    # temperature <= 0 means GREEDY. Sampling cannot answer "did that flag
    # change the weights at all?" -- two sampled runs differ whether or not
    # the adapter moved, so the check has no power. Greedy decoding is
    # deterministic on CUDA, which turns the same question into a string
    # comparison. Not a serving mode; a control.
    sample_kw = ({"do_sample": True, "temperature": temperature} if temperature > 0
                 else {"do_sample": False})
    with torch.no_grad(), _maybe_adapter(use_adapter):
        out = model.generate(**ids, max_new_tokens=max_tokens,
                             pad_token_id=tok.eos_token_id, **sample_kw)
    new_ids = out[0][ids.input_ids.shape[1]:]
    if not keep_special:
        return tok.decode(new_ids, skip_special_tokens=True)
    return _SENTINEL_RE.sub("", tok.decode(new_ids, skip_special_tokens=False))


@app.post("/v1/raw")
async def raw_completion(req: Request):
    """Generate from an ALREADY-RENDERED prompt string, untouched (260823-m7z).

    The caller owns the whole prompt -- no chat template, no short-reasoner
    instruction, no `<think>` prefill, and no post-processing of the output.
    This exists so the OpenAI-compat shim can send the exact SmolLM3-rendered
    prompt the 3B was measured on and read back exactly what the 7B produced,
    with nothing in between that could manufacture or destroy a tool call.
    """
    body = await req.json()
    use_adapter = bool(body.get("use_adapter", True))
    text = _generate(body.get("prompt", ""),
                     int(body.get("max_tokens", 400)),
                     float(body.get("temperature", 0.2)),
                     keep_special=True, use_adapter=use_adapter)
    return {"text": text, "model": "mistral-sr" if use_adapter else "mistral-base"}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    # `raw` and `tools` are additive (260823-m7z); absent, this is the
    # deployed big-brain path unchanged.
    is_raw = bool(body.get("raw", False))
    use_adapter = bool(body.get("use_adapter", True))
    prompt = render(body.get("messages", []), tools=body.get("tools"), raw=is_raw)
    completion = _generate(prompt,
                           int(body.get("max_tokens", 400)),
                           float(body.get("temperature", 0.55)),
                           keep_special=is_raw, use_adapter=use_adapter)
    if is_raw:
        return {"id": "cmpl-sr", "object": "chat.completion", "created": int(time.time()),
                # name the WEIGHTS that answered, not the caller's requested
                # model string -- this response is evidence in an A/B
                "model": "mistral-sr" if use_adapter else "mistral-base",
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": completion},
                             "finish_reason": "stop"}]}
    gen = "<think>" + completion
    # 1) remove any CLOSED <think>...</think> blocks
    ans = re.sub(r"<think>.*?</think>", "", gen, flags=re.DOTALL)
    # 2) if an UNCLOSED <think> remains, the reasoning ran to the end without a
    #    close tag. Keep only the text after an explicit answer marker if the
    #    model emitted one; otherwise drop the reasoning up to the last blank
    #    line. Then strip any stray tags so a literal <think> never leaks.
    if "<think>" in ans:
        m = None
        for pat in (r"final\s+answers?\s*:", r"\banswers?\s*:"):
            for mm in re.finditer(pat, ans, flags=re.IGNORECASE):
                m = mm
        if m:
            ans = ans[m.end():]
        else:
            parts = ans.rstrip().rsplit("\n\n", 1)
            ans = parts[-1] if len(parts) > 1 else ans
    ans = re.sub(r"</?think>", "", ans).strip()
    # strip stray TTS/markup + internal-metadata tags the model learned in
    # training and sometimes emits verbatim: <speak>, <answer>, and the
    # footprint fact tags "[recorded: …]" / "[source: …]". These are never
    # meant to reach the user; the bracket tags are also where fabricated dates
    # ("[recorded: 2026-08-03]") surface, so removing them kills that artifact.
    ans = re.sub(r"</?(speak|answer)>", "", ans, flags=re.IGNORECASE)
    ans = re.sub(r"\[\s*(recorded|source)\s*:[^\]]*\]", "", ans, flags=re.IGNORECASE)
    ans = re.sub(r"[ \t]{2,}", " ", ans).strip()
    # strip a leading "Final answer:" / "Answers:" preamble the model sometimes emits
    ans = re.sub(r"^(final\s+answers?|answers?)\s*[:\-]\s*", "", ans, flags=re.IGNORECASE).strip()
    if not ans:
        ans = re.sub(r"</?think>", "", gen).strip()
    return {"id": "cmpl-sr", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", "mistral-sr"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ans},
                         "finish_reason": "stop"}]}
