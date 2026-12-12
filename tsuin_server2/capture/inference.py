"""Shared hypothesis-generation helper reusing the already-loaded SmolLM3-3B+PEFT model.

MODEL/TOKENIZER are module globals, left None here and set by main.py
right after the model/tokenizer load (see main.py, near `model.eval()`).
This is the anti-circular-import wiring: this module never imports main.py
— main.py imports/assigns into this module instead.

generate_hypothesis follows the exact idiom already used by the existing
`/complete` endpoint (main.py, `tokenizer.apply_chat_template(...,
add_generation_prompt=True, tokenize=True, return_tensors="pt")` then
`model.generate(...)`), but built from the 2-message hypothesis prompt
(system, tool) instead of the full agentic conversation buffer.

Untrusted-input boundary (01-RESEARCH.md Security Domain): the diff/commit
summary is only ever placed inside the `tool` turn (via
capture.chatml.build_hypothesis_prompt) — never merged into the `system`
turn or otherwise treated as an instruction.

Hybrid think-mode (D-04, 03-CONTEXT.md): this module now exposes TWO
generation contracts sharing the same underlying `generate_hypothesis`:

  - `generate_training_hypothesis` — the training-row path. Calls
    `generate_hypothesis` with `enable_thinking=True` and a larger,
    env-tunable token budget (TWIN_TRAIN_THINK_TOKENS, default 1280) so the
    stored twin turn (capture.chatml.build_training_row's messages[2])
    carries REAL `<think>` reasoning for DPO/PPO to learn from -- Phase 1
    left this empty (`<think></think>`), which RLPF needs populated.
  - `generate_hypothesis` itself stays crisp-by-default
    (`enable_thinking=False`) for any other/future live caller, with the
    existing `enable_thinking` parameter as the toggle to inspect the
    reasoning on demand -- callers must NOT weaken this default.
"""

from __future__ import annotations

import os

from capture.chatml import build_hypothesis_prompt
from capture.config import get_no_repeat_ngram

# Referenced by module attribute (not `from ... import generate_text`) so
# tests can monkeypatch capture.vllm_engine.generate_text and this module
# picks up the stub. capture/vllm_engine.py never imports vllm at module
# load, so this import stays cheap/CUDA-free on the macOS/MPS dev box
# (quick task 260723-5sn).
import capture.vllm_engine as _vllm

MODEL = None
TOKENIZER = None

_DEFAULT_TRAIN_THINK_TOKENS = 1280


_NO_REPEAT_LOGGED = False


def _no_repeat_kwargs() -> dict:
    """Extra `MODEL.generate` kwargs for TWIN_NO_REPEAT_NGRAM (see
    capture.config.get_no_repeat_ngram for the measurement and why the default
    is OFF). Resolved at CALL time. Returns {} when the knob is off, so the
    generate call is byte-for-byte unchanged. When active, logs once per
    process so a silent knob cannot hide."""
    global _NO_REPEAT_LOGGED
    n = get_no_repeat_ngram()
    if n <= 0:
        return {}
    if not _NO_REPEAT_LOGGED:
        _NO_REPEAT_LOGGED = True
        print(f"[gen] no_repeat_ngram_size={n}", flush=True)
    return {"no_repeat_ngram_size": n}


def _train_think_tokens() -> int:
    """Read TWIN_TRAIN_THINK_TOKENS (D-04's ~1024-1536 training-row think
    budget), default 1280. Mirrors training/dataset_builder.py's
    `_default_heldout_n` exact os.environ.get + int-with-safe-fallback
    convention -- no new env-read idiom introduced."""
    raw = os.environ.get("TWIN_TRAIN_THINK_TOKENS", str(_DEFAULT_TRAIN_THINK_TOKENS))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_TRAIN_THINK_TOKENS


_DEFAULT_VLLM_MAX_LEN = 4096
_DEFAULT_VLLM_LEN_MARGIN = 128


def _vllm_max_len() -> int:
    """Read TWIN_VLLM_MAX_LEN, default 4096 -- MUST mirror vllm_engine's
    --max-model-len (capture.vllm_engine._DEFAULT_MAX_LEN) so the two never
    drift apart. Same os.environ.get + int-with-safe-fallback idiom as
    `_train_think_tokens`."""
    raw = os.environ.get("TWIN_VLLM_MAX_LEN", str(_DEFAULT_VLLM_MAX_LEN))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_VLLM_MAX_LEN


def _vllm_len_margin() -> int:
    """Read TWIN_VLLM_LEN_MARGIN, default 128 -- safety margin subtracted
    from TWIN_VLLM_MAX_LEN before fitting a prompt (quick task 260723-er0's
    prompt-size guard). Same env-read idiom."""
    raw = os.environ.get("TWIN_VLLM_LEN_MARGIN", str(_DEFAULT_VLLM_LEN_MARGIN))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_VLLM_LEN_MARGIN


def _fit_prompt_to_context(prompt_str: str, max_new_tokens: int) -> tuple[str, int]:
    """Fit `prompt_str` + `max_new_tokens` inside the sidecar's
    --max-model-len budget so no /v1/completions request can overflow it
    and crash the EngineCore (quick task 260723-er0, T-er0-01 -- the
    incident's root cause: an oversized request killed the sidecar while
    the parent `vllm serve` stayed alive).

    budget = TWIN_VLLM_MAX_LEN - TWIN_VLLM_LEN_MARGIN (mirrors vllm_engine's
    --max-model-len so the two never drift). max_new_tokens is first clamped
    to leave room for at least 1 prompt token; the remaining budget is the
    allowed prompt length. If the rendered prompt already fits, it is
    returned unchanged. Otherwise the prompt is LEFT-truncated (the most
    recent/tail tokens are kept -- the most relevant context for a
    hypothesis/completion) to the allowed length and re-decoded.

    _split_think_and_hypothesis is applied downstream, unchanged, to
    whatever generate_text returns -- this helper only shapes the request
    going IN, not the response coming back."""
    budget = max(1, _vllm_max_len() - _vllm_len_margin())
    max_new_tokens = min(max_new_tokens, budget - 1)
    allowed_prompt = budget - max_new_tokens
    ids = TOKENIZER.encode(prompt_str, add_special_tokens=False)
    if len(ids) <= allowed_prompt:
        return prompt_str, max_new_tokens
    kept = ids[-allowed_prompt:]
    truncated = TOKENIZER.decode(kept, skip_special_tokens=False)
    print(
        f"[vllm] prompt {len(ids)} tok exceeds budget {allowed_prompt}; "
        f"left-truncated (kept most recent) to fit TWIN_VLLM_MAX_LEN={_vllm_max_len()}",
        flush=True,
    )
    return truncated, max_new_tokens


def _serve_engine() -> str:
    """Read TWIN_SERVE_ENGINE (quick task 260723-5sn): 'transformers'
    (default, unchanged MODEL.generate path) or 'vllm' (delegates to the
    capture.vllm_engine sidecar). Same os.environ.get + strip/lower idiom
    used throughout this codebase's TWIN_* env knobs."""
    return os.environ.get("TWIN_SERVE_ENGINE", "transformers").strip().lower()


def _split_think_and_hypothesis(generated_text: str) -> tuple[str, str]:
    """Split a generated '<think>...</think>\n\n{hypothesis}' string.

    Falls back gracefully if the model didn't emit a well-formed think
    block (cold-start models can be inconsistent) — the whole generation
    becomes the hypothesis and the think text is empty rather than raising.
    """
    open_tag, close_tag = "<think>", "</think>"
    if open_tag in generated_text and close_tag in generated_text:
        start = generated_text.index(open_tag) + len(open_tag)
        end = generated_text.index(close_tag)
        think = generated_text[start:end].strip()
        hypothesis = generated_text[end + len(close_tag):].strip()
        return think, hypothesis
    return "", generated_text.strip()


def generate_hypothesis(
    dev_name: str,
    diff_or_summary: str,
    max_new_tokens: int = 512,
    enable_thinking: bool = False,
    adapter_id: str | None = None,
) -> tuple[str, str]:
    """Run the 2-message hypothesis prompt through the loaded model.

    Returns (twin_think, twin_hypothesis). Raises RuntimeError if MODEL/
    TOKENIZER are unset (e.g. running in a unit-test context without a
    loaded model) so callers can inject a stub rather than hitting a
    confusing AttributeError deep inside transformers.

    SmolLM3 is a reasoning model. With `enable_thinking=True` it emits a
    `<think>...</think>` block first, which on a large diff can overflow
    `max_new_tokens` before the answer is produced — leaving a raw,
    unterminated think-dump as the hypothesis; `_split_think_and_hypothesis`
    below surfaces that overflow tail as the hypothesis rather than raising.
    Default `enable_thinking=False` suppresses reasoning (the chat template
    pre-fills an empty think block), yielding a crisp, direct intent
    statement — this is the live-caller default and must stay False; pass
    `enable_thinking=True` explicitly to opt into reasoning on demand (the
    D-04 toggle). `generate_training_hypothesis` (below) is the
    training-row-specific wrapper that always opts in, with a larger
    token budget, so stored ChatML rows carry real reasoning.
    """
    # In vllm mode MODEL stays None (main.build_twin_server does not load a
    # base model there) -- only TOKENIZER is required for prompt rendering.
    if TOKENIZER is None or (MODEL is None and _serve_engine() != "vllm"):
        raise RuntimeError(
            "capture.inference.MODEL/TOKENIZER are not set. "
            "main.py sets these after loading the model at startup; "
            "in tests, monkeypatch capture.inference.MODEL/TOKENIZER with a stub."
        )

    prompt_messages = build_hypothesis_prompt(dev_name, diff_or_summary)

    if _serve_engine() == "vllm":
        prompt_str = TOKENIZER.apply_chat_template(
            prompt_messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
        )
        prompt_str, max_new_tokens = _fit_prompt_to_context(prompt_str, max_new_tokens)
        generated_text = _vllm.generate_text(prompt_str, max_new_tokens, adapter_id)
        return _split_think_and_hypothesis(generated_text)

    device = next(MODEL.parameters()).device

    inputs = TOKENIZER.apply_chat_template(
        prompt_messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    ).to(device)

    outputs = MODEL.generate(inputs, max_new_tokens=max_new_tokens, **_no_repeat_kwargs())
    new_tokens = outputs[0][len(inputs[0]):]
    generated_text = TOKENIZER.decode(new_tokens, skip_special_tokens=True)

    return _split_think_and_hypothesis(generated_text)


def generate_training_hypothesis(
    dev_name: str, diff_or_summary: str, adapter_id: str | None = None
) -> tuple[str, str]:
    """Training-row hypothesis generation (D-04 hybrid think-mode).

    Calls `generate_hypothesis` with `enable_thinking=True` and a larger,
    env-tunable `max_new_tokens` (TWIN_TRAIN_THINK_TOKENS, default 1280 --
    within D-04's ~1024-1536 budget) so the returned `twin_think` is
    populated rather than empty. Returns the same (twin_think,
    twin_hypothesis) shape as `generate_hypothesis`.

    Sole caller: routers/events.py's `_process_commit` -- the
    (twin_think, twin_hypothesis) it generates is exactly what becomes the
    stored training row's twin turn (capture.chatml.build_training_row's
    messages[2]) once the developer submits feedback
    (routers/feedback.py's `submit_feedback`). This IS the training-row
    generation path D-04 refers to, even though the same hypothesis is
    also surfaced to the developer for review first -- this codebase has
    no separate, already-wired "live preview" call site today. A future
    live-only caller should call `generate_hypothesis` directly (crisp
    default, opt-in `enable_thinking` toggle) instead of this helper.
    """
    return generate_hypothesis(
        dev_name,
        diff_or_summary,
        max_new_tokens=_train_think_tokens(),
        enable_thinking=True,
        adapter_id=adapter_id,
    )


def generate_completion(
    messages: list[dict],
    max_new_tokens: int = 512,
    enable_thinking: bool = False,
    adapter_id: str | None = None,
    *,
    extra_body: dict | None = None,
    greedy: bool = False,
    tools: list[dict] | None = None,
) -> str:
    """Run an arbitrary ChatML message list through the loaded model and
    return the decoded completion text.

    Generic counterpart to generate_hypothesis's two-message, think-block
    -aware contract -- used by the questionnaire's adaptive follow-up
    generation (CAP-02) and the SOP->skill drafting flow (CAP-05), both of
    which need free-form completions rather than the specific hypothesis
    shape. Raises RuntimeError if MODEL/TOKENIZER are unset, same as
    generate_hypothesis, so callers can degrade gracefully (e.g. skip the
    optional follow-up) in a unit-test/no-model context.

    Defaults to `enable_thinking=False` (direct answer) for the same reason
    as generate_hypothesis: SmolLM3's reasoning block can overflow the token
    budget and yields verbose output unsuitable for short UI fields.

    `extra_body` (quick task 260731-w6s) is keyword-only, default None, and
    is forwarded ONLY to the vllm sidecar body (capture.vllm_engine.
    generate_text's `extra`) -- e.g. `guided_regex` / `guided_decoding_
    backend` for guided/structured decoding. The transformers branch below
    IGNORES it entirely (MODEL.generate has no equivalent knob); default
    None reproduces today's vllm-branch call exactly.
    """
    # In vllm mode MODEL stays None (main.build_twin_server does not load a
    # base model there) -- only TOKENIZER is required for prompt rendering.
    if TOKENIZER is None or (MODEL is None and _serve_engine() != "vllm"):
        raise RuntimeError(
            "capture.inference.MODEL/TOKENIZER are not set. "
            "main.py sets these after loading the model at startup; "
            "in tests, monkeypatch capture.inference.MODEL/TOKENIZER with a stub."
        )

    if _serve_engine() == "vllm":
        prompt_str = TOKENIZER.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
            # `tools` renders chat_template01.jinja's <tools> block. Omitted
            # (None) the template takes its no-tools branch, so every existing
            # caller is byte-for-byte unchanged.
            **({"tools": tools} if tools else {}),
        )
        prompt_str, max_new_tokens = _fit_prompt_to_context(prompt_str, max_new_tokens)
        generated_text = _vllm.generate_text(prompt_str, max_new_tokens, adapter_id, extra=extra_body)
        return generated_text.strip()

    device = next(MODEL.parameters()).device

    inputs = TOKENIZER.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
        **({"tools": tools} if tools else {}),
    ).to(device)

    # adapter_id was previously honoured ONLY on the vllm path, so a caller
    # asking for a specific developer's LoRA silently got whichever adapter
    # happened to be active on the shared PeftModel. Select it explicitly and
    # restore the previous selection afterwards, so one archaeology call
    # cannot change which developer answers the next /twin/ask.
    _previous = None
    _switched = False
    if adapter_id and hasattr(MODEL, "set_adapter"):
        try:
            _previous = getattr(MODEL, "active_adapter", None)
            MODEL.set_adapter(adapter_id)
            _switched = True
        except Exception as exc:  # unknown adapter name, not a fatal error
            print(f"[inference] adapter '{adapter_id}' unavailable: {exc}", flush=True)

    # greedy=False keeps the model's own generation_config (sampling), so every
    # existing caller is byte-for-byte unaffected. Archaeology opts IN to greedy
    # because a demo that labels the same answer 'grounded' on one run and
    # 'unsourced' on the next is not something you can rehearse.
    try:
        outputs = MODEL.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            **({"do_sample": False} if greedy else {}),
            **_no_repeat_kwargs(),
        )
    finally:
        if _switched and _previous:
            try:
                MODEL.set_adapter(_previous)
            except Exception:
                pass
    new_tokens = outputs[0][len(inputs[0]):]
    return TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()
