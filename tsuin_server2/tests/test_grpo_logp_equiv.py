"""CPU-only numerical-equivalence guard for the GRPO span-only logprob helper
(quick-260722-g13) and the CHUNKED cross-entropy path (quick-260724-do5).

Proves `_completion_logprob` (the span-only path that never materializes the
full-sequence [1, T, V] vocab-softmax) is numerically identical (atol=1e-4) to:
  1. the OLD full-vocab-softmax-then-slice-then-gather path it replaces, AND
  2. an INDEPENDENT explicit predict-next loop reference that encodes the
     query_len-1:total_len-1 -> query_len:total_len index shift by hand.

quick-260724-do5 extends this guard to `_chunked_completion_logprob`: proves
it matches `_completion_logprob` (fed `lm_head(hidden)`, the full [1,
total_len, V] tensor the default forward would produce) across chunk sizes
including chunk=1, a chunk that does not evenly divide comp_len, chunk >
comp_len, and the non-positive-chunk guard; proves the checkpointed policy
path preserves gradients and is value-neutral vs the direct (no_grad)
reference path; proves `_grpo_ce_chunk()` defaults OFF (0); and statically
proves `_ref_hidden`'s hidden-state forward is evaluated INSIDE the
disable_adapter()/set_adapter("styleref") adapter scope (the CRITICAL TRAP --
getting this wrong silently corrupts the KL term with no crash).

Runs on CPU with no GPU and no model download (torch 2.8.0 CPU in .venv310).
Import style mirrors test_local_pipeline.py: run from the tsuin_server2/ dir.
"""

from __future__ import annotations

import os

import torch

from training.local_pipeline import (
    _chunked_completion_logprob,
    _completion_logprob,
    _grpo_ce_chunk,
)


def _old_way(logits, full_input, query_len, total_len):
    """The OLD path, reproduced exactly: full-vocab log_softmax, then slice the
    predict-next span, then gather the target tokens and sum."""
    comp_targets = full_input[:, query_len:total_len]
    logp_all = torch.log_softmax(logits, dim=-1)
    comp_logp = logp_all[:, query_len - 1 : total_len - 1, :]
    return comp_logp.gather(2, comp_targets.unsqueeze(-1)).squeeze(-1).sum()


def _loop_ref(logits, full_input, query_len, total_len):
    """Independent explicit predict-next loop: for each position pos in
    [query_len-1, total_len-1), score the target token at pos+1. This pins the
    index shift rather than merely re-deriving self-consistency."""
    total = torch.zeros(())
    for pos in range(query_len - 1, total_len - 1):
        logp = torch.log_softmax(logits[0, pos], dim=-1)
        total = total + logp[full_input[0, pos + 1]]
    return total


def test_span_only_matches_full_softmax():
    torch.manual_seed(0)
    V = 137
    for query_len, comp_len in [(1, 1), (7, 1), (3, 5), (4, 9)]:
        total_len = query_len + comp_len
        logits = torch.randn(1, total_len, V)
        full_input = torch.randint(0, V, (1, total_len))

        got = _completion_logprob(logits, full_input, query_len, total_len)
        old = _old_way(logits, full_input, query_len, total_len)
        loop = _loop_ref(logits, full_input, query_len, total_len)

        assert torch.allclose(got, old, atol=1e-4), (query_len, comp_len, got, old)
        assert torch.allclose(got, loop, atol=1e-4), (query_len, comp_len, got, loop)


def test_preserves_grad():
    torch.manual_seed(1)
    V = 137
    query_len, total_len = 2, 6
    logits = torch.randn(1, total_len, V, requires_grad=True)
    full_input = torch.randint(0, V, (1, total_len))
    out = _completion_logprob(logits, full_input, query_len, total_len)
    assert out.grad_fn is not None


def test_reduced_window_matches_full_softmax():
    """quick-260722-i1q: when the forward honored logits_to_keep=comp_len+1 it
    returns a REDUCED [1, comp_len+1, V] tensor (the last comp_len+1 positions,
    [query_len-1 .. total_len-1]). _completion_logprob's reduced branch must
    produce the identical summed log-prob as the g13 full-softmax old-way."""
    torch.manual_seed(0)
    V = 137
    for query_len, comp_len in [(1, 1), (7, 1), (3, 5), (4, 9)]:
        total_len = query_len + comp_len
        logits = torch.randn(1, total_len, V)
        full_input = torch.randint(0, V, (1, total_len))

        # Exactly what SmolLM3's forward(logits_to_keep=comp_len+1) yields.
        reduced = logits[:, query_len - 1 :, :]
        assert reduced.shape[1] == comp_len + 1, (query_len, comp_len, reduced.shape)

        got = _completion_logprob(reduced, full_input, query_len, total_len)
        old = _old_way(logits, full_input, query_len, total_len)
        loop = _loop_ref(logits, full_input, query_len, total_len)

        assert torch.allclose(got, old, atol=1e-4), (query_len, comp_len, got, old)
        assert torch.allclose(got, loop, atol=1e-4), (query_len, comp_len, got, loop)


def test_reduced_equals_full_shape_sanity():
    """quick-260722-i1q: pin the off-by-one remap. The reduced branch (drop the
    final row) and the full branch (absolute query_len-1:total_len-1 slice) must
    land on the SAME prediction positions, so both call forms return the same
    value for the same underlying logits."""
    torch.manual_seed(0)
    V = 137
    for query_len, comp_len in [(1, 1), (7, 1), (3, 5), (4, 9)]:
        total_len = query_len + comp_len
        logits = torch.randn(1, total_len, V)
        full_input = torch.randint(0, V, (1, total_len))
        reduced = logits[:, query_len - 1 :, :]

        red = _completion_logprob(reduced, full_input, query_len, total_len)
        full = _completion_logprob(logits, full_input, query_len, total_len)
        assert torch.allclose(red, full, atol=1e-4), (query_len, comp_len, red, full)


def test_chunked_matches_completion_logprob():
    """quick-260724-do5: `_chunked_completion_logprob` must equal
    `_completion_logprob` fed `lm_head(hidden)` (the full [1, total_len, V]
    tensor the default forward would produce) for every chunk size, including
    chunk=1, a chunk that does not evenly divide comp_len (comp_len=7,
    chunk=3), chunk > comp_len (single chunk), and the non-positive-chunk
    guard (chunk=0, chunk=-1) that clamps to a single whole-span chunk."""
    V = 137
    H = 16
    cases = [(1, 1), (7, 1), (3, 5), (4, 9), (4, 7)]
    for query_len, comp_len in cases:
        total_len = query_len + comp_len
        torch.manual_seed(query_len * 100 + comp_len)
        lm_head = torch.nn.Linear(H, V, bias=False)
        hidden = torch.randn(1, total_len, H)
        full_input = torch.randint(0, V, (1, total_len))

        ref = _completion_logprob(lm_head(hidden), full_input, query_len, total_len)

        chunks = sorted({0, -1, 1, 2, 3, comp_len, comp_len + 1, 1000})
        for chunk in chunks:
            got = _chunked_completion_logprob(hidden, lm_head, full_input, query_len, total_len, chunk)
            assert torch.allclose(got, ref, atol=1e-4), (query_len, comp_len, chunk, got, ref)


def test_chunked_preserves_grad():
    """The chunked helper analogue of `test_preserves_grad`: with hidden
    requiring grad and chunk < comp_len (so the CHECKPOINTED branch runs),
    backward must yield a finite, non-None grad on the hidden states --
    without which chunking saves nothing on the policy path."""
    torch.manual_seed(2)
    V = 137
    H = 16
    query_len, comp_len = 2, 6
    total_len = query_len + comp_len
    lm_head = torch.nn.Linear(H, V, bias=False)
    hidden = torch.randn(1, total_len, H, requires_grad=True)
    full_input = torch.randint(0, V, (1, total_len))

    out = _chunked_completion_logprob(hidden, lm_head, full_input, query_len, total_len, 2)
    assert out.grad_fn is not None

    out.backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


def test_chunked_checkpoint_matches_no_checkpoint():
    """Proves the checkpoint wrapper is value-neutral: the CHECKPOINTED
    branch (requires_grad=True hidden, grad enabled) and the DIRECT branch
    (detached hidden under torch.no_grad(), mirroring the reference-path
    usage) must produce the same scalar, and both must match the
    `_completion_logprob` reference."""
    torch.manual_seed(3)
    V = 137
    H = 16
    query_len, comp_len = 3, 5
    total_len = query_len + comp_len
    lm_head = torch.nn.Linear(H, V, bias=False)
    base_hidden = torch.randn(1, total_len, H)
    full_input = torch.randint(0, V, (1, total_len))

    ref = _completion_logprob(lm_head(base_hidden), full_input, query_len, total_len)

    hidden_grad = base_hidden.clone().requires_grad_(True)
    out_ckpt = _chunked_completion_logprob(hidden_grad, lm_head, full_input, query_len, total_len, 2)

    with torch.no_grad():
        hidden_direct = base_hidden.clone().detach()
        out_direct = _chunked_completion_logprob(hidden_direct, lm_head, full_input, query_len, total_len, 2)

    assert torch.allclose(out_ckpt.detach(), out_direct.detach(), atol=1e-4), (out_ckpt, out_direct)
    assert torch.allclose(out_ckpt.detach(), ref, atol=1e-4), (out_ckpt, ref)
    assert torch.allclose(out_direct.detach(), ref, atol=1e-4), (out_direct, ref)


def test_ce_chunk_default_off(monkeypatch):
    """`TWIN_GRPO_CE_CHUNK` unset/non-integer must fall back to 0 (OFF); a
    valid positive integer must round-trip through `_env_int`."""
    monkeypatch.delenv("TWIN_GRPO_CE_CHUNK", raising=False)
    assert _grpo_ce_chunk() == 0

    monkeypatch.setenv("TWIN_GRPO_CE_CHUNK", "64")
    assert _grpo_ce_chunk() == 64

    monkeypatch.setenv("TWIN_GRPO_CE_CHUNK", "not-an-int")
    assert _grpo_ce_chunk() == 0


def test_ref_hidden_forward_is_inside_adapter_scope():
    """quick-260724-do5 CRITICAL TRAP guard. `_ref_hidden` is a closure
    inside `_grpo_stage` and is not importable, so this is a static
    source-structure check (repo precedent: static source-wiring tests)
    proving its hidden-state forward is evaluated INSIDE the
    disable_adapter()/set_adapter("styleref") scope -- never captured before
    entering or after leaving it. A reference forward that precedes
    adapter-scope entry would silently run with the POLICY LoRA still
    enabled, corrupting the KL term with no crash and no error."""
    path = os.path.join(os.path.dirname(__file__), "..", "training", "local_pipeline.py")
    lines = open(path).read().splitlines()

    def_idx = None
    def_indent = None
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("def _ref_hidden("):
            def_idx = idx
            def_indent = len(line) - len(stripped)
            break
    assert def_idx is not None, "_ref_hidden definition not found in local_pipeline.py"

    block = []
    for line in lines[def_idx + 1:]:
        if line.strip() == "":
            block.append(line)
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= def_indent:
            break
        block.append(line)

    assert any("disable_adapter" in l for l in block), ("_ref_hidden must reference disable_adapter()", block)
    assert any("styleref" in l for l in block), ("_ref_hidden must reference the styleref adapter", block)

    hidden_state_idxs = [i for i, l in enumerate(block) if "_hidden_states(" in l]
    assert len(hidden_state_idxs) >= 2, (
        "_ref_hidden should call _hidden_states on both the styleref and disable_adapter branches",
        block,
    )

    scope_entry_idxs = [
        i for i, l in enumerate(block)
        if "disable_adapter" in l or 'set_adapter("styleref")' in l
    ]
    assert scope_entry_idxs, ("no adapter-scope entry found in _ref_hidden", block)
    first_scope_entry = min(scope_entry_idxs)

    for i in hidden_state_idxs:
        assert i > first_scope_entry, (
            "_ref_hidden's hidden-state forward must be evaluated INSIDE the "
            "disable_adapter()/set_adapter('styleref') scope -- a forward "
            "preceding adapter-scope entry silently runs the KL reference "
            "with the policy LoRA enabled, corrupting the KL term with no "
            "crash",
            i,
            first_scope_entry,
            block,
        )
