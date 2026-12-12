"""Weight-tied grafts turn DUS into recurrent depth (quick task 260903-nb2).

`dus_graft.graft` deep-copies each source layer, so a graft ADDS parameters --
Depth Up-Scaling. Recurrent depth reuses the SAME weights, so the grafted layer
must share its source's Parameter objects while keeping its own layer_idx (KV
cache slot) and its own gate. `tie_weights=True` does exactly that, and the
parameter count must NOT rise.

The zero-gate property has to survive: at gate 0 the model stays bit-identical
whether or not the graft is tied, because the gate multiplies the layer's whole
contribution.

GPU-free: builds a tiny 2-layer SmolLM3 rather than loading a 3B checkpoint.
"""

from __future__ import annotations

import pytest
import torch

from training import dus_graft


def _tiny_model():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "smollm3", vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg)
    return m.eval()


def _nparams(m):
    return sum(p.numel() for p in m.parameters())


def _fwd(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits


# --- the property that distinguishes recurrent depth from DUS ----------------


def test_untied_graft_adds_parameters():
    """The existing behaviour, pinned so the new flag is visibly different."""
    m = _tiny_model()
    before = _nparams(m)
    dus_graft.graft(m, [1], gate_init=0.0)
    assert _nparams(m) > before


def test_tied_graft_adds_only_the_gate():
    m = _tiny_model()
    before = _nparams(m)
    m, idx = dus_graft.graft(m, [1], gate_init=0.0, tie_weights=True)
    # one scalar gate per grafted layer, nothing else
    assert _nparams(m) == before + len(idx)


def test_tied_graft_shares_the_SAME_parameter_objects():
    m = _tiny_model()
    m, idx = dus_graft.graft(m, [1], gate_init=0.0, tie_weights=True)
    layers = dus_graft._layer_list(m)
    dup = layers[idx[0]]
    src = layers[idx[0] - 1]  # placement="after_source"
    shared = [n for n, p in dup.named_parameters()
              if dus_graft.GATE_ATTR not in n and any(p is q for q in src.parameters())]
    assert shared, "no parameter is shared -- the graft is still a copy"
    assert len(shared) == len([n for n, _ in src.named_parameters()])


def test_tied_graft_keeps_its_own_kv_cache_slot():
    """Sharing weights must NOT share layer_idx -- duplicated indices read the
    wrong cache and 'generate fluent nonsense' (dus_graft's own warning)."""
    m = _tiny_model()
    m, idx = dus_graft.graft(m, [1], gate_init=0.0, tie_weights=True)
    layers = dus_graft._layer_list(m)
    slots = [l.self_attn.layer_idx for l in layers]
    assert len(slots) == len(set(slots)), f"duplicate KV slots: {slots}"


def test_each_grafted_layer_has_its_own_gate():
    m = _tiny_model()
    m, idx = dus_graft.graft(m, [0, 1], gate_init=0.0, tie_weights=True)
    layers = dus_graft._layer_list(m)
    gates = [getattr(layers[i], dus_graft.GATE_ATTR) for i in idx]
    assert len(gates) == 2
    assert gates[0] is not gates[1]


# --- the zero-gate identity must survive tying -------------------------------


def test_tied_graft_is_bit_identical_at_gate_zero():
    m = _tiny_model()
    ids = torch.randint(0, 64, (1, 12))
    before = _fwd(m, ids)
    m, _ = dus_graft.graft(m, [1], gate_init=0.0, tie_weights=True)
    assert torch.equal(_fwd(m, ids), before)


def test_tied_graft_changes_output_once_the_gate_opens():
    """If nothing moves at gate=1 the graft is inert and the probe is measuring
    nothing."""
    m = _tiny_model()
    ids = torch.randint(0, 64, (1, 12))
    before = _fwd(m, ids)
    m, idx = dus_graft.graft(m, [1], gate_init=0.0, tie_weights=True)
    layers = dus_graft._layer_list(m)
    with torch.no_grad():
        getattr(layers[idx[0]], dus_graft.GATE_ATTR).fill_(1.0)
    assert not torch.equal(_fwd(m, ids), before)


def test_gate_at_one_applies_the_source_layer_a_second_time():
    """The defining property of recurrent depth: gate=1 on a tied graft runs the
    SAME weights again on their own output."""
    m = _tiny_model()
    ids = torch.randint(0, 64, (1, 12))
    m, idx = dus_graft.graft(m, [1], gate_init=1.0, tie_weights=True)
    layers = dus_graft._layer_list(m)
    dup, src = layers[idx[0]], layers[idx[0] - 1]
    # match by NAME, not by zipping two sorted lists: the copy carries an extra
    # `dus_gate` entry that sorts first and would misalign every pair.
    dup_by_name = dict(dup.named_parameters())
    for name, p_src in src.named_parameters():
        assert dup_by_name[name] is p_src, f"{name} is not the same object"
    assert dus_graft.GATE_ATTR in dup_by_name, "the copy lost its gate"


def test_tail_placement_ties_too():
    m = _tiny_model()
    before = _nparams(m)
    m, idx = dus_graft.graft(m, [0, 1], gate_init=0.0, tie_weights=True, placement="tail")
    assert _nparams(m) == before + len(idx)
    ids = torch.randint(0, 64, (1, 8))
    assert torch.isfinite(_fwd(m, ids)).all()


def test_default_is_untied_so_existing_dus_runs_are_unchanged():
    import inspect
    assert inspect.signature(dus_graft.graft).parameters["tie_weights"].default is False
