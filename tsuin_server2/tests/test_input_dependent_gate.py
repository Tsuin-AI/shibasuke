"""Input-dependent gates (quick task 260903-nb2).

Our gate is one fixed scalar per grafted layer: Highway-style, but degenerate --
no input dependence, no forget/update split. RNN practice (LSTM/GRU) makes the
gate a learned FUNCTION of the input, deciding per position how much of the loop
to admit. Recurrent depth is an RNN unrolled over layers, so that is the gating
its own literature prescribes.

Parameterisation: gate = sigmoid(W x + b) per token, initialised W = 0 and
b = logit(gate_init). At init that is EXACTLY the scalar gate for every input --
so the identity-at-init property, which is the only reason a graft can start
from a working model, survives unchanged. As W leaves zero the gate becomes
input-dependent.

That also means gate_init must be strictly in (0, 1): logit(0) is -inf.
"""

from __future__ import annotations

import math

import pytest
import torch

from training import dus_graft


def _tiny():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "smollm3", vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _fwd(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits


# --- the identity-at-init property must survive ------------------------------


def test_at_init_it_is_bit_identical_to_the_scalar_gate():
    ids = torch.randint(0, 64, (1, 12))
    a, ia = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True)
    b, ib = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True,
                            gate_mode="input")
    assert torch.equal(_fwd(a, ids), _fwd(b, ids))


def test_zero_gate_init_is_rejected_for_input_mode():
    """logit(0) is -inf; a silent -inf bias would poison the forward pass."""
    with pytest.raises(ValueError, match="gate_init"):
        dus_graft.graft(_tiny(), [1], gate_init=0.0, tie_weights=True,
                        gate_mode="input")


def test_bias_is_the_logit_of_gate_init():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.2, tie_weights=True,
                             gate_mode="input")
    fn = getattr(dus_graft._layer_list(m)[idx[0]], dus_graft.GATE_FN_ATTR)
    assert float(fn.bias) == pytest.approx(math.log(0.2 / 0.8), abs=1e-4)
    assert torch.count_nonzero(fn.weight) == 0


# --- it must actually become input-dependent ---------------------------------


def test_gate_varies_across_positions_once_W_is_nonzero():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.5, tie_weights=True,
                             gate_mode="input")
    fn = getattr(dus_graft._layer_list(m)[idx[0]], dus_graft.GATE_FN_ATTR)
    with torch.no_grad():
        fn.weight.normal_(0, 1.0)
    x = torch.randn(1, 7, 32)
    g = torch.sigmoid(fn(x))
    assert g.shape == (1, 7, 1), g.shape
    assert float(g.max() - g.min()) > 1e-3, "gate is constant across positions"


def test_gate_stays_in_the_unit_interval():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.5, tie_weights=True,
                             gate_mode="input")
    fn = getattr(dus_graft._layer_list(m)[idx[0]], dus_graft.GATE_FN_ATTR)
    with torch.no_grad():
        fn.weight.normal_(0, 50.0)
    g = torch.sigmoid(fn(torch.randn(1, 7, 32)))
    assert float(g.min()) >= 0.0 and float(g.max()) <= 1.0


# --- plumbing ----------------------------------------------------------------


def test_gate_fn_params_are_named_so_the_optimizer_groups_them_as_gates():
    """local_pipeline partitions params by `GATE_ATTR in name` to give gates
    their own lr. The gate FUNCTION must land in that group too."""
    m, _ = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True,
                           gate_mode="input")
    names = [n for n, p in m.named_parameters() if dus_graft.GATE_ATTR in n]
    assert any("weight" in n for n in names) and any("bias" in n for n in names)


def test_state_round_trips():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True,
                             gate_mode="input")
    fn = getattr(dus_graft._layer_list(m)[idx[0]], dus_graft.GATE_FN_ATTR)
    with torch.no_grad():
        fn.weight.normal_(0, 0.3); fn.bias.fill_(0.7)
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        dus_graft.save_dus_state(m, d, info={"sources": [1], "gate_mode": "input"})
        m2, idx2 = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True,
                                   gate_mode="input")
        dus_graft.load_dus_state(m2, d)
        fn2 = getattr(dus_graft._layer_list(m2)[idx2[0]], dus_graft.GATE_FN_ATTR)
        assert torch.allclose(fn.weight, fn2.weight)
        assert torch.allclose(fn.bias, fn2.bias)


def test_scalar_mode_is_still_the_default():
    import inspect
    assert inspect.signature(dus_graft.graft).parameters["gate_mode"].default == "scalar"
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True)
    assert not hasattr(dus_graft._layer_list(m)[idx[0]], dus_graft.GATE_FN_ATTR)


def test_apply_dus_leaves_the_gate_FUNCTION_trainable():
    """apply_dus re-enables gates after get_peft_model freezes everything
    non-LoRA. It originally touched only the scalar, so dus_gate_fn stayed
    frozen: W pinned at 0, sigmoid(Wx+b) constant at gate_init, i.e. a scalar
    gate that merely looked input-dependent. It trained and logged normally --
    only the reported gate param COUNT gave it away."""
    m, info = dus_graft.apply_dus(
        _tiny(), [1], rank=4, alpha=8, target_modules=["q_proj", "v_proj"],
        gate_init=0.05, tie_weights=True, gate_mode="input")
    numel = sum(p.numel() for n, p in m.named_parameters()
                if p.requires_grad and dus_graft.GATE_ATTR in n)
    # 1 scalar + hidden_size weights + 1 bias
    assert numel == 1 + 32 + 1, f"expected 34 trainable gate params, got {numel}"


def test_apply_dus_scalar_mode_has_only_the_scalar():
    m, info = dus_graft.apply_dus(
        _tiny(), [1], rank=4, alpha=8, target_modules=["q_proj", "v_proj"],
        gate_init=0.05, tie_weights=True)
    numel = sum(p.numel() for n, p in m.named_parameters()
                if p.requires_grad and dus_graft.GATE_ATTR in n)
    assert numel == 1
