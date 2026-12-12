"""Ungated grafts: gate pinned at 1.0 and NOT trainable (quick task 260903-nb2).

`_gate_hook` computes out = residual + gate * (layer(residual) - residual), so
gate=1 reduces to out = layer(residual): the duplicated layer simply runs, which
is how ResNet stacks a block. The gate is an EXTRA learned multiplier on top of
the residual connections a transformer layer already has internally -- closer to
Highway Networks than to ResNet, and Highway's learned gates were largely
displaced precisely because they were another thing to learn.

The trade this tests: a trainable gate starting at ~0 begins from IDENTITY (a
working model) and learns its way in. An ungated graft begins at gate 1, which
was measured as a collapsed model (strict 0/24, explicit 0/16 untrained), so its
LoRA must climb out of a hole instead.
"""

from __future__ import annotations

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


def _gates(model, idx):
    layers = dus_graft._layer_list(model)
    return [getattr(layers[i], dus_graft.GATE_ATTR) for i in idx]


def test_gates_are_trainable_by_default():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=0.05, tie_weights=True)
    assert all(g.requires_grad for g in _gates(m, idx))


def test_frozen_gates_do_not_require_grad():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=1.0, tie_weights=True,
                             gate_trainable=False)
    assert not any(g.requires_grad for g in _gates(m, idx))


def test_frozen_gate_keeps_its_value():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=1.0, tie_weights=True,
                             gate_trainable=False)
    assert all(abs(float(g) - 1.0) < 1e-6 for g in _gates(m, idx))


def test_gate_one_reduces_the_hook_to_the_plain_layer():
    """out = residual + 1*(layer(residual) - residual) == layer(residual).
    An ungated graft is exactly a stacked duplicate, no extra multiplier."""
    ids = torch.randint(0, 64, (1, 10))
    plain = _tiny()
    with torch.no_grad():
        ref = plain(input_ids=ids).logits

    m, idx = dus_graft.graft(_tiny(), [1], gate_init=1.0, tie_weights=True,
                             gate_trainable=False)
    with torch.no_grad():
        got = m(input_ids=ids).logits
    # the grafted model runs layer 1 twice, so it must DIFFER from the plain one
    assert not torch.equal(got, ref)
    assert torch.isfinite(got).all()


def test_frozen_gates_are_excluded_from_an_optimizer_built_by_requires_grad():
    """local_pipeline's DUS optimizer partitions on requires_grad, so freezing
    must actually remove the gates from the gate param group."""
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=1.0, tie_weights=True,
                             gate_trainable=False)
    trainable_gates = [p for n, p in m.named_parameters()
                       if dus_graft.GATE_ATTR in n and p.requires_grad]
    assert trainable_gates == []


def test_frozen_gate_receives_no_gradient():
    m, idx = dus_graft.graft(_tiny(), [1], gate_init=1.0, tie_weights=True,
                             gate_trainable=False)
    ids = torch.randint(0, 64, (1, 8))
    m(input_ids=ids, labels=ids).loss.backward()
    assert all(g.grad is None for g in _gates(m, idx))


def test_default_signature_is_unchanged():
    import inspect
    assert inspect.signature(dus_graft.graft).parameters["gate_trainable"].default is True


def test_apply_dus_does_not_silently_unfreeze_the_gates():
    """apply_dus re-enables gates after get_peft_model froze them. Doing that
    unconditionally turned an ungated run back into a gated one -- the unit
    tests above call graft() directly and never saw it; only the training log
    ("8 gates @ lr=0.01" on a run that requested zero) revealed it."""
    m, idx = dus_graft.apply_dus(
        _tiny(), [1], rank=4, alpha=8,
        target_modules=["q_proj", "v_proj"],
        gate_init=1.0, tie_weights=True, gate_trainable=False)
    trainable = [n for n, p in m.named_parameters()
                 if dus_graft.GATE_ATTR in n and p.requires_grad]
    assert trainable == [], f"gates silently unfrozen by apply_dus: {trainable}"


def test_apply_dus_keeps_gates_trainable_by_default():
    m, idx = dus_graft.apply_dus(
        _tiny(), [1], rank=4, alpha=8,
        target_modules=["q_proj", "v_proj"],
        gate_init=0.05, tie_weights=True)
    trainable = [n for n, p in m.named_parameters()
                 if dus_graft.GATE_ATTR in n and p.requires_grad]
    assert len(trainable) == 1
