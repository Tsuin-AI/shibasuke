"""Per-graft-layer training subsets (quick task 260906-5cq, prereg 260906-4vu).

The continual-learning regime under test trains ONE grafted layer per phase and
freezes the rest. That is only meaningful if "frozen" is real, so these tests
pin the two ways it could silently not be:

  * the LoRA quietly landing on every graft, which trains all four while the log
    says one -- `apply_dus` already raises when LoRA misses the graft, and that
    assertion has to follow the subset rather than the whole graft;
  * a frozen graft's GATE still receiving gradient, which would let a layer the
    phase claims to have frozen keep moving.

What these tests deliberately do NOT establish: that freezing prevents
forgetting. A frozen graft's parameters holding still says nothing about a
downstream trainable graft learning to cancel its contribution. That is
behavioral, needs a real corpus, and is prereg §7.
"""

from __future__ import annotations

import pytest
import torch

from training import dus_graft

TARGETS = ["q_proj", "v_proj"]


def _tiny():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        "smollm3", vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval()


def _apply(train_grafts, sources=(2, 3)):
    return dus_graft.apply_dus(
        _tiny(), list(sources), rank=4, alpha=8, target_modules=TARGETS,
        placement="tail", train_grafts=train_grafts)


def _gate_grads(model, indices):
    layers = dus_graft._layer_list(model)
    return {i: getattr(layers[i], dus_graft.GATE_ATTR).requires_grad for i in indices}


def test_default_trains_every_graft():
    """None must be exactly the old behaviour -- every prior DUS run relied on it."""
    model, info = _apply(None)
    assert info["train_indices"] == info["graft_indices"]
    assert info["frozen_graft_indices"] == []
    assert info["lora_layers_hit"] == sorted(info["graft_indices"])


def test_subset_puts_lora_only_on_the_named_graft():
    model, info = _apply([0])
    first = info["graft_indices"][0]
    assert info["train_indices"] == [first]
    assert info["lora_layers_hit"] == [first]
    assert info["frozen_graft_indices"] == info["graft_indices"][1:]


def test_frozen_graft_gates_do_not_require_grad():
    model, info = _apply([0])
    grads = _gate_grads(model, info["graft_indices"])
    assert grads[info["train_indices"][0]] is True
    for i in info["frozen_graft_indices"]:
        assert grads[i] is False, f"graft {i} was supposed to be frozen"


def test_frozen_graft_has_no_trainable_parameters_at_all():
    """Not just the gate: nothing under a frozen grafted layer may want gradient."""
    model, info = _apply([0])
    frozen = set(info["frozen_graft_indices"])
    for name, param in model.named_parameters():
        if "layers." not in name or not param.requires_grad:
            continue
        idx = int(name.split("layers.")[1].split(".")[0])
        assert idx not in frozen, f"{name} is trainable inside frozen graft {idx}"


def test_position_is_into_sources_not_an_absolute_layer_index():
    """`train_grafts=[1]` means the SECOND graft, not layer 1 of the model."""
    model, info = _apply([1])
    assert info["train_indices"] == [info["graft_indices"][1]]


def test_out_of_range_position_raises():
    with pytest.raises(ValueError, match="out of range"):
        _apply([2])          # only two grafts exist


def test_duplicate_positions_raise():
    with pytest.raises(ValueError, match="duplicate"):
        _apply([0, 0])


def test_empty_subset_raises_rather_than_training_nothing():
    """The silent-zero shape: an empty subset would train nothing and log fine."""
    with pytest.raises(ValueError, match="nothing would train"):
        _apply([])


# --- training BASE layers alongside grafts (quick task 260906-gf7) -----------
# This deliberately breaks the frozen-base guarantee, so the tests pin that the
# breakage is EXPLICIT and RECORDED rather than silent.

def test_base_layers_are_trained_alongside_the_graft():
    model, info = dus_graft.apply_dus(
        _tiny(), [2, 3], rank=4, alpha=8, target_modules=TARGETS,
        placement="tail", train_grafts=[0], train_base_layers=[3])
    first = info["graft_indices"][0]
    assert info["train_indices"] == sorted([3, first])
    assert info["lora_layers_hit"] == sorted([3, first])
    assert info["train_base_layers"] == [3]


def test_base_frozen_flag_records_the_breakage():
    _, plain = dus_graft.apply_dus(
        _tiny(), [2, 3], rank=4, alpha=8, target_modules=TARGETS,
        placement="tail", train_grafts=[0])
    assert plain["base_frozen"] is True
    assert plain["train_base_layers"] == []
    _, broken = dus_graft.apply_dus(
        _tiny(), [2, 3], rank=4, alpha=8, target_modules=TARGETS,
        placement="tail", train_grafts=[0], train_base_layers=[3])
    assert broken["base_frozen"] is False


def test_naming_a_graft_as_a_base_layer_raises():
    """A graft index passed here would double-select and mislead the record."""
    m = _tiny()
    with pytest.raises(ValueError, match="is a GRAFT"):
        dus_graft.apply_dus(m, [2, 3], rank=4, alpha=8, target_modules=TARGETS,
                            placement="tail", train_grafts=[0],
                            train_base_layers=[4])


def test_out_of_range_base_layer_raises():
    with pytest.raises(ValueError, match="out of range"):
        dus_graft.apply_dus(_tiny(), [2, 3], rank=4, alpha=8,
                            target_modules=TARGETS, placement="tail",
                            train_grafts=[0], train_base_layers=[99])
