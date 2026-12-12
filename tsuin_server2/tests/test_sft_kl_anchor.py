"""TWIN_SFT_KL_REF: KL(ref || policy) on VOICE rows only, resolved inside packed sequences.

Tiny Llama + PEFT on CPU. A stand-in base class plays SFTTrainer.compute_loss so the
test needs no TRL; one stand-in returns logits=None, as TRL's default chunked_nll does.
"""
from __future__ import annotations

import tempfile
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from training import local_pipeline as lp  # noqa: E402

EXCL = 150
CFG = LlamaConfig(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
LC = dict(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0)


def _stats():
    return {"calls": 0, "packed_batches": 0, "kl_positions": 0, "excluded_tokens": 0,
            "kl_sum": 0.0, "kl_n": 0, "kl_first": None, "kl_last": None}


class _Base:
    def __init__(self):
        self.args = types.SimpleNamespace(gradient_accumulation_steps=1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(input_ids=inputs["input_ids"], position_ids=inputs.get("position_ids"),
                    labels=inputs["labels"])
        return (out.loss, out) if return_outputs else out.loss


class _BaseNoLogits(_Base):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(input_ids=inputs["input_ids"], position_ids=inputs.get("position_ids"),
                    labels=inputs["labels"])
        out.logits = None
        return (out.loss, out) if return_outputs else out.loss


@pytest.fixture()
def setup():
    torch.manual_seed(0)
    base = LlamaForCausalLM(CFG)
    ref = get_peft_model(LlamaForCausalLM(CFG), LoraConfig(**LC))
    ref.base_model.model.load_state_dict(base.state_dict(), strict=False)
    for n, p in ref.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    d = tempfile.mkdtemp()
    ref.save_pretrained(d)
    model = get_peft_model(base, LoraConfig(**LC))
    for n, p in model.named_parameters():
        if "lora_B" in n and ".default." in n:
            torch.nn.init.normal_(p, std=0.1)
    model.load_adapter(d, adapter_name="klref", is_trainable=False)
    model.set_adapter("default")
    # packed: voice seg (10) | rehearsal seg (8, contains EXCL) | voice seg (6)
    ids, pos = [], []
    for length, ex in ((10, False), (8, True), (6, False)):
        s = torch.randint(0, 140, (length,)).tolist()
        if ex:
            s[3] = EXCL
        ids += s
        pos += list(range(length))
    inputs = {"input_ids": torch.tensor([ids]), "position_ids": torch.tensor([pos])}
    inputs["labels"] = inputs["input_ids"].clone()
    return model, inputs


def test_counts_exclusion_and_gradient_routing(setup):
    model, inputs = setup
    refp = {n: p.detach().clone() for n, p in model.named_parameters() if ".klref." in n}
    st = _stats()
    trainer = lp._make_kl_sft_trainer(_Base, model, 1.0, EXCL, st)()
    plain = _Base().compute_loss(model, inputs)
    loss = trainer.compute_loss(model, inputs)
    assert st["kl_positions"] == (10 - 1) + (6 - 1)          # within-segment positions, voice only
    assert st["excluded_tokens"] == 8
    assert st["kl_first"] > 1e-4 and float(loss) > float(plain)
    assert model.active_adapter == "default"
    loss.backward()
    for n, p in model.named_parameters():
        if ".klref." in n:
            assert p.grad is None and torch.equal(p, refp[n])
        elif ".default." in n and "lora" in n:
            assert p.grad is not None and float(p.grad.abs().sum()) > 0


def test_kl_is_zero_against_an_identical_reference(setup):
    model, inputs = setup
    with torch.no_grad():
        params = dict(model.named_parameters())
        for n, p in params.items():
            if ".klref." in n:
                p.copy_(params[n.replace(".klref.", ".default.")])
    st = _stats()
    lp._make_kl_sft_trainer(_Base, model, 1.0, EXCL, st)().compute_loss(model, inputs)
    assert abs(st["kl_first"]) < 1e-6


def test_chunked_nll_path_matches_full_logits(setup):
    """TRL's default chunked_nll returns logits=None; the final-norm hook must give the same KL."""
    model, inputs = setup
    sa, sb = _stats(), _stats()
    lp._make_kl_sft_trainer(_Base, model, 1.0, EXCL, sa)().compute_loss(model, inputs)
    loss = lp._make_kl_sft_trainer(_BaseNoLogits, model, 1.0, EXCL, sb)().compute_loss(model, inputs)
    assert sa["student_logits_from"] == "outputs" and sb["student_logits_from"] == "final_norm_hook"
    assert abs(sa["kl_first"] - sb["kl_first"]) < 1e-5
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for n, p in model.named_parameters() if ".default." in n and "lora" in n)


def test_unpacked_batch_is_one_segment(setup):
    model, _ = setup
    st = _stats()
    x = {"input_ids": torch.randint(0, 140, (1, 12))}
    x["labels"] = x["input_ids"].clone()
    lp._make_kl_sft_trainer(_Base, model, 1.0, EXCL, st)().compute_loss(model, x)
    assert st["kl_positions"] == 11 and st["packed_batches"] == 0
