"""TWIN_SFT_ROUTE: voice rows train only 'default', rehearsal rows only 'rehearsal'.

Tiny Llama + PEFT on CPU with gradient checkpointing on, as in real training.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("safetensors")

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from training import local_pipeline as lp  # noqa: E402

EXCL = 150
CFG = LlamaConfig(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)


class _Acc:
    def backward(self, loss):
        loss.backward()


class _Base:
    def __init__(self):
        self.args = types.SimpleNamespace(gradient_accumulation_steps=1)
        self.optimizer = object()
        self.accelerator = _Acc()

    def _prepare_inputs(self, x):
        return x

    def compute_loss_context_manager(self):
        return contextlib.nullcontext()


@pytest.fixture()
def routed():
    torch.manual_seed(0)
    base_sd = LlamaForCausalLM(CFG).state_dict()

    def fresh():
        m = LlamaForCausalLM(CFG)
        m.load_state_dict(base_sd)
        return m

    lc = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], lora_dropout=0.0)
    model = get_peft_model(fresh(), lc)
    model.add_adapter("rehearsal", lc)
    model.base_model.set_adapter(["default", "rehearsal"])
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.2)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    ids, pos = [], []
    for length, ex in ((10, False), (8, True), (6, False)):
        s = torch.randint(0, 140, (length,)).tolist()
        if ex:
            s[3] = EXCL
        ids += s
        pos += list(range(length))
    ids, pos = torch.tensor([ids]), torch.tensor([pos])
    labels = ids.clone()
    labels[0, [0, 10, 18]] = -100                      # TRL masks each packed row's first token
    return model, fresh, {"input_ids": ids, "position_ids": pos, "labels": labels}


def test_routing_partitions_ce_and_routes_gradients(routed):
    model, _, inputs = routed
    st = {"steps": 0, "voice_positions": 0, "rehearsal_positions": 0,
          "voice_ce_sum": 0.0, "rehearsal_ce_sum": 0.0}
    trainer = lp._make_routed_sft_trainer(_Base, model, EXCL, st)()
    pv = [p for n, p in model.named_parameters() if "lora_" in n and ".default." in n]
    pr = [p for n, p in model.named_parameters() if "lora_" in n and ".rehearsal." in n]
    ids, labels = inputs["input_ids"], inputs["labels"]
    lg = model(input_ids=ids, position_ids=inputs["position_ids"]).logits[0, :-1].float()
    tgt = labels[0, 1:]
    valid = tgt != -100
    reh_tok = torch.zeros(ids.shape[1], dtype=torch.bool)
    reh_tok[10:18] = True
    rmask, denom = valid & reh_tok[1:], float(valid.sum())
    vmask = valid & ~rmask
    ce = lambda m: torch.nn.functional.cross_entropy(lg[m], tgt[m], reduction="sum")  # noqa: E731
    gv = torch.autograd.grad(ce(vmask) / denom, pv, retain_graph=True)
    gr = torch.autograd.grad(ce(rmask) / denom, pr, retain_graph=True)
    plain = float(torch.nn.functional.cross_entropy(lg[valid], tgt[valid], reduction="sum") / denom)
    model.zero_grad()
    total = trainer.training_step(model, inputs, num_items_in_batch=int(valid.sum()))
    assert st["voice_positions"] == 14 and st["rehearsal_positions"] == 7
    assert abs(float(total) - plain) < 1e-5            # objective == plain CE
    for p, g in zip(pv, gv):
        assert torch.allclose(p.grad, g, atol=1e-6)
    for p, g in zip(pr, gr):
        assert torch.allclose(p.grad, g, atol=1e-6)
    assert all(p.requires_grad for p in pv + pr)


def test_combined_adapter_reproduces_both(routed):
    model, fresh, inputs = routed
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=inputs["input_ids"], position_ids=inputs["position_ids"]).logits
    d = tempfile.mkdtemp()
    tok = types.SimpleNamespace(save_pretrained=lambda _d: None)
    info = lp._save_routed_adapters(model, tok, os.path.join(d, "sft"), os.path.join(d, "sft_voice"))
    assert info["combined_rank"] == 8
    m2 = PeftModel.from_pretrained(fresh(), os.path.join(d, "sft")).eval()
    with torch.no_grad():
        comb = m2(input_ids=inputs["input_ids"], position_ids=inputs["position_ids"]).logits
    assert float((comb - ref).abs().max()) < 1e-4
