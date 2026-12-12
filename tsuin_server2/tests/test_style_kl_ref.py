"""Guards the style-aware KL-reference mechanic (the fix so RL stops eroding the
developer's accumulated voice). Uses a tiny CPU model — the real _grpo_stage needs
a GPU, but the load/toggle/save mechanic it relies on is exercised here.
"""
import tempfile, warnings
import pytest

torch = pytest.importorskip("torch")
warnings.filterwarnings("ignore")
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402
from peft import LoraConfig, get_peft_model, PeftModel  # noqa: E402


def _lc():
    return LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], task_type="CAUSAL_LM")


@pytest.fixture
def shared_base(tmp_path):
    cfg = AutoConfig.for_model("gpt2", n_layer=2, n_head=2, n_embd=32, vocab_size=100)
    d = tmp_path / "base"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(d)
    return lambda: AutoModelForCausalLM.from_pretrained(d)


def test_style_ref_toggle_changes_the_kl_reference(shared_base, tmp_path):
    ids = torch.randint(0, 100, (2, 8))
    # a non-trivial style snapshot
    snap = tmp_path / "style"
    sm = get_peft_model(shared_base(), _lc())
    opt = torch.optim.SGD([p for p in sm.parameters() if p.requires_grad], lr=0.5)
    for _ in range(8):
        opt.zero_grad(); sm(ids, labels=ids).loss.backward(); opt.step()
    sm.save_pretrained(snap)
    # policy warm-started from style (== base+style+task once trained; here just base+style)
    pol = tmp_path / "policy"
    PeftModel.from_pretrained(shared_base(), snap).save_pretrained(pol)

    model = PeftModel.from_pretrained(shared_base(), pol, is_trainable=True)
    model.load_adapter(str(snap), adapter_name="styleref", is_trainable=False)
    model.set_adapter("default")
    model.eval()

    with torch.no_grad():
        model.set_adapter("styleref"); ref_style = model(ids).logits.clone()
        model.set_adapter("default")
        with model.disable_adapter():  ref_base = model(ids).logits.clone()
    # the whole point: base+style reference differs from the base reference
    assert not torch.allclose(ref_style, ref_base)
    assert model.active_adapters == ["default"]  # restored


def test_dropping_styleref_yields_single_adapter_artifact(shared_base, tmp_path):
    snap = tmp_path / "style"
    get_peft_model(shared_base(), _lc()).save_pretrained(snap)
    pol = tmp_path / "policy"
    PeftModel.from_pretrained(shared_base(), snap).save_pretrained(pol)

    model = PeftModel.from_pretrained(shared_base(), pol, is_trainable=True)
    model.load_adapter(str(snap), adapter_name="styleref", is_trainable=False)
    assert set(model.peft_config) == {"default", "styleref"}
    # cleanup before save -> serving gets exactly one adapter, as today
    model.set_adapter("default")
    model.delete_adapter("styleref")
    assert set(model.peft_config) == {"default"}
    out = tmp_path / "served"
    model.save_pretrained(out)
    served = PeftModel.from_pretrained(shared_base(), out)
    assert set(served.peft_config) == {"default"}


def test_optimizer_trains_policy_only_not_styleref(shared_base, tmp_path):
    ids = torch.randint(0, 100, (2, 8))
    snap = tmp_path / "style"
    get_peft_model(shared_base(), _lc()).save_pretrained(snap)
    pol = tmp_path / "policy"
    PeftModel.from_pretrained(shared_base(), snap).save_pretrained(pol)

    model = PeftModel.from_pretrained(shared_base(), pol, is_trainable=True)
    model.load_adapter(str(snap), adapter_name="styleref", is_trainable=False)
    model.set_adapter("default")
    model.train()
    model(ids, labels=ids).loss.backward()
    g = {"default": 0.0, "styleref": 0.0}
    for n, p in model.named_parameters():
        if p.grad is not None:
            for k in g:
                if k in n:
                    g[k] += p.grad.abs().sum().item()
    assert g["default"] > 0      # policy learns
    assert g["styleref"] == 0.0  # frozen reference never moves
