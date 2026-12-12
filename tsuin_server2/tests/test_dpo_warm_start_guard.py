"""GPU-free tests for `local_pipeline._dpo_trainer_for_warm_start` (07-04 Task 3).

The double stands in for trl==1.8.0's DPOTrainer construction, which (dpo_trainer.py
`if _is_quantized_model:`) casts every trainable parameter to bf16 in place. The real
behaviour was CONFIRMED on a GPU by the 07-04 probe; these tests pin that the guard undoes
exactly that on warm-started models and touches nothing else.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import local_pipeline as lp  # noqa: E402


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Linear(4, 4)          # trainable, fp32 (the adapter)
        self.base = torch.nn.Linear(4, 4)          # frozen
        self.base.requires_grad_(False)
        self.is_loaded_in_4bit = True


class _CastingTrainer:
    """Reproduces trl 1.8.0's construction-time cast."""

    def __init__(self, model, args, train_dataset, processing_class, **extra):
        self.model = model
        self.extra = extra
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.bfloat16)


def _build(warm, **kw):
    torch.manual_seed(0)
    model = _TinyModel()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    trainer = lp._dpo_trainer_for_warm_start(
        model, None, None, None, {"marker": 1},
        warm_started_from="/x" if warm == "warm" else None,
        style_resumed_from="/y" if warm == "style" else None,
        four_bit=True, trainer_cls=_CastingTrainer, **kw,
    )
    return model, before, trainer


def test_guard_restores_bit_identical_fp32_on_style_resume(capsys):
    model, before, trainer = _build("style")
    for n, p in model.named_parameters():
        assert p.dtype == before[n].dtype, n
        assert torch.equal(p.detach(), before[n]), n
    assert trainer.extra == {"marker": 1}
    out = capsys.readouterr().out
    assert "WARMSTART_BF16_GUARD" in out and "restored 2/2" in out


def test_guard_restores_on_twin_warm_start():
    model, before, _ = _build("warm")
    assert all(p.dtype == torch.float32 for n, p in model.named_parameters())


def test_fresh_lora_branch_is_untouched_the_cast_still_happens(capsys):
    # Neither warm-start path: no snapshot, no restore -- behaviour identical to before 07-04.
    model, _, _ = _build(None)
    assert model.lora.weight.dtype == torch.bfloat16
    assert "WARMSTART_BF16_GUARD" not in capsys.readouterr().out


def test_frozen_and_already_bf16_params_are_not_touched():
    torch.manual_seed(0)
    model = _TinyModel()
    model.lora.to(torch.bfloat16)               # already bf16 before construction
    lp._dpo_trainer_for_warm_start(
        model, None, None, None, {}, warm_started_from="/x", style_resumed_from=None,
        trainer_cls=_CastingTrainer)
    assert model.lora.weight.dtype == torch.bfloat16      # not "restored" to anything
    assert model.base.weight.dtype == torch.float32       # frozen, never cast


def test_guard_constant_names_the_evidence():
    g = lp.WARMSTART_BF16_GUARD
    assert "07-04-PROBE-cell-4bit.json" in g and "trl==1.8.0" in g and "compounding" in g
