"""Depth Up-Scaling (arXiv:2312.15166) with a zero-gated graft.

SOLAR duplicates layers and heals the seam with continued pretraining. We have no
pretraining budget, so instead every grafted layer is wrapped in a gate that is
zero at initialisation: the graft contributes exactly nothing until training moves
the gate off zero. The model at init is therefore BIT-IDENTICAL to the ungrafted
one, which `assert_identity` proves rather than assumes.

The point of the exercise: the base (and any adapter merged into it) stays frozen
and untouched, so the interference surface is a NEW set of parameters that starts
at zero contribution -- rather than a delta smeared over weights that already
encode the twin's voice.

Two silent-corruption traps this module exists to handle:

  * `no_rope_layers` is a per-layer list -- SmolLM3 makes every 4th layer NoPE.
    A duplicated layer must inherit its SOURCE layer's rope-ness, or it computes
    something different from the weights it was copied from.
  * `layer_idx` selects the KV-cache slot. Duplicated layers sharing an index
    silently read the wrong cache and generate fluent nonsense.
"""

from __future__ import annotations

import copy
from typing import Iterable, Sequence

import torch
from torch import nn

GATE_ATTR = "dus_gate"
# The input-dependent gate lives here. Its name CONTAINS GATE_ATTR on purpose:
# local_pipeline partitions optimizer params by `GATE_ATTR in name` to give
# gates their own learning rate, and the gate function must land in that group.
GATE_FN_ATTR = "dus_gate_fn"


def _layer_list(model) -> nn.ModuleList:
    """The decoder layer ModuleList, whether or not the model is PEFT-wrapped."""
    m = getattr(model, "base_model", model)
    m = getattr(m, "model", m)
    while not hasattr(m, "layers"):
        nxt = getattr(m, "model", None)
        if nxt is None or nxt is m:
            raise AttributeError("could not locate decoder .layers on this model")
        m = nxt
    return m.layers


def _gate_hook(module, args, kwargs, output):
    """out = residual + gate * (layer(residual) - residual). gate=0 -> identity."""
    residual = kwargs.get("hidden_states")
    if residual is None:
        if not args:
            raise RuntimeError("DUS gate hook: no hidden_states in args or kwargs")
        residual = args[0]
    fn = getattr(module, GATE_FN_ATTR, None)
    if fn is not None:
        # sigmoid(W x + b) per token -> [B, T, 1], broadcast over hidden dim.
        gate = torch.sigmoid(fn(residual.to(fn.weight.dtype))).to(residual.dtype)
    else:
        gate = getattr(module, GATE_ATTR)
    if isinstance(output, tuple):
        hidden = output[0]
        gated = residual + gate * (hidden - residual)
        return (gated,) + tuple(output[1:])
    return residual + gate * (output - residual)


def _tie_params(dst: nn.Module, src: nn.Module) -> None:
    """Re-point every Parameter on `dst` at the SAME object on `src`.

    Turns a DUS graft (duplicated weights, more parameters) into recurrent depth
    (the same weights applied again). The copy keeps its own `layer_idx` and its
    own gate -- sharing those would reintroduce the KV-cache trap this module
    already warns about -- but every weight tensor is literally the source's.
    """
    for name, param in src.named_parameters(recurse=True):
        if name.endswith(GATE_ATTR):
            continue
        obj = dst
        parts = name.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], param)


def graft(model, sources: Sequence[int], *, gate_init: float = 0.0,
          placement: str = "after_source", tie_weights: bool = False,
          gate_trainable: bool = True, gate_mode: str = "scalar"):
    """Insert a zero-gated copy of each layer in `sources`.

    `placement` decides WHERE the copies go, and the two options are not
    cosmetic:

      "after_source" -- each copy sits immediately after the layer it was copied
          from, so the graft perturbs the residual stream MID-COMPUTATION, in the
          middle of wherever the model is deciding things.
      "tail"         -- every copy is appended after the final layer, in source
          order, so the graft only reshapes the FINAL representation and leaves
          the whole original forward pass intact up to that point.

    `tie_weights` shares the source's Parameter objects with the copy instead of
    duplicating them, which turns this from Depth Up-Scaling into RECURRENT
    DEPTH: the same weights run again rather than a new set being learned. The
    parameter count then rises only by one scalar gate per graft. Default False
    keeps every existing DUS run byte-identical.

    Returns (model, graft_indices) where graft_indices are the positions of the
    new layers in the REWRITTEN stack -- what PEFT's `layers_to_transform` wants.
    """
    if gate_mode not in ("scalar", "input"):
        raise ValueError(f"gate_mode must be 'scalar' or 'input', got {gate_mode!r}")
    if gate_mode == "input" and not (0.0 < gate_init < 1.0):
        raise ValueError(
            f"gate_mode='input' needs 0 < gate_init < 1 (bias is logit(gate_init)); "
            f"got gate_init={gate_init}"
        )
    if placement not in ("after_source", "tail"):
        raise ValueError(f"placement must be 'after_source' or 'tail', got {placement!r}")
    layers = _layer_list(model)
    cfg = model.config
    n_before = len(layers)
    if sorted(set(sources)) != sorted(sources):
        raise ValueError(f"duplicate source layers: {sources}")
    for s in sources:
        if not 0 <= s < n_before:
            raise ValueError(f"source layer {s} out of range 0..{n_before - 1}")

    no_rope = list(getattr(cfg, "no_rope_layers", []) or [])
    types = list(getattr(cfg, "layer_types", []) or [])
    if no_rope and len(no_rope) != n_before:
        raise ValueError(f"no_rope_layers len {len(no_rope)} != {n_before} layers")
    if types and len(types) != n_before:
        raise ValueError(f"layer_types len {len(types)} != {n_before} layers")

    new_layers, new_no_rope, new_types, graft_idx = [], [], [], []
    src_set = set(sources)
    for i, layer in enumerate(layers):
        new_layers.append(layer)
        if no_rope:
            new_no_rope.append(no_rope[i])
        if types:
            new_types.append(types[i])
        if placement == "after_source" and i in src_set:
            dup = copy.deepcopy(layer)
            if tie_weights:
                _tie_params(dup, layer)
            graft_idx.append(len(new_layers))
            new_layers.append(dup)
            # the copy must inherit the SOURCE layer's rope-ness and type
            if no_rope:
                new_no_rope.append(no_rope[i])
            if types:
                new_types.append(types[i])

    if placement == "tail":
        # Appended in the order given, after every original layer.
        for i in sources:
            dup = copy.deepcopy(layers[i])
            if tie_weights:
                _tie_params(dup, layers[i])
            graft_idx.append(len(new_layers))
            new_layers.append(dup)
            if no_rope:
                new_no_rope.append(no_rope[i])
            if types:
                new_types.append(types[i])

    # KV-cache slots: every layer needs its own index in the rewritten stack.
    for pos, layer in enumerate(new_layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = pos
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = pos

    for pos in graft_idx:
        layer = new_layers[pos]
        dev = next(layer.parameters()).device
        # NOT the layer's own dtype: under 4-bit quantisation the layer's params
        # are uint8, and a uint8 Parameter cannot require gradients. Take the
        # first FLOATING param, falling back to float32.
        dtype = next((p.dtype for p in layer.parameters() if p.is_floating_point()),
                     torch.float32)
        # gate_trainable=False + gate_init=1.0 is the UNGATED graft: the hook
        # reduces to out = layer(residual), i.e. a plainly stacked duplicate with
        # no extra learned multiplier -- ResNet's arrangement rather than
        # Highway's. It gives up the identity start that makes a gated graft
        # begin from a working model.
        gate = nn.Parameter(torch.full((1,), float(gate_init), device=dev, dtype=dtype),
                            requires_grad=bool(gate_trainable))
        setattr(layer, GATE_ATTR, gate)
        if gate_mode == "input":
            # gate = sigmoid(W x + b), W = 0 and b = logit(gate_init), so at init
            # it equals the scalar gate for EVERY input -- the identity-at-init
            # property survives -- and becomes input-dependent as W leaves zero.
            import math as _math

            hidden = getattr(model.config, "hidden_size")
            fn = nn.Linear(hidden, 1, bias=True, device=dev, dtype=dtype)
            with torch.no_grad():
                fn.weight.zero_()
                fn.bias.fill_(_math.log(gate_init / (1.0 - gate_init)))
            for _p in fn.parameters():
                _p.requires_grad_(bool(gate_trainable))
            setattr(layer, GATE_FN_ATTR, fn)
        layer.register_forward_hook(_gate_hook, with_kwargs=True)

    parent = getattr(model, "base_model", model)
    parent = getattr(parent, "model", parent)
    while not hasattr(parent, "layers"):
        parent = parent.model
    parent.layers = nn.ModuleList(new_layers)

    cfg.num_hidden_layers = len(new_layers)
    if no_rope:
        cfg.no_rope_layers = new_no_rope
    if types:
        cfg.layer_types = new_types
    return model, graft_idx


def gate_values(model) -> list[float]:
    return [
        float(getattr(l, GATE_ATTR).detach().float().reshape(-1)[0])
        for l in _layer_list(model)
        if hasattr(l, GATE_ATTR)
    ]


def freeze_except_graft(model, graft_indices: Iterable[int]) -> int:
    """Freeze every parameter except the graft gates. Returns trainable count."""
    keep = set(graft_indices)
    layers = _layer_list(model)
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for i in keep:
        gate = getattr(layers[i], GATE_ATTR, None)
        if gate is not None:
            gate.requires_grad_(True)
            n += gate.numel()
    return n


@torch.no_grad()
def assert_identity(build_model, sources, *, prompt_ids=None, tol: float = 0.0,
                    placement: str = "after_source"):
    """Prove the zero-gated graft is the same function as the ungrafted model.

    `build_model` must return a FRESH model each call. Compares logits on the same
    input. tol=0.0 demands bit-exactness, which is the only honest bar at init:
    a zero gate multiplies the graft's whole contribution by zero, so any drift
    means the graft changed something it should not have (rope, cache, or types).
    """
    ids = prompt_ids if prompt_ids is not None else torch.tensor([[1, 450, 4996, 17354, 1701, 29916]])

    plain = build_model()
    ids = ids.to(next(plain.parameters()).device)
    ref = plain(ids).logits.detach().float().cpu()
    n_ref = plain.config.num_hidden_layers
    del plain
    torch.cuda.empty_cache()

    grafted, idx = graft(build_model(), sources, placement=placement)
    got = grafted(ids).logits.detach().float().cpu()
    n_got = grafted.config.num_hidden_layers
    gates = gate_values(grafted)
    del grafted
    torch.cuda.empty_cache()

    max_abs = float((ref - got).abs().max())
    ok = (max_abs == 0.0) if tol == 0.0 else (max_abs <= tol)
    return {
        "identical": bool(ok),
        "max_abs_logit_diff": max_abs,
        "layers_before": n_ref,
        "layers_after": n_got,
        "graft_indices": idx,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Training entry point: base(+merged adapter, frozen) -> graft -> LoRA on graft
# ---------------------------------------------------------------------------

DUS_STATE_FILE = "dus_state.pt"


def apply_dus(model, sources: Sequence[int], *, rank: int, alpha: int,
              target_modules, gate_init: float = 0.0, dropout: float = 0.05,
              placement: str = "after_source", tie_weights: bool = False,
              gate_trainable: bool = True, gate_mode: str = "scalar",
              train_grafts: Sequence[int] | None = None,
              train_base_layers: Sequence[int] | None = None):
    """Turn a loaded PeftModel into a Depth-Up-Scaled policy.

    The incoming adapter is MERGED into the base and then frozen forever -- that
    is the whole point: the weights carrying the twin's voice become read-only,
    and the only trainable parameters are the graft's gates plus a fresh LoRA
    that exists ONLY on the grafted layers.

    `train_grafts` selects WHICH grafted layers train, by POSITION in `sources`
    (0 is the first grafted layer, "G1"). The others keep their weights and their
    gates but are frozen, which is what a per-layer continual-learning regime
    needs: phase k trains graft k while every other graft holds still. None (the
    default) trains all of them, exactly as before.

    Note what freezing here does and does NOT buy. It pins the frozen grafts'
    PARAMETERS; it cannot stop a trainable graft placed downstream from learning
    to cancel a frozen one's contribution. Forgetting in a residual stack is
    functional, not parametric, so a frozen-weights assertion is necessary
    evidence and not sufficient evidence (prereg 260906-4vu §7).

    `train_base_layers` ALSO trains the named ORIGINAL layers, by absolute index
    in the rewritten stack. **This deliberately breaks the frozen-base
    guarantee** -- the property that makes a graft a graft, and the reason the
    identity check exists. Nothing here is bit-identical to the base any more,
    and an adapter trained this way is not comparable to one that only touched
    grafts. It exists to answer one question: does unfreezing the SEAM between
    the base and the graft change what the graft can learn? Leave it None for
    every run that is supposed to keep the base intact.

    `tie_weights=True` makes the graft RECURRENT DEPTH rather than Depth
    Up-Scaling: the copy shares its source's weights, so the only new parameters
    are the gates and the graft LoRA. Note what that costs -- DUS gives the copy
    its own free weights to drift with, while a tied graft is pinned to weights
    never fit to run twice, and measured collapse follows (quick task 260903-nb2:
    fmt|call 67% -> 29% at gate 0.25, 0% at 0.5).
    """
    from peft import LoraConfig, get_peft_model

    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()

    model, graft_idx = graft(model, sources, gate_init=gate_init,
                             placement=placement, tie_weights=tie_weights,
                             gate_trainable=gate_trainable, gate_mode=gate_mode)

    if train_grafts is None:
        train_idx = list(graft_idx)
        train_pos = list(range(len(graft_idx)))
    else:
        train_pos = [int(p) for p in train_grafts]
        if sorted(set(train_pos)) != sorted(train_pos):
            raise ValueError(f"duplicate train_grafts positions: {train_pos}")
        if not train_pos:
            raise ValueError(
                "train_grafts is empty -- nothing would train, and the run would "
                "log normally while learning nothing")
        for p in train_pos:
            if not 0 <= p < len(graft_idx):
                raise ValueError(
                    f"train_grafts position {p} out of range 0..{len(graft_idx) - 1} "
                    f"(there are {len(graft_idx)} grafted layers)")
        train_idx = [graft_idx[p] for p in train_pos]

    base_idx = []
    if train_base_layers:
        n_total = len(_layer_list(model))
        graft_set = set(graft_idx)
        for b in train_base_layers:
            b = int(b)
            if not 0 <= b < n_total:
                raise ValueError(
                    f"train_base_layers index {b} out of range 0..{n_total - 1}")
            if b in graft_set:
                raise ValueError(
                    f"layer {b} is a GRAFT, not a base layer -- select it with "
                    f"train_grafts (position {graft_idx.index(b)}), not "
                    f"train_base_layers")
            base_idx.append(b)
        if sorted(set(base_idx)) != sorted(base_idx):
            raise ValueError(f"duplicate train_base_layers: {base_idx}")
        train_idx = sorted(set(train_idx) | set(base_idx))
        print(f"[dus] WARNING: training BASE layers {sorted(base_idx)} -- the "
              f"frozen-base guarantee is DELIBERATELY BROKEN for this run, and "
              f"this policy is not comparable to a graft-only one", flush=True)

    frozen_idx = [i for i in graft_idx if i not in set(train_idx)]

    cfg = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=list(target_modules),
        layers_to_transform=list(train_idx), layers_pattern="layers",
    )
    model = get_peft_model(model, cfg)

    # get_peft_model froze everything that is not LoRA -- including our gates.
    # Re-enable them, UNLESS this is an ungated graft: gate_trainable=False means
    # the gate is a fixed constant (1.0 = a plainly stacked duplicate), and
    # unfreezing it here would silently turn the ungated arm back into a gated
    # one. The unit tests exercise graft() directly and would not have caught it;
    # the training log did -- "8 gates @ lr=0.01" on a run that asked for zero.
    layers = _layer_list(model)
    _train = set(train_idx)
    for i in graft_idx:
        # A graft outside the trainable subset stays frozen: its gate holds
        # whatever value the previous phase left it at, and it contributes to the
        # forward pass without being updated.
        _on = bool(gate_trainable) and i in _train
        gate = getattr(layers[i], GATE_ATTR, None)
        if gate is not None:
            gate.requires_grad_(_on)
        # The input-dependent gate FUNCTION needs the same treatment. Missing it
        # left W frozen at zero, so sigmoid(Wx+b) was pinned at gate_init for
        # every input -- an exact scalar gate wearing an input-dependent
        # costume, which trains and logs perfectly normally.
        fn = getattr(layers[i], GATE_FN_ATTR, None)
        if fn is not None:
            for _p in fn.parameters():
                _p.requires_grad_(_on)

    # Prove the LoRA really landed only on the graft. A silent miss here (wrong
    # layers_pattern, wrong module names) yields a model that trains NOTHING on
    # the graft -- plausible logs, no learning.
    hit = sorted({
        int(n.split("layers.")[1].split(".")[0])
        for n, _ in model.named_parameters()
        if "lora_" in n and "layers." in n
    })
    if hit != sorted(train_idx):
        raise RuntimeError(
            f"LoRA landed on layers {hit}, expected exactly the TRAINABLE graft "
            f"{sorted(train_idx)} (graft is {sorted(graft_idx)}, "
            f"frozen {sorted(frozen_idx)})"
        )
    n_lora = sum(p.numel() for n, p in model.named_parameters()
                 if p.requires_grad and "lora_" in n)
    n_gate = sum(p.numel() for n, p in model.named_parameters()
                 if p.requires_grad and GATE_ATTR in n)
    info = {
        "sources": list(sources), "graft_indices": list(graft_idx),
        # Which grafts this phase trained. Recorded so a later phase, or an eval,
        # can say WHICH layer a capability was installed into rather than infer
        # it -- the whole point of localising by construction.
        "train_grafts": list(train_pos), "train_indices": list(train_idx),
        "frozen_graft_indices": list(frozen_idx),
        # Recorded so no later reader can mistake this for a frozen-base run.
        "train_base_layers": sorted(base_idx),
        "base_frozen": not bool(base_idx),
        "gate_init": gate_init, "placement": placement, "lora_layers_hit": hit,
        # Recorded so load_dus_model rebuilds the SAME topology. Without it a
        # tied (recurrent-depth) policy silently reloads as an untied DUS one --
        # +680M duplicated weights holding tied-trained gates, which evaluates
        # cleanly and means nothing (quick task 260903-nb2).
        "tie_weights": bool(tie_weights), "gate_trainable": bool(gate_trainable),
        "gate_mode": gate_mode,
        "trainable_lora": n_lora, "trainable_gates": n_gate,
        "num_hidden_layers": model.config.num_hidden_layers,
    }
    print(f"[dus] graft at {graft_idx} | TRAINING {train_idx} "
          f"(frozen {frozen_idx}) | LoRA params {n_lora} | gates {n_gate} "
          f"| layers -> {info['num_hidden_layers']}")
    return model, info


def save_dus_state(model, out_dir: str, info: dict | None = None) -> str:
    """Persist the gates. `save_pretrained` writes LoRA ONLY, so without this the
    gates are silently lost and the reloaded model is the frozen base again."""
    import json
    import os

    os.makedirs(out_dir, exist_ok=True)
    gates, gate_fns = {}, {}
    for i, layer in enumerate(_layer_list(model)):
        gate = getattr(layer, GATE_ATTR, None)
        if gate is not None:
            gates[str(i)] = gate.detach().float().cpu()
        fn = getattr(layer, GATE_FN_ATTR, None)
        if fn is not None:
            gate_fns[str(i)] = {k: v.detach().float().cpu()
                                for k, v in fn.state_dict().items()}
    path = os.path.join(out_dir, DUS_STATE_FILE)
    torch.save({"gates": gates, "gate_fns": gate_fns, "info": info or {}}, path)
    if info:
        with open(os.path.join(out_dir, "dus_info.json"), "w") as fh:
            json.dump(info, fh, indent=2)
    return path


def load_dus_state(model, in_dir: str) -> list[float]:
    import os

    path = os.path.join(in_dir, DUS_STATE_FILE)
    blob = torch.load(path, map_location="cpu")
    layers = _layer_list(model)
    for k, v in blob["gates"].items():
        gate = getattr(layers[int(k)], GATE_ATTR, None)
        if gate is None:
            raise RuntimeError(f"no graft gate at layer {k} -- graft topology mismatch")
        with torch.no_grad():
            gate.copy_(v.to(gate.device, gate.dtype))
    for k, sd in (blob.get("gate_fns") or {}).items():
        fn = getattr(layers[int(k)], GATE_FN_ATTR, None)
        if fn is None:
            raise RuntimeError(
                f"saved an input-dependent gate at layer {k} but the rebuilt graft "
                "has none -- gate_mode mismatch between training and reload")
        fn.load_state_dict({kk: vv.to(fn.weight.device, fn.weight.dtype)
                            for kk, vv in sd.items()})
    return gate_values(model)


def load_dus_model(base_model: str, dus_dir: str, *, merge_adapter: str | None = None,
                   dtype=None, device_map: str = "cuda"):
    """Rebuild a trained DUS policy for evaluation.

    The graft is topology, not weights, so it must be re-applied at load time
    before the LoRA and the gates can be restored onto it. Reads `dus_info.json`
    for the graft sources, so an eval can never silently graft a different shape
    than the one that was trained.
    """
    import json
    import os

    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    with open(os.path.join(dus_dir, "dus_info.json")) as fh:
        info = json.load(fh)

    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=dtype or torch.bfloat16, device_map=device_map)
    if merge_adapter:
        model = PeftModel.from_pretrained(model, merge_adapter).merge_and_unload()

    # An input-dependent gate's bias is logit(gate_init), so it cannot be rebuilt
    # at 0.0; the saved state overwrites both anyway, but construction must be
    # legal. Scalar grafts keep the original 0.0.
    _mode = info.get("gate_mode", "scalar")
    _init = float(info.get("gate_init", 0.05)) if _mode == "input" else 0.0
    model, graft_idx = graft(model, info["sources"], gate_init=_init,
                             tie_weights=bool(info.get("tie_weights", False)),
                             gate_mode=_mode,
                             placement=info.get("placement", "after_source"))
    if graft_idx != info["graft_indices"]:
        raise RuntimeError(
            f"graft topology mismatch: rebuilt {graft_idx}, trained {info['graft_indices']}")

    model = PeftModel.from_pretrained(model, dus_dir)
    gates = load_dus_state(model, dus_dir)
    if all(g == 0.0 for g in gates):
        raise RuntimeError(
            "every restored gate is zero -- this model is EXACTLY the frozen "
            "adapter it started from, so any evaluation of it measures nothing")
    model.eval()
    print(f"[dus] loaded graft {graft_idx} gates={[round(g, 4) for g in gates]}")
    return model, info
