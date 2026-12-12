# MI300X / ROCm training port (test)

Testing whether the AI-Twin RLPF/GRPO training loop runs on an **AMD MI300X**
(DigitalOcean AMD GPU Droplet) instead of the AWS A10G boxes.

**Target image:** DigitalOcean's *"PyTorch 2.10.0 on AMD ROCm 7.2.4, Ubuntu
24.04"* GPU Droplet — torch is preinstalled and ROCm-matched, so `setup_rocm.sh`
reuses it (venv with `--system-site-packages`) and never reinstalls torch.
This removes the biggest first-boot risk (wheel/driver mismatch).

## Why it ports cleanly (one real change)

Auditing the training stack (`local_pipeline.py`, `dataset_builder.py`, the
vendored `trl_0_11_4`, the hand-rolled GRPO) found **exactly one** hard
NVIDIA dependency, and it's already behind an env flag:

- **bitsandbytes 4-bit (QLoRA)** — the pip wheel is CUDA-only. But every
  model-load site (`_load_base_model`, `_ppo_stage`, `_grpo_stage`,
  `_trl_rloo_stage`) calls `_bnb_4bit_config()`, which returns `None` when
  `TWIN_TRAIN_4BIT=false`, dropping onto a device-agnostic bf16
  `from_pretrained(...).to(device)` path. **Set `TWIN_TRAIN_4BIT=false`** and
  the whole pipeline is CUDA-kernel-free.
- 4-bit exists only to fit 3B onto a 23GB A10G. **MI300X has 192GB HBM3** — a
  3B model in bf16 is ~6GB, so quantization is unnecessary here anyway.

Everything else is already portable:
- `_resolve_device()` keys off `torch.cuda.is_available()` — ROCm's torch build
  reports `True` and uses `"cuda"` device strings, so it returns `"cuda"`
  unchanged. No edits.
- **No flash-attention** anywhere in the training path.
- transformers / trl / peft / accelerate / sentence-transformers are pure
  PyTorch; the vendored trl and GRPO have **no custom CUDA kernels**.
- `vllm` (in `requirements-training.txt`) is the gpt-oss-20b distillation
  *teacher* for Phase 2 — a CUDA recipe unrelated to the RLPF loop. Dropped.

## Optional: 4-bit QLoRA parity

AMD ships a real ROCm bitsandbytes backend
([rocm.docs.amd.com model-quantization](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/model-quantization.html)).
It builds from source for `gfx942` — **which is the MI300X/MI300A arch** — from
`github.com/ROCm/bitsandbytes` branch `rocm_enabled_multi_backend`, providing
`Linear4bit`/`Linear8bitLt`. `setup_rocm.sh` builds it when run with
`TWIN_TRAIN_4BIT=true`, so exact QLoRA parity with the A10G runs is one flag
away. Not needed for the first "does it run" test — bf16 is simpler and greener.

## Run it

On the droplet, from `tsuin_server2/`:

```bash
# 1. Provision. On the ROCm 7.2.4 image torch is preinstalled -> just:
bash training/rocm/setup_rocm.sh
# (If torch is NOT preinstalled: FORCE_TORCH=1 ROCM_WHL=rocm7.0 bash .../setup_rocm.sh)
source .venv-rocm/bin/activate

# 2. Fast smoke: one GRPO stage, dump KL + reward (compare to KL-PROBE.md)
MODE=probe CORPUS=/path/to/persona_rlpf.jsonl ADAPTER=/path/to/travel-adapter \
  bash training/rocm/run_rlpf_rocm.sh

# 3. Full loop: SFT -> DPO -> GRPO, out a trained adapter
CORPUS=/path/to/rlpf_rows.jsonl DEV_ID=rocm-mi300x-test \
  bash training/rocm/run_rlpf_rocm.sh
```

**Use the same corpus as the A10G run** so the KL/reward numbers are directly
comparable to `travel/ptx_results/KL-PROBE.md` (persona @3e-6 → KL 2nd-half mean
~9.2, max ~31). If the MI300X bf16 run lands in that envelope, the port is green.

## Success bar (this test)

Full SFT→DPO→GRPO completes, emits a trained adapter, and:
- KL stays bounded (no negative-KL pathology), in the A10G envelope;
- GRPO reward converges (doesn't collapse) — skill intact;
- ideally within noise of the A10G bf16 baseline.

## Known unknowns (environmental, not code)

- **ROCm-wheel/driver match** — sidestepped on the ROCm 7.2.4 image (torch
  preinstalled). Only relevant if you `FORCE_TORCH=1` on an image without torch,
  in which case `ROCM_WHL` must match the droplet's ROCm. The setup script's
  sanity check catches a mismatch (`torch.cuda.is_available()==False`) before any
  training.
- **pip not clobbering torch** — the venv inherits the preinstalled torch via
  `--system-site-packages`; the reqs file omits torch so `pip install -r` treats
  it as already-satisfied. If a dep ever forces a torch reinstall, that's the
  thing to catch (verify `torch.version.hip` is still non-None after setup).
- **bf16 numerical drift** MI300X vs 4-bit A10G — expected small; the probe
  quantifies it against `KL-PROBE.md`.
