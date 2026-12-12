# MI300X / ROCm port — live test results

Ran the AI-Twin RLPF stack on an **AMD Instinct MI300X** (DigitalOcean GPU
Droplet, "PyTorch 2.10.0 on ROCm 7.2.4" image) to test whether training can
shift off the AWS A10G boxes. **Verdict: yes — it runs, unchanged, on the bf16
path.**

## Environment

- Host: DO GPU Droplet, ROCm 7.2.4, Ubuntu 24.04. Torch runs inside the image's
  Docker container `rocm` (venv `/opt/venv`, Python 3.12).
- `torch 2.10.0+rocm7.2.4`, `torch.version.hip = 7.2.53211`,
  `torch.cuda.is_available() = True`, device = **AMD Instinct MI300X VF**
  (a virtualized MI300X partition; fully visible to torch).
- Our deps installed on top of the preinstalled ROCm torch (torch NOT
  reinstalled): transformers 4.55.4, peft 0.17.1, trl 0.22.2, sentence-transformers.

## The port: one flag, zero source changes

- `_resolve_device()` → `"cuda"` (ROCm torch reports `is_available()=True`).
- `_bnb_4bit_config()` → `None` under `TWIN_TRAIN_4BIT=false`, so every model
  load takes the device-agnostic bf16 path. No bitsandbytes needed.
- SmolLM3-3B loaded in bf16 in 24s, `dtype=bfloat16`, `device=cuda:0`, coherent
  generation, **6.34 GB VRAM** (trivial on 192 GB — 4-bit is pointless here).
- Only real fix-ups were deployment, not code: rsync `training/`+`storage/`+
  `capture/` into the container, and a `/opt/tsuin -> /workspace` symlink for
  `grpo_metrics_probe.py`'s hardcoded path.

## GRPO probe — MI300X (bf16) vs A10G (4-bit)

Same config both sides: persona corpus (16 rows), LR 3e-6, 80 steps, G=2,
β=0.04, starting from the travel adapter. A10G column from `KL-PROBE.md`.

| Metric | A10G (4-bit NF4) | **MI300X (bf16)** |
|--------|------------------|-------------------|
| stage / steps | grpo / 80 | **grpo / 80** |
| reward (2nd-half) | 0.244 | **0.232** (within noise) |
| KL 2nd-half mean | 9.2 | **3.95** |
| KL max | ~31 | **16.25** |
| neg-KL | ~0% | 2/80 (−0.83, −0.36; trivial) |

Reward lands in the same envelope; **KL is lower and better-bounded on bf16** —
4-bit NF4 quantization noise inflated the A10G KL, so full-precision weights on
MI300X drift *less* from the reference at equal reward. A plus for a
voice-preserving twin. Data: `mi300x_probe.jsonl`.

## QLoRA (4-bit NF4) on MI300X — three-way, precision held to blame

Source-built AMD `bitsandbytes` (`ROCm/bitsandbytes` @ `rocm_enabled_multi_backend`,
`-DBNB_ROCM_ARCH=gfx942`, HIP/Clang 22) → `bitsandbytes 0.43.3.dev`. Compiles in
~40s; NF4 load + generate works. Same probe config as above but
`TWIN_TRAIN_4BIT=true`. Data: `mi300x_qlora_probe.jsonl`.

| Metric | A10G 4-bit | MI300X **bf16** | MI300X **4-bit (QLoRA)** | T4 4-bit |
|--------|-----------|-----------------|--------------------------|----------|
| stage / steps | grpo / 80 | grpo / 80 | grpo / 80 | grpo / 80 |
| reward 2nd-half | 0.244 | 0.232 | 0.247 | 0.259 |
| KL 2nd-half mean | 9.2 | **3.95** | **11.40** | **19.6** |
| KL max | ~31 | 16.25 | 27.38 | 38.4 |
| VRAM (3B load) | ~21.7 (big ctx) | 6.34 GB | **2.56 GB** | ~4.3 GB |

Precision, not hardware, drives the KL: every 4-bit arm sits well above the one
bf16 arm (3.95), and among 4-bit the value grows A10G 9.2 → MI300X 11.4 → T4 19.6
(single-seed, so read the ordering loosely — the *bf16-vs-4-bit* gap is the robust
signal). Reward converges the same everywhere (~0.24–0.26).

**This isolates precision as the cause of the KL gap.** Holding the GPU constant
(MI300X) and toggling *only* precision: bf16 KL 3.95 → 4-bit KL 11.40 (~3×). So
the low bf16 KL is not a hardware fluke — 4-bit NF4 quantization inflates the
measured reference drift on *either* GPU (A10G 4-bit 9.2 ≈ MI300X 4-bit 11.4).
Reward is identical across all three (~0.25); precision doesn't touch convergence.

**On a 192 GB MI300X, QLoRA is strictly worse than bf16.** It saves memory that
isn't scarce (2.56 vs 6.34 GB — both trivial), drifts ~3× more from the
reference, *and* runs ~40% slower (dequant overhead with no memory pressure to
amortize it). QLoRA earns its keep only on a memory-constrained card (the 23 GB
A10G); on MI300X, **bf16 is the correct default**.

## Full RLPF loop — SFT → DPO → GRPO (the success bar)

`local_pipeline.run` on the 16-row persona corpus, bf16, GRPO (80 steps, LR
3e-6). End-to-end, ~500s wall clock. Data: `mi300x_fullloop.json`.

- **SFT** loss 1.02, **DPO** loss 0.70 — both healthy.
- **GRPO** reward stable (1st-half 0.209 → 2nd-half 0.211, no collapse). Because
  DPO already aligned the voice, GRPO refines rather than chases: **KL near-zero
  and tightly bounded** (2nd-half mean −0.03, |max| 0.63).
- **Reward-validation gate passed**: `identity_near_1 = 1.0`,
  `twin_vs_truth_lower_than_truth_vs_truth = 1.0`.
- **Trained adapter written**: `v1/adapter_config.json` +
  `adapter_model.safetensors` (30 MB). The loop closes.

## Throughput — full loop, MI300X vs A10G (~2.6× faster)

Same corpus (16-row persona), same 80 GRPO steps / G=2 / β=0.04 / LR 3e-6, full
SFT→DPO→GRPO, timed end-to-end. A10G run on the live box (3.134.57.47, code at
`/opt/tsuin`, `venv-backend`, ~3.7GB serving co-resident, peak ~7.8GB — demo
undisturbed). Data: `throughput.jsonl`.

| Platform (operating point) | full-loop wall-clock | vs A10G | vs T4 |
|----------------------------|----------------------|---------|-------|
| **T4 — 4-bit** (g4dn.xlarge, 16GB) | **1781s** | 0.78× | 1.0× |
| **A10G — 4-bit** (23GB, its only option) | **1382s** | 1.0× | 1.29× |
| **MI300X — bf16** (its default) | **532s** | **2.60×** | **3.35×** |
| MI300X — 4-bit (same-precision control) | 520s | 2.66× | 3.42× |

- **MI300X runs the full RLPF loop ~2.6× faster than A10G, ~3.4× faster than T4** —
  2.60× vs A10G at each's operating point (MI300X bf16 vs A10G 4-bit), 2.66× at
  matched precision (both 4-bit, pure hardware). The A10G is ~1.3× the T4.
- **T4 (g4dn.xlarge) also runs the full loop correctly** (grpo/80,
  reward-validation passed, adapter written), VRAM peak ~4.3GB — but it needed a
  `use_reentrant=True` gradient-checkpointing workaround for a torch-2.7+cu128
  recompute-metadata bug that killed the SFT stage under the default
  `use_reentrant=False` (compute profile unchanged; the DLAMI's torch, not the
  T4 itself). Its probe: reward 0.259, KL 2nd-half 19.6 (4-bit inflates KL most
  here — see below).
- On MI300X, bf16 ≈ 4-bit wall-clock (532 vs 520s) — the 4-bit dequant penalty
  seen in the GRPO *probe* (~40%) washes out once the compute-bound SFT+DPO
  stages dominate the full loop. No speed reason to run QLoRA on MI300X.
- All three runs reached `stage=grpo`, 80 steps, reward-validation passed, valid
  adapter written — equal work, so the wall-clock is comparable.

## Verdict

The full RLPF loop runs on MI300X with `TWIN_TRAIN_4BIT=false` and no code
changes — reward converges, KL stays bounded (lower than 4-bit), skill/voice
intact, a valid adapter comes out, **~2.6× faster than the A10G**. Training can
shift to MI300X; run bf16 (faster-or-equal, lower drift, 192GB makes 4-bit
pointless). Cost-efficiency depends on the A10G-vs-MI300X hourly rates, but the
wall-clock win is unambiguous.

**Deferred:** multi-seed spread; larger-corpus / longer-context runs where the
192GB headroom (bigger batch/group) could widen the MI300X lead beyond 2.6×.
