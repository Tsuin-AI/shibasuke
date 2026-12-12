#!/usr/bin/env bash
# setup_rocm.sh -- provision a DigitalOcean MI300X GPU Droplet to run the
# AI-Twin RLPF/GRPO training stack on AMD ROCm.
#
# The training code needs NO source changes to run on MI300X: _resolve_device()
# keys off torch.cuda.is_available() (ROCm torch reports True and uses "cuda"
# device strings), and every model-load site already has a bf16 fallback behind
# TWIN_TRAIN_4BIT. This script just builds the environment and proves the GPU is
# visible to torch.
#
# Tested against the DigitalOcean "PyTorch 2.10.0 on AMD ROCm 7.2.4, Ubuntu
# 24.04" GPU Droplet image, which ships torch PREINSTALLED and ROCm-matched.
# This script REUSES that torch by default (a venv with --system-site-packages)
# and only layers the training deps on top -- reinstalling torch from a wheel
# channel would risk downgrading off the image's matched 7.2.4 build.
#
# Usage (on the droplet, from the repo root's tsuin_server2/):
#   bash training/rocm/setup_rocm.sh                       # reuse preinstalled torch
#   TWIN_TRAIN_4BIT=true bash training/rocm/setup_rocm.sh  # also build ROCm bnb
#   FORCE_TORCH=1 ROCM_WHL=rocm7.0 bash training/rocm/setup_rocm.sh  # torch NOT preinstalled
#
# Env:
#   FORCE_TORCH     "1" to pip-install torch from ROCM_WHL (ONLY when the image
#                   has no working torch). Default: reuse preinstalled torch.
#   ROCM_WHL        torch ROCm wheel channel, used only with FORCE_TORCH=1.
#                   Match the droplet's ROCm (`cat /opt/rocm/.info/version`).
#                   For the ROCm 7.2.4 image use rocm7.0; older images rocm6.x.
#   TWIN_TRAIN_4BIT if "true", also build bitsandbytes from source for gfx942
#                   (MI300X) so QLoRA parity with the A10G runs is possible.
#                   Default path is bf16 -- bnb NOT built, not needed.
#   VENV            virtualenv dir (default .venv-rocm)
set -euo pipefail

ROCM_WHL="${ROCM_WHL:-rocm7.0}"
FORCE_TORCH="${FORCE_TORCH:-0}"
VENV="${VENV:-.venv-rocm}"
WANT_4BIT="${TWIN_TRAIN_4BIT:-false}"
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../training/rocm
TRAIN_DIR="$(dirname "$HERE")"                 # .../training

echo "==> ROCm environment probe"
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo | grep -iE "Name:|gfx|Marketing" | head -20 || true
else
  echo "    (rocminfo not found -- is this a ROCm droplet? continuing anyway)"
fi
[ -r /opt/rocm/.info/version ] && echo "    /opt/rocm version: $(cat /opt/rocm/.info/version)"

# Reuse the image's preinstalled ROCm torch by inheriting system site-packages,
# unless FORCE_TORCH=1 (then a clean venv + wheel install).
echo "==> Python venv: ${VENV}"
if [ "${FORCE_TORCH}" = "1" ]; then
  python3 -m venv "${VENV}"
else
  python3 -m venv --system-site-packages "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install -U pip wheel

if [ "${FORCE_TORCH}" = "1" ]; then
  echo "==> FORCE_TORCH=1: installing ROCm torch (${ROCM_WHL} channel)"
  pip install --index-url "https://download.pytorch.org/whl/${ROCM_WHL}" torch
else
  echo "==> Reusing preinstalled torch: $(python -c 'import torch;print(torch.__version__, "hip", torch.version.hip)' 2>/dev/null || echo 'NOT FOUND -- rerun with FORCE_TORCH=1')"
fi

echo "==> Installing training requirements (torch/bitsandbytes/vllm excluded)"
pip install -r "${TRAIN_DIR}/requirements-training-rocm.txt"

if [ "${WANT_4BIT}" = "true" ]; then
  echo "==> Building bitsandbytes from source for ROCm / gfx942 (MI300X)"
  echo "    (per rocm.docs.amd.com model-quantization guide; needed only for 4-bit QLoRA)"
  BNB_DIR="${BNB_DIR:-/tmp/rocm-bitsandbytes}"
  rm -rf "${BNB_DIR}"
  git clone --recurse https://github.com/ROCm/bitsandbytes.git "${BNB_DIR}"
  pushd "${BNB_DIR}" >/dev/null
  git checkout rocm_enabled_multi_backend
  pip install -r requirements-dev.txt
  cmake -DBNB_ROCM_ARCH="gfx942" -DCOMPUTE_BACKEND=hip -S .
  make -j"$(nproc)"
  python setup.py install
  popd >/dev/null
else
  echo "==> Skipping bitsandbytes build (bf16 path -- run with TWIN_TRAIN_4BIT=false)"
fi

echo "==> Sanity check: is the MI300X visible to torch?"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("hip:", getattr(torch.version, "hip", None))          # non-None on ROCm builds
print("cuda.is_available():", torch.cuda.is_available())     # True on a working ROCm GPU
if torch.cuda.is_available():
    print("device 0:", torch.cuda.get_device_name(0))        # expect "AMD Instinct MI300X"
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    y = (x @ x).sum().item()
    print("bf16 matmul OK, checksum:", y)
else:
    raise SystemExit("FAIL: no GPU visible to torch -- check ROCm wheel vs driver version")
PY

echo "==> Done. Activate with:  source ${VENV}/bin/activate"
echo "    Then run the loop:    bash training/rocm/run_rlpf_rocm.sh"
