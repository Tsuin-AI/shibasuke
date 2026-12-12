#!/usr/bin/env bash
# run_rlpf_rocm.sh -- run the AI-Twin RLPF loop on MI300X (ROCm) and confirm a
# trained adapter comes out with intact skill + converged/improved reward.
#
# The ONLY behavioural difference from the A10G runs is TWIN_TRAIN_4BIT=false
# (bf16 instead of 4-bit QLoRA -- see setup_rocm.sh). Everything else -- GRPO,
# LR default (3e-6), beta (0.04), the KL reference, the reward model -- is
# identical, so metrics are directly comparable to KL-PROBE.md / the A10G runs.
#
# Run from tsuin_server2/ with the ROCm venv active:
#   source .venv-rocm/bin/activate
#   CORPUS=/path/to/rlpf_rows.jsonl bash training/rocm/run_rlpf_rocm.sh
#   MODE=probe CORPUS=... ADAPTER=... bash training/rocm/run_rlpf_rocm.sh   # fast KL/reward smoke
#
# Env:
#   MODE      "full" (default) = SFT->DPO->GRPO via local_pipeline.run
#             "probe"          = one GRPO stage via grpo_metrics_probe.py (fast
#                                KL+reward smoke; needs CORPUS + ADAPTER)
#   CORPUS    path to RLPF rows (json array or jsonl; each row = 4-message ChatML
#             + a feedback.free_text). REQUIRED. Use the SAME corpus as the A10G
#             run for an apples-to-apples comparison.
#   DEV_ID    developer id for the full loop (default rocm-mi300x-test)
#   OUT_DIR   adapter output dir (default /tmp/rocm_rlpf_out)
#   ADAPTER   (probe mode) starting adapter dir to GRPO from
#   Plus any TWIN_* knob (TWIN_GRPO_MAX_STEPS, TWIN_GRPO_GROUP_SIZE,
#   TWIN_GRPO_LEARNING_RATE, ...). TWIN_RL_ALGO/TWIN_TRAIN_4BIT are forced below.
set -euo pipefail

MODE="${MODE:-full}"
: "${CORPUS:?set CORPUS to the RLPF rows file (json/jsonl)}"
DEV_ID="${DEV_ID:-rocm-mi300x-test}"
OUT_DIR="${OUT_DIR:-/tmp/rocm_rlpf_out}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DIR="$(dirname "$HERE")"                 # .../training
SERVER_DIR="$(dirname "$TRAIN_DIR")"           # .../tsuin_server2

# --- the port: bf16 (no CUDA-only bitsandbytes), GRPO algo -------------------
export TWIN_TRAIN_4BIT=false
export TWIN_RL_ALGO=grpo
export PYTHONPATH="${TRAIN_DIR}:${SERVER_DIR}:${PYTHONPATH:-}"
cd "${SERVER_DIR}"

echo "==> device that torch will train on:"
python - <<'PY'
import torch
print("   ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no GPU!)")
print("    hip:", getattr(torch.version, "hip", None), "4bit:", __import__("os").environ.get("TWIN_TRAIN_4BIT"))
PY

if [ "${MODE}" = "probe" ]; then
  : "${ADAPTER:?probe mode needs ADAPTER (starting adapter dir)}"
  echo "==> PROBE: one GRPO stage (KL + reward series)"
  CORPUS="${CORPUS}" ADAPTER="${ADAPTER}" python "${TRAIN_DIR}/grpo_metrics_probe.py" "${SEED:-0}"
  echo "==> wrote /tmp/grpo_probe_results.jsonl"
  exit 0
fi

echo "==> FULL RLPF loop: SFT -> DPO -> GRPO  (dev=${DEV_ID}, out=${OUT_DIR})"
mkdir -p "${OUT_DIR}"
CFG="${OUT_DIR}/config.json"
RES="${OUT_DIR}/result.json"

# Build the local_pipeline config {version, rows, output_dir} from CORPUS.
CORPUS="${CORPUS}" OUT_DIR="${OUT_DIR}" CFG="${CFG}" python - <<'PY'
import json, os
corpus, out_dir, cfg = os.environ["CORPUS"], os.environ["OUT_DIR"], os.environ["CFG"]
txt = open(corpus).read()
try:
    rows = json.loads(txt); rows = rows if isinstance(rows, list) else [rows]
except json.JSONDecodeError:
    rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
# keep only well-formed RLPF rows (4-message ChatML), mirroring the probe filter
rows = [r for r in rows if r.get("messages") and len(r["messages"]) >= 4]
assert rows, f"no well-formed RLPF rows in {corpus}"
json.dump({"version": 1, "rows": rows, "output_dir": out_dir}, open(cfg, "w"))
print(f"    {len(rows)} rows -> {cfg}")
PY

python -m training.local_pipeline --dev-id "${DEV_ID}" --config-file "${CFG}" --result-file "${RES}"

echo "==> RESULT (${RES}):"
RES="${RES}" python - <<'PY'
import json, os
r = json.load(open(os.environ["RES"]))
m = r.get("metrics", {})
print("    stage:", r.get("stage"), "adapter:", r.get("adapter_path"))
print("    sft_loss:", m.get("sft_loss"), "dpo_loss:", m.get("dpo_loss"))
print("    grpo mean_reward:", m.get("mean_reward"), "steps_run:", m.get("steps_run"))
ks = m.get("kl_series") or []
if ks:
    half = ks[len(ks)//2:]
    print("    KL 2nd-half mean:", round(sum(half)/len(half), 2), "max:", round(max(ks), 2))
    print("    (compare to KL-PROBE.md A10G: persona 3e-6 -> ~9.2 mean, ~31 max)")
PY
echo "==> done. Adapter at: $(RES="${RES}" python -c "import json,os;print(json.load(open(os.environ['RES']))['adapter_path'])")"
