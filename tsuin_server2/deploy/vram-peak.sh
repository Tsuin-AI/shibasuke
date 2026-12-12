#!/usr/bin/env bash
# vram-peak.sh -- the PR-19 1 Hz nvidia-smi peak-VRAM sampler (260915-q42, closing d1r
# FINDING §6's honest limitation: "VRAM peak (PR-19) was also never actually monitored
# live ... no peak-VRAM number was ever recorded for either box").
#
# Ports jo2's own WORKING `_run_and_sample_peak` (run-jo2-stage1.sh L143-155) verbatim in
# mechanism -- background the child, poll nvidia-smi at 1 Hz, keep the running max, `wait`
# and return the child's own rc -- and hardens it:
#   - samples ONCE before entering the poll loop, so a child that exits almost immediately
#     (e.g. an --max-steps 2 negative-control smoke) still produces at least one sample.
#   - treats empty/non-numeric nvidia-smi output as a MISSING sample, never a comparison
#     error under `set -u`.
#   - records a NULL peak (never fails the wrapped run) when nvidia-smi is unavailable or
#     every single sample failed.
#
# The wrapped subprocess RELEASES its GPU memory on exit -- the peak MUST be sampled DURING
# the run; sampling once after the fact would only see the resident backend's own ~3.5GB.
#
# Sourced by both run-d1r.sh and run-q42-validate.sh from ONE shared on-box copy
# (`~/rlvr-scratch/deploy/vram-peak.sh`), so the sampler is never re-typed twice.
#
# Usage:
#   source vram-peak.sh
#   vram_peak_reset
#   vram_run_and_sample_peak python3 -u -m training.foo ...
#   rc=$?
#   vram_peak_write_json "${RESULTS_DIR}/vram-peak-${HOST}.json" smoke 21500
#
# Deliberately does NOT set its own `set -u`/`set -e` -- this file is SOURCED, and a
# library changing the CALLING shell's options as a side effect is a footgun. Every helper
# below is written to be safe when `set -u` is already active in the caller (both
# run-d1r.sh and run-q42-validate.sh set it) -- every variable expansion below uses a
# `${VAR:-}` default.

VRAM_PEAK_MIB="${VRAM_PEAK_MIB:-}"

vram_peak_reset() {
  VRAM_PEAK_MIB=""
}

_vram_sample_once() {
  # Prints ONE memory.used sample (MiB, a bare integer) to stdout, or nothing at all on any
  # failure (missing binary, malformed output, multi-line with no valid line) -- callers
  # must never treat empty output as an error, only as "no sample this tick".
  local raw m
  raw="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)" || true
  m="$(printf '%s\n' "${raw:-}" | grep -E '^[0-9]+$' | sort -n | tail -1)"
  [ -n "${m:-}" ] && printf '%s\n' "$m"
  return 0
}

_vram_update_peak() {
  local sample="${1:-}"
  [ -z "$sample" ] && return 0
  if [ -z "${VRAM_PEAK_MIB:-}" ] || [ "$sample" -gt "$VRAM_PEAK_MIB" ]; then
    VRAM_PEAK_MIB="$sample"
  fi
  return 0
}

vram_run_and_sample_peak() {
  # Runs "$@" in the background, polls nvidia-smi at 1 Hz while the child is alive (plus one
  # sample taken BEFORE the loop so a fast-exiting child is still measured), and returns the
  # child's own exit code UNCHANGED -- the sampler never fails or kills the run it measures.
  "$@" &
  local pid=$!
  _vram_update_peak "$(_vram_sample_once)"
  while kill -0 "$pid" 2>/dev/null; do
    _vram_update_peak "$(_vram_sample_once)"
    sleep 1
  done
  wait "$pid"
  return $?
}

vram_peak_write_json() {
  # vram_peak_write_json <path> <label> [budget_mib] -- writes {"label", "peak_mib" (or
  # null when nothing was ever sampled), "budget_mib"}.
  local path="${1:?vram_peak_write_json: path required}"
  local label="${2:?vram_peak_write_json: label required}"
  local budget="${3:-21500}"
  local peak_json
  if [ -n "${VRAM_PEAK_MIB:-}" ]; then peak_json="${VRAM_PEAK_MIB}"; else peak_json="null"; fi
  python3 -c '
import json, sys
label, peak, budget, path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
peak_val = None if peak == "null" else int(peak)
with open(path, "w") as f:
    json.dump({"label": label, "peak_mib": peak_val, "budget_mib": int(budget)}, f, indent=2)
' "$label" "$peak_json" "$budget" "$path"
}
