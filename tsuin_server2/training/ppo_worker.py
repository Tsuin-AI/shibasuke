"""Standalone PPO (RLPF) worker — runs ONLY the PPO stage in a fresh process.

SFT+DPO leave ~18GB of GPU memory that cannot be reclaimed in-process
(accelerate/optimizer references + allocator fragmentation), yet PPO itself
needs only ~3GB. Running PPO in its own process gives it a clean CUDA context,
which is what lets it complete on a single 24GB GPU. Invoked by
local_pipeline._spawn_ppo_subprocess:

    python -m training.ppo_worker --config-file <json> --result-file <json>

The config carries {dpo_save_path, output_dir, version, rows}; the result is
_ppo_stage's {stage, adapter_path, ppo_metrics}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Same sys.path idiom as local_pipeline: put training/ first so the bare
# `from local_pipeline import ...` (and its vendored trl_0_11_4 imports) resolve.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from local_pipeline import _grpo_stage, _ppo_stage, _trl_rloo_stage  # noqa: E402  (must follow the sys.path setup above)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args(argv)

    with open(args.config_file, encoding="utf-8") as f:
        cfg = json.load(f)

    # TWIN_RL_ALGO selects which RLPF algorithm ROUTE this child process runs.
    # Default is "grpo" (a critic-free group method), not "ppo": found live
    # TWICE that a stale "ppo" default is a footgun --
    #   - quick-260721-r3c: PPO's critic value head OOMs co-resident on a
    #     16GB T4 (~14.4GB); that was patched by exporting
    #     TWIN_RL_ALGO=grpo in deploy/run-full-loop-single.sh, which fixed
    #     ONE call site and left this default latent for every other one.
    #   - This session: a Phase 6 Path B dispatch came through this module
    #     directly (bypassing the deploy script), silently ran the vendored
    #     trl_0_11_4 critic-based PPO trainer, and emitted repeated NEGATIVE
    #     KL (down to -9.39) -- the exact instability the group methods
    #     (grpo/rloo/rloo_norm/grpo_loo) were adopted to avoid, since they
    #     yield stable bounded positive KL.
    # The critic-based path is NOT removed -- it stays reachable by setting
    # TWIN_RL_ALGO=ppo explicitly (also the `else` fallthrough below for any
    # unrecognized value).
    # This default MUST stay in lockstep with the advantage-estimator default
    # inside local_pipeline._grpo_stage; tests/test_rl_algo_default.py pins
    # the two together and fails loudly if either is edited alone.
    # The flag is read from the ambient process env, which
    # _spawn_ppo_subprocess already forwards via env={**os.environ}.
    algo = os.environ.get("TWIN_RL_ALGO", "grpo").strip().lower()
    # grpo / rloo / rloo_norm / grpo_loo are all critic-free group methods sharing
    # _grpo_stage; the stage reads TWIN_RL_ALGO itself to pick the advantage
    # estimator (grpo_loo is an alias for rloo_norm). trl_rloo is a CROSS-CHECK
    # path that drives TRL 0.11.4's actual RLOOTrainer (not our hand-rolled loop).
    if algo == "trl_rloo":
        result = _trl_rloo_stage(cfg["dpo_save_path"], cfg["output_dir"], int(cfg["version"]), cfg["rows"])
    elif algo in ("grpo", "rloo", "rloo_norm", "grpo_loo"):
        result = _grpo_stage(cfg["dpo_save_path"], cfg["output_dir"], int(cfg["version"]), cfg["rows"],
                             cfg.get("style_adapter_path"))
    else:
        result = _ppo_stage(cfg["dpo_save_path"], cfg["output_dir"], int(cfg["version"]), cfg["rows"])

    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
