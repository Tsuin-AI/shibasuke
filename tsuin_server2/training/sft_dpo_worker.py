"""Standalone SFT+DPO worker — runs ONLY the SFT+DPO stages in a fresh process.

SFT+DPO leave ~10GB of GPU memory that cannot be reclaimed in-process
(accelerate/optimizer references + allocator fragmentation). Running SFT+DPO
in their own process and letting that process fully EXIT is the only reliable
way to release that memory before the RL (PPO/GRPO) subprocess starts, which
is what lets the RL stage get a clean full GPU. Invoked by
local_pipeline._spawn_sft_dpo_subprocess:

    python -m training.sft_dpo_worker --config-file <json> --result-file <json>

The config carries {dev_id, output_dir, version, train_rows, heldout_rows};
the result is _sft_dpo_stage's {stage, dpo_save_path, sft_loss, dpo_loss,
heldout_n}.

Unlike ppo_worker.py, this worker has exactly one code path — there is no
algorithm choice for SFT+DPO, so it does NOT read any RL-algorithm-selection
env var or perform any env-based routing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Same sys.path idiom as ppo_worker.py: put training/ first so the bare
# `from local_pipeline import ...` (and its vendored trl_0_11_4 imports) resolve.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from local_pipeline import _sft_dpo_stage  # noqa: E402  (must follow the sys.path setup above)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args(argv)

    with open(args.config_file, encoding="utf-8") as f:
        cfg = json.load(f)

    result = _sft_dpo_stage(
        cfg["dev_id"], cfg["output_dir"], int(cfg["version"]), cfg["train_rows"],
        cfg["heldout_rows"], cfg.get("style_rows", []), cfg.get("warm_start_path"),
        cfg.get("style_adapter_path"), cfg.get("style_adapter_save_dir"),
    )

    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
