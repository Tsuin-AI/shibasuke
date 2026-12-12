"""Standalone multi-turn pre-stage worker (quick 261119-0wt).

Runs ONLY `_multiturn_sft_stage` in a fresh process so its GPU memory is fully
released on exit, before the standard SFT child starts. Invoked by
local_pipeline._spawn_multiturn_subprocess:

    python -m training.multiturn_worker --config-file <json> --result-file <json>

The config carries {dev_id, output_dir, version, adapter_out, session_filter,
warm_start_path}; the result is _multiturn_sft_stage's result dict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Same sys.path idiom as sft_dpo_worker.py: put training/ first so the bare
# `from local_pipeline import ...` resolves.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from local_pipeline import _multiturn_sft_stage  # noqa: E402  (must follow the sys.path setup above)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args(argv)

    with open(args.config_file, encoding="utf-8") as f:
        cfg = json.load(f)

    result = _multiturn_sft_stage(
        cfg["dev_id"], cfg["output_dir"], int(cfg["version"]),
        adapter_out=cfg.get("adapter_out"),
        session_filter=cfg.get("session_filter"),
        warm_start_path=cfg.get("warm_start_path"),
    )

    with open(args.result_file, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
