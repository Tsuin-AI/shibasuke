# THE tool-call GRPO experiment environment. Source this; never retype it.
#
# Written after every one of 16 runs on 2026-09-04/05 silently used DEFAULTS
# for all of it, because each runner script was copied from my previous runner
# instead of from the validated launcher (run-jgb-arms.sh). The consequences
# were invisible in the logs and produced plausible-looking numbers:
#
#   TWIN_BASE_MODEL unset -> LoRA TRAINED on stock HuggingFaceTB/SmolLM3-3B and
#     then EVALUATED on top of base-d45-sft. Different base at train and serve
#     time, so the deltas are meaningless in the eval context. This alone drove
#     every run to ~5-13 strict, near the frozen base's 5/24.
#   TWIN_GRPO_INHERIT_SAMPLING unset -> rollouts fall back to top_p=1.0/top_k=0,
#     the degeneracy root-caused in 260902-jxh. Dead steps 39/60 vs 14/60.
#   TWIN_PPO_GEN_MAX_LENGTH unset -> shorter generations; peak VRAM 6.4GB vs
#     18.5GB. That 3x gap sat in the metrics for hours before I read it.
#
# If an arm needs to differ from its control, change ONE line here in a copy and
# say so in the run log -- do not re-specify the environment inline.
# PRECISION IS A DEPLOYMENT CONSTRAINT, NOT A TUNING KNOB -- and the default
# here is deliberately the DEPLOYMENT one.
#
#   The target includes a T4 (15.36GB). Measured peaks at gen_len=1024:
#       bf16   18.5 GB  -> does NOT fit a T4 at all; L4-only
#       4-bit   6.4 GB  -> fits, with room for the ~3.5GB serving backend
#   So 4-bit is the mode the twin actually trains and runs in.
#
# CONSEQUENCE FOR EVERY HISTORICAL NUMBER: the lr curve (1e-5 / 3e-5 / 1e-4),
# the "3e-5 is the operating point" choice, and the 19.8 +-1.50 control were ALL
# measured in bf16 on an L4. They do not transfer to the T4 operating point, and
# there is currently NO 4-bit baseline. Establish one before reading any 4-bit
# arm against them.
#
# Set explicitly either way -- never leave it to the default -- and say which in
# the run log, because 4-bit changes the base model's FUNCTION: rollouts, the KL
# reference and the reward are all computed on a different model. A 4-bit run is
# not a bf16 run at a shifted lr; re-tuning lr will not bridge them.
export TWIN_TRAIN_4BIT=${TWIN_TRAIN_4BIT:-true}
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TWIN_BASE_MODEL=/home/user/out/d45/base-d45-sft
export TWIN_GRPO_BETA=0.04
export TWIN_GRPO_GROUP_SIZE=6
export TWIN_GRPO_INHERIT_SAMPLING=1
export TWIN_LORA_LAYERS=0-35
export TWIN_LORA_RANK=4
export TWIN_PPO_GEN_MAX_LENGTH=1024
export TWIN_GRPO_MAX_STEPS=60
