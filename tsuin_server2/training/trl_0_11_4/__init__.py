"""Vendored TRL v0.11.4 source (local package, never `pip install trl==0.11.4`).

See VENDORED_FROM.md (sibling file, one directory up) for the exact upstream
tag/commit and vendor date. Import the PPO value-head API from here:

    from trl_0_11_4.trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
    from trl_0_11_4.trl.core import LengthSampler

Rationale (STACK.md "Critical Finding First"): `trl==0.11.4` installed via
pip forces `transformers<4.46`, which conflicts with `HuggingFaceTB/SmolLM3-3B`
(`transformers>=4.53`). Vendoring the raw source bypasses trl's own
setup.py/pyproject version constraint since we import source directly, not
the installed package -- so the old-style `ppo_trainer.step()` API (the one
this project's PPO/RLPF reward shaping is built around) can run alongside a
modern `transformers` install used for everything else (SFT/DPO/inference).

Do NOT `pip install trl==0.11.4` anywhere in this project's requirements
files -- that would reintroduce the transformers<4.46 conflict this vendored
copy exists to avoid.
"""
