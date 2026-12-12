# Vendored: trl_0_11_4

## Provenance

- **Upstream project:** [huggingface/trl](https://github.com/huggingface/trl)
- **Upstream tag:** `v0.11.4`
- **Upstream tag object SHA (annotated tag):** `714cd42f67cb2c8bef91546dbb2258e326c03c89`
- **Upstream commit SHA (the tag points to):** `1f8ba929fbb6962249386f7dce20155da8a26cda`
- **Tag date (upstream, per GitHub API):** 2024-10-15
- **Vendor date (this repo):** 2026-07-11
- **Source method:** `pip download trl==0.11.4 --no-deps` (PyPI `trl-0.11.4-py3-none-any.whl`, verified as the official `huggingface/trl` package on PyPI), then unpacked the wheel and copied `trl/` verbatim into `tsuin_server2/training/trl_0_11_4/trl/`. This is the recommended equivalent to a `git archive` of the tag for a pure-Python package with no compiled extensions -- the wheel *is* the tag's source tree at that version, and PyPI's `trl==0.11.4` metadata build backend (`Home-page: https://github.com/huggingface/trl`) matches the upstream commit above.
- **Why vendored, not `pip install`ed:** `trl==0.11.4` (via pip) forces `transformers<4.46`, which conflicts with `HuggingFaceTB/SmolLM3-3B`'s `transformers>=4.53` requirement (see `.planning/research/STACK.md` "Critical Finding First"). Importing the raw source under a local package name bypasses `trl`'s own `pyproject.toml`/`setup.py` version constraint, since we never invoke its installer. **`requirements-training.txt` intentionally contains no `trl==0.11.4` pip line.**

## What changed from upstream (vendoring fix, not a feature change)

`trl_0_11_4/trl/trainer/ppo_config.py` originally contained:

```python
from trl.trainer.utils import exact_div
```

This is an **absolute self-import** -- upstream, `trl.trainer.utils` resolves
to the package's own sibling module because the installed package is
literally named `trl`. Once vendored under the local package name
`trl_0_11_4.trl`, that absolute import instead resolves against whatever
package is *actually* named `trl` on `sys.path` -- i.e. the modern pip `trl`
this project also installs for SFT/DPO (`requirements-training.txt`). Modern
`trl` (tested at 1.8.0) no longer exposes `exact_div` in `trl.trainer.utils`
(the old-style PPO trainer internals were removed/relocated as part of the
v1.0 PPOTrainer rewrite -- see STACK.md), so the absolute import raised
`ModuleNotFoundError`/`ImportError` at vendor-import time, before any model
ever loaded.

**Fix applied (one line, mechanical):**

```python
from .utils import exact_div
```

This is a relative import pointing at the vendored copy's own
`trl_0_11_4/trl/trainer/utils.py` (unmodified, upstream content), matching
what every other internal reference in this file already does (`from
..core import flatten_dict`). No other vendored file required a change --
the rest of the package's internal imports are already relative or resolve
lazily via `trl/import_utils.py`'s `_LazyModule`, which only imports a
submodule when one of its exported names is actually accessed (so
`trl/commands/scripts/*.py`'s many `from trl import ...` CLI-example
scripts, which are never imported by this project's `PPOTrainer` /
`PPOConfig` / `AutoModelForCausalLMWithValueHead` / `core.LengthSampler`
import path, were left untouched).

No other upstream code was modified. This vendored copy is the upstream
v0.11.4 source with exactly one self-import corrected for its new package
location.

## Runtime compatibility (TRN-05, RESEARCH Pitfall 2 / Open Question 4)

**Result: PASS.**

The vendored `trl_0_11_4.trl.AutoModelForCausalLMWithValueHead` loads a
causal LM and runs `.forward()` and `.generate()` cleanly against:

- `transformers==4.57.6` (the version already pinned/installed in
  `tsuin_server2/.venv310` for the Phase 1/2 twin stack -- see below for why
  this differs from the nominal `<4.56` upper bound in
  `requirements-training.txt`)
- `torch==2.8.0`, `peft==0.17.1`, `accelerate==1.10.1` (already installed in
  `.venv310`)
- Test model: `sshleifer/tiny-gpt2` (smallest practical value-head-compatible
  causal LM -- see `smoke_test_ppo.py`; the real training run targets
  `HuggingFaceTB/SmolLM3-3B`, not exercised in this smoke test to keep it
  cheap)

`forward()` returned the expected `(lm_logits, loss, value)` 3-tuple with
`value.shape == (batch, seq_len)`; `generate()` produced new tokens; no
`AttributeError` was raised (the documented failure mode at `transformers`
4.44 from RESEARCH.md Pitfall 2 does **not** reproduce at 4.57.6). Full
result: `tsuin_server2/tests/test_trl_smoke.py::test_ppo_value_head_forward_and_generate`.

**Note on the transformers version tested vs. pinned:** `requirements-training.txt`
pins `transformers>=4.53,<4.56` (the band `.planning/research/STACK.md`
recommends: at least SmolLM3's minimum, and not yet validated against the
5.x major). `tsuin_server2/.venv310` -- the shared env this smoke test
actually ran in, per the execute-phase environment constraints -- already
has `transformers==4.57.6` pinned for the Phase 1/2 twin stack, and that pin
must not be downgraded globally (Phase 1/2 tests depend on it; see
`.planning/STATE.md` 02-01 decision on the `transformers` pin). 4.57.6 is
still within the 4.x major (not the untested 5.x line) and comfortably above
the `>=4.53` SmolLM3 floor, so it was accepted as the tested version rather
than standing up a second isolated venv purely to hit the nominal `<4.56`
ceiling. **If a Modal training image is later built pinned exactly to the
`4.53–4.55` band** (per `requirements-training.txt`), re-run
`smoke_test_ppo.py` in that image before the first real PPO dispatch --
this result does not by itself prove the narrower pinned band works, only
that 4.57.6 does.
