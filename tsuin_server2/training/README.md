# tsuin_server2/training

Phase 3 (BC -> DPO -> PPO/RLPF) training pipeline. This directory holds the
isolated, pinned training environment (TRN-05) that later plans (Modal
dispatch, SFT, DPO, PPO) build on.

## Building the training environment

The training env is deliberately **separate** from `tsuin_server2/.venv310`
(the app-serving env for the twin backend, pinned to `transformers==4.57.6`
per the Phase 1/2 decisions). Do not run `pip install -r
requirements-training.txt` into `.venv310` wholesale -- it can pull
`transformers` outside the twin stack's pin and break Phase 1/2.

```bash
# From the repo root, create a dedicated training venv (local dev / smoke
# testing) or use this requirements file as the base of the Modal training
# image (modal_app.py, a later plan):
python3.12 -m venv tsuin_server2/.venv-training
tsuin_server2/.venv-training/bin/pip install -r tsuin_server2/training/requirements-training.txt
```

`trl_0_11_4/` is **vendored local source, not a pip package** -- it is
already present in this directory; nothing to install for it. See
`VENDORED_FROM.md` for exact provenance (upstream tag/commit, vendor date)
and the one-line import fix applied when vendoring.

## Running the PPO smoke test

```bash
cd tsuin_server2
.venv310/bin/python -m training.smoke_test_ppo
```

(Works against `.venv310` today because its currently-pinned `transformers`
happens to satisfy the vendored PPO trainer's requirements -- see
`VENDORED_FROM.md` "Runtime compatibility" for the exact version tested and
the caveat about the narrower `<4.56` pin in `requirements-training.txt`.)

## HF token: two independent secret stores

`HF_TOKEN` (write-access Hugging Face token) is a **secret, never a source
literal** (TRN-07). It is read independently in two places that must never
share plaintext across the local/cloud boundary:

- **Locally** (dispatcher-side): `tsuin_server2/capture/config.get_hf_token()`
  reads `HF_TOKEN` from the process environment (populated via
  `tsuin_server2/.env`, gitignored, using the existing minimal `.env`
  loader in `capture/config.py` -- no `python-dotenv` dependency).
- **In the Modal training container**: use a Modal Secret, created once via:

  ```bash
  modal secret create huggingface-secret HF_TOKEN=<your-write-access-token>
  ```

  and referenced in the training function's decorator as
  `@app.function(secrets=[modal.Secret.from_name("huggingface-secret")])`
  (wired in `modal_app.py`, a later plan).

If the exposed token referenced in `.planning/STATE.md`'s URGENT blocker has
not yet been rotated, do that first -- removing a token literal from source
does not revoke it. See this plan's Task 4 checkpoint.

## Deploying the Modal training app (03-03)

`modal_app.py` defines the App (`ai-twin-training`) and the `train_pipeline`
GPU Function that runs the Behavioral Cloning (SFT) stage on a developer's
real corpus (DPO/PPO stages are 03-05 seams, not yet implemented). This has
**never been deployed or run against a live Modal account** as of 03-03 --
it is authored per official Modal docs conventions but is exercised for the
first time at 03-03's Task 4 live-dispatch human-verify checkpoint.

Prerequisites (both hard blockers, no fallback):

1. **Authenticated Modal account**: `pip install modal && modal setup` (one-time
   browser auth). `modal` is declared in `requirements-training.txt`; it is
   deliberately NOT installed in `tsuin_server2/.venv310` (dispatch-only role
   -- see `dispatcher_modal.py`'s lazy-import docstring).
2. **`huggingface-secret` Modal Secret** (see "HF token" above) -- if not yet
   created, `modal secret create huggingface-secret HF_TOKEN=<token>` first.
   The user explicitly SKIPPED HF token rotation in 03-01 Task 4; a *valid*
   `HF_TOKEN` (rotated or not) is still required here regardless.

Deploy:

```bash
modal deploy tsuin_server2/training/modal_app.py
```

This creates the `ai-twin-training` app with the `train_pipeline` function,
the `ai-twin-adapters` + `ai-twin-hf-cache` Volumes (auto-created on first
deploy), reachable by `dispatcher_modal.ModalTrainingDispatcher` via
`modal.Function.from_name("ai-twin-training", "train_pipeline")`.

Then, with the backend running (`tsuin_server2/.venv310/bin/python main.py`
or `uvicorn main:app`), trigger a real dispatch:

```bash
curl -X POST http://localhost:8000/training/dispatch \
  -H "X-Twin-Secret: $TWIN_SHARED_SECRET" -H "Content-Type: application/json" \
  -d '{"dev_id": "demo-dev"}'
# -> {"job_id": "..."}
curl http://localhost:8000/training/<job_id>/status \
  -H "X-Twin-Secret: $TWIN_SHARED_SECRET"
# -> {"status": "running"} then eventually {"status": "done"} (sync-back +
# registry + live activation happen automatically the first time this
# reports "done" -- see routers/training.py complete_job)
```

## Directory contents

- `trl_0_11_4/` -- vendored TRL v0.11.4 source (PPO `ppo_trainer.step()` API;
  see `VENDORED_FROM.md`)
- `VENDORED_FROM.md` -- provenance + runtime-compatibility record
- `requirements-training.txt` -- pinned training env manifest
- `smoke_test_ppo.py` -- runnable PPO value-head compatibility smoke test
- `dataset_builder.py` -- corpus-row -> SFT/DPO/PPO dataset builders (03-02)
- `reward.py` / `reward_validate.py` / `eval_harness.py` -- PPO reward,
  pre-flight validation, and before/after held-out eval (03-04)
- `dispatcher.py` / `dispatcher_modal.py` -- TrainingDispatcher seam +
  the concrete Modal provider (03-03)
- `modal_app.py` -- the Modal App/Function running BC (SFT) now, DPO/PPO
  seams for 03-05 (03-03)
- `__init__.py` -- makes `training` importable as a package (tests import
  `training.smoke_test_ppo`)
