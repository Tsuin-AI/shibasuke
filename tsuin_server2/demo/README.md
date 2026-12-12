# e2e_loop.py — live twin loop demo driver

`demo/e2e_loop.py` is a committed, runnable driver that exercises the real
HTTP loop end-to-end against a running backend:

```
commit -> (consent) -> hypothesis -> feedback -> complete -> diff
```

It is a **pure HTTP client** (httpx only, already a pinned backend
dependency) and never imports `main.py` (which loads torch/transformers/the
3B model at module scope), so it has no GPU/model dependency of its own and
can be run from any machine that can reach the backend.

## Prerequisites

- A running `tsuin_server2` backend (`uvicorn main:app`), ideally on the GPU
  box hosting the 3B model -- steps (b) and (d) below only produce
  meaningful, non-stub output when the model is actually loaded.
- `XTRACE_API_KEY` set on the backend if you want the cloud-memory recall/
  ingest wiring exercised (optional -- the loop still works with it unset).
- `TWIN_SHARED_SECRET` set on the backend (recommended for anything beyond
  pure-local dev) and exported in your shell before running this driver.
- The target repo present as a real git checkout under the backend's
  `TWIN_WATCH_DIR`, with a real commit sha in that repo you want to demo.
- `dev_id` consent already granted for that repo, OR be prepared for the
  driver to see `consent_required` and grant it automatically (step a2).

## Running it

From `tsuin_server2/`:

```bash
TWIN_SHARED_SECRET=... .venv/bin/python demo/e2e_loop.py \
  --repo myrepo --sha <sha> --dev-id demo-dev --question "What did you just work on?"
```

All flags also read from environment variables (`BACKEND_URL`, `DEV_ID`,
`REPO`, `SHA`, `QUESTION`, `FEEDBACK_FREE_TEXT`, `FEEDBACK_INTENT`,
`FEEDBACK_WHY`) so the driver can be wired into a CI/demo script without
CLI flags. `--backend-url` (env `BACKEND_URL`) defaults to
`http://localhost:8000`; point it at the GPU box's URL when demoing there.

Run `.venv/bin/python demo/e2e_loop.py --help` for the full flag list.

## What each stage does

| Stage | Endpoint | Model-dependent? |
|-------|----------|-------------------|
| (a) commit | `POST /events/commit` | no |
| (a2) consent (only if required) | `POST /consent` | no |
| (b) resolve hypothesis | `GET /feedback/pending/{dev_id}` | **yes** -- `twin_hypothesis` text comes from the 3B model |
| (c) feedback | `POST /feedback` | no |
| (d) complete | `POST /complete` | **yes** -- the twin's answer comes from the 3B model |
| (e) diff | `GET /twin/diff/commit-{sha}` | no |

On a backend without the model loaded, steps (b)/(d) will still return
*something* from whatever stub/fallback path the backend uses, but the
demo's value (proving the twin's hypothesis/answer quality) is only
meaningful when run against the real model on the GPU box.

## Failure handling

Every stage prints a labelled header and the HTTP method + path it calls.
A non-2xx response prints a one-line status + short body snippet and stops
the run gracefully (no stack trace); a transport error (connection
refused, timeout, DNS failure, ...) is caught the same way. A
`skipped_filtered` commit response also stops gracefully with a clear note.

## Secret handling

`TWIN_SHARED_SECRET` is read **only** from the environment -- never a CLI
default, never a literal in source -- and sent as the `X-Twin-Secret`
header on every request when present. The secret value is never printed by
this script.
