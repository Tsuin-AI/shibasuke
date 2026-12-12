# Running the twin backend locally (macOS / Linux)

A reproducible, unauthenticated local-dev setup: backend on `127.0.0.1:8000`
plus an Electron frontend. Never commit secrets or `.env` files.

## Prereqs

- Python 3.12 (a virtualenv)
- `ffmpeg` system package (needed for voice): `brew install ffmpeg` (macOS) or
  `apt-get install ffmpeg` (Debian/Ubuntu)
- Node 20+ for a frontend

## Backend

```bash
cd tsuin_server2
python3.12 -m venv .venv
source .venv/bin/activate
# requirements-twin2.txt pins the model stack and adds the twin + Discord deps.
pip install -r requirements-twin.txt -r requirements-twin2.txt -r requirements.txt
# optional, for voice features:
pip install -r requirements-voice.txt

# Pick the model: the stock base model, or a local PEFT checkpoint.
export TWIN_BASE_MODEL=HuggingFaceTB/SmolLM3-3B
# export TWIN_CHECKPOINT=/path/to/local/peft/checkpoint

# Fetch the demo-dev initial adapter (Shibasuke V1; ~27 MB, network the first
# time only — idempotent, offline-safe on later runs). This is what makes a
# pristine twin answer seeded Tsuin knowledge and defer on unknowns from turn
# one. demo-dev loads it automatically at boot.
python bootstrap_adapter.py

# Launch (cwd MUST be tsuin_server2)
python serve_local.py
```

> Offline / no HF access? Skip `bootstrap_adapter.py` and create the untrained
> hot-swap stub instead with `python -m twin.make_stub_adapter`. The twin will
> boot, but demo-dev carries no seeded knowledge until Shibasuke V1 (or a
> trained adapter) is in place. Resolution floor for demo-dev:
> `data/demo-dev/adapters/shibasuke-v1` (if fetched) → `.../stub`; an explicit
> `TWIN_ADAPTER_PATH_DEMO_DEV` and the persisted active-adapter pointer (set
> after the first RLPF job) both override it.

`serve_local.py` flags (all opt-in; env var names only):

| Variable | Effect |
|----------|--------|
| `TWIN_LOCAL_NOAUTH=1` | Open local dev: `X-Twin-Secret` is not required. Disables request authentication; loopback only. |
| `TWIN_LOCAL_NO_BOTS=1` | UI-only: no Discord bots are launched. |
| `TWIN_LOCAL_NO_SCHEDULERS=1` | Drop the training and cron startup hooks. |
| `TWIN_HOST` / `TWIN_PORT` | Bind address / port (default `127.0.0.1` / `8000`). |

Example UI-only open run:

```bash
TWIN_LOCAL_NOAUTH=1 TWIN_LOCAL_NO_BOTS=1 python serve_local.py
```

The device auto-detects CUDA > MPS > CPU. bitsandbytes 4-bit quantization is
CUDA-only and is skipped automatically on MPS/CPU.

## Shared secret

When `TWIN_SHARED_SECRET` is set on the backend, the frontend must send a
matching `X-Twin-Secret` header. For pure-local dev, use `TWIN_LOCAL_NOAUTH=1`
instead of configuring a secret. Never commit a secret value.

## Frontend

In the chosen frontend directory:

```bash
npm install
npm run dev
```

Point it at the backend through `twin.config.json` or its `.env`:

```
TWIN_BACKEND_URL=http://127.0.0.1:8000
```

Add a matching secret only if the backend has `TWIN_SHARED_SECRET` set; omit it
when running with `TWIN_LOCAL_NOAUTH=1`. On Linux, set `TWIN_TRANSPARENT=0` for
the Electron window.

## Voice

- STT uses Voxtral when `TWIN_ENABLE_VOXTRAL` / `MISTRAL_API_KEY` are
  configured. Otherwise install `openai-whisper` (in `requirements-voice.txt`)
  and set `TWIN_STT_ENGINE=whisper`; this requires `ffmpeg`.
- TTS degrades to a free local engine (KittenTTS) when no hosted engine is
  configured.

## The `defer` tool (ON by default)

Deferral as a TOOL CALL, not prose (quick 261116-2fg; default flipped ON by quick
261116-67l). The twin can end a turn with `defer(reason)` when a question needs
real-time, personal or device data it cannot access; the backend renders a
deterministic, non-fabricating deferral from `reason` (no tool result, no
re-generation).

The `defer` tool is ON by default: the served tool header is the 5-tool header on
both the training and serving sides. Disable it with `TWIN_DEFER_TOOL=0`, which
restores the legacy 4-tool header on both sides. The default training mix is
`defer_frac=0.25` + `emit_frac=0.1` + harddefer off (`TWIN_SFT_DEFER_FRAC` /
`TWIN_SFT_EMIT_FRAC` / `TWIN_SFT_HARDDEFER_FRAC` still override each).

MEASURED (tsuin-ada 2026-11-15, `defertool_e25`): deferral 1.0 AND call_warr 1.0
in ONE adapter, voice improved (+0.081 @ 3.89 SE) -- deferral and emission coexist
once deferral is a tool call. The shipping-default flip landed in quick 261116-67l,
measured on tsuin-ada 2026-11-16 (arm `defaultcand_ep1`, default epochs=1, LoRA
r8/[8-19]): deferral 0.875 + call_warr 1.0 + voice +2.95 SE.

```bash
# nothing to export for the default recipe. To opt OUT (legacy 4-tool header):
export TWIN_DEFER_TOOL=0
```

- **One gate, two headers.** `TWIN_DEFER_TOOL` (read only by
  `capture.config.get_defer_tool_enabled()`, default now ON) appends `defer` LAST to
  BOTH the training header (`training/local_pipeline.py` `SERVED_TOOLS_SCHEMA`) and
  the serving header (`main.py` `active_tools`). They MUST match -- train/serve
  header skew is the #1 failure mode. `_sft_defer_kwargs` returns nothing when the
  gate is off, so defer rows never train against a defer-less header.
- **Empty-string caveat.** A bare `TWIN_DEFER_TOOL=` line in a `.env` file
  (`load_env` writes `KEY=` as an empty string) counts as an explicit OFF value and
  SILENTLY disables the tool -- set `TWIN_DEFER_TOOL=1` or omit the line entirely
  to keep the default ON.
- **Live-box migration.** Any box already serving a 4-tool adapter MUST pin
  `TWIN_DEFER_TOOL=0` before taking this change, otherwise its next restart serves
  the new 5-tool header against a 4-tool adapter (train/serve skew). A freshly
  trained twin trains and serves on the same 5-tool header and is unaffected.
