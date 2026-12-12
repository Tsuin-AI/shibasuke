# Floating Avatar (v4.5) — Getting Started

An Electron + React desktop app: a floating, always-on-top avatar for your AI
Twin. It talks to a twin backend (`tsuin_server2/`, FastAPI) over HTTP on
`127.0.0.1:8000` by default.

You can run that backend two ways:

1. **UI-managed (default).** The app starts the backend for you and stops it when
   you quit.
2. **Manual.** You run the backend yourself in a separate terminal (or point the
   app at a remote one) and the app just connects.

## Prerequisites

- **Node.js 20+** and **npm** (the app is Electron 32).
- **Your own Python virtualenv** with the backend dependencies installed
  (`torch`, `transformers`, `fastapi`, `uvicorn`, ...; see
  `tsuin_server2/LOCAL_RUN.md` and `tsuin_server2/requirements*.txt`). The app
  never installs Python packages and does not bundle Python.
- **ffmpeg** on your PATH for voice (`brew install ffmpeg` on macOS).
- macOS is the primary target (frameless, transparent window). On Linux the app
  uses an opaque framed window automatically; set `TWIN_TRANSPARENT=0` to force
  that on macOS too.

Install and run the app:

```sh
npm install
npm run dev          # UI-managed backend (default)
npm run dev:manual   # you run the backend yourself (see "Manual runner")
```

## Runner 1 (default): the app starts the backend

On launch the app looks for a Python interpreter and a backend folder, then runs
`serve_local.py` from that folder with `shell: false`. It resolves them
in this order, first match wins:

1. **Settings** (open Settings, "Local backend (advanced)"): an absolute path to
   your venv's Python (`.../venv/bin/python`) and an absolute path to the
   `tsuin_server2` folder. Changes apply on the next launch.
2. **Environment**: `TWIN_BACKEND_PYTHON` and `TWIN_BACKEND_DIR` (both absolute).
3. **Development checkout**: a sibling `tsuin_server2/.venv/bin/python`, if it
   exists.

The interpreter must be an absolute path whose file name is `python`, `python3`
or `python3.NN`, and `serve_local.py` must exist in the backend folder;
otherwise the app refuses to start anything and shows a "failed" hint.

What the app sets for the backend it starts (only in that child process, never
in this app's own environment): `TWIN_HOST=127.0.0.1`, `TWIN_PORT` (default
`8000`, or `backendPort` from `twin-settings.json`), `TWIN_LOCAL_NOAUTH=1` (no shared secret
needed on loopback) and `TWIN_LOCAL_NO_BOTS=1` (no Discord bots).

### What the status means

| State | What you see | Meaning |
|-------|--------------|---------|
| `disabled` | nothing | No interpreter/backend folder configured (or the managed runner is turned off). Normal on first run: the app simply expects a backend you run yourself. |
| `external` | nothing | A twin backend already answers on the port, so the app reuses it and does not start a second one. |
| `starting` | "Starting your twin's backend..." overlay | `serve_local.py` is loading the model. This can take a minute; the app waits up to two minutes. |
| `ready` | nothing | The backend answered `GET /`. |
| `failed` | a hint banner | Bad paths, the process exited, the port is taken by something else, or it did not come up in time. Check the terminal output, or use the manual runner. |

When you quit the app (window close button, menu quit, Ctrl-C in `npm run dev`),
it terminates the backend's whole process group, so no orphaned server is left
behind.

### Mistral key (optional, hosted Voxtral voice)

Enter a Mistral API key in the setup flow (voice step) or in Settings. The key:

- is saved only on this machine, in `twin-settings.json` inside the app's
  userData folder, created with mode `0600`;
- is committed when you leave the field or press Enter, never per keystroke;
- is passed **only** to the backend this app starts, as `MISTRAL_API_KEY` (and
  `TWIN_TTS_ENGINE=voxtral`) in that child process's environment;
- is never sent to the renderer, never written to a log, and never put in a
  project file.

It has **no effect on a backend you started yourself or a remote one**. For
those, set `MISTRAL_API_KEY` in that backend's own `.env` and restart it.

## Runner 2: manual (run the backend yourself)

Use this if you prefer your own terminal, run a remote backend, or just have no
venv configured in the app.

```sh
# terminal 1 — backend
cd tsuin_server2
source .venv/bin/activate
TWIN_LOCAL_NOAUTH=1 TWIN_LOCAL_NO_BOTS=1 python serve_local.py

# terminal 2 — app (skip the managed runner)
npm run dev:manual        # same as: TWIN_MANAGED_BACKEND=0 npm run dev
```

- `TWIN_MANAGED_BACKEND=0` (or the `managedBackend` setting set to `false`)
  stops the app from ever starting a backend. It will still detect and use one
  that is already running.
- If you leave the managed runner on and a backend is already answering on the
  port, the app uses it (`external`) and does not start another.
- To use a different backend URL (for example a remote one), set
  `TWIN_BACKEND_URL` in the environment or in `twin.config.json` / `.env`
  (both gitignored). If the backend has `TWIN_SHARED_SECRET` set, set the same
  `TWIN_SHARED_SECRET` for the app; with `TWIN_LOCAL_NOAUTH=1` you do not need
  one.
- For voice with Voxtral, put `MISTRAL_API_KEY` (and `TWIN_TTS_ENGINE=voxtral`)
  in the backend's `.env`. See `tsuin_server2/LOCAL_RUN.md` for the full list.

## Your avatar

In the setup flow (image step) you choose how your twin looks:

- **One image**: a static avatar. The app downscales it to 512 px and stores it
  in the userData folder; it is never uploaded anywhere.
- **Optionally a second "talking" image** (same framing, mouth open): while the
  twin speaks, the app swaps between the two frames in time with the audio
  (lip-sync). Without it, only the speaking rings animate.

## Voice: Voxtral vs local Bark

The backend picks the speaking voice (`TWIN_TTS_ENGINE`, default `auto`):

- **Voxtral (hosted by Mistral)**: used when a Mistral key reaches the backend
  (see above). Needs network access and a Mistral account.
- **Local fallbacks** (no key needed): on macOS the system `say` voice is
  preferred (default voice Samantha, English; set `TWIN_SAY_VOICE=Kyoko` for
  Japanese). **Bark** is a local, Japanese-capable engine (presets
  `v2/ja_speaker_0..9`, `TWIN_BARK_VOICE` / `TWIN_BARK_MODEL`). In `auto` mode
  it is used only when no hosted engine or `say` is available and its model
  weights are already cached locally, so it never triggers a surprise
  download; force it with `TWIN_TTS_ENGINE=bark` (the first use downloads the
  model, about 2 GB). It is slow on CPU. KittenTTS (English) is the last
  fallback.

## Troubleshooting

- **"Can't reach your twin"** and no overlay: no backend is running. Configure
  Local backend in Settings, or start one manually.
- **Overlay stays on "Starting"**: the model is still loading; watch the
  terminal you launched the app from for the backend's output.
- **`failed` right away**: check that the interpreter path is absolute and is
  your venv's `python`, and that the folder contains `serve_local.py`.
- **Port 8000 in use by something else**: the app will not fight for it. Stop
  that process, or set `backendPort` in `twin-settings.json` (in the app's
  userData folder); unless `TWIN_BACKEND_URL` is set, the app then points at
  that port automatically.
