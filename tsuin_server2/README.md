# tsuin_server2 — AI Twin backend

FastAPI backend for the AI Twin. Serves the twin (LLM completion via
`/complete` and `/twin/ask`), speech transcription, TTS synthesis, memory
persistence, and the RLPF training pipeline.

The app object is `app` in `main.py`. Run it from **this** directory:

```bash
cd tsuin_server2
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Configuration & `.env`

Environment-driven config is loaded at startup by
`capture/config.py::load_env(".env")` (called from `main.py`). Notes:

- **Real shell environment variables always win** over values in `.env`.
- The loader uses a **relative** `.env` path, so the backend must be started
  from the `tsuin_server2/` directory for `tsuin_server2/.env` to be found.
- `tsuin_server2/.env` is **gitignored** — never commit secrets/API keys.

## Cloud Memory (optional)

The twin can optionally use a cloud "procedural memory" provider so reasoning,
recalls, and outcomes survive across sessions. The integration lives in
`cloud_memory.py` behind a pluggable `MemoryProvider` seam
(`NoOpMemory` / `XtraceMemory`), with [xtrace.ai](https://xtrace.ai) as the
first provider.

**Fully optional and best-effort:** when disabled, the backend behaves
byte-for-byte as before. Even when enabled, a cloud-memory failure is caught
and **never breaks `/complete` or `/feedback`** (best-effort at both the
provider and call-site layers).

**How it wires into the loop:**

- **Recall** — before the twin generates a response in `POST /complete`,
  relevant memory is fetched and injected into the model context.
- **Ingest** — on Personal Feedback submission (`routers/feedback.py`), the
  resolved commit-hypothesis turn is ingested with `outcome="resolved"` (the
  true source of a resolved outcome). `POST /complete` also ingests a
  lightweight conversation turn.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `XTRACE_API_KEY` | *(unset)* | **Required to enable.** xtrace.ai API key (format `xtk_...`). If unset/empty, the provider is `NoOpMemory` — cloud memory is fully disabled and the backend is byte-for-byte unchanged. |
| `TWIN_CLOUD_MEMORY` | on (when a key is present) | Master switch. Defaults **on** whenever `XTRACE_API_KEY` is set; set to `0`, `false`, `off`, or `no` to force it off even with a key. |
| `XTRACE_BASE_URL` | `https://api.production.xtrace.ai` | xtrace.ai REST API base URL. |
| `XTRACE_DEFAULT_CONV_ID` | *(unset)* | Default `conv_id` for `/complete`'s conversation-turn ingest. When unset, `main.py` falls back to `desktop-{dev_id}`. |
| `TWIN_DEV_ID` | `demo-dev` | Reused as the xtrace `user_id` for `/complete` recall/ingest (matches `twin/complete_alias.py`). |

Get an API key from [app.xtrace.ai](https://app.xtrace.ai) → Settings → API
Keys, then add it to `tsuin_server2/.env`:

```dotenv
XTRACE_API_KEY=xtk_your_key_here
```
