# Shibasuke 1.0

**Shibasuke** is Tsuin's open-source Cognitive AI Twin: a personal AGI that thinks and acts like you, running entirely on your own machine.

It runs on any 3B or 7B model(currently we support SmolLM3 3B, Mistral 7B support coming soon!) you host yourself, on macOS or Linux.

---

## Minimum hardware

| Platform | Processor | Memory | Storage |
| --- | --- | --- | --- |
| **Linux** | NVIDIA GPU with 16GB VRAM | 16GB RAM | 32GB free |
| **macOS** | Apple M4 or newer | 48GB unified memory | 32GB free |

Machine can't run it? See our [Pro cloud plan](https://www.tsuin.ai/pricing?utm_source=github&utm_medium=social&utm_campaign=1212_2026_launch&utm_content=shibasuke_readme).

---

## Getting started

Shibasuke is two pieces: a FastAPI + PyTorch backend (`tsuin_server2/`) that serves your self-hosted model with a per-developer LoRA adapter, and an Electron floating-avatar desktop app (`floating-avatar-test-v4.5/`).

The steps below get you running locally. For the authoritative, fully documented walkthrough — every flag, voice setup, and all `TWIN_*` settings — see **[`tsuin_server2/LOCAL_RUN.md`](tsuin_server2/LOCAL_RUN.md)**.

### Prerequisites

- **Python 3.12** with `pip` (backend)
- **Node.js 20+** with `npm` (desktop app)
- **ffmpeg** and **espeak-ng** — needed for voice (speech-to-text + text-to-speech), which is on by default. The twin still boots and runs without them; voice is simply disabled.
  - macOS: `brew install ffmpeg espeak-ng`
  - Debian/Ubuntu: `apt-get install ffmpeg espeak-ng`

### Backend

```sh
cd tsuin_server2
python3.12 -m venv .venv
source .venv/bin/activate

# Install the backend. requirements-twin2.txt pins the model stack and adds the
# twin + Discord deps; requirements-voice.txt enables voice (on by default).
pip install -r requirements-twin.txt -r requirements-twin2.txt \
            -r requirements-voice.txt -r requirements.txt

# Point the twin at a self-hosted base model (default: SmolLM3-3B).
export TWIN_BASE_MODEL=HuggingFaceTB/SmolLM3-3B

# Fetch the Shibasuke 1.0 starter adapter (~27 MB, downloaded once; offline-safe
# afterward). This is what lets a fresh twin answer its seeded knowledge and
# defer on unknowns from turn one, before you have trained it on anything.
python bootstrap_adapter.py

# First launch downloads ~6.15 GB of SmolLM3-3B weights unless already cached.
# Launch (cwd must be tsuin_server2). Loopback, no auth, UI only:
TWIN_LOCAL_NOAUTH=1 TWIN_LOCAL_NO_BOTS=1 python serve_local.py
```

The backend listens on `127.0.0.1:8000` (`TWIN_HOST` / `TWIN_PORT` to change) and auto-detects the best local device (CUDA → MPS → CPU). `TWIN_LOCAL_NOAUTH=1` disables request authentication and is for loopback use only.

### Desktop app

If you started the backend above, wait for `Application startup complete.` and open a second terminal at the repository root.

```sh
cd floating-avatar-test-v4.5
npm install
npm run dev          # the app starts the backend for you (UI-managed runner)
# or
npm run dev:manual   # you run the backend yourself (manual runner)
```

To let the app start the backend instead, skip the `python serve_local.py` command above and use `npm run dev` in place of `npm run dev:manual`.

On macOS the app opens a frameless, transparent floating-avatar window; set `TWIN_TRANSPARENT=0` for an opaque, framed window (this is the default on Linux, where transparency is unreliable).

### Configuration

Copy `tsuin_server2/.env.example` to `.env` (or export the vars) and adjust as needed — every variable is documented inline. Notable ones: `TWIN_CHECKPOINT` (model / adapter path or HF repo id), `TWIN_BASE_MODEL`, the `TWIN_DEVICE` / `TWIN_DTYPE` / `TWIN_LOAD_4BIT` device knobs, and `TWIN_BACKEND_URL`. The twin can also answer in **Discord** (one bot per developer) — see [`tsuin_server2/LOCAL_RUN.md`](tsuin_server2/LOCAL_RUN.md) for that optional surface.

---

## Training your twin

### What your twin can do on day one

Shibasuke 1.0 learns your knowledge base and captures your thought process. It comes with the **Software Engineer Skill**. If you're a developer, it captures your past decisions, reasoning and intent when you fix a bug at 3am, so you can sleep soundly knowing your twin will tell you the trade-offs 5 months later.

### How your twin learns

We created a training algorithm called **RLPF: Reinforcement Learning from Personal Feedback**.

By using *Error correction*:

1. You ask your twin about a subject.
2. Your twin drafts something the way it thinks you would.
3. You correct it with your own thinking, and say why.
4. It trains your correction, and your reasoning, into its own model.

RLPF learns from one person (you) and fine-tunes itself.

Want to know how your twin learns without forgetting? Read [our research](https://www.tsuin.ai/research?utm_source=github&utm_medium=social&utm_campaign=1212_2026_launch&utm_content=shibasuke_readme), or dig into the full continual-learning recipe and the measurements behind it in the **[Shibasuke white paper](docs/whitepaper.md)**.

---

## Roadmap

### Think like you now

**Current version:** Shibasuke 1.0 learns how you think, your knowledge and the way you reason. So if you always prepare an interview with the same five questions, your twin learns to draft that plan just like you.

### Act like you next

**Next version:** your twin starts to act like you. A sneak peek where your twin works on tasks just like you. It writes the plan the way you would, then uses the CLI to meta-prompt Claude, OpenAI and other AI tools to carry it out.

We call it **meta-prompting**: AI prompting AI, the way you would have.

Here's a developer preview:

![Developer preview: the D2 twin answering "What is RLPF and why did you use it instead of plain fine-tuning?"](assets/developer-preview.webp)

---

## Contributing

We welcome contributions of all kinds: bug reports, feature ideas, docs, and code.

More info will be added.

---

## License

Shibasuke is released under the [BSD 4-Clause License](LICENSE).

If you mention features or use of this software in advertising materials, the license requires this acknowledgement:

> This product includes software developed by 双tsuin.ai.

---

## Community

- 💬 Join our [Discord server](https://discord.gg/EjE4fdwwpP) and [Reddit community](https://www.reddit.com/r/Tsuin/)
- 📣 Follow us on [LinkedIn](https://www.linkedin.com/company/tsuin-ai) and [Instagram](https://www.instagram.com/tsuin.ai/)
- 🎙️ Watch us on [YouTube](https://www.youtube.com/@theminiceopodcast)
- 🌐 Visit [tsuin.ai](https://www.tsuin.ai)

---

Enjoy training your own twin,<br>
<img src="assets/tsuin-shiba.png" alt="Shiba mascot eating a cookie, with the tsuin.ai logo" width="50">
