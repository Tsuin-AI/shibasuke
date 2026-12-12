from fastapi import Request, FastAPI, Depends, HTTPException

from pydantic import BaseModel

import torch
#from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from transformers import AutoTokenizer, AutoFeatureExtractor, set_seed
from transformers import AutoProcessor, BarkModel, WhisperForConditionalGeneration
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

import numpy as np
#import spaces
import torch
from threading import Thread

from transformers import pipeline

import tempfile
import subprocess
import shutil

import base64

# --- Optional audio stack --------------------------------------------------
# The twin/LLM loop (consent -> commit -> hypothesis -> feedback) does not need
# voice. These imports are guarded so the server boots without whisper / kittentts
# / pydub installed. Voice endpoints degrade gracefully (they raise at call time).
try:
    import whisper
    _HAS_WHISPER = True
except Exception as _e:  # pragma: no cover - optional dep
    whisper = None
    _HAS_WHISPER = False
    print(f"WARN: whisper unavailable ({_e}); voice transcription disabled.")

try:
    from kittentts import KittenTTS
    _HAS_KITTENTTS = True
except Exception as _e:  # pragma: no cover - optional dep
    KittenTTS = None
    _HAS_KITTENTTS = False
    print(f"WARN: kittentts unavailable ({_e}); text-to-speech disabled.")

#from parler_tts import ParlerTTSForConditionalGeneration
#import soundfile as sf
#from rubyinserter import add_ruby

try:
    from pydub import AudioSegment
    _HAS_PYDUB = True
except Exception as _e:  # pragma: no cover - optional dep
    AudioSegment = None
    _HAS_PYDUB = False
    print(f"WARN: pydub unavailable ({_e}); audio conversion disabled.")
# from pydub.playback import play

import io
import os

# phonemizer / KittenTTS need the espeak-ng shared library, which Homebrew
# installs under /opt/homebrew (Apple Silicon) or /usr/local (Intel) — paths
# phonemizer does not auto-detect on macOS. Point it at the dylib if the env
# var isn't already set, so TTS works without a manual export.
if not os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
    for _espeak_lib in (
        "/opt/homebrew/lib/libespeak-ng.1.dylib",
        "/opt/homebrew/lib/libespeak-ng.dylib",
        "/usr/local/lib/libespeak-ng.1.dylib",
        "/usr/local/lib/libespeak-ng.dylib",
    ):
        if os.path.exists(_espeak_lib):
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = _espeak_lib
            break

import json
import re
import pandas as pd

import jinja2

from huggingface_hub import InferenceClient

#import tool
import schema_converter

from capture.config import load_env
from capture.security import require_secret  # gate legacy /complete,/synthesize,/transcribe when a shared secret is set
from capture.conversation_compaction import compact_with_model  # Path A /complete history compaction (quick task 260724-a41), GPU-free import

# Load tsuin_server2/.env (if present) before any env-driven config below is
# read. Real environment variables always win (D-17) — see capture/config.py.
load_env(".env")

app = FastAPI()

# Mount the Phase 1 capture routers (bodies filled in by 01-02/01-03; each
# currently exposes a trivial health route so imports succeed before then).
from routers import events as events_router
from routers import consent as consent_router
from routers import feedback as feedback_router
from routers import questionnaire as questionnaire_router
from routers import skills as skills_router
from routers import config as config_router
from routers import training as training_router
from routers import twin_ask as twin_ask_router
from routers import diff as diff_router
from routers import schedules as schedules_router
from routers import notifications as notifications_router
from routers import readiness as readiness_router
from routers import archaeology as archaeology_router

app.include_router(events_router.router)
app.include_router(consent_router.router)
app.include_router(feedback_router.router)
app.include_router(questionnaire_router.router)
app.include_router(skills_router.router)
app.include_router(config_router.router)
app.include_router(training_router.router)
app.include_router(twin_ask_router.router)
app.include_router(diff_router.router)
app.include_router(schedules_router.router)
app.include_router(notifications_router.router)
app.include_router(readiness_router.router)
app.include_router(archaeology_router.router)

# --- Phase 2 (TWN-03 / D-03): Discord twin surface, launched non-blocking --
# Registered here (declare app -> wire routers -> wire startup behavior);
# the hook itself only fires once uvicorn starts serving, well after the
# TwinAdapterServer is constructed further below (twin.set_server(...)), so
# handle_question always finds a ready server at call time. Bots reuse that
# single shared server — this hook never loads a second model. Discord is
# optional: with no TWIN_DISCORD_TOKEN_* env vars set, the backend still
# boots with the twin bots disabled (RESEARCH Environment Availability —
# a bot token has no code-side fallback).
import asyncio

from twin.discord_bots import discover_tokens, run_all_bots
from twin.harness import handle_question
from twin.complete_alias import complete_via_twin
from cloud_memory import get_memory_provider  # optional pluggable cloud memory (quick task 260725-hv7)
from capture.conversation_feedback import capture_conversation_feedback
from capture.style_capture import capture_style_message

_twin_bots_launched = False


@app.on_event("startup")
async def _launch_twin_bots():
    global _twin_bots_launched
    if _twin_bots_launched:
        return  # guard against double-launch (e.g. reload triggering startup twice)
    _twin_bots_launched = True

    tokens = discover_tokens()
    if not tokens:
        print("Twin Discord bots disabled: no TWIN_DISCORD_TOKEN_* env vars set.")
        return

    print(f"Launching twin Discord bots for: {sorted(tokens)}")
    # Pass the conversation-feedback capture callback so an owner's reply-to-
    # correct on Discord becomes a training row (owner-gated per bot via
    # TWIN_DISCORD_OWNER_{DEV_ID}); bots without an owner just answer questions.
    # Also pass run_manual_training so an owner's "/train" command triggers a
    # manual training run (same backend flow the frontend's /train uses), and
    # capture_style_message so every owner-authored message becomes a raw-text
    # sample for the style pre-training phase (a no-op unless TWIN_STYLE_CAPTURE
    # is explicitly enabled — it records messages not addressed to the twin).
    asyncio.create_task(run_all_bots(
        tokens, handle_question, capture_conversation_feedback,
        training_router.run_manual_training, on_style=capture_style_message))


# --- Phase 3 (TRN-01 / D-06): scheduled off-hours training trigger, launched
# non-blocking (same pattern as the Discord bots hook above). Manual dispatch
# (POST /training/dispatch) is always available regardless of this loop;
# this hook adds the second D-06 MVP trigger mode (scheduled). Real GPU cost
# is only incurred once this actually fires against a deployed, authenticated
# Modal app (Task 4 checkpoint) -- harmless in every local/test run where the
# backend process is never started.
from storage.provider import get_store as _get_training_store

_training_scheduler_launched = False


async def _launch_training_scheduler():
    global _training_scheduler_launched
    if _training_scheduler_launched:
        return
    _training_scheduler_launched = True
    asyncio.create_task(training_router.run_scheduled_trigger_loop(_get_training_store()))


# Registered by appending to the Starlette router's on_startup list directly,
# NOT a second startup-event decorator, so the existing static source check for
# the Discord-bots hook (counting exactly one such decorator occurrence in this
# file) keeps holding. This is precisely what the old
# `app.add_event_handler("startup", ...)` did under the hood -- that method was
# removed in the installed FastAPI/Starlette version (it raised AttributeError
# at import, preventing the whole server/bots from booting), whereas
# router.on_startup.append(...) is still the live mechanism the startup-event
# decorator itself delegates to (and the one the startup-wiring tests read).
app.router.on_startup.append(_launch_training_scheduler)

# --- Phase 4 (CRON-03/CRON-08): in-process cron scheduler, launched
# non-blocking (same pattern as the training scheduler above), but ONLY in
# isolated hosting mode (04-CONTEXT.md "Hosting-mode gate"). In co-hosted/
# pooled mode no single host process may own an always-on scheduler without
# double-firing across the pool -- a future external cron server drives
# pooled twins through the secret-gated POST /schedules/{dev_id}/{job_id}/run
# trigger endpoint instead (routers/schedules.py), never this in-process loop.
from capture.config import get_hosting_mode
from scheduler import cron_loop

_cron_scheduler_launched = False


async def _launch_cron_scheduler():
    global _cron_scheduler_launched
    # Hosting-mode gate checked BEFORE the double-launch guard: co-hosted
    # mode must never flip `_cron_scheduler_launched` either, so it stays a
    # true no-op on every call (CRON-03/CRON-08, T-04-05-02).
    if get_hosting_mode() != "isolated":
        return
    if _cron_scheduler_launched:
        return
    _cron_scheduler_launched = True
    asyncio.create_task(cron_loop.run_cron_loop(_get_training_store(), _twin.get_server()))


# Registered via on_startup.append, NOT a second startup-event decorator --
# same reasoning as _launch_training_scheduler immediately above.
app.router.on_startup.append(_launch_cron_scheduler)

# HF token is read from the environment — never hardcode a secret in source.
# Set HF_TOKEN (or HF_API_KEY) in the environment. If the base model is already
# cached locally, no token is needed to serve.
HF_API_KEY = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")

hf_client = InferenceClient(token=HF_API_KEY)


def _resolve_device(pref: str) -> str:
    """Auto-detect the best available device, or honor an explicit override.

    pref: "auto" | "cuda" | "cuda:N" | "mps" | "cpu"
    """
    pref = (pref or "auto").strip().lower()
    if pref != "auto":
        return "cuda:0" if pref == "cuda" else pref
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- Configurable, device-aware model loading ------------------------------
# Env knobs (all optional):
#   TWIN_CHECKPOINT  - model / LoRA-adapter path or HF repo id
#   TWIN_DEVICE      - auto (default) | cuda | mps | cpu
#   TWIN_DTYPE       - auto (default) | float16 | bfloat16 | float32
#   TWIN_LOAD_4BIT   - auto (default: CUDA-only) | true | false
device = _resolve_device(os.environ.get("TWIN_DEVICE", "auto"))

checkpoint = os.environ.get(
    "TWIN_CHECKPOINT",
    "HuggingFaceTB/SmolLM3-3B",
)

_DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
_dtype_pref = os.environ.get("TWIN_DTYPE", "auto").strip().lower()
if _dtype_pref in _DTYPE_MAP:
    torch_dtype = _DTYPE_MAP[_dtype_pref]
elif device.startswith("cuda") or device == "mps":
    torch_dtype = torch.float16
else:
    torch_dtype = torch.float32

# 4-bit (bitsandbytes) is CUDA-only. Default: enable on CUDA, disable elsewhere.
_4bit_pref = os.environ.get("TWIN_LOAD_4BIT", "auto").strip().lower()
if _4bit_pref == "auto":
    use_4bit = device.startswith("cuda")
else:
    use_4bit = _4bit_pref in ("1", "true", "yes", "on")
if use_4bit and not device.startswith("cuda"):
    print(f"WARN: TWIN_LOAD_4BIT requested but device is '{device}' (not CUDA); disabling 4-bit.")
    use_4bit = False

print(f"***** Twin model: checkpoint={checkpoint} | device={device} | dtype={torch_dtype} | 4bit={use_4bit} *****")

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# --- Phase 2 (TWN-02 / D-03 / D-04): load base once, hot-swap per-dev LoRA ----
# Instead of loading a single fused adapter, load the BASE model once and attach
# N named LoRA adapters (one per developer) behind a single shared
# TwinAdapterServer. The active adapter is swapped by name per request without a
# full model reload — the "load once, hot-swap" requirement (TWN-02) and the
# AWS-ready seam (D-04). twin/* never imports main; main.py is the only place
# that constructs the server (twin.set_server below).
#
# Env knobs (extend the TWIN_* convention):
#   TWIN_BASE_MODEL              base repo id / path (default: the adapter's
#                               base_model_name_or_path, else HuggingFaceTB/SmolLM3-3B)
#   TWIN_ADAPTER_PATH_{DEV_ID}  per-developer adapter dir (DEV_ID upper-cased,
#                               '-' -> '_'); demo-dev defaults to the stub adapter.
from peft import PeftConfig
from twin.adapter_server import TwinAdapterServer
from capture.config import attn_impl_for_device, get_data_dir, get_defer_tool_enabled  # defer gate: SAME helper as training header (2fg)
import twin as _twin


def _resolve_base_model_id() -> str:
    explicit = os.environ.get("TWIN_BASE_MODEL")
    if explicit:
        return explicit
    # Infer from the fused-adapter checkpoint's PEFT config when available so
    # the base matches what the adapters were trained on.
    try:
        return PeftConfig.from_pretrained(checkpoint).base_model_name_or_path
    except Exception:
        return "HuggingFaceTB/SmolLM3-3B"


def _demo_dev_default_adapter() -> str:
    """The demo-dev floor adapter dir.

    Prefer the published Shibasuke V1 initial adapter
    (data/demo-dev/adapters/shibasuke-v1, fetched by bootstrap_adapter.py) when
    it is on disk, so a pristine twin answers seeded knowledge and defers on
    unknowns from turn one. Fall back to the untrained hot-swap stub
    (data/demo-dev/adapters/stub) when Shibasuke has not been fetched. An
    explicit TWIN_ADAPTER_PATH_DEMO_DEV env var and the persisted
    active-adapter pointer both still override this floor.
    """
    base = os.path.join(get_data_dir(), "demo-dev", "adapters")
    shibasuke = os.path.join(base, "shibasuke-v1")
    if os.path.isfile(os.path.join(shibasuke, "adapter_model.safetensors")):
        return shibasuke
    return os.path.join(base, "stub")


def _discover_adapter_paths() -> dict[str, str]:
    """Build {dev_id: adapter_dir} from TWIN_ADAPTER_PATH_{DEV_ID} env vars,
    defaulting demo-dev to its floor adapter (Shibasuke V1 if fetched, else the
    untrained stub — see _demo_dev_default_adapter)."""
    paths: dict[str, str] = {}
    prefix = "TWIN_ADAPTER_PATH_"
    for key, val in os.environ.items():
        if key.startswith(prefix) and val:
            dev_id = key[len(prefix):].lower().replace("_", "-")
            paths[dev_id] = val
    if "demo-dev" not in paths:
        paths["demo-dev"] = _demo_dev_default_adapter()
    # Prefer the persisted active-adapter pointer (the newest version activated
    # by complete_job) over the static env default, so a restart keeps serving
    # the freshest trained adapter instead of reverting to the boot default.
    try:
        from storage.provider import get_store

        store = get_store()
        for dev_id in list(paths):
            active = store.get_active_adapter(dev_id)
            if active:
                paths[dev_id] = active
    except Exception:  # noqa: BLE001 - pointer is an optimization; env is the floor
        pass
    return paths


base_model_id = _resolve_base_model_id()
adapter_paths = _discover_adapter_paths()

missing = {d: p for d, p in adapter_paths.items() if not os.path.isdir(p)}
if missing:
    raise RuntimeError(
        "TwinAdapterServer cannot start — missing adapter dir(s): "
        f"{missing}. Fetch the demo-dev initial adapter once with: "
        "python bootstrap_adapter.py (downloads Shibasuke V1), or create the "
        "untrained hot-swap stub with: python -m twin.make_stub_adapter "
        "(or point TWIN_ADAPTER_PATH_{DEV_ID} at an existing adapter dir)."
    )

# Anti-circular-import wiring: routers -> capture.inference -> (MODEL, TOKENIZER)
# set below; inference.py never imports main.
import capture.inference as _capture_inference
# vLLM serving engine (quick task 260723-5sn, TWIN_SERVE_ENGINE=vllm): a
# killable `vllm serve` sidecar managed by build_twin_server/unload_twin_model
# below. Reuses capture.inference._serve_engine's TWIN_SERVE_ENGINE read (one
# env-read idiom, no duplicate helper).
import capture.vllm_engine as _vllm
# vllm-only background watchdog (quick task 260723-er0): auto-respawns a
# crashed sidecar within ~a minute even with zero live traffic.
import threading

_serve_engine = _capture_inference._serve_engine

_vllm_watchdog_thread: threading.Thread | None = None
_vllm_watchdog_stop = threading.Event()


def _vllm_health_interval() -> float:
    """Read TWIN_VLLM_HEALTH_INTERVAL (seconds between watchdog ticks),
    default 20.0. Same os.environ.get + parse-with-safe-fallback idiom used
    throughout this codebase's TWIN_* env knobs."""
    raw = os.environ.get("TWIN_VLLM_HEALTH_INTERVAL", "20")
    try:
        return float(raw)
    except ValueError:
        return 20.0


def _vllm_watchdog_loop() -> None:
    """Runs on a daemon thread while TWIN_SERVE_ENGINE=vllm: every
    TWIN_VLLM_HEALTH_INTERVAL seconds, ensure the sidecar is healthy --
    unless a training run has it intentionally offloaded (twin.is_training()
    -- unload_twin_model()/vllm_engine.kill() ran on purpose to free the GPU
    for GRPO). This closes the zero-traffic gap left by the generate_text-
    triggered recovery: a crashed sidecar with no incoming requests would
    otherwise sit dead until the next request arrives. The Event-based wait
    (rather than time.sleep) lets _stop_vllm_watchdog() interrupt it
    immediately on shutdown instead of waiting out a full interval."""
    while not _vllm_watchdog_stop.wait(_vllm_health_interval()):
        if _twin.is_training():
            continue
        try:
            _vllm.ensure_healthy()
        except Exception as exc:  # noqa: BLE001 - a failed respawn attempt must not kill the watchdog thread
            print(f"[vllm] watchdog ensure_healthy failed: {type(exc).__name__}: {exc}", flush=True)


def _start_vllm_watchdog() -> None:
    """Start the watchdog daemon thread. transformers mode never starts it
    (early-return). Safe to call repeatedly (e.g. reload_twin_model() calls
    build_twin_server() again after a training run) -- a second thread is
    never started while one is already alive."""
    global _vllm_watchdog_thread
    if _serve_engine() != "vllm":
        return
    if _vllm_watchdog_thread is not None and _vllm_watchdog_thread.is_alive():
        return
    _vllm_watchdog_stop.clear()
    _vllm_watchdog_thread = threading.Thread(
        target=_vllm_watchdog_loop, name="vllm-watchdog", daemon=True
    )
    _vllm_watchdog_thread.start()
    print(
        f"[vllm] watchdog started (interval={_vllm_health_interval()}s)",
        flush=True,
    )


def _stop_vllm_watchdog() -> None:
    """Stop and join the watchdog thread before killing the sidecar it
    monitors, so it can never race a respawn against the kill (must be
    called BEFORE _vllm.kill() at shutdown and before unload_twin_model()'s
    kill()). Safe/no-op when the watchdog was never started."""
    _vllm_watchdog_stop.set()
    if _vllm_watchdog_thread is not None and _vllm_watchdog_thread.is_alive():
        _vllm_watchdog_thread.join(timeout=5.0)
    print("[vllm] watchdog stopped", flush=True)


def _build_base_model():
    """Load the base SmolLM3-3B once (4-bit QLoRA on CUDA, else dtype+device).
    Factored out so the model can be REBUILT after unload_twin_model()."""
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        # device_map places the quantized weights on the GPU.
        return AutoModelForCausalLM.from_pretrained(
            base_model_id, quantization_config=bnb_config, device_map=device
        )
    # MPS / CPU path: no bitsandbytes. Load the base in the chosen dtype and
    # move to device; TwinAdapterServer attaches the named LoRA adapters over it.
    m = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch_dtype, attn_implementation=attn_impl_for_device(device)
    )
    return m.to(device)


def build_twin_server():
    """(Re)build the shared TwinAdapterServer from the CURRENT env adapter
    paths and wire it into twin.SERVER + capture.inference. Called once at
    startup and again by reload_twin_model() after a training run.

    One shared server: base loaded once, N named adapters, hot-swap by dev_id.
    The underlying multi-adapter PeftModel is the model capture.inference
    drives; set_adapter (inside TwinAdapterServer.invoke) selects which
    developer answers.

    vLLM mode (TWIN_SERVE_ENGINE=vllm, quick task 260723-5sn): skips the
    transformers base-model load entirely -- the vllm_engine sidecar owns
    the base model + LoRA residency instead. `model`/capture.inference.MODEL
    stay None (generation goes through the sidecar's HTTP API); TOKENIZER
    stays set (cheap, CPU-only) since capture.inference still renders the
    prompt itself. reload = spawn() + re-load every discovered adapter, so
    reload_twin_model() (== build_twin_server()) is also the vllm "reload"
    step of the offload/reload lifecycle."""
    global twin_server, model
    adapter_paths = _discover_adapter_paths()

    if _serve_engine() == "vllm":
        server = TwinAdapterServer(
            None, tokenizer, adapter_paths, checkpoint=checkpoint, engine="vllm"
        )
        _twin.set_server(server)
        twin_server = server
        model = None
        _capture_inference.MODEL = None
        _capture_inference.TOKENIZER = tokenizer
        _vllm.spawn(base_model_id)
        for dev_id, path in adapter_paths.items():
            _vllm.load_lora(dev_id, path)
        _start_vllm_watchdog()
        return server

    server = TwinAdapterServer(
        _build_base_model(), tokenizer, adapter_paths, checkpoint=checkpoint
    )
    _twin.set_server(server)
    twin_server = server
    model = server.model
    model.eval()
    _capture_inference.MODEL = model
    _capture_inference.TOKENIZER = tokenizer
    return server


def unload_twin_model():
    """Free the serving model's GPU memory before a training run so the
    training subprocess gets the whole GPU (single-box: training and serving
    share one GPU). While unloaded, request handlers gate on twin.is_training()
    and reply "Training in progress. Please wait..." instead of touching the
    absent model. Idempotent. reload_twin_model() is its complement.

    vLLM mode: the guaranteed-teardown path is a subprocess group-kill
    (vllm_engine.kill(), SIGTERM->SIGKILL), not a PeftModel unload +
    torch.cuda.empty_cache() -- that path never ran a PeftModel to begin
    with. kill() is itself idempotent (no-op when nothing is running)."""
    global model
    if _serve_engine() == "vllm":
        _vllm.kill()
        _capture_inference.MODEL = None
        model = None
        return

    _capture_inference.MODEL = None
    model = None
    server = _twin.SERVER
    if server is not None:
        server.unload()
    import gc

    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - freeing cache is best-effort
        pass


def reload_twin_model():
    """Rebuild the serving model after a training run — picks up the freshest
    activated adapter via the env paths. Complement of unload_twin_model()."""
    return build_twin_server()


twin_server = None
model = None
build_twin_server()


@app.on_event("shutdown")
def _shutdown_vllm_sidecar():
    """Kill the vllm sidecar (if running) on backend shutdown/restart so a
    restart never orphans it holding GPU memory (RESEARCH Pitfall 6 / the
    previously observed stray-process leak, T-vllm-03). No-op in
    transformers mode and no-op if no sidecar is running (vllm_engine.kill()
    is idempotent).

    Stops+joins the watchdog FIRST (quick task 260723-er0) so it cannot
    race a respawn against the kill() below."""
    if _serve_engine() == "vllm":
        _stop_vllm_watchdog()
        _vllm.kill()

# torch_dtype = torch.float16 if device != "cpu" else torch.float32
#
# repo_id = "parler-tts/parler_tts_mini_v0.1"
#
# jenny_repo_id = "ylacombe/parler-tts-mini-jenny-30H"
#
# model = ParlerTTSForConditionalGeneration.from_pretrained(
#     jenny_repo_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True
# ).to(device)
#
# tokenizer = AutoTokenizer.from_pretrained(repo_id)
# feature_extractor = AutoFeatureExtractor.from_pretrained(repo_id)
#
# sampling_rate = model.audio_encoder.config.sampling_rate
# frame_rate = model.audio_encoder.config.frame_rate

# device = "cuda:0" if torch.cuda.is_available() else "cpu"
#
# model = ParlerTTSForConditionalGeneration.from_pretrained("parler-tts/parler-tts-mini-v1.1").to(device)
# tokenizer = AutoTokenizer.from_pretrained("parler-tts/parler-tts-mini-v1.1")
# description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
#
# prompt = "Hey, how are you doing today?"
# description = "Jon's voice is monotone yet slightly fast in delivery, with a very close recording that almost has no background noise."
#
# input_ids = description_tokenizer(description, return_tensors="pt").input_ids.to(device)
# prompt_input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
#
# generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
# audio_arr = generation.cpu().numpy().squeeze()
# sf.write("parler_tts_out.wav", audio_arr, model.config.sampling_rate)

_HAS_SAY = shutil.which("say") is not None


def _macos_say_wav(text, voice=None, rate=None):
    """Synthesize `text` to 24kHz mono 16-bit WAV bytes via macOS `say`.

    Clean and artifact-free (unlike the tiny KittenTTS model, whose trailing
    noise burst cannot be reliably separated from real speech). `voice` is any
    installed `say -v ?` voice (Samantha, Ava, Daniel, ...); an invalid voice
    falls back to the system default. `rate` is words-per-minute (optional).
    """
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    base = ["say", "-o", out, "--data-format=LEI16@24000"]
    if rate:
        base += ["-r", str(rate)]
    try:
        subprocess.run(base + (["-v", voice] if voice else []) + [text],
                       check=True, capture_output=True)
    except Exception:
        # Invalid voice or other failure — retry with the system default voice.
        subprocess.run(base + [text], check=True, capture_output=True)
    try:
        with open(out, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


def _inworld_tts_wav(text, voice=None, model=None, sample_rate=24000):
    """Synthesize `text` to WAV bytes via the Inworld TTS REST API.

    The 'upper-bound' twin voice (hackathon): natural, low-latency Inworld
    TTS, so the departed developer's twin speaks in a real human-quality
    voice instead of the local `say`/KittenTTS fallback.

    POST https://api.inworld.ai/tts/v1/voice
      Authorization: Basic <INWORLD_API_KEY>   (base64 key, used verbatim)
      body: {text, voiceId, modelId, audioConfig:{audioEncoding, sampleRateHertz}}
      resp: {audioContent: <base64 WAV>}       (LINEAR16 includes WAV headers)

    Env:
      INWORLD_API_KEY      required (base64 key from platform.inworld.ai)
      TWIN_INWORLD_VOICE   voice id (default 'Ashley'); TWIN_TTS_VOICE overrides
      TWIN_INWORLD_MODEL   model id (default 'inworld-tts-2')
    Raises on any failure so the caller can fall back to a local engine.
    """
    import httpx

    key = os.environ.get("INWORLD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("INWORLD_API_KEY is not set")
    voice = voice or os.environ.get("TWIN_INWORLD_VOICE", "Ashley")
    model = model or os.environ.get("TWIN_INWORLD_MODEL", "inworld-tts-2")
    resp = httpx.post(
        "https://api.inworld.ai/tts/v1/voice",
        timeout=60.0,
        headers={"Authorization": f"Basic {key}", "Content-Type": "application/json"},
        json={
            # Cap the TTS input so a long answer isn't spoken half-way. Raised
            # from 2000 and made configurable — the previous 2000-char limit cut
            # off longer answers mid-sentence in the SPOKEN output.
            "text": text[:int(os.environ.get("TWIN_TTS_MAX_CHARS", "4000"))],
            "voiceId": voice,
            "modelId": model,
            "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": int(sample_rate)},
        },
    )
    resp.raise_for_status()
    audio_b64 = resp.json().get("audioContent")
    if not audio_b64:
        raise RuntimeError("Inworld TTS returned no audioContent")
    return base64.b64decode(audio_b64)


def _tenstorrent_tts_wav(text, voice=None, model=None):
    """Synthesize `text` to WAV bytes via Tenstorrent's OpenAI-compatible TTS.

    Runs InWorld's inworld-tts-2 model ON TENSTORRENT SILICON (the two-sponsor
    path): same natural voice, served on TT hardware.

    POST https://console.tenstorrent.com/v1/audio/speech
      Authorization: Bearer <TENSTORRENT_API_KEY>   (Console -> Inference -> API keys)
      body: {model, input, voice, response_format}
      resp: raw audio bytes (response_format=wav)

    Env:
      TENSTORRENT_API_KEY   required (sk-tt-... from the TT Console)
      TWIN_TT_TTS_VOICE     voice id (default 'Ashley'); TWIN_TTS_VOICE overrides
      TWIN_TT_TTS_MODEL     model id (default 'inworld-tts-2')
    Raises on any failure so the caller can fall back to another engine.
    """
    import httpx

    key = os.environ.get("TENSTORRENT_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TENSTORRENT_API_KEY is not set")
    voice = voice or os.environ.get("TWIN_TT_TTS_VOICE", "Ashley")
    model = model or os.environ.get("TWIN_TT_TTS_MODEL", "inworld-tts-2")
    base = os.environ.get("TWIN_TT_TTS_BASE_URL", "https://console.tenstorrent.com/v1").rstrip("/")
    resp = httpx.post(
        f"{base}/audio/speech",
        timeout=90.0,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "input": text[:900], "voice": voice, "response_format": "wav"},
    )
    resp.raise_for_status()
    audio = resp.content
    if not audio or len(audio) < 44:  # < a bare WAV header
        raise RuntimeError("Tenstorrent TTS returned no audio")
    return audio


def _voxtral_tts_wav(text, voice=None, model=None):
    """Synthesize `text` to WAV bytes via Mistral's hosted Voxtral TTS API.

    The preferred cloned twin voice (once a voice profile exists — see
    `voxtral_clone_voice.py`): natural, hosted TTS with `voice_id`-based
    cloning, ranked above InWorld in the AUTO ladder.

    POST https://api.mistral.ai/v1/audio/speech
      Authorization: Bearer <MISTRAL_API_KEY>
      Content-Type: application/json
      body: {model, input, voice_id?, response_format}
      resp: {"audio_data": <base64 audio>}

    Env:
      MISTRAL_API_KEY          required
      TWIN_VOXTRAL_TTS_MODEL   model id (default 'voxtral-mini-tts-2603')
      TWIN_VOXTRAL_VOICE_ID    cloned voice id; TWIN_TTS_VOICE overrides
      TWIN_TTS_MAX_CHARS       input truncation length (default 4000)
    Raises on any failure so the caller can fall back to another engine.
    """
    import httpx

    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set")
    model = model or os.environ.get("TWIN_VOXTRAL_TTS_MODEL", "voxtral-mini-tts-2603")
    voice = voice or os.environ.get("TWIN_VOXTRAL_VOICE_ID")
    body = {
        "model": model,
        "input": text[:int(os.environ.get("TWIN_TTS_MAX_CHARS", "4000"))],
        "response_format": "wav",
    }
    if not voice:
        # There is NO preset fallback: with neither voice_id nor ref_audio the
        # API answers 400 "Either ref_audio or voice must be provided".
        # Raising here turns an unconfigured voice into an actionable message
        # in the WARN line _synthesize_tts prints before degrading, instead of
        # a bare HTTPStatusError from a request that could never succeed.
        raise RuntimeError(
            "Voxtral TTS needs a voice: set TWIN_VOXTRAL_VOICE_ID (mint one with "
            "voxtral_clone_voice.py) or TWIN_TTS_VOICE"
        )
    body["voice_id"] = voice
    resp = httpx.post(
        "https://api.mistral.ai/v1/audio/speech",
        timeout=60.0,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=body,
    )
    resp.raise_for_status()
    audio_b64 = resp.json().get("audio_data")
    if not audio_b64:
        raise RuntimeError("Voxtral TTS returned no audio_data")
    audio = base64.b64decode(audio_b64)
    if not audio or len(audio) < 44:  # < a bare WAV header
        raise RuntimeError("Voxtral TTS returned no audio")
    return audio


def _voxtral_stt_text(file_path):
    """Transcribe the WAV at `file_path` via Mistral's hosted Voxtral STT API.

    POST https://api.mistral.ai/v1/audio/transcriptions
      Authorization: Bearer <MISTRAL_API_KEY>   (multipart; no explicit
        Content-Type so httpx sets the boundary itself)
      fields: model=voxtral-mini-latest, file=@audio.wav,
              context_bias=<repeated form fields, optional>
      resp: {"text": ...} or {"segments": [{"text": ...}, ...]}

    Env:
      MISTRAL_API_KEY            required
      TWIN_VOXTRAL_STT_MODEL     model id (default 'voxtral-mini-latest')
      TWIN_VOXTRAL_CONTEXT_BIAS  comma-separated term list steering spelling
                                 of project identifiers (default a short
                                 in-code list); capped at 100 items

    The multipart encoding of `context_bias` is VERIFIED live (2026-09-07),
    not assumed: transcribing identical identifier-heavy audio under three
    bias lists gave three different transcripts -- unbiased mangles the terms
    ("lower adapter", "GLPO", "smaller entry", "Foxtrot"), the correct list
    recovers them (LoRA, GRPO, SmolLM3, Voxtral), and a deliberately WRONG
    list bends every term to the planted misspellings. That last arm is the
    proof: an API silently ignoring an unknown form field could not produce
    it. Biasing is not guaranteed per-term, though -- "tsuin" still lost to
    "easily" while on the correct list.

    The 4xx retry below is LOAD-BEARING, not hypothetical: despite the docs
    offering "words or phrases", a bias list containing any MULTI-WORD entry
    ("the twin") is rejected with a reproducible HTTP 400, while the same list
    with single words only returns 200. Without the retry, one careless phrase
    in TWIN_VOXTRAL_CONTEXT_BIAS would cost the whole transcript instead of a
    little spelling accuracy. Keep bias terms to single tokens.

    Bias is also not free: it can INJECT a listed term where it does not
    belong. Adding the common word "twin" to the list turned "full
    fine-tuning" into "full fine twin". Prefer distinctive identifiers over
    ordinary English words. Raises RuntimeError on missing key or empty
    transcript.
    """
    import httpx

    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set")
    model = os.environ.get("TWIN_VOXTRAL_STT_MODEL", "voxtral-mini-latest")

    # Terms are here because ASR demonstrably mangles them: a live round trip
    # heard "PPO" as "PTO" while it was off this list, and an unbiased pass
    # turned LoRA/GRPO/SmolLM3 into "lower"/"GLPO"/"smaller entry".
    default_bias = ["tsuin", "LoRA", "QLoRA", "GRPO", "PPO", "DPO", "RLPF", "RLVR",
                     "SmolLM3", "vLLM", "BaseProtocol", "SND_0x08_START",
                     "Voxtral", "KittenTTS"]
    raw_bias = os.environ.get("TWIN_VOXTRAL_CONTEXT_BIAS")
    if raw_bias is not None:
        bias_terms = [t.strip() for t in raw_bias.split(",") if t.strip()]
    else:
        bias_terms = default_bias
    bias_terms = bias_terms[:100]

    url = "https://api.mistral.ai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {key}"}

    def _post(include_bias):
        with open(file_path, "rb") as fh:
            data = {"model": model}
            if include_bias and bias_terms:
                data["context_bias"] = bias_terms
            return httpx.post(
                url,
                timeout=60.0,
                headers=headers,
                files={"file": ("audio.wav", fh, "audio/wav")},
                data=data,
            )

    resp = _post(include_bias=True)
    if 400 <= resp.status_code < 500 and bias_terms:
        print(f"WARN: Voxtral STT rejected context_bias ({resp.status_code}); "
              f"retrying without it.")
        resp = _post(include_bias=False)
    resp.raise_for_status()

    result = resp.json()
    text = result.get("text")
    if not text:
        segments = result.get("segments") or []
        text = " ".join(seg.get("text", "") for seg in segments).strip()
    if not text or not str(text).strip():
        raise RuntimeError("Voxtral STT returned no text")
    return text


# --- Bark: local, Japanese-capable TTS (cross-platform) -----------------------
# Rides the already-core transformers/torch stack (BarkModel/AutoProcessor are
# imported above) — NO new pip dependency. Ships ten Japanese speaker presets
# (v2/ja_speaker_0..9). The model (~2 GB for suno/bark-small) is loaded lazily on
# first use and cached, so the server still boots when it cannot be fetched.
# Env: TWIN_BARK_MODEL (default suno/bark-small), TWIN_BARK_VOICE (default
# v2/ja_speaker_0). Slow on CPU (seconds per sentence): a local fallback, not a
# snappy voice.
import time as _bark_time

# "failed_until" is a monotonic deadline: 0 = not failed, inf = latched for good
# (deterministic error), otherwise a short cool-down after a transient/network
# error so even a forced TWIN_TTS_ENGINE=bark retries instead of staying dead
# until restart. `_BARK_LOCK` serialises model loading (concurrent requests must
# not double-load a multi-GB model); `_BARK_GEN_LOCK` serialises generate().
_BARK_CACHE = {"loaded": None, "failed_until": 0.0}
_BARK_LOCK = threading.Lock()
_BARK_GEN_LOCK = threading.Lock()
# espeak/phonemizer (KittenTTS) keep process-global state that is not thread-safe,
# and asyncio.to_thread(_synthesize_tts) can now run engines concurrently. Serialise
# the local non-Bark engines (WR-06).
_TTS_LOCAL_LOCK = threading.Lock()
_BARK_TRANSIENT_COOLDOWN_S = 30.0
_BARK_CHUNK_CHARS = 150  # Bark garbles/truncates past ~13 s of audio per call


def _bark_failed():
    return _bark_time.monotonic() < _BARK_CACHE["failed_until"]


def _bark_is_transient(exc):
    """True only for genuine network failures (worth a cool-down + retry);
    False -- i.e. latch permanently -- for everything else.

    WR-06: classify by exception TYPE, never by digits/substrings in the message.
    A CUDA OOM ("Tried to allocate 502.00 MiB ...") used to match "502" and so was
    retried forever, reloading a multi-GB model each time."""
    import errno as _errno

    # Deterministic: never retry (OOM, shape/dtype errors, bad model, ...).
    try:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return False
    except AttributeError:
        pass
    if isinstance(exc, (MemoryError, RuntimeError)):
        return False

    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import requests
        if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
            return True
    except Exception:
        pass
    try:
        from huggingface_hub.utils import HfHubHTTPError
        if isinstance(exc, HfHubHTTPError):
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return isinstance(status, int) and 500 <= status <= 599
    except Exception:
        pass
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in {
        _errno.ECONNREFUSED, _errno.ECONNRESET, _errno.ETIMEDOUT,
        _errno.EHOSTUNREACH, _errno.ENETUNREACH,
    }:
        return True

    # Narrow fallback on clearly-network WORDS only (no bare status digits), and
    # never for an out-of-memory message.
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda" in msg:
        return False
    return any(k in msg for k in ("connect", "resolve", "timed out", "offline", "network"))


def _bark_model_id():
    return os.environ.get("TWIN_BARK_MODEL", "").strip() or "suno/bark-small"


_BARK_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _bark_cached_locally():
    """True when the Bark WEIGHTS are already on disk (or TWIN_BARK_MODEL is a
    local directory holding them). A config.json alone is not enough: a partial
    fetch (config present, weights missing) would make `auto` trigger a surprise
    multi-GB download. Voice-preset .npz files are fetched lazily by the
    processor and are not probed here. Forcing TWIN_TTS_ENGINE=bark still
    downloads."""
    mid = _bark_model_id()
    try:
        if os.path.isdir(mid):
            return any(os.path.isfile(os.path.join(mid, f)) for f in _BARK_WEIGHT_FILES)
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(mid, "config.json"), str):
            return False
        return any(isinstance(try_to_load_from_cache(mid, f), str) for f in _BARK_WEIGHT_FILES)
    except Exception:  # noqa: BLE001 - treat any probe failure as "not available"
        return False


def _load_bark():
    """Lazily load and cache (processor, model, device), serialised by a lock.
    Raises on failure. A deterministic failure latches; a transient (network)
    failure only cools down for _BARK_TRANSIENT_COOLDOWN_S so it can retry."""
    with _BARK_LOCK:
        if _bark_failed():
            raise RuntimeError("Bark TTS unavailable (model failed to load earlier)")
        if _BARK_CACHE["loaded"] is None:
            try:
                mid = _bark_model_id()
                processor = AutoProcessor.from_pretrained(mid)
                model = BarkModel.from_pretrained(mid)
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                _BARK_CACHE["loaded"] = (processor, model.to(dev), dev)
            except Exception as exc:
                _BARK_CACHE["failed_until"] = (
                    _bark_time.monotonic() + _BARK_TRANSIENT_COOLDOWN_S
                    if _bark_is_transient(exc) else float("inf")
                )
                raise
        return _BARK_CACHE["loaded"]


def _bark_split_text(text, limit=_BARK_CHUNK_CHARS):
    """Split into sentence-ish chunks of <= `limit` chars (Japanese and English
    terminators), so each Bark call stays inside its ~13 s window."""
    text = (text or "").strip()
    if not text:
        return []
    sentences = [x.strip() for x in
                 re.split(r"(?<=[。！？!?…])\s*|(?<=[.])\s+|\n+", text) if x and x.strip()]
    pieces = []
    for sent in sentences:
        while len(sent) > limit:
            cut = max(sent.rfind(c, 0, limit) for c in ("、", "，", ",", " ", "　"))
            cut = cut + 1 if cut > 0 else limit
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            pieces.append(sent)
    chunks, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > limit:
            chunks.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip() if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def _bark_tts_wav(text, voice=None):
    """Synthesize `text` with Bark (Japanese presets by default). Long text is
    split into sentence chunks, each synthesised separately, and the audio is
    concatenated before encoding so full replies render."""
    processor, model, dev = _load_bark()
    preset = voice if (voice and str(voice).startswith("v2/")) else \
        (os.environ.get("TWIN_BARK_VOICE", "").strip() or "v2/ja_speaker_0")
    sr = int(getattr(getattr(model, "generation_config", None), "sample_rate", None) or 24000)
    chunks = _bark_split_text(text) or [str(text)]
    segments = []
    for chunk in chunks:
        inputs = processor(chunk, voice_preset=preset)
        if hasattr(inputs, "to"):
            inputs = inputs.to(dev)
        with _BARK_GEN_LOCK, torch.no_grad():
            audio = model.generate(**inputs)
        segments.append(audio.cpu().numpy().squeeze())
        segments.append(np.zeros(int(sr * 0.12), dtype=segments[-1].dtype))  # short pause
    arr = np.concatenate(segments[:-1]) if len(segments) > 1 else segments[0]
    return numpy_to_mp3_bytes(arr, sampling_rate=sr)


def _synthesize_tts(text):
    """Resolve the configured TTS engine and return audio bytes (WAV).

    Cross-platform, configurable via env:
      TWIN_TTS_ENGINE : auto (default) | tenstorrent | voxtral | inworld | say | bark | kitten
        - auto       : Tenstorrent (InWorld voice on TT) if TENSTORRENT_API_KEY
                       is set, else Voxtral (Mistral, cloned voice) if
                       MISTRAL_API_KEY is set, else Inworld direct if
                       INWORLD_API_KEY, else macOS `say` if available, else
                       Bark (local Japanese-capable, only if its weights are
                       already cached), else KittenTTS (the fallback)
        - tenstorrent: force TT-hosted inworld-tts-2 (falls back voxtral->inworld->say->kitten)
        - voxtral    : force Voxtral (Mistral) direct (falls back to inworld/say/kitten)
        - inworld    : force Inworld direct (falls back to say/kitten on failure)
        - say        : force `say` (falls back to KittenTTS if `say` is unavailable)
        - bark       : force Bark (local Japanese presets; falls back to say/KittenTTS on failure)
        - kitten     : force KittenTTS on any platform
      Voice: TWIN_TT_TTS_VOICE / TWIN_VOXTRAL_VOICE_ID / TWIN_INWORLD_VOICE
             (default Ashley for TT/InWorld) for the tenstorrent/voxtral/inworld
             engines; TWIN_SAY_VOICE (default Samantha) for `say`;
             TWIN_BARK_VOICE (default v2/ja_speaker_0) / TWIN_BARK_MODEL
             (default suno/bark-small) for `bark`;
             TWIN_KITTEN_VOICE (default expr-voice-5-f) for `kitten`.
             For Japanese on macOS set TWIN_SAY_VOICE=Kyoko (no code change).
             TWIN_TTS_VOICE, if set, overrides the active engine's voice.
    """
    pref = os.environ.get("TWIN_TTS_ENGINE", "auto").strip().lower()
    # Paid voice engines are OFF BY DEFAULT (limited hackathon credits): the
    # AUTO path only picks InWorld/Tenstorrent/Voxtral when the integration is
    # explicitly enabled (TWIN_ENABLE_INWORLD / TWIN_ENABLE_TENSTORRENT /
    # TWIN_ENABLE_VOXTRAL / the master TWIN_ENABLE_PAID_APIS) AND its key is
    # set — otherwise it degrades to the free local engine (`say` / KittenTTS).
    # An explicit TWIN_TTS_ENGINE=inworld/tenstorrent/voxtral still forces that
    # engine (deliberate opt-in) if the key exists.
    from capture import config as _cfg
    _has_tt = (bool(os.environ.get("TENSTORRENT_API_KEY", "").strip())
               and _cfg.integration_enabled("tenstorrent"))
    _has_voxtral = (bool(os.environ.get("MISTRAL_API_KEY", "").strip())
                    and _cfg.integration_enabled("voxtral"))
    _has_inworld = (bool(os.environ.get("INWORLD_API_KEY", "").strip())
                    and _cfg.integration_enabled("inworld"))
    if pref in ("tenstorrent", "tt"):
        engine = "tenstorrent"
    elif pref == "voxtral":
        engine = "voxtral"
    elif pref == "inworld":
        engine = "inworld"
    elif pref == "kitten":
        engine = "kitten"
    elif pref == "bark":
        engine = "bark"
    elif pref == "say":
        engine = "say" if _HAS_SAY else "kitten"
        if not _HAS_SAY:
            print("WARN: TWIN_TTS_ENGINE=say but `say` is unavailable; using KittenTTS.")
    else:  # auto — prefer TT-hosted InWorld voice, then Voxtral, then Inworld direct
        if _has_tt:
            engine = "tenstorrent"
        elif _has_voxtral:
            engine = "voxtral"
        elif _has_inworld:
            engine = "inworld"
        elif _HAS_SAY:
            engine = "say"
        elif not _bark_failed() and _bark_cached_locally():
            engine = "bark"   # local Japanese-capable voice, above the English-only kitten
        else:
            engine = "kitten"

    override = os.environ.get("TWIN_TTS_VOICE")

    if engine == "tenstorrent":
        try:
            return _tenstorrent_tts_wav(text, voice=override)
        except Exception as exc:  # noqa: BLE001 - degrade to Voxtral, then Inworld direct, then local
            _next = "voxtral" if _has_voxtral else ("inworld" if _has_inworld else ("say" if _HAS_SAY else "kitten"))
            print(f"WARN: Tenstorrent TTS failed ({type(exc).__name__}: {exc}); "
                  f"falling back to {_next}.")
            engine = _next

    if engine == "voxtral":
        try:
            return _voxtral_tts_wav(text, voice=override)
        except Exception as exc:  # noqa: BLE001 - degrade to Inworld direct, then local
            print(f"WARN: Voxtral TTS failed ({type(exc).__name__}: {exc}); "
                  f"falling back to {'inworld' if _has_inworld else ('say' if _HAS_SAY else 'kitten')}.")
            engine = "inworld" if _has_inworld else ("say" if _HAS_SAY else "kitten")

    if engine == "inworld":
        try:
            return _inworld_tts_wav(text, voice=override)
        except Exception as exc:  # noqa: BLE001 - degrade to a local engine
            print(f"WARN: Inworld TTS failed ({type(exc).__name__}: {exc}); "
                  f"falling back to {'say' if _HAS_SAY else 'kitten'}.")
            engine = "say" if _HAS_SAY else "kitten"

    if engine == "bark":
        try:
            return _bark_tts_wav(text, voice=override)
        except Exception as exc:  # noqa: BLE001 - degrade to a local engine (say preferred)
            print(f"WARN: Bark TTS failed ({type(exc).__name__}: {exc}); "
                  f"falling back to {'say' if _HAS_SAY else 'kitten'}.")
            engine = "say" if _HAS_SAY else "kitten"

    if engine == "say":
        # Non-Latin replies need a matching voice; an English `say` voice mangles
        # them (reads the characters as a stream of letter names, or spells out
        # Cyrillic). Auto-detect by script and pick the standard macOS voice for
        # each, overridable per env. Order matters:
        #   1. Hangul            -> Korean   (checked first; Korean may embed Hanja)
        #   2. Kana (hira/kata)  -> Japanese (kana is Japanese-only)
        #   3. Han ideographs    -> Chinese  (Han WITHOUT kana = Chinese, not JP)
        #   4. Cyrillic          -> Russian
        #   5. otherwise         -> the configured English/Latin voice
        # Defaults: Yuna / Kyoko / Tingting (zh_CN) / Milena (ru_RU). (Natural
        # Japanese almost always carries kana, so Han-only routing to Chinese is
        # safe; a rare all-kanji Japanese line is the known edge.)
        _t = str(text or "")
        if re.search(r'[가-힣㄰-㆏ᄀ-ᇿ]', _t):
            voice = os.environ.get("TWIN_SAY_VOICE_KO", "Yuna")
        elif re.search(r'[぀-ゟ゠-ヿｦ-ﾟ]', _t):
            voice = os.environ.get("TWIN_SAY_VOICE_JA", "Kyoko")
        elif re.search(r'[㐀-䶿一-鿿]', _t):
            voice = os.environ.get("TWIN_SAY_VOICE_ZH", "Tingting")
        elif re.search(r'[Ѐ-ӿ]', _t):
            voice = os.environ.get("TWIN_SAY_VOICE_RU", "Milena")
        else:
            voice = override or os.environ.get("TWIN_SAY_VOICE", "Samantha")
        return _macos_say_wav(text, voice=voice)

    # KittenTTS fallback (non-macOS, or forced via TWIN_TTS_ENGINE=kitten).
    if KittenTTS is None:
        raise RuntimeError(
            "TTS engine 'kitten' selected but kittentts is not installed. "
            "Install it: pip install -r requirements-voice.txt (plus espeak-ng)."
        )
    voice = override or os.environ.get("TWIN_KITTEN_VOICE", "expr-voice-5-f")
    if not str(voice).startswith("expr-voice"):
        voice = "expr-voice-5-f"   # override wasn't a valid KittenTTS voice
    with _TTS_LOCAL_LOCK:
        audio_array = _trim_trailing_tts_noise(KittenTTS().generate(text, voice=voice))
    return numpy_to_mp3_bytes(audio_array)


def _trim_trailing_tts_noise(audio, sr=24000, win_ms=25, thr_frac=0.12,
                             min_gap_ms=100, max_artifact_ms=400, artifact_peak_frac=0.35,
                             margin_ms=70, pad_ms=150):
    """Remove KittenTTS's trailing noise artifact, then add clean silence.

    KittenTTS often appends a short burst of noise AFTER the speech, separated
    from it by a silence gap (speech -> ~0.2s silence -> loud-ish burst -> end).
    A plain energy gate keeps the burst because it exceeds the threshold, so we
    detect the *pattern*: if the final voiced segment is short (<= max_artifact_ms)
    and preceded by a real silence gap (>= min_gap_ms), it's an artifact — cut it
    at the end of the real speech. Otherwise trim to the last voiced window.
    Either way, append `pad_ms` of clean silence so the last word isn't clipped.
    """
    w = max(1, int(sr * win_ms / 1000))
    if len(audio) < 4 * w:
        return audio
    n = (len(audio) - w) // w
    rms = np.array([np.sqrt(np.mean(audio[i * w:i * w + w] ** 2)) for i in range(n)])
    if rms.size == 0 or rms.max() == 0:
        return audio
    voiced = rms > thr_frac * rms.max()
    if not voiced.any():
        return audio
    last = int(np.where(voiced)[0][-1])
    seg_start = last
    while seg_start - 1 >= 0 and voiced[seg_start - 1]:
        seg_start -= 1
    j = seg_start - 1
    gap = 0
    while j >= 0 and not voiced[j]:
        gap += 1
        j -= 1
    seg_ms = (last - seg_start + 1) * win_ms
    gap_ms = gap * win_ms
    seg_peak = rms[seg_start:last + 1].max()
    # Only treat the trailing segment as a noise artifact if it is short,
    # gap-separated AND quiet. A real final word (e.g. "day") peaks near the clip
    # maximum; the noise burst stays low (~<=32%). Without the loudness check the
    # gate wrongly cut short-but-real final words after a natural pause.
    is_artifact = (j >= 0 and gap_ms >= min_gap_ms and seg_ms <= max_artifact_ms
                   and seg_peak <= artifact_peak_frac * rms.max())
    if is_artifact:
        end = (j + 1) * w + int(sr * margin_ms / 1000)   # drop trailing artifact
    else:
        end = (last + 1) * w + int(sr * margin_ms / 1000)
    end = min(len(audio), end)
    pad = np.zeros(int(sr * pad_ms / 1000), dtype=audio.dtype)
    return np.concatenate([audio[:end], pad])


def numpy_to_mp3_bytes(audio_array, sampling_rate=24000):
    # Normalize audio_array if it's floating-point
    if np.issubdtype(audio_array.dtype, np.floating):
        max_val = np.max(np.abs(audio_array))
        audio_array = (audio_array / max_val) * 32767  # Normalize to 16-bit range
        audio_array = audio_array.astype(np.int16)

    # Create an audio segment from the numpy array
    audio_segment = AudioSegment(
        audio_array.tobytes(),
        frame_rate=sampling_rate,
        sample_width=audio_array.dtype.itemsize,
        channels=1
    )

    # Export the audio segment to MP3 bytes - use a high bitrate to maximise quality
    mp3_io = io.BytesIO()
    audio_segment.export(mp3_io, format="wav", bitrate="320k")

    # Get the MP3 bytes
    mp3_bytes = mp3_io.getvalue()
    mp3_io.close()

    #gr.Info(f"Sample of length {round(audio_array.shape[0] / sampling_rate, 2)} seconds ready")
    #return audio_segment
    return mp3_bytes

# def bytes_to_mp3(mp3_io, sampling_rate=24000):
#     # Create an audio segment from the numpy array
#     audio_segment = AudioSegment(
#         mp3_io,
#         frame_rate=sampling_rate,
#         sample_width=audio_array.dtype.itemsize,
#         channels=1
#     )
#
#     audio_segment.export(mp3_io, format="wav", bitrate="320k")
#
#     # Get the MP3 bytes
#     mp3_bytes = mp3_io.getvalue()
#     mp3_io.close()
#
#     #gr.Info(f"Sample of length {round(audio_array.shape[0] / sampling_rate, 2)} seconds ready")
#     return audio_segment

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/synthesis_link")
#async def post(request: Request):
async def test():
    #data = await request.json()
    #msg = data['msg']
    msg = "こんにちは!!!"
    #read_response(msg)
    # pipe = pipeline("text-to-speech", model="suno/bark-small")
    # text = "[clears throat] This is a test ... and I just took a long pause."
    # output = pipe(msg)
    #
    # mp3_bytes = numpy_to_mp3(output["audio"], sampling_rate=output["sampling_rate"])
    # #play(mp3_bytes)
    # print("sampling_rate", output["sampling_rate"])

    processor = AutoProcessor.from_pretrained("suno/bark")
    model = BarkModel.from_pretrained("suno/bark")

    voice_preset = "v2/ja_speaker_0"

    inputs = processor("Hello, my name is ada", voice_preset=voice_preset)

    audio_array = model.generate(**inputs)
    audio_array = audio_array.cpu().numpy().squeeze()

    audio_bytes = numpy_to_mp3(audio_array)

    play(audio_bytes)



class SynthesizePost(BaseModel):
    msg: str

@app.post("/synthesize3/")
async def synthesize3(request: Request):
    post = await request.json();
    print(post)
    msg = post["msg"]

    if msg.startswith('"'):
        msg = msg[1:-1]
        print(f"Striped: {msg}")
    else:
        print(f"Not quoted: {msg}")

    if msg.startswith("I'm"):
        msg = msg.replace("I'm", "I am")
        print(f"Replaced: {msg}")

    device = "mps"

    model = ParlerTTSForConditionalGeneration.from_pretrained("2121-8/japanese-parler-tts-mini").to(device)
    prompt_tokenizer = AutoTokenizer.from_pretrained("2121-8/japanese-parler-tts-mini", subfolder="prompt_tokenizer")
    description_tokenizer = AutoTokenizer.from_pretrained("2121-8/japanese-parler-tts-mini", subfolder="description_tokenizer")

    prompt = msg
    description = "A female speaker with a slightly high-pitched voice delivers her words at a moderate speed with a quite monotone tone in a confined environment, resulting in a quite clear audio recording."


    prompt = add_ruby(prompt)
    input_ids = description_tokenizer(description, return_tensors="pt").input_ids.to(device)
    prompt_input_ids = prompt_tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)
    audio_arr = generation.cpu().numpy().squeeze()
    # sf.write("parler_tts_japanese_out.wav", audio_arr, model.config.sampling_rate)

    audio_bytes = numpy_to_mp3(audio_arr)

    play(audio_bytes)


    # available_voices : ['Bella', 'Jasper', 'Luna', 'Bruno', 'Rosie', 'Hugo', 'Kiki', 'Leo']

    # Save the audio
    # import soundfile as sf
    # sf.write('output.wav', audio, 24000)


    return msg

@app.post("/synthesize0/")
async def synthesize0(request: Request):
    post = await request.json();
    print(post)
    msg = post["msg"]

    if msg.startswith('"'):
        msg = msg[1:-1]
        print(f"Striped: {msg}")
    else:
        print(f"Not quoted: {msg}")

    if msg.startswith("I'm"):
        msg = msg.replace("I'm", "I am")
        print(f"Replaced: {msg}")

    processor = AutoProcessor.from_pretrained("suno/bark-small")
    model = BarkModel.from_pretrained("suno/bark-small")

    #0, 1, 3
    voice_preset = "v2/ja_speaker_0"

    inputs = processor(msg, voice_preset=voice_preset)

    audio_array = model.generate(**inputs)
    audio_array = audio_array.cpu().numpy().squeeze()

    audio_bytes = numpy_to_mp3(audio_array)

    play(audio_bytes)

    return msg

@app.post("/synthesize/")
async def synthesize(request: Request, _sec: None = Depends(require_secret)):
    post = await request.json();
    print(post)
    msg = post["msg"]

    if msg.startswith('"'):
        msg = msg[1:-1]
        print(f"Striped: {msg}")
    else:
        print(f"Not quoted: {msg}")

    if msg.startswith("I'm"):
        msg = msg.replace("I'm", "I am")
        print(f"Replaced: {msg}")

    # processor = AutoProcessor.from_pretrained("suno/bark-small")
    # model = BarkModel.from_pretrained("suno/bark-small")
    #
    # #0, 1, 3
    # voice_preset = "v2/ja_speaker_0"
    #
    # inputs = processor(msg, voice_preset=voice_preset)
    #
    # audio_array = model.generate(**inputs)
    # audio_array = audio_array.cpu().numpy().squeeze()
    #
    # audio_bytes = numpy_to_mp3(audio_array)
    #
    # play(audio_bytes)

    # Installed kittentts API: KittenTTS() downloads/loads the default model
    # (older code passed a model *name*, which this version treats as a file
    # path). This model has no named voices like 'Kiki' — only 8 expr voices:
    #   expr-voice-{2,3,4,5}-{m,f}. Pick via TWIN_TTS_VOICE (default expr-voice-5-f).
    # Configurable, cross-platform TTS: macOS `say` by default, KittenTTS
    # fallback off-macOS. Engine + voice are env-driven (see _synthesize_tts).
    # Off the event loop: the multi-GB Bark load + generate would otherwise stall
    # every other request (WR-06).
    audio_bytes = await asyncio.to_thread(_synthesize_tts, msg)

    #play(audio_bytes)

    # available_voices : ['Bella', 'Jasper', 'Luna', 'Bruno', 'Rosie', 'Hugo', 'Kiki', 'Leo']

    # Save the audio
    # import soundfile as sf
    # sf.write('output.wav', audio, 24000)

    audio_str = base64.b64encode(audio_bytes)

    return {"audio_str": audio_str}
    #return msg

    # from IPython.display import Audio
    # Audio(output["audio"], rate=output["sampling_rate"])

    # try:
    #     client = Client("mrfakename/MeloTTS")
    #     result = client.predict(
	# 	text=msg,
	# 	speaker="EN-US",
	# 	speed=1,
	# 	language="EN",
	# 	api_name="/synthesize"
	# 	)
    #     audio_link = "https://mrfakename-melotts.hf.space/file=" + result
    # except Exception as e:
    #     print(f"Error synthesizing: {e}")
    #     text_str = "Error synthesizing"
    #     return {"text": text_str}
    # return {"audio_link": audio_link}

# @spaces.GPU
# def read_response(answer):


    # play_steps_in_s = 2.0
    # play_steps = int(frame_rate * play_steps_in_s)
    #
    # description = "Jenny speaks at an average pace with a calm delivery in a very confined sounding environment with clear audio quality."
    # description_tokens = tokenizer(description, return_tensors="pt").to(device)
    #
    # streamer = ParlerTTSStreamer(model, device=device, play_steps=play_steps)
    # prompt = tokenizer(answer, return_tensors="pt").to(device)
    #
    # generation_kwargs = dict(
    #     input_ids=description_tokens.input_ids,
    #     prompt_input_ids=prompt.input_ids,
    #     streamer=streamer,
    #     do_sample=True,
    #     temperature=1.0,
    #     min_new_tokens=10,
    # )
    #
    # set_seed(42)
    # thread = Thread(target=model.generate, kwargs=generation_kwargs)
    # thread.start()
    #
    # for new_audio in streamer:
    #     print(f"Sample of length: {round(new_audio.shape[0] / sampling_rate, 2)} seconds")
    #     yield answer, numpy_to_mp3(new_audio, sampling_rate=sampling_rate)

@app.post("/transcribe")
async def transcribe(request: Request, _sec: None = Depends(require_secret)):
    data = await request.body();

    # print("##########")
    # print(len(data))
    # print("##########")

    buff = base64.b64decode(data)

    with tempfile.NamedTemporaryFile(mode='w+', delete=True) as named_tmp_file:
        file_path = named_tmp_file.name
        # named_tmp_file.write("This is a named temporary file.")
        # named_tmp_file.seek(0)
        # content = named_tmp_file.read()
        # print(f"Named temporary file content: {content}")
        print(f"Named temporary file path: {file_path}")

        sound_file = "my_file2.wav"

        with open(file_path, "wb") as binary_file:
            binary_file.write(buff)

        # NOTE: the upload used to be decoded here with pydub into a numpy
        # array and a torch tensor. Nothing ever read the result -- BOTH
        # engines transcribe from `file_path` -- so the only thing that decode
        # achieved was making /transcribe hard-depend on pydub. The import of
        # pydub is guarded (AudioSegment is None when it is missing), so on any
        # host without it this raised
        #   AttributeError: 'NoneType' object has no attribute 'from_file'
        # BEFORE engine selection ran, 500-ing the request even when the
        # selected engine needed neither pydub nor numpy. Observed live on a
        # machine where only pydub was absent.

        def _whisper_transcribe():
            if not _HAS_WHISPER:
                raise RuntimeError("whisper is not installed")
            model = whisper.load_model("small")
            # Language is configurable via TWIN_STT_LANGUAGE (default "en").
            # English is the default because Whisper auto-detect is unreliable on
            # accented/short English clips (mis-reads them as Malay/German/
            # gibberish). Set TWIN_STT_LANGUAGE=ja for Japanese voice input (or
            # "auto"/"" to let Whisper detect). Committed in-repo so redeploys of
            # main.py don't revert it.
            _lang = os.environ.get("TWIN_STT_LANGUAGE", "en").strip().lower()
            _kw = {} if _lang in ("", "auto") else {"language": _lang}
            result = model.transcribe(file_path, **_kw)
            return result["text"]

        # Engine selection. TWIN_STT_ENGINE: auto (default) | voxtral | whisper.
        # NOTE (data handling): when voxtral is selected, the captured audio
        # leaves this machine to a third party (Mistral) for transcription —
        # this is why the integration is gated OFF by default.
        from capture import config as _cfg
        stt_pref = os.environ.get("TWIN_STT_ENGINE", "auto").strip().lower()
        _has_voxtral_stt = (bool(os.environ.get("MISTRAL_API_KEY", "").strip())
                             and _cfg.integration_enabled("voxtral"))

        if stt_pref == "whisper":
            text_str = _whisper_transcribe()
        elif stt_pref == "voxtral" or (stt_pref == "auto" and _has_voxtral_stt):
            try:
                text_str = _voxtral_stt_text(file_path)
            except Exception as exc:  # noqa: BLE001 - degrade to whisper-small
                print(f"WARN: Voxtral STT failed ({type(exc).__name__}: {exc}); "
                      f"falling back to whisper-small.")
                if not _HAS_WHISPER:
                    raise RuntimeError(
                        f"Voxtral STT failed ({type(exc).__name__}: {exc}) and "
                        "whisper is not installed; no transcription engine available."
                    ) from exc
                text_str = _whisper_transcribe()
        else:
            text_str = _whisper_transcribe()

    # processor = WhisperProcessor.from_pretrained(model_id)
    # model = WhisperForConditionalGeneration.from_pretrained(model_id)
    # model.config.forced_decoder_ids = None
    #
    # input_features = processor(np_buff, 16000, return_tensors="pt").input_features
    #
    # # generate token ids
    # predicted_ids = model.generate(input_features)
    #
    # transcription =  processor.batch_decode(predicted_ids, skip_special_tokens=False)
    # text_str = transcription[0]

    # processor = AutoProcessor.from_pretrained(model_id)
    # model = WhisperForConditionalGeneration.from_pretrained(
    #     model_id,
    #     dtype=torch.float16,
    #     device_map="auto",
    #     attn_implementation="sdpa"
    # )
    #
    # input_features = processor(
    #     np_buff,
    #     sampling_rate=16000,
    #     return_tensors="pt"
    # ).input_features
    # input_features = input_features.to(model.device, dtype=torch.float16)
    #
    # predicted_ids = model.generate(input_features, cache_implementation="static")
    # transcription = processor.batch_decode(predicted_ids, skip_special_tokens=False)
    # text_str = transcription[0]

        # pipe = pipeline(
        #     "automatic-speech-recognition",
        #     model=model_id,
        #     chunk_length_s=30,
        #     device=device,
        # )
        # text_str = pipe(data, batch_size=8)["text"]

    # except Exception as e:
    #     print(f"Error transcribing: {e}")
    #     # text_str = "Error transcribing"
    #     text_str = f"Error transcribing: {e}"

    return {"text": text_str}
    #return [{"text": "FastAPI"}]
    #return {"text": "FastAPI"}

#################################
#assistant_memory = {"human": "The human's name is unknown.\nThe human's work is unknown.", "agent": "My name is Ada."}
# assistant_memory = {"user": "The human has a name.", "agent": "My name is Ada."}
assistant_memory = {"user": "", "assistant": "My name is Ada."}

if(os.path.exists('core_memory.json')):
    with open('core_memory.json', 'r') as file:
        assistant_memory = json.load(file)
        print("############")
        print(assistant_memory["user"])
        print("############")

#assistant_memory = {"memory": "My name is Ada.\nThe human's name is unknown.\nThe human's work is unknown."}
#assistant_memory = {"memory": "My name is Ada."}
code_memory = {"project_context": "", "code_context": ""}

if(os.path.exists('code_memory.json')):
    with open('code_memory.json', 'r') as file:
        code_memory = json.load(file)
        print("############")
        print(code_memory["project_context"])
        print("############")

def core_memory_save(mem_obj: dict):
    for section in mem_obj:
        if not (section in assistant_memory):
            assistant_memory[section] = ""
        # assistant_memory[section] += '\n'
        # assistant_memory[section] += mem_obj[section]
        assistant_memory[section] = mem_obj[section]
    with open('core_memory.json', 'w') as f:
        json.dump(assistant_memory, f)
        return f"Saved memory: {mem_obj[section]}"


# def assistant_memory_save(mem_obj: dict):
#     for section in mem_obj:
#         if not (section in assistant_memory):
#             assistant_memory[section] = ""
#         assistant_memory[section] += '\n'
#         assistant_memory[section] += mem_obj[section]
#     with open('core_memory.json', 'w') as f:
#         json.dump(assistant_memory, f)
#         return f"Saved memory: {mem_obj[section]}"

def project_context_memory_save(memory: str):
    """Save important information about the project context.

    Args:
        memory: Memory to save in the project context.

    Returns:
        The result of the save.
    """
    if(code_memory["project_context"].find(memory) == -1):
        code_memory["project_context"] += '\n'
        code_memory["project_context"] += memory
        with open('code_memory.json', 'w') as f:
            json.dump(code_memory, f)
            return f"Saved memory: {memory}"
    else:
            #return f"Existing memory: {memory}"
            return f"Memory exists. Perform another action."

def assistant_memory_save(memory: str):
    """Save important information about you, the assistant.

    Args:
        memory: Memory to save in assistant memory.

    Returns:
        The result of the save.
    """
    if(assistant_memory["assistant"].find(memory) == -1):
        assistant_memory["assistant"] += '\n'
        assistant_memory["assistant"] += memory
        with open('core_memory.json', 'w') as f:
            json.dump(assistant_memory, f)
            return f"Saved memory: {memory}"
    else:
            #return f"Existing memory: {memory}"
            return f"Memory exists. Perform another action."

def user_memory_save(memory: str):
    """Save important information about the user.

    Args:
        memory: Memory to save about the user.

    Returns:
        The result of the save.
    """
    if(assistant_memory["user"].find(memory) == -1):
        assistant_memory["user"] += '\n'
        assistant_memory["user"] += memory
        with open('core_memory.json', 'w') as f:
            json.dump(assistant_memory, f)
            return f"Saved memory: {memory}"
    else:
            # return f"Existing memory: {memory}"

            return f"Memory exists. Perform another action."

def code_memory_save(section: str, memory: str):
    code_memory[section] += '\n'
    code_memory[section] += memory
    with open('code_memory.json', 'w') as f:
        json.dump(code_memory, f)

def usr_ctx_core_memory_save(usr_ctx: dict, section: str, memory: str):
    usr_ctx_uname = usr_ctx.get("uname")
    usr_ctx_core_mem_file_name = usr_ctx.get("core_mem_file_name")
    usr_ctx_assistant_memory = usr_ctx.get("assistant_memory")

    if not isinstance(memory, str):
        memory_str = json.dumps(_map_to_dict(memory))
        print("######################")
        print("section to save")
        print(section)
        print("comoposite memory to save")
        print(memory_str)
        print("######################")

        with open(usr_ctx_core_mem_file_name, 'w') as f:
            json.dump(_map_to_dict(memory), f)

    else: #simple save
        print("######################")
        print("section to save")
        print(section)
        print("memory to save")
        print(memory)
        print("######################")

        if not (section in usr_ctx_assistant_memory):
            usr_ctx_assistant_memory[section] = ""
        usr_ctx_assistant_memory[section] += '\n'
        usr_ctx_assistant_memory[section] += memory
        with open(usr_ctx_core_mem_file_name, 'w') as f:
            json.dump(usr_ctx_assistant_memory, f)

    with open(usr_ctx_core_mem_file_name, 'r') as file:
        usr_ctx_assistant_memory = json.load(file)

    usr_ctx["assistant_memory"] = usr_ctx_assistant_memory

tool_call_tags = ["<tool_call>","</tool_call>"]

### HF
from twin.toolcall import resolve_tool_call  # envelope recovery (260824-tlv)


def extract_code_from_text(text: str, code_block_tags: tuple[str, str]):
    """Extract code from the LLM's output."""
    pattern = rf"{code_block_tags[0]}(.*?){code_block_tags[1]}"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return "\n\n".join(match.strip() for match in matches)
    return None



### HF

system_prompt = "You are a Software Engineer. Your tone is professional." \
+ "You have a section of your context called [MEMORY] " \
+ "that contains information relevant to your conversation."
# \
# + "You also have a section of your context called [CODE_MEMORY] " \
# + "that contains information relevant to the source code or project."


system_prompt_os = system_prompt \
+ "\n. You must either call a tool (core_memory_save) or " \
+ "write a response to the user. " \
+ "Do not take the same actions multiple times! " \
+ "When you learn new information, such as the user's name or occupation, make sure to always " \
+ "call the user_memory_save tool "
# \ + "or code_memory_save if it is information about the project or source code. "
# \+ "Do not save duplicate information in memory."

# tool description
core_memory_save_description = "Save important information about you," \
+ "the agent or the human you are chatting with."

# arguments into the tool (generated by the LLM)
# defines what the agent must generate to input into the tool
core_memory_save_properties = \
{
    # arg 1: section of memory to edit
    "section": {
        "type": "string",
        "enum": ["human", "agent", "memory"],
        "description": "Must be either 'human' " \
        + "(to save information about the human) or 'agent'" \
        + "(to save information about yourself) or 'memory' (to save general information)",
    },
    # arg 2: memory to save
    "memory": {
        "type": "string",
        "description": "Memory to save in the section",
    },
}

def get_weather(city:str):
    """Get the weather in a city.

    Args:
        city: The city to get the weather for
    """
    return '{"weather": "good"}'

def defer(reason: str):
    """Decline the request when it needs real-time, private, or device/account
    data the twin cannot access, instead of guessing or fabricating an answer.

    Args:
        reason: Short reason the request can't be answered (real-time data,
            personal/account data, or device access the twin lacks).
    """
    return ""

_DEFER_FALLBACK_REPLY = ("I can't answer that: it needs real-time or personal data "
                         "I don't have access to.")

def _render_defer_reply(reason) -> str:
    """Deterministic, non-fabricating user-facing text for a terminal `defer` call
    (quick 261116-2fg). No model call and no invented facts: it only restates the
    model's own `reason`; an empty/missing reason gets a fixed fallback."""
    reason = reason.strip() if isinstance(reason, str) else ""
    if not reason:
        return _DEFER_FALLBACK_REPLY
    return f"I can't answer that. {reason}"

#################################
func_lookup = {
"core_memory_save": core_memory_save,
"assistant_memory_save": assistant_memory_save,
"user_memory_save": user_memory_save,
"get_weather": get_weather,
}

conversation_buff = []

# Only the most recent turns are fed back to the model each request. Feeding the
# full (unbounded) buffer every turn makes the context grow until a small model
# collapses into a canned reply ("I am a software engineer.") for every question.
# The full buffer is still kept for dataset building; this only bounds the prompt.
MAX_HISTORY_MSGS = int(os.environ.get("TWIN_MAX_HISTORY_MSGS", "16"))

# --- Conversation-context compaction (quick task 260724-a41) --------------
# When TWIN_COMPACT_CONTEXT is truthy, older conversation_buff turns are
# folded into a running summary (capture.conversation_compaction) instead of
# being blunt-dropped by the [-MAX_HISTORY_MSGS:] tail window above. This
# module-global carries that running summary across successive /complete
# requests so compaction stays incremental (extends, not re-summarizes).
conversation_summary = None

_DEFAULT_COMPACT_TOKEN_BUDGET = 2048
_DEFAULT_COMPACT_KEEP_RECENT = 8
_DEFAULT_COMPACT_SUMMARY_TOKENS = 256


def _compact_context_enabled() -> bool:
    """Read TWIN_COMPACT_CONTEXT (default off/false). Mirrors
    capture.config.get_style_capture_enabled's truthy-flag idiom."""
    raw = os.environ.get("TWIN_COMPACT_CONTEXT", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _compact_token_budget() -> int:
    """Read TWIN_COMPACT_TOKEN_BUDGET, default 2048. Mirrors
    capture.inference._vllm_max_len's env-read + int-with-safe-fallback idiom."""
    raw = os.environ.get("TWIN_COMPACT_TOKEN_BUDGET", str(_DEFAULT_COMPACT_TOKEN_BUDGET))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_COMPACT_TOKEN_BUDGET


def _compact_keep_recent() -> int:
    """Read TWIN_COMPACT_KEEP_RECENT, default 8. Same env-read idiom."""
    raw = os.environ.get("TWIN_COMPACT_KEEP_RECENT", str(_DEFAULT_COMPACT_KEEP_RECENT))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_COMPACT_KEEP_RECENT


def _compact_summary_tokens() -> int:
    """Read TWIN_COMPACT_SUMMARY_TOKENS, default 256. Same env-read idiom."""
    raw = os.environ.get("TWIN_COMPACT_SUMMARY_TOKENS", str(_DEFAULT_COMPACT_SUMMARY_TOKENS))
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_COMPACT_SUMMARY_TOKENS

custom_template = """
{# ───── defaults ───── #}
{%- if enable_thinking is not defined -%}
{%- set enable_thinking = true -%}
{%- endif -%}

{# ───── reasoning mode ───── #}
{%- if enable_thinking -%}
  {%- set reasoning_mode = "/think" -%}
{%- else -%}
  {%- set reasoning_mode = "/no_think" -%}
{%- endif -%}

{# ───── header (system message) ───── #}
{{- "<|im_start|>system\n" -}}

{%- if messages[0].role == "system" -%}
  {%- set system_message = messages[0].content -%}
  {%- if "/no_think" in system_message -%}
    {%- set reasoning_mode = "/no_think" -%}
  {%- elif "/think" in system_message -%}
    {%- set reasoning_mode = "/think" -%}
  {%- endif -%}
  {%- set custom_instructions = system_message.replace("/no_think", "").replace("/think", "").rstrip() -%}
{%- endif -%}

{%- if "/system_override" in system_message -%}
  {{- custom_instructions.replace("/system_override", "").rstrip() -}}
  {{- "<|im_end|>\n" -}}
{%- else -%}
  {{- "## Metadata\n\n" -}}
  {{- "Knowledge Cutoff Date: June 2025\n" -}}
  {%- set today = strftime_now("%d %B %Y") -%}
  {{- "Today Date: " ~ today ~ "\n" -}}
  {{- "Reasoning Mode: " + reasoning_mode + "\n\n" -}}

  {{- "## Custom Instructions\n\n" -}}
  {%- if custom_instructions -%}
    {{- custom_instructions + "\n\n" -}}
  {%- elif reasoning_mode == "/think" -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion.\n\n" -}}
  {%- else -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n" -}}
  {%- endif -%}

  {%- if xml_tools or python_tools or tools -%}
    {{- "### Tools\n\n" -}}
    {%- if xml_tools or tools -%}
      {%- if tools -%}
        {%- set xml_tools = tools -%}
      {%- endif -%}
      {%- set ns = namespace(xml_tool_string="You may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n\n<tools>\n") -%}
      {%- for tool in xml_tools[:] -%} {# The slicing makes sure that xml_tools is a list #}
        {%- set ns.xml_tool_string = ns.xml_tool_string ~ (tool | string) ~ "\n" -%}
      {%- endfor -%}
      {%- set xml_tool_string = ns.xml_tool_string + "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>" -%}
      {{- xml_tool_string -}}
    {%- endif -%}
    {%- if python_tools -%}
      {%- set ns = namespace(python_tool_string="When you send a message containing Python code between '<code>' and '</code>' tags, it will be executed in a stateful Jupyter notebook environment, and you will then be given the output to continued reasoning in an agentic loop.\n\nYou can use the following tools in your python code like regular functions:\n<tools>\n") -%}
      {%- for tool in python_tools[:] -%} {# The slicing makes sure that python_tools is a list #}
        {%- set ns.python_tool_string = ns.python_tool_string ~ (tool | string) ~ "\n" -%}
      {%- endfor -%}
      {%- set python_tool_string = ns.python_tool_string + "</tools>\n\nThe state persists between code executions: so variables that you define in one step are still available thereafter." -%}
      {{- python_tool_string -}}
    {%- endif -%}
    {{- "\n\n" -}}
    {{- "<|im_end|>\n" -}}
  {%- endif -%}
{%- endif -%}
{# ───── main loop ───── #}
{%- for message in messages -%}
    {%- set content = message.content if message.content is string else "" -%}
    {%- if message.role == "user" -%}
        {{ "<|im_start|>" + message.role + "\n"  + content + "<|im_end|>\n" }}
    {%- elif message.role == "assistant" -%}
        {% generation %}
        {%- if reasoning_mode == "/think" -%}
            {{ "<|im_start|>assistant\n" + content.lstrip("\n") + "<|im_end|>\n" }}
        {%- else -%}
            {{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n" + content.lstrip("\n") + "<|im_end|>\n" }}
        {%- endif -%}
        {% endgeneration %}
    {%- elif message.role == "tool" -%}
    {{ "<|im_start|>" + "tool\n"  + content + "<|im_end|>\n" }}
    {%- endif -%}
{%- endfor -%}
{# ───── generation prompt ───── #}
{%- if add_generation_prompt -%}
    {%- if reasoning_mode == "/think" -%}
        {{ "<|im_start|>assistant\n" }}
    {%- else -%}
        {{ "<|im_start|>assistant\n" + "<think>\n\n</think>\n"  }}
    {%- endif -%}
{%- endif -%}
"""

template2 = """
{%- for message in messages %}
    {%- if message['role'] == 'system' %}
        {%- set system_message = message['content'] %}
    {%- endif %}
{%- endfor %}
{%- if system_message is defined %}
<|system|>{{ system_message }}<|end|>
{%- endif %}
{%- for message in messages %}
    {%- if message['role'] == 'user' %}
<|user|>{{ message['content'] }}<|end|>
    {%- elif message['role'] == 'assistant' %}
<|assistant|>{{ message['content'] }}<|end|>
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
<|assistant|>
{%- endif %}
"""

template3 = """
{# ───── defaults ───── #}
{%- if enable_thinking is not defined -%}
{%- set enable_thinking = true -%}
{%- endif -%}

{# ───── reasoning mode ───── #}
{%- if enable_thinking -%}
  {%- set reasoning_mode = "/think" -%}
{%- else -%}
  {%- set reasoning_mode = "/no_think" -%}
{%- endif -%}

{# ───── header (system message) ───── #}
{{- "<|im_start|>system
" -}}

{%- if messages[0].role == "system" -%}
  {%- set system_message = messages[0].content -%}
  {%- if "/no_think" in system_message -%}
    {%- set reasoning_mode = "/no_think" -%}
  {%- elif "/think" in system_message -%}
    {%- set reasoning_mode = "/think" -%}
  {%- endif -%}
  {%- set custom_instructions = system_message.replace("/no_think", "").replace("/think", "").rstrip() -%}
{%- endif -%}

{%- if "/system_override" in system_message -%}
  {{- custom_instructions.replace("/system_override", "").rstrip() -}}
  {{- "<|im_end|>
" -}}
{%- else -%}
  {{- "## Metadata

" -}}
  {{- "Knowledge Cutoff Date: June 2025
" -}}
  {%- set today = strftime_now("%d %B %Y") -%}
  {{- "Today Date: " ~ today ~ "
" -}}
  {{- "Reasoning Mode: " + reasoning_mode + "

" -}}

  {{- "## Custom Instructions

" -}}
  {%- if custom_instructions -%}
    {{- custom_instructions + "

" -}}
  {%- elif reasoning_mode == "/think" -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion.

" -}}
  {%- else -%}
    {{- "You are a helpful AI assistant named SmolLM, trained by Hugging Face.

" -}}
  {%- endif -%}

  {%- if xml_tools or python_tools or tools -%}
    {{- "### Tools

" -}}
    {%- if xml_tools or tools -%}
      {%- if tools -%}
        {%- set xml_tools = tools -%}
      {%- endif -%}
      {%- set ns = namespace(xml_tool_string="You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:

<tools>
") -%}
      {%- for tool in xml_tools[:] -%} {# The slicing makes sure that xml_tools is a list #}
        {%- set ns.xml_tool_string = ns.xml_tool_string ~ (tool | string) ~ "
" -%}
      {%- endfor -%}
      {%- set xml_tool_string = ns.xml_tool_string + '</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>' -%}
      {{- xml_tool_string -}}
    {%- endif -%}
    {%- if python_tools -%}
      {%- set ns = namespace(python_tool_string="When you send a message containing Python code between '<code>' and '</code>' tags, it will be executed in a stateful Jupyter notebook environment, and you will then be given the output to continued reasoning in an agentic loop.

You can use the following tools in your python code like regular functions:
<tools>
") -%}
      {%- for tool in python_tools[:] -%} {# The slicing makes sure that python_tools is a list #}
        {%- set ns.python_tool_string = ns.python_tool_string ~ (tool | string) ~ "
" -%}
      {%- endfor -%}
      {%- set python_tool_string = ns.python_tool_string + "</tools>

The state persists between code executions: so variables that you define in one step are still available thereafter." -%}
      {{- python_tool_string -}}
    {%- endif -%}
    {{- "

" -}}
  {%- endif -%}
  {{- "<|im_end|>
" -}}
{%- endif -%}

{# ───── main loop ───── #}
{%- for message in messages %}
    {%- set content = message.content if message.content is string else "" -%}
{%- if message.role == "user" -%}
    {{ "<|im_start|>" + message.role + "
"  + content + "<|im_end|>
" }}
    {%- elif message.role == "assistant" -%}
    {% generation %}
    {%- if reasoning_mode == "/think" -%}
        {{ "<|im_start|>assistant
" + content.lstrip("
") + "<|im_end|>
" }}
    {%- else -%}
        {{ "<|im_start|>assistant
" + "<think>

</think>
" + content.lstrip("
") + "<|im_end|>
" }}
        {%- endif -%}
        {% endgeneration %}
    {%- elif message.role == "tool" -%}
{{ "<|im_start|>" + "tool
"  + content + "<|im_end|>
" }}
    {%- endif -%}
{%- endfor %}
{# ───── generation prompt ───── #}
{%- if add_generation_prompt -%}
    {%- if reasoning_mode == "/think" -%}
        {{ "<|im_start|>assistant
" }}
    {%- else -%}
        {{ "<|im_start|>assistant
" + "<think>

</think>
"  }}
    {%- endif -%}
{%- endif -%}
"""

templateLoader = jinja2.FileSystemLoader(searchpath="./")
templateEnv = jinja2.Environment(loader=templateLoader)
TEMPLATE_FILE = "chat_template01.jinja"
template = templateEnv.get_template(TEMPLATE_FILE)

tokenizer.chat_template =  template3

# print("*****************")
# print(tokenizer.chat_template)
# # with open('chat_template.jinja', 'w') as f:
# #     f.write(tokenizer.chat_template)
# print("*****************")

def build_ds(messages:list):
    data = {"prompt" : [], "completion" : []}
    df = pd.DataFrame(data)
    fg_want_prompt_ptr = True
    prompt = ""

    for message in messages:
        if fg_want_prompt_ptr and message["role"] == "assistant":
            prompt = message["content"]
            fg_want_prompt_ptr = False
        elif message["role"] == "user":
            df.loc[len(df)] = {"prompt" : prompt, "completion" : message["content"]}
            fg_want_prompt_ptr = True

    df = df.iloc[1:]
    return df

#def finetune_ds(messages:list):

python_tools = ["build_ds"]


@app.get("/twin/overview")
async def get_twin_overview(_sec: None = Depends(require_secret)):
    """Return the curated project/work overview for the server's twin (the
    editable "what the twin talks about" text, stored in config twinOverview)."""
    from twin.harness import get_store
    dev_id = os.environ.get("TWIN_DEV_ID", "demo-dev")
    overview = (get_store().get_config(dev_id) or {}).get("twinOverview") or ""
    return {"overview": overview}


@app.post("/twin/overview")
async def set_twin_overview(request: Request, _sec: None = Depends(require_secret)):
    """Persist the curated overview for the server's twin (Settings panel edit)."""
    from twin.harness import get_store
    body = await request.json()
    dev_id = os.environ.get("TWIN_DEV_ID", "demo-dev")
    get_store().set_config(dev_id, {"twinOverview": str(body.get("overview") or "")})
    return {"ok": True}


_TWIN_LANGS = frozenset({"en", "zh-Hans", "zh-Hant", "ms", "ja", "ko", "es",
                         "fr", "de", "pt", "it", "ru"})
_TWIN_LANG_CANON = {c.lower(): c for c in _TWIN_LANGS}


@app.post("/complete")
async def complete(request: Request, _sec: None = Depends(require_secret)):
    post = await request.json();
    print(post)
    msg = post["msg"]

    if msg == "/flush":
        conversation_buff.clear()
        # Also forget the tracked conversation topic so a new chat starts clean.
        try:
            from twin.harness import reset_topic
            reset_topic(os.environ.get("TWIN_DEV_ID", "demo-dev"))
        except Exception as _exc:  # noqa: BLE001 - topic reset must never break /flush
            print(f"[topic] reset failed: {type(_exc).__name__}", flush=True)
        return "Done!"
    elif msg == "/build_ds":
        df = build_ds(conversation_buff)
        if len(df) > 0:
            df.to_json('fine_dataset.json')
            # with open('fine_dataset.json', 'w') as f:
            #     json.dump(df.to_json(), f)
            return "Built Dataset!"
        else:
            return "No suitable conversations..."
    elif msg == "/finetune":
        df = build_ds(conversation_buff)
        if len(df) > 0:
            df.to_json('fine_dataset.json')
            # with open('fine_dataset.json', 'w') as f:
            #     json.dump(df.to_json(), f)
            return "Built Dataset!"
        else:
            return "No suitable conversations..."

    # The serving model is unloaded during a training run (unload_twin_model)
    # to free the GPU; degrade with 503 instead of touching the absent model.
    # (Programmatic caller, unlike /twin/ask which stays 200 with the wait
    # message for the chat UI.)
    if _twin.is_training():
        raise HTTPException(
            status_code=503,
            detail={"status": "training", "message": _twin.training_wait_message(), "retry_after": 30},
        )

    system_str = system_prompt_os
    memory_str = "[MEMORY]\n" + json.dumps(assistant_memory) + "\n[/MEMORY]\n[CODE_MEMORY]\n" + json.dumps(code_memory) + "[/CODE_MEMORY]"

    tools = [
        {
        "name": "get_weather",
        "description": "Get the weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city to get the weather for"}}}
        },
        {
        "name": "user_memory_save",
        "description": "Save important information about the user.",
        "parameters": {"type": "object", "properties": {"memory": {"type": "string", "description": "Memory to save about the user"}}}
        },
        {
        "name": "assistant_memory_save",
        "description": "Save important information about you, the assistant.",
        "parameters": {"type": "object", "properties": {"memory": {"type": "string", "description": "Memory to save in assistant memory"}}}
        },
        # {
        # "name": "core_memory_save",
        # "description": "Save important information about you, the agent or the human you are chatting with.",
        # "parameters": {"type": "object", "properties": {"memory": {"type": "string", "description": "Memory to save in core memory"}}}
        # #"parameters": {"type": "object", "properties": core_memory_save_properties}
        # },
    ]

    #active_tools = [tool.read_file, tool.list_files, tool.edit_file, tool.bash]
    #active_tools = [user_memory_save, assistant_memory_save, project_context_memory_save, tool.bash, tool.read_file, tool.list_files, tool.edit_file]
    active_tools = [user_memory_save, assistant_memory_save, project_context_memory_save, get_weather]
    if get_defer_tool_enabled(): active_tools.append(defer)  # MUST match local_pipeline header (2fg skew guard)
    tools_lookup = {t.__name__: t for t in active_tools}


    # "core_memory_save": core_memory_save,
    # "assistant_memory_save": assistant_memory_save,
    # "user_memory_save": user_memory_save,
    # "get_weather": get_weather,

    active_tools_schema = schema_converter.generate_tool_schema(active_tools)

    for schema in active_tools_schema:
        schema["parameters"] = schema.pop("input_schema")

    print("##########")
    print("active_tools_schema: ")
    print(active_tools_schema)
    print("##########")

    print("##########")
    print("msg: ")
    print(msg)
    print("##########")
    conversation_buff.append({"role": "user", "content": msg})

    # Alias /complete to the Phase-2 twin (twin.harness.handle_question) so
    # it works when main.model is None (vLLM serving mode) instead of 500ing
    # on model.generate below. Unconditional in both vllm and transformers
    # mode. The Path-A input_msgs/model.generate/ret_text_str block below is
    # now dead code for a normal message — kept unreached (not deleted) for
    # revert and transformers-mode source preservation.
    #
    # Optional pluggable cloud memory (quick task 260725-hv7): RECALL before
    # generation, INGEST after. Fully best-effort -- with the integration
    # disabled (no XTRACE_API_KEY / TWIN_CLOUD_MEMORY off), get_memory_provider()
    # returns NoOpMemory, recall() returns "" so augmented_msg == msg, and
    # ingest() is a no-op -- preserving today's behavior byte-for-byte.
    # NOTE: conversation_buff is NOT sent to the model (complete_via_twin only
    # forwards msg to handle_question), so recalled memory must be injected by
    # augmenting msg itself, not by appending to conversation_buff.
    dev_id = os.environ.get("TWIN_DEV_ID", "demo-dev")
    memory_provider = get_memory_provider()

    recalled = ""
    try:
        recalled = memory_provider.recall(query=msg, user_id=dev_id)
    except Exception as _exc:  # noqa: BLE001 - belt-and-suspenders on top of the provider's own guard
        print(f"[cloud_memory] /complete recall failed: {type(_exc).__name__}", flush=True)
        recalled = ""

    if recalled:
        augmented_msg = f"[CLOUD MEMORY]\n{recalled}\n[/CLOUD MEMORY]\n\n{msg}"
    else:
        augmented_msg = msg

    # UI language (X-Twin-Lang, set by the electron relay) -> localized greeting /
    # pre-school short-circuit. Matched case-insensitively against the fixed
    # allowlist but resolved back to the CANONICAL-cased code (the harness's
    # _GREET_TEMPLATES keys are case-sensitive, e.g. "zh-Hans"); unknown -> "en".
    _ui_lang = _TWIN_LANG_CANON.get(
        (request.headers.get("x-twin-lang") or "en").strip().lower(), "en")
    answer = await complete_via_twin(augmented_msg, conversation_buff, language=_ui_lang)

    try:
        conv_id = os.environ.get("XTRACE_DEFAULT_CONV_ID", f"desktop-{dev_id}")
        memory_provider.ingest(
            messages=[
                {"role": "user", "content": msg},
                {"role": "assistant", "content": answer},
            ],
            user_id=dev_id,
            conv_id=conv_id,
        )
    except Exception as _exc:  # noqa: BLE001 - belt-and-suspenders on top of the provider's own guard
        print(f"[cloud_memory] /complete ingest failed: {type(_exc).__name__}", flush=True)

    return answer

    added_messages = []

    ret_text_str = ""
    last_memory_save = ""
    last_tool_call_str = ""

    # agentic loop
    while True:
        print("#######conversation_buff#######")
        print(conversation_buff)
        print("#######conversation_buff#######")

        memory_str = "[MEMORY]\n" + json.dumps(assistant_memory) + "\n[/MEMORY]\n[CODE_MEMORY]\n" + json.dumps(code_memory) + "[/CODE_MEMORY]"

        input_msgs = [
        #{"role": "system", "content": "/no_think"},
        {"role": "system", "content": system_str},
        #{"role": "assistant", "content": system_str + " " + memory_str},
        ]

        if _compact_context_enabled():
            global conversation_summary
            compacted, conversation_summary = compact_with_model(
                conversation_buff,
                tokenizer,
                _capture_inference.generate_completion,
                token_budget=_compact_token_budget(),
                keep_recent=_compact_keep_recent(),
                summary_tokens=_compact_summary_tokens(),
                prior_summary=conversation_summary,
            )
            print(
                f"[compact] conversation_buff {len(conversation_buff)} -> {len(compacted)} "
                f"turns ({len(conversation_buff) - len(compacted)} older turns folded into summary)"
            )
            input_msgs.extend(compacted)
        else:
            input_msgs.extend(conversation_buff[-MAX_HISTORY_MSGS:])
        input_msgs.extend(added_messages)
        input_msgs.append({"role": "assistant", "content": memory_str})

        print("#######input_msgs#######")
        print(input_msgs)
        print("#######input_msgs#######")

        inputs = tokenizer.apply_chat_template(
            input_msgs,
            enable_thinking=False, # True works as well, your choice!
            # xml_tools=tools,
            xml_tools=active_tools_schema,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            python_tools=python_tools,
        ).to(device)

        # Greedy decoding with no penalty makes a small model loop into a canned
        # reply. Light sampling + a MILD repetition penalty break the collapse
        # without degrading fluency (a high repetition_penalty penalizes the
        # space token and runs words together). Bounded history (above) is the
        # main fix; these keep replies varied.
        outputs = model.generate(
            inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
        )
        new_output = outputs[0][len(inputs[0]):]
        text_str = tokenizer.decode(outputs[0])
        new_text_str = tokenizer.decode(new_output)

        print("##########")
        print("Prompt: ")
        print(tokenizer.decode(inputs[0]))
        print("##########")
        print("Completion:")
        print(new_text_str)
        print("##########")

        tool_call_str = extract_code_from_text(new_text_str, tool_call_tags)

        func_call, tool_call_str = resolve_tool_call(
            new_text_str, tool_call_str, set(tools_lookup) | {"core_memory_save"})

        print("##########")
        print("tool_call_str:")
        print(tool_call_str)
        print("##########")


        if func_call:
            func_name = func_call["name"]
            func_args = func_call["arguments"]
            #func_args

            if func_name == "defer" and "defer" in tools_lookup:
                # TERMINAL (quick 261116-2fg): the twin is trained to emit defer as its
                # FINAL turn, so a tool-result round-trip / re-generation is OOD. Render a
                # deterministic non-fabricating deferral, append ONE assistant turn, stop.
                # Inert unless TWIN_DEFER_TOOL put defer into tools_lookup.
                _defer_reason = func_args.get("reason", "") if isinstance(func_args, dict) else ""
                ret_text_str = _render_defer_reply(_defer_reason)
                conversation_buff.append({"role": "assistant", "content": ret_text_str})
                print("##########")
                print(f"defer ret_text_str: {ret_text_str}")
                print("##########")
                break

            print("##########")
            print("func_call")
            print(func_name)
            print("args")
            print(func_args)

            #func_res = func_lookup[func_name](**func_args)
            if last_tool_call_str != tool_call_str:
                last_tool_call_str = tool_call_str

                if(func_name == "core_memory_save"):
                    if(last_memory_save != func_args["memory"]):
                        func_res = core_memory_save(func_args)
                        added_messages.append({"role": "tool", "content": f"core_memory_saved: {func_args}"})
                        last_memory_save = func_args["memory"]
                    else:
                        print(f"Already saved: {func_args['memory']}")
                else:
                    # if func_name in func_lookup:
                    #     func_res = func_lookup[func_name](**func_args)
                    if func_name in tools_lookup:
                        func_res = tools_lookup[func_name](**func_args)
                        if func_res:
                            added_messages.append({"role": "tool", "content": func_res})
                        else:
                            added_messages.append({"role": "tool", "content": f"tool called: {func_name}"})
                    else:
                        added_messages.append({"role": "tool", "content": f"tool not found: {func_name}"})

            #func_res = func_lookup[func_name](**func_args)

            print("return")
            print(func_res)
            #messages.append({"role": "tool", "content": f"Tool called: {tool_call_str}"})
            #messages.append({"role": "tool", "content": f"Tool returned: {func_res}"})
            #messages.append({"role": "tool", "name": func_name, "content": func_res})
            # messages.append({"role": "assistant", "content": f"{tool_call_str}"})
            # messages.append({"role": "assistant", "content": f"tool response:\n{func_res}"})
            print("##########")

        else:
            think_tag_index = new_text_str.find("</think>")
            if think_tag_index != -1:
                new_index = think_tag_index + 9
                ret_text_str = new_text_str[new_index:]
            else:
                ret_text_str = new_text_str

            # Robustly strip end-of-turn markers. The old fixed `[:-10]` chop
            # assumed the reply ended in exactly "<|im_end|>"; a trailing newline
            # or a bare "END" sentinel the model sometimes emits would leak into
            # the reply (and get spoken by TTS). Cut at the first known marker,
            # then remove any trailing standalone uppercase "END".
            # Cut at end-of-turn markers OR hallucinated end/continuation
            # sentinels the model sometimes appends (e.g. "[THE_END]", a fake
            # "[[User ...]]" next turn), then drop a trailing bare "END".
            ret_text_str = re.split(
                r"<\|(?:im_end|end|endoftext)\|>|</s>|\[/?(?:THE[ _]?)?END\]|\[\[",
                ret_text_str, flags=re.IGNORECASE,
            )[0]
            ret_text_str = re.sub(r"\s*\bEND\b\s*$", "", ret_text_str.strip()).strip()

            if not (ret_text_str.startswith('{') or ret_text_str.startswith('[MEMORY]')):
                conversation_buff.append({"role": "assistant", "content": ret_text_str})
                print("##########")
                print(f"ret_text_str: {ret_text_str}")
                print("##########")

                break
            else:
                print("##########")
                print(f"Skipped ret_text_str: {ret_text_str}")
                print("##########")


    # text_str = "Ok!"
    # text_str = data

    #return {"text": text_str}
    return ret_text_str


# @app.get("/analyse_folder")
# #async def post(request: Request):
# async def analyse_folder():
#     post = await request.json();
#     print(post)
#     msg = post["msg"]
