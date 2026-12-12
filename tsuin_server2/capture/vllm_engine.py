"""vLLM serving sidecar (TWIN_SERVE_ENGINE=vllm, quick task 260723-5sn).

Single-box, loopback-only sidecar: this module manages a `vllm serve`
subprocess and talks to it over HTTP (127.0.0.1:{TWIN_VLLM_PORT}). It is
NEVER exposed off-host and carries no auth beyond the transformers path's
own boundary.

Why a subprocess, not an in-process `LLM` object (RESEARCH Q1): vLLM 0.11.0's
V1 engine launches its own `EngineCore` subprocess, and in-process teardown
(`del llm` + `destroy_model_parallel()` + `torch.cuda.empty_cache()`) is
documented-unreliable at fully releasing GPU memory (vLLM issues #23793,
#5211; discuss.vllm.ai "V1 GPU not free"). Process death is the only
guarantee, matching this project's own observed stray-process leak. `kill()`
below is therefore the teardown path main.py's offload contract relies on
for a full GPU vacate.

Why /v1/completions, never /v1/chat/completions (RESEARCH Q3): with a
reasoning model + reasoning parser, vLLM's chat endpoint splits `<think>`
into a separate `reasoning_content` field and returns `content=null`
(vLLM issue #17609) — this breaks `capture.inference._split_think_and_
hypothesis`, which expects the raw `"<think>...</think>\\n\\n{hypothesis}"`
text. This module therefore renders NO template itself and enables NO
reasoning parser on the sidecar: callers (capture/inference.py) render the
prompt themselves via `tokenizer.apply_chat_template(..., tokenize=False)`
and hand this module a plain prompt string, so the raw think-block survives
for the unchanged split.

Module globals (deliberately simple — single uvicorn worker owns the sidecar,
RESEARCH Pitfall 6):
    _PROC         the subprocess.Popen handle for the running `vllm serve`,
                  or None when no sidecar is running.
    _SERVED_BASE  the base model name/path passed to the most recent spawn(),
                  used as the /v1/completions `model=` fallback when no
                  per-developer adapter_id is selected.
    _LORAS        name -> path registry of every adapter load_lora() has
                  recorded (unload_lora() pops it back out). Quick task
                  260723-hw0: a bare watchdog/ensure_healthy respawn used to
                  come back with ONLY the base model -- the per-developer
                  LoRA was silently dropped, degrading /twin/ask to base-
                  model answers after any auto-heal. spawn() now re-POSTs
                  every entry in _LORAS via _reload_loras() once the fresh
                  sidecar is healthy, so a respawn restores base + all
                  previously-loaded adapters with zero caller involvement.
"""

from __future__ import annotations

import os
import signal
import subprocess

import httpx

_PROC: subprocess.Popen | None = None
_SERVED_BASE: str | None = None
_LORAS: dict[str, str] = {}

_DEFAULT_PORT = "8001"
_DEFAULT_MAX_LEN = "4096"
_DEFAULT_GPU_UTIL = "0.85"
_DEFAULT_MAX_LORAS = "2"
_DEFAULT_MAX_LORA_RANK = "16"

_HEALTH_TIMEOUT_S = 180.0
_HEALTH_POLL_S = 1.0
_HTTP_TIMEOUT_S = 120.0
_HEALTH_CHECK_TIMEOUT_S = 5.0


class VllmSidecarUnavailable(RuntimeError):
    """Raised by generate_text() when the sidecar is unreachable/erroring
    even after one respawn+retry (quick task 260723-er0 — hardening the
    incident where a dead EngineCore behind a live `vllm serve` produced a
    raw httpx.ConnectError with no recovery). Callers (twin.adapter_server.
    invoke) MUST catch this and degrade gracefully (a training-in-progress
    -style reply) rather than let it propagate into a hang or a raw 500."""


def _env(name: str, default: str) -> str:
    """os.environ.get(name, default) idiom already used by
    capture/inference.py's `_train_think_tokens` — read-with-fallback, no
    new convention introduced."""
    return os.environ.get(name, default)


def _port() -> str:
    return _env("TWIN_VLLM_PORT", _DEFAULT_PORT)


def _base_url() -> str:
    return f"http://127.0.0.1:{_port()}"


def _build_spawn_argv(base_model: str) -> tuple[list[str], dict]:
    """Pure helper (no subprocess, no network) — the exact `vllm serve` argv
    + env RESEARCH Q1 specifies: --enforce-eager --dtype half --enable-lora
    with T4-sized LoRA slots, plus VLLM_ALLOW_RUNTIME_LORA_UPDATING=True so
    the dynamic /v1/load_lora_adapter endpoint is enabled (RESEARCH Q2)."""
    argv = [
        "vllm", "serve", base_model,
        "--port", _port(),
        "--dtype", "half",
        "--enforce-eager",
        "--enable-lora",
        "--max-lora-rank", _env("TWIN_VLLM_MAX_LORA_RANK", _DEFAULT_MAX_LORA_RANK),
        "--max-loras", _env("TWIN_VLLM_MAX_LORAS", _DEFAULT_MAX_LORAS),
        "--gpu-memory-utilization", _env("TWIN_VLLM_GPU_UTIL", _DEFAULT_GPU_UTIL),
        "--max-model-len", _env("TWIN_VLLM_MAX_LEN", _DEFAULT_MAX_LEN),
    ]
    env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
    return argv, env


def _completions_payload(
    prompt: str, max_tokens: int, adapter_id: str | None, extra: dict | None = None
) -> dict:
    """The /v1/completions JSON body (RESEARCH Q3): temperature=0.0 is
    vLLM's argmax/greedy special-case, matching transformers'
    do_sample=False default — do NOT also set top_p/top_k. `model` routes
    to the named per-dev LoRA when given, else falls back to the served
    base model name recorded by spawn().

    `extra` (quick task 260731-w6s) is an opt-in dict of additional
    OpenAI-compatible completion-body keys -- e.g. `guided_regex` /
    `guided_decoding_backend` for vLLM's structured/guided decoding --
    passed straight through into the request body via a plain dict
    `update` AFTER the base 5 keys are built. `extra=None` (the default)
    yields a dict byte-identical to today; every existing caller is
    therefore unaffected."""
    payload = {
        "model": adapter_id or _SERVED_BASE,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "skip_special_tokens": True,
    }
    if extra:
        payload.update(extra)
    return payload


def _load_lora_payload(name: str, path: str) -> dict:
    return {"lora_name": name, "lora_path": path}


def _wait_healthy(timeout_s: float = _HEALTH_TIMEOUT_S) -> None:
    """Poll GET /health until 200 or timeout; raise RuntimeError on timeout
    so spawn() fails loudly rather than silently serving nothing."""
    import time

    deadline = time.monotonic() + timeout_s
    url = f"{_base_url()}/health"
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(url, timeout=5.0)
            if resp.status_code == 200:
                return
        except Exception:  # noqa: BLE001 - sidecar still starting up
            pass
        time.sleep(_HEALTH_POLL_S)
    raise RuntimeError(f"[vllm] sidecar did not become healthy at {url} within {timeout_s}s")


def is_healthy() -> bool:
    """GET {_base_url()}/health with a short timeout. True on 200, False on
    any non-200 response OR any exception (transport error, timeout, sidecar
    not listening) -- NEVER raises. This is the liveness check ensure_healthy
    uses to distinguish "parent process alive" from "engine actually serving"
    (the incident: a live `vllm serve` parent with a dead EngineCore child)."""
    try:
        resp = httpx.get(f"{_base_url()}/health", timeout=_HEALTH_CHECK_TIMEOUT_S)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001 - liveness probe must never raise
        return False


_REAP_TIMEOUT_S = 5.0
_STRAY_ENGINE_PATTERN = "VLLM::EngineCore"


def _reap_stray_engine() -> None:
    """Best-effort SIGKILL of any stray orphaned vLLM engine process before
    a fresh spawn (quick task 260723-hw0).

    Why this exists: a `vllm serve` parent that dies without cleanly
    tearing down its child leaves the `VLLM::EngineCore` process running,
    orphaned, and still holding the GPU. That orphan sits OUTSIDE _PROC's
    process group (it was only ever a child of the now-dead parent, not of
    this module), so kill()'s os.killpg group-teardown can never reach it.
    The next spawn() would then try to allocate a card still held by the
    orphan and OOM. Calling this immediately before Popen guarantees every
    fresh spawn starts on a clean GPU.

    NEVER raises: a missing `pkill` tool (OSError), a timeout, or a
    non-zero exit (the normal/healthy case -- no stray found) are all
    swallowed with a print. This must not itself abort a respawn."""
    try:
        subprocess.run(
            ["pkill", "-9", "-f", _STRAY_ENGINE_PATTERN],
            check=False,
            timeout=_REAP_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
        print(f"[vllm] _reap_stray_engine failed (non-fatal): {type(exc).__name__}: {exc}", flush=True)


def spawn(base_model: str) -> None:
    """Start the `vllm serve` sidecar for `base_model` if not already
    running. Own session/process group (start_new_session=True) so kill()
    can group-kill the EngineCore child cleanly (RESEARCH Q1).

    Skip-if-running now also requires is_healthy(): a live parent process
    with a failing /health (the incident -- dead EngineCore behind a live
    `vllm serve`) is no longer treated as "already running" -- it is kill()ed
    first to reclaim the port, then respawned."""
    global _PROC, _SERVED_BASE
    _SERVED_BASE = base_model
    if _PROC is not None and _PROC.poll() is None:
        if is_healthy():
            print(f"[vllm] spawn skipped, already running pid={_PROC.pid}", flush=True)
            return
        print(
            "[vllm] respawning: parent alive but /health failing "
            f"(pid={_PROC.pid})",
            flush=True,
        )
        kill()
    _reap_stray_engine()
    argv, env = _build_spawn_argv(base_model)
    _PROC = subprocess.Popen(argv, env=env, start_new_session=True)
    print(f"[vllm] spawned pid={_PROC.pid} base={base_model} port={_port()}", flush=True)
    _wait_healthy()
    print(f"[vllm] sidecar healthy at {_base_url()}", flush=True)
    _reload_loras()


def kill(grace_s: float = 10.0) -> None:
    """SIGTERM the sidecar's whole process group, escalating to SIGKILL if
    it doesn't exit within `grace_s`. This is the guaranteed-teardown path
    (RESEARCH Q1 / Pitfall 1) main.py's offload contract relies on for a
    full GPU vacate. Safe/no-op when nothing is running. Idempotent."""
    global _PROC
    if _PROC is None:
        return
    pgid = os.getpgid(_PROC.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        _PROC.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(pgid, signal.SIGKILL)
        _PROC.wait()
    finally:
        print(f"[vllm] sidecar pid={_PROC.pid if _PROC else '?'} killed", flush=True)
        _PROC = None


def ensure_healthy(base_model: str | None = None) -> None:
    """(Re)spawn the sidecar so it is actually serving, healing the exact
    incident: an oversized /v1/completions request crashed the sidecar's
    EngineCore while the parent `vllm serve` process stayed alive, so
    spawn()'s old `_PROC.poll() is None` no-op skipped respawning it.

    - No base model known (never spawned) -> no-op.
    - _PROC is None (never spawned, or already kill()ed) -> spawn(base).
    - Parent process exited (_PROC.poll() is not None) -> spawn(base).
    - Parent alive and is_healthy() -> no-op, already serving.
    - Parent alive but NOT healthy (the incident) -> kill() then spawn(base).

    May raise if spawn()'s _wait_healthy() times out -- callers (generate_
    text's recovery path, the main.py watchdog) wrap this call and swallow
    failures so a bad respawn attempt never itself crashes the caller."""
    base = base_model or _SERVED_BASE
    if base is None:
        return
    if _PROC is None:
        spawn(base)
        return
    if _PROC.poll() is not None:
        spawn(base)
        return
    if is_healthy():
        return
    kill()
    spawn(base)


def _recover_once(reason: object) -> None:
    """Best-effort respawn attempt used by generate_text's bounded retry.
    Swallows any ensure_healthy() failure so a failed respawn does not
    itself propagate out of the retry loop -- the loop's own second attempt
    (or the final VllmSidecarUnavailable) is what surfaces to the caller."""
    print(
        f"[vllm] generate_text degraded ({reason}); ensuring sidecar healthy + retrying once",
        flush=True,
    )
    try:
        ensure_healthy()
    except Exception as exc:  # noqa: BLE001 - a failed respawn attempt must not itself raise here
        print(f"[vllm] ensure_healthy during recovery failed: {type(exc).__name__}: {exc}", flush=True)


def generate_text(
    prompt: str, max_tokens: int, adapter_id: str | None = None, extra: dict | None = None
) -> str:
    """POST /v1/completions with a pre-rendered prompt string; return the
    generated text. NEVER /v1/chat/completions (RESEARCH Q3 — breaks the
    think-split).

    Bounded 2-attempt resilience (quick task 260723-er0): a transport error
    (httpx.TransportError -- ConnectError/ReadError/timeouts/RemoteProtocol
    Error) or a 5xx response triggers exactly ONE ensure_healthy() respawn
    attempt + ONE retry of the POST; if the retry still fails, raises the
    typed VllmSidecarUnavailable instead of letting a raw httpx error or an
    unbounded retry loop escape. A 4xx (real client error) is never retried
    -- it goes straight through resp.raise_for_status().

    `extra` (quick task 260731-w6s) is threaded straight through to
    _completions_payload -- see that docstring; `extra=None` (the default)
    is byte-identical to today."""
    url = f"{_base_url()}/v1/completions"
    payload = _completions_payload(prompt, max_tokens, adapter_id, extra)
    last_exc: Exception | None = None

    for attempt in range(2):
        try:
            resp = httpx.post(url, json=payload, timeout=_HTTP_TIMEOUT_S)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt == 0:
                _recover_once(exc)
                continue
            raise VllmSidecarUnavailable(
                f"[vllm] sidecar unreachable after respawn: {exc}"
            ) from exc

        if resp.status_code >= 500:
            if attempt == 0:
                _recover_once(f"HTTP {resp.status_code}")
                continue
            raise VllmSidecarUnavailable(
                f"[vllm] sidecar 5xx after respawn: {resp.status_code}"
            )

        resp.raise_for_status()
        return resp.json()["choices"][0]["text"]

    # Unreachable in practice (the loop always returns or raises above), but
    # keeps type-checkers happy and fails loudly rather than returning None.
    raise VllmSidecarUnavailable(f"[vllm] sidecar unreachable: {last_exc}")


def load_lora(name: str, path: str) -> None:
    """POST /v1/load_lora_adapter (RESEARCH Q2). Fully best-effort (quick
    task 260723-er0): swallows every transport/5xx/HTTPStatusError with a
    print, NEVER raising to the caller -- a flaky/crashed sidecar must not
    take down build_twin_server's adapter-preload loop or register_adapter's
    runtime hot-load path. Also tolerates a 4xx "already loaded" response
    (mirrors TwinAdapterServer.register_adapter's delete-then-load-is-a-
    replace semantics).

    Records into _LORAS (quick task 260723-hw0) BEFORE the POST so the
    registry reflects every load attempt even when the POST itself is
    best-effort-swallowed -- the next spawn()'s _reload_loras() re-applies
    it regardless of whether this particular POST succeeded."""
    global _LORAS
    _LORAS[name] = path
    try:
        resp = httpx.post(
            f"{_base_url()}/v1/load_lora_adapter",
            json=_load_lora_payload(name, path),
            timeout=_HTTP_TIMEOUT_S,
        )
        if resp.status_code >= 500:
            resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - best-effort against a flaky sidecar
        print(f"[vllm] load_lora({name!r}) failed: {type(exc).__name__}: {exc}", flush=True)


def unload_lora(name: str) -> None:
    """POST /v1/unload_lora_adapter — best-effort (frees a LoRA slot).

    Pops `name` out of _LORAS (quick task 260723-hw0) BEFORE the POST, a
    safe no-op if the name was never recorded, so a freed slot is not
    re-applied by a later spawn()'s _reload_loras()."""
    global _LORAS
    _LORAS.pop(name, None)
    try:
        httpx.post(
            f"{_base_url()}/v1/unload_lora_adapter",
            json={"lora_name": name},
            timeout=_HTTP_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - best-effort
        print(f"[vllm] unload_lora({name!r}) failed: {type(exc).__name__}: {exc}", flush=True)


def _reload_loras() -> None:
    """Best-effort re-apply of every recorded adapter after a fresh spawn()
    becomes healthy (quick task 260723-hw0). Iterates a SNAPSHOT of _LORAS
    (load_lora re-writes _LORAS as it runs) and calls load_lora(name, path)
    for each -- reusing load_lora's own tolerate-4xx-already-loaded /
    swallow-on-failure semantics, so this is idempotent and NEVER raises.
    A no-op on an empty registry (e.g. the very first spawn, before
    build_twin_server's adapter-preload loop has run)."""
    for name, path in list(_LORAS.items()):
        load_lora(name, path)
