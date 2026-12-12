"""twin — Phase 2 AI Twin harness + serving layer.

This package holds the Strands-based twin serving seam (D-03 shared backend,
D-04 AWS-ready seam). It NEVER imports main.py — main.py constructs the shared
TwinAdapterServer once at startup and assigns it into this package's module
scope (see `SERVER` below), mirroring the anti-circular-import wiring already
used for capture.inference.MODEL/TOKENIZER.

`SERVER` is the single, process-wide TwinAdapterServer instance. It is None
until main.py builds and assigns it; 02-03's Discord startup hook reaches it
through `twin.SERVER` (or get_server()) rather than reconstructing it.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # avoid importing heavy deps (peft/torch) at package import
    from twin.adapter_server import TwinAdapterServer

SERVER: "Optional[TwinAdapterServer]" = None


def set_server(server: "TwinAdapterServer") -> None:
    """Register the process-wide TwinAdapterServer (called once by main.py)."""
    global SERVER
    SERVER = server


def get_server() -> "TwinAdapterServer":
    """Return the shared TwinAdapterServer, or fail fast if main.py never set it."""
    if SERVER is None:
        raise RuntimeError(
            "twin.SERVER is not set. main.py constructs the shared TwinAdapterServer "
            "at startup and calls twin.set_server(...); it is the only place that "
            "builds it. In tests, construct TwinAdapterServer directly."
        )
    return SERVER


# --- training-in-progress flag (Phase 3) ------------------------------------------
# Set while a manual /train run is executing so request handlers (handle_question,
# /complete) can short-circuit with a friendly "Training in progress" reply instead
# of contending with the training subprocess for the model / GPU memory. Stored as
# the run's START TIME (None when idle) so the wait message can report elapsed time.
_TRAINING_STARTED_AT: Optional[float] = None


def set_training(in_progress: bool) -> None:
    """Mark whether a training run is currently in progress (process-wide).
    Records the start time on True (used for the elapsed-time wait message)."""
    global _TRAINING_STARTED_AT
    _TRAINING_STARTED_AT = time.time() if in_progress else None


def is_training() -> bool:
    """True while a manual /train run is executing."""
    return _TRAINING_STARTED_AT is not None


def training_elapsed_seconds() -> Optional[float]:
    """Seconds since the current training run started, or None if not training."""
    if _TRAINING_STARTED_AT is None:
        return None
    return max(0.0, time.time() - _TRAINING_STARTED_AT)


def training_wait_message() -> str:
    """The user-facing "training in progress" reply, with elapsed time appended
    once a run is underway (e.g. "... (training time elapsed: 2m 34s)")."""
    base = "🔧 Training in progress. Please wait..."
    secs = training_elapsed_seconds()
    if secs is None:
        return base
    minutes, seconds = divmod(int(secs), 60)
    elapsed = f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"
    return f"{base} (training time elapsed: {elapsed})"


# --- GPU-busy layer (quick task 260903-gbz) ---------------------------------
# Additive on top of the training flag above -- is_training()/training_wait_
# message() are NOT touched by anything below (D-04: a /train run must stay
# byte-for-byte identical). This layer answers a second question: is the GPU
# busy for a reason OTHER than training (today: a research experiment holding
# it via a launcher-side sentinel file)? main.py's vLLM watchdog keys off
# is_training() alone to mean "the sidecar was killed on purpose" -- an
# experiment does not unload the model, so that meaning must not change,
# which is why this is a separate reason-carrying layer rather than an
# overload of is_training() itself.
#
# Mechanism: a sentinel file at {TWIN_DATA_DIR}/GPU_BUSY, written by
# deploy/gpu-busy.sh (a detached, unauthenticated box script -- no import,
# no shared secret, see that file's header). Validity is bounded BOTH ways so
# neither a crash nor a stuck flag can wedge a twin busy forever: the
# sentinel's mtime must be under TWIN_GPU_BUSY_MAX_AGE_S (default 12h), and
# any recorded pid must still be alive (os.kill(pid, 0) liveness probe). Every
# read fails open -- missing, unreadable, malformed, stale, or dead-pid all
# mean "not busy"; there is no path where a bad sentinel degrades serving.
import json
import os

GPU_BUSY_SENTINEL = "GPU_BUSY"
_GPU_BUSY_MAX_AGE_S_DEFAULT = 43200  # 12h -- long enough for a real sweep
_GPU_BUSY_REASONS = {"experiment"}  # allowlist, not passthrough


def _sentinel_path() -> str:
    from capture import config  # lazy: this package must not pull heavy deps at import time (see module docstring)

    return os.path.join(config.get_data_dir(), GPU_BUSY_SENTINEL)


def _read_sentinel() -> Optional[dict]:
    """Read and validate the GPU_BUSY sentinel, or None if it is absent,
    unreadable, malformed, stale, or names a dead pid.

    The entire body is one broad except -- this function must be incapable
    of raising (D-03: fail open, always). On success the returned dict also
    carries `_age_s` (seconds since the sentinel's mtime), a private key the
    caller uses for the elapsed-time suffix; it cannot collide with the
    sentinel's own JSON keys (reason/pid/note, per deploy/gpu-busy.sh)."""
    try:
        path = _sentinel_path()
        age_s = time.time() - os.stat(path).st_mtime

        raw_max_age = os.environ.get("TWIN_GPU_BUSY_MAX_AGE_S", str(_GPU_BUSY_MAX_AGE_S_DEFAULT))
        try:
            max_age_s = int(raw_max_age)
        except ValueError:
            max_age_s = _GPU_BUSY_MAX_AGE_S_DEFAULT
        if age_s >= max_age_s:
            return None

        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return None

        if data.get("reason") not in _GPU_BUSY_REASONS:
            return None

        pid = data.get("pid")
        if pid is not None:
            # os.kill(pid, 0) sends nothing; it raises ProcessLookupError when the
            # pid is gone and PermissionError when the process EXISTS but belongs
            # to another user. EPERM therefore means ALIVE, and swallowing it as
            # "dead" silently disabled experimenting mode for any sweep launched
            # under a different user -- observed on k2 with a root-owned pid,
            # where the sentinel read as idle and the twin would have reported
            # the wrong thing (quick task 260903-1nn).
            try:
                os.kill(int(pid), 0)
            except PermissionError:
                pass  # exists, just not ours to signal

        data["_age_s"] = age_s
        return data
    except Exception:
        return None


def busy_reason() -> Optional[str]:
    """The current busy reason -- "training", "experiment", or None.

    is_training() is checked FIRST, so a live /train run always wins over
    any sentinel (D-04): the training reason never depends on, or is
    overridden by, an experiment sentinel."""
    if is_training():
        return "training"
    sentinel = _read_sentinel()
    if sentinel is None:
        return None
    return sentinel.get("reason")


def busy_wait_message() -> Optional[str]:
    """The user-facing busy reply for the current busy_reason(), or None
    when not busy. For "training" this is training_wait_message() itself,
    unchanged (D-04). For "experiment" the text deliberately contains no
    word from the train/training/trained/learning family -- the whole point
    of this task is that a user must not think their data is being learned
    from during an experiment. The sentinel's `note` is never interpolated
    into this string (D-06 -- it may carry an internal task id); it is
    printed server-side only, for an operator to see which experiment
    claimed the GPU."""
    reason = busy_reason()
    if reason is None:
        return None
    if reason == "training":
        return training_wait_message()
    if reason != "experiment":
        return None

    sentinel = _read_sentinel()
    if sentinel is None:
        # Became stale / the pid died between this call and busy_reason()'s
        # read above -- fail open rather than report a reason with no text.
        return None

    note = sentinel.get("note")
    if note:
        print(f"[twin] GPU busy with experiment: {note}", flush=True)

    base = "⏳ The GPU is busy running experiments right now. I'll be able to answer shortly."
    age_s = sentinel.get("_age_s")
    if not isinstance(age_s, (int, float)):
        return base
    minutes, seconds = divmod(int(age_s), 60)
    elapsed = f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"
    return f"{base} (elapsed: {elapsed})"


def busy_badge() -> tuple[str, str]:
    """The (emoji, label) badge for the current busy_reason(). The training
    pair is exactly ("🔧", "Training") -- what harness.py returns today --
    and must not drift; experiment gets a distinct emoji and a label that is
    never "Training"; not busy returns ("", "")."""
    reason = busy_reason()
    if reason == "training":
        return ("🔧", "Training")
    if reason == "experiment":
        return ("⏳", "GPU busy")
    return ("", "")
