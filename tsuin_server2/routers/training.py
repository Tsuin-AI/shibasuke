"""Training dispatch/poll/status + D-06 trigger config (TRN-01, TRN-02 wiring).

Mirrors routers/config.py's exact structure (APIRouter + require_secret +
Depends(get_store)). This router NEVER imports `modal` directly (D-01) --
every trigger path goes through the module-level TrainingDispatcher
instance below; the Modal-specific sync-back step
(ModalTrainingDispatcher.sync_adapter_files) is also only reached through
that same instance, never by importing `modal` in this file.

Provider selection is config-driven (D-01b): TWIN_TRAINING_PROVIDER
(capture.config.get_training_provider) picks LocalTrainingDispatcher
(default -- the on-device MPS provider, no cloud spend), ModalTrainingDispatcher
("modal" -- retained as a reference/deferred provider), RemoteHTTPTrainingDispatcher
("remote" -- a dedicated GPU box's backend over HTTP), or SageMakerTrainingDispatcher
("sagemaker" -- AWS SageMaker training-job offload, now implemented behind
this same seam). "local", "modal", "remote", and "sagemaker" are the
recognized TWIN_TRAINING_PROVIDER values; any other value fails safe to
"local" (threat T-03-16). No endpoint body below branches on which provider
is active -- the ONLY selection point is _make_dispatcher(); dispatch/status/
complete_job are provider-agnostic and reused unchanged from 03-03.

Security (RESEARCH.md Security Domain / threat T-03-06): this router
triggers real cloud GPU cost, so it sits behind require_secret like every
other router -- no new/worsened auth gap, but a higher-value target.

Sync-back wiring (must_haves key_link: "job done -> fetch_result -> adapter
files -> register_adapter_version -> register_adapter"): the human-verify
checkpoint's own verification steps only ever POST /dispatch once and then
poll GET /{job_id}/status until it reports "done" -- there is no separate
"complete" step for a human to call. So GET /{job_id}/status itself performs
the sync-back as a side effect the FIRST time it observes "done" for a given
job_id (guarded by `_completed_job_ids` so re-polling an already-completed
job never double-registers a version or double-loads the adapter).
`_job_dev_ids` remembers which dev_id a job_id belongs to (set at dispatch
time) so the status endpoint doesn't need the caller to repeat dev_id on
every poll.

D-06 trigger modes: manual (POST /dispatch, above) + scheduled off-hours
(run_scheduled_trigger_loop, wired non-blocking from main.py's startup hook,
mirroring twin/discord_bots.py's run_all_bots convention) are both wired for
the MVP; auto-after-N (capture.config.get_auto_train_after_n) is read but
not wired to any auto-firing code path (config-only, off by default).
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import twin as _twin
from capture.config import (
    get_train_min_corrections,
    get_training_provider,
    get_training_schedule,
    get_triad_gate_enabled,
    is_within_training_window,
)
from capture.row_review import handle_row_review_command
from capture.security import require_secret
from storage.corpus_store import CorpusStore
from storage.provider import get_store
from training.dataset_builder import count_corrections
from training.dispatcher_local import LocalTrainingDispatcher
from training.dispatcher_modal import ModalTrainingDispatcher

router = APIRouter(prefix="/training", tags=["training"], dependencies=[Depends(require_secret)])


# --- D-04: the triad gate ON the promotion path, not beside it -------------------
# RESEARCH.md Finding 7a: `complete_job` had NO gate at all, and `POST /activate`
# was guarded only by an `os.path.isdir` existence check -- this is the exact shape
# of the S2 v6 incident this phase exists to prevent. `teacher_triad_gates.
# require_triad_pass` (07-05) is the ONE function every activation call site below
# consults, so a hand-edited verdict string cannot slip through any of them.
TRIAD_GATE_REQUIRED_ENV = "TWIN_TRIAD_GATE_REQUIRED"
"""Read at call time, default True. There is DELIBERATELY no value of this variable
that makes a missing or malformed triad record pass -- it only selects between
refusing and refusing-loudly (log verbosity), never between refusing and allowing.
An operator who must ship a failing adapter uses D-03's recorded teacher_approval
override (itself validated inside require_triad_pass, not here), never an env flag.
Do not add a bypass on the assumption one was intended -- T-07-32 is exactly this
failure mode ("no gate configured" silently read as "allow")."""


def _triad_record_path(store, dev_id: str, version: int) -> str:
    """The sibling record `dispatcher.sync_adapter_files`/`download_adapter` already
    carries back for free (D-12): `download_adapter` tars the WHOLE `v{version}`
    directory and the SageMaker dispatcher syncs the whole S3 prefix, so no new sync
    mechanism is needed for this file to exist locally once training finishes."""
    from training.teacher_triad_gates import TRIAD_RECORD_NAME  # noqa: PLC0415

    return f"{store.adapters_dir(dev_id)}/v{version}/{TRIAD_RECORD_NAME}"


def _require_triad_or_refuse(store, dev_id: str, version: int):
    """Delegates to `teacher_triad_gates.require_triad_pass` -- the ONE function
    every activation call site consults (D-04) -- and returns its `(allowed,
    verdict, blocking_legs, detail)` 4-tuple unchanged. An unavailable gate module
    is treated as UNKNOWN-blocks (T-07-33: elevation of privilege via "instrument
    missing, so nothing gates"), never as a pass-through."""
    try:
        path = _triad_record_path(store, dev_id, version)
        from training.teacher_triad_gates import require_triad_pass  # noqa: PLC0415
    except (ImportError, OSError) as exc:
        # OSError: teacher_triad_gates -> teacher_ship_corpus -> teacher_style execs
        # TEACHER_TWIN_DIR/app.py at import time, so a box without teacher_twin/
        # raises FileNotFoundError (an OSError, NOT an ImportError). Still UNKNOWN-blocks.
        detail = f"teacher_triad_gates unavailable: {type(exc).__name__}: {exc}"
        return False, "UNKNOWN", ["gate-unavailable"], detail
    return require_triad_pass(path)


def _safe_triad_record_path(store, dev_id: str, version: int) -> "str | None":
    """Best-effort record path for logging/response bodies -- never raises, so a
    gate-unavailable ImportError (handled above) doesn't ALSO crash the caller
    trying to report where it looked. Tolerates a gate-unavailable ImportError OR
    OSError (a box without teacher_twin/ raises FileNotFoundError on import)."""
    try:
        return _triad_record_path(store, dev_id, version)
    except (ImportError, OSError):
        return None


def _triad_record_extras(record_path: "str | None") -> dict:
    """Best-effort `record_sha256`/`override` read directly from the sibling
    record, for `mark_adapter_promoted`'s registry entry (T-07-34: the exception
    must be visible in the REGISTRY, not only in the sibling record).
    `require_triad_pass` itself returns only the 4-tuple documented at its call
    sites above, not the full record, so this is a separate, tolerant read."""
    if not record_path:
        return {}
    try:
        import json as _json  # noqa: PLC0415

        with open(record_path, "r", encoding="utf-8") as f:
            record = _json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict):
        return {}
    return {"record_sha256": record.get("record_sha256"), "override": record.get("override")}


def _log_triad_refusal(dev_id: str, version: int, verdict: str, blocking_legs, record_path, detail: str) -> None:
    """`TRIAD_GATE_REQUIRED_ENV` ("TWIN_TRIAD_GATE_REQUIRED") governs ONLY whether
    this log line includes the full `detail` string (verbose, the default) or a
    terse summary -- it NEVER governs whether the refusal happens. Every falsy
    spelling ("0"/"false"/"no"/"") still refuses; only the log verbosity
    changes."""
    raw = os.environ.get(TRIAD_GATE_REQUIRED_ENV, "true")
    verbose = str(raw).strip().lower() not in ("0", "false", "no", "")
    msg = (f"[training] triad gate REFUSED activation for dev_id={dev_id!r} v{version}: "
          f"verdict={verdict} blocking_legs={blocking_legs} record={record_path}")
    if verbose:
        msg += f" detail={detail}"
    print(msg, flush=True)


def _make_dispatcher():
    """Config-driven provider factory (D-01b): reads
    capture.config.get_training_provider() (TWIN_TRAINING_PROVIDER, default
    "local") and returns the matching concrete TrainingDispatcher. This is
    the ONLY place provider selection happens -- every endpoint below calls
    the module-level `dispatcher` instance without knowing or caring which
    provider it is."""
    provider = get_training_provider()
    if provider == "remote":
        # Ship jobs to a dedicated remote GPU box over SSH (dispatcher_remote).
        # Lazily imported so its env-var requirements only bind when selected.
        from training.dispatcher_remote import RemoteHTTPTrainingDispatcher

        return RemoteHTTPTrainingDispatcher()
    if provider == "modal":
        return ModalTrainingDispatcher()
    if provider == "sagemaker":
        # AWS SageMaker training-job offload (dispatcher_sagemaker). Lazily
        # imported so its TWIN_SAGEMAKER_* env-var requirements only bind
        # when this provider is actually selected (mirrors the "remote"
        # branch above).
        from training.dispatcher_sagemaker import SageMakerTrainingDispatcher

        return SageMakerTrainingDispatcher()
    return LocalTrainingDispatcher()


# One concrete TrainingDispatcher instance for the whole process, selected
# via _make_dispatcher() above. Swapping providers means setting
# TWIN_TRAINING_PROVIDER -- no endpoint below branches on which provider is
# active.
dispatcher = _make_dispatcher()

# In-memory bookkeeping (single-process MVP -- mirrors this project's
# existing in-memory-state conventions, e.g. twin.SERVER / _twin_bots_launched
# in main.py; not persisted, acceptable for the walking-skeleton demo).

# --- Style pre-training corpus: cursor + persistent snapshot ------------------
# style_rows.jsonl is append-only and read in file order, so "what has already
# been trained on" is just an integer offset into it, kept in the KV store. Each
# run continually pre-trains on the rows AFTER the cursor (the sentences the twin
# has not seen yet) and the cursor advances only once the run SUCCEEDS — a failed
# run must not silently burn those sentences forever.
#
# This pairs with the style SNAPSHOT (adapters/style/): the snapshot accumulates
# style across runs, so training each new sentence exactly once is what "acquire
# the style over time" actually means. (With a fresh LoRA every run there is no
# accumulation, and a cursor would be pointless — hence both, or neither.)
STYLE_CURSOR_KEY = "style_cursor"


def _style_adapter_dir(store, dev_id: str) -> str:
    return os.path.join(store.adapters_dir(dev_id), "style")


def _style_plan(store, dev_id: str) -> dict:
    """Config fragment for the style phase: the unseen slice + snapshot paths."""
    all_style = store.list_style_rows(dev_id)
    cursor = int(store.get_kv(dev_id).get(STYLE_CURSOR_KEY, 0) or 0)
    cursor = max(0, min(cursor, len(all_style)))  # tolerate a corpus that shrank
    fresh = all_style[cursor:]
    snapshot = _style_adapter_dir(store, dev_id)
    return {
        "style_rows": fresh,
        # Resume only from a snapshot that actually exists; otherwise start clean.
        "style_adapter_path": snapshot if os.path.isdir(snapshot) else None,
        "style_adapter_save_dir": snapshot,
        "_style_cursor_end": cursor + len(fresh),
    }


def _advance_style_cursor(store, dev_id: str, cursor_end: int) -> None:
    """Mark the style slice as trained. Called ONLY after a successful run."""
    store.set_kv(dev_id, {STYLE_CURSOR_KEY: int(cursor_end)})


_job_dev_ids: dict[str, str] = {}
# Pending style-cursor end per dev_id, set at dispatch and committed only once
# the run succeeds (a failed run must not burn those sentences).
_style_cursor_ends: dict[str, int] = {}
_completed_job_ids: set[str] = set()

def _below_train_floor(rows: list) -> "tuple[bool, int, int]":
    """Train-floor gate (quick 261031-rmz, `TWIN_TRAIN_MIN_CORRECTIONS`).

    Returns `(blocked, n_corrections, floor)`. The floor defaults to 0 = no
    floor, in which case this returns `(False, 0, 0)` WITHOUT inspecting the
    rows at all -- every current caller is byte-for-byte unchanged. When the
    floor is > 0, `blocked` is True iff the well-formed, non-pruned 4-turn
    correction count (`count_corrections`) is below it. One function consulted
    by all three dispatch entry points so they can never disagree."""
    floor = get_train_min_corrections()
    if floor <= 0:
        return False, 0, floor
    n = count_corrections(rows)
    return n < floor, n, floor


_DEFAULT_SCHEDULED_TRIGGER_DEV_ID = "demo-dev"
_DEFAULT_SCHEDULE_CHECK_INTERVAL_S = 300  # 5 minutes
_last_scheduled_dispatch_date: str | None = None


class TrainingDispatchRequest(BaseModel):
    dev_id: str


@router.get("/health")
def health():
    return {"status": "ok", "router": "training"}


@router.post("/dispatch")
def dispatch_training(payload: TrainingDispatchRequest, store: CorpusStore = Depends(get_store)):
    """Manual trigger (D-06). Returns a job_id immediately -- dispatch()
    never blocks on the training run itself (TRN-01)."""
    dev_id = payload.dev_id
    rows = store.list_training_rows(dev_id)
    blocked, n_corr, floor = _below_train_floor(rows)
    if blocked:
        print(f"[training] /dispatch skipped for {dev_id!r}: below train floor "
              f"({n_corr} < {floor} corrections, TWIN_TRAIN_MIN_CORRECTIONS)", flush=True)
        raise HTTPException(
            status_code=409,
            detail=f"below train floor ({n_corr} < {floor} corrections); "
                   f"collect more corrections or lower TWIN_TRAIN_MIN_CORRECTIONS",
        )
    next_version = len(store.list_adapter_versions(dev_id)) + 1
    # style_rows is a SIBLING corpus (raw developer sentences) consumed only by the
    # style pre-training phase — never mixed into `rows`, which SFT/DPO/RL all read.
    _plan = _style_plan(store, dev_id)
    config = {"rows": rows, "version": next_version,
              "warm_start_path": store.get_active_adapter(dev_id), **_plan}
    _style_cursor_ends[dev_id] = _plan["_style_cursor_end"]
    job_id = dispatcher.dispatch(dev_id, config)
    _job_dev_ids[job_id] = dev_id
    return {"job_id": job_id}


@router.get("/{job_id}/status")
def training_status(job_id: str, store: CorpusStore = Depends(get_store)):
    status = dispatcher.poll(job_id)
    if status == "done" and job_id not in _completed_job_ids:
        dev_id = _job_dev_ids.get(job_id)
        if dev_id is not None:
            complete_job(dev_id, job_id, store=store)
        _completed_job_ids.add(job_id)
    return {"status": status}


@router.post("/train")
async def train_now(payload: TrainingDispatchRequest, store: CorpusStore = Depends(get_store)):
    """Manual `/train` trigger shared by the frontend and Discord surfaces.

    Fire-and-forget: kick off the full run_manual_training flow (dispatch ->
    poll -> sync-back + live-activate) as a background task and return
    immediately, so the caller (the Electron app's `/train`, or a self-issued
    request) does not block on the multi-minute run and does NOT need to poll
    the status endpoint itself for activation to happen. Progress is silent
    here (notify is a no-op); the Discord surface passes a channel notifier
    instead. Uses its own store handle inside the task (not the request-scoped
    one, which does not outlive the request)."""

    async def _silent(_text: str) -> None:
        return None

    asyncio.create_task(run_manual_training(payload.dev_id, _silent))
    return {"status": "started", "dev_id": payload.dev_id}


class RowReviewCommand(BaseModel):
    dev_id: str
    action: str = Field(max_length=16)  # list | show | prune | unprune
    args: str = Field(default="", max_length=200)


@router.post("/row-review")
async def row_review(payload: RowReviewCommand):
    """Owner row-review commands (/list-rs, /show-rs, /prune-rs, /unprune-rs) for
    the desktop chat; dispatches to capture.row_review. Returns {"text": ...}.
    Unknown actions are handled by the capture layer (it returns a usage string)."""
    return await handle_row_review_command(
        payload.dev_id, (payload.action or "").strip().lower(), payload.args or ""
    )


class ActivateAdapterRequest(BaseModel):
    dev_id: str
    version: int


@router.post("/activate")
def activate_adapter(payload: ActivateAdapterRequest, store: CorpusStore = Depends(get_store)):
    """Register + hot-swap an adapter that already exists on THIS box's disk at
    adapters_dir/v{version} into the live twin, WITHOUT a restart.

    This closes the loop when training runs on a SEPARATE machine (a dedicated
    GPU box / SageMaker) rather than in-process: the trained adapter's files are
    synced onto this serving box first (deploy/sync-adapter-to-serving.sh copies
    them under adapters_dir/v{version}), then this endpoint makes it live using
    the SAME LoRA hot-swap complete_job uses after a local run
    (_activate_adapter -> TwinAdapterServer.register_adapter, RESEARCH Pitfall 8).
    Idempotent on the registry: a re-activation of an already-registered version
    still hot-swaps."""
    dev_id = payload.dev_id
    version = payload.version
    local_path = f"{store.adapters_dir(dev_id)}/v{version}"
    if not os.path.isdir(local_path):
        raise HTTPException(status_code=404, detail=f"adapter dir not found: {local_path}")
    try:
        store.register_adapter_version(dev_id, version, {"source": "remote-sync"})
    except Exception:
        pass  # already registered (e.g. re-activation) -- the hot-swap below is still valid

    # D-04: the gate, strictly BEFORE the hot-swap. `_activate_adapter` is never
    # edited -- the check happens once, here, never inside it.
    if get_triad_gate_enabled():
        allowed, verdict, blocking_legs, detail = _require_triad_or_refuse(store, dev_id, version)
    else:
        allowed, verdict, blocking_legs, detail = (
            True, "disabled", [], "triad gate disabled by explicit config (TWIN_TRIAD_GATE)")
        print(f"[training] triad gate BYPASSED by explicit config (TWIN_TRIAD_GATE) "
              f"for {dev_id} v{version}", flush=True)
    record_path = _safe_triad_record_path(store, dev_id, version)
    if not allowed:
        _log_triad_refusal(dev_id, version, verdict, blocking_legs, record_path, detail)
        # 409: the request is well-formed and authorised -- it is the resource's
        # (the adapter's promotion) state that conflicts, not the request itself.
        raise HTTPException(status_code=409, detail={
            "refused": True, "verdict": verdict, "blocking_legs": blocking_legs,
            "record": record_path, "why": detail,
        })

    server = _twin.get_server()
    _activate_adapter(server, f"v{version}", local_path)
    _activate_adapter(server, dev_id, local_path)

    try:
        store.mark_adapter_promoted(dev_id, version, {
            "verdict": verdict, "blocking_legs": blocking_legs,
            **_triad_record_extras(record_path),
        })
    except Exception as exc:  # noqa: BLE001 - never let bookkeeping break a successful activation
        print(f"[training] mark_adapter_promoted failed: {type(exc).__name__}: {exc}", flush=True)

    return {"activated": True, "dev_id": dev_id, "version": version, "path": local_path,
            "triad_verdict": verdict}


class ServingModeRequest(BaseModel):
    mode: str  # "offloaded" | "active"


@router.post("/serving-mode")
def serving_mode(payload: ServingModeRequest):
    """Let an out-of-process deploy driver (e.g. run-full-loop-single.sh)
    tell THIS serving box to evict or rebuild the twin model around an
    out-of-band training run it orchestrates itself (as opposed to
    run_manual_training's in-process /train flow above, which already does
    its own unload/reload). Reuses the SAME unload_twin_model/
    reload_twin_model/set_training machinery -- no separate model-eviction
    path.

    Ordering is the correctness point (see module docstring / PLAN):
    - "offloaded": set_training(True) FIRST (so /complete, /travel/chat,
      /skills/*, /questionnaire/* start degrading with 503 immediately),
      THEN unload_twin_model() frees the GPU/host RAM.
    - "active": reload_twin_model() FIRST (model back in memory), THEN
      set_training(False) resumes normal serving -- never flip the flag
      before the model is actually usable again.

    Idempotent: unload_twin_model()/reload_twin_model() are both idempotent,
    so repeated calls with the same mode are safe.
    """
    import main as _main

    if payload.mode == "offloaded":
        _twin.set_training(True)
        _main.unload_twin_model()
    elif payload.mode == "active":
        _main.reload_twin_model()
        _twin.set_training(False)
    else:
        raise HTTPException(status_code=422, detail=f"bad mode: {payload.mode}")
    return {"mode": payload.mode, "training": _twin.is_training()}


# --- Remote-training SERVER endpoints -------------------------------------
# These run on a dedicated training box; a serving box's RemoteHTTPTrainingDispatcher
# (dispatcher_remote.py) calls them to run a job here with rows it supplies, poll
# it, read the result, and download the trained adapter. All secret-gated (router
# dependency). The serving box does its OWN complete_job (sync-back + hot-swap).


class DispatchWithRowsRequest(BaseModel):
    dev_id: str
    rows: list
    version: int


@router.post("/dispatch-with-rows")
def dispatch_with_rows(payload: DispatchWithRowsRequest):
    """Dispatch training on THIS box using rows passed in the request (not this
    box's local corpus), so a remote caller trains on the freshest corpus."""
    job_id = dispatcher.dispatch(payload.dev_id, {"rows": payload.rows, "version": payload.version})
    _job_dev_ids[job_id] = payload.dev_id
    return {"job_id": job_id}


@router.get("/job/{job_id}/state")
def job_state(job_id: str):
    """Poll-only status (running|done|failed), no side effects — the remote
    caller runs sync-back + activation on its own serving box."""
    return {"status": dispatcher.poll(job_id)}


@router.get("/job/{job_id}/result")
def job_result(job_id: str):
    """The completed job's result dict (adapter_path on THIS box, stage, version, metrics)."""
    return dispatcher.fetch_result(job_id)


@router.get("/adapter/{dev_id}/{version}")
def download_adapter(dev_id: str, version: int, store: CorpusStore = Depends(get_store)):
    """Stream a tar.gz of adapters_dir/v{version} so a remote serving box can
    pull the freshly-trained adapter back and hot-swap it."""
    adir = store.adapters_dir(dev_id)
    vdir = os.path.join(adir, f"v{version}")
    if not os.path.isdir(vdir):
        raise HTTPException(status_code=404, detail=f"adapter not found: {vdir}")
    proc = subprocess.Popen(["tar", "czf", "-", "-C", adir, f"v{version}"], stdout=subprocess.PIPE)

    def _gen():
        try:
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            proc.stdout.close()
            proc.wait()

    return StreamingResponse(_gen(), media_type="application/gzip")


# --- D-21: the SERVING ledger -- one read path, visibility only -----------------
# RESEARCH.md Finding 7e: `set_active_adapter`/`get_active_adapter` DURABILITY is
# already fixed (main.py's `_discover_adapter_paths` prefers the persisted pointer
# at boot) -- this section adds VISIBILITY only, and touches no activation path.


def _read_triad_sibling_record(vdir: str) -> "tuple[dict | None, str, str]":
    """Read `TRIAD_RECORD_NAME` out of an adapter version directory, never
    raising for a missing/malformed record -- those are ledger STATES to
    display (`record_status` "ABSENT"/"MALFORMED"), not server errors."""
    import json as _json  # noqa: PLC0415
    from training.teacher_triad_gates import TRIAD_RECORD_NAME  # noqa: PLC0415

    record_path = os.path.join(vdir, TRIAD_RECORD_NAME)
    if not os.path.isfile(record_path):
        return None, "ABSENT", record_path
    try:
        with open(record_path, "r", encoding="utf-8") as f:
            record = _json.load(f)
    except (OSError, ValueError):
        return None, "MALFORMED", record_path
    if not isinstance(record, dict):
        return None, "MALFORMED", record_path
    return record, "LOADED", record_path


def _serving_version_from_path(path: str) -> "int | None":
    """Derive the version number from the active pointer's trailing `v{N}`
    path segment. Returns None if the path doesn't end in that shape (e.g. a
    hand-set env default that isn't a versioned directory)."""
    base = os.path.basename(os.path.normpath(path))
    if base.startswith("v") and base[1:].isdigit():
        return int(base[1:])
    return None


def _serving_ledger(store, dev_id: str) -> dict:
    """D-21/CL-04: assemble the serving ledger from THREE sources and guess
    nothing -- `store.get_active_adapter(dev_id)` for the live pointer (the
    SAME value `main._discover_adapter_paths` prefers at boot), `store.
    list_adapter_versions(dev_id)` for the registry (07-06's resolved
    last-append-wins view, so `promoted` reflects the promotion append), and
    each version's own sibling `tt-triad-record.json`.

    T-07-38 (HARD CONSTRAINT 1): every displayed verdict is RE-DERIVED from
    the record's per-leg `state` via `teacher_triad_gates.triad_verdict`/
    `_recompute_triad_verdict` -- this function never reads a record's own
    top-level `verdict` string. Imported lazily, matching 07-05/07-06's own
    "heavy/gate imports inside the function" convention.

    T-07-39: a stale or missing pointer/record is a DISPLAYABLE STATE, never
    a 500 and never silently hidden as "nothing is serving" -- that silence
    is exactly the G1 defect this plan closes.
    """
    try:
        from training.teacher_triad_gates import (  # noqa: PLC0415
            LEG_ORDER,
            _recompute_triad_verdict,
            triad_verdict as _triad_verdict,
        )
    except Exception:
        # Serving-only / OSS builds ship without the training-side triad gate
        # (teacher_twin/ and its heavy deps are excluded), so the promotion
        # verdict cannot be re-derived here. Degrade to an honest UNKNOWN
        # rather than 500 -- exactly T-07-39's "a missing record is a
        # DISPLAYABLE STATE, never a 500" contract, applied to a missing gate.
        LEG_ORDER = ("behavior", "voice", "thinking")

        def _recompute_triad_verdict(_record):  # type: ignore[misc]
            return "UNKNOWN"

        def _triad_verdict(_legs):  # type: ignore[misc]
            return "UNKNOWN", []

    registry_entries = store.list_adapter_versions(dev_id)
    by_version = {e.get("version"): e for e in registry_entries if isinstance(e, dict)}

    active_path = store.get_active_adapter(dev_id)
    serving: "dict | None" = None
    why_null: "str | None" = None

    if not active_path:
        why_null = (f"No adapter has been activated for dev_id={dev_id!r} yet -- "
                   f"the base model is answering.")
    else:
        serving_version = _serving_version_from_path(active_path)
        record, record_status, record_path = _read_triad_sibling_record(active_path)
        if record_status == "LOADED":
            verdict = _recompute_triad_verdict(record)
            legs_raw = record.get("legs") if isinstance(record.get("legs"), dict) else {}
            legs = {leg: (legs_raw.get(leg) or {}).get("state", "UNKNOWN") for leg in LEG_ORDER}
        else:
            # ABSENT or MALFORMED never yields a pass -- UNKNOWN, never trusted.
            verdict = "UNKNOWN"
            legs = None
        registry_entry = by_version.get(serving_version) if serving_version is not None else None
        serving = {
            "version": serving_version,
            "path": active_path,
            "path_exists": os.path.isdir(active_path),
            "adapter_sha256": record.get("adapter_sha256") if record else None,
            "triad_verdict": verdict,
            "legs": legs,
            "n_train": record.get("n_train") if record else None,
            "corpus_sha256": record.get("corpus_sha256") if record else None,
            "realised_heldout": record.get("realised_heldout") if record else None,
            "promoted_at": (registry_entry or {}).get("promoted_at"),
            "record": record_path,
            "record_status": record_status,
        }

    versions = []
    for entry in registry_entries:
        version = entry.get("version")
        vdir = os.path.join(store.adapters_dir(dev_id), f"v{version}")
        record, record_status, _unused_path = _read_triad_sibling_record(vdir)
        legs_for_verdict: dict = {}
        if record_status == "LOADED":
            legs_raw = record.get("legs") if isinstance(record.get("legs"), dict) else {}
            legs_for_verdict = {leg: legs_raw.get(leg) for leg in LEG_ORDER}
        v_verdict, v_blocking = _triad_verdict(legs_for_verdict)
        versions.append({
            "version": version,
            "promoted": bool(entry.get("promoted")),
            "triad_verdict": v_verdict,
            "blocking_legs": v_blocking,
            "is_serving": serving is not None and version == serving.get("version"),
        })

    return {"dev_id": dev_id, "serving": serving, "versions": versions, "why_null": why_null}


@router.get("/serving/{dev_id}")
def serving_version(dev_id: str, store: CorpusStore = Depends(get_store)):
    """D-21/CL-04: which adapter version is SERVING right now, and did it
    pass? Registered alongside the other prefixed GETs (`/job/...`,
    `/adapter/...`), not the bare `GET /{job_id}/status` route above --
    `/{job_id}/status` requires its SECOND path segment to be the literal
    "status", so a request to `/training/serving/{dev_id}` (second segment
    is the dev id, never literally "status") can never be shadowed by it
    regardless of registration order; kept here for locality with this
    file's other read-only GETs. This handler adds a read path only -- it
    calls no activation/hot-swap code and edits no adapter/registry state."""
    return _serving_ledger(store, dev_id)


_DEFAULT_TRAIN_NOTIFY_TIMEOUT_S = 14400  # 4h — comfortably past any run this corpus size produces


def _default_max_wait_s() -> int:
    """TWIN_TRAIN_NOTIFY_TIMEOUT_S, read at CALL time (not import time) so it
    can be changed without a code edit. This governs ONLY how long
    `run_manual_training`'s notifier keeps polling and reporting progress —
    it does NOT change training behaviour: the dispatched job runs to
    completion and activates in its own isolated subprocess regardless of
    whether this loop is still watching. Raising it just means the ✅/⚠️
    completion message has a longer window to actually get posted, instead
    of the loop giving up mid-run and going silent."""
    raw = os.environ.get("TWIN_TRAIN_NOTIFY_TIMEOUT_S")
    if not raw:
        return _DEFAULT_TRAIN_NOTIFY_TIMEOUT_S
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_TRAIN_NOTIFY_TIMEOUT_S


async def run_manual_training(dev_id: str, notify, store: CorpusStore | None = None,
                              poll_interval_s: int = 5, max_wait_s: int | None = None) -> str:
    """Dispatch a training job for `dev_id`, poll it to completion, run the same
    sync-back + live-activation the status endpoint does on "done", and report
    progress through the async `notify(text)` callback. Returns the terminal
    status: "no-data" | "below-floor" | "dispatch-error" | "done" |
    "activate-error" | "gate-blocked" | "failed" | "timeout". D-13: order is train -> gate ->
    activate -> notify; "gate-blocked" means the triad gate refused the
    activation and the incumbent adapter keeps serving -- the notifier names
    the blocking leg rather than reporting a plain success.

    `max_wait_s`: how long the NOTIFIER keeps watching/polling before giving
    up and reporting "timeout" -- NOT how long training itself is allowed to
    run (the dispatched job runs to completion and activates regardless, in
    an isolated subprocess). Defaults to `TWIN_TRAIN_NOTIFY_TIMEOUT_S`
    (4h) when the caller doesn't pass an explicit value, so tests can still
    pass a tiny value and the env var only supplies the default.

    Never raises out to the caller — a training crash surfaces as "failed" via
    notify, not an exception (LocalTrainingDispatcher runs training in an
    isolated subprocess, so a local OOM/crash cannot take down the backend)."""
    if store is None:
        store = get_store()
    if max_wait_s is None:
        max_wait_s = _default_max_wait_s()

    rows = store.list_training_rows(dev_id)
    if not rows:
        await notify(f"No training data for {dev_id!r} yet — capture some feedback first.")
        return "no-data"
    blocked, n_corr, floor = _below_train_floor(rows)
    if blocked:
        print(f"[training] manual training skipped for {dev_id!r}: below train floor "
              f"({n_corr} < {floor} corrections, TWIN_TRAIN_MIN_CORRECTIONS)", flush=True)
        await notify(f"Not training {dev_id!r} yet — {n_corr} corrections is below the "
                     f"train floor of {floor}. Keep correcting me and try again.")
        return "below-floor"

    next_version = len(store.list_adapter_versions(dev_id)) + 1
    # Mark training-in-progress for the whole run so handle_question replies
    # "I'm training" instead of contending with the training subprocess.
    _twin.set_training(True)
    # Free the serving model's GPU memory so the training subprocess gets the
    # whole GPU (single-box: training and serving share one GPU). While
    # unloaded, handlers reply "Training in progress. Please wait...". The model
    # is guaranteed to be rebuilt in the finally, whatever the outcome.
    _unloaded = False
    _reloaded = False

    def _reload_model_once():
        nonlocal _reloaded
        if _reloaded:
            return
        _reloaded = True
        try:
            import main as _main
            _main.reload_twin_model()
        except Exception as exc:  # noqa: BLE001 - log, never propagate
            print(f"[training] serving-model reload failed: {type(exc).__name__}: {exc}", flush=True)

    try:
        try:
            import main as _main
            _main.unload_twin_model()
            _unloaded = True
        except Exception as exc:  # noqa: BLE001 - unload is best-effort; keep training
            print(f"[training] serving-model unload skipped: {type(exc).__name__}: {exc}", flush=True)
        try:
            _plan = _style_plan(store, dev_id)
            _style_cursor_ends[dev_id] = _plan["_style_cursor_end"]
            job_id = dispatcher.dispatch(dev_id, {
                "rows": rows, "version": next_version,
                "warm_start_path": store.get_active_adapter(dev_id), **_plan,
            })
        except Exception as exc:  # noqa: BLE001 - report, never propagate
            await notify(f"Could not start training: {type(exc).__name__}: {exc}")
            return "dispatch-error"
        _job_dev_ids[job_id] = dev_id
        await notify(f"🔧 Training started for {dev_id} (job {job_id[:8]}, v{next_version}). "
                     f"Ask me again in a few minutes — I'll post here when it's done.")

        elapsed = 0
        while elapsed < max_wait_s:
            await asyncio.sleep(poll_interval_s)
            elapsed += poll_interval_s
            status = dispatcher.poll(job_id)
            if status == "done":
                # Rebuild the serving model BEFORE the activation hot-swap
                # (complete_job -> register_adapter needs a live model).
                _reload_model_once()
                gate_blocked = False
                blocking_legs: list = []
                activated_verdict = None
                if job_id not in _completed_job_ids:
                    try:
                        complete_entry = complete_job(dev_id, job_id, store=store)
                        _completed_job_ids.add(job_id)
                    except Exception as exc:  # noqa: BLE001
                        await notify(f"Training finished but activation failed: {type(exc).__name__}: {exc}")
                        return "activate-error"
                    gate_blocked = not complete_entry.get("activation_allowed", True)
                    blocking_legs = complete_entry.get("triad_blocking_legs") or []
                    activated_verdict = complete_entry.get("triad_verdict")
                if gate_blocked:
                    # D-01/D-13: the incumbent keeps serving -- say so, and name
                    # the blocking leg, rather than reporting a plain success.
                    await notify(
                        f"🚫 Training complete but the triad gate REFUSED activation "
                        f"(blocking: {', '.join(blocking_legs) or 'unknown'}). "
                        f"The incumbent adapter keeps serving.")
                    return "gate-blocked"
                try:
                    result = dispatcher.fetch_result(job_id)
                    ver = result.get("version", next_version)
                    stage = (result.get("metrics") or {}).get("stage")
                    passed_legs = [leg for leg in ("behavior", "voice", "thinking")
                                  if leg not in blocking_legs]
                    await notify(f"✅ Training complete — adapter v{ver} synced & activated live "
                                f"(stage={stage}; legs passed: {', '.join(passed_legs)})."
                                + (" (triad gate disabled on this box)"
                                   if activated_verdict == "disabled" else ""))
                except Exception:  # noqa: BLE001 - activation already happened; result read is best-effort
                    await notify("✅ Training complete — new adapter activated.")
                return "done"
            if status == "failed":
                await notify("⚠️ Training failed — see the server logs. Retry, or capture more feedback first.")
                return "failed"

        await notify("⏳ Training still running; it will activate on completion and this "
                     "notifier has stopped watching.")
        return "timeout"
    finally:
        _twin.set_training(False)
        # Guarantee the serving model is back even on failure/timeout/exception
        # (no-op if the "done" branch already reloaded it).
        if _unloaded:
            _reload_model_once()


def complete_job(dev_id: str, job_id: str, store: CorpusStore | None = None) -> dict:
    """Sync-back handler: fetch_result -> download adapter files -> register
    the new version -> activate it live (must_haves key_link).

    1. dispatcher.fetch_result(job_id) -- the REMOTE Volume path + metrics
       (Pattern 1's exact return shape; never blocks, only meaningful once
       poll() has reported "done").
    2. dispatcher.sync_adapter_files(...) -- downloads the adapter's actual
       weight files from the Modal Volume onto local disk, under
       store.adapters_dir(dev_id) (never a hand-constructed data/{dev_id}
       path -- D-15/D-16).
    3. store.register_adapter_version(...) -- append-only registry entry
       (TRN-02).
    4. The live TwinAdapterServer.register_adapter(...) hot-loads the new
       adapter into the already-running process (RESEARCH.md Pitfall 8) --
       reached via the twin module accessor main.py already uses
       (twin.get_server()), never by importing main.py itself.
    """
    if store is None:
        store = get_store()

    result = dispatcher.fetch_result(job_id)
    version = result.get("version", 1)
    remote_adapter_path = result["adapter_path"]

    local_dir = f"{store.adapters_dir(dev_id)}/v{version}"
    local_path = dispatcher.sync_adapter_files(remote_adapter_path, local_dir)

    # Training provenance (quick 261020-axq). train_manifest.json is the SOURCE OF
    # TRUTH written by local_pipeline.run() into the adapter dir; a row's `trained_in`
    # is a DERIVED cache stamped from it below. Do-no-harm: a missing (pre-feature /
    # older adapter -- skipped silently) or malformed manifest must NEVER block
    # registration or activation.
    manifest = None
    _manifest_path = os.path.join(local_path, "train_manifest.json")
    try:
        if os.path.isfile(_manifest_path):
            import json as _json  # noqa: PLC0415
            with open(_manifest_path, "r", encoding="utf-8") as _mf:
                manifest = _json.load(_mf)
            if not isinstance(manifest, dict):
                raise ValueError("train_manifest.json is not a JSON object")
    except Exception as exc:  # noqa: BLE001 - provenance must never block activation
        print(f"[training] train_manifest read failed: {type(exc).__name__}: {exc}", flush=True)
        manifest = None

    if manifest is None:
        # Exactly today's call: stores/fakes without the optional kwarg are unaffected.
        entry = store.register_adapter_version(dev_id, version, result.get("metrics", {}))
    else:
        entry = store.register_adapter_version(dev_id, version, result.get("metrics", {}),
                                               manifest=manifest)

    if manifest is not None:
        try:
            store.mark_training_rows_trained(
                dev_id,
                manifest.get("trained_row_ids") or [],
                manifest.get("heldout_row_ids") or [],
                manifest.get("manual_skip_row_ids") or [],
                version,
            )
        except Exception as exc:  # noqa: BLE001 - adapter already registered; never raise
            print(f"[training] mark_training_rows_trained failed: {type(exc).__name__}: {exc}",
                  flush=True)

    # D-04: the gate, strictly BEFORE either _activate_adapter call. On refusal
    # the adapter stays REGISTERED but is never activated and the incumbent keeps
    # serving (D-01's exact words) -- proved by absence at the call sites below,
    # not by this function's return value.
    if get_triad_gate_enabled():
        allowed, verdict, blocking_legs, detail = _require_triad_or_refuse(store, dev_id, version)
    else:
        allowed, verdict, blocking_legs, detail = (
            True, "disabled", [], "triad gate disabled by explicit config (TWIN_TRIAD_GATE)")
        print(f"[training] triad gate BYPASSED by explicit config (TWIN_TRIAD_GATE) "
              f"for {dev_id} v{version}", flush=True)
    record_path = _safe_triad_record_path(store, dev_id, version)
    entry["triad_verdict"] = verdict
    entry["triad_blocking_legs"] = blocking_legs
    entry["triad_record"] = record_path
    entry["activation_allowed"] = allowed

    if not allowed:
        _log_triad_refusal(dev_id, version, verdict, blocking_legs, record_path, detail)
        return entry

    server = _twin.get_server()
    _activate_adapter(server, f"v{version}", local_path)
    # Also swap the developer's LIVE adapter to the freshly-trained version so
    # the twin's NEXT answer reflects the new training — this is what closes the
    # loop (train -> better next hypothesis). Cheap LoRA hot-swap under the
    # server's asyncio.Lock (Pitfall 8), not a base-model reload. The v{version}
    # registration above stays for the before/after eval harness's residency.
    _activate_adapter(server, dev_id, local_path)

    # Persist the newest adapter as the active one so a process restart serves
    # it instead of the stale env default (TWIN_ADAPTER_PATH_{DEV_ID}). The
    # pointer file is authoritative on the next startup; also update os.environ
    # so an in-process reload_twin_model() picks it up immediately.
    store.set_active_adapter(dev_id, local_path)
    os.environ[f"TWIN_ADAPTER_PATH_{dev_id.upper().replace('-', '_')}"] = local_path

    # D-20/T-07-34: flip `promoted` through an append-only registry entry that
    # carries the verdict, blocking legs, override summary and record sha256 --
    # attributable, alongside the sibling record that travels with the files.
    try:
        store.mark_adapter_promoted(dev_id, version, {
            "verdict": verdict, "blocking_legs": blocking_legs,
            **_triad_record_extras(record_path),
        })
    except Exception as exc:  # noqa: BLE001 - never let bookkeeping break a successful activation
        print(f"[training] mark_adapter_promoted failed: {type(exc).__name__}: {exc}", flush=True)

    # The run SUCCEEDED (and PASSED the gate), so the style slice it trained on
    # is now baked into the style snapshot — commit the cursor so the next run
    # continues with the sentences after it. Done here (not at dispatch) precisely
    # so a failed OR REFUSED run re-trains that slice instead of silently losing
    # it forever (T-07-36).
    cursor_end = _style_cursor_ends.pop(dev_id, None)
    if cursor_end is not None:
        try:
            _advance_style_cursor(store, dev_id, cursor_end)
        except Exception as exc:  # noqa: BLE001
            print(f"[training] style cursor advance failed: {type(exc).__name__}: {exc}", flush=True)

    return entry


def _activate_adapter(server, adapter_id: str, local_path: str) -> None:
    """Run TwinAdapterServer.register_adapter (an async method) from this
    module's synchronous call sites. If an event loop is already running
    (the normal FastAPI request-handling case), schedule it as a task
    instead of trying to nest asyncio.run() inside a running loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    coro = server.register_adapter(adapter_id, local_path)
    if loop is not None:
        loop.create_task(coro)
    else:
        asyncio.run(coro)


# --- D-06 scheduled off-hours trigger (config-gated, wired non-blocking) ---
def _maybe_scheduled_dispatch(
    store: CorpusStore, dev_id: str = _DEFAULT_SCHEDULED_TRIGGER_DEV_ID, now: datetime | None = None
) -> str | None:
    """Pure decision + dispatch step (no sleep loop) -- unit-testable in
    isolation. Returns the job_id if a scheduled dispatch fired, else None.

    Fires at most once per calendar day inside the configured off-hours
    window (get_training_schedule/is_within_training_window, D-06), and
    only when dev_id has a non-empty corpus to train on.
    """
    global _last_scheduled_dispatch_date
    now = now or datetime.now(timezone.utc)
    if not is_within_training_window(now):
        return None
    today = now.date().isoformat()
    if _last_scheduled_dispatch_date == today:
        return None

    rows = store.list_training_rows(dev_id)
    if not rows:
        return None
    blocked, n_corr, floor = _below_train_floor(rows)
    if blocked:
        # Deliberately do NOT burn today's slot: the corpus may cross the floor
        # later in the same off-hours window.
        print(f"[training] scheduled dispatch skipped for {dev_id!r}: below train floor "
              f"({n_corr} < {floor} corrections, TWIN_TRAIN_MIN_CORRECTIONS)", flush=True)
        return None

    _last_scheduled_dispatch_date = today
    next_version = len(store.list_adapter_versions(dev_id)) + 1
    _plan = _style_plan(store, dev_id)
    _style_cursor_ends[dev_id] = _plan["_style_cursor_end"]
    job_id = dispatcher.dispatch(dev_id, {
        "rows": rows, "version": next_version,
        "warm_start_path": store.get_active_adapter(dev_id), **_plan,
    })
    _job_dev_ids[job_id] = dev_id
    print(f"[training] scheduled off-hours dispatch (window={get_training_schedule()!r}): "
          f"dev_id={dev_id!r} job_id={job_id!r}")
    return job_id


async def run_scheduled_trigger_loop(
    store: CorpusStore,
    dev_id: str = _DEFAULT_SCHEDULED_TRIGGER_DEV_ID,
    interval_s: int = _DEFAULT_SCHEDULE_CHECK_INTERVAL_S,
) -> None:
    """Background loop (D-06 scheduled mode): every interval_s, check
    whether now is inside the off-hours window and dispatch once per day if
    so. Runs forever as an asyncio.create_task from main.py's startup hook
    (mirrors twin/discord_bots.py's run_all_bots non-blocking convention) --
    never awaited/blocking on the caller. Real GPU cost is incurred only
    when this actually fires against a deployed Modal app with a live
    account (Task 4 checkpoint) -- this loop itself is inert in every
    automated test run (never constructed/awaited by pytest)."""
    while True:
        try:
            _maybe_scheduled_dispatch(store, dev_id=dev_id)
        except Exception as exc:  # never let a dispatch failure kill the loop
            print(f"[training] scheduled dispatch check failed: {exc!r}")
        await asyncio.sleep(interval_s)
