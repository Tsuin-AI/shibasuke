"""TrainingDispatcher — the sole seam onto training providers (D-01/D-01b, TRN-01).

Config-driven provider interface mirroring this codebase's existing seam
conventions (twin/model_provider.py's thin-provider docstring style,
storage/corpus_store.py's ABC-plus-concrete-impl shape). `ModalTrainingDispatcher`
(dispatcher_modal.py) was the first concrete provider (D-01); `LocalTrainingDispatcher`
(dispatcher_local.py) is the D-01b near-term default, running the full
pipeline in an isolated subprocess on-device (Apple MPS). SageMaker remains a
deferred fast-follow cloud provider (D-01b), built behind this same
interface so it slots in later without touching any caller. Every
training-trigger path (the manual dispatch endpoint, the scheduled
off-hours trigger, and the config-only auto-after-N knob) goes through this
seam. Callers NEVER import a provider SDK (e.g. `modal`) directly and NEVER
branch on which provider is active.

Non-blocking contract (TRN-01): `dispatch()` returns as soon as the job is
*submitted*, never waiting for the run to finish. `poll()` performs an
immediate/zero-timeout status check and must never block waiting for a
result. This mirrors Modal's own spawn()/FunctionCall.get(timeout=0)
non-blocking primitives (see dispatcher_modal.py) without leaking Modal's
specific shape into this interface — a future SageMaker provider implements
the exact same three methods with SageMaker's own async training-job APIs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TrainingDispatcher(ABC):
    @abstractmethod
    def dispatch(self, dev_id: str, config: dict) -> str:
        """Submit a training job for dev_id and return a job_id immediately.

        MUST NOT block waiting for the job to complete — an async
        submit/spawn only. `config` carries whatever the concrete provider's
        training entrypoint needs (e.g. the developer's training rows for
        the MVP's passed-in-payload path, hyperparameters, stage toggles).
        """

    @abstractmethod
    def poll(self, job_id: str) -> str:
        """Return one of "running" | "done" | "failed" | "expired" for job_id.

        MUST NOT block — an immediate/zero-timeout check of the job's
        current status only, never a wait-for-completion call.

        "failed" (added D-01b) is a terminal state a provider reports when
        the job demonstrably will never reach "done" -- e.g. a local
        training subprocess that crashed or was OOM-killed
        (dispatcher_local.LocalTrainingDispatcher). This is backward
        compatible: Modal's poll() simply never returns it, continuing to
        use "expired" for its own distinct "result already garbage
        collected" concept.
        """

    @abstractmethod
    def fetch_result(self, job_id: str) -> dict:
        """Return the completed job's result: {"adapter_path": str, "metrics": dict, ...}.

        Only meaningful once poll(job_id) has reported "done"; callers
        should not call this while the job is still "running" (or "failed").
        """

    @abstractmethod
    def sync_adapter_files(self, remote_path: str, local_dir: str) -> str:
        """Ensure the trained adapter's files exist under local_dir, returning
        local_dir. Every provider must implement SOME sync-back step here --
        a network download for a remote provider (ModalTrainingDispatcher
        pulls from a Modal Volume), or a same-machine copy/identity no-op
        for a provider that already trains on this filesystem
        (LocalTrainingDispatcher). complete_job (routers/training.py) calls
        this uniformly across providers, never branching on which one is
        active.
        """
