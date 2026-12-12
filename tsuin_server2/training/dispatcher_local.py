"""LocalTrainingDispatcher — the D-01b near-term provider (TRN-01).

Runs the full BC->DPO->PPO pipeline in an isolated child process
(subprocess.Popen) on this machine (Apple MPS), so a training crash or
OOM-kill can never take down the FastAPI backend (RESEARCH.md "Local MPS
Training (D-01b revision)" §4/§6, threat T-03-15). Satisfies the same
TrainingDispatcher ABC dispatch()/poll()/fetch_result()/sync_adapter_files()
contract as ModalTrainingDispatcher (dispatcher_modal.py) -- callers never
branch on which provider is active (routers/training.py's config-driven
factory, Task 3).

Job/config/result bookkeeping lives under
`store.adapters_dir(dev_id)/_jobs/{job_id}/` -- reached through the existing
storage boundary (CorpusStore.adapters_dir, D-15/D-16) rather than
constructing a data/{dev_id}/... path directly in this module.

Only stdlib imports (uuid/os/sys/json/shutil/subprocess) -- no new
third-party dependency (threat T-03-SC).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid

from storage.provider import get_store
from training.dispatcher import TrainingDispatcher

# Defensive default (RESEARCH §3): MPS doesn't implement every PyTorch op
# yet; without this, an unimplemented kernel raises a hard
# NotImplementedError instead of silently falling back to a CPU kernel for
# that one op.
_MPS_FALLBACK_ENV = {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}

# macOS reports a SIGKILL'd process (the OOM killer's mechanism) as this
# returncode (subprocess negates the signal number for Popen.poll()/wait()).
_SIGKILL_RETURNCODE = -9


class LocalTrainingDispatcher(TrainingDispatcher):
    def __init__(self) -> None:
        # In-memory, single-process MVP -- mirrors routers/training.py's
        # existing _job_dev_ids convention (not persisted across restarts;
        # acceptable for the walking-skeleton demo).
        self._jobs: dict[str, subprocess.Popen] = {}

    # --- path helpers (storage-boundary reached, never hand-constructed) ---

    def _jobs_dir(self, dev_id: str) -> str:
        return os.path.join(get_store().adapters_dir(dev_id), "_jobs")

    def _job_dir(self, dev_id: str, job_id: str) -> str:
        return os.path.join(self._jobs_dir(dev_id), job_id)

    def _config_path(self, dev_id: str, job_id: str) -> str:
        return os.path.join(self._job_dir(dev_id, job_id), "config.json")

    def _result_path(self, dev_id: str, job_id: str) -> str:
        return os.path.join(self._job_dir(dev_id, job_id), "result.json")

    # --- TrainingDispatcher ABC ---------------------------------------------

    def dispatch(self, dev_id: str, config: dict) -> str:
        job_id = str(uuid.uuid4())
        job_dir = self._job_dir(dev_id, job_id)
        os.makedirs(job_dir, exist_ok=True)

        config_path = self._config_path(dev_id, job_id)
        result_path = self._result_path(dev_id, job_id)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f)

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "training.local_pipeline",
                "--dev-id",
                dev_id,
                "--config-file",
                config_path,
                "--result-file",
                result_path,
            ],
            env={**os.environ, **_MPS_FALLBACK_ENV},
        )
        self._jobs[job_id] = _LocalJob(dev_id=dev_id, proc=proc, result_path=result_path)
        return job_id

    def poll(self, job_id: str) -> str:
        job = self._require_job(job_id, caller="poll")
        code = job.proc.poll()
        if code is None:
            return "running"
        if code == 0 and os.path.exists(job.result_path):
            return "done"
        return "failed"

    def fetch_result(self, job_id: str) -> dict:
        job = self._require_job(job_id, caller="fetch_result")
        if not os.path.exists(job.result_path):
            code = job.proc.poll()
            raise RuntimeError(
                f"LocalTrainingDispatcher.fetch_result: no result file for job_id "
                f"{job_id!r} (subprocess exit code={code!r}, {self._describe_exit(code)}). "
                f"Call poll(job_id) first and only fetch_result once it reports \"done\" -- "
                f"a \"failed\" job has no result to fetch. If this was an OOM kill, shrink "
                f"batch_size/generation length per RESEARCH.md §2 (Local MPS Training) and "
                f"redispatch."
            )
        with open(job.result_path, encoding="utf-8") as f:
            return json.load(f)

    def sync_adapter_files(self, remote_path: str, local_dir: str) -> str:
        """Same-machine sync-back: local training already writes directly
        under its configured output_dir, so this is normally an
        identity no-op -- NOT a network download like Modal's Volume pull.
        Only copies when remote_path and local_dir genuinely differ."""
        if os.path.abspath(remote_path) != os.path.abspath(local_dir):
            shutil.copytree(remote_path, local_dir, dirs_exist_ok=True)
        return local_dir

    # --- internals -----------------------------------------------------------

    def _require_job(self, job_id: str, *, caller: str) -> "_LocalJob":
        job = self._jobs.get(job_id)
        if job is None:
            raise RuntimeError(
                f"LocalTrainingDispatcher.{caller}: unknown job_id {job_id!r}. "
                f"job_id must be the value returned by a prior dispatch() call on "
                f"this same LocalTrainingDispatcher instance (in-memory bookkeeping, "
                f"not persisted across process restarts)."
            )
        return job

    @staticmethod
    def _describe_exit(code: int | None) -> str:
        if code == _SIGKILL_RETURNCODE:
            return "killed (likely OOM -- shrink batch_size/generation length per RESEARCH §2)"
        if code is None:
            return "still running"
        if code == 0:
            return "exited 0 but no result file was written"
        return f"exited non-zero (code={code})"


class _LocalJob:
    """Bookkeeping for one dispatched subprocess -- dev_id kept for
    debuggability, not required by the ABC contract itself."""

    def __init__(self, dev_id: str, proc: subprocess.Popen, result_path: str) -> None:
        self.dev_id = dev_id
        self.proc = proc
        self.result_path = result_path
