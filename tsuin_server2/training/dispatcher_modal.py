"""ModalTrainingDispatcher — the first concrete TrainingDispatcher provider (D-01).

Wraps modal.Function.from_name(...).spawn() / modal.FunctionCall.from_id(...)
(RESEARCH.md Pattern 1) behind the TrainingDispatcher seam (dispatcher.py).
`modal` is imported lazily inside each method — never at module import time —
so this module (and everything that imports it, e.g. routers/training.py)
loads cleanly even where the `modal` package is not installed. This
project's local .venv310 is dispatch-only (no local CUDA GPU, RESEARCH.md
Pitfall 10 — training always runs on Modal's cloud); tests exercise this
module by injecting a fake `modal` module via monkeypatch on sys.modules,
with no real Modal account or network call required.

Errors are wrapped with fix-it context, mirroring TwinAdapterServer.invoke's
informative-RuntimeError style (twin/adapter_server.py) rather than letting
a bare Modal exception or KeyError surface to the caller.
"""

from __future__ import annotations

import os

from training.dispatcher import TrainingDispatcher

APP_NAME = "ai-twin-training"
FUNCTION_NAME = "train_pipeline"
ADAPTER_VOLUME_NAME = "ai-twin-adapters"


class ModalTrainingDispatcher(TrainingDispatcher):
    def dispatch(self, dev_id: str, config: dict) -> str:
        import modal

        try:
            train_fn = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"ModalTrainingDispatcher.dispatch: could not look up the "
                f"deployed training function {APP_NAME}/{FUNCTION_NAME} "
                f"({exc!r}). Deploy it first: "
                f"modal deploy tsuin_server2/training/modal_app.py "
                f"(requires an authenticated Modal account — run `modal setup` "
                f"once)."
            ) from exc
        # .spawn() is Modal's non-blocking submit call — it returns a
        # FunctionCall handle immediately; it never waits for train_pipeline
        # to run (TRN-01's "never blocks the request" requirement).
        call = train_fn.spawn(dev_id=dev_id, config=config)
        return call.object_id

    def poll(self, job_id: str) -> str:
        import modal

        call = modal.FunctionCall.from_id(job_id)
        try:
            # timeout=0 is Modal's "check right now, don't wait" contract —
            # this is what makes poll() non-blocking.
            call.get(timeout=0)
            return "done"
        except modal.exception.OutputExpiredError:
            return "expired"
        except TimeoutError:
            return "running"
        except Exception as exc:
            raise RuntimeError(
                f"ModalTrainingDispatcher.poll: could not resolve job_id "
                f"{job_id!r} ({exc!r}). job_id must be the object_id "
                f"returned by a prior dispatch() call, not a hand-constructed "
                f"or already-consumed identifier."
            ) from exc

    def fetch_result(self, job_id: str) -> dict:
        import modal

        try:
            return modal.FunctionCall.from_id(job_id).get()
        except Exception as exc:
            raise RuntimeError(
                f"ModalTrainingDispatcher.fetch_result: could not fetch the "
                f"result for job_id {job_id!r} ({exc!r}). Call poll(job_id) "
                f"first and only fetch_result once it reports \"done\" — "
                f"calling this while still \"running\" or after \"expired\" "
                f"will fail."
            ) from exc

    def sync_adapter_files(self, remote_path: str, local_dir: str) -> str:
        """Download a trained adapter's files from the ai-twin-adapters Modal
        Volume (remote_path, e.g. "/adapters/demo-dev/v3" -- the
        `adapter_path` fetch_result() returns) into local_dir on this
        machine, returning local_dir.

        Not part of the TrainingDispatcher ABC (dispatch/poll/fetch_result
        only, Pattern 1) because the download mechanism is inherently
        provider-specific (a future SageMaker provider would pull from S3,
        not a Modal Volume) -- this plan's must_haves key_link chain ("job
        done -> fetch_result -> adapter files -> register_adapter_version ->
        register_adapter") needs an explicit sync-back step: fetch_result
        alone only returns the REMOTE Volume path + metrics (Pattern 1's
        exact return shape); the adapter's actual weight files still live
        on Modal's cloud storage until this step pulls them onto the local
        filesystem that TwinAdapterServer.register_adapter (a local
        PeftModel.load_adapter call) can read. Callers reach this through a
        concrete ModalTrainingDispatcher instance, never by importing
        `modal` themselves (D-01).
        """
        import modal

        volume = modal.Volume.from_name(ADAPTER_VOLUME_NAME)
        remote_path = remote_path.lstrip("/")
        os.makedirs(local_dir, exist_ok=True)
        for entry in volume.listdir(remote_path, recursive=True):
            if not self._is_file_entry(entry):
                continue
            entry_path = getattr(entry, "path", None) or str(entry)
            rel = os.path.relpath(entry_path.lstrip("/"), remote_path)
            dest = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dest) or local_dir, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in volume.read_file(entry_path):
                    f.write(chunk)
        return local_dir

    @staticmethod
    def _is_file_entry(entry) -> bool:
        """Best-effort file-vs-directory check across Modal SDK versions --
        `FileEntry.type` is documented as a `FileEntryType` enum
        (FILE/DIRECTORY/SYMLINK), but this is defensive (string-compares
        rather than importing the enum) since this path is unverified
        against a live Modal account until the Task 4 human-verify
        checkpoint (see 03-03-SUMMARY.md)."""
        entry_type = getattr(entry, "type", None)
        if entry_type is None:
            return True
        return "FILE" in str(entry_type).upper() and "DIR" not in str(entry_type).upper()
