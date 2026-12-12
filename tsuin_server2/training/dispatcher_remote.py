"""RemoteHTTPTrainingDispatcher — run training on a dedicated remote GPU box.

The serving box (a 16GB T4) is too small to train the full SFT->DPO->PPO
pipeline while also serving the model, so a local `/train` OOMs. This provider
ships the job over HTTP to a dedicated training box's backend (the A10G /
g5.xlarge, whose secret-gated :8000 is already reachable), where the exact same
`training.local_pipeline` runs (PPO subprocess-isolated for a clean GPU), then
pulls the resulting adapter back — so `complete_job` (routers/training.py) can
register + hot-swap it into THIS serving process unchanged. Same
TrainingDispatcher ABC as Local/Modal; callers never branch on the provider.

The developer's training rows travel IN the config payload, so the remote box
trains on the freshest corpus (no staleness). It talks to four endpoints the
same routers/training.py exposes on the remote box:
  POST /training/dispatch-with-rows   {dev_id, rows, version} -> {job_id}
  GET  /training/job/{job_id}/state   -> {status}
  GET  /training/job/{job_id}/result  -> the result dict
  GET  /training/adapter/{dev_id}/{version}  -> tar.gz stream of the adapter

Config (env, set on the serving box):
  TWIN_REMOTE_TRAIN_URL     remote backend base URL (e.g. http://<A10G>:8000)
  TWIN_REMOTE_TRAIN_SECRET  X-Twin-Secret for it (default: TWIN_SHARED_SECRET)
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile

import httpx

from training.dispatcher import TrainingDispatcher

# adapter path on the remote box, e.g. /opt/tsuin/data/demo-dev/adapters/v10
_ADAPTER_RE = re.compile(r"/data/([^/]+)/adapters/v(\d+)/?$")


class RemoteHTTPTrainingDispatcher(TrainingDispatcher):
    def __init__(self) -> None:
        self.base = (os.environ.get("TWIN_REMOTE_TRAIN_URL") or "").rstrip("/")
        self.secret = os.environ.get("TWIN_REMOTE_TRAIN_SECRET") or os.environ.get("TWIN_SHARED_SECRET")
        self._jobs: dict[str, str] = {}  # job_id -> dev_id
        if not self.base:
            raise RuntimeError("RemoteHTTPTrainingDispatcher requires TWIN_REMOTE_TRAIN_URL.")

    def _headers(self) -> dict:
        return {"X-Twin-Secret": self.secret} if self.secret else {}

    # --- TrainingDispatcher ABC ---------------------------------------------

    def dispatch(self, dev_id: str, config: dict) -> str:
        payload = {"dev_id": dev_id, "rows": config.get("rows", []), "version": config.get("version", 1)}
        r = httpx.post(f"{self.base}/training/dispatch-with-rows", json=payload,
                       headers=self._headers(), timeout=120)
        r.raise_for_status()
        job_id = r.json()["job_id"]
        self._jobs[job_id] = dev_id
        return job_id

    def poll(self, job_id: str) -> str:
        r = httpx.get(f"{self.base}/training/job/{job_id}/state", headers=self._headers(), timeout=30)
        if r.status_code != 200:
            return "running"  # transient remote hiccup — keep polling, don't declare failure
        status = r.json().get("status", "running")
        return status if status in ("running", "done", "failed") else "running"

    def fetch_result(self, job_id: str) -> dict:
        r = httpx.get(f"{self.base}/training/job/{job_id}/result", headers=self._headers(), timeout=30)
        r.raise_for_status()
        return r.json()

    def sync_adapter_files(self, remote_path: str, local_dir: str) -> str:
        """Download the adapter version from the remote box and unpack it into
        local_dir on THIS (serving) box. dev_id + version are parsed from the
        remote adapter path returned by fetch_result."""
        m = _ADAPTER_RE.search(remote_path)
        if not m:
            raise RuntimeError(f"cannot parse dev_id/version from remote adapter path {remote_path!r}")
        dev_id, version = m.group(1), m.group(2)
        local_parent = os.path.dirname(local_dir.rstrip("/"))
        os.makedirs(local_parent, exist_ok=True)

        fd, tmp = tempfile.mkstemp(suffix=".tgz")
        try:
            with os.fdopen(fd, "wb") as out, httpx.stream(
                "GET", f"{self.base}/training/adapter/{dev_id}/{version}",
                headers=self._headers(), timeout=600,
            ) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes(65536):
                    out.write(chunk)
            subprocess.run(["tar", "xzf", tmp, "-C", local_parent], check=True,
                           capture_output=True)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        return local_dir
