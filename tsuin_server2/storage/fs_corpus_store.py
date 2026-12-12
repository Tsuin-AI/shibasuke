"""FsCorpusStore — local-filesystem implementation of CorpusStore (v1).

Wraps (does NOT copy) the existing prototype's open()/json.dump() idiom
(tsuin_server2/main.py core_memory_save/code_memory_save, lines ~487-591)
behind the CorpusStore interface, with sanitized paths (storage/paths.py)
and file-locked JSONL append (D-15/D-16). This is the only module in the
codebase that touches `data/{dev_id}/...` paths directly.

Layout (per 01-RESEARCH.md "Recommended Project Structure"):
    data/{dev_id}/consent.json
    data/{dev_id}/config.json
    data/{dev_id}/profile.md
    data/{dev_id}/memory/kv.json
    data/{dev_id}/events/commits/{sha}.json
    data/{dev_id}/events/pending/{hid}.json
    data/{dev_id}/events/skips.jsonl
    data/{dev_id}/events/raw_events.jsonl
    data/{dev_id}/examples/training_rows.jsonl
    data/{dev_id}/skills/{name}/SKILL.md
    data/{dev_id}/fastweights/matrix_{embedder}.npy
    data/{dev_id}/fastweights/meta_matrix_{embedder}.json
    data/{dev_id}/fastweights/values_matrix_{embedder}.jsonl
    data/{dev_id}/fastweights/kv_{embedder}.jsonl
    data/{dev_id}/codeweights/{snapshot_key}/chunks_{embedder}.jsonl
    data/{dev_id}/schedules/{job_id}.json
    data/{dev_id}/notifications/pending/{nid}.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from storage.corpus_store import CorpusStore
from storage.paths import corpus_root, sanitize_segment
from capture.config import CAPTURE_CONFIG_DEFAULTS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FsCorpusStore(CorpusStore):
    def __init__(self, base_dir: str):
        self.base_dir = str(base_dir)

    # --- internal path helpers --------------------------------------------------
    def _dev_dir(self, dev_id: str) -> Path:
        root = corpus_root(self.base_dir, dev_id)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _consent_path(self, dev_id: str) -> Path:
        return self._dev_dir(dev_id) / "consent.json"

    def _config_path(self, dev_id: str) -> Path:
        return self._dev_dir(dev_id) / "config.json"

    def _kv_path(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "memory"
        d.mkdir(parents=True, exist_ok=True)
        return d / "kv.json"

    def _profile_path(self, dev_id: str) -> Path:
        return self._dev_dir(dev_id) / "profile.md"

    def _commit_event_path(self, dev_id: str, sha: str) -> Path:
        d = self._dev_dir(dev_id) / "events" / "commits"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{sanitize_segment(sha)}.json"

    def _pending_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "events" / "pending"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _pending_path(self, dev_id: str, hid: str) -> Path:
        return self._pending_dir(dev_id) / f"{sanitize_segment(hid)}.json"

    def _skips_path(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "events"
        d.mkdir(parents=True, exist_ok=True)
        return d / "skips.jsonl"

    def _examples_path(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "examples"
        d.mkdir(parents=True, exist_ok=True)
        return d / "training_rows.jsonl"

    def _raw_events_path(self, dev_id: str) -> Path:
        # A fifth append-only JSONL stream beside training_rows/style_rows/
        # fastweights_kv/codeweights_chunks, same FileLock idiom.
        d = self._dev_dir(dev_id) / "events"
        d.mkdir(parents=True, exist_ok=True)
        return d / "raw_events.jsonl"

    def _style_path(self, dev_id: str) -> Path:
        # Sibling of training_rows.jsonl: raw developer sentences for the style
        # pre-training phase. Kept separate so list_training_rows() (consumed
        # undifferentiated by SFT/DPO/PPO) never sees them.
        d = self._dev_dir(dev_id) / "examples"
        d.mkdir(parents=True, exist_ok=True)
        return d / "style_rows.jsonl"

    def _skills_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "skills"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _adapters_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "adapters"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _registry_path(self, dev_id: str) -> Path:
        return self._adapters_dir(dev_id) / "registry.jsonl"

    def _fastweights_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "fastweights"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _fastweights_matrix_path(self, dev_id: str, embedder: str) -> Path:
        return self._fastweights_dir(dev_id) / f"matrix_{sanitize_segment(embedder)}.npy"

    def _fastweights_matrix_meta_path(self, dev_id: str, embedder: str) -> Path:
        return self._fastweights_dir(dev_id) / f"meta_matrix_{sanitize_segment(embedder)}.json"

    def _fastweights_matrix_values_path(self, dev_id: str, embedder: str) -> Path:
        return self._fastweights_dir(dev_id) / f"values_matrix_{sanitize_segment(embedder)}.jsonl"

    def _fastweights_kv_path(self, dev_id: str, embedder: str) -> Path:
        return self._fastweights_dir(dev_id) / f"kv_{sanitize_segment(embedder)}.jsonl"

    def _codeweights_dir(self, dev_id: str, snapshot_key: str) -> Path:
        d = self._dev_dir(dev_id) / "codeweights" / sanitize_segment(snapshot_key)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _codeweights_chunks_path(self, dev_id: str, embedder: str, snapshot_key: str) -> Path:
        return self._codeweights_dir(dev_id, snapshot_key) / f"chunks_{sanitize_segment(embedder)}.jsonl"

    def _schedules_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "schedules"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _schedule_path(self, dev_id: str, job_id: str) -> Path:
        return self._schedules_dir(dev_id) / f"{sanitize_segment(job_id)}.json"

    def _notifications_pending_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "notifications" / "pending"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _notification_path(self, dev_id: str, nid: str) -> Path:
        return self._notifications_pending_dir(dev_id) / f"{sanitize_segment(nid)}.json"

    def _questions_dir(self, dev_id: str) -> Path:
        d = self._dev_dir(dev_id) / "questions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _question_path(self, dev_id: str, qid: str) -> Path:
        return self._questions_dir(dev_id) / f"{sanitize_segment(qid)}.json"

    # --- small JSON helpers -------------------------------------------------------
    @staticmethod
    def _glob_json(directory: Path):
        """Yield *.json files in `directory`, skipping macOS AppleDouble
        sidecars (`._*`). Those are created when the corpus is copied through
        a non-HFS filesystem (zip, USB, tar from macOS); they carry a `.json`
        suffix but are binary resource-fork data, so `json.load` on them dies
        with a UnicodeDecodeError (0xa3), which previously 500'd the whole
        /events/pending listing."""
        for p in sorted(directory.glob("*.json")):
            if p.name.startswith("._"):
                continue
            yield p

    @staticmethod
    def _read_json(path: Path, default):
        if not path.is_file():
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(path: Path, data) -> None:
        lock = FileLock(str(path) + ".lock")
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    # --- Consent (CAP-07 / D-13) --------------------------------------------------
    def get_consent(self, dev_id: str, repo: str) -> dict | None:
        data = self._read_json(self._consent_path(dev_id), {"repos": {}})
        return data.get("repos", {}).get(repo)

    def set_consent(self, dev_id: str, repo: str) -> dict:
        path = self._consent_path(dev_id)
        data = self._read_json(path, {"repos": {}})
        data.setdefault("repos", {})
        record = {"consented_at": _now_iso(), "revoked_at": None}
        data["repos"][repo] = record
        # Consent has been granted for this repo — it's no longer an
        # outstanding "consent_required" signal for a polling client.
        data.get("pending", {}).pop(repo, None)
        self._write_json(path, data)
        return record

    def revoke_consent(self, dev_id: str, repo: str) -> dict:
        path = self._consent_path(dev_id)
        data = self._read_json(path, {"repos": {}})
        data.setdefault("repos", {})
        record = data["repos"].get(repo, {"consented_at": None})
        record["revoked_at"] = _now_iso()
        data["repos"][repo] = record
        self._write_json(path, data)
        return record

    def list_consents(self, dev_id: str) -> dict:
        data = self._read_json(self._consent_path(dev_id), {"repos": {}})
        return data.get("repos", {})

    def record_pending_consent(self, dev_id: str, repo: str, sha: str | None = None) -> None:
        path = self._consent_path(dev_id)
        data = self._read_json(path, {"repos": {}})
        data.setdefault("pending", {})
        entry = data["pending"].setdefault(repo, {"first_seen_at": _now_iso()})
        # Always keep the most recent triggering sha so a client that later
        # calls POST /consent reprocesses the commit that actually prompted
        # the gate, not a stale one from an earlier unconsented commit.
        if sha:
            entry["sha"] = sha
        self._write_json(path, data)

    def get_retention_scope(self, dev_id: str) -> dict | None:
        data = self._read_json(self._consent_path(dev_id), {"repos": {}})
        return data.get("retention_scope")

    def set_retention_scope(self, dev_id: str, scope: dict) -> dict:
        path = self._consent_path(dev_id)
        data = self._read_json(path, {"repos": {}})
        # accepted_on is the date the developer actually accepted (caller
        # supplied — NOT now(), since he was briefed and opted in before
        # this milestone began); recorded_at is this write's wall-clock
        # time. Keeping both separate is what makes the record honest
        # (T-07-03).
        record = {
            "recorded_at": _now_iso(),
            "accepted_on": scope["accepted_on"],
            "accepted_scope_text": scope["accepted_scope_text"],
            "reuse_for_future_training": bool(scope.get("reuse_for_future_training")),
        }
        data["retention_scope"] = record
        self._write_json(path, data)
        return record

    def list_pending_consents(self, dev_id: str) -> list[dict]:
        data = self._read_json(self._consent_path(dev_id), {"repos": {}})
        pending = data.get("pending", {})
        return [
            {"repo": repo, "sha": info.get("sha"), "first_seen_at": info.get("first_seen_at")}
            for repo, info in pending.items()
        ]

    def delete_repo_data(self, dev_id: str, repo: str) -> None:
        # Raw commit events (events/commits/{sha}.json)
        commits_dir = self._dev_dir(dev_id) / "events" / "commits"
        if commits_dir.is_dir():
            for p in self._glob_json(commits_dir):
                event = self._read_json(p, {})
                if event.get("repo") == repo:
                    p.unlink()

        # Pending hypotheses (events/pending/{hid}.json)
        pending_dir = self._pending_dir(dev_id)
        for p in self._glob_json(pending_dir):
            item = self._read_json(p, {})
            if item.get("repo") == repo:
                p.unlink()

        # Training rows (examples/training_rows.jsonl) — rewrite filtered, file-locked
        examples_path = self._examples_path(dev_id)
        if examples_path.is_file():
            lock = FileLock(str(examples_path) + ".lock")
            with lock:
                kept_lines = []
                with open(examples_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("repo") != repo:
                            kept_lines.append(line)
                with open(examples_path, "w", encoding="utf-8") as f:
                    for line in kept_lines:
                        f.write(line + "\n")

        # Skills are not repo-scoped in this schema — nothing to delete here.

    # --- Capture config (D-00/D-01/D-06) --------------------------------------------
    def get_config(self, dev_id: str) -> dict:
        path = self._config_path(dev_id)
        if not path.is_file():
            self._write_json(path, dict(CAPTURE_CONFIG_DEFAULTS))
        return self._read_json(path, dict(CAPTURE_CONFIG_DEFAULTS))

    def set_config(self, dev_id: str, config: dict) -> dict:
        path = self._config_path(dev_id)
        current = self.get_config(dev_id)
        current.update(config)
        self._write_json(path, current)
        return current

    # --- Key-value memory (memory/kv.json) --------------------------------------------
    def get_kv(self, dev_id: str) -> dict:
        return self._read_json(self._kv_path(dev_id), {})

    def set_kv(self, dev_id: str, patch: dict) -> dict:
        current = self.get_kv(dev_id)
        current.update(patch)
        self._write_json(self._kv_path(dev_id), current)
        return current

    # --- Commit events (CAP-01, audit trail) ---------------------------------------
    def save_commit_event(self, dev_id: str, event: dict) -> None:
        sha = event.get("sha") or event.get("commit_sha")
        if not sha:
            raise ValueError("event must include 'sha' (or 'commit_sha')")
        self._write_json(self._commit_event_path(dev_id, sha), event)

    def get_commit_event(self, dev_id: str, sha: str) -> dict | None:
        return self._read_json(self._commit_event_path(dev_id, sha), None)

    # --- Pending hypotheses (CAP-03, delivery queue) --------------------------------
    def put_pending_hypothesis(self, dev_id: str, item: dict) -> None:
        hid = item.get("hid") or item.get("id")
        if not hid:
            raise ValueError("item must include 'hid' (or 'id')")
        self._write_json(self._pending_path(dev_id, hid), item)

    def list_pending_hypotheses(self, dev_id: str) -> list[dict]:
        d = self._pending_dir(dev_id)
        items = []
        for p in self._glob_json(d):
            items.append(self._read_json(p, {}))
        return items

    def get_pending_hypothesis(self, dev_id: str, hid: str) -> dict | None:
        return self._read_json(self._pending_path(dev_id, hid), None)

    def update_pending_hypothesis(self, dev_id: str, hid: str, patch: dict) -> dict:
        current = self.get_pending_hypothesis(dev_id, hid) or {}
        current.update(patch)
        self._write_json(self._pending_path(dev_id, hid), current)
        return current

    def remove_pending_hypothesis(self, dev_id: str, hid: str) -> None:
        path = self._pending_path(dev_id, hid)
        if path.is_file():
            path.unlink()

    def record_skip_event(self, dev_id: str, hid: str) -> None:
        path = self._skips_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"hid": hid, "skipped_at": _now_iso()}, ensure_ascii=False) + "\n")

    # --- Training rows (CAP-04 / D-07) ------------------------------------------------
    def append_training_row(self, dev_id: str, row: dict) -> None:
        path = self._examples_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- Style rows (style pre-training corpus) ----------------------------------------
    def append_style_row(self, dev_id: str, row: dict) -> None:
        path = self._style_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def list_style_rows(self, dev_id: str) -> list[dict]:
        # Same read-only JSONL idiom as list_training_rows (no lock needed).
        style_path = self._style_path(dev_id)
        if not style_path.is_file():
            return []
        rows = []
        with open(style_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    # --- Raw events (BETA-03: the system of record) -----------------------------------
    def append_raw_event(self, dev_id: str, event: dict) -> None:
        path = self._raw_events_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def list_raw_events(self, dev_id: str) -> list[dict]:
        # Same read-only JSONL idiom as list_training_rows (no lock needed).
        path = self._raw_events_path(dev_id)
        if not path.is_file():
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    # --- Profile (CAP-02 / D-08/D-10) --------------------------------------------------
    def write_profile(self, dev_id: str, markdown: str) -> None:
        path = self._profile_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            path.write_text(markdown, encoding="utf-8")

    def read_profile(self, dev_id: str) -> str | None:
        path = self._profile_path(dev_id)
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def append_profile_observation(self, dev_id: str, text: str) -> None:
        path = self._profile_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            if not path.is_file():
                path.write_text("", encoding="utf-8")
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n\n<!-- observed {_now_iso()} -->\n{text}\n")

    # --- Skills (CAP-05 / D-11/D-12) --------------------------------------------------
    def write_skill(self, dev_id: str, name: str, markdown: str) -> None:
        folder_name = sanitize_segment(name)
        skill_dir = self._skills_dir(dev_id) / folder_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(markdown, encoding="utf-8")

    def list_skills(self, dev_id: str) -> list[str]:
        skills_dir = self._skills_dir(dev_id)
        return sorted(p.name for p in skills_dir.iterdir() if p.is_dir())

    def read_skill(self, dev_id: str, name: str) -> str | None:
        # Mirror write_skill's path construction (sanitized folder name) and
        # read_profile's not-found -> None idiom.
        path = self._skills_dir(dev_id) / sanitize_segment(name) / "SKILL.md"
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def skills_dir(self, dev_id: str) -> str:
        return str(self._skills_dir(dev_id))

    # --- Training rows read (TWN-04 grounding/retrieval read path) ----------------------
    def list_training_rows(self, dev_id: str) -> list[dict]:
        # Reuse the counts() JSONL-read idiom: open examples path, iterate
        # non-empty lines, json.loads each. Read-only, in file order, no lock
        # needed (matches the module docstring's read-only convention).
        examples_path = self._examples_path(dev_id)
        if not examples_path.is_file():
            return []
        rows = []
        with open(examples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows

    def update_training_rows_skipped(self, dev_id: str, row_ids: list[str], skipped: bool) -> dict:
        """Flip the forward-intent `skipped` flag. ORTHOGONAL to training provenance:
        this NEVER touches `trained_in` (historical fact), and
        mark_training_rows_trained never touches skipped/skip_count -- a row can hold
        trained_in=[4] AND skipped=True."""
        wanted = list(dict.fromkeys(row_ids))  # dedupe, keep order
        examples_path = self._examples_path(dev_id)
        if not examples_path.is_file():
            # Mirrors list_training_rows' not-found contract: create nothing.
            return {"updated": [], "unchanged": [], "not_found": wanted}

        wanted_set = set(wanted)
        updated: list[str] = []
        unchanged: list[str] = []
        # Same filtered-rewrite-under-FileLock shape as delete_repo_data.
        lock = FileLock(str(examples_path) + ".lock")
        with lock:
            out_lines: list[str] = []
            with open(examples_path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = row.get("row_id")
                    if rid in wanted_set and rid not in updated and rid not in unchanged:
                        was_skipped = row.get("skipped") is True
                        if was_skipped == bool(skipped):
                            unchanged.append(rid)
                        else:
                            row["skipped"] = bool(skipped)
                            if bool(skipped):
                                row["skip_count"] = int(row.get("skip_count") or 0) + 1
                            updated.append(rid)
                            # Only a row that actually changes is re-serialised.
                            line = json.dumps(row, ensure_ascii=False)
                    # An untouched row is written back as its ORIGINAL LINE STRING,
                    # never re-serialised: byte-for-byte is a guarantee, not a hope
                    # about json.dumps key order and separators.
                    out_lines.append(line)
            with open(examples_path, "w", encoding="utf-8") as f:
                for line in out_lines:
                    f.write(line + "\n")
        found = set(updated) | set(unchanged)
        return {
            "updated": updated,
            "unchanged": unchanged,
            "not_found": [r for r in wanted if r not in found],
        }

    def mark_training_rows_trained(self, dev_id: str, trained_ids: list[str],
                                   heldout_ids: list[str], manual_skip_ids: list[str],
                                   version: int) -> dict:
        """Stamp `trained_in` (training provenance) from a train_manifest.json.

        The per-adapter manifest is the SOURCE OF TRUTH; a row's `trained_in` is only a
        DERIVED cache of it. Semantics:
          * trained id      -> trained_in = sorted(set(existing or []) | {version}).
            APPEND-ONLY: v4 then v37 -> [4, 37]; re-running v37 is a byte-identical no-op.
          * heldout / manual_skip id -> ensure trained_in == [] ONLY IF ABSENT. A prior
            non-empty history (e.g. [4]) is NEVER cleared.
          * any other row -> untouched (trained_in stays ABSENT = unknown).
        ORTHOGONALITY: this NEVER touches skipped/skip_count (forward intent), and
        update_training_rows_skipped never touches trained_in (historical fact).

        Exact structural mirror of update_training_rows_skipped: same FileLock, same
        filtered rewrite, same not-found contract, and untouched rows are written back as
        their ORIGINAL LINE STRING byte-for-byte. Returns
        {"trained", "marked_untrained", "unchanged", "not_found"}.
        """
        trained_set = set(trained_ids)
        untrained_set = set(heldout_ids) | set(manual_skip_ids)
        wanted = list(dict.fromkeys([*trained_ids, *heldout_ids, *manual_skip_ids]))
        examples_path = self._examples_path(dev_id)
        if not examples_path.is_file():
            # Mirrors list_training_rows' not-found contract: create nothing.
            return {"trained": [], "marked_untrained": [], "unchanged": [], "not_found": wanted}

        wanted_set = set(wanted)
        trained: list[str] = []
        marked_untrained: list[str] = []
        unchanged: list[str] = []
        lock = FileLock(str(examples_path) + ".lock")
        with lock:
            out_lines: list[str] = []
            with open(examples_path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = row.get("row_id")
                    if (rid in wanted_set and rid not in trained
                            and rid not in marked_untrained and rid not in unchanged):
                        existing = row.get("trained_in")
                        if rid in trained_set:
                            hist = existing if isinstance(existing, list) else []
                            merged = sorted(set(hist) | {version})
                            if existing == merged:
                                unchanged.append(rid)
                            else:
                                row["trained_in"] = merged
                                trained.append(rid)
                                line = json.dumps(row, ensure_ascii=False)
                        elif rid in untrained_set:
                            if "trained_in" in row:
                                unchanged.append(rid)  # never clear prior history
                            else:
                                row["trained_in"] = []
                                marked_untrained.append(rid)
                                line = json.dumps(row, ensure_ascii=False)
                    # Untouched row: ORIGINAL LINE STRING, never re-serialised.
                    out_lines.append(line)
            with open(examples_path, "w", encoding="utf-8") as f:
                for line in out_lines:
                    f.write(line + "\n")
        found = set(trained) | set(marked_untrained) | set(unchanged)
        return {
            "trained": trained,
            "marked_untrained": marked_untrained,
            "unchanged": unchanged,
            "not_found": [r for r in wanted if r not in found],
        }

    # --- Aggregate counts (minimum-viable-corpus check) --------------------------------
    def counts(self, dev_id: str) -> dict[str, int]:
        commits_dir = self._dev_dir(dev_id) / "events" / "commits"
        commit_count = len(list(self._glob_json(commits_dir))) if commits_dir.is_dir() else 0

        examples_path = self._examples_path(dev_id)
        feedback_count = 0
        if examples_path.is_file():
            with open(examples_path, "r", encoding="utf-8") as f:
                feedback_count = sum(1 for line in f if line.strip())

        skills_dir = self._skills_dir(dev_id)
        skill_count = len([p for p in skills_dir.iterdir() if p.is_dir()]) if skills_dir.is_dir() else 0

        return {"commits": commit_count, "feedbacks": feedback_count, "skills": skill_count}

    # --- Adapter registry (TRN-02, versioned + never overwritten) ----------------
    def register_adapter_version(self, dev_id: str, version: int, metrics: dict,
                                 manifest: dict | None = None) -> dict:
        path = self._registry_path(dev_id)
        entry = {
            "version": version,
            "created_at": _now_iso(),
            "stage": (metrics or {}).get("stage"),
            "source_job_id": (metrics or {}).get("source_job_id"),
            "metrics": metrics,
            "promoted": False,
        }
        if isinstance(manifest, dict):
            # Counts only -- never per-row ids (keeps list_adapter_versions cheap).
            # manifest=None reproduces the pre-axq entry byte-for-byte.
            entry["train_manifest"] = f"v{version}/train_manifest.json"
            entry["n_trained"] = len(manifest.get("trained_row_ids") or [])
            entry["n_heldout"] = len(manifest.get("heldout_row_ids") or [])
            entry["n_manual_skip"] = len(manifest.get("manual_skip_row_ids") or [])
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def list_adapter_versions(self, dev_id: str) -> list[dict]:
        # D-20: resolve LAST-APPEND-WINS per version. The registry is
        # append-only -- register_adapter_version writes one line, and
        # mark_adapter_promoted (below) writes a SECOND line for the same
        # version rather than rewriting the first. Reading every line and
        # merging in file order (later fields override earlier ones, earlier
        # fields survive if the later entry doesn't carry them) is what makes
        # a promotion an append instead of an in-place mutation, while still
        # presenting exactly ONE entry per version to every caller --
        # `run_manual_training`'s `next_version = len(store.
        # list_adapter_versions(dev_id)) + 1` (routers/training.py:390)
        # depends on this collapsing correctly, or version numbers skip.
        path = self._registry_path(dev_id)
        if not path.is_file():
            return []
        resolved: dict[int, dict] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                version = raw["version"]
                merged = dict(resolved.get(version, {}))
                merged.update(raw)
                resolved[version] = merged
        return [resolved[v] for v in sorted(resolved)]

    def mark_adapter_promoted(self, dev_id: str, version: int, triad: dict) -> dict:
        """D-20: append-only promotion flip. Under the SAME FileLock
        register_adapter_version uses, confirm `version` was already
        registered (raise if not -- this never creates a version out of thin
        air), then append a NEW entry carrying `promoted: True`, the `triad`
        context, and a `supersedes` pointer at the prior entry's
        `created_at` so the append chain is human-readable. The original
        register_adapter_version line is never rewritten or truncated --
        `list_adapter_versions` resolves the two into one entry."""
        path = self._registry_path(dev_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            if not path.is_file():
                raise KeyError(f"version {version} was never registered for {dev_id!r} "
                               f"(no registry file yet)")
            prior_created_at = None
            found = False
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    if raw["version"] == version:
                        found = True
                        if raw.get("created_at") is not None:
                            prior_created_at = raw["created_at"]
            if not found:
                raise KeyError(f"version {version} was never registered for {dev_id!r}")

            entry = {
                "version": version,
                # NOT "created_at" -- that field belongs to the ORIGINAL
                # register_adapter_version entry and must survive the merge
                # in list_adapter_versions unchanged (provenance); this
                # promotion's own timestamp uses a DIFFERENT key so it never
                # clobbers it.
                "promoted_at": _now_iso(),
                "promoted": True,
                "triad": triad,
                "supersedes": prior_created_at,
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def adapters_dir(self, dev_id: str) -> str:
        return str(self._adapters_dir(dev_id))

    # --- Fast-weight memory (Phase 5, FW-01/FW-06) --------------------------------
    # Matrix form: outer-product matrix (.npy) + JSON meta sidecar, plus a
    # capped decode side-buffer (jsonl) used to turn a read vector back into
    # a display snippet. numpy is imported lazily inside these methods so
    # importing this module never requires it.
    def load_or_init_fastweights_matrix(self, dev_id: str, embedder: str, dim: int):
        import numpy as np

        path = self._fastweights_matrix_path(dev_id, embedder)
        if not path.is_file():
            return np.zeros((dim, dim), dtype=np.float32)
        return np.load(path)

    def save_fastweights_matrix(self, dev_id: str, embedder: str, matrix, meta: dict) -> None:
        path = self._fastweights_matrix_path(dev_id, embedder)
        lock = FileLock(str(path) + ".lock")
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            import numpy as np

            np.save(path, matrix)
            self._write_json(self._fastweights_matrix_meta_path(dev_id, embedder), meta)

    def append_fastweights_matrix_value(
        self, dev_id: str, embedder: str, item: dict, *, capacity: int
    ) -> None:
        path = self._fastweights_matrix_values_path(dev_id, embedder)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            # occasional prune-on-write, same rewrite-filtered idiom as delete_repo_data
            entries = self._read_fastweights_matrix_values_unlocked(path)
            if len(entries) > capacity:
                kept = entries[-capacity:]
                with open(path, "w", encoding="utf-8") as f:
                    for e in kept:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def list_fastweights_matrix_values(self, dev_id: str, embedder: str) -> list[dict]:
        return self._read_fastweights_matrix_values_unlocked(
            self._fastweights_matrix_values_path(dev_id, embedder)
        )

    @staticmethod
    def _read_fastweights_matrix_values_unlocked(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # --- KV form (append-only; prune via rewrite-filtered, mirrors delete_repo_data) ---
    def append_fastweights_kv(self, dev_id: str, embedder: str, entry: dict, *, capacity: int) -> None:
        path = self._fastweights_kv_path(dev_id, embedder)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # occasional prune-on-write, same rewrite-filtered idiom as delete_repo_data
            entries = self._read_fastweights_kv_unlocked(path)
            if len(entries) > capacity:
                kept = entries[-capacity:]
                with open(path, "w", encoding="utf-8") as f:
                    for e in kept:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def list_fastweights_kv(self, dev_id: str, embedder: str) -> list[dict]:
        return self._read_fastweights_kv_unlocked(self._fastweights_kv_path(dev_id, embedder))

    @staticmethod
    def _read_fastweights_kv_unlocked(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # --- Code-weight chunks (Phase 6, CW-02) --- append-only, no capacity prune ---
    # A repo snapshot at `T` is a fixed, complete corpus written once at
    # ingest time -- unlike the KV pair above, there is deliberately no
    # prune-on-write here.
    def append_codeweights_chunk(
        self, dev_id: str, embedder: str, snapshot_key: str, entry: dict
    ) -> None:
        path = self._codeweights_chunks_path(dev_id, embedder, snapshot_key)
        lock = FileLock(str(path) + ".lock")
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def list_codeweights_chunks(self, dev_id: str, embedder: str, snapshot_key: str) -> list[dict]:
        return self._read_codeweights_chunks_unlocked(
            self._codeweights_chunks_path(dev_id, embedder, snapshot_key)
        )

    @staticmethod
    def _read_codeweights_chunks_unlocked(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # --- Scheduled jobs (CRON-02: data/{dev_id}/schedules/{job_id}.json) -----------
    def save_schedule(self, dev_id: str, job: dict) -> dict:
        job_id = job.get("id")
        if not job_id:
            raise ValueError("job must include 'id'")
        self._write_json(self._schedule_path(dev_id, job_id), job)
        return job

    def list_schedules(self, dev_id: str) -> list[dict]:
        d = self._schedules_dir(dev_id)
        return [self._read_json(p, {}) for p in self._glob_json(d)]

    def get_schedule(self, dev_id: str, job_id: str) -> dict | None:
        return self._read_json(self._schedule_path(dev_id, job_id), None)

    def update_schedule(self, dev_id: str, job_id: str, patch: dict) -> dict | None:
        # Read-modify-write under a single FileLock spanning both the read
        # and the write, so a concurrent enable/disable toggle and a
        # scheduler tick's last_run write cannot interleave and clobber
        # each other (T-04-01-03).
        path = self._schedule_path(dev_id, job_id)
        lock = FileLock(str(path) + ".lock")
        with lock:
            current = self._read_json(path, None)
            if current is None:
                return None
            current.update(patch)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(current, f, ensure_ascii=False, indent=2)
            return current

    def delete_schedule(self, dev_id: str, job_id: str) -> bool:
        path = self._schedule_path(dev_id, job_id)
        if path.is_file():
            path.unlink()
            return True
        return False

    def list_dev_ids_with_schedules(self) -> list[str]:
        base = Path(self.base_dir)
        if not base.is_dir():
            return []
        dev_ids = []
        for dev_dir in sorted(base.iterdir()):
            if not dev_dir.is_dir():
                continue
            schedules_dir = dev_dir / "schedules"
            if schedules_dir.is_dir() and any(self._glob_json(schedules_dir)):
                dev_ids.append(dev_dir.name)
        return dev_ids

    # --- Pending notifications (CRON-05: data/{dev_id}/notifications/pending/{nid}.json)
    def put_pending_notification(self, dev_id: str, notification: dict) -> dict:
        nid = notification.get("id")
        if not nid:
            raise ValueError("notification must include 'id'")
        self._write_json(self._notification_path(dev_id, nid), notification)
        return notification

    def list_notifications_pending(self, dev_id: str) -> list[dict]:
        d = self._notifications_pending_dir(dev_id)
        items = [self._read_json(p, {}) for p in self._glob_json(d)]
        return [item for item in items if item.get("read") is False]

    def mark_notification_read(self, dev_id: str, nid: str) -> bool:
        path = self._notification_path(dev_id, nid)
        current = self._read_json(path, None)
        if current is None:
            return False
        current["read"] = True
        self._write_json(path, current)
        return True

    # --- Questions (inquisitive twin: data/{dev_id}/questions/{qid}.json) --------
    def put_question(self, dev_id: str, record: dict) -> dict:
        qid = record.get("qid")
        if not qid:
            raise ValueError("record must include 'qid'")
        self._write_json(self._question_path(dev_id, qid), record)
        return record

    def list_questions(self, dev_id: str) -> list[dict]:
        d = self._questions_dir(dev_id)
        return [self._read_json(p, {}) for p in self._glob_json(d)]

    def get_question(self, dev_id: str, qid: str) -> dict | None:
        return self._read_json(self._question_path(dev_id, qid), None)

    def update_question(self, dev_id: str, qid: str, patch: dict) -> dict | None:
        # Read-modify-write under a single FileLock spanning both the read
        # and the write, same discipline as update_schedule -- a cron tick's
        # asked_count write and a Discord reply's answer_text write must
        # never interleave and clobber each other.
        path = self._question_path(dev_id, qid)
        lock = FileLock(str(path) + ".lock")
        with lock:
            current = self._read_json(path, None)
            if current is None:
                return None
            current.update(patch)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(current, f, ensure_ascii=False, indent=2)
            return current

    def list_dev_ids_with_questions(self) -> list[str]:
        base = Path(self.base_dir)
        if not base.is_dir():
            return []
        dev_ids = []
        for dev_dir in sorted(base.iterdir()):
            if not dev_dir.is_dir():
                continue
            questions_dir = dev_dir / "questions"
            if questions_dir.is_dir() and any(self._glob_json(questions_dir)):
                dev_ids.append(dev_dir.name)
        return dev_ids
