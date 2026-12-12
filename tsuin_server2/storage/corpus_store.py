"""Abstract CorpusStore interface — the sole boundary onto the per-developer corpus.

D-15/D-16: no code outside `storage/` may call `open()`/`json.dump()`
against `data/{dev_id}/...` paths. Every router obtains a CorpusStore via
`storage.provider.get_store()` (a FastAPI dependency) and goes through this
interface. `FsCorpusStore` is the v1 local-filesystem implementation; an
S3-backed implementation can drop in behind this same interface later for
the AWS Bedrock AgentCore deployment target — that is the entire point of
this abstraction existing.

All methods are synchronous (planner's discretion per CONTEXT.md — the
project is a single-developer local prototype; sync filesystem I/O behind
a thin interface is simplest and easiest to reason about for the walking
skeleton).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CorpusStore(ABC):
    # --- Consent (CAP-07 / D-13) -------------------------------------------------
    @abstractmethod
    def get_consent(self, dev_id: str, repo: str) -> dict | None:
        """Return the consent record for (dev_id, repo), or None if never recorded."""

    @abstractmethod
    def set_consent(self, dev_id: str, repo: str) -> dict:
        """Record (or re-grant) consent for (dev_id, repo). Returns the record."""

    @abstractmethod
    def revoke_consent(self, dev_id: str, repo: str) -> dict:
        """Revoke consent for (dev_id, repo). Returns the updated record."""

    @abstractmethod
    def list_consents(self, dev_id: str) -> dict:
        """Return all consent records for dev_id, keyed by repo."""

    @abstractmethod
    def record_pending_consent(self, dev_id: str, repo: str, sha: str | None = None) -> None:
        """Record the bare fact that an unconsented commit event arrived (no content).

        `sha` (optional) is the triggering commit sha, carried through so a
        client polling `list_pending_consents` can later call `POST /consent`
        with that same sha and close the single-commit demo loop (Blocker #1).
        """

    @abstractmethod
    def get_retention_scope(self, dev_id: str) -> dict | None:
        """Return dev_id's retention-scope record, or None if never recorded.

        BETA-01: a durable record of the reuse-for-future-training scope the
        developer already accepted, carrying `accepted_on` (the date he
        actually accepted, caller-supplied) and `recorded_at` (this write's
        wall-clock time) as SEPARATE fields — see `set_retention_scope`.
        """

    @abstractmethod
    def set_retention_scope(self, dev_id: str, scope: dict) -> dict:
        """Persist dev_id's retention-scope record. Returns the stored dict.

        Stored alongside — never in place of — the existing `repos`/`pending`
        keys in consent.json (T-07-03: repudiation mitigation via separate
        accepted_on/recorded_at fields).
        """

    @abstractmethod
    def list_pending_consents(self, dev_id: str) -> list[dict]:
        """Return outstanding consent-required signals (repo/sha/first_seen_at).

        Lets a polling UI client discover a `consent_required` event that
        happened outside its own request (e.g. the post-commit hook calling
        `/events/commit` directly) so it can render the consent gate without
        needing a live push channel.
        """

    @abstractmethod
    def delete_repo_data(self, dev_id: str, repo: str) -> None:
        """Delete captured commits/pending-hypotheses/training-rows tied to `repo`.

        D-13: revoking consent must be a real access-control guarantee (data
        is actually removed), not just a `revoked_at` flag flip. Skills are
        not repo-scoped in this schema (SOP->skill drafting has no per-repo
        association), so there is nothing skill-shaped to delete here.
        """

    # --- Capture config (D-00/D-01/D-06) ------------------------------------------
    @abstractmethod
    def get_config(self, dev_id: str) -> dict:
        """Return dev_id's CaptureConfig, seeded from defaults on first read."""

    @abstractmethod
    def set_config(self, dev_id: str, config: dict) -> dict:
        """Persist dev_id's CaptureConfig. Returns the stored record."""

    # --- Key-value memory (memory/kv.json) ------------------------------------------
    @abstractmethod
    def get_kv(self, dev_id: str) -> dict:
        """Return dev_id's key-value memory (memory/kv.json), or {} if none yet.

        General-purpose small-state store for cross-request flows that
        don't warrant their own schema -- e.g. the adaptive questionnaire's
        in-progress dimension/stage/answers state (CAP-02).
        """

    @abstractmethod
    def set_kv(self, dev_id: str, patch: dict) -> dict:
        """Merge patch into dev_id's key-value memory. Returns the stored record."""

    # --- Commit events (CAP-01, audit trail) --------------------------------------
    @abstractmethod
    def save_commit_event(self, dev_id: str, event: dict) -> None:
        """Persist a raw commit event (message, diff, ts, repo) keyed by sha."""

    @abstractmethod
    def get_commit_event(self, dev_id: str, sha: str) -> dict | None:
        """Return a previously saved commit event, or None if not found."""

    # --- Pending hypotheses (CAP-03, delivery queue) ------------------------------
    @abstractmethod
    def put_pending_hypothesis(self, dev_id: str, item: dict) -> None:
        """Queue a twin hypothesis awaiting developer feedback."""

    @abstractmethod
    def list_pending_hypotheses(self, dev_id: str) -> list[dict]:
        """Return all currently-queued pending hypotheses for dev_id."""

    @abstractmethod
    def get_pending_hypothesis(self, dev_id: str, hid: str) -> dict | None:
        """Return one pending hypothesis by id, or None if not found."""

    @abstractmethod
    def update_pending_hypothesis(self, dev_id: str, hid: str, patch: dict) -> dict:
        """Merge patch into a pending hypothesis. Returns the updated record."""

    @abstractmethod
    def remove_pending_hypothesis(self, dev_id: str, hid: str) -> None:
        """Remove a pending hypothesis (feedback given, or dropped after re-surface)."""

    @abstractmethod
    def record_skip_event(self, dev_id: str, hid: str) -> None:
        """Instrument a skip (D-03) — never written as a training row."""

    # --- Training rows (CAP-04 / D-07, the shape-critical artifact) --------------
    @abstractmethod
    def append_training_row(self, dev_id: str, row: dict) -> None:
        """Append one ChatML training row to examples/training_rows.jsonl, file-locked."""

    # --- Style rows (style pre-training corpus) -----------------------------------
    # A SIBLING corpus, deliberately NOT training_rows.jsonl: style rows are raw
    # developer sentences (no ChatML turns, no <think>), used for next-token
    # prediction in the style pre-training phase. list_training_rows() is consumed
    # undifferentiated by SFT/DPO/PPO, so mixing raw text in there would silently
    # feed meaningless rows to DPO/GRPO (no chosen/rejected, no label).
    @abstractmethod
    def append_style_row(self, dev_id: str, row: dict) -> None:
        """Append one raw-text style row to examples/style_rows.jsonl, file-locked."""

    @abstractmethod
    def list_style_rows(self, dev_id: str) -> list[dict]:
        """Return all rows from examples/style_rows.jsonl (read-only, in order)."""

    # --- Raw events (BETA-03: the system of record) -------------------------------
    # A SIBLING stream to training_rows.jsonl, never a replacement: ChatML rows
    # continue to be written directly by their existing writers this milestone
    # (build_training_row / build_conversation_training_row), and the cutover
    # to derived-only (BETA-04) is explicitly out of scope for Phase 7. Every
    # raw event is built via capture.raw_event.build_raw_event and gated by
    # capture.raw_event.assert_raw_event_shape BEFORE it reaches this call —
    # storage/ stays free of capture-layer imports, so no validation happens
    # here.
    @abstractmethod
    def append_raw_event(self, dev_id: str, event: dict) -> None:
        """Append one raw event to events/raw_events.jsonl, file-locked (mirrors
        append_training_row's exact locking idiom)."""

    @abstractmethod
    def list_raw_events(self, dev_id: str) -> list[dict]:
        """Return all rows from events/raw_events.jsonl (read-only, in write
        order). [] if the file was never written — never raises, never
        creates a file (mirrors list_training_rows' not-found contract)."""

    # --- Profile (CAP-02 / D-08/D-10) ---------------------------------------------
    @abstractmethod
    def write_profile(self, dev_id: str, markdown: str) -> None:
        """Overwrite profile.md with the given markdown content."""

    @abstractmethod
    def read_profile(self, dev_id: str) -> str | None:
        """Return profile.md's content, or None if it doesn't exist yet."""

    @abstractmethod
    def append_profile_observation(self, dev_id: str, text: str) -> None:
        """Append an observed-over-time note to the evolving profile document."""

    # --- Skills (CAP-05 / D-11/D-12) -----------------------------------------------
    @abstractmethod
    def write_skill(self, dev_id: str, name: str, markdown: str) -> None:
        """Write skills/{name}/SKILL.md. Implementations enforce name == folder name."""

    @abstractmethod
    def list_skills(self, dev_id: str) -> list[str]:
        """Return the names of all saved skills for dev_id."""

    @abstractmethod
    def read_skill(self, dev_id: str, name: str) -> str | None:
        """Return skills/{name}/SKILL.md content, or None if not found."""

    @abstractmethod
    def skills_dir(self, dev_id: str) -> str:
        """Return the filesystem path to dev_id's skills directory.

        For plugins/tools (e.g. Strands AgentSkills, TWN-01) that need a
        directory path rather than reading one skill body at a time via
        read_skill — keeps the D-15/D-16 boundary intact by giving callers
        outside storage/ the path without letting them construct it
        themselves.
        """

    # --- Training rows read (TWN-04 grounding/retrieval read path) ----------------
    @abstractmethod
    def list_training_rows(self, dev_id: str) -> list[dict]:
        """Return all rows from examples/training_rows.jsonl (read-only, in order)."""

    @abstractmethod
    def update_training_rows_skipped(self, dev_id: str, row_ids: list[str], skipped: bool) -> dict:
        """Flip `skipped` on the named training rows (the `/prune-rs` backend).

        Sets `skipped` to the given value on every row whose `row_id` is in
        `row_ids`, and bumps `skip_count` by one ONLY on a real False->True
        transition (so a repeated prune cannot inflate the counter; an
        unprune leaves `skip_count` alone -- the prune record is signal).
        Returns {"updated": [...], "unchanged": [...], "not_found": [...]} of
        row_ids.

        Soft and reversible by contract (D1): no row is ever removed, no field
        other than `skipped`/`skip_count` is ever written, and file order is
        preserved. This is the FIRST update-in-place path for training rows --
        every other training-row write in this store is append-only -- and it
        exists because a manual prune must be reversible.
        """

    # --- Aggregate counts (minimum-viable-corpus check, RESEARCH Open Q4) --------
    @abstractmethod
    def counts(self, dev_id: str) -> dict[str, int]:
        """Return {"commits": N, "feedbacks": N, "skills": N} for dev_id."""

    # --- Adapter registry (TRN-02, versioned + never overwritten) ----------------
    @abstractmethod
    def register_adapter_version(self, dev_id: str, version: int, metrics: dict) -> dict:
        """Append-only registry entry for a freshly-trained adapter version.

        Builds {version, created_at, stage, source_job_id, metrics, promoted}
        and appends it to data/{dev_id}/adapters/registry.jsonl, file-locked
        (mirrors append_training_row's exact locking idiom). Two calls with
        different versions both persist — the second NEVER overwrites the
        first. Returns the stored entry.
        """

    @abstractmethod
    def list_adapter_versions(self, dev_id: str) -> list[dict]:
        """Return all adapter registry entries for dev_id, in ASCENDING version
        order, resolved LAST-APPEND-WINS per version (D-20).

        The registry is append-only (register_adapter_version above,
        mark_adapter_promoted below), so a single version may have MULTIPLE
        physical lines in the underlying store -- one from
        register_adapter_version and, if promoted, a later one from
        mark_adapter_promoted. This method must resolve those into exactly
        ONE entry per version: later fields (e.g. `promoted`, `triad`)
        override earlier ones, while fields the later append does not carry
        (e.g. `created_at`, `metrics`) are PRESERVED from the earlier entry
        -- a promotion append must never erase provenance. Callers (e.g.
        `routers/training.py`'s `next_version = len(store.
        list_adapter_versions(dev_id)) + 1`) depend on this resolution
        collapsing multiple appends for the same version into one, or version
        numbering silently skips (T-07-35). Returns [] if no registry file
        exists yet (mirrors list_training_rows' not-found -> [] contract).
        """

    @abstractmethod
    def mark_adapter_promoted(self, dev_id: str, version: int, triad: dict) -> dict:
        """D-20: flip `promoted` to True for an ALREADY-REGISTERED version,
        through an APPEND-ONLY write matching this store's existing
        convention -- never an in-place mutation of the original
        register_adapter_version entry (no update-in-place method exists
        anywhere in this store; a promotion is a NEW entry, not a rewrite).
        `list_adapter_versions` resolves the two appends into ONE entry per
        version, last-append-wins.

        `triad` carries the attributable promotion context (verdict,
        blocking legs, override summary, record sha256 -- T-07-34) and is
        stored verbatim under the resolved entry's `triad` key.

        Raises (a KeyError or this store's equivalent) if `version` was never
        registered -- this method never creates a version out of thin air.
        Returns the appended entry.
        """

    @abstractmethod
    def adapters_dir(self, dev_id: str) -> str:
        """Return the filesystem path to dev_id's adapters directory.

        Mirrors skills_dir(dev_id) (added for the same reason): code
        outside storage/ (the training dispatch sync-back handler,
        routers/training.py) needs a local directory to download a freshly
        trained adapter's files into, without constructing a
        data/{dev_id}/... path itself (D-15/D-16 boundary).
        """

    # --- Fast-weight memory (Phase 5, FW-01/FW-06) --------------------------------
    # Persistence for both memory forms (FW-03) so 05-03 composes against a
    # complete interface. All state lives under data/{dev_id}/fastweights/,
    # keyed by embedder name (multiple embedders may be compared side by side).
    @abstractmethod
    def load_or_init_fastweights_matrix(self, dev_id: str, embedder: str, dim: int) -> Any:
        """Return the persisted (dim, dim) float32 outer-product matrix for
        (dev_id, embedder), or a fresh zeros((dim, dim)) array if none exists
        yet. Concrete implementations may return a numpy ndarray or an
        equivalent array type."""

    @abstractmethod
    def save_fastweights_matrix(self, dev_id: str, embedder: str, matrix: Any, meta: dict) -> None:
        """Persist the outer-product matrix (e.g. as .npy) plus a JSON meta
        sidecar (decay/write-rate/last-updated snapshot), under one lock held
        across both writes so a concurrent reader never observes a partial
        update."""

    @abstractmethod
    def append_fastweights_matrix_value(
        self, dev_id: str, embedder: str, item: dict, *, capacity: int
    ) -> None:
        """Append one {value_text, value_vec, ts} entry to the matrix form's
        decode side-buffer (used to turn a read vector back into a display
        snippet), pruning to the most-recent `capacity` entries under the
        same lock (mirrors the KV form's append/prune idiom below)."""

    @abstractmethod
    def list_fastweights_matrix_values(self, dev_id: str, embedder: str) -> list[dict]:
        """Return the matrix form's decode side-buffer entries for
        (dev_id, embedder), in write order. Empty list if none recorded."""

    @abstractmethod
    def append_fastweights_kv(self, dev_id: str, embedder: str, entry: dict, *, capacity: int) -> None:
        """Append one KV-form entry (caller-defined shape, e.g. key/value
        vectors + source + ts) to the append-only KV jsonl, pruning to the
        most-recent `capacity` entries under the same lock (occasional
        prune-on-write, not a per-write compaction cost)."""

    @abstractmethod
    def list_fastweights_kv(self, dev_id: str, embedder: str) -> list[dict]:
        """Return all KV-form entries for (dev_id, embedder), in write order.
        Empty list if no kv file exists yet."""

    # --- Code-weight chunks (Phase 6, CW-02) --------------------------------------
    # Snapshot-keyed persistence for the code_chunks MemoryForm. Deliberately
    # NO `capacity` parameter (unlike the KV pair above): a repo snapshot at a
    # given `T` is a fixed, complete corpus written once at ingest time, so
    # the KV pair's silent prune-on-write would be a correctness bug here
    # rather than storage hygiene. A defensive cap belongs at ingest time as
    # a loud assertion instead (plan 06-05), not a silent truncation here.
    @abstractmethod
    def append_codeweights_chunk(
        self, dev_id: str, embedder: str, snapshot_key: str, entry: dict
    ) -> None:
        """Append one code-chunk entry (caller-defined shape, e.g. text/path/
        symbol/ts) to the append-only jsonl for (dev_id, embedder,
        snapshot_key). No capacity/prune -- see class-note above."""

    @abstractmethod
    def list_codeweights_chunks(self, dev_id: str, embedder: str, snapshot_key: str) -> list[dict]:
        """Return all code-chunk entries for (dev_id, embedder, snapshot_key),
        in write order. Empty list if that snapshot was never written --
        never raises, never creates a file. Two different snapshot_key
        values (or two different embedder names) under the same dev_id are
        provably isolated from each other's chunks."""

    # --- Scheduled jobs (CRON-02: data/{dev_id}/schedules/{job_id}.json) ---------
    @abstractmethod
    def save_schedule(self, dev_id: str, job: dict) -> dict:
        """Write a scheduled job record (see twin/job_schema.py build_job_record
        for the shape) keyed by its own `id`. Returns the stored dict."""

    @abstractmethod
    def list_schedules(self, dev_id: str) -> list[dict]:
        """Return all scheduled job records for dev_id, [] if none exist."""

    @abstractmethod
    def get_schedule(self, dev_id: str, job_id: str) -> dict | None:
        """Return one scheduled job record by id, or None if not found."""

    @abstractmethod
    def update_schedule(self, dev_id: str, job_id: str, patch: dict) -> dict | None:
        """Read-modify-write merge `patch` into an existing job record under a
        single lock (so a concurrent enable/disable toggle and a scheduler's
        last_run write cannot clobber each other). Returns the merged record,
        or None if the job does not exist."""

    @abstractmethod
    def delete_schedule(self, dev_id: str, job_id: str) -> bool:
        """Remove a scheduled job record. Returns True if it existed and was
        removed, False if it was already absent."""

    @abstractmethod
    def list_dev_ids_with_schedules(self) -> list[str]:
        """Return dev_ids that have at least one scheduled job on disk.

        Lets the cron tick loop enumerate every developer with schedules
        without a caller having to already know the dev_id set up front.
        """

    # --- Pending notifications (CRON-05: data/{dev_id}/notifications/pending/{nid}.json)
    @abstractmethod
    def put_pending_notification(self, dev_id: str, notification: dict) -> dict:
        """Write a pending in-app notification record keyed by its own `id`.
        Returns the stored dict."""

    @abstractmethod
    def list_notifications_pending(self, dev_id: str) -> list[dict]:
        """Return all unread (`read` == False) pending notifications for
        dev_id, [] if none."""

    @abstractmethod
    def mark_notification_read(self, dev_id: str, nid: str) -> bool:
        """Mark a pending notification as read (dismissed), so it drops out
        of the next list_notifications_pending call. Returns True if it
        existed, False if not found."""

    # --- Questions (inquisitive twin, quick task 260809-ajk:
    #     data/{dev_id}/questions/{qid}.json) ------------------------------------
    # The record shape (qid/dev_id/repo/sha/short_sha/topic_key/question/state/
    # created_at/asked_count/last_asked_at/answer_text/answered_at/
    # draft_markdown/draft_name/skill_name/resolved_at) lives in
    # capture/inquiry.py (build_question_record) -- this interface only
    # persists/retrieves the dict, mirroring the schedules block above 1:1.
    @abstractmethod
    def put_question(self, dev_id: str, record: dict) -> dict:
        """Write a question record keyed by its own `qid`. Returns the stored dict."""

    @abstractmethod
    def list_questions(self, dev_id: str) -> list[dict]:
        """Return all question records for dev_id, [] if none exist."""

    @abstractmethod
    def get_question(self, dev_id: str, qid: str) -> dict | None:
        """Return one question record by id, or None if not found."""

    @abstractmethod
    def update_question(self, dev_id: str, qid: str, patch: dict) -> dict | None:
        """Read-modify-write merge `patch` into an existing question record
        under a single lock (mirrors update_schedule's exact concurrency
        discipline, so a cron tick's asked_count write and a Discord reply's
        answer_text write can never clobber each other). Returns the merged
        record, or None if the question does not exist."""

    @abstractmethod
    def list_dev_ids_with_questions(self) -> list[str]:
        """Return dev_ids that have at least one question record on disk.

        A DIFFERENT set from list_dev_ids_with_schedules -- lets the cron
        tick's delivery sweep enumerate every developer with an outstanding
        question even when that developer has zero scheduled jobs.
        """

    # --- Active-adapter pointer (survives process restart) -----------------------
    # Concrete (not abstract): a filesystem-agnostic default layered on
    # adapters_dir(), so every store gets it for free and no subclass breaks.
    def set_active_adapter(self, dev_id: str, path: str) -> None:
        """Persist the path of the currently-active (newest activated) adapter,
        next to the registry as adapters/ACTIVE, so a process restart serves it
        instead of the static env default (TWIN_ADAPTER_PATH_{DEV_ID}). Written
        atomically; best-effort — a write failure must never break the training
        completion flow."""
        import os

        try:
            adir = self.adapters_dir(dev_id)
            os.makedirs(adir, exist_ok=True)
            tmp = os.path.join(adir, "ACTIVE.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(path.strip() + "\n")
            os.replace(tmp, os.path.join(adir, "ACTIVE"))
        except OSError:
            pass

    def get_active_adapter(self, dev_id: str) -> "str | None":
        """Return the persisted active-adapter path (set_active_adapter) if it
        exists and still points at a real directory, else None."""
        import os

        try:
            p = os.path.join(self.adapters_dir(dev_id), "ACTIVE")
            if not os.path.isfile(p):
                return None
            with open(p, "r", encoding="utf-8") as f:
                path = f.read().strip()
            return path if path and os.path.isdir(path) else None
        except OSError:
            return None
