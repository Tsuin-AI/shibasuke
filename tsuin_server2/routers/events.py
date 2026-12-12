"""POST /events/commit — git commit ingest (CAP-01/CAP-03).

Consent-gated diff fetch -> hypothesis -> pending store. `require_consent`
runs FIRST, before any diff fetch/persist/inference (Pitfall 1 — consent is
a backend-owned invariant). `resolve_repo_path` is the single place a
hook-sent repo basename becomes a filesystem path
(`{TWIN_WATCH_DIR}/{sanitize_segment(repo)}`), with containment asserted
and 4xx (never an unhandled 500) on an unresolvable repo (Blocker #1).
`reprocess_after_consent`'s sole caller is `routers/consent.py`'s
`POST /consent` — it re-runs the fetch/persist/hypothesize steps for the
single triggering commit so the demo closes in one commit (RESEARCH
Pattern 5 / A4 — locked).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import git
from git import NULL_TREE
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from capture.commit_filter import should_capture
from capture.config import CAPTURE_CONFIG_DEFAULTS, get_raw_events_enabled, get_watch_dir
from capture.consent_gate import ConsentRequired, require_consent
from capture.diff_depth import apply_diff_depth
from capture.inference import generate_training_hypothesis
from capture.inquiry import enqueue_question_for_commit
from capture.raw_event import assert_raw_event_shape, build_raw_event, deterministic_event_id
from capture.security import require_secret
from diff_store import commit_key, diff_line_counts, get_diff_store
from storage.corpus_store import CorpusStore
from storage.paths import sanitize_segment
from storage.provider import get_store

router = APIRouter(prefix="/events", tags=["events"], dependencies=[Depends(require_secret)])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CommitEvent(BaseModel):
    dev_id: str
    repo: str
    sha: str


@router.get("/health")
def health():
    return {"status": "ok", "router": "events"}


def resolve_repo_path(repo: str) -> Path:
    """Turn the hook-sent repo basename into a filesystem path.

    `{TWIN_WATCH_DIR}/{sanitize_segment(repo)}`, asserting the resolved path
    stays under TWIN_WATCH_DIR (containment, defense-in-depth on top of
    sanitize_segment's own traversal rejection) and that it's a real git
    repo. Never raises anything but HTTPException — 404 when the directory
    is missing, 422 when it isn't a git repo or the name is unusable
    (Blocker #1: an unresolvable repo must never surface as an unhandled
    500).
    """
    base = Path(get_watch_dir()).resolve()

    try:
        safe = sanitize_segment(repo)
    except ValueError:
        raise HTTPException(status_code=422, detail="repo name is invalid")

    repo_path = (base / safe).resolve()
    if repo_path != base and base not in repo_path.parents:
        raise HTTPException(status_code=422, detail="resolved path is not a git repo")

    if not repo_path.is_dir():
        raise HTTPException(status_code=404, detail="repo not found under TWIN_WATCH_DIR")

    if not (repo_path / ".git").exists():
        raise HTTPException(status_code=422, detail="resolved path is not a git repo")

    return repo_path


def _commit_diffs(commit):
    """Return the patch diffs a commit INTRODUCED, in the correct direction.

    GitPython diff-direction footgun: `a.diff(b)` treats the RECEIVER `a` as the
    left/"a" side, so `commit.diff(parent)` yields the REVERSE of what the commit
    did (additions shown as deletions). That inverted patch was fed to the twin
    and made its hypotheses describe changes backwards. Use `parent.diff(commit)`
    so the patch matches `git diff parent..commit`.

    Initial commit is a separate case: NULL_TREE has no `.diff()`, and
    `commit.diff(NULL_TREE)` already yields ADDITIONS (matches `git show`), so
    keep that form -- do NOT add R=True, which would re-invert it.
    """
    if commit.parents:
        return commit.parents[0].diff(commit, create_patch=True)
    return commit.diff(NULL_TREE, create_patch=True)


def _diff_text_and_files(diffs) -> tuple[str, list[str]]:
    changed_files: list[str] = []
    diff_parts: list[str] = []
    for d in diffs:
        path = d.b_path or d.a_path
        if path:
            changed_files.append(path)
        raw = d.diff
        if raw is None:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        diff_parts.append(raw)
    return "\n".join(diff_parts), changed_files


def _process_commit(store: CorpusStore, dev_id: str, repo: str, sha: str) -> dict:
    """Fetch by sha, filter, apply diff-depth, save, hypothesize, queue.

    Shared by `ingest_commit` (post-consent path) and
    `reprocess_after_consent` (the single-commit re-processing path).
    Never lets GitPython raise an unhandled 500 — an invalid repo or
    missing sha becomes a 4xx.
    """
    repo_path = resolve_repo_path(repo)

    try:
        git_repo = git.Repo(repo_path)
    except Exception as exc:  # pragma: no cover - defensive, see Blocker #1
        raise HTTPException(status_code=422, detail=f"not a valid git repo: {exc}")

    try:
        commit = git_repo.commit(sha)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"commit not found: {exc}")

    if not should_capture(commit):
        return {"status": "skipped_filtered"}

    diff_text, changed_files = _diff_text_and_files(_commit_diffs(commit))

    config = store.get_config(dev_id)
    diff_depth = config.get("diffDepth", CAPTURE_CONFIG_DEFAULTS["diffDepth"])
    diff_or_summary = apply_diff_depth(diff_text, changed_files, diff_depth)

    raw_message = commit.message
    message = raw_message if isinstance(raw_message, str) else raw_message.decode("utf-8", errors="replace")
    message = message.strip()

    # Local verbatim diff store (quick task 260725-l62): persist the FULL,
    # untruncated diff_text (deliberately NOT diff_or_summary, which is
    # depth-truncated) to the on-prem DiffStore, keyed by commit_key(sha) --
    # the SAME value used as feedback.py's xtrace conv_id for this commit,
    # so a recalled cloud fact can join back to its exact local diff. Fully
    # best-effort/additive: wrapped in try/except on top of the store's own
    # never-raises guards so a diff-store problem can never break the
    # commit/hypothesis flow below.
    try:
        store_diffs = get_diff_store()
        if store_diffs is not None:
            additions, deletions = diff_line_counts(diff_text)
            try:
                author = commit.author.name
            except Exception:  # noqa: BLE001 - best-effort author extraction
                author = None
            key = commit_key(sha)
            store_diffs.put(
                key,
                {
                    "key": key,
                    "sha": sha,
                    "ts": _now_iso(),
                    "repo": repo,
                    "author": author,
                    "message": message,
                    "files": changed_files,
                    "additions": additions,
                    "deletions": deletions,
                    "diff": diff_text,  # VERBATIM -- never diff_or_summary
                    "xtrace_conv_id": key,
                },
            )
    except Exception as _exc:  # noqa: BLE001 - belt-and-suspenders, must never break the commit path
        print(f"[diff_store] commit-time write failed: {type(_exc).__name__}", flush=True)

    # Raw-event dual-write, commit_observed (Phase 7 plan 07-05, BETA-03):
    # ADDITIVE alongside the existing save_commit_event/pending-hypothesis
    # writes below, never in place of them. Gated on get_raw_events_enabled()
    # (the Pitfall-7 rollback lever) and wrapped in the same best-effort
    # try/except + print idiom the DiffStore write above and the inquiry
    # enqueue below already use in this same function, so a raw-event
    # problem can never break the commit path.
    #
    # The idempotency check (store.get_commit_event(dev_id, sha) is None)
    # runs BEFORE store.save_commit_event below, because save_commit_event
    # OVERWRITES the commit-event record and would destroy the distinction
    # between a first ingest and reprocess_after_consent's re-run of the
    # SAME sha (routers/consent.py calls it for the triggering commit) --
    # this one check is what keeps a post-consent reprocess from
    # double-appending commit_observed.
    if get_raw_events_enabled():
        try:
            if store.get_commit_event(dev_id, sha) is None:
                try:
                    author = commit.author.name
                except Exception:  # noqa: BLE001 - best-effort, mirrors the DiffStore author extraction above
                    author = None
                try:
                    # research/ARCHITECTURE.md Q4: today's commit event
                    # stamps only ingestion time, so the live and backfilled
                    # (plan 07-04) events would not share an ordering key
                    # without this. Best-effort: absent on a malformed
                    # commit object, never blocking.
                    author_date = commit.authored_datetime.isoformat()
                except Exception:  # noqa: BLE001 - best-effort; an ordering-key nicety, not required
                    author_date = None
                commit_event = build_raw_event(
                    dev_id,
                    "commit_observed",
                    "git_commit",
                    {
                        "sha": sha,
                        "repo": repo,
                        "message": message,
                        "diff": diff_text,  # FULL, verbatim -- deliberately NOT diff_or_summary
                        "changed_files": changed_files,
                        "author": author,
                        "author_date": author_date,
                    },
                    event_id=deterministic_event_id("commit_observed", sha),
                    ts=_now_iso(),  # ingestion wall-clock (audit field); author_date carries the git fact
                )
                assert_raw_event_shape(commit_event)
                store.append_raw_event(dev_id, commit_event)
        except Exception as _exc:  # noqa: BLE001 - must never break the commit path
            print(f"[raw_event] commit_observed append failed: {type(_exc).__name__}", flush=True)

    store.save_commit_event(
        dev_id,
        {
            "sha": sha,
            "repo": repo,
            "message": message,
            "diff_or_summary": diff_or_summary,
            "diff_depth": diff_depth,
            "ts": _now_iso(),
        },
    )

    # dev_name: no separate display-name field exists yet in the corpus
    # schema (profile.md is seeded later, CAP-02) — dev_id is a reasonable
    # stand-in for the hypothesis prompt's "The user is {dev_name}" line.
    # generate_training_hypothesis (not the crisp generate_hypothesis
    # default): this call's output becomes the stored training row's twin
    # turn once feedback is submitted (routers/feedback.py), so D-04's
    # hybrid think-mode routes it through enable_thinking=True + the larger
    # TWIN_TRAIN_THINK_TOKENS budget rather than the live crisp default.
    twin_think, twin_hypothesis = generate_training_hypothesis(dev_id, diff_or_summary)

    hid = str(uuid.uuid4())

    # Raw-event dual-write, hypothesis_generated (Phase 7 plan 07-05,
    # BETA-03): stores the twin's exact think/hypothesis text ONCE, at
    # generation time -- it is what actually happened and what the
    # developer will correct. Phase 8's deriver must REPLAY this event
    # rather than re-invoke the model (the same principle
    # training/dataset_builder.py's DPO builder already documents for the
    # `rejected` field): re-generating it later would be both
    # non-deterministic and semantically wrong, substituting a different
    # model's opinion for the one the developer actually saw. Same
    # gate/best-effort idiom as commit_observed above.
    if get_raw_events_enabled():
        try:
            hypothesis_event = build_raw_event(
                dev_id,
                "hypothesis_generated",
                "git_commit",
                {
                    "hypothesis_id": hid,
                    "sha": sha,
                    "twin_think": twin_think,
                    "twin_hypothesis": twin_hypothesis,
                },
                event_id=deterministic_event_id("hypothesis_generated", hid),
                ts=_now_iso(),
            )
            assert_raw_event_shape(hypothesis_event)
            store.append_raw_event(dev_id, hypothesis_event)
        except Exception as _exc:  # noqa: BLE001 - must never break the commit path
            print(f"[raw_event] hypothesis_generated append failed: {type(_exc).__name__}", flush=True)

    store.put_pending_hypothesis(
        dev_id,
        {
            "hid": hid,
            "sha": sha,
            "repo": repo,
            "message": message,
            "diff_or_summary": diff_or_summary,
            "twin_think": twin_think,
            "twin_hypothesis": twin_hypothesis,
            "diff_depth": diff_depth,
            "skip_count": 0,
            "created_at": _now_iso(),
        },
    )

    # Inquisitive twin (quick task 260809-ajk): enqueue ONE grounded "why"
    # question for this commit, best-effort -- same idiom as the DiffStore
    # write above, so a question-enqueue failure can never break the commit
    # path. `require_consent` already passed to reach this point (CAP-07),
    # so no new consent code is needed here.
    try:
        enqueue_question_for_commit(
            store,
            dev_id,
            repo,
            sha,
            message,
            diff_or_summary,
            changed_files,
        )
    except Exception as _exc:  # noqa: BLE001 - must never break the commit path
        print(f"[inquiry] commit-time enqueue failed: {type(_exc).__name__}", flush=True)

    return {"status": "hypothesis_ready", "hypothesis_id": hid}


def reprocess_after_consent(store: CorpusStore, dev_id: str, repo: str, sha: str) -> dict:
    """Re-run the fetch/filter/hypothesize/store steps for one triggering commit.

    Sole caller: routers/consent.py's POST /consent, when the request body
    carries the sha that originally triggered the consent_required response
    (RESEARCH Pattern 5 / A4 — locked; closes the single-commit demo loop).
    """
    return _process_commit(store, dev_id, repo, sha)


@router.post("/commit")
def ingest_commit(event: CommitEvent, store: CorpusStore = Depends(get_store)):
    try:
        require_consent(store, event.dev_id, event.repo)
    except ConsentRequired:
        store.record_pending_consent(event.dev_id, event.repo, event.sha)
        return {"status": "consent_required", "repo": event.repo, "sha": event.sha}

    return _process_commit(store, event.dev_id, event.repo, event.sha)


@router.get("/pending/{dev_id}")
def list_pending(dev_id: str, store: CorpusStore = Depends(get_store)):
    return store.list_pending_hypotheses(dev_id)
