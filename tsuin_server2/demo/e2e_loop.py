"""Committed, runnable end-to-end demo driver for the twin's live loop
(quick task 260725-ltp).

Read-the-env, hit-the-real-endpoints driver: it walks the full HTTP loop
    commit -> (consent) -> hypothesis -> feedback -> complete -> diff
against a configurable backend (BACKEND_URL, default http://localhost:8000)
using ONLY plain HTTP calls via httpx (already a pinned backend dependency
-- no new package). It is a standalone script and NEVER imports the FastAPI
app module (main.py), which loads torch/transformers/the 3B model at
module scope -- this driver has no GPU/model dependency of its own.

The model-dependent steps -- (b) the twin's hypothesis text and (d) its
answer to --question -- only produce meaningful, non-stub content when run
against a backend that actually has the 3B model loaded (i.e. the GPU box).
Everything else (commit ingest, consent, feedback persistence, diff lookup)
works against any running backend.

No secret is ever hardcoded here: the shared secret is read ONLY from the
TWIN_SHARED_SECRET environment variable (never a CLI default, never a
literal in source) and is sent as the X-Twin-Secret header on every
request when present. The secret value is never printed.

Usage:
    TWIN_SHARED_SECRET=... .venv/bin/python demo/e2e_loop.py \\
        --repo myrepo --sha <sha> --dev-id demo-dev --question "..."

See demo/README.md for prerequisites and more examples.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Optional

import httpx

_DEFAULT_TIMEOUT_S = 30.0
_BODY_SNIPPET_LEN = 200


def _stage(label: str) -> None:
    print(f"\n=== {label} ===", flush=True)


def _snippet(resp: httpx.Response) -> str:
    try:
        text = resp.text
    except Exception:  # noqa: BLE001 - best-effort snippet only
        return "<unreadable body>"
    text = text.replace("\n", " ")
    return text[:_BODY_SNIPPET_LEN]


def _call(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    json: Optional[dict] = None,
) -> Optional[Any]:
    """POST/GET `path`, printing the method+path and the parsed response.

    On a non-2xx status, prints a clear one-line message (status code +
    short body snippet) and returns None -- callers treat None as "this
    stage failed" and stop gracefully (no unhandled traceback). Transport
    errors (connection refused, timeout, ...) are caught the same way.
    """
    print(f"--> {method} {path}", flush=True)
    try:
        resp = client.request(method, path, json=json)
    except httpx.HTTPError as exc:
        print(f"XX transport error calling {method} {path}: {type(exc).__name__}: {exc}", flush=True)
        return None

    if resp.status_code < 200 or resp.status_code >= 300:
        print(
            f"XX {method} {path} returned {resp.status_code}: {_snippet(resp)}",
            flush=True,
        )
        return None

    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 - some endpoints (e.g. /complete) return bare text
        data = resp.text

    print(f"<-- {data}", flush=True)
    return data


def _build_client(backend_url: str, secret: Optional[str]) -> httpx.Client:
    headers = {}
    if secret:
        headers["X-Twin-Secret"] = secret
    return httpx.Client(base_url=backend_url, headers=headers, timeout=_DEFAULT_TIMEOUT_S)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Drive the twin's real HTTP loop end-to-end: commit -> (consent) -> "
            "hypothesis -> feedback -> complete -> diff. See demo/README.md."
        )
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("BACKEND_URL", "http://localhost:8000"),
        help="Backend base URL (env: BACKEND_URL, default http://localhost:8000)",
    )
    parser.add_argument(
        "--dev-id",
        default=os.environ.get("DEV_ID", "demo-dev"),
        help="Developer id (env: DEV_ID, default demo-dev)",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("REPO", ""),
        help="Repo basename under TWIN_WATCH_DIR (env: REPO)",
    )
    parser.add_argument(
        "--sha",
        default=os.environ.get("SHA", ""),
        help="Commit sha in --repo to drive the loop with (env: SHA)",
    )
    parser.add_argument(
        "--question",
        default=os.environ.get("QUESTION", "What did you just work on?"),
        help="Question to send to POST /complete (env: QUESTION)",
    )
    parser.add_argument(
        "--free-text",
        default=os.environ.get("FEEDBACK_FREE_TEXT", "That's right, that's what I meant."),
        help="Personal Feedback free_text (env: FEEDBACK_FREE_TEXT)",
    )
    parser.add_argument(
        "--intent",
        default=os.environ.get("FEEDBACK_INTENT", None),
        help="Optional Personal Feedback intent field (env: FEEDBACK_INTENT)",
    )
    parser.add_argument(
        "--why",
        default=os.environ.get("FEEDBACK_WHY", None),
        help="Optional Personal Feedback why field (env: FEEDBACK_WHY)",
    )
    return parser.parse_args(argv)


def _resolve_hypothesis(
    client: httpx.Client, dev_id: str, sha: str, commit_response: Optional[dict]
) -> tuple[Optional[str], Optional[str]]:
    """GET /feedback/pending/{dev_id} and pick the pending record whose
    sha matches (equals or startswith) the target sha; returns
    (hypothesis_id, twin_hypothesis). Falls back to
    commit_response["hypothesis_id"] only when no pending record matches."""
    pending = _call(client, "GET", f"/feedback/pending/{dev_id}")
    if isinstance(pending, list):
        for record in pending:
            record_sha = record.get("sha", "")
            if record_sha and (record_sha == sha or record_sha.startswith(sha) or sha.startswith(record_sha)):
                return record.get("hid"), record.get("twin_hypothesis")

    if commit_response and commit_response.get("hypothesis_id"):
        return commit_response["hypothesis_id"], None

    return None, None


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    if not args.repo or not args.sha:
        print("XX --repo and --sha (or REPO/SHA env vars) are required to drive the loop.", flush=True)
        return 1

    secret = os.environ.get("TWIN_SHARED_SECRET")  # NEVER read from a CLI default/literal; NEVER printed
    if not secret:
        print(
            "NOTE: TWIN_SHARED_SECRET is not set -- requests will be sent without "
            "X-Twin-Secret. This only works if the backend also has no shared "
            "secret configured.",
            flush=True,
        )

    client = _build_client(args.backend_url, secret)

    try:
        # (a) POST /events/commit
        _stage("(a) POST /events/commit")
        commit_resp = _call(
            client,
            "POST",
            "/events/commit",
            json={"dev_id": args.dev_id, "repo": args.repo, "sha": args.sha},
        )
        if commit_resp is None:
            print("XX commit stage failed -- stopping.", flush=True)
            return 1

        status = commit_resp.get("status") if isinstance(commit_resp, dict) else None
        if status == "skipped_filtered":
            print("NOTE: commit was filtered by should_capture() -- nothing to demo for this sha.", flush=True)
            return 0

        if status == "consent_required":
            _stage("(a2) POST /consent (granting + reprocessing triggering commit)")
            consent_resp = _call(
                client,
                "POST",
                "/consent",
                json={"dev_id": args.dev_id, "repo": args.repo, "sha": args.sha},
            )
            if consent_resp is None:
                print("XX consent stage failed -- stopping.", flush=True)
                return 1

        # (b) Resolve the hypothesis
        _stage("(b) GET /feedback/pending/{dev_id} -> resolve hypothesis_id")
        hypothesis_id, twin_hypothesis = _resolve_hypothesis(client, args.dev_id, args.sha, commit_resp)
        if not hypothesis_id:
            print("XX could not resolve a hypothesis_id for this commit -- stopping.", flush=True)
            return 1
        print(f"resolved hypothesis_id={hypothesis_id}", flush=True)
        if twin_hypothesis is not None:
            print(f"twin_hypothesis: {twin_hypothesis}", flush=True)

        # (c) POST /feedback
        _stage("(c) POST /feedback")
        feedback_body = {
            "dev_id": args.dev_id,
            "hypothesis_id": hypothesis_id,
            "free_text": args.free_text,
        }
        if args.intent:
            feedback_body["intent"] = args.intent
        if args.why:
            feedback_body["why"] = args.why
        feedback_resp = _call(client, "POST", "/feedback", json=feedback_body)
        if feedback_resp is None:
            print("XX feedback stage failed -- stopping.", flush=True)
            return 1

        # (d) POST /complete
        _stage("(d) POST /complete")
        complete_resp = _call(client, "POST", "/complete", json={"msg": args.question})
        if complete_resp is None:
            print("XX complete stage failed -- stopping.", flush=True)
            return 1

        # (e) GET /twin/diff/commit-{sha}
        _stage("(e) GET /twin/diff/commit-{sha}")
        diff_resp = _call(client, "GET", f"/twin/diff/commit-{args.sha}")
        if diff_resp is None:
            print(
                "NOTE: no verbatim diff record found for this commit (TWIN_DIFF_STORE "
                "may be off, or the commit predates it) -- loop otherwise complete.",
                flush=True,
            )
        elif isinstance(diff_resp, dict):
            files = diff_resp.get("files") or []
            print(
                f"diff record: sha={diff_resp.get('sha')} files={len(files)} "
                f"+{diff_resp.get('additions', 0)}/-{diff_resp.get('deletions', 0)}",
                flush=True,
            )

        _stage("DONE")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
