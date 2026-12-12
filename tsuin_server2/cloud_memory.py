"""Optional, pluggable cloud-memory integration (quick task 260725-hv7,
hackathon-xtrace-ai branch).

Gives the twin durable cloud memory it can RECALL before answering and
INGEST after producing an outcome, behind a small provider seam
(MemoryProvider) so other providers can be added later without touching
callers. The FIRST provider is xtrace.ai (XtraceMemory, httpx-only).

FULLY OPTIONAL (this is the whole point of the seam): with XTRACE_API_KEY
unset -- or TWIN_CLOUD_MEMORY explicitly disabled -- get_memory_provider()
returns NoOpMemory, which makes no network call and returns "" / None. The
backend then behaves exactly as it did before this module existed.

BEST-EFFORT CONTRACT: both MemoryProvider.recall() and .ingest() MUST NEVER
raise. recall() returns "" on any failure (transport error, timeout,
non-2xx, bad JSON); ingest() returns None on any failure. Callers (POST
/complete, routers/feedback.py::submit_feedback) additionally wrap every
call locally as belt-and-suspenders, but the provider itself must never be
the thing that turns a working request into a 500.

Style/imports mirror capture/config.py (module docstring + plain os.environ
reads) and the httpx call pattern of capture/vllm_engine.py (explicit
timeout constant, broad try/except around every network call, status-only
logging -- never log response bodies or headers that could carry the key).

Env vars this module reads (document every one here per requirement 7):
  - XTRACE_API_KEY: the xtrace.ai API key (format "xtk_..."). Enables the
    XtraceMemory provider when set and non-empty. UNSET => NoOpMemory (no
    network calls at all). NEVER hardcode this value in source and NEVER
    commit it -- read only from the environment. The key is never logged.
  - TWIN_CLOUD_MEMORY: on/off flag for the whole integration. Default is ON
    (truthy) when unset. Recognizes "0"/"false"/"off"/"no"/"" (case-
    insensitive) as OFF; any other value (including unset) is ON. When OFF,
    get_memory_provider() returns NoOpMemory even if XTRACE_API_KEY is set.
  - XTRACE_BASE_URL: base URL for the xtrace.ai API. Default
    "https://api.production.xtrace.ai" (public, non-secret default -- see
    threat T-hv7-04, only an operator with env access can repoint it).
  - XTRACE_RECALL_MODE: the "mode" field sent to POST /v1/memories/search.
    Default "compose" (compose|retrieve).
  - XTRACE_DEFAULT_CONV_ID: default conv_id used by POST /complete's
    lightweight conversation-turn ingest when no other conv_id is available
    (main.py composes "desktop-{dev_id}" as its own fallback if this is
    unset).
  - TWIN_DEV_ID: reused as user_id for the /complete recall/ingest calls,
    matching twin/complete_alias.py's exact env-read/default ("demo-dev")
    convention -- kept consistent across both delegation paths.
  - TWIN_CLOUD_MEMORY_NORMALIZE: on/off flag for normalize_to_declarative's
    application inside XtraceMemory.ingest (quick task 260725-jji). Default
    is ON (truthy) when unset, mirroring TWIN_CLOUD_MEMORY's convention and
    _FALSEY_VALUES exactly. When OFF, ingested assistant-turn phrasing is
    byte-for-byte the original text (no normalization is applied).

CompositeMemory (quick task 260725-l62): xtrace preserves prose facts only
-- verbatim code never survives its extraction. CompositeMemory wraps a
base MemoryProvider (NoOp or Xtrace) with a local diff_store.DiffStore:
recall() delegates to the inner provider then appends a LEAN, metadata-only
pointer line per referenced commit that has a stored diff (never the
verbatim diff body); ingest() is a pure pass-through. See TWIN_DIFF_STORE
and TWIN_DIFF_STORE_MAX_BYTES in diff_store.py's module docstring for the
env vars governing whether/how the local store is active. When
diff_store.get_diff_store() returns None (disabled or data dir unusable),
get_memory_provider() returns the base provider UNCHANGED -- no
CompositeMemory wrapping, byte-for-byte prior behavior.
"""

from __future__ import annotations

import abc
import json
import os
import re

import httpx

import diff_store

# Explicit timeout so a slow/hung xtrace endpoint can never stall the
# /complete or /feedback request path indefinitely (mirrors vllm_engine.py's
# explicit timeout convention; threat T-hv7-02).
_DEFAULT_TIMEOUT_S = 8.0

_DEFAULT_BASE_URL = "https://api.production.xtrace.ai"
_DEFAULT_RECALL_MODE = "compose"

# Case-insensitive falsey values for TWIN_CLOUD_MEMORY (unset defaults to
# enabled -- only these values turn the integration off).
_FALSEY_VALUES = {"0", "false", "off", "no", ""}

# "context" is the field xtrace's POST /v1/memories/search actually
# populates in compose mode (XTRACE_RECALL_MODE default "compose") -- it is
# intentionally listed FIRST/highest-priority so compose recall returns the
# clean "## Memories ..." composed string instead of falling through to a
# less-specific field or the json.dumps(data) fallback. The remaining
# fields stay as fallbacks for other recall modes/response shapes (quick
# task 260725-ltp).
_RECALL_TEXT_FIELDS = ("context", "memory", "result", "composed", "answer", "text")


# --- normalize_to_declarative (quick task 260725-jji) -----------------------
#
# xtrace's automatic fact-supersession is phrasing-brittle: clean value
# restatements ("X is now V2") reliably supersede a prior fact, but
# change-NARRATIVES ("we migrated the demo from A10G to a T4") do not --
# xtrace emits a fresh coexisting fact instead and both pollute recall.
# This is a small, conservative, best-effort phrasing NUDGE (not an NLP
# rewrite) applied to assistant-turn text just before ingest.

# Cheap ReDoS/oversized-input guard (threat T-jji-02): commit bodies can be
# long multi-paragraph text; anything over this cap is returned unchanged
# without ever touching the regex engine.
_MAX_NORMALIZE_LEN = 2000

# Verbs that begin a PURPOSE clause (an infinitive "to <verb> ..."). A
# value-introducing "to" must never be one of these, or a purpose clause
# gets mistaken for the new value. E.g. "moved deploys off Friday to avoid
# on-call risk" has its ONLY "to" introduce a purpose, not the new value --
# so the sentence must pass through UNCHANGED rather than fabricate the
# false fact "deploys is now avoid on-call risk". The real value ("Tuesday")
# lives in a clause these anchored patterns cannot parse, and guessing is
# strictly worse than leaving the narrative unchanged.
_PURPOSE_VERB = (
    r"(?:avoid|prevent|reduce|minimize|minimise|mitigate|improve|cut|save|"
    r"lower|raise|increase|decrease|speed\s+up|slow\s+down|fix|ensure|"
    r"simplify|clean\s+up|unblock|address|handle|support|enable|remove|"
    r"free\s+up|reclaim|de-?risk|keep|make|allow|stop|help)"
)

# A value-introducing "to": the "to" must NOT be immediately followed by a
# purpose verb (negative lookahead), so a purpose clause can never be
# captured as the new value B.
_TO_VALUE = rf"to\s+(?!{_PURPOSE_VERB}\b)(?P<b>.+?)"

# Markers that begin an optional trailing reason clause, e.g. "...to
# Tuesday to avoid weekend on-call risk" or "...to a T4 to cut cost".
# Captured verbatim and preserved (comma-joined, never mistaken for the
# value) so no factual meaning is lost. Purpose infinitives ("to <verb>")
# plus subordinators.
_REASON_MARKER = (
    rf"(?:to\s+{_PURPOSE_VERB}|because|since|so that|so |in order to|due to)"
)
_REASON_GROUP = rf"(?:\s+(?P<reason>{_REASON_MARKER}.*?))?"

# Pattern 1 -- from/off form: "<pronoun>? migrated|moved|switched|changed X
# from|off A to B [reason]." e.g. "we migrated the demo from A10G to a T4",
# "we moved production deploys off Friday to Tuesday to avoid weekend
# on-call risk". Rewrites to "X is now B." (A is dropped).
_FROM_OFF_TO_RE = re.compile(
    r"^(?:(?:we|they|I)\s+)?(?:migrated|moved|switched|changed)\s+"
    rf"(?P<x>.+?)\s+(?:from|off)\s+(?P<a>.+?)\s+{_TO_VALUE}"
    rf"{_REASON_GROUP}\.?$",
    re.IGNORECASE,
)

# Pattern 2 -- bare-to form (no source A): "<pronoun>? migrated|moved|
# switched X to B [reason]." e.g. "we switched the demo box to a T4".
# Deliberately excludes "changed" (ambiguous with a plain value
# assignment, e.g. "we changed the limit to 10" could mean either a
# narrative or a direct value-set -- staying conservative here). Must not
# fire when X itself contains "from"/"off" (that's pattern 1's territory,
# tried first; the explicit token check below is belt-and-suspenders).
_BARE_TO_RE = re.compile(
    r"^(?:(?:we|they|I)\s+)?(?:migrated|moved|switched)\s+"
    rf"(?P<x>.+?)\s+{_TO_VALUE}"
    rf"{_REASON_GROUP}\.?$",
    re.IGNORECASE,
)
_FROM_OFF_TOKEN_RE = re.compile(r"\b(?:from|off)\b", re.IGNORECASE)

# Pattern 3 -- passive form: "X was changed|migrated|moved|switched to B
# [reason]." e.g. "The default LR was changed to 1e-4".
_PASSIVE_WAS_TO_RE = re.compile(
    rf"^(?P<x>.+?)\s+was\s+(?:changed|migrated|moved|switched)\s+{_TO_VALUE}"
    rf"{_REASON_GROUP}\.?$",
    re.IGNORECASE,
)


def _format_declarative(x: str, b: str, reason: str | None) -> str:
    x = x.strip()
    b = b.strip()
    # Capitalize the sentence start: the captured subject X is usually
    # mid-sentence and lowercase ("the demo" -> "The demo"). Live testing
    # showed xtrace's extractor is markedly more likely to create a fact
    # from a properly-capitalized standalone sentence than a lowercase one.
    if x:
        x = x[0].upper() + x[1:]
    if b.endswith("."):
        b = b[:-1].strip()
    if reason:
        reason = reason.strip()
        if reason.endswith("."):
            reason = reason[:-1].strip()
        return f"{x} is now {b}, {reason}."
    return f"{x} is now {b}."


def normalize_to_declarative(text: str) -> str:
    """Best-effort, conservative reshaping of common change-NARRATIVE
    phrasings into a clean present-tense declarative restatement, e.g.
    "we migrated the demo from A10G to a T4" -> "the demo is now a T4."

    This is a phrasing NUDGE, not an NLP rewrite: a small, well-documented,
    anchored set of regex patterns is tried in order and the FIRST match
    wins. Any input that does not confidently match one of them -- including
    already-declarative text -- is returned byte-for-byte UNCHANGED. Any
    trailing reason clause (e.g. "to avoid weekend on-call risk") is
    preserved verbatim via a comma-join so no factual meaning is dropped.

    NEVER raises: non-str input, over-long input, or any internal error
    all fall back to returning the original `text` argument unchanged.
    """
    try:
        if not isinstance(text, str) or len(text) > _MAX_NORMALIZE_LEN:
            return text

        stripped = text.strip()
        if not stripped:
            return text

        m = _FROM_OFF_TO_RE.match(stripped)
        if m:
            return _format_declarative(m.group("x"), m.group("b"), m.group("reason"))

        m = _BARE_TO_RE.match(stripped)
        if m and not _FROM_OFF_TOKEN_RE.search(m.group("x")):
            return _format_declarative(m.group("x"), m.group("b"), m.group("reason"))

        m = _PASSIVE_WAS_TO_RE.match(stripped)
        if m:
            return _format_declarative(m.group("x"), m.group("b"), m.group("reason"))

        return text
    except Exception:  # noqa: BLE001 - best-effort nudge, must never raise
        return text


def _normalize_enabled() -> bool:
    raw = os.environ.get("TWIN_CLOUD_MEMORY_NORMALIZE", "1").strip().lower()
    return raw not in _FALSEY_VALUES


class MemoryProvider(abc.ABC):
    """Provider seam for pluggable cloud memory.

    Implementations MUST be best-effort:
      - recall() must NEVER raise; it returns "" on any failure.
      - ingest() must NEVER raise; it returns None on any failure (whether
        it "succeeded" server-side or not -- callers do not need the
        result, only the guarantee that this call cannot break their
        request path).
    """

    @abc.abstractmethod
    def recall(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> str:
        """Best-effort recall of composed memory text for `query`.

        MUST NOT raise. Returns "" on any failure (transport error,
        timeout, non-2xx response, unparseable body)."""
        raise NotImplementedError

    def recall_with_conv_ids(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Best-effort (recall_text, conv_ids) pair (quick task 260725-ltp).

        conv_ids are the STRUCTURED conv_id values the provider's search
        response tagged its hits with -- CompositeMemory.recall joins its
        local diff-store pointers against these directly, rather than
        scraping shas out of the (now clean, sha-free) recall text. The
        default implementation here just wraps recall() and returns no
        conv_ids -- a provider with no structured conv_id concept behaves
        exactly as before. MUST NOT raise; degrades to ("", []) on any
        failure."""
        try:
            return (
                self.recall(query, user_id=user_id, mode=mode, include=include, group_ids=group_ids),
                [],
            )
        except Exception:  # noqa: BLE001 - best-effort, must never raise
            return "", []

    @abc.abstractmethod
    def ingest(
        self,
        messages: list[dict],
        *,
        user_id: str,
        conv_id: str,
        outcome: str | None = None,
        agent_id: str | None = None,
        app_id: str | None = None,
        agentic: bool = False,
    ) -> None:
        """Best-effort ingest of `messages` (and optional `outcome`).

        MUST NOT raise. Always returns None, whether or not the write
        succeeded server-side -- ingest is fire-and-forget from the
        caller's perspective."""
        raise NotImplementedError


class NoOpMemory(MemoryProvider):
    """The default provider when the integration is disabled (no key, or
    TWIN_CLOUD_MEMORY off). Makes no network call whatsoever, guaranteeing
    the backend behaves exactly as it did before this module existed."""

    def recall(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> str:
        return ""

    def ingest(
        self,
        messages: list[dict],
        *,
        user_id: str,
        conv_id: str,
        outcome: str | None = None,
        agent_id: str | None = None,
        app_id: str | None = None,
        agentic: bool = False,
    ) -> None:
        return None


class XtraceMemory(MemoryProvider):
    """xtrace.ai-backed MemoryProvider. httpx-only (already a pinned backend
    dependency -- see deploy/requirements-backend.txt and
    capture/vllm_engine.py's existing httpx usage; no new package)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        recall_mode: str = _DEFAULT_RECALL_MODE,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._recall_mode = recall_mode

    def _headers(self) -> dict:
        # NEVER log this dict -- it carries the secret key.
        return {"x-api-key": self._api_key, "content-type": "application/json"}

    def _search_response(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> dict | None:
        """POST /v1/memories/search ONCE and return the parsed JSON body on
        a 2xx response, else None. Never raises -- same guards as the
        original recall() implementation (transport error, non-2xx, bad
        JSON all degrade to None). Both recall() and recall_with_conv_ids()
        are built on this single call so no code path ever issues two
        searches for one logical recall."""
        body: dict = {"query": query, "user_id": user_id, "mode": mode or self._recall_mode}
        if include is not None:
            body["include"] = include
        if group_ids is not None:
            body["group_ids"] = group_ids

        try:
            resp = httpx.post(
                f"{self._base_url}/v1/memories/search",
                json=body,
                headers=self._headers(),
                timeout=_DEFAULT_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
            print(f"[cloud_memory] recall failed: {type(exc).__name__}", flush=True)
            return None

        if resp.status_code < 200 or resp.status_code >= 300:
            # Status only -- never the response body (could echo the query)
            # or any header (could echo the key back).
            print(f"[cloud_memory] recall non-2xx status={resp.status_code}", flush=True)
            return None

        try:
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - malformed body must not raise
            print(f"[cloud_memory] recall JSON parse failed: {type(exc).__name__}", flush=True)
            return None

    @staticmethod
    def _extract_recall_text(data) -> str:
        """Apply the existing _RECALL_TEXT_FIELDS precedence (leading with
        "context") to a parsed search-response body, falling back to
        json.dumps(data) for a dict with no recognised field. `data is
        None` (failed/non-2xx/unparseable response) -> ""."""
        if data is None:
            return ""

        if isinstance(data, dict):
            for key in _RECALL_TEXT_FIELDS:
                value = data.get(key)
                if isinstance(value, str) and value:
                    return value

        # No well-known text field found -- fall back to the raw parsed body
        # so the demo still gets something usable out of a 2xx response.
        try:
            return json.dumps(data)
        except Exception:  # noqa: BLE001 - never raise out of recall()
            return ""

    def recall(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> str:
        data = self._search_response(query, user_id=user_id, mode=mode, include=include, group_ids=group_ids)
        return self._extract_recall_text(data)

    def recall_with_conv_ids(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        """(recall_text, conv_ids) from a SINGLE search call. conv_ids are
        the ordered, de-duplicated conv_id values carried on each hit in
        data["data"] -- the structured join CompositeMemory.recall uses
        instead of scraping shas out of the (sha-free, since the "context"
        field promotion) recall text (quick task 260725-ltp)."""
        try:
            data = self._search_response(query, user_id=user_id, mode=mode, include=include, group_ids=group_ids)
            text = self._extract_recall_text(data)

            conv_ids: list[str] = []
            if isinstance(data, dict):
                hits = data.get("data")
                if isinstance(hits, list):
                    seen: dict[str, None] = {}
                    for hit in hits:
                        if not isinstance(hit, dict):
                            continue
                        conv_id = hit.get("conv_id")
                        if isinstance(conv_id, str) and conv_id and conv_id not in seen:
                            seen[conv_id] = None
                    conv_ids = list(seen.keys())

            return text, conv_ids
        except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
            print(f"[cloud_memory] recall_with_conv_ids failed: {type(exc).__name__}", flush=True)
            return "", []

    def ingest(
        self,
        messages: list[dict],
        *,
        user_id: str,
        conv_id: str,
        outcome: str | None = None,
        agent_id: str | None = None,
        app_id: str | None = None,
        agentic: bool = False,
    ) -> None:
        # Assistant-only, copy-not-mutate normalization nudge (quick task
        # 260725-jji): reshape change-narrative assistant text into a clean
        # declarative restatement so xtrace's supersession fires. User turns
        # and the caller's original list/dicts are never touched. Gated
        # behind TWIN_CLOUD_MEMORY_NORMALIZE (default ON); off => the
        # caller's messages are posted byte-for-byte unchanged.
        out_messages = messages
        if _normalize_enabled():
            out_messages = []
            for m in messages:
                if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                    try:
                        new_content = normalize_to_declarative(m["content"])
                    except Exception:  # noqa: BLE001 - defensive; never raise
                        new_content = m["content"]
                    out_messages.append({**m, "content": new_content})
                else:
                    out_messages.append(m)

        body: dict = {
            "messages": out_messages,
            "user_id": user_id,
            "conv_id": conv_id,
            "agentic": agentic,
        }
        if outcome is not None:
            body["outcome"] = outcome
        if agent_id is not None:
            body["agent_id"] = agent_id
        if app_id is not None:
            body["app_id"] = app_id

        try:
            resp = httpx.post(
                f"{self._base_url}/v1/memories",
                json=body,
                headers=self._headers(),
                timeout=_DEFAULT_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
            print(f"[cloud_memory] ingest failed: {type(exc).__name__}", flush=True)
            return None

        if resp.status_code < 200 or resp.status_code >= 300:
            print(f"[cloud_memory] ingest non-2xx status={resp.status_code}", flush=True)
        return None


# Cap on how many diff pointers CompositeMemory.recall() will append to a
# single recall response, so a large recall (many referenced commits) can
# never bloat the augmented prompt unboundedly.
_MAX_DIFF_POINTERS = 5


def _diff_pointer_line(record: dict) -> str:
    """Build ONE lean, metadata-only pointer line for a resolved diff
    record. NEVER includes the verbatim diff body -- only sha/file-count/
    line-counts and the actionable GET path (threat T-l62-03)."""
    sha = record.get("sha") or ""
    short_sha = sha[:7] if sha else str(record.get("key", ""))
    files = record.get("files") or []
    additions = record.get("additions", 0)
    deletions = record.get("deletions", 0)
    key = record.get("key", "")
    return (
        f"[diff available: commit {short_sha}, {len(files)} file(s), "
        f"+{additions}/-{deletions} -- GET /twin/diff/{key}]"
    )


class CompositeMemory(MemoryProvider):
    """Wraps an inner MemoryProvider with a local diff_store.DiffStore
    (quick task 260725-l62).

    recall() delegates to the inner provider's recall_with_conv_ids() and
    appends ONE lean pointer line per commit that has a stored local diff --
    NEVER the verbatim diff body itself (privacy is the feature: verbatim
    code stays local). Pointer count is capped at _MAX_DIFF_POINTERS.

    JOIN STRATEGY (quick task 260725-ltp, fixing a live regression): the
    primary join is STRUCTURED -- conv_ids returned by the inner provider
    are resolved directly against the diff store (the store key IS the
    conv_id: commit_key(sha) == "commit-{sha}"). This is required because
    promoting "context" to the top of _RECALL_TEXT_FIELDS (quick task
    260725-ltp) means the recalled TEXT is now the clean composed string,
    which no longer reliably contains a bare sha token the old
    parse_commit_shas(text) scrape depended on -- the old raw-JSON fallback
    happened to carry the sha incidentally via conv_id-shaped fields, so the
    diff pointer silently stopped appearing once recall() started returning
    clean text. When the inner provider supplies no conv_ids (a provider
    without that concept, or the default MemoryProvider.recall_with_conv_ids
    wrapper), this falls back to the original parse_commit_shas(text) scrape
    so nothing regresses for providers/tests that predate this change.

    ingest() is a pure pass-through to the inner provider -- the verbatim
    diff is captured at commit time (routers/events.py), not reconstructed
    here from ingest messages (which only ever carry diff_or_summary, the
    depth-truncated form).

    Both methods stay best-effort (never raise), matching the
    MemoryProvider contract.
    """

    def __init__(self, inner: MemoryProvider, store: "diff_store.DiffStore") -> None:
        self._inner = inner
        self._store = store

    def _resolve_record(self, conv_id_or_sha: str) -> dict | None:
        """Try an exact diff-store hit on `conv_id_or_sha` first (the
        structured-conv_id join path: the store key IS commit_key(sha)), then
        fall back to DiffStore.resolve (handles bare/short shas and, for
        robustness, a "commit-" prefix stripped back to a bare sha)."""
        record = self._store.get(conv_id_or_sha)
        if record is not None:
            return record

        record = self._store.resolve(conv_id_or_sha)
        if record is not None:
            return record

        bare = conv_id_or_sha[len("commit-"):] if conv_id_or_sha.startswith("commit-") else conv_id_or_sha
        if bare != conv_id_or_sha:
            record = self._store.resolve(bare)
        return record

    def recall(
        self,
        query: str,
        *,
        user_id: str | None = None,
        mode: str | None = None,
        include: list[str] | None = None,
        group_ids: list[str] | None = None,
    ) -> str:
        try:
            text, conv_ids = self._inner.recall_with_conv_ids(
                query, user_id=user_id, mode=mode, include=include, group_ids=group_ids
            )
        except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
            print(f"[cloud_memory] composite recall inner failed: {type(exc).__name__}", flush=True)
            return ""

        try:
            if not text:
                return text

            join_tokens = list(conv_ids) if conv_ids else diff_store.parse_commit_shas(text)
            if not join_tokens:
                return text

            pointers: list[str] = []
            seen_keys: set = set()
            for token in join_tokens:
                record = self._resolve_record(token)
                if record is None:
                    continue
                record_key = record.get("key") or token
                if record_key in seen_keys:
                    continue
                seen_keys.add(record_key)
                pointers.append(_diff_pointer_line(record))
                if len(pointers) >= _MAX_DIFF_POINTERS:
                    break

            if not pointers:
                return text

            return text + "\n\n" + "\n".join(pointers)
        except Exception as exc:  # noqa: BLE001 - best-effort; degrade to the un-adorned inner text
            print(f"[cloud_memory] composite recall pointer-join failed: {type(exc).__name__}", flush=True)
            return text

    def ingest(
        self,
        messages: list[dict],
        *,
        user_id: str,
        conv_id: str,
        outcome: str | None = None,
        agent_id: str | None = None,
        app_id: str | None = None,
        agentic: bool = False,
    ) -> None:
        try:
            return self._inner.ingest(
                messages,
                user_id=user_id,
                conv_id=conv_id,
                outcome=outcome,
                agent_id=agent_id,
                app_id=app_id,
                agentic=agentic,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort, must never raise
            print(f"[cloud_memory] composite ingest inner failed: {type(exc).__name__}", flush=True)
            return None


# Module-cached singleton provider (constructed lazily, at first call) plus
# a test hook to reset it -- env is read at CALL time (not import time) so
# tests can toggle it between cases, but the constructed provider is reused
# across calls until _reset_provider_cache() runs.
_provider_cache: MemoryProvider | None = None


def _reset_provider_cache() -> None:
    """Test hook: clear the cached provider so the next get_memory_provider()
    call re-reads env from scratch."""
    global _provider_cache
    _provider_cache = None


def _cloud_memory_enabled() -> bool:
    raw = os.environ.get("TWIN_CLOUD_MEMORY", "1").strip().lower()
    return raw not in _FALSEY_VALUES


def get_memory_provider() -> MemoryProvider:
    """Return the active MemoryProvider, cached after the first call.

    NoOpMemory when XTRACE_API_KEY is unset/empty OR TWIN_CLOUD_MEMORY is
    falsey; XtraceMemory otherwise. Never hardcodes a key or a real base
    URL secret -- the default base URL is public and non-secret.

    When diff_store.get_diff_store() (quick task 260725-l62) returns a
    usable local DiffStore (TWIN_DIFF_STORE enabled + data dir usable), the
    selected base provider is wrapped in CompositeMemory so recall() gains
    lean local-diff pointers. When the diff store is unavailable, the base
    provider is returned UNCHANGED -- byte-for-byte the prior behavior."""
    global _provider_cache
    if _provider_cache is not None:
        return _provider_cache

    api_key = os.environ.get("XTRACE_API_KEY", "")
    if not api_key or not _cloud_memory_enabled():
        base_provider: MemoryProvider = NoOpMemory()
    else:
        base_url = os.environ.get("XTRACE_BASE_URL", _DEFAULT_BASE_URL)
        recall_mode = os.environ.get("XTRACE_RECALL_MODE", _DEFAULT_RECALL_MODE)
        base_provider = XtraceMemory(api_key, base_url, recall_mode)

    try:
        store = diff_store.get_diff_store()
    except Exception as exc:  # noqa: BLE001 - best-effort; fall back to the base provider
        print(f"[cloud_memory] get_diff_store failed: {type(exc).__name__}", flush=True)
        store = None

    _provider_cache = CompositeMemory(base_provider, store) if store is not None else base_provider
    return _provider_cache
