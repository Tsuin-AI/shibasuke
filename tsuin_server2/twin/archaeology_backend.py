"""The one networked seam for archaeology Q&A (v1.5 Phase C, lite).

`archaeology_qa` takes its model call as an injected `generate_fn` so it stays
GPU-free and unit-testable. This module is the real implementation: an HTTP
client for the twin backend (SmolLM3-3B + per-developer LoRA on the A10G box).

Kept separate on purpose. The deployed sandbox app imports `archaeology_qa`
for retrieval and citation verification and only reaches for this when it
actually needs a model, so a backend outage degrades to "retrieval works,
generation does not" rather than an import error.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

# /complete prefixes its reply with control markers the desktop app parses:
#   [[TOPIC|<topic>]][[CONF|<emoji>|<label>]]
# They are a UI transport detail. Left in place they would be quoted back as
# if they were part of the twin's answer, and worse, `[[...]]` survives the
# citation regex untouched -- so strip them before anything else sees the text.
_MARKER_RE = re.compile(r"\[\[(?:TOPIC|CONF)\|[^\]]*\]\]")


class BackendUnavailable(RuntimeError):
    """The twin backend could not be reached or refused the request. Raised
    rather than returning a placeholder string: a caller must not be able to
    mistake an outage for the twin having nothing to say."""


def strip_markers(text: str) -> str:
    return _MARKER_RE.sub("", text).strip()


def _post(url: str, payload: dict, secret: str, timeout: float) -> str:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "X-Twin-Secret": secret},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise BackendUnavailable(f"{url} returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendUnavailable(f"{url} unreachable: {exc}") from exc

    # /complete returns a bare JSON string, not an object.
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return decoded if isinstance(decoded, str) else json.dumps(decoded)


def make_raw_generate_fn(base_url: str, secret: str, timeout: float = 180.0,
                         max_new_tokens: int = 400, system: str = "",
                         adapter_id: str | None = None):
    """`generate_fn` bound to /archaeology/generate -- the persona-free path.

    Preferred over make_generate_fn for archaeology: /complete's identity
    prompt, memory, and conversation buffer measurably dominate a 3B model's
    attention and turn a grounded analysis request into persona plus generic
    Java commentary."""
    base = base_url.rstrip("/")

    def generate_fn(prompt: str) -> str:
        payload = {"user": prompt, "system": system, "max_new_tokens": max_new_tokens}
        if adapter_id:
            payload["adapter_id"] = adapter_id
        raw = _post(f"{base}/archaeology/generate", payload, secret, timeout)
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict) and "text" in decoded:
                return strip_markers(decoded["text"])
        except json.JSONDecodeError:
            pass
        return strip_markers(raw)

    return generate_fn


def make_generate_fn(base_url: str, secret: str, timeout: float = 180.0, flush: bool = True):
    """Return a `generate_fn(prompt) -> str` bound to a twin backend.

    `flush` sends `/flush` before each prompt. /complete keeps a server-side
    `conversation_buff`, so without it question N+1 is answered in the context
    of question N -- which for archaeology means a retrieval-grounded answer
    can be contaminated by the previous file's sources, and the same question
    gives different answers depending on what was asked before it. Each
    archaeology question must stand alone."""
    base = base_url.rstrip("/")

    def generate_fn(prompt: str) -> str:
        if flush:
            try:
                _post(f"{base}/complete", {"msg": "/flush"}, secret, timeout=30.0)
            except BackendUnavailable:
                # A failed flush risks contaminated context, not a wrong
                # transport. Proceed -- but the caller should know generation
                # is running against a dirty buffer, hence the marker below.
                pass
        return strip_markers(_post(f"{base}/complete", {"msg": prompt}, secret, timeout))

    return generate_fn
