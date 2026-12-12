"""One-time helper: create a Mistral Voxtral cloned voice profile.

This module is intentionally **outside** `main.py` (which loads a tokenizer at
import time, making a CLI entry point there unusable) and its only imports are
stdlib plus a lazy `httpx`. Nothing in `main.py` or any request-time server
path may import this module — cloning must stay a manual, human-invoked,
one-time action, never a request-time call.

Consent note: cloning a voice without the speaker's explicit consent violates
Mistral's usage policy and this project's capture-consent posture (see
`capture/consent_gate.py`). Only run this against a voice sample you have
explicit consent to clone.

Usage:
    python voxtral_clone_voice.py --name d2 --sample /path/to/d2.wav

The Voices endpoint's exact request-body key names are the one unverified
area of the Voxtral integration (see the plan this module was built from).
This helper is written to survive that: it prints the full raw JSON response
plus a ready-to-paste `export TWIN_VOXTRAL_VOICE_ID=...` line, scanning for
the id under the first key found among `voice_id` / `id` / `name`. If the
default URL turns out to be wrong, override it with
`TWIN_VOXTRAL_VOICES_URL` rather than editing this file.
"""

from __future__ import annotations

import argparse
import base64
import json
import os


def create_voice_profile(name: str, sample_path: str, retention_notice: int | None = None) -> dict:
    """POST a named voice-clone request to the Mistral Voices endpoint.

    Reads `sample_path` (a clip of at least 2-3s), base64-encodes it, and
    POSTs it to `TWIN_VOXTRAL_VOICES_URL` (default
    `https://api.mistral.ai/v1/audio/voices`). Raises `RuntimeError` before
    any HTTP call if `MISTRAL_API_KEY` is unset.

    Body keys follow the published Voices reference: `sample_audio` (base64),
    `name`, and the optional `sample_filename`. `retention_notice` is sent only
    when the caller passes one, so omitting it inherits the API default (30)
    rather than this helper inventing a value.

    Returns the parsed JSON response (raw, unmodified) so the caller can
    inspect it regardless of which key names Mistral actually uses.
    """
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set")

    import httpx

    with open(sample_path, "rb") as fh:
        sample_b64 = base64.b64encode(fh.read()).decode("ascii")

    url = os.environ.get("TWIN_VOXTRAL_VOICES_URL", "https://api.mistral.ai/v1/audio/voices")
    payload = {
        "name": name,
        "sample_audio": sample_b64,
        "sample_filename": os.path.basename(sample_path),
    }
    if retention_notice is not None:
        payload["retention_notice"] = retention_notice
    resp = httpx.post(
        url,
        timeout=120.0,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def _print_voice_id_export(data: dict) -> None:
    """Print the raw response, then a best-effort `export TWIN_VOXTRAL_VOICE_ID=...`.

    The reference documents the id under `id`, but this still scans
    id / voice_id / name in order so a shape change stays recoverable.
    """
    print(json.dumps(data, indent=2))
    for key in ("id", "voice_id", "name"):
        value = data.get(key) if isinstance(data, dict) else None
        if value:
            print(f"export TWIN_VOXTRAL_VOICE_ID={value}")
            return
    print("WARN: could not find a voice id under id/voice_id/name in the response above; "
          "inspect the JSON and set TWIN_VOXTRAL_VOICE_ID manually.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a one-time Mistral Voxtral cloned voice profile. "
                     "Only run this with the speaker's explicit consent."
    )
    parser.add_argument("--name", required=True, help="Voice profile name (e.g. 'd2')")
    parser.add_argument("--sample", required=True, help="Path to a local audio sample (2-3s minimum)")
    parser.add_argument(
        "--retention-notice",
        type=int,
        default=None,
        help="Retention notice to send with the profile. Omit to inherit the API default (30).",
    )
    args = parser.parse_args()

    data = create_voice_profile(args.name, args.sample, retention_notice=args.retention_notice)
    _print_voice_id_export(data)


if __name__ == "__main__":
    main()
