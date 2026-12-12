"""Offline, no-network behavioural tests for the Voxtral (Mistral) voice stack.

`main.py` cannot be imported directly in tests -- it loads a tokenizer at
import time (line ~294), which is unavailable/slow in this offline test
environment. Instead this module parses `main.py`'s source with `ast`, pulls
out only the top-level `_synthesize_tts`, `_voxtral_tts_wav` and
`_voxtral_stt_text` function definitions, compiles them into a synthetic
`ast.Module`, and `exec`s that in a namespace seeded with stubs for every
other name those functions reference. `_synthesize_tts`'s inner
`from capture import config as _cfg` resolves for real (the `capture`
package is importable from this test's cwd), so these tests exercise the
*actual* `integration_enabled()` gate rather than a mock of it.

No test in this module makes a network call or requires MISTRAL_API_KEY to
be set. Every httpx interaction is stubbed via `sys.modules["httpx"]`.
"""

from __future__ import annotations

import ast
import base64
import sys
from pathlib import Path

import pytest

# tsuin_server2/tests/ -> tsuin_server2/
_MAIN_PY = Path(__file__).resolve().parent.parent / "main.py"
_WANTED_FUNCTIONS = {"_synthesize_tts", "_voxtral_tts_wav", "_voxtral_stt_text"}


def _load_functions_code():
    """Parse main.py and compile only the wanted top-level function defs.

    Asserts up front that every requested function was found -- a rename in
    main.py fails this loudly at collection time instead of silently
    skipping coverage.
    """
    source = _MAIN_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MAIN_PY))
    found = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in _WANTED_FUNCTIONS
    }
    missing = _WANTED_FUNCTIONS - set(found)
    assert not missing, (
        f"main.py no longer defines expected function(s) {sorted(missing)} -- "
        "were they renamed or removed? Update this test's _WANTED_FUNCTIONS."
    )
    module = ast.Module(body=[found[name] for name in _WANTED_FUNCTIONS], type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, filename=str(_MAIN_PY), mode="exec")


# Parsing (not importing/executing) main.py at collection time is cheap and
# does not touch the tokenizer-loading import path.
_CODE = _load_functions_code()


def _make_recorder(name, return_value=None, raise_exc=None):
    """A stand-in for a TTS engine function that records every call."""
    calls = []

    def _fn(*args, **kwargs):
        calls.append((args, kwargs))
        if raise_exc is not None:
            raise raise_exc
        return return_value

    _fn.calls = calls
    _fn.__name__ = name
    return _fn


class _FakeHttpxModule:
    """A minimal stand-in for the `httpx` module exposing only `.post`."""

    def __init__(self, post_fn):
        self.post = post_fn


class _FakeResponse:
    """A minimal stand-in for an `httpx.Response`."""

    def __init__(self, json_data=None, status_code=200, content=b""):
        self._json = json_data if json_data is not None else {}
        self.status_code = status_code
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Every voice/voxtral-related env var starts unset for every test."""
    for var in (
        "MISTRAL_API_KEY", "TWIN_ENABLE_VOXTRAL", "TWIN_ENABLE_PAID_APIS",
        "TWIN_TTS_ENGINE", "TWIN_STT_ENGINE", "TWIN_TTS_VOICE",
        "INWORLD_API_KEY", "TWIN_ENABLE_INWORLD",
        "TENSTORRENT_API_KEY", "TWIN_ENABLE_TENSTORRENT",
        "TWIN_VOXTRAL_VOICE_ID", "TWIN_VOXTRAL_CONTEXT_BIAS",
        "TWIN_VOXTRAL_VOICES_URL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def voice_ns():
    """A fresh namespace with the extracted functions exec'd, plus recorder stubs."""
    say_stub = _make_recorder("say", return_value=b"SAY_AUDIO")
    inworld_stub = _make_recorder("inworld", return_value=b"INWORLD_AUDIO")
    tt_stub = _make_recorder("tenstorrent", return_value=b"TT_AUDIO")
    ns = {
        "os": __import__("os"),
        "base64": base64,
        "_HAS_SAY": True,
        "KittenTTS": None,
        "_macos_say_wav": say_stub,
        "_inworld_tts_wav": inworld_stub,
        "_tenstorrent_tts_wav": tt_stub,
        "_trim_trailing_tts_noise": lambda audio, *a, **k: audio,
        "numpy_to_mp3_bytes": lambda arr, *a, **k: b"KITTEN_AUDIO",
    }
    exec(_CODE, ns)  # noqa: S102 - intentional, extracted trusted source
    ns["_stubs"] = {"say": say_stub, "inworld": inworld_stub, "tenstorrent": tt_stub}
    return ns


@pytest.fixture
def block_httpx(monkeypatch):
    """Install an httpx stub that fails the test if `.post` is ever called."""
    def _forbidden_post(*args, **kwargs):
        raise AssertionError("httpx.post should not have been called")

    fake = _FakeHttpxModule(_forbidden_post)
    monkeypatch.setitem(sys.modules, "httpx", fake)
    return fake


# --- _synthesize_tts: engine selection / AUTO ladder -----------------------





def test_voxtral_chosen_ahead_of_inworld(voice_ns, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    monkeypatch.setenv("TWIN_ENABLE_VOXTRAL", "1")
    monkeypatch.setenv("INWORLD_API_KEY", "fake-inworld-key")
    monkeypatch.setenv("TWIN_ENABLE_INWORLD", "1")

    wav_b64 = base64.b64encode(b"W" * 100).decode()
    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"audio_data": wav_b64}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_synthesize_tts"]("hello world")
    assert result == b"W" * 100
    assert not voice_ns["_stubs"]["inworld"].calls


def test_master_switch_enables_voxtral(voice_ns, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    monkeypatch.setenv("TWIN_ENABLE_PAID_APIS", "1")

    wav_b64 = base64.b64encode(b"X" * 100).decode()
    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"audio_data": wav_b64}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_synthesize_tts"]("hi")
    assert result == b"X" * 100


def test_voxtral_failure_falls_back_to_inworld(voice_ns, monkeypatch, capsys):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    monkeypatch.setenv("TWIN_ENABLE_VOXTRAL", "1")
    monkeypatch.setenv("INWORLD_API_KEY", "fake-inworld-key")
    monkeypatch.setenv("TWIN_ENABLE_INWORLD", "1")

    def _raise_post(*a, **k):
        raise ConnectionError("boom")

    fake = _FakeHttpxModule(_raise_post)
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_synthesize_tts"]("hello")
    assert result == b"INWORLD_AUDIO"
    assert voice_ns["_stubs"]["inworld"].calls
    out = capsys.readouterr().out
    assert "WARN: Voxtral TTS failed (ConnectionError" in out


def test_forced_engine_bypasses_enable_flag(voice_ns, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    monkeypatch.setenv("TWIN_TTS_ENGINE", "voxtral")
    # TWIN_ENABLE_VOXTRAL intentionally left unset -- forcing the engine is a
    # deliberate opt-in that still requires the key, not the enable flag.

    wav_b64 = base64.b64encode(b"Y" * 100).decode()
    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"audio_data": wav_b64}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_synthesize_tts"]("hello")
    assert result == b"Y" * 100


# --- _voxtral_tts_wav: unit behaviour ---------------------------------------

def test_voxtral_tts_wav_missing_key_raises_before_http(voice_ns, block_httpx):
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        voice_ns["_voxtral_tts_wav"]("hello")


def test_voxtral_tts_wav_decodes_audio(voice_ns, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    wav_bytes = b"RIFF" + b"\x00" * 40  # >= 44-byte bare WAV header
    wav_b64 = base64.b64encode(wav_bytes).decode()
    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"audio_data": wav_b64}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_voxtral_tts_wav"]("hello")
    assert result == wav_bytes


def test_voxtral_tts_wav_missing_audio_data_raises(voice_ns, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    with pytest.raises(RuntimeError, match="audio_data"):
        voice_ns["_voxtral_tts_wav"]("hello")


# --- _voxtral_stt_text: unit behaviour --------------------------------------

def test_voxtral_stt_text_missing_key_raises(voice_ns, block_httpx, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF" + b"\x00" * 40)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        voice_ns["_voxtral_stt_text"](str(clip))


def test_voxtral_stt_text_retries_without_context_bias_on_4xx(voice_ns, monkeypatch, tmp_path):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF" + b"\x00" * 40)

    seen_data = []

    def _post(*a, **k):
        seen_data.append(k.get("data"))
        if len(seen_data) == 1:
            return _FakeResponse({}, status_code=400)
        return _FakeResponse({"text": "hello world"}, status_code=200)

    fake = _FakeHttpxModule(_post)
    monkeypatch.setitem(sys.modules, "httpx", fake)

    result = voice_ns["_voxtral_stt_text"](str(clip))
    assert result == "hello world"
    assert len(seen_data) == 2
    assert "context_bias" in seen_data[0]
    assert "context_bias" not in seen_data[1]


# --- voxtral_clone_voice: standalone helper (normal import -- it is cheap) --

def test_create_voice_profile_missing_key_raises(monkeypatch, block_httpx, tmp_path):
    import voxtral_clone_voice as vcv

    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"RIFF" + b"\x00" * 40)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        vcv.create_voice_profile("d2", str(sample))


def test_clone_cli_prints_export_line_voice_id_key(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"RIFF" + b"\x00" * 40)

    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"voice_id": "abc123"}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    import voxtral_clone_voice as vcv
    monkeypatch.setattr(sys, "argv", ["voxtral_clone_voice.py", "--name", "d2", "--sample", str(sample)])
    vcv.main()

    out = capsys.readouterr().out
    assert '"voice_id": "abc123"' in out
    assert "export TWIN_VOXTRAL_VOICE_ID=abc123" in out


def test_clone_cli_prints_export_line_id_key(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.setenv("TWIN_VOXTRAL_VOICE_ID", "fake-voice")
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"RIFF" + b"\x00" * 40)

    fake = _FakeHttpxModule(lambda *a, **k: _FakeResponse({"id": "xyz789"}))
    monkeypatch.setitem(sys.modules, "httpx", fake)

    import voxtral_clone_voice as vcv
    monkeypatch.setattr(sys, "argv", ["voxtral_clone_voice.py", "--name", "d2", "--sample", str(sample)])
    vcv.main()

    out = capsys.readouterr().out
    assert '"id": "xyz789"' in out
    assert "export TWIN_VOXTRAL_VOICE_ID=xyz789" in out


def test_voxtral_tts_wav_without_voice_raises_before_http(voice_ns, monkeypatch, block_httpx):
    """No voice configured must fail fast, not round-trip to a guaranteed 400.

    The API answers 400 "Either ref_audio or voice must be provided" -- there
    is no preset fallback -- so the error names the knob the operator has to
    set. block_httpx proves no request was attempted.
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "fake-key")
    monkeypatch.delenv("TWIN_VOXTRAL_VOICE_ID", raising=False)
    monkeypatch.delenv("TWIN_TTS_VOICE", raising=False)
    with pytest.raises(RuntimeError, match="TWIN_VOXTRAL_VOICE_ID"):
        voice_ns["_voxtral_tts_wav"]("hello")
