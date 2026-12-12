"""Tests for capture/vllm_engine.py (quick task 260723-5sn, Task 1; hardened
crash-recovery cases quick task 260723-er0).

GPU-free / no real `vllm` / no real subprocess: pure-helper assertions for
_build_spawn_argv/_completions_payload, plus kill() escalation proven by
monkeypatching vllm_engine.os.getpgid/os.killpg and a fake Popen handle
whose wait() raises subprocess.TimeoutExpired once. Mirrors
test_think_mode.py's stub-and-monkeypatch style.
"""

from __future__ import annotations

import subprocess

import httpx

import capture.vllm_engine as vllm_engine


# --- _build_spawn_argv ---------------------------------------------------


def test_build_spawn_argv_carries_required_flags_and_env():
    argv, env = vllm_engine._build_spawn_argv("BASE")

    assert argv[:3] == ["vllm", "serve", "BASE"]
    assert "--enforce-eager" in argv
    assert argv[argv.index("--dtype") + 1] == "half"
    assert "--enable-lora" in argv
    assert argv[argv.index("--max-lora-rank") + 1] == "16"
    assert argv[argv.index("--max-loras") + 1] == "2"
    assert env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"


def test_build_spawn_argv_honors_twin_vllm_port_override(monkeypatch):
    monkeypatch.setenv("TWIN_VLLM_PORT", "9100")

    argv, _env = vllm_engine._build_spawn_argv("BASE")

    assert argv[argv.index("--port") + 1] == "9100"
    assert vllm_engine._base_url().endswith(":9100")


def test_build_spawn_argv_honors_other_twin_vllm_knob_overrides(monkeypatch):
    monkeypatch.setenv("TWIN_VLLM_MAX_LEN", "2048")
    monkeypatch.setenv("TWIN_VLLM_GPU_UTIL", "0.6")
    monkeypatch.setenv("TWIN_VLLM_MAX_LORAS", "4")
    monkeypatch.setenv("TWIN_VLLM_MAX_LORA_RANK", "32")

    argv, _env = vllm_engine._build_spawn_argv("BASE")

    assert argv[argv.index("--max-model-len") + 1] == "2048"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.6"
    assert argv[argv.index("--max-loras") + 1] == "4"
    assert argv[argv.index("--max-lora-rank") + 1] == "32"


# --- _completions_payload -------------------------------------------------


def test_completions_payload_uses_named_adapter_and_greedy_temperature():
    payload = vllm_engine._completions_payload("PROMPT", 256, "demo-dev-v27")

    assert payload == {
        "model": "demo-dev-v27",
        "prompt": "PROMPT",
        "max_tokens": 256,
        "temperature": 0.0,
        "skip_special_tokens": True,
    }
    assert "top_p" not in payload
    assert "top_k" not in payload


def test_completions_payload_falls_back_to_served_base_when_no_adapter(monkeypatch):
    monkeypatch.setattr(vllm_engine, "_SERVED_BASE", "the-base-model")

    payload = vllm_engine._completions_payload("PROMPT", 256, None)

    assert payload["model"] == "the-base-model"


def test_completions_payload_extra_merges_new_keys_and_keeps_base_keys():
    payload = vllm_engine._completions_payload(
        "PROMPT", 256, "demo-dev-v27", extra={"guided_regex": "X"}
    )

    assert payload["guided_regex"] == "X"
    assert payload["model"] == "demo-dev-v27"
    assert payload["prompt"] == "PROMPT"
    assert payload["max_tokens"] == 256
    assert payload["temperature"] == 0.0
    assert payload["skip_special_tokens"] is True


def test_completions_payload_extra_none_is_byte_identical_to_no_extra_arg():
    no_arg = vllm_engine._completions_payload("PROMPT", 256, "demo-dev-v27")
    explicit_none = vllm_engine._completions_payload("PROMPT", 256, "demo-dev-v27", extra=None)

    assert no_arg == explicit_none == {
        "model": "demo-dev-v27",
        "prompt": "PROMPT",
        "max_tokens": 256,
        "temperature": 0.0,
        "skip_special_tokens": True,
    }


# --- kill() escalation -----------------------------------------------------


class _FakeProc:
    def __init__(self, pid: int, fail_first_wait: bool):
        self.pid = pid
        self._fail_first_wait = fail_first_wait
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self._fail_first_wait and self.wait_calls == 1:
            raise subprocess.TimeoutExpired(cmd="vllm", timeout=timeout)
        return 0

    def poll(self):
        # A "live" fake process: still running (poll() returns None) until
        # kill()'s .wait() (real or faked) marks it exited. Callers of
        # ensure_healthy/spawn in these tests only ever probe a live proc.
        return None


def _install_killpg_recorder(monkeypatch):
    sent = []

    def fake_getpgid(pid):
        return pid  # pgid == pid is fine for this stub

    def fake_killpg(pgid, sig):
        sent.append((pgid, sig))

    monkeypatch.setattr(vllm_engine.os, "getpgid", fake_getpgid)
    monkeypatch.setattr(vllm_engine.os, "killpg", fake_killpg)
    return sent


def test_kill_sigterms_the_process_group_and_clears_proc(monkeypatch):
    sent = _install_killpg_recorder(monkeypatch)
    fake_proc = _FakeProc(pid=1234, fail_first_wait=False)
    monkeypatch.setattr(vllm_engine, "_PROC", fake_proc)

    vllm_engine.kill()

    assert sent == [(1234, vllm_engine.signal.SIGTERM)]
    assert vllm_engine._PROC is None


def test_kill_escalates_to_sigkill_on_timeout(monkeypatch):
    sent = _install_killpg_recorder(monkeypatch)
    fake_proc = _FakeProc(pid=5678, fail_first_wait=True)
    monkeypatch.setattr(vllm_engine, "_PROC", fake_proc)

    vllm_engine.kill()

    assert sent == [
        (5678, vllm_engine.signal.SIGTERM),
        (5678, vllm_engine.signal.SIGKILL),
    ]
    assert fake_proc.wait_calls == 2
    assert vllm_engine._PROC is None


def test_kill_is_a_safe_noop_when_nothing_is_running(monkeypatch):
    sent = _install_killpg_recorder(monkeypatch)
    monkeypatch.setattr(vllm_engine, "_PROC", None)

    vllm_engine.kill()  # must not raise

    assert sent == []


# --- is_healthy / ensure_healthy / generate_text resilience (quick 260723-er0) --------


class _FakeResp:
    def __init__(self, status_code: int, json_body: dict | None = None):
        self.status_code = status_code
        self._json_body = json_body or {}

    def json(self):
        return self._json_body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=self)


def test_is_healthy_true_on_200(monkeypatch):
    monkeypatch.setattr(vllm_engine.httpx, "get", lambda *a, **k: _FakeResp(200))

    assert vllm_engine.is_healthy() is True


def test_is_healthy_false_on_non_200(monkeypatch):
    monkeypatch.setattr(vllm_engine.httpx, "get", lambda *a, **k: _FakeResp(500))

    assert vllm_engine.is_healthy() is False


def test_is_healthy_false_and_never_raises_when_httpx_get_raises(monkeypatch):
    def _raise(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(vllm_engine.httpx, "get", _raise)

    assert vllm_engine.is_healthy() is False  # must not raise


def test_ensure_healthy_is_a_noop_when_proc_alive_and_healthy(monkeypatch):
    spawn_calls = []
    monkeypatch.setattr(vllm_engine, "_PROC", _FakeProc(pid=1, fail_first_wait=False))
    monkeypatch.setattr(vllm_engine, "_SERVED_BASE", "BASE")
    monkeypatch.setattr(vllm_engine, "is_healthy", lambda: True)
    monkeypatch.setattr(vllm_engine, "spawn", lambda base: spawn_calls.append(base))
    monkeypatch.setattr(vllm_engine, "kill", lambda: (_ for _ in ()).throw(AssertionError("kill should not be called")))

    vllm_engine.ensure_healthy()

    assert spawn_calls == []


def test_ensure_healthy_spawns_when_proc_is_none(monkeypatch):
    spawn_calls = []
    monkeypatch.setattr(vllm_engine, "_PROC", None)
    monkeypatch.setattr(vllm_engine, "_SERVED_BASE", "BASE")
    monkeypatch.setattr(vllm_engine, "spawn", lambda base: spawn_calls.append(base))

    vllm_engine.ensure_healthy()

    assert spawn_calls == ["BASE"]


def test_ensure_healthy_kills_then_spawns_on_live_parent_dead_engine(monkeypatch):
    """The exact incident: `vllm serve` parent alive, EngineCore dead."""
    order = []
    monkeypatch.setattr(vllm_engine, "_PROC", _FakeProc(pid=1, fail_first_wait=False))
    monkeypatch.setattr(vllm_engine, "_SERVED_BASE", "BASE")
    monkeypatch.setattr(vllm_engine, "is_healthy", lambda: False)
    monkeypatch.setattr(vllm_engine, "kill", lambda: order.append("kill"))
    monkeypatch.setattr(vllm_engine, "spawn", lambda base: order.append(("spawn", base)))

    vllm_engine.ensure_healthy()

    assert order == ["kill", ("spawn", "BASE")]


def test_ensure_healthy_is_noop_without_a_known_base_model(monkeypatch):
    spawn_calls = []
    monkeypatch.setattr(vllm_engine, "_PROC", None)
    monkeypatch.setattr(vllm_engine, "_SERVED_BASE", None)
    monkeypatch.setattr(vllm_engine, "spawn", lambda base: spawn_calls.append(base))

    vllm_engine.ensure_healthy()  # must not raise

    assert spawn_calls == []


def test_spawn_kills_then_respawns_a_live_but_unhealthy_proc(monkeypatch):
    order = []
    monkeypatch.setattr(vllm_engine, "_PROC", _FakeProc(pid=1, fail_first_wait=False))
    monkeypatch.setattr(vllm_engine, "is_healthy", lambda: False)
    monkeypatch.setattr(vllm_engine, "kill", lambda: order.append("kill"))
    monkeypatch.setattr(vllm_engine, "_reap_stray_engine", lambda: order.append("reap"))
    monkeypatch.setattr(vllm_engine, "_reload_loras", lambda: None)

    def _fake_popen(argv, env=None, start_new_session=None):
        order.append("popen")
        return _FakeProc(pid=2, fail_first_wait=False)

    monkeypatch.setattr(vllm_engine.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(vllm_engine, "_wait_healthy", lambda: order.append("wait_healthy"))

    vllm_engine.spawn("BASE")

    assert order == ["kill", "reap", "popen", "wait_healthy"]


def test_generate_text_returns_text_on_success_without_recovery(monkeypatch):
    posts = []

    def _fake_post(url, json=None, timeout=None):
        posts.append(json)
        return _FakeResp(200, {"choices": [{"text": "hello"}]})

    monkeypatch.setattr(vllm_engine.httpx, "post", _fake_post)
    monkeypatch.setattr(
        vllm_engine, "ensure_healthy", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called"))
    )

    result = vllm_engine.generate_text("PROMPT", 10)

    assert result == "hello"
    assert len(posts) == 1


def test_generate_text_recovers_once_on_transport_error_then_succeeds(monkeypatch):
    calls = {"post": 0, "ensure_healthy": 0}

    def _fake_post(url, json=None, timeout=None):
        calls["post"] += 1
        if calls["post"] == 1:
            raise httpx.ConnectError("refused")
        return _FakeResp(200, {"choices": [{"text": "recovered"}]})

    def _fake_ensure_healthy(*a, **k):
        calls["ensure_healthy"] += 1

    monkeypatch.setattr(vllm_engine.httpx, "post", _fake_post)
    monkeypatch.setattr(vllm_engine, "ensure_healthy", _fake_ensure_healthy)

    result = vllm_engine.generate_text("PROMPT", 10)

    assert result == "recovered"
    assert calls["post"] == 2
    assert calls["ensure_healthy"] == 1


def test_generate_text_raises_typed_error_after_bounded_retry_exhausted(monkeypatch):
    calls = {"post": 0, "ensure_healthy": 0}

    def _fake_post(url, json=None, timeout=None):
        calls["post"] += 1
        raise httpx.ConnectError("refused")

    def _fake_ensure_healthy(*a, **k):
        calls["ensure_healthy"] += 1

    monkeypatch.setattr(vllm_engine.httpx, "post", _fake_post)
    monkeypatch.setattr(vllm_engine, "ensure_healthy", _fake_ensure_healthy)

    import pytest

    with pytest.raises(vllm_engine.VllmSidecarUnavailable):
        vllm_engine.generate_text("PROMPT", 10)

    assert calls["post"] == 2  # bounded: exactly one respawn + one retry
    assert calls["ensure_healthy"] == 1


def test_load_lora_never_raises_on_a_500(monkeypatch):
    monkeypatch.setattr(vllm_engine.httpx, "post", lambda *a, **k: _FakeResp(500))

    vllm_engine.load_lora("dev", "/path/to/adapter")  # must not raise


# --- _LORAS registry + _reload_loras after respawn (quick 260723-hw0) -----


def test_load_lora_records_into_registry(monkeypatch):
    monkeypatch.setattr(vllm_engine, "_LORAS", {})
    monkeypatch.setattr(vllm_engine.httpx, "post", lambda *a, **k: _FakeResp(200))

    vllm_engine.load_lora("dev", "/p")

    assert vllm_engine._LORAS == {"dev": "/p"}


def test_unload_lora_removes_from_registry(monkeypatch):
    monkeypatch.setattr(vllm_engine, "_LORAS", {"dev": "/p"})
    monkeypatch.setattr(vllm_engine.httpx, "post", lambda *a, **k: _FakeResp(200))

    vllm_engine.unload_lora("dev")

    assert "dev" not in vllm_engine._LORAS


def test_spawn_reloads_all_recorded_loras_after_healthy(monkeypatch):
    monkeypatch.setattr(
        vllm_engine, "_LORAS", {"dev-a": "/path/a", "dev-b": "/path/b"}
    )
    monkeypatch.setattr(vllm_engine, "_PROC", None)
    # raising=False: _reap_stray_engine lands in Task 2 of this plan; this
    # keeps the test valid both before and after that helper exists.
    monkeypatch.setattr(vllm_engine, "_reap_stray_engine", lambda: None, raising=False)
    monkeypatch.setattr(vllm_engine, "_wait_healthy", lambda: None)

    def _fake_popen(argv, env=None, start_new_session=None):
        return _FakeProc(pid=99, fail_first_wait=False)

    monkeypatch.setattr(vllm_engine.subprocess, "Popen", _fake_popen)

    posts = []

    def _fake_post(url, json=None, timeout=None):
        posts.append((url, json))
        return _FakeResp(200)

    monkeypatch.setattr(vllm_engine.httpx, "post", _fake_post)

    vllm_engine.spawn("BASE")

    reload_urls = [
        (url, payload)
        for url, payload in posts
        if url.endswith("/v1/load_lora_adapter")
    ]
    assert {"lora_name": "dev-a", "lora_path": "/path/a"} in [
        p for _, p in reload_urls
    ]
    assert {"lora_name": "dev-b", "lora_path": "/path/b"} in [
        p for _, p in reload_urls
    ]
    assert len(reload_urls) == 2


# --- _reap_stray_engine + spawn() reap-before-popen (quick 260723-hw0) ----


def test_reap_stray_engine_never_raises_on_subprocess_failure(monkeypatch):
    def _raise(*a, **k):
        raise OSError("pkill not found")

    monkeypatch.setattr(vllm_engine.subprocess, "run", _raise)

    vllm_engine._reap_stray_engine()  # must not raise


def test_spawn_calls_reap_stray_engine_before_popen(monkeypatch):
    order = []
    monkeypatch.setattr(vllm_engine, "_PROC", None)
    monkeypatch.setattr(vllm_engine, "_reap_stray_engine", lambda: order.append("reap"))
    monkeypatch.setattr(vllm_engine, "_reload_loras", lambda: order.append("reload_loras"))
    monkeypatch.setattr(vllm_engine, "_wait_healthy", lambda: order.append("wait_healthy"))

    def _fake_popen(argv, env=None, start_new_session=None):
        order.append("popen")
        return _FakeProc(pid=3, fail_first_wait=False)

    monkeypatch.setattr(vllm_engine.subprocess, "Popen", _fake_popen)

    vllm_engine.spawn("BASE")

    assert order.index("reap") < order.index("popen")
