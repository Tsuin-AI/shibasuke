"""Tests for cloud_memory.py -- the optional, pluggable cloud-memory
provider seam (quick task 260725-hv7).

GPU-free, NO real network: httpx.post is monkeypatched with a capturing
fake per test. Mirrors tests/test_vllm_engine.py's
`monkeypatch.setattr(module.httpx, "post", fake)` convention.

Also covers the wiring assertions for Tasks 2 (main.py POST /complete) and
3 (routers/feedback.py submit_feedback) as source-text (no-import) checks,
following tests/test_complete_alias.py's handler-structure convention --
importing main.py is not GPU-free (it loads torch/transformers at module
scope).
"""

from __future__ import annotations

from pathlib import Path

import cloud_memory
import diff_store


def setup_function(_fn):
    # Every test starts from a clean cached-provider slate.
    cloud_memory._reset_provider_cache()


def teardown_function(_fn):
    cloud_memory._reset_provider_cache()


# --- get_memory_provider() factory selection -------------------------------


# NOTE (quick task 260725-l62): these factory-selection tests target the
# BASE-provider selection logic (NoOp vs Xtrace), which is orthogonal to
# the CompositeMemory diff-store wrapping added in this task. They disable
# TWIN_DIFF_STORE explicitly so get_memory_provider() returns the base
# provider directly (unwrapped) and the isinstance/attribute assertions
# below keep testing what they always tested. CompositeMemory's own
# wrapping behavior is covered separately below.


def test_factory_returns_noop_when_key_unset(monkeypatch):
    monkeypatch.delenv("XTRACE_API_KEY", raising=False)
    monkeypatch.delenv("TWIN_CLOUD_MEMORY", raising=False)
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.NoOpMemory)


def test_factory_returns_noop_when_key_empty_string(monkeypatch):
    monkeypatch.setenv("XTRACE_API_KEY", "")
    monkeypatch.delenv("TWIN_CLOUD_MEMORY", raising=False)
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.NoOpMemory)


def test_factory_returns_noop_when_twin_cloud_memory_falsey(monkeypatch):
    monkeypatch.setenv("XTRACE_API_KEY", "xtk_realkey")
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")
    for falsey in ("0", "false", "off", "no", "FALSE", "Off"):
        cloud_memory._reset_provider_cache()
        monkeypatch.setenv("TWIN_CLOUD_MEMORY", falsey)
        provider = cloud_memory.get_memory_provider()
        assert isinstance(provider, cloud_memory.NoOpMemory), f"failed for {falsey!r}"


def test_factory_returns_xtrace_when_key_set_and_flag_unset(monkeypatch):
    monkeypatch.setenv("XTRACE_API_KEY", "xtk_realkey")
    monkeypatch.delenv("TWIN_CLOUD_MEMORY", raising=False)
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.XtraceMemory)


def test_factory_returns_xtrace_when_key_set_and_flag_truthy(monkeypatch):
    monkeypatch.setenv("XTRACE_API_KEY", "xtk_realkey")
    monkeypatch.setenv("TWIN_CLOUD_MEMORY", "1")
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.XtraceMemory)


def test_factory_caches_provider_until_reset(monkeypatch):
    monkeypatch.delenv("XTRACE_API_KEY", raising=False)
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    first = cloud_memory.get_memory_provider()
    monkeypatch.setenv("XTRACE_API_KEY", "xtk_realkey")
    second = cloud_memory.get_memory_provider()

    assert first is second  # still cached, env change not yet picked up

    cloud_memory._reset_provider_cache()
    third = cloud_memory.get_memory_provider()
    assert isinstance(third, cloud_memory.XtraceMemory)


def test_factory_honors_base_url_and_recall_mode_env(monkeypatch):
    monkeypatch.setenv("XTRACE_API_KEY", "xtk_realkey")
    monkeypatch.setenv("XTRACE_BASE_URL", "https://custom.example.com/")
    monkeypatch.setenv("XTRACE_RECALL_MODE", "retrieve")
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.XtraceMemory)
    assert provider._base_url == "https://custom.example.com"
    assert provider._recall_mode == "retrieve"


# --- CompositeMemory + get_memory_provider() diff-store composition --------
# (quick task 260725-l62)


class _StubInnerProvider(cloud_memory.MemoryProvider):
    """Capturing stub inner provider for CompositeMemory unit tests."""

    def __init__(self, recall_text: str = ""):
        self._recall_text = recall_text
        self.recall_calls: list[dict] = []
        self.ingest_calls: list[dict] = []

    def recall(self, query, *, user_id=None, mode=None, include=None, group_ids=None):
        self.recall_calls.append(
            {"query": query, "user_id": user_id, "mode": mode, "include": include, "group_ids": group_ids}
        )
        return self._recall_text

    def ingest(self, messages, *, user_id, conv_id, outcome=None, agent_id=None, app_id=None, agentic=False):
        self.ingest_calls.append(
            {
                "messages": messages,
                "user_id": user_id,
                "conv_id": conv_id,
                "outcome": outcome,
                "agent_id": agent_id,
                "app_id": app_id,
                "agentic": agentic,
            }
        )
        return None


class _StubInnerProviderWithConvIds(cloud_memory.MemoryProvider):
    """Stub inner provider that OVERRIDES recall_with_conv_ids to supply
    structured conv_ids (quick task 260725-ltp) -- unlike _StubInnerProvider
    above, which only inherits the default (recall_text, []) wrapper and so
    exercises CompositeMemory's sha-scrape FALLBACK path."""

    def __init__(self, recall_text: str, conv_ids: list[str]):
        self._recall_text = recall_text
        self._conv_ids = conv_ids

    def recall(self, query, *, user_id=None, mode=None, include=None, group_ids=None):
        return self._recall_text

    def recall_with_conv_ids(self, query, *, user_id=None, mode=None, include=None, group_ids=None):
        return self._recall_text, self._conv_ids

    def ingest(self, messages, *, user_id, conv_id, outcome=None, agent_id=None, app_id=None, agentic=False):
        return None


def test_composite_recall_appends_pointer_only_for_matching_diff(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put(
        diff_store.commit_key("abc1234def0"),
        {
            "key": "commit-abc1234def0",
            "sha": "abc1234def0",
            "files": ["a.py", "b.py"],
            "additions": 5,
            "deletions": 2,
            "diff": "VERBATIM DIFF BODY SHOULD NEVER APPEAR IN RECALL",
        },
    )
    inner = _StubInnerProvider(recall_text="Commit abc1234def0 fixed the bug in repo x.")
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("what happened", user_id="demo-dev")

    assert "VERBATIM DIFF BODY" not in result
    assert "abc1234" in result
    assert "2 file(s)" in result
    assert "+5/-2" in result
    assert "GET /twin/diff/commit-abc1234def0" in result


def test_composite_recall_no_stored_diff_returns_inner_text_unchanged(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    inner_text = "Commit deadbeef1 was discussed but no diff is stored for it."
    inner = _StubInnerProvider(recall_text=inner_text)
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("query")

    assert result == inner_text


def test_composite_recall_empty_inner_text_returns_empty(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    inner = _StubInnerProvider(recall_text="")
    composite = cloud_memory.CompositeMemory(inner, store)

    assert composite.recall("query") == ""


def test_composite_ingest_delegates_verbatim_to_inner(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    inner = _StubInnerProvider()
    composite = cloud_memory.CompositeMemory(inner, store)

    messages = [{"role": "user", "content": "hi"}]
    result = composite.ingest(messages, user_id="demo-dev", conv_id="commit-abc1234", outcome="resolved")

    assert result is None
    assert len(inner.ingest_calls) == 1
    assert inner.ingest_calls[0]["messages"] == messages
    assert inner.ingest_calls[0]["user_id"] == "demo-dev"
    assert inner.ingest_calls[0]["conv_id"] == "commit-abc1234"
    assert inner.ingest_calls[0]["outcome"] == "resolved"


def test_composite_sha_conv_id_join_parses_and_resolves(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    store.put(
        diff_store.commit_key("abc1234"),
        {"key": "commit-abc1234", "sha": "abc1234", "files": [], "additions": 0, "deletions": 0, "diff": "d"},
    )
    inner = _StubInnerProvider(recall_text="Commit abc1234 in repo demo-repo was about the fix.")
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("query")

    assert "commit-abc1234" in result or "abc1234" in result


def test_composite_recall_joins_on_structured_conv_id_even_without_sha_in_text(tmp_path):
    """Regression test (quick task 260725-ltp): the "context" field
    promotion means recall() now returns clean composed text that may
    contain NO sha token at all -- the diff pointer must still appear when
    the inner provider supplies a matching STRUCTURED conv_id, proving the
    join no longer depends on scraping shas out of the recall text."""
    store = diff_store.DiffStore(str(tmp_path))
    store.put(
        diff_store.commit_key("abc1234def0"),
        {
            "key": "commit-abc1234def0",
            "sha": "abc1234def0",
            "files": ["a.py"],
            "additions": 3,
            "deletions": 1,
            "diff": "VERBATIM DIFF BODY SHOULD NEVER APPEAR IN RECALL",
        },
    )
    inner = _StubInnerProviderWithConvIds(
        recall_text="clean context, no sha here",
        conv_ids=["commit-abc1234def0"],
    )
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("what happened", user_id="demo-dev")

    assert "GET /twin/diff/commit-abc1234def0" in result
    assert "VERBATIM DIFF BODY" not in result


def test_composite_recall_sha_scrape_fallback_when_conv_ids_empty(tmp_path):
    """The original parse_commit_shas(text) scrape path must still work as
    a fallback when the inner provider supplies no structured conv_ids
    (the default MemoryProvider.recall_with_conv_ids wrapper, which is what
    _StubInnerProvider -- and any provider that predates this change --
    exercises)."""
    store = diff_store.DiffStore(str(tmp_path))
    store.put(
        diff_store.commit_key("deadbeef1"),
        {
            "key": "commit-deadbeef1",
            "sha": "deadbeef1",
            "files": ["x.py"],
            "additions": 1,
            "deletions": 0,
            "diff": "d",
        },
    )
    inner = _StubInnerProvider(recall_text="Commit deadbeef1 fixed the bug.")
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("query")

    assert "GET /twin/diff/commit-deadbeef1" in result


def test_composite_recall_caps_pointer_count(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))
    shas = [f"{i:07x}aaaa" for i in range(1, 8)]  # 7 distinct all-hex commits
    text_parts = []
    for sha in shas:
        store.put(
            diff_store.commit_key(sha),
            {"key": f"commit-{sha}", "sha": sha, "files": [], "additions": 1, "deletions": 0, "diff": "d"},
        )
        text_parts.append(f"Commit {sha} touched something.")
    inner = _StubInnerProvider(recall_text=" ".join(text_parts))
    composite = cloud_memory.CompositeMemory(inner, store)

    result = composite.recall("query")

    assert result.count("GET /twin/diff/") <= cloud_memory._MAX_DIFF_POINTERS


def test_composite_recall_inner_raising_returns_empty_string(tmp_path):
    store = diff_store.DiffStore(str(tmp_path))

    class _RaisingInner(cloud_memory.MemoryProvider):
        def recall(self, *a, **k):
            raise RuntimeError("boom")

        def ingest(self, *a, **k):
            return None

    composite = cloud_memory.CompositeMemory(_RaisingInner(), store)
    assert composite.recall("q") == ""


def test_get_memory_provider_wraps_in_composite_when_diff_store_enabled(monkeypatch, tmp_path):
    monkeypatch.delenv("XTRACE_API_KEY", raising=False)
    monkeypatch.delenv("TWIN_CLOUD_MEMORY", raising=False)
    monkeypatch.delenv("TWIN_DIFF_STORE", raising=False)
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.CompositeMemory)


def test_get_memory_provider_bypasses_composite_when_diff_store_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("XTRACE_API_KEY", raising=False)
    monkeypatch.setenv("TWIN_DIFF_STORE", "0")
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))

    provider = cloud_memory.get_memory_provider()

    assert isinstance(provider, cloud_memory.NoOpMemory)
    assert not isinstance(provider, cloud_memory.CompositeMemory)


# --- NoOpMemory: no network, "" / None -------------------------------------


def test_noop_recall_returns_empty_string_no_network(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("NoOpMemory must never call httpx.post")

    monkeypatch.setattr(cloud_memory.httpx, "post", _boom)

    result = cloud_memory.NoOpMemory().recall("some query", user_id="demo-dev")
    assert result == ""


def test_noop_ingest_returns_none_no_network(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("NoOpMemory must never call httpx.post")

    monkeypatch.setattr(cloud_memory.httpx, "post", _boom)

    result = cloud_memory.NoOpMemory().ingest(
        [{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="c1"
    )
    assert result is None


# --- XtraceMemory.recall ----------------------------------------------------


class _FakeResp:
    def __init__(self, status_code: int, body: dict | None = None):
        self.status_code = status_code
        self._body = body if body is not None else {}

    def json(self):
        return self._body


def test_xtrace_recall_sends_header_url_and_body_keys(monkeypatch):
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _FakeResp(200, {"memory": "recalled text"})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_secretvalue", "https://api.example.com")
    result = provider.recall("what did I say", user_id="demo-dev", mode="compose")

    assert result == "recalled text"
    assert captured["url"] == "https://api.example.com/v1/memories/search"
    assert captured["headers"]["x-api-key"] == "xtk_secretvalue"
    assert captured["json"]["query"] == "what did I say"
    assert captured["json"]["user_id"] == "demo-dev"
    assert captured["json"]["mode"] == "compose"


def test_xtrace_recall_extracts_text_field_priority_order(monkeypatch):
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")

    monkeypatch.setattr(
        cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(200, {"result": "R", "answer": "A"})
    )
    assert provider.recall("q") == "R"

    monkeypatch.setattr(cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(200, {"answer": "A"}))
    assert provider.recall("q") == "A"


def test_xtrace_recall_compose_body_returns_clean_context_string(monkeypatch):
    """Quick task 260725-ltp: a compose-mode 2xx body carries the composed
    text under "context" -- recall() must return exactly that string, never
    a json.dumps of the whole body (the "data" key / JSON braces must not
    leak into the returned text)."""
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    composed = "## Memories\n### x\n- fact"
    monkeypatch.setattr(
        cloud_memory.httpx,
        "post",
        lambda *a, **k: _FakeResp(200, {"context": composed, "data": [{"id": 1}]}),
    )

    result = provider.recall("q")

    assert result == composed
    assert "data" not in result
    assert "id" not in result
    assert "{" not in result


def test_xtrace_recall_context_wins_over_memory_precedence(monkeypatch):
    """Quick task 260725-ltp: "context" is the highest-priority field --
    when both "context" and "memory" are present, "context" wins."""
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(
        cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(200, {"context": "C", "memory": "M"})
    )

    assert provider.recall("q") == "C"


def test_xtrace_recall_with_conv_ids_returns_text_and_deduped_ordered_conv_ids(monkeypatch):
    """Quick task 260725-ltp: recall_with_conv_ids() returns (recall_text,
    conv_ids) from a SINGLE search call, where conv_ids are the ordered,
    de-duplicated conv_id values carried on each hit in data["data"]."""
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    composed = "## Memories\n### x\n- fact"
    call_count = {"n": 0}

    def _fake_post(*a, **k):
        call_count["n"] += 1
        return _FakeResp(
            200,
            {
                "context": composed,
                "data": [
                    {"conv_id": "commit-abc1234", "text": "..."},
                    {"conv_id": "commit-abc1234"},
                    {"conv_id": "commit-def5678"},
                ],
            },
        )

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    text, conv_ids = provider.recall_with_conv_ids("q")

    assert text == composed
    assert conv_ids == ["commit-abc1234", "commit-def5678"]
    assert call_count["n"] == 1  # one search per call, not two


def test_xtrace_recall_falls_back_to_json_dumps_when_no_known_field(monkeypatch):
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(200, {"weird": "shape"}))

    result = provider.recall("q")

    assert "weird" in result
    assert "shape" in result


def test_xtrace_recall_returns_empty_string_on_non_2xx(monkeypatch):
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(500, {}))

    assert provider.recall("q") == ""


def test_xtrace_recall_returns_empty_string_when_post_raises(monkeypatch):
    def _raise(*_a, **_k):
        raise cloud_memory.httpx.ConnectError("refused")

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(cloud_memory.httpx, "post", _raise)

    assert provider.recall("q") == ""


# --- XtraceMemory.ingest ----------------------------------------------------


def test_xtrace_ingest_sends_header_url_and_body_keys(monkeypatch):
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_secretvalue", "https://api.example.com")
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    result = provider.ingest(messages, user_id="demo-dev", conv_id="conv-1", outcome="resolved")

    assert result is None
    assert captured["url"] == "https://api.example.com/v1/memories"
    assert captured["headers"]["x-api-key"] == "xtk_secretvalue"
    assert captured["json"]["messages"] == messages
    assert captured["json"]["user_id"] == "demo-dev"
    assert captured["json"]["conv_id"] == "conv-1"
    assert captured["json"]["outcome"] == "resolved"


def test_xtrace_ingest_omits_outcome_when_not_provided(monkeypatch):
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["json"] = json
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    provider.ingest([{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="conv-1")

    assert "outcome" not in captured["json"]
    assert captured["json"]["agentic"] is False


def test_xtrace_ingest_never_raises_and_returns_none_when_post_raises(monkeypatch):
    def _raise(*_a, **_k):
        raise cloud_memory.httpx.ConnectError("refused")

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(cloud_memory.httpx, "post", _raise)

    result = provider.ingest([{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="c1")

    assert result is None


def test_xtrace_ingest_returns_none_on_non_2xx(monkeypatch):
    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    monkeypatch.setattr(cloud_memory.httpx, "post", lambda *a, **k: _FakeResp(500, {}))

    result = provider.ingest([{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="c1")

    assert result is None


# --- key never leaks into logs ---------------------------------------------


def test_key_never_appears_in_captured_stdout_during_recall_and_ingest(monkeypatch, capsys):
    secret = "xtk_super_secret_value_12345"

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        return _FakeResp(200, {"memory": "text"})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory(secret, "https://api.example.com")
    provider.recall("q", user_id="demo-dev")
    provider.ingest([{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="c1")

    # Also exercise the failure paths, which are the likeliest place a
    # careless implementation would print exception args (which could
    # embed request context).
    def _raise(*_a, **_k):
        raise cloud_memory.httpx.ConnectError(f"refused talking to key={secret}")

    monkeypatch.setattr(cloud_memory.httpx, "post", _raise)
    provider.recall("q", user_id="demo-dev")
    provider.ingest([{"role": "user", "content": "hi"}], user_id="demo-dev", conv_id="c1")

    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err


# --- Task 2: POST /complete wiring (source-text, no import) ---------------


def _main_py_source() -> str:
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    return main_py.read_text()


def test_main_py_imports_get_memory_provider():
    s = _main_py_source()
    assert "from cloud_memory import get_memory_provider" in s


def test_complete_handler_calls_recall_before_and_ingest_after_complete_via_twin():
    s = _main_py_source()
    complete_idx = s.index('@app.post("/complete")')
    tail = s[complete_idx:]

    recall_idx = tail.index(".recall(")
    generate_idx = tail.index("complete_via_twin(")
    ingest_idx = tail.index(".ingest(")

    assert recall_idx < generate_idx < ingest_idx


def test_complete_handler_recall_uses_query_msg():
    s = _main_py_source()
    complete_idx = s.index('@app.post("/complete")')
    tail = s[complete_idx : complete_idx + 6000]
    recall_idx = tail.index(".recall(")
    recall_call = tail[recall_idx : recall_idx + 200]
    assert "query=msg" in recall_call




# --- Task 3: routers/feedback.py wiring (source-text, no import) ----------


def _feedback_py_source() -> str:
    feedback_py = Path(__file__).resolve().parent.parent / "routers" / "feedback.py"
    return feedback_py.read_text()


def test_feedback_py_imports_get_memory_provider():
    s = _feedback_py_source()
    assert "from cloud_memory import get_memory_provider" in s


def test_feedback_ingest_called_after_remove_pending_with_resolved_outcome():
    s = _feedback_py_source()
    remove_idx = s.index("store.remove_pending_hypothesis(")
    ingest_idx = s.index(".ingest(", remove_idx)
    ingest_call = s[ingest_idx : ingest_idx + 900]

    assert remove_idx < ingest_idx
    assert 'outcome="resolved"' in ingest_call
    assert "conv_id=conv_id" in ingest_call
    assert "user_id=payload.dev_id" in ingest_call


def test_feedback_conv_id_standardized_to_commit_key_join_form():
    """Quick task 260725-l62: conv_id must be commit_key(sha) (join key
    shared with the local DiffStore), falling back to hypothesis_id only
    when sha is empty."""
    s = _feedback_py_source()
    assert "from diff_store import commit_key" in s
    assert "conv_id = commit_key(sha) if sha else payload.hypothesis_id" in s


def test_submit_feedback_stub_provider_ingest_called_with_resolved_outcome(monkeypatch):
    """Behavior-level check with a capturing stub provider, monkeypatching
    the name imported into routers/feedback.py. Falls back to the
    source-text checks above if this import proves not GPU-free in some
    environment (kept as an additional, not sole, safety net here since
    feedback.py's own imports -- capture.chatml/storage.corpus_store -- are
    themselves GPU-free)."""
    import routers.feedback as feedback_router

    calls = []

    class _StubProvider:
        def recall(self, *a, **k):
            return ""

        def ingest(self, messages, *, user_id, conv_id, outcome=None, **kwargs):
            calls.append({"messages": messages, "user_id": user_id, "conv_id": conv_id, "outcome": outcome})

    monkeypatch.setattr(feedback_router, "get_memory_provider", lambda: _StubProvider())

    class _FakeStore:
        def get_pending_hypothesis(self, dev_id, hyp_id):
            return {
                "repo": "r",
                "sha": "abc1234",
                "diff_or_summary": "diff",
                "twin_think": "think",
                "twin_hypothesis": "hyp",
                "diff_depth": "truncated",
            }

        def append_training_row(self, dev_id, row):
            pass

        def remove_pending_hypothesis(self, dev_id, hyp_id):
            pass

        def append_profile_observation(self, dev_id, text):
            pass

    payload = feedback_router.FeedbackSubmission(
        dev_id="demo-dev", hypothesis_id="hyp-123", free_text="this is what I meant"
    )

    result = feedback_router.submit_feedback(payload, store=_FakeStore())

    assert result["status"] == "saved"
    assert len(calls) == 1
    assert calls[0]["user_id"] == "demo-dev"
    assert calls[0]["conv_id"] == "commit-abc1234"  # commit_key(sha), quick task 260725-l62
    assert calls[0]["outcome"] == "resolved"



# --- normalize_to_declarative (quick task 260725-jji) ----------------------


def test_normalize_from_to_narrative_a10g_to_t4():
    result = cloud_memory.normalize_to_declarative("we migrated the demo from A10G to a T4")
    assert "is now" in result
    assert "T4" in result
    assert "migrated" not in result


def test_normalize_off_to_narrative_preserves_reason():
    result = cloud_memory.normalize_to_declarative(
        "we moved production deploys off Friday to Tuesday to avoid weekend on-call risk"
    )
    assert "is now Tuesday" in result
    assert "avoid" in result


def test_normalize_bare_to_narrative_no_source():
    result = cloud_memory.normalize_to_declarative("we switched the demo box to a T4")
    assert result == "The demo box is now a T4."


def test_normalize_passive_was_to_form():
    result = cloud_memory.normalize_to_declarative("The default LR was changed to 1e-4")
    assert result == "The default LR is now 1e-4."


def test_normalize_already_declarative_unchanged():
    text = "The twin's default LR is 1e-4"
    assert cloud_memory.normalize_to_declarative(text) == text


def test_normalize_unmatched_narrative_unchanged():
    text = "The team reviewed the deployment schedule yesterday."
    assert cloud_memory.normalize_to_declarative(text) == text


# --- regression: purpose clauses must never be captured as the value ------
# (bug 260725-jji: a purpose-only "to <verb>" was grabbed as the new value,
#  dropping the real value and fabricating a false fact.)

def test_normalize_malformed_deploy_passes_through_not_fabricated():
    # The real value ("Tuesday") is in a clause the patterns cannot parse;
    # the ONLY "to" is a purpose clause. Must pass through UNCHANGED rather
    # than fabricate "production deploys is now avoid weekend on-call risk".
    text = ("We moved production deploys off Friday; deploys now happen every "
            "Tuesday morning to avoid weekend on-call risk.")
    result = cloud_memory.normalize_to_declarative(text)
    assert result == text
    assert "is now avoid" not in result.lower()


def test_normalize_purpose_infinitive_not_treated_as_value():
    # "to cut cost" is a purpose, not the new value; value must be "a T4".
    result = cloud_memory.normalize_to_declarative(
        "We migrated the live twin demo from an A10G to a T4 to cut cost."
    )
    assert result.startswith("The live twin demo is now a T4")
    assert "is now a T4 to cut" not in result  # purpose not fused into value
    assert "is now to cut" not in result.lower()


def test_normalize_because_reason_preserved_not_as_value():
    result = cloud_memory.normalize_to_declarative(
        "We migrated the API from v1 to v2 because v1 was deprecated."
    )
    assert result.startswith("The API is now v2")
    assert "is now because" not in result.lower()


def test_normalize_bare_to_purpose_only_passes_through():
    # Only "to" is a purpose infinitive -> no real value -> unchanged.
    text = "We moved the build to speed up CI."
    assert cloud_memory.normalize_to_declarative(text) == text


def test_normalize_never_raises_on_empty_and_oversized_input():
    assert isinstance(cloud_memory.normalize_to_declarative(""), str)
    assert isinstance(cloud_memory.normalize_to_declarative("x" * 5000), str)


def test_normalize_never_raises_on_non_str_input():
    assert cloud_memory.normalize_to_declarative(None) is None
    assert cloud_memory.normalize_to_declarative(123) == 123


def test_normalize_enabled_true_by_default(monkeypatch):
    monkeypatch.delenv("TWIN_CLOUD_MEMORY_NORMALIZE", raising=False)
    assert cloud_memory._normalize_enabled() is True


def test_normalize_enabled_false_for_falsey_values(monkeypatch):
    for falsey in ("0", "false", "off", "no", "", "FALSE", "Off"):
        monkeypatch.setenv("TWIN_CLOUD_MEMORY_NORMALIZE", falsey)
        assert cloud_memory._normalize_enabled() is False, f"failed for {falsey!r}"


def test_normalize_enabled_true_for_truthy_value(monkeypatch):
    monkeypatch.setenv("TWIN_CLOUD_MEMORY_NORMALIZE", "1")
    assert cloud_memory._normalize_enabled() is True


# --- XtraceMemory.ingest normalization wiring (quick task 260725-jji) ------


def test_ingest_normalizes_assistant_turn_only(monkeypatch):
    monkeypatch.delenv("TWIN_CLOUD_MEMORY_NORMALIZE", raising=False)
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["json"] = json
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    user_narrative = "we moved production deploys off Friday to Tuesday to avoid weekend on-call risk"
    assistant_narrative = "we migrated the demo from A10G to a T4"
    messages = [
        {"role": "user", "content": user_narrative},
        {"role": "assistant", "content": assistant_narrative},
    ]

    provider.ingest(messages, user_id="demo-dev", conv_id="conv-1")

    posted = captured["json"]["messages"]
    assert posted[0]["content"] == user_narrative  # user turn untouched
    assert posted[1]["content"] != assistant_narrative
    assert "is now" in posted[1]["content"]
    assert "T4" in posted[1]["content"]


def test_ingest_normalization_does_not_mutate_caller_list_or_dicts(monkeypatch):
    monkeypatch.delenv("TWIN_CLOUD_MEMORY_NORMALIZE", raising=False)

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    original_narrative = "we switched the demo box to a T4"
    messages = [{"role": "assistant", "content": original_narrative}]

    provider.ingest(messages, user_id="demo-dev", conv_id="conv-1")

    assert messages[0]["content"] == original_narrative


def test_ingest_flag_off_posts_byte_for_byte_original(monkeypatch):
    monkeypatch.setenv("TWIN_CLOUD_MEMORY_NORMALIZE", "0")
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["json"] = json
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    narrative = "we migrated the demo from A10G to a T4"
    messages = [{"role": "assistant", "content": narrative}]

    provider.ingest(messages, user_id="demo-dev", conv_id="conv-1")

    assert captured["json"]["messages"][0]["content"] == narrative
    assert captured["json"]["messages"] is messages


def test_ingest_non_string_assistant_content_passes_through(monkeypatch):
    monkeypatch.delenv("TWIN_CLOUD_MEMORY_NORMALIZE", raising=False)
    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        captured["json"] = json
        return _FakeResp(200, {})

    monkeypatch.setattr(cloud_memory.httpx, "post", _fake_post)

    provider = cloud_memory.XtraceMemory("xtk_x", "https://api.example.com")
    messages = [
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": ["not", "a", "string"]},
    ]

    provider.ingest(messages, user_id="demo-dev", conv_id="conv-1")

    posted = captured["json"]["messages"]
    assert posted[0]["content"] is None
    assert posted[1]["content"] == ["not", "a", "string"]


def test_submit_feedback_returns_saved_even_when_ingest_raises(monkeypatch):
    import routers.feedback as feedback_router

    class _RaisingProvider:
        def recall(self, *a, **k):
            return ""

        def ingest(self, *a, **k):
            raise RuntimeError("simulated ingest failure")

    monkeypatch.setattr(feedback_router, "get_memory_provider", lambda: _RaisingProvider())

    class _FakeStore:
        def get_pending_hypothesis(self, dev_id, hyp_id):
            return {
                "repo": "r",
                "sha": "abc1234",
                "diff_or_summary": "diff",
                "twin_think": "think",
                "twin_hypothesis": "hyp",
                "diff_depth": "truncated",
            }

        def append_training_row(self, dev_id, row):
            pass

        def remove_pending_hypothesis(self, dev_id, hyp_id):
            pass

        def append_profile_observation(self, dev_id, text):
            pass

    payload = feedback_router.FeedbackSubmission(
        dev_id="demo-dev", hypothesis_id="hyp-456", free_text="feedback text"
    )

    result = feedback_router.submit_feedback(payload, store=_FakeStore())

    assert result["status"] == "saved"


# --- Task 3: events.py commit-time diff write + main.py diff router --------
# (quick task 260725-l62, source-text checks -- no import, mirrors the
# convention above; importing events.py/main.py is not GPU-free)


def _events_py_source() -> str:
    events_py = Path(__file__).resolve().parent.parent / "routers" / "events.py"
    return events_py.read_text()


def test_events_py_imports_diff_store_helpers():
    s = _events_py_source()
    assert "from diff_store import commit_key, diff_line_counts, get_diff_store" in s


def test_events_py_persists_verbatim_diff_text_keyed_by_commit_key():
    s = _events_py_source()
    assert "get_diff_store()" in s
    assert 'store_diffs.put(' in s
    assert '"diff": diff_text,' in s  # VERBATIM diff_text, never diff_or_summary
    assert "commit_key(sha)" in s


def _main_py_source_for_diff_router() -> str:
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    return main_py.read_text()


def test_main_py_registers_diff_router():
    s = _main_py_source_for_diff_router()
    assert "from routers import diff as diff_router" in s
    assert "app.include_router(diff_router.router)" in s
