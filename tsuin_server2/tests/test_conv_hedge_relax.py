"""Tests for the mature-corpus conversational hedge bypass (quick 261021-din).

GPU-free: imports no torch/transformers, never imports main.py. Async cases
use asyncio.run (no pytest-asyncio). harness._small_talk_answer is replaced
with a SPY so each case can assert whether the ungrounded generator ran.
"""

from __future__ import annotations

import asyncio

import pytest

from twin import harness

REPLY = "ADAPTER-VOICE-[#0001]"
AGENT_ANSWER = "GROUNDED-ANSWER-[#0002]"
SYMBOL_Q = "Why did you change RegionOverlay.java?"
PLAIN_Q = "what makes a year feel like a success"
UNKNOWN = harness.confidence.BADGES["unknown"]
CONV_ONLY = "CONV-DISPATCH-[#0003]"


class _FakeStore:
    def __init__(self, feedbacks=100, config=None):
        self._feedbacks = feedbacks
        self._config = config or {}

    def counts(self, dev_id):
        return {"commits": 0, "feedbacks": self._feedbacks, "skills": 0}

    def get_config(self, dev_id):
        return dict(self._config)


class _FakeAgent:
    async def invoke_async(self, prompt):
        return AGENT_ANSWER


class _Spy:
    def __init__(self, reply=REPLY, raises=False):
        self.calls = 0
        self._reply = reply
        self._raises = raises

    async def __call__(self, dev_id, question):
        self.calls += 1
        if self._raises:
            raise RuntimeError("generation boom")
        return self._reply


def _hedge_tuple():
    return (harness._display_name("demo-dev") and
            f"I don't have enough from {harness._display_name('demo-dev')} on this yet.",
            UNKNOWN[0], UNKNOWN[1], [])


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    before = dict(harness._TEST_MODE)
    monkeypatch.setenv("TWIN_FOOTPRINT", "0")
    monkeypatch.delenv("TWIN_FASTWEIGHTS_ENABLED", raising=False)
    monkeypatch.delenv("TWIN_CONV_UNGROUNDED_ANSWER", raising=False)
    monkeypatch.delenv("TWIN_CONV_HEDGE_FLOOR", raising=False)
    monkeypatch.setattr(harness, "is_training", lambda: False)
    monkeypatch.setattr(harness, "busy_reason", lambda: None)
    harness._TEST_MODE["on"] = False
    try:
        yield
    finally:
        harness._TEST_MODE["on"] = before["on"]
        harness._TEST_MODE["msg"] = before["msg"]


def _setup(monkeypatch, *, store=None, spy=None, badge=UNKNOWN, hits=None, index=None):
    store = store or _FakeStore()
    spy = spy or _Spy()
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: list(hits or []))
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: badge)
    monkeypatch.setattr(harness.grounding_gate, "corpus_symbol_index", lambda dev_id, s: index)
    monkeypatch.setattr(harness, "_small_talk_answer", spy)
    # Under the post-261022-h6o default (socratic effective-ON) the mature-corpus
    # bypass awaits harness._conversational_answer; binding the one spy to both
    # coroutines keeps the suite's intent (did the ungrounded generator run?)
    # correct regardless of which coroutine the dispatch selects.
    monkeypatch.setattr(harness, "_conversational_answer", spy)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(harness, "build_agent", lambda dev_id, server, **kw: _FakeAgent())
    return store, spy


def _ask(question=PLAIN_Q, **kw):
    return asyncio.run(harness.handle_question("demo-dev", question, **kw))


def _stub_no_hedge(monkeypatch):
    monkeypatch.setattr(harness.grounding_gate, "should_hedge", lambda *a, **k: (False, []))


# --- positive: bypass fires -------------------------------------------------


def test_bypass_fires_for_mature_conversational(monkeypatch):
    _, spy = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    result = _ask()
    assert result == (REPLY, "", "", [])
    assert spy.calls >= 1
    assert (result[1], result[2]) != UNKNOWN
    assert result[0] != _hedge_tuple()[0]


def test_plain_prose_with_real_backstop_still_generates(monkeypatch):
    _, spy = _setup(monkeypatch, index=None)  # should_hedge left REAL
    result = _ask(PLAIN_Q)
    assert result == (REPLY, "", "", [])
    assert spy.calls >= 1
    assert (result[1], result[2]) != UNKNOWN


# --- backstop negative controls ---------------------------------------------


def test_symbol_named_question_still_hedges_stubbed_backstop(monkeypatch):
    _, spy = _setup(monkeypatch)
    monkeypatch.setattr(harness.grounding_gate, "should_hedge",
                        lambda *a, **k: (True, ["<ABSENT-SYM-[#0001]>"]))
    assert _ask(SYMBOL_Q) == _hedge_tuple()
    assert spy.calls == 0


def test_symbol_named_question_real_should_hedge_index_none(monkeypatch):
    # REAL should_hedge, corpus_symbol_index -> None (fake store has no
    # list_codeweights_chunks): the weaker fallback hedges a named symbol
    # that appears in no evidence.
    _, spy = _setup(monkeypatch, index=None)
    assert _ask(SYMBOL_Q) == _hedge_tuple()
    assert spy.calls == 0


def test_backstop_raising_hedges_never_allows(monkeypatch):
    _, spy = _setup(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("backstop boom")

    monkeypatch.setattr(harness.grounding_gate, "should_hedge", _boom)
    assert _ask() == _hedge_tuple()
    assert spy.calls == 0


# --- negative gates ----------------------------------------------------------


def test_immature_corpus_hedges(monkeypatch):
    _, spy = _setup(monkeypatch, store=_FakeStore(feedbacks=99))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert spy.calls == 0


def test_floor_env_raises_bar(monkeypatch):
    _, spy = _setup(monkeypatch, store=_FakeStore(feedbacks=100))
    _stub_no_hedge(monkeypatch)
    monkeypatch.setenv("TWIN_CONV_HEDGE_FLOOR", "101")
    assert _ask() == _hedge_tuple()
    assert spy.calls == 0


def test_coding_mode_hedges(monkeypatch):
    _, spy = _setup(monkeypatch, store=_FakeStore(config={"answerMode": "coding"}))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert spy.calls == 0


@pytest.mark.parametrize("token", ["off", "0", "FALSE", " disabled "])
def test_flag_off_hedges(monkeypatch, token):
    _, spy = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    monkeypatch.setenv("TWIN_CONV_UNGROUNDED_ANSWER", token)
    assert _ask() == _hedge_tuple()
    assert spy.calls == 0


def test_grounded_path_unchanged(monkeypatch):
    hits = [{"source_id": "profile.md", "snippet": "some grounding"}]
    badge = ("🟢", "Confident")
    _, spy = _setup(monkeypatch, badge=badge, hits=hits)
    monkeypatch.setenv("TWIN_CODE_GROUNDING_GATE", "0")
    # conversational mode skips retrieval, so inject the grounding.
    result = _ask(injected_hits=hits)
    assert result[0] == AGENT_ANSWER
    assert (result[1], result[2]) == badge
    assert spy.calls == 0


def test_hedge_false_does_not_hedge_nor_bypass(monkeypatch):
    _, spy = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    result = _ask(hedge=False)
    assert result[0] == AGENT_ANSWER
    assert (result[1], result[2]) == UNKNOWN
    assert spy.calls == 0


# --- generation failure falls back to the honest hedge ---------------------


def test_generation_empty_hedges(monkeypatch):
    _, spy = _setup(monkeypatch, spy=_Spy(reply=""))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert spy.calls >= 1


def test_generation_raises_hedges(monkeypatch):
    _, spy = _setup(monkeypatch, spy=_Spy(raises=True))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert spy.calls >= 1


# --- quick 261021-ez6: bare CamelCase generates; code-shaped refs still hedge --

LINKEDIN_Q = "What makes something worth writing my own LinkedIn post about?"
ZETA_Q = "Why did you change ZetaQuuxRunner?"
TLD_Q = "Is ZetaQuux.com worth it?"


def _stub_hedge(monkeypatch, syms):
    monkeypatch.setattr(harness.grounding_gate, "should_hedge", lambda *a, **k: (True, list(syms)))


def _assert_generated(result, spy):
    assert result == (REPLY, "", "", [])
    assert spy.calls >= 1
    assert (result[1], result[2]) != UNKNOWN
    assert result[0] != _hedge_tuple()[0]


# PREDICATE-LOGIC unit test (stubbed should_hedge): proves the downgrade fires
# and logs dev_id + symbols (mechanism-ran). Not a real-extractor claim.
def test_ez6_stub_linkedin_downgrades_and_logs(monkeypatch, capsys):
    _, spy = _setup(monkeypatch)
    _stub_hedge(monkeypatch, ["LinkedIn"])
    result = _ask(LINKEDIN_Q)
    _assert_generated(result, spy)
    out = capsys.readouterr().out
    assert "downgrading bare-CamelCase" in out
    assert "demo-dev" in out and "LinkedIn" in out


# END-TO-END with the REAL should_hedge (corpus_symbol_index stubbed to None).
def test_ez6_real_linkedin_generates(monkeypatch):
    _, spy = _setup(monkeypatch, index=None)
    _assert_generated(_ask(LINKEDIN_Q), spy)


# DOCUMENTED OWNER-ACCEPTED RESIDUAL (owner sign-off 2026-10-21): a bare ABSENT
# code identifier is intentionally answered ungrounded in conversational mode.
# NOT a bug -- do not "fix" with a proper-noun allowlist. Coding mode still
# grounds via the untouched code-grounding gate.
def test_ez6_real_bare_code_identifier_generates_owner_residual(monkeypatch, capsys):
    _, spy = _setup(monkeypatch, index=None)
    _assert_generated(_ask(ZETA_Q), spy)
    out = capsys.readouterr().out
    assert "downgrading bare-CamelCase" in out and "ZetaQuuxRunner" in out


# REAL-path TLD-branch proof: ZetaQuux is flagged, disjunct (ii) finds ".com",
# "com" is a TLD -> excluded -> not code-like -> downgrade -> generate.
def test_ez6_real_domain_tld_generates(monkeypatch):
    _, spy = _setup(monkeypatch, index=None)
    _assert_generated(_ask(TLD_Q), spy)


# The genuinely-verified real-path hedge: stem "RegionOverlay" is flagged and
# ".java" is a code extension (not a TLD), so the backstop's hedge stands.
def test_ez6_real_code_extension_file_still_hedges(monkeypatch):
    _, spy = _setup(monkeypatch, index=None)
    assert _ask("Why did you change RegionOverlay.java?") == _hedge_tuple()
    assert spy.calls == 0


# PREDICATE-LOGIC unit tests: these symbols ("foo.bar", "pkg", "ns::Sym") are
# hypothetical -- the real extract_code_symbols never emits them (it flags only
# CamelCase transitions and code-extension filename stems). They exercise the
# predicate's code-like branches, NOT real-extractor behavior.
@pytest.mark.parametrize(
    "syms,question",
    [
        (["foo.bar"], "Why did you change foo.bar?"),
        (["RegionOverlay.java"], "Why did you change RegionOverlay.java?"),
        (["pkg"], "Why did you change pkg/mod?"),
        (["ns::Sym"], "Why did you change ns::Sym?"),
        (["Mod"], "Why did you change Mod:sym?"),
    ],
)
def test_ez6_predicate_logic_code_shaped_still_hedges(monkeypatch, syms, question):
    _, spy = _setup(monkeypatch)
    _stub_hedge(monkeypatch, syms)
    assert _ask(question) == _hedge_tuple()
    assert spy.calls == 0


# PREDICATE-LOGIC unit test (stubbed): domain-TLD branch.
def test_ez6_predicate_logic_tld_stub_generates(monkeypatch):
    _, spy = _setup(monkeypatch)
    _stub_hedge(monkeypatch, ["GitHub"])
    _assert_generated(_ask("Is GitHub.com worth it?"), spy)


def test_ez6_exception_path_never_downgraded(monkeypatch):
    _, spy = _setup(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("backstop boom")

    monkeypatch.setattr(harness.grounding_gate, "should_hedge", _boom)
    assert _ask(LINKEDIN_Q) == _hedge_tuple()
    assert spy.calls == 0


def test_ez6_coding_mode_unaffected(monkeypatch):
    _, spy = _setup(monkeypatch, store=_FakeStore(config={"answerMode": "coding"}))
    _stub_hedge(monkeypatch, ["LinkedIn"])
    assert _ask(LINKEDIN_Q) == _hedge_tuple()
    assert spy.calls == 0


# Socratic-default-ON dispatch guard: the generic dual-bind in _setup cannot
# catch a silent regression back to _small_talk_answer, so use two SEPARATE spies.
def test_default_on_dispatches_conversational(monkeypatch):
    _setup(monkeypatch)
    conv_spy = _Spy(reply=CONV_ONLY)
    st_spy = _Spy()
    monkeypatch.setattr(harness, "_conversational_answer", conv_spy)
    monkeypatch.setattr(harness, "_small_talk_answer", st_spy)
    monkeypatch.delenv("TWIN_CONV_SOCRATIC", raising=False)  # pin real default (unset)
    _stub_no_hedge(monkeypatch)
    result = _ask()
    assert result == (CONV_ONLY, "", "", [])
    assert conv_spy.calls >= 1
    assert st_spy.calls == 0
