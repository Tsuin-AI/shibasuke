"""Tests for the mature-twin persona + Socratic answer path (quick 261022-h6o).

GPU-free: imports no torch/transformers, never imports main.py. Async cases
use asyncio.run (no pytest-asyncio). TWO distinct spies replace
harness._small_talk_answer (cold-start onboarding path) and
harness._conversational_answer (persona + Socratic path) so each case asserts
WHICH coroutine the din/ez6 conversational bypass awaited -- the mechanism, not
just the return value. The NL-switch cases use a recording store so the exact
`{"socraticMode": ...}` payload handed to set_config is asserted.

The din/ez6 suites (test_conv_hedge_relax.py / test_conv_hedge_config.py) encode
the OLD behavior, which is exactly `socratic OFF`; they are run under
TWIN_CONV_SOCRATIC=off and stay byte-identical.
"""

from __future__ import annotations

import asyncio

import pytest

from capture import config, small_talk
from twin import harness, schedule_intent

CONV_REPLY = "PERSONA-SOCRATIC-[#0001]"
SMALL_REPLY = "COLD-START-[#0002]"
AGENT_ANSWER = "GROUNDED-ANSWER-[#0003]"
PLAIN_Q = "what makes a year feel like a success"
UNKNOWN = harness.confidence.BADGES["unknown"]
OFF_TOKENS = ["off", "0", "false", "no", "disable", "disabled"]


class _FakeStore:
    def __init__(self, feedbacks=100, config=None):
        self._feedbacks = feedbacks
        self._config = dict(config or {})
        self.set_calls = []

    def counts(self, dev_id):
        return {"commits": 0, "feedbacks": self._feedbacks, "skills": 0}

    def get_config(self, dev_id):
        return dict(self._config)

    def set_config(self, dev_id, cfg):
        self.set_calls.append(dict(cfg))
        self._config.update(cfg)
        return dict(self._config)


class _FakeAgent:
    async def invoke_async(self, prompt):
        return AGENT_ANSWER


class _Spy:
    def __init__(self, reply, raises=False):
        self.calls = 0
        self._reply = reply
        self._raises = raises

    async def __call__(self, dev_id, question):
        self.calls += 1
        if self._raises:
            raise RuntimeError("generation boom")
        return self._reply


def _hedge_tuple():
    return (f"I don't have enough from {harness._display_name('demo-dev')} on this yet.",
            UNKNOWN[0], UNKNOWN[1], [])


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    before = dict(harness._TEST_MODE)
    monkeypatch.setenv("TWIN_FOOTPRINT", "0")
    monkeypatch.delenv("TWIN_FASTWEIGHTS_ENABLED", raising=False)
    monkeypatch.delenv("TWIN_CONV_SOCRATIC", raising=False)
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


def _setup(monkeypatch, *, store=None, conv=None, small=None):
    store = store or _FakeStore()
    conv = conv or _Spy(CONV_REPLY)
    small = small or _Spy(SMALL_REPLY)
    monkeypatch.setattr(harness, "get_store", lambda: store)
    monkeypatch.setattr(harness.retrieval, "retrieve", lambda dev_id, q, s: [])
    monkeypatch.setattr(harness.confidence, "confidence_badge", lambda counts, h: UNKNOWN)
    monkeypatch.setattr(harness.grounding_gate, "corpus_symbol_index", lambda dev_id, s: None)
    monkeypatch.setattr(harness, "_conversational_answer", conv)
    monkeypatch.setattr(harness, "_small_talk_answer", small)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(harness, "build_agent", lambda dev_id, server, **kw: _FakeAgent())
    return store, conv, small


def _stub_no_hedge(monkeypatch):
    monkeypatch.setattr(harness.grounding_gate, "should_hedge", lambda *a, **k: (False, []))


def _ask(question=PLAIN_Q, **kw):
    return asyncio.run(harness.handle_question("demo-dev", question, **kw))


# --- PROMPT-CONTENT ----------------------------------------------------------


def test_persona_prompt_is_socratic_and_not_cold_start():
    prompt = small_talk.conversational_persona_system_prompt("j2")
    lowered = prompt.lower()
    assert "objection" in lowered
    assert "disagree" in lowered
    assert "question" in lowered
    assert "learned nothing about their work" not in lowered
    assert "one or two" not in lowered
    assert "{name}" not in prompt
    assert config.get_dev_display_name("j2") in prompt


def test_cold_start_prompt_preserved():
    prompt = small_talk.small_talk_system_prompt("j2").lower()
    assert "learned nothing about their work" in prompt
    assert "one or two" in prompt


def test_persona_function_is_exported_and_distinct():
    assert "conversational_persona_system_prompt" in small_talk.__all__
    assert harness._conversational_answer is not harness._small_talk_answer


# --- CONFIG ------------------------------------------------------------------


def test_socratic_default_enabled_when_unset():
    assert config.get_conv_socratic_enabled() is True


@pytest.mark.parametrize("token", OFF_TOKENS + ["OFF", " Disabled ", "False"])
def test_socratic_off_tokens(monkeypatch, token):
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", token)
    assert config.get_conv_socratic_enabled() is False


@pytest.mark.parametrize("token", ["on", "1", "true", "yes", "of", "garbage", ""])
def test_socratic_other_tokens_stay_enabled(monkeypatch, token):
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", token)
    assert config.get_conv_socratic_enabled() is True


def test_resolve_falls_back_to_env_default(monkeypatch):
    assert config.resolve_socratic_enabled({}) is True
    assert config.resolve_socratic_enabled(None) is True
    assert config.resolve_socratic_enabled({"socraticMode": None}) is True
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", "off")
    assert config.resolve_socratic_enabled({}) is False
    assert config.resolve_socratic_enabled({"socraticMode": None}) is False


def test_resolve_per_dev_overrides_env(monkeypatch):
    assert config.resolve_socratic_enabled({"socraticMode": "off"}) is False
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", "off")
    assert config.resolve_socratic_enabled({"socraticMode": "on"}) is True


# --- BYPASS SPY: which coroutine is awaited ----------------------------------


def test_socratic_on_uses_conversational_path(monkeypatch):
    _, conv, small = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    result = _ask()
    assert result == (CONV_REPLY, "", "", [])
    assert conv.calls >= 1
    assert small.calls == 0
    assert (result[1], result[2]) != UNKNOWN


@pytest.mark.parametrize("token", ["off", "0", "FALSE", " disabled "])
def test_env_off_reproduces_old_small_talk_path(monkeypatch, token):
    _, conv, small = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", token)
    assert _ask() == (SMALL_REPLY, "", "", [])
    assert small.calls >= 1
    assert conv.calls == 0


def test_per_dev_off_overrides_env_on(monkeypatch):
    _, conv, small = _setup(monkeypatch, store=_FakeStore(config={"socraticMode": "off"}))
    _stub_no_hedge(monkeypatch)
    assert _ask() == (SMALL_REPLY, "", "", [])
    assert small.calls >= 1 and conv.calls == 0


def test_per_dev_on_overrides_env_off(monkeypatch):
    _, conv, small = _setup(monkeypatch, store=_FakeStore(config={"socraticMode": "on"}))
    _stub_no_hedge(monkeypatch)
    monkeypatch.setenv("TWIN_CONV_SOCRATIC", "off")
    assert _ask() == (CONV_REPLY, "", "", [])
    assert conv.calls >= 1 and small.calls == 0


def test_socratic_does_not_loosen_other_gates(monkeypatch):
    # immature corpus, coding mode, and ungrounded flag off all still hedge,
    # and neither generator runs.
    for store, env in (
        (_FakeStore(feedbacks=99), None),
        (_FakeStore(config={"answerMode": "coding"}), None),
        (_FakeStore(), "off"),
    ):
        _, conv, small = _setup(monkeypatch, store=store)
        _stub_no_hedge(monkeypatch)
        if env:
            monkeypatch.setenv("TWIN_CONV_UNGROUNDED_ANSWER", env)
        else:
            monkeypatch.delenv("TWIN_CONV_UNGROUNDED_ANSWER", raising=False)
        assert _ask() == _hedge_tuple()
        assert conv.calls == 0 and small.calls == 0


# --- FAIL-SAFE ---------------------------------------------------------------


def test_conversational_answer_never_raises(monkeypatch, capsys):
    def _boom(*a, **k):
        raise RuntimeError("agent boom")

    monkeypatch.setattr(harness, "Agent", _boom)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    assert asyncio.run(harness._conversational_answer("demo-dev", PLAIN_Q)) == ""
    out = capsys.readouterr().out
    assert "[conv]" in out and "generation failed" in out


def test_conversational_answer_uses_persona_prompt(monkeypatch):
    seen = {}

    class _CapAgent:
        def __init__(self, model=None, system_prompt=None, **kw):
            seen["system_prompt"] = system_prompt

        async def invoke_async(self, prompt):
            seen["prompt"] = prompt
            return "a reply"

    import twin.big_brain as big_brain

    monkeypatch.setattr(harness, "Agent", _CapAgent)
    monkeypatch.setattr(harness, "get_server", lambda: object())
    monkeypatch.setattr(big_brain, "big_brain_enabled", lambda: False)
    monkeypatch.setattr(big_brain, "select_twin_model", lambda dev_id, server, temperature=None: object())
    out = asyncio.run(harness._conversational_answer("demo-dev", PLAIN_Q))
    assert out == "a reply"
    assert seen["system_prompt"] == small_talk.conversational_persona_system_prompt("demo-dev")
    assert seen["prompt"] == [{"role": "user", "content": [{"text": PLAIN_Q}]}]


def test_empty_conversational_reply_hedges(monkeypatch):
    _, conv, small = _setup(monkeypatch, conv=_Spy(""))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert conv.calls >= 1 and small.calls == 0


def test_raising_conversational_generator_hedges(monkeypatch):
    _, conv, small = _setup(monkeypatch, conv=_Spy(CONV_REPLY, raises=True))
    _stub_no_hedge(monkeypatch)
    assert _ask() == _hedge_tuple()
    assert conv.calls >= 1 and small.calls == 0


# --- NL-SWITCH ---------------------------------------------------------------

ON_PHRASES = [
    "push back more",
    "challenge me",
    "be more critical",
    "play devil's advocate",
    "stop just agreeing",
    "don't just agree",
    "socratic mode",
    "critical mode",
    "push back on me more from now on",
    "socratic mode on",
    "please challenge my assumptions",
    "from now on, be critical with me",
    "turn on socratic mode",
    "let's go socratic mode",
    "can you start pushing back on me",
    "stop agreeing with everything I say",
]
OFF_PHRASES = [
    "just agree with me",
    "stop pushing back",
    "stop challenging me",
    "don't challenge me",
    "stop being critical",
    "agreeable mode",
    "socratic mode off",
    "turn off socratic mode",
    "please stop pushing back on me",
    "from now on just agree with me",
    "don't be so critical",
]
# Embedded-verb questions / statements and unrelated text: MUST fall through.
NONE_PHRASES = [
    "what makes a good headline? [#0001]",
    "critical path analysis [#0002]",
    "should I push back on my manager? [#0003]",
    "my manager wants me to challenge the deadline [#0004]",
    "how do I challenge a parking ticket? [#0005]",
    "is it ok to push back on a code review comment? [#0006]",
    "I don't agree with that estimate [#0007]",
    "can we just agree on the naming? [#0008]",
    "we were being critical of the old design [#0009]",
    "what is socratic questioning? [#0010]",
    "the critical bug is in the parser [#0011]",
    "can we be critical of the plan? [#0012]",
    "don't push back on the deadline [#0013]",
    "",
    "   ",
]


@pytest.mark.parametrize("phrase", ON_PHRASES)
def test_nl_switch_on(phrase):
    store = _FakeStore()
    reply = schedule_intent.handle_socratic_mode_switch("demo-dev", phrase, store)
    assert reply
    assert store.set_calls == [{"socraticMode": "on"}]
    assert "just agree with me" in reply  # names how to revert


@pytest.mark.parametrize("phrase", OFF_PHRASES)
def test_nl_switch_off(phrase):
    store = _FakeStore()
    reply = schedule_intent.handle_socratic_mode_switch("demo-dev", phrase, store)
    assert reply
    assert store.set_calls == [{"socraticMode": "off"}]
    assert "push back on me" in reply  # names how to revert


@pytest.mark.parametrize("phrase", NONE_PHRASES)
def test_nl_switch_unrelated_returns_none(phrase):
    store = _FakeStore()
    assert schedule_intent.handle_socratic_mode_switch("demo-dev", phrase, store) is None
    assert store.set_calls == []


def test_nl_switch_none_message():
    store = _FakeStore()
    assert schedule_intent.handle_socratic_mode_switch("demo-dev", None, store) is None
    assert store.set_calls == []


# --- DISPATCH ----------------------------------------------------------------


@pytest.mark.parametrize("phrase,mode", [
    ("push back on me more from now on", "on"),
    ("be more critical", "on"),
    ("socratic mode", "on"),
    ("just agree with me", "off"),
    ("stop challenging me", "off"),
])
def test_dispatch_short_circuits_without_generator(monkeypatch, phrase, mode):
    store, conv, small = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    result = _ask(phrase)
    assert result[1:] == ("", "", [])
    assert result[0]
    assert store._config.get("socraticMode") == mode
    assert store.set_calls == [{"socraticMode": mode}]
    assert conv.calls == 0 and small.calls == 0


def test_toggle_closes_the_loop_through_the_bypass(monkeypatch):
    store, conv, small = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    _ask("just agree with me")
    assert _ask() == (SMALL_REPLY, "", "", [])
    assert small.calls == 1 and conv.calls == 0
    _ask("challenge me")
    assert _ask() == (CONV_REPLY, "", "", [])
    assert conv.calls == 1 and small.calls == 1


@pytest.mark.parametrize("q", [
    "should I push back on my manager? [#0003]",
    "my manager wants me to challenge the deadline [#0004]",
])
def test_embedded_verb_question_reaches_generator(monkeypatch, q):
    store, conv, small = _setup(monkeypatch)
    _stub_no_hedge(monkeypatch)
    assert _ask(q) == (CONV_REPLY, "", "", [])
    assert store.set_calls == []
    assert conv.calls == 1 and small.calls == 0


# --- PRESERVE ----------------------------------------------------------------


def test_existing_switches_unchanged():
    store = _FakeStore()
    assert schedule_intent.handle_answer_mode_switch("demo-dev", "let's just chat", store)
    assert schedule_intent.handle_answer_mode_switch("demo-dev", "let's talk about the code", store)
    assert schedule_intent.handle_answer_mode_switch("demo-dev", PLAIN_Q, store) is None
    assert schedule_intent.handle_identity_mode_switch("demo-dev", "switch to distinct mode", store)
    assert schedule_intent.handle_identity_mode_switch("demo-dev", PLAIN_Q, store) is None
    assert schedule_intent.handle_search_mode_switch("demo-dev", "use the browser", store)
    assert schedule_intent.handle_search_mode_switch("demo-dev", PLAIN_Q, store) is None


@pytest.mark.parametrize("phrase", ON_PHRASES + OFF_PHRASES)
def test_socratic_phrases_not_swallowed_by_earlier_switches(phrase):
    store = _FakeStore()
    assert schedule_intent.handle_search_mode_switch("demo-dev", phrase, store) is None
    assert schedule_intent.handle_identity_mode_switch("demo-dev", phrase, store) is None
    assert schedule_intent.handle_answer_mode_switch("demo-dev", phrase, store) is None
    assert store.set_calls == []


def test_on_and_off_matchers_do_not_cross_trip():
    store = _FakeStore()
    for phrase in ON_PHRASES:
        assert not schedule_intent._SOC_OFF_RE.search(phrase) or schedule_intent._SOC_ON_INV_RE.search(phrase), phrase
    for phrase in OFF_PHRASES:
        assert not schedule_intent._SOC_ON_INV_RE.search(phrase), phrase
    assert store.set_calls == []
