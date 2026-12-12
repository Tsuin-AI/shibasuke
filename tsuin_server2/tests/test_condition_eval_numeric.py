"""Tests for the deterministic numeric-threshold path added to
twin/condition_eval.py (quick task 260730-03w, CRON-04 gap closure).

Covers: threshold-string parsing, the end-to-end deterministic
compare-without-invoking-the-model truth table, observed-value
extraction, and the cleaned-observed LLM fallback for fuzzy conditions.
"""

from __future__ import annotations

import asyncio

import twin.condition_eval as condition_eval


class _RaisingServer:
    """Proves the deterministic path never calls the model: invoke()
    raises if it is ever awaited."""

    async def invoke(self, dev_id: str, messages: list[dict]) -> str:
        raise AssertionError("server.invoke must not be called on the deterministic path")


class _RecordingServer:
    """Mirrors test_condition_eval.py's _StubServer -- records every
    call's messages (and the new keyword-only reasoning-seam kwargs) for
    the cleaned-observed / fail-closed / reasoning assertions."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list[dict]] = []
        self.last_enable_thinking: bool | None = None
        self.last_max_new_tokens: int | None = None

    async def invoke(
        self,
        dev_id: str,
        messages: list[dict],
        *,
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> str:
        self.calls.append(messages)
        self.last_enable_thinking = enable_thinking
        self.last_max_new_tokens = max_new_tokens
        return self.reply


# ---------------------------------------------------------------------------
# _parse_threshold
# ---------------------------------------------------------------------------


def test_parse_threshold_over():
    assert condition_eval._parse_threshold("over 10%") == (">", 10)


def test_parse_threshold_above():
    assert condition_eval._parse_threshold("above 10") == (">", 10)


def test_parse_threshold_greater_than():
    assert condition_eval._parse_threshold("greater than 10%") == (">", 10)


def test_parse_threshold_more_than():
    assert condition_eval._parse_threshold("more than 10") == (">", 10)


def test_parse_threshold_at_least():
    assert condition_eval._parse_threshold("at least 28") == (">=", 28)


def test_parse_threshold_at_least_with_percent():
    assert condition_eval._parse_threshold("at least 28%") == (">=", 28)


def test_parse_threshold_at_most():
    assert condition_eval._parse_threshold("at most 30%") == ("<=", 30)


def test_parse_threshold_under():
    assert condition_eval._parse_threshold("under 50") == ("<", 50)


def test_parse_threshold_under_with_percent():
    assert condition_eval._parse_threshold("under 50%") == ("<", 50)


def test_parse_threshold_below():
    assert condition_eval._parse_threshold("below 50") == ("<", 50)


def test_parse_threshold_less_than():
    assert condition_eval._parse_threshold("less than 50%") == ("<", 50)


def test_parse_threshold_bare_gte_symbol():
    assert condition_eval._parse_threshold("prob >= 28") == (">=", 28)


def test_parse_threshold_bare_lte_symbol():
    assert condition_eval._parse_threshold("prob <= 30") == ("<=", 30)


def test_parse_threshold_bare_gt_symbol():
    assert condition_eval._parse_threshold("prob > 10") == (">", 10)


def test_parse_threshold_bare_lt_symbol():
    assert condition_eval._parse_threshold("prob < 50") == ("<", 50)


def test_parse_threshold_unicode_gte():
    assert condition_eval._parse_threshold("prob ≥ 28") == (">=", 28)


def test_parse_threshold_unicode_lte():
    assert condition_eval._parse_threshold("prob ≤ 30") == ("<=", 30)


def test_parse_threshold_returns_none_when_no_comparator():
    assert condition_eval._parse_threshold("it looks stormy today") is None


def test_parse_threshold_returns_none_when_no_number():
    assert condition_eval._parse_threshold("over the threshold") is None


def test_parse_threshold_returns_none_on_empty_string():
    assert condition_eval._parse_threshold("") is None


# ---------------------------------------------------------------------------
# Deterministic compare truth table (end-to-end via evaluate_condition,
# proving server.invoke is never called)
# ---------------------------------------------------------------------------


def _det(condition: str, value) -> dict:
    return asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev", condition, {"max_prob": value}, _RaisingServer()
        )
    )


def test_deterministic_28_over_10_holds():
    assert _det("over 10%", 28)["holds"] is True


def test_deterministic_28_over_20_holds():
    assert _det("over 20%", 28)["holds"] is True


def test_deterministic_28_over_30_does_not_hold():
    assert _det("over 30%", 28)["holds"] is False


def test_deterministic_28_over_70_does_not_hold():
    assert _det("over 70%", 28)["holds"] is False


def test_deterministic_65_over_50_holds():
    assert _det("over 50%", 65)["holds"] is True


def test_deterministic_65_over_70_does_not_hold():
    assert _det("over 70%", 65)["holds"] is False


def test_deterministic_5_over_10_does_not_hold():
    assert _det("over 10%", 5)["holds"] is False


def test_deterministic_28_under_50_holds():
    assert _det("under 50%", 28)["holds"] is True


def test_deterministic_at_least_boundary_holds():
    assert _det("at least 28%", 28)["holds"] is True


def test_deterministic_at_most_boundary_holds():
    assert _det("at most 28%", 28)["holds"] is True


def test_deterministic_result_never_calls_invoke():
    server = _RaisingServer()
    # If invoke were ever awaited it would raise inside evaluate_condition
    # and asyncio.run would propagate the AssertionError -- reaching here
    # without an exception proves the model was never called.
    result = asyncio.run(
        condition_eval.evaluate_condition("demo-dev", "over 10%", {"max_prob": 28}, server)
    )
    assert result["holds"] is True


# ---------------------------------------------------------------------------
# _extract_value
# ---------------------------------------------------------------------------


def test_extract_value_from_max_prob_scalar():
    assert condition_eval._extract_value({"max_prob": 42}) == 42.0


def test_extract_value_from_precipitation_probability_max_percent():
    assert condition_eval._extract_value({"precipitation_probability_max_percent": 55}) == 55.0


def test_extract_value_from_data_map_max():
    assert condition_eval._extract_value({"data": {"t0": 10, "t1": 80, "t2": 40}}) == 80.0


def test_extract_value_returns_none_when_no_numeric_source():
    assert condition_eval._extract_value({"summary": "no numbers here"}) is None


def test_extract_value_returns_none_on_non_dict_observed():
    assert condition_eval._extract_value("not a dict") is None


def test_extract_value_prefers_max_prob_over_data_map():
    assert condition_eval._extract_value({"max_prob": 5, "data": {"t0": 90}}) == 5.0


# ---------------------------------------------------------------------------
# LLM fallback path (fuzzy / no numeric threshold)
# ---------------------------------------------------------------------------


def test_fuzzy_condition_falls_back_to_llm_and_calls_invoke():
    server = _RecordingServer('{"holds": true, "reason": "looks stormy indeed"}')

    result = asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev",
            "looks stormy",
            {"max_prob": 28, "data": {"t0": 10, "t1": 28}, "summary": "cloudy"},
            server,
        )
    )

    assert len(server.calls) == 1
    assert result == {"holds": True, "reason": "looks stormy indeed"}


def test_fuzzy_condition_fallback_drops_raw_data_map_but_keeps_other_fields():
    server = _RecordingServer('{"holds": false, "reason": "not stormy"}')

    asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev",
            "looks stormy",
            {"max_prob": 28, "data": {"t0": 10, "t1": 28}, "summary": "cloudy skies"},
            server,
        )
    )

    user_msg = server.calls[0][1]["content"]
    assert '"data"' not in user_msg
    assert "\"t0\": 10" not in user_msg
    assert "max_prob" in user_msg
    assert "cloudy skies" in user_msg


def test_fuzzy_condition_still_fails_closed_on_bad_json():
    server = _RecordingServer("not valid json at all")

    result = asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev", "looks stormy", {"max_prob": 28, "data": {"t0": 10}}, server
        )
    )

    assert result == {"holds": False, "reason": "condition evaluation failed to parse"}


# ---------------------------------------------------------------------------
# Encouraging step-by-step reasoning (CRON-04 fallback lift)
# ---------------------------------------------------------------------------


def test_fuzzy_condition_reasoning_on_parses_trailing_json_after_think_block():
    reply = (
        "<think>The observed max_prob is 28%. Looks stormy implies elevated "
        "chance. 28% is fairly high for this condition.</think>\n"
        '{"holds": true, "reason": "elevated storm probability"}'
    )
    server = _RecordingServer(reply)

    result = asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev",
            "looks stormy",
            {"max_prob": 28, "summary": "cloudy"},
            server,
        )
    )

    assert result == {"holds": True, "reason": "elevated storm probability"}
    assert server.last_enable_thinking is True
    assert server.last_max_new_tokens is not None and server.last_max_new_tokens >= 512

    system_msg = server.calls[0][0]["content"]
    user_msg = server.calls[0][1]["content"]
    assert "step by step" in system_msg
    assert "step by step" not in user_msg


def test_fuzzy_condition_reasoning_on_fails_closed_on_unterminated_think_block():
    reply = (
        "<think>The observed max_prob is 28%, thinking about whether this "
        "counts as stormy but never quite reaching a conclusion"
    )
    server = _RecordingServer(reply)

    result = asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev", "looks stormy", {"max_prob": 28}, server
        )
    )

    assert result == {"holds": False, "reason": "condition evaluation failed to parse"}


def test_fuzzy_condition_reasoning_killswitch_off_uses_terse_path(monkeypatch):
    monkeypatch.setenv("TWIN_CONDITION_EVAL_REASONING", "0")
    server = _RecordingServer('{"holds": true, "reason": "looks stormy indeed"}')

    result = asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev", "looks stormy", {"max_prob": 28, "summary": "cloudy"}, server
        )
    )

    assert result == {"holds": True, "reason": "looks stormy indeed"}
    assert server.last_enable_thinking is False

    system_msg = server.calls[0][0]["content"]
    assert "step by step" not in system_msg


def test_fuzzy_condition_reasoning_on_cleaned_observed_drops_raw_data_map():
    server = _RecordingServer(
        '<think>28 is the observed max, condition seems fuzzy.</think>\n'
        '{"holds": false, "reason": "not stormy"}'
    )

    asyncio.run(
        condition_eval.evaluate_condition(
            "demo-dev",
            "looks stormy",
            {"max_prob": 28, "data": {"t0": 10, "t1": 28}, "summary": "cloudy skies"},
            server,
        )
    )

    user_msg = server.calls[0][1]["content"]
    assert '"data"' not in user_msg
    assert "\"t0\": 10" not in user_msg
    assert "max_prob" in user_msg
    assert "cloudy skies" in user_msg
    assert server.last_enable_thinking is True
