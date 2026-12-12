"""GPU-free tests for teacher_mech_eval.py (260915-d1r date pin + eval wrapper)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_mech_eval as tme  # noqa: E402


@pytest.fixture()
def real_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")


# =============================================================================
# install_date_pin / assert_pinned_render on the real tokenizer
# =============================================================================


def test_install_date_pin_renders_pinned_date(real_tokenizer):
    tme.install_date_pin("14 September 2026")
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    render = real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    today_lines = [ln for ln in render.splitlines() if ln.startswith("Today Date:")]
    assert today_lines == ["Today Date: 14 September 2026"]
    tme.assert_pinned_render(render, "14 September 2026")


def test_install_date_pin_counter_increments_once_per_render(real_tokenizer):
    tme.install_date_pin("14 September 2026")
    before = tme.current_now_calls()
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    after_one = tme.current_now_calls()
    assert after_one == before + 1
    real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    after_two = tme.current_now_calls()
    assert after_two == after_one + 1


def test_template_compiled_before_install_still_renders_pinned_date(real_tokenizer):
    messages = [{"role": "system", "content": "SYS-PRECOMPILE"}, {"role": "user", "content": "USER"}]
    # Compile (and lru-cache) the template BEFORE any pin is installed.
    real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    tme.install_date_pin("14 September 2026")
    render = real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tme.assert_pinned_render(render, "14 September 2026")


def test_switching_the_pin_changes_only_that_line(real_tokenizer):
    messages = [{"role": "system", "content": "SYS-SWITCH"}, {"role": "user", "content": "USER"}]
    tme.install_date_pin("14 September 2026")
    render_a = real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tme.install_date_pin("15 September 2026")
    render_b = real_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    assert render_a != render_b
    lines_a = render_a.splitlines()
    lines_b = render_b.splitlines()
    assert len(lines_a) == len(lines_b)
    diffs = [i for i, (la, lb) in enumerate(zip(lines_a, lines_b)) if la != lb]
    assert diffs == [i for i, ln in enumerate(lines_a) if ln.startswith("Today Date:")]


def test_install_date_pin_rejects_non_roundtripping_string():
    with pytest.raises(ValueError):
        tme.install_date_pin("2026-09-14")


@pytest.mark.parametrize("bad_text,reason", [
    ("no date line at all here", "missing"),
    ("Today Date: 14 September 2026\nToday Date: 15 September 2026", "duplicate"),
    ("Today Date: 15 September 2026", "different date"),
])
def test_assert_pinned_render_exits_23(bad_text, reason):
    with pytest.raises(SystemExit) as exc_info:
        tme.assert_pinned_render(bad_text, "14 September 2026")
    assert exc_info.value.code == 23


def test_assert_pinned_render_exits_23_on_extra_date_token_in_metadata_block():
    # One 'Today Date:' line, but a SECOND day-month-year token elsewhere in the metadata
    # block (before the first <|im_end|>) -- still a HALT per M11-IN's "exactly one match"
    # rule over the whole block, not just the labelled line.
    text = "Knowledge Cutoff Date: 01 January 2025\nToday Date: 14 September 2026\n<|im_end|>\nbody"
    with pytest.raises(SystemExit) as exc_info:
        tme.assert_pinned_render(text, "14 September 2026")
    assert exc_info.value.code == 23


# =============================================================================
# eval wrapper: fake teacher_corpus / teacher_style_eval modules
# =============================================================================


class _FakeTeacherCorpus:
    def __init__(self):
        self.render_prompt = self._render_prompt
        self.calls = 0

    def _render_prompt(self, tokenizer, messages):
        self.calls += 1
        pin_date = tme.current_pin_date()
        return f"Today Date: {pin_date}\nSYS/USER RENDER\n<|im_end|>\nbody"


def _fake_render_prompt(tokenizer, messages):
    # Simulates the real SmolLM3 template's strftime_now() -> datetime.now() call, so
    # now_calls tracks renders_checked the same way it does for the real render path.
    tme.current_pin().now()
    return f"Today Date: {tme.current_pin_date()}\nX\n<|im_end|>\n"


def _make_fake_run_config(tc_module, date_line_override=None, force_renders_checked_zero=False):
    """`tc_module` is called (its render_prompt attribute -- the WRAPPED one, once
    `wrap_render_prompt` has patched it) exactly like the real `run_config` calls
    `tc.render_prompt` for every essay -- so `renders_checked`/`now_calls` accumulate the
    same way they do on the real path."""
    def fake_run_config(model, tokenizer, clones, records, config, example, adapter_path, heldout_sha256):
        pin_date = config.get("pin_date") or tme.current_pin_date()
        if not force_renders_checked_zero:
            tc_module.render_prompt(tokenizer, [])
        written_date_line = date_line_override or f"Today Date: {pin_date}"
        return {"config": {"name": config["name"], "date_line": written_date_line}, "aggregate": {"mean_s": 0.5}}

    return fake_run_config


def test_wrap_run_config_switches_pin_via_config_pin_date():
    tc_module = SimpleNamespace(render_prompt=_fake_render_prompt)
    tse_module = SimpleNamespace(run_config=None)
    tse_module.run_config = _make_fake_run_config(tc_module)

    counters = {"renders_checked": 0}
    unwrap_render = tme.wrap_render_prompt(tc_module, counters)
    unwrap_run = tme.wrap_run_config(tse_module, counters)
    try:
        tme.install_date_pin("14 September 2026")
        result_a = tse_module.run_config(None, None, None, [], {"name": "a"}, None, None, "sha")
        assert result_a["date_pin"]["pinned_date"] == "14 September 2026"

        result_b = tse_module.run_config(
            None, None, None, [], {"name": "b", "pin_date": "15 September 2026"}, None, None, "sha")
        assert result_b["date_pin"]["pinned_date"] == "15 September 2026"
        assert tme.current_pin_date() == "15 September 2026"
    finally:
        unwrap_render()
        unwrap_run()


def test_wrap_run_config_result_gains_date_pin_block():
    tc_module = SimpleNamespace(render_prompt=_fake_render_prompt)
    tse_module = SimpleNamespace(run_config=None)
    tse_module.run_config = _make_fake_run_config(tc_module)

    counters = {"renders_checked": 0}
    unwrap_render = tme.wrap_render_prompt(tc_module, counters)
    unwrap_run = tme.wrap_run_config(tse_module, counters)
    try:
        tme.install_date_pin("14 September 2026")
        result = tse_module.run_config(None, None, None, [], {"name": "c"}, None, None, "sha")
        assert set(result["date_pin"]) == {"pinned_date", "renders_checked", "now_calls"}
        assert result["date_pin"]["renders_checked"] > 0
        assert result["date_pin"]["now_calls"] >= result["date_pin"]["renders_checked"]
    finally:
        unwrap_render()
        unwrap_run()


def test_wrap_run_config_exits_23_when_renders_checked_is_zero():
    tc_module = SimpleNamespace(render_prompt=_fake_render_prompt)
    tse_module = SimpleNamespace(run_config=None)
    tse_module.run_config = _make_fake_run_config(tc_module, force_renders_checked_zero=True)
    counters = {"renders_checked": 0}
    unwrap_run = tme.wrap_run_config(tse_module, counters)
    try:
        tme.install_date_pin("14 September 2026")
        with pytest.raises(SystemExit) as exc_info:
            tse_module.run_config(None, None, None, [], {"name": "d"}, None, None, "sha")
        assert exc_info.value.code == 23
    finally:
        unwrap_run()


def test_wrap_run_config_exits_23_when_now_calls_lt_renders_checked():
    tc_module = SimpleNamespace(render_prompt=_fake_render_prompt)
    tse_module = SimpleNamespace(run_config=None)
    tse_module.run_config = _make_fake_run_config(tc_module)
    counters = {"renders_checked": 0}
    unwrap_render = tme.wrap_render_prompt(tc_module, counters)
    unwrap_run = tme.wrap_run_config(tse_module, counters)
    try:
        tme.install_date_pin("14 September 2026")
        # Manually inflate renders_checked beyond the pin's own now_calls to force the
        # now_calls < renders_checked branch.
        counters["renders_checked"] = tme.current_now_calls() + 1000
        with pytest.raises(SystemExit) as exc_info:
            tse_module.run_config(None, None, None, [], {"name": "e"}, None, None, "sha")
        assert exc_info.value.code == 23
    finally:
        unwrap_render()
        unwrap_run()


def test_wrap_run_config_exits_23_when_written_date_line_disagrees():
    tc_module = SimpleNamespace(render_prompt=_fake_render_prompt)
    tse_module = SimpleNamespace(run_config=None)
    tse_module.run_config = _make_fake_run_config(tc_module, date_line_override="Today Date: 01 January 2020")
    counters = {"renders_checked": 0}
    unwrap_render = tme.wrap_render_prompt(tc_module, counters)
    unwrap_run = tme.wrap_run_config(tse_module, counters)
    try:
        tme.install_date_pin("14 September 2026")
        with pytest.raises(SystemExit) as exc_info:
            tse_module.run_config(None, None, None, [], {"name": "f"}, None, None, "sha")
        assert exc_info.value.code == 23
    finally:
        unwrap_render()
        unwrap_run()


def test_wrap_render_prompt_unwrap_restores_original():
    def original(tokenizer, messages):
        return "ORIGINAL"

    tc_module = SimpleNamespace(render_prompt=original)
    counters = {"renders_checked": 0}
    unwrap = tme.wrap_render_prompt(tc_module, counters)
    assert tc_module.render_prompt is not original
    unwrap()
    assert tc_module.render_prompt is original
