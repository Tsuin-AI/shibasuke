"""Date pin + eval wrapper for 260915-d1r (teacher correction mechanism: SFT vs DPO vs
SFT->DPO at layers 12-15).

**Why a pin at all (CD-14/PR-23):** SmolLM3's stock chat template stamps `Today Date:
{{ strftime_now("%d %B %Y") }}` LIVE into every rendered prompt. 260913-jo2 Stage 2 crossed
midnight UTC -- FULL s11-14 and window s11 rendered "14 September 2026", window s12-14
rendered "15 September 2026" -- an unregistered confound this task pins shut and measures
(PR-24) rather than papering over.

**Mechanism:** `transformers.utils.chat_template_utils` binds the name `datetime` at import
time (`from datetime import datetime`, L21) and its `strftime_now` closure (L454-455) resolves
that name through the MODULE'S OWN globals dict at CALL time, not at closure-creation time --
so rebinding `chat_template_utils.datetime` to a pinned subclass covers every future
`strftime_now()` call, including ones made through an already-compiled, `lru_cache`-memoized
Jinja template (`_compile_jinja_template`). Verified against transformers 4.57.6's actual
source (see the plan's canonical_refs). No jo2 module, template file or
`tokenizer.chat_template` string is ever edited by this pin -- the template sha stays
3e0e275a.

This module NEVER edits `teacher_style_eval.py` or `teacher_corpus.py`. It wraps
`teacher_corpus.render_prompt` and `teacher_style_eval.run_config` AT RUNTIME (monkeypatching
the module attribute, which every unqualified in-module call resolves dynamically through the
module's own globals -- see each wrap function's docstring) and then calls
`teacher_style_eval.main(...)` UNCHANGED.

    ./.venv310/bin/python -m training.teacher_mech_eval --pin-date "14 September 2026" \\
        model-configs --configs ... --heldout ... --out-dir ...
"""
from __future__ import annotations

import re
import sys
from datetime import datetime as _real_datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

_TRAINING_DIR = Path(__file__).resolve().parent
for _p in (str(_TRAINING_DIR), str(_TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EXIT_M11 = 23

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_DATE_TOKEN_RE = re.compile(rf"\b\d{{1,2}} (?:{_MONTHS}) \d{{4}}\b")
_DATE_LINE_PREFIX = "Today Date: "


# =============================================================================
# the pin itself (GPU-free, real-tokenizer tested)
# =============================================================================


class _PinState:
    """Module-global mutable pin state -- one process, one pin installed at a time (PR-24's
    per-config `pin_date` re-installs a NEW pin, which resets the call counter; see
    `wrap_run_config`)."""

    cls: Optional[type] = None
    pinned_date: Optional[str] = None
    # `now_calls` (M11-COUNT) is a CUMULATIVE, process-wide count across every pin installed
    # in this process -- PR-24 switches the pin per-config (14 vs 15 Sep), and each
    # `install_date_pin` call creates a NEW class with its own `_call_count` starting at 0,
    # so without this running total `now_calls` would appear to shrink right after a switch
    # even though renders_checked (also cumulative) keeps growing -- a false M11-COUNT HALT.
    _cumulative_now_calls_before_current: int = 0


def _round_trip_or_raise(date_str: str) -> None:
    try:
        parsed = _real_datetime.strptime(date_str, "%d %B %Y")
    except ValueError as exc:
        raise ValueError(
            f"install_date_pin: {date_str!r} does not parse as '%d %B %Y': {exc}"
        ) from exc
    round_tripped = parsed.strftime("%d %B %Y")
    if round_tripped != date_str:
        raise ValueError(
            f"install_date_pin: {date_str!r} does not round-trip through "
            f"strftime('%d %B %Y') (-> {round_tripped!r}) -- refusing an ambiguous pin string"
        )


def install_date_pin(date_str: str) -> type:
    """CD-14/PR-23: rebinds `transformers.utils.chat_template_utils.datetime` to a fresh
    subclass whose `.now(tz)` always returns noon on `date_str` and increments a per-class
    call counter (`M11-COUNT`'s `now_calls`). Asserts `date_str` round-trips through
    `strftime("%d %B %Y")` FIRST (rejects e.g. "2026-09-14") -- an ambiguous pin string is
    never installed at all. Returns the installed class (mostly for tests)."""
    _round_trip_or_raise(date_str)

    import transformers.utils.chat_template_utils as _ctu

    class _PinnedDatetime(_real_datetime):
        _pinned_date_str = date_str
        _call_count = 0

        @classmethod
        def now(cls, tz=None):  # noqa: D102 -- matches datetime.now's signature
            cls._call_count += 1
            dt = _real_datetime.strptime(cls._pinned_date_str, "%d %B %Y")
            dt = dt.replace(hour=12, minute=0, second=0, microsecond=0)
            if tz is not None:
                dt = dt.replace(tzinfo=tz)
            return dt

    if _PinState.cls is not None:
        _PinState._cumulative_now_calls_before_current += _PinState.cls._call_count

    _ctu.datetime = _PinnedDatetime
    _PinState.cls = _PinnedDatetime
    _PinState.pinned_date = date_str
    return _PinnedDatetime


def current_pin() -> Optional[type]:
    return _PinState.cls


def current_pin_date() -> Optional[str]:
    return _PinState.pinned_date


def current_now_calls() -> int:
    """Cumulative M11-COUNT `now_calls` across every pin installed in this process so far --
    see `_PinState._cumulative_now_calls_before_current`'s docstring for why this must not
    reset to 0 on a mid-process pin switch (PR-24)."""
    if _PinState.cls is None:
        return 0
    return _PinState._cumulative_now_calls_before_current + _PinState.cls._call_count


def assert_pinned_render(text: str, date_str: str) -> None:
    """M11-IN: `text` has EXACTLY one line starting `Today Date:`, equal to
    `Today Date: {date_str}`, and the system-metadata block (everything before the first
    `<|im_end|>`) has exactly one day-month-year match of
    `\\b\\d{1,2} (January|...|December) \\d{4}\\b`. Exits 23 on a missing line, a second
    `Today Date:` line, or a different date."""
    expected_line = f"{_DATE_LINE_PREFIX}{date_str}"
    today_lines = [ln for ln in text.splitlines() if ln.startswith(_DATE_LINE_PREFIX)]
    block = text.split("<|im_end|>", 1)[0]
    date_tokens = list(_DATE_TOKEN_RE.finditer(block))

    problems: List[str] = []
    if len(today_lines) != 1:
        problems.append(
            f"expected exactly one 'Today Date:' line, found {len(today_lines)}: {today_lines}"
        )
    elif today_lines[0] != expected_line:
        problems.append(f"date line {today_lines[0]!r} != expected {expected_line!r}")
    if len(date_tokens) != 1:
        problems.append(
            f"system metadata block has {len(date_tokens)} day-month-year matches "
            f"(expected exactly 1): {[m.group(0) for m in date_tokens]}"
        )
    if problems:
        print("[teacher_mech_eval] M11-IN HALT: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(EXIT_M11)


# =============================================================================
# runtime wraps (PR-23 eval path)
# =============================================================================


def wrap_render_prompt(tc_module: Any, counters: Dict[str, int]) -> Callable[[], None]:
    """Monkeypatches `tc_module.render_prompt` (`teacher_corpus.render_prompt`, looked up as
    `tc.render_prompt` by `teacher_style_eval` -- a runtime attribute lookup, so this wrap
    takes effect there too) to `assert_pinned_render` every render and increment
    `counters['renders_checked']`. Returns an `unwrap()` callable restoring the original."""
    original = tc_module.render_prompt

    def wrapped(tokenizer, messages):
        text = original(tokenizer, messages)
        pin_date = current_pin_date()
        if pin_date is not None:
            assert_pinned_render(text, pin_date)
        counters["renders_checked"] = counters.get("renders_checked", 0) + 1
        return text

    tc_module.render_prompt = wrapped

    def unwrap() -> None:
        tc_module.render_prompt = original

    return unwrap


def wrap_run_config(tse_module: Any, counters: Dict[str, int]) -> Callable[[], None]:
    """Monkeypatches `tse_module.run_config` (`teacher_style_eval.run_config`, called
    UNQUALIFIED inside `cmd_model_configs`, so patching the module attribute takes effect
    there) so that:

    (a) a config carrying `pin_date` switches the installed pin BEFORE the call (PR-24's
        per-config date-split measurement uses this; every other caller omits `pin_date` and
        keeps whatever pin `main()` installed);
    (b) every result gains a `date_pin` block `{pinned_date, renders_checked, now_calls}`;
    (c) it exits 23 (M11-COUNT/M11-OUT) when `renders_checked == 0`, when
        `now_calls < renders_checked`, or when the result's own `config.date_line` disagrees
        with the pin actually used for that call.
    """
    original = tse_module.run_config

    def wrapped(model, tokenizer, clones, records, config, example, adapter_path, heldout_sha256):
        pin_date = config.get("pin_date") or current_pin_date()
        if pin_date is None:
            raise RuntimeError("wrap_run_config: no pin installed and config carries no pin_date")
        if pin_date != current_pin_date():
            install_date_pin(pin_date)

        result = original(model, tokenizer, clones, records, config, example, adapter_path, heldout_sha256)

        renders_checked = counters.get("renders_checked", 0)
        now_calls = current_now_calls()
        block = {"pinned_date": pin_date, "renders_checked": renders_checked, "now_calls": now_calls}
        result["date_pin"] = block

        expected_line = f"{_DATE_LINE_PREFIX}{pin_date}"
        written = (result.get("config") or {}).get("date_line")
        problems: List[str] = []
        if renders_checked == 0:
            problems.append("renders_checked == 0 -- render_prompt was never called under the pin")
        if now_calls < renders_checked:
            problems.append(f"now_calls={now_calls} < renders_checked={renders_checked}")
        if written != expected_line:
            problems.append(f"written date_line {written!r} != pin {expected_line!r}")
        if problems:
            print("[teacher_mech_eval] M11-COUNT/M11-OUT HALT: " + "; ".join(problems), file=sys.stderr)
            raise SystemExit(EXIT_M11)
        return result

    tse_module.run_config = wrapped

    def unwrap() -> None:
        tse_module.run_config = original

    return unwrap


# =============================================================================
# CLI
# =============================================================================


def _build_arg_parser():
    import argparse

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pin-date", required=True)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = _build_arg_parser()
    ns, rest = ap.parse_known_args(argv)

    install_date_pin(ns.pin_date)

    import teacher_corpus as tc
    import teacher_style_eval as tse

    counters: Dict[str, int] = {"renders_checked": 0}
    unwrap_render = wrap_render_prompt(tc, counters)
    unwrap_run = wrap_run_config(tse, counters)
    try:
        return tse.main(rest)
    finally:
        unwrap_render()
        unwrap_run()


if __name__ == "__main__":
    sys.exit(main())
