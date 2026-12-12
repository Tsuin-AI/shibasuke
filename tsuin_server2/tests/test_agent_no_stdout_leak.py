"""build_agent must silence strands' default stdout printer.

Regression test for a leak measured live on tsuin-j2 on 2026-10-18.

`strands.Agent.__init__` defaults `callback_handler` to a sentinel that
becomes `PrintingCallbackHandler()`, whose `__call__` runs
`print(data, end="" if not complete else "\n")`. So omitting the argument
streams EVERY generated chunk to stdout with no trailing newline until the
response completes.

Observed consequences on the live box:
  1. The inquiry sweep's own `print(..., flush=True)` landed mid-line inside
     a generated answer:
       "...help me stay on track and[inquiry] sweep pacing: max_open=1 ..."
  2. Worse than the noise: the twin's ANSWERS were persisted into the systemd
     journal (48 MB and growing, readable by anyone with box access), outside
     the corpus we control. Nobody chose that; it was a library default no
     caller had overridden.

The printing is a pure side effect -- the answer is RETURNED to the caller --
so passing None changes nothing the twin depends on.
"""
import ast
import os

HARNESS = os.path.join(os.path.dirname(__file__), "..", "twin", "harness.py")


def _agent_call_keywords():
    """Keywords of the `Agent(...)` call inside build_agent.

    Parsed from the AST rather than grepped: a grep for the string
    "callback_handler=None" would also match a comment, which is exactly the
    kind of vacuous assertion this repo has been bitten by twice (the seed
    shape test that never existed, and the greeting test that reimplemented
    the message instead of calling it).
    """
    with open(HARNESS, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "build_agent":
            continue
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "Agent"
            ):
                return {kw.arg: kw.value for kw in call.keywords}
    raise AssertionError("no Agent(...) call found inside build_agent")


def test_build_agent_passes_callback_handler_explicitly():
    """Omitting it is the bug -- the default is NOT None, it is a printer."""
    kwargs = _agent_call_keywords()
    assert "callback_handler" in kwargs, (
        "build_agent omits callback_handler, so strands installs "
        "PrintingCallbackHandler and every generated chunk goes to stdout"
    )


def test_build_agent_callback_handler_is_literally_none():
    kwargs = _agent_call_keywords()
    node = kwargs["callback_handler"]
    assert isinstance(node, ast.Constant) and node.value is None, (
        f"callback_handler must be the literal None, got {ast.dump(node)}"
    )


def test_strands_default_really_is_a_printer():
    """NEGATIVE CONTROL for the two tests above.

    They only matter if the library default actually prints. If strands ever
    changes its default to None, these tests become vacuous and this one
    fails loudly to say so -- rather than passing forever while guarding
    nothing.
    """
    import inspect

    try:
        from strands.agent.agent import Agent, _DefaultCallbackHandlerSentinel
    except Exception as exc:  # pragma: no cover - env without strands
        import pytest

        pytest.skip(f"strands not importable: {exc}")

    default = inspect.signature(Agent.__init__).parameters["callback_handler"].default
    assert isinstance(default, _DefaultCallbackHandlerSentinel), (
        "strands' default callback_handler is no longer the printing sentinel "
        "-- re-check whether build_agent still needs callback_handler=None"
    )

    from strands.handlers.callback_handler import PrintingCallbackHandler

    src = inspect.getsource(PrintingCallbackHandler.__call__)
    assert "print(" in src, "PrintingCallbackHandler no longer prints"
