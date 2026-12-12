"""defer tool for the twin (quick 261116-2fg) -- pool, config, SFT slot, shared gate.

CPU-only / trainer-free / torch-free: pure functions, JSON loaders, config helpers and
source-level (ast) assertions on local_pipeline + main.py (main.py cannot be imported
under torch). The live byte-match of the REAL served active_tools_schema against the
training header, and the end-to-end terminal defer reply, are human-verified on Ada
(same convention as the emit render seam in test_sft_harddefer_emit_mix.py).

HARD INVARIANT under test: the training header and the serving header are driven by ONE
gate (capture.config.get_defer_tool_enabled). Since quick 261116-67l the gate defaults ON
(unset => the 5-tool defer header); TWIN_DEFER_TOOL=0 restores exactly the legacy 4 tools.
"""

from __future__ import annotations

import ast
import inspect
import json
import pathlib

import pytest

import schema_converter
from capture import config as cfg
from training import anchor_fixture as af
from training import dataset_builder as db
from training import local_pipeline as lp
from training.dataset_builder import _THINK_SYMMETRY_PREFIX, build_sft_dataset

_MAIN_SRC = (pathlib.Path(lp.__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")

_FOUR_TOOLS = ["user_memory_save", "assistant_memory_save", "project_context_memory_save",
               "get_weather"]


def _row(i: int) -> dict:
    return {
        "row_id": f"r{i}",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
            {"role": "tool", "content": f"question asked\n<question>\nq{i}\n</question>"},
            {"role": "twin", "content": "<think>\n\n</think>\n\nhypothesis"},
            {"role": "user", "content": f"correction {i}"},
        ],
    }


def _anchor(i: int) -> dict:
    return {"id": f"anchor-x-{i:02d}", "messages": [
        {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
        {"role": "tool", "content": f"question asked\n<question>\nanchor q{i}\n</question>"},
        {"role": "assistant", "content": f"STOCK-{i}"}]}


def _hd(i: int) -> dict:
    return {"id": f"harddefer-{i:02d}", "messages": [
        {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
        {"role": "tool", "content": f"question asked\n<question>\nhard q{i}\n</question>"},
        {"role": "assistant", "content": f"I can't see that ({i})."}]}


def _emit(i: int) -> dict:
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "City%d"}}\n</tool_call>' % i
    return {"id": f"emit-{i:02d}", "messages": [
        {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
        {"role": "tool", "content": f"question asked\n<question>\nweather in City{i}?\n</question>"},
        {"role": "assistant", "content": call}]}


def _defer(i: int) -> dict:
    call = ('<tool_call>\n{"name": "defer", "arguments": {"reason": "No live data %d."}}\n'
            '</tool_call>' % i)
    return {"id": f"defer-{i:02d}", "messages": [
        {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
        {"role": "tool", "content": f"question asked\n<question>\nlive thing {i}?\n</question>"},
        {"role": "assistant", "content": call}]}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TWIN_DEFER_TOOL", "TWIN_SFT_DEFER_FRAC", "TWIN_SFT_HARDDEFER_FRAC",
              "TWIN_SFT_EMIT_FRAC", "TWIN_SFT_ROUTE", "TWIN_SFT_KL_REF",
              "TWIN_SFT_ANCHOR_FRAC", "TWIN_SFT_ANCHOR_FIXTURE"):
        monkeypatch.delenv(k, raising=False)


# --- POOL ------------------------------------------------------------------------------

def _raw() -> list[dict]:
    return json.loads(af.DEFAULT_DEFER_PATH.read_text(encoding="utf-8"))["prompts"]


def test_committed_defer_asset_is_wellformed_with_valid_defer_calls():
    prompts = _raw()
    assert len(prompts) == 16
    for p in prompts:
        assert p["kind"] == "defer"
        assert [m["role"] for m in p["messages"]] == ["system", "tool", "assistant"]
        assert "{dev_name}" in p["messages"][0]["content"]
        assert p["messages"][1]["content"].startswith("question asked\n<question>\n")
        content = p["messages"][2]["content"]
        assert content.startswith("<tool_call>\n") and content.endswith("\n</tool_call>")
        assert "<think>" not in content
        obj = json.loads(content[len("<tool_call>\n"):-len("\n</tool_call>")])
        assert obj["name"] == "defer"
        assert list(obj["arguments"]) == ["reason"]
        assert isinstance(obj["arguments"]["reason"], str) and obj["arguments"]["reason"].strip()


def test_load_defer_rows_substitutes_dev_name_without_mutating_disk_placeholder():
    rows = af.load_defer_rows("Ada Lovelace")
    assert len(rows) == 16
    for r in rows:
        assert set(r) == {"id", "messages"}
        assert r["messages"][0]["content"] == "You are an AI Twin of the user. The user is Ada Lovelace."
    assert "{dev_name}" in _raw()[0]["messages"][0]["content"]
    assert "{dev_name}" not in json.dumps(rows)


def test_load_defer_rows_raises_on_a_malformed_committed_asset(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"prompts": [{"id": "x", "messages": [
        {"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]}]}),
        encoding="utf-8")
    with pytest.raises(ValueError):
        af.load_defer_rows("Dev", path=bad)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"prompts": [{"id": "y", "messages": [
        {"role": "system", "content": "s"}, {"role": "tool", "content": "t"},
        {"role": "assistant", "content": "  "}]}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        af.load_defer_rows("Dev", path=empty)


# --- CONFIG ----------------------------------------------------------------------------

def test_defer_frac_default_is_measured_density():
    # quick 261116-67l: flipped 0.0 -> 0.25 (defaultcand_ep1, tsuin-ada 2026-11-16)
    assert cfg.DEFAULT_SFT_DEFER_FRAC == 0.25
    assert cfg.get_sft_defer_frac() == 0.25


@pytest.mark.parametrize("raw,expected", [
    ("0", 0.0), ("0.15", 0.15), ("-1", 0.0), ("9", 0.5), ("0.5", 0.5),
    ("junk", 0.25), ("", 0.25), ("   ", 0.25), ("nan", 0.25),  # fail safe -> new default
])
def test_defer_frac_parse_clamp_and_fail_safe(monkeypatch, raw, expected):
    monkeypatch.setenv("TWIN_SFT_DEFER_FRAC", raw)
    assert cfg.get_sft_defer_frac() == expected


@pytest.mark.parametrize("raw,expected", [
    (None, True),  # quick 261116-67l: UNSET now defaults ON (5-tool defer header)
    ("", False), ("0", False), ("no", False), ("junk", False),
    ("false", False), ("off", False), (" OFF ", False),
    ("1", True), ("true", True), ("YES", True), (" On ", True),
])
def test_defer_tool_gate_parse(monkeypatch, raw, expected):
    if raw is not None:
        monkeypatch.setenv("TWIN_DEFER_TOOL", raw)
    assert cfg.get_defer_tool_enabled() is expected


# --- DATASET ---------------------------------------------------------------------------

def test_defer_slot_default_off_is_byte_identical_and_adds_no_key():
    rows = [_row(i) for i in range(40)]
    base = list(build_sft_dataset(rows))
    assert list(build_sft_dataset(rows, defer_rows=[_defer(i) for i in range(5)])) == base
    assert list(build_sft_dataset(rows, defer_rows=[_defer(i) for i in range(5)],
                                  defer_frac=0.0)) == base
    assert list(build_sft_dataset(rows, defer_rows=[], defer_frac=0.2)) == base
    assert all("render_with_tools" not in r for r in base)


def test_defer_mix_share_tagged_and_raw_target():
    rows = [_row(i) for i in range(46)]
    pool = [_defer(i) for i in range(5)]
    out = list(build_sft_dataset(rows, defer_rows=pool, defer_frac=0.08))
    d = [r for r in out if "#defer" in r["id"]]
    assert len(d) == db._anchor_count(46, 0.08)
    assert len(out) == 46 + len(d)
    sources = {p["messages"][-1]["content"] for p in pool}
    for r in d:
        assert set(r) == {"id", "messages", "render_with_tools"}
        assert r["render_with_tools"] is True
        target = r["messages"][-1]["content"]
        assert target in sources  # VERBATIM
        assert target.startswith("<tool_call>")
        assert not target.startswith(_THINK_SYMMETRY_PREFIX)
    for r in out:
        if "#defer" not in r["id"]:
            assert r["render_with_tools"] is False


def test_all_four_pools_coexist_and_sum_with_uniform_keys():
    rows = [_row(i) for i in range(50)]
    out = list(build_sft_dataset(
        rows,
        anchor_rows=[_anchor(i) for i in range(4)], anchor_frac=0.1,
        harddefer_rows=[_hd(i) for i in range(4)], harddefer_frac=0.08,
        emit_rows=[_emit(i) for i in range(4)], emit_frac=0.08,
        defer_rows=[_defer(i) for i in range(4)], defer_frac=0.08))
    n_a = db._anchor_count(50, 0.1)
    n_h = db._anchor_count(50, 0.08)
    n_e = db._anchor_count(50, 0.08)
    n_d = db._anchor_count(50, 0.08)
    assert len(out) == 50 + n_a + n_h + n_e + n_d
    assert sum("#defer" in r["id"] for r in out) == n_d
    assert sum("#emit" in r["id"] for r in out) == n_e
    assert len({frozenset(r) for r in out}) == 1
    assert all("render_with_tools" in r for r in out)


def test_defer_only_activates_the_multi_pool_branch_and_is_deterministic():
    rows = [_row(i) for i in range(30)]
    kw = dict(defer_rows=[_defer(i) for i in range(3)], defer_frac=0.1)
    a = list(build_sft_dataset(rows, **kw))
    b = list(build_sft_dataset(rows, **kw))
    assert a == b
    assert len({frozenset(r) for r in a}) == 1


# --- SERVED HEADER GATE (train/serve lockstep) -----------------------------------------

def _four_tool_expected() -> list[dict]:
    expected = schema_converter.generate_tool_schema([
        lp.user_memory_save, lp.assistant_memory_save,
        lp.project_context_memory_save, lp.get_weather])
    for _e in expected:
        _e["parameters"] = _e.pop("input_schema")
    return expected


def test_default_header_is_the_five_tool_defer_header():
    # quick 261116-67l: with TWIN_DEFER_TOOL unset the gate is ON => 5 tools, defer last.
    assert [t["name"] for t in lp._build_served_tools_schema()] == _FOUR_TOOLS + ["defer"]
    # SERVED_TOOLS_SCHEMA is import-frozen from the (default-on) builder
    assert [t["name"] for t in lp.SERVED_TOOLS_SCHEMA] == _FOUR_TOOLS + ["defer"]
    assert lp._build_served_tools_schema() == lp.SERVED_TOOLS_SCHEMA
    assert lp._build_served_tools_schema()[:4] == _four_tool_expected()


def test_gate_off_header_is_exactly_the_four_tools(monkeypatch):
    # legacy header: re-read the gate at call time (NOT the import-frozen constant)
    monkeypatch.setenv("TWIN_DEFER_TOOL", "0")
    assert [t["name"] for t in lp._build_served_tools_schema()] == _FOUR_TOOLS
    assert lp._build_served_tools_schema() == _four_tool_expected()


def test_gate_on_header_appends_defer_last(monkeypatch):
    monkeypatch.setenv("TWIN_DEFER_TOOL", "1")
    schema = lp._build_served_tools_schema()
    assert [t["name"] for t in schema] == _FOUR_TOOLS + ["defer"]
    assert schema[:4] == lp.SERVED_TOOLS_SCHEMA[:4]  # the 4 prior entries are untouched
    d = schema[-1]
    assert d["parameters"]["required"] == ["reason"]
    assert d["parameters"]["properties"]["reason"]["type"] == "string"
    assert "input_schema" not in json.dumps(schema)


def _fn(tree, name):
    return next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def test_defer_stub_lockstep_with_main_py():
    tree = ast.parse(_MAIN_SRC)
    node = _fn(tree, "defer")
    assert inspect.getdoc(lp.defer) == ast.get_docstring(node)
    assert [a.arg for a in node.args.args] == list(inspect.signature(lp.defer).parameters) == ["reason"]


def test_both_headers_gate_on_the_same_shared_helper():
    """Train/serve-skew guard: ONE source of truth (capture.config.get_defer_tool_enabled)
    drives the training header, the serving header and the training-mix gate."""
    lp_src = inspect.getsource(lp._build_served_tools_schema)
    assert "get_defer_tool_enabled()" in lp_src and "fns.append(defer)" in lp_src
    assert "get_defer_tool_enabled()" in inspect.getsource(lp._sft_defer_kwargs)
    # serving side: exactly the same helper guards the append, before tools_lookup is built
    tree = ast.parse(_MAIN_SRC)
    complete = _fn(tree, "complete")
    gated = [n for n in ast.walk(complete) if isinstance(n, ast.If)
             and isinstance(n.test, ast.Call)
             and getattr(n.test.func, "id", None) == "get_defer_tool_enabled"]
    assert len(gated) == 1
    assert "active_tools.append(defer)" in ast.unparse(gated[0])
    assert _MAIN_SRC.index("active_tools.append(defer)") < _MAIN_SRC.index(
        "tools_lookup = {t.__name__: t for t in active_tools}")
    # neither side reads the env var on its own (a second reader is how the skew creeps in)
    assert 'environ.get("TWIN_DEFER_TOOL")' not in _MAIN_SRC
    assert "environ" not in lp_src and "_env_bool" not in lp_src
    # default order in main.py is untouched: the 4-tool literal is byte-identical
    assert ("active_tools = [user_memory_save, assistant_memory_save, "
            "project_context_memory_save, get_weather]") in _MAIN_SRC


# --- TRAINING WIRING -------------------------------------------------------------------

def test_sft_defer_kwargs_off_unless_gate_is_on(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_DEFER_TOOL", "0")  # gate explicitly OFF (default is now ON)
    monkeypatch.setenv("TWIN_SFT_DEFER_FRAC", "0.08")  # frac alone must NOT enable defer rows
    assert lp._sft_defer_kwargs("Ada Lovelace") == {}
    assert "[sft-defer] off" in capsys.readouterr().out


def test_sft_defer_kwargs_on_with_gate_and_frac(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_DEFER_TOOL", "1")
    monkeypatch.setenv("TWIN_SFT_DEFER_FRAC", "0.08")
    kw = lp._sft_defer_kwargs("Ada Lovelace")
    assert set(kw) == {"defer_rows", "defer_frac"}
    assert kw["defer_frac"] == 0.08
    assert len(kw["defer_rows"]) == 16
    assert "{dev_name}" not in json.dumps(kw["defer_rows"])
    assert "Ada Lovelace" in kw["defer_rows"][0]["messages"][0]["content"]
    assert "[sft-defer] ON" in capsys.readouterr().out


def test_sft_defer_kwargs_on_at_default_frac_with_gate(monkeypatch, capsys):
    # quick 261116-67l: default frac is now 0.25 => gate ON + unset frac YIELDS defer kwargs
    monkeypatch.setenv("TWIN_DEFER_TOOL", "1")
    kw = lp._sft_defer_kwargs("Ada Lovelace")
    assert set(kw) == {"defer_rows", "defer_frac"}
    assert kw["defer_frac"] == 0.25
    assert len(kw["defer_rows"]) == 16
    assert "{dev_name}" not in json.dumps(kw["defer_rows"])
    assert "Ada Lovelace" in kw["defer_rows"][0]["messages"][0]["content"]
    assert "[sft-defer] ON" in capsys.readouterr().out


def test_sft_defer_kwargs_on_by_default_with_nothing_set(capsys):
    # the whole point of 261116-67l: neither knob set => the measured recipe is on
    kw = lp._sft_defer_kwargs("Dev")
    assert kw and kw["defer_frac"] == 0.25
    assert "[sft-defer] ON" in capsys.readouterr().out


def test_sft_defer_kwargs_off_at_explicit_zero_frac_even_with_gate(monkeypatch, capsys):
    monkeypatch.setenv("TWIN_DEFER_TOOL", "1")
    monkeypatch.setenv("TWIN_SFT_DEFER_FRAC", "0")  # explicit 0 disables even with the gate on
    assert lp._sft_defer_kwargs("Dev") == {}
    assert "[sft-defer] off" in capsys.readouterr().out


@pytest.mark.parametrize("var,val", [("TWIN_SFT_ROUTE", "1"), ("TWIN_SFT_KL_REF", "/some/ref")])
def test_sft_defer_kwargs_skipped_for_routed_and_kl_ref_experiments(monkeypatch, var, val):
    monkeypatch.setenv("TWIN_DEFER_TOOL", "1")
    monkeypatch.setenv("TWIN_SFT_DEFER_FRAC", "0.2")
    monkeypatch.setenv(var, val)
    assert lp._sft_defer_kwargs("Dev") == {}


def test_sft_stage_wires_defer_into_the_build_call_and_seam_gate():
    src = inspect.getsource(lp._sft_dpo_stage)
    assert "_defer_kw = _sft_defer_kwargs(_dev_name)" in src
    assert "**_emit_kw,\n                                    **_defer_kw)" in src
    assert "if _emit_kw or _defer_kw:" in src
    assert "if _anchor_kw or _harddefer_kw or _emit_kw or _defer_kw:" in src
    # the seam renders render_with_tools rows with the served header (defer rows ride it)
    assert 'row.get("render_with_tools")' in src and "xml_tools=SERVED_TOOLS_SCHEMA" in src


# --- SERVING HANDLER (source-level) ----------------------------------------------------

def test_terminal_defer_branch_in_main_py():
    tree = ast.parse(_MAIN_SRC)
    assert _fn(tree, "_render_defer_reply") is not None
    complete = _fn(tree, "complete")
    branches = [n for n in ast.walk(complete) if isinstance(n, ast.If)
                and "func_name == 'defer'" in ast.unparse(n.test)]
    assert len(branches) == 1
    br = branches[0]
    cond = ast.unparse(br.test)
    assert "'defer' in tools_lookup" in cond  # inert unless the gate put defer in tools_lookup
    body_src = "\n".join(ast.unparse(s) for s in br.body)
    assert any(isinstance(n, ast.Break) for s in br.body for n in ast.walk(s))
    assert "_render_defer_reply(" in body_src
    assert "'role': 'tool'" not in body_src and '"role": "tool"' not in body_src
    assert "tools_lookup[" not in body_src and "func_lookup" not in body_src  # never executed
    assert "conversation_buff.append" in body_src
    # defer is never registered in the executable func_lookup
    assert '"defer"' not in _MAIN_SRC.split("func_lookup = {")[1].split("}")[0]


def _load_render():
    tree = ast.parse(_MAIN_SRC)
    wanted = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "_render_defer_reply")
              or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_DEFER_FALLBACK_REPLY"
                                                    for t in n.targets))]
    ns: dict = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "main_defer_helpers", "exec"), ns)
    return ns["_render_defer_reply"], ns["_DEFER_FALLBACK_REPLY"]


def test_render_defer_reply_is_deterministic_and_non_fabricating():
    render, fallback = _load_render()
    reason = "This needs live activity data from your device."
    out = render(f"  {reason}  ")
    assert reason in out and out.startswith("I can't answer that.")
    assert out == render(f"  {reason}  ")
    for empty in ("", "   ", None, 7, {"x": 1}):
        assert render(empty) == fallback
    assert "real-time" in fallback and "personal" in fallback


# --- torch-free import guard -----------------------------------------------------------

def test_defer_modules_import_no_torch():
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.local_pipeline, training.dataset_builder, training.anchor_fixture;"
        "import capture.config;"
        "bad = [m for m in ('torch', 'transformers', 'trl') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    ) % str(pathlib.Path(lp.__file__).resolve().parents[1])
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
