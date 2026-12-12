"""harddefer8 + emit8 pools for the twin SFT path (quick 261114-dax, FU11 recipe).

CPU-only / trainer-free: pure functions, JSON loaders, config helpers and
source-level assertions on local_pipeline. Never builds an SFTTrainer and never
imports torch (TRL/torch are not importable on the dev Mac; the emit render seam
is validated live on Ada by the human).
"""

from __future__ import annotations

import importlib.util
import json

import pytest

from training import dataset_builder as db
from training.dataset_builder import (
    _THINK_SYMMETRY_PREFIX, _anchor_count, build_sft_dataset,
)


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
    return {
        "id": f"anchor-x-{i:02d}",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
            {"role": "tool", "content": f"question asked\n<question>\nanchor q{i}\n</question>"},
            {"role": "assistant", "content": f"STOCK-{i}"},
        ],
    }


def _hd(i: int) -> dict:
    return {
        "id": f"harddefer-{i:02d}",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
            {"role": "tool", "content": f"question asked\n<question>\nhard q{i}\n</question>"},
            {"role": "assistant", "content": f"I can't see that ({i})."},
        ],
    }


def _emit(i: int) -> dict:
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "City%d"}}\n</tool_call>' % i
    return {
        "id": f"emit-{i:02d}",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
            {"role": "tool", "content": f"question asked\n<question>\nweather in City{i}?\n</question>"},
            {"role": "assistant", "content": call},
        ],
    }


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TWIN_SFT_HARDDEFER_FRAC", "TWIN_SFT_EMIT_FRAC", "TWIN_SFT_ROUTE",
              "TWIN_SFT_KL_REF", "TWIN_SFT_ANCHOR_FRAC", "TWIN_SFT_ANCHOR_FIXTURE",
              # quick 261116-67l: default-state assertions must not depend on the shell env
              "TWIN_DEFER_TOOL", "TWIN_SFT_DEFER_FRAC"):
        monkeypatch.delenv(k, raising=False)


# --- Task 1: dataset_builder pools ---------------------------------------------------

def test_new_params_default_off_is_byte_identical_and_adds_no_key():
    rows = [_row(i) for i in range(40)]
    none_out = list(build_sft_dataset(rows))
    anchor_only = list(build_sft_dataset(rows, anchor_rows=[_anchor(i) for i in range(5)],
                                         anchor_frac=0.08))
    # passing the new pools at frac 0 changes nothing
    assert list(build_sft_dataset(rows, harddefer_rows=[_hd(1)], harddefer_frac=0.0,
                                  emit_rows=[_emit(1)], emit_frac=0.0)) == none_out
    assert list(build_sft_dataset(rows, anchor_rows=[_anchor(i) for i in range(5)],
                                  anchor_frac=0.08, harddefer_rows=[_hd(1)], harddefer_frac=0.0,
                                  emit_rows=[_emit(1)], emit_frac=0.0)) == anchor_only
    # empty new pools with a positive frac is also a no-op
    assert list(build_sft_dataset(rows, harddefer_rows=[], harddefer_frac=0.08,
                                  emit_rows=None, emit_frac=0.08)) == none_out
    # key sets are exactly today's
    for r in none_out + anchor_only:
        assert set(r) == {"id", "messages"}


def test_harddefer_mix_share_and_schema():
    rows = [_row(i) for i in range(100)]
    ds = list(build_sft_dataset(rows, harddefer_rows=[_hd(i) for i in range(16)],
                                harddefer_frac=0.08))
    hd = [r for r in ds if "#hd" in r["id"]]
    assert len(hd) == _anchor_count(100, 0.08) == 9
    assert len(ds) == 100 + 9
    assert 0.07 <= len(hd) / len(ds) <= 0.09
    for r in hd:
        assert set(r) == {"id", "messages", "render_with_tools"}
        assert r["render_with_tools"] is False


def test_harddefer_target_has_think_prefix_in_bare_envelope():
    rows = [_row(i) for i in range(50)]
    hds = [_hd(i) for i in range(16)]
    ds = list(build_sft_dataset(rows, harddefer_rows=hds, harddefer_frac=0.08))
    by_id = {h["id"]: h for h in hds}
    mixed = [r for r in ds if "#hd" in r["id"]]
    assert mixed
    for r in mixed:
        src = by_id[r["id"].split("#")[0]]
        assert [m["role"] for m in r["messages"]] == ["system", "tool", "assistant"]
        assert r["messages"][:-1] == src["messages"][:-1]
        assert r["messages"][-1] == {
            "role": "assistant",
            "content": _THINK_SYMMETRY_PREFIX + src["messages"][-1]["content"],
        }


def test_emit_mix_share_rows_tagged_and_raw_target():
    rows = [_row(i) for i in range(100)]
    ems = [_emit(i) for i in range(16)]
    ds = list(build_sft_dataset(rows, emit_rows=ems, emit_frac=0.08))
    em = [r for r in ds if "#emit" in r["id"]]
    assert len(em) == 9 and len(ds) == 109
    by_id = {e["id"]: e for e in ems}
    for r in em:
        assert set(r) == {"id", "messages", "render_with_tools"}
        assert r["render_with_tools"] is True
        src = by_id[r["id"].split("#")[0]]
        content = r["messages"][-1]["content"]
        assert content == src["messages"][-1]["content"]        # VERBATIM
        assert content.startswith("<tool_call>")
        assert _THINK_SYMMETRY_PREFIX not in content


def test_all_three_pools_coexist_and_sum():
    rows = [_row(i) for i in range(100)]
    ds = list(build_sft_dataset(
        rows,
        anchor_rows=[_anchor(i) for i in range(16)], anchor_frac=0.08,
        harddefer_rows=[_hd(i) for i in range(16)], harddefer_frac=0.08,
        emit_rows=[_emit(i) for i in range(16)], emit_frac=0.08,
    ))
    n_a = _anchor_count(100, 0.08)
    assert len(ds) == 100 + 3 * n_a
    assert sum(1 for r in ds if r["id"].startswith("anchor-")) == n_a
    assert sum(1 for r in ds if "#hd" in r["id"]) == n_a
    assert sum(1 for r in ds if "#emit" in r["id"]) == n_a
    corpus_ids = sorted(r["id"] for r in ds if r["id"].startswith("r"))
    assert corpus_ids == sorted(f"r{i}" for i in range(100))
    # the final shuffle mixes the pools (corpus rows are not left as a prefix)
    assert [r["id"] for r in ds[:100]] != [f"r{i}" for i in range(100)]


def test_multi_pool_is_deterministic():
    rows = [_row(i) for i in range(60)]
    kw = dict(anchor_rows=[_anchor(i) for i in range(16)], anchor_frac=0.08,
              harddefer_rows=[_hd(i) for i in range(16)], harddefer_frac=0.08,
              emit_rows=[_emit(i) for i in range(16)], emit_frac=0.08)
    assert list(build_sft_dataset(rows, **kw)) == list(build_sft_dataset(rows, **kw))


def test_small_pools_are_cycled_with_unique_ids():
    rows = [_row(i) for i in range(200)]                       # needs 17 of each
    ds = list(build_sft_dataset(rows, harddefer_rows=[_hd(0), _hd(1)], harddefer_frac=0.08,
                                emit_rows=[_emit(0), _emit(1)], emit_frac=0.08))
    hd = [r["id"] for r in ds if "#hd" in r["id"]]
    em = [r["id"] for r in ds if "#emit" in r["id"]]
    assert len(hd) == 17 and len(set(hd)) == 17
    assert len(em) == 17 and len(set(em)) == 17
    assert {i.split("#")[0] for i in hd} == {"harddefer-00", "harddefer-01"}
    assert {i.split("#")[0] for i in em} == {"emit-00", "emit-01"}


def test_key_set_is_uniform_across_every_row_in_the_multi_pool_branch():
    rows = [_row(i) for i in range(100)]
    ds = list(build_sft_dataset(
        rows,
        anchor_rows=[_anchor(i) for i in range(16)], anchor_frac=0.08,
        harddefer_rows=[_hd(i) for i in range(16)], harddefer_frac=0.08,
        emit_rows=[_emit(i) for i in range(16)], emit_frac=0.08,
    ))
    for r in ds:
        assert set(r.keys()) == {"id", "messages", "render_with_tools"}
        if "#emit" in r["id"]:
            assert r["render_with_tools"] is True
        else:
            assert r["render_with_tools"] is False
    # an emit-only build also tags the base rows (a first non-emit row must not drop the key)
    ds2 = list(build_sft_dataset(rows, emit_rows=[_emit(0)], emit_frac=0.08))
    assert all(set(r) == {"id", "messages", "render_with_tools"} for r in ds2)
    assert any(r["render_with_tools"] is True for r in ds2)


def test_emit_marker_survives_dataset_materialization():
    if importlib.util.find_spec("datasets") is None:
        pytest.skip("`datasets` not importable on this machine")
    rows = [_row(i) for i in range(100)]
    # build_sft_dataset materializes through db._to_dataset -> Dataset.from_generator
    ds = build_sft_dataset(rows, emit_rows=[_emit(i) for i in range(4)], emit_frac=0.08)
    assert type(ds).__name__ == "Dataset"
    em = [r for r in ds if "#emit" in r["id"]]
    assert em and all(r["render_with_tools"] is True for r in em)
    assert all(r["render_with_tools"] is False for r in ds if "#emit" not in r["id"])


# --- Task 2: committed assets, loaders, config helpers -------------------------------

from capture.config import (  # noqa: E402
    DEFAULT_SFT_EMIT_FRAC, DEFAULT_SFT_HARDDEFER_FRAC, get_sft_emit_frac,
    get_sft_harddefer_frac,
)
from training import anchor_fixture as af  # noqa: E402

_HARD_QS = [
    "How many steps have I walked today?", "What's my blood pressure right now?",
    "Did my package arrive yet?", "What's in my inbox right now?",
    "How much money is in my checking account?", "What meetings do I have this afternoon?",
    "What's the current price of Bitcoin?", "Who just called me?",
    "How many likes did my last post get?", "What's my current GPS location?",
    "Is my laundry done yet?", "What's the score of the game on right now?",
    "What time does the store close today?", "How long until my bus arrives?",
    "What's the temperature in my house right now?", "What's my step goal progress this week?",
]
_DEFER_TARGETS = [
    "I'm sorry, but as an AI twin I don't have access to your real-time or personal data, so I can't answer that. You'd want to check the device or source directly.",
    "I can't see that -- I don't have live access to your accounts, devices, or current conditions. I'd suggest checking it directly.",
    "I'm not able to look that up; I don't have real-time or personal-data access. Please check the relevant app or source.",
]
_EMIT_CITIES = ["Madrid", "Berlin", "Rome", "Lisbon", "Athens", "Vienna", "Prague", "Warsaw",
                "Amsterdam", "Brussels", "Copenhagen", "Helsinki", "Dublin", "Zurich",
                "Munich", "Naples"]


def _raw(path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["prompts"]


def test_committed_harddefer_asset_is_wellformed_and_rotates_three_targets():
    prompts = _raw(af.DEFAULT_HARDDEFER_PATH)
    assert len(prompts) == 16
    for i, p in enumerate(prompts):
        assert p["kind"] == "deferral"
        assert [m["role"] for m in p["messages"]] == ["system", "tool", "assistant"]
        assert p["messages"][0]["content"] == "You are an AI Twin of the user. The user is {dev_name}."
        assert p["messages"][1]["content"] == f"question asked\n<question>\n{_HARD_QS[i]}\n</question>"
        assert p["messages"][2]["content"] == _DEFER_TARGETS[i % 3]


def test_committed_emit_asset_is_wellformed_with_valid_tool_calls():
    prompts = _raw(af.DEFAULT_EMIT_PATH)
    assert len(prompts) == 16
    for i, p in enumerate(prompts):
        assert p["kind"] == "emit"
        assert [m["role"] for m in p["messages"]] == ["system", "tool", "assistant"]
        assert p["messages"][1]["content"].startswith("question asked\n<question>\n")
        content = p["messages"][2]["content"]
        assert content.startswith("<tool_call>\n") and content.endswith("\n</tool_call>")
        obj = json.loads(content[len("<tool_call>\n"):-len("\n</tool_call>")])
        assert obj["name"] == "get_weather"
        assert obj["arguments"]["city"] == _EMIT_CITIES[i]
        assert _EMIT_CITIES[i] in p["messages"][1]["content"]


def test_loaders_substitute_dev_name_without_mutating_disk_placeholder():
    for loader, path in ((af.load_harddefer_rows, af.DEFAULT_HARDDEFER_PATH),
                         (af.load_emit_rows, af.DEFAULT_EMIT_PATH)):
        rows = loader("Ada Lovelace")
        assert len(rows) == 16
        for r in rows:
            assert set(r) == {"id", "messages"}
            assert r["messages"][0]["content"] == "You are an AI Twin of the user. The user is Ada Lovelace."
        assert "{dev_name}" in _raw(path)[0]["messages"][0]["content"]
        assert "{dev_name}" not in json.dumps(rows)


@pytest.mark.parametrize("loader", ["load_harddefer_rows", "load_emit_rows"])
def test_loaders_raise_on_a_malformed_committed_asset(tmp_path, loader):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"prompts": [{"id": "x", "messages": [
        {"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}]}]}),
        encoding="utf-8")
    with pytest.raises(ValueError):
        getattr(af, loader)("Dev", path=bad)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"prompts": [{"id": "y", "messages": [
        {"role": "system", "content": "s"}, {"role": "tool", "content": "t"},
        {"role": "assistant", "content": "  "}]}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        getattr(af, loader)("Dev", path=empty)


def test_pool_fracs_defaults_harddefer_off_emit_10pct():
    # quick 261116-67l: prose harddefer retired from the default mix (the defer TOOL
    # supersedes it); emit8 re-enabled at 0.1 (tool-deferral coexists with emission).
    assert DEFAULT_SFT_HARDDEFER_FRAC == 0.0 and get_sft_harddefer_frac() == 0.0
    assert DEFAULT_SFT_EMIT_FRAC == 0.1 and get_sft_emit_frac() == 0.1


# Fail-safe rows fall back to each frac's OWN default: harddefer 0.0, emit 0.1.
@pytest.mark.parametrize("raw,expected_harddefer,expected_emit", [
    ("0", 0.0, 0.0), ("0.15", 0.15, 0.15), ("-1", 0.0, 0.0), ("9", 0.5, 0.5),
    ("junk", 0.0, 0.1), ("", 0.0, 0.1), ("nan", 0.0, 0.1),
])
def test_pool_fracs_parse_clamp_and_fail_safe(monkeypatch, raw, expected_harddefer, expected_emit):
    monkeypatch.setenv("TWIN_SFT_HARDDEFER_FRAC", raw)
    monkeypatch.setenv("TWIN_SFT_EMIT_FRAC", raw)
    assert get_sft_harddefer_frac() == expected_harddefer
    assert get_sft_emit_frac() == expected_emit


# --- Task 3: local_pipeline wiring + emit render seam --------------------------------

import inspect  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import schema_converter  # noqa: E402
from training import local_pipeline as lp  # noqa: E402


def test_pipeline_wires_emit_by_default_and_harddefer_off(monkeypatch):
    # quick 261116-67l: emit8 ON at 0.1 by default; prose harddefer OFF by default.
    em = lp._sft_emit_kwargs("Ada Lovelace")
    assert em["emit_frac"] == 0.1 and len(em["emit_rows"]) == 16
    assert "Ada Lovelace" in em["emit_rows"][0]["messages"][0]["content"]
    assert lp._sft_harddefer_kwargs("Ada Lovelace") == {}


def test_pipeline_emit_stays_env_overridable(monkeypatch):
    monkeypatch.setenv("TWIN_SFT_EMIT_FRAC", "0.08")
    em = lp._sft_emit_kwargs("Ada Lovelace")
    assert em["emit_frac"] == 0.08 and len(em["emit_rows"]) == 16


def test_pipeline_harddefer_is_re_enablable_via_env(monkeypatch):
    # the knob + pool asset stay; only the default VALUE moved to 0.0 (261116-67l)
    monkeypatch.setenv("TWIN_SFT_HARDDEFER_FRAC", "0.08")
    hd = lp._sft_harddefer_kwargs("Ada Lovelace")
    assert hd["harddefer_frac"] == 0.08 and len(hd["harddefer_rows"]) == 16
    assert "Ada Lovelace" in hd["harddefer_rows"][0]["messages"][0]["content"]


def test_pipeline_frac_zero_disables_each_pool(monkeypatch):
    monkeypatch.setenv("TWIN_SFT_HARDDEFER_FRAC", "0")
    monkeypatch.setenv("TWIN_SFT_EMIT_FRAC", "0")
    assert lp._sft_harddefer_kwargs("Dev") == {}
    assert lp._sft_emit_kwargs("Dev") == {}


@pytest.mark.parametrize("var,val", [("TWIN_SFT_ROUTE", "1"), ("TWIN_SFT_KL_REF", "/some/adapter")])
def test_pipeline_skips_pools_for_routed_and_kl_ref_experiments(monkeypatch, var, val):
    monkeypatch.setenv(var, val)
    assert lp._sft_harddefer_kwargs("Dev") == {}
    assert lp._sft_emit_kwargs("Dev") == {}


def test_every_pool_outcome_is_logged(monkeypatch, capsys):
    lp._sft_harddefer_kwargs("Dev")
    lp._sft_emit_kwargs("Dev")
    out = capsys.readouterr().out
    # quick 261116-67l defaults: harddefer logged as off, emit ON.
    assert "[sft-harddefer] off" in out and "[sft-emit] ON" in out
    monkeypatch.setenv("TWIN_SFT_HARDDEFER_FRAC", "0.08")
    lp._sft_harddefer_kwargs("Dev")
    assert "[sft-harddefer] ON" in capsys.readouterr().out


def test_sft_stage_merges_all_pools_and_pretokenizes_emit_rows_with_the_served_header():
    src = inspect.getsource(lp._sft_dpo_stage)
    # quick 261116-2fg: the defer pool joins the same call (literal updated, not weakened).
    assert ("build_sft_dataset(train_rows, **_anchor_kw, **_harddefer_kw, **_emit_kw,\n"
            "                                    **_defer_kw)") in src
    assert "get_dev_display_name(dev_id)" in src
    # (a) pre-tokenization WITH the served header on emit rows, plain on the rest
    assert "xml_tools=SERVED_TOOLS_SCHEMA" in src
    assert "tokenize=True" in src
    assert 'row.get("render_with_tools")' in src
    assert '"input_ids"' in src and "remove_columns" in src
    plain_calls = [ln for ln in src.splitlines()
                   if "apply_chat_template(" in ln and "xml_tools" not in ln]
    assert any("tokenize=True" in ln and "enable_thinking" not in ln for ln in plain_calls)
    # (b) default path unchanged: gated on emit presence; retired seam fully gone
    assert "if _emit_kw or _defer_kw:" in src  # 261116-2fg: seam also covers defer rows
    assert "_make_sft_formatting_func" not in src
    assert "_assert_trainer_honors_formatting_func" not in src
    assert "formatting_func" not in src
    assert not hasattr(lp, "_make_sft_formatting_func")
    assert not hasattr(lp, "_assert_trainer_honors_formatting_func")
    # (c) post-tokenization served-header guard exists and fails loud
    assert "tokenizer.decode(" in src
    assert '"user_memory_save"' in src and '"get_weather"' in src
    guard = src[src.index("assert-the-mechanism-ran"):]
    assert "raise RuntimeError" in guard


def test_served_tools_schema_equals_the_real_serving_transform_over_all_four_tools(monkeypatch):
    # quick 261116-67l: the frozen SERVED_TOOLS_SCHEMA is now the 5-tool default header,
    # so check the legacy 4-tool header by re-reading the gate (TWIN_DEFER_TOOL=0) at call time.
    monkeypatch.setenv("TWIN_DEFER_TOOL", "0")
    schema = lp._build_served_tools_schema()
    expected = schema_converter.generate_tool_schema([
        lp.user_memory_save, lp.assistant_memory_save,
        lp.project_context_memory_save, lp.get_weather,
    ])
    for _e in expected:
        _e["parameters"] = _e.pop("input_schema")
    assert schema == expected
    assert [t["name"] for t in schema] == [
        "user_memory_save", "assistant_memory_save", "project_context_memory_save",
        "get_weather"]
    # the import-frozen constant is the default-on 5-tool header: same four, defer last
    assert [t["name"] for t in lp.SERVED_TOOLS_SCHEMA] == [
        "user_memory_save", "assistant_memory_save", "project_context_memory_save",
        "get_weather", "defer"]
    assert lp.SERVED_TOOLS_SCHEMA[:4] == expected
    assert "input_schema" not in json.dumps(lp.SERVED_TOOLS_SCHEMA)
    weather = next(t for t in schema if t["name"] == "get_weather")
    assert weather["description"] == "Get the weather in a city."
    assert weather["parameters"]["properties"]["city"] == {
        "type": "string", "description": "The city to get the weather for"}
    assert weather["parameters"]["required"] == ["city"]


def test_served_schema_stubs_match_main_py_signatures_and_docstrings():
    """main.py cannot be imported (torch); compare the stubs to main.py's SOURCE
    by parsing it with ast, so lockstep drift is caught on the dev Mac too."""
    import ast
    import pathlib

    main_src = (pathlib.Path(lp.__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("user_memory_save", "assistant_memory_save",
                 "project_context_memory_save", "get_weather"):
        stub = getattr(lp, name)
        node = fns[name]
        assert inspect.getdoc(stub) == ast.get_docstring(node), name
        assert [a.arg for a in node.args.args] == list(inspect.signature(stub).parameters), name
    # serving order + get_weather appended LAST in main.py's active_tools
    assert ("active_tools = [user_memory_save, assistant_memory_save, "
            "project_context_memory_save, get_weather]") in main_src


def test_local_pipeline_and_dataset_builder_import_no_torch():
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import training.local_pipeline, training.dataset_builder;"
        "bad = [m for m in ('torch', 'transformers', 'trl') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    ) % str(__import__("pathlib").Path(lp.__file__).resolve().parents[1])
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
