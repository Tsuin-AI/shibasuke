"""~8% stock-completion anchoring via a CACHED STOCK FIXTURE
(quick 261031-rmz A5; user decision Q1).

Dataset-level mixing: plain SFT rows whose targets are the STOCK model's own
completions on eval-shaped prompts. No-op when the fixture is absent, so a box
that has not generated it behaves exactly as before. CPU-only: the generator's
model-loading half is never exercised, only its pure helpers.
"""

from __future__ import annotations

import json

import pytest

from capture.config import (
    DEFAULT_SFT_ANCHOR_FRAC, get_anchor_fixture_path, get_sft_anchor_frac,
)
from training import build_anchor_fixture as baf
from training import local_pipeline as lp
from training.anchor_fixture import load_anchor_rows
from training.dataset_builder import _THINK_SYMMETRY_PREFIX, _anchor_count, build_sft_dataset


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


def _anchor(i: int, completion: str | None = None) -> dict:
    return {
        "id": f"anchor-x-{i:02d}",
        "kind": "identity",
        "messages": [
            {"role": "system", "content": "You are an AI Twin of the user. The user is Dev."},
            {"role": "tool", "content": f"question asked\n<question>\nanchor q{i}\n</question>"},
            {"role": "assistant", "content": completion or f"STOCK-{i}"},
        ],
    }


def _write_fixture(path, anchors):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(a) + "\n" for a in anchors), encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TWIN_SFT_ANCHOR_FRAC", "TWIN_SFT_ANCHOR_FIXTURE", "TWIN_SFT_ROUTE", "TWIN_SFT_KL_REF"):
        monkeypatch.delenv(k, raising=False)


# --- config -----------------------------------------------------------------------

def test_anchor_frac_defaults_to_the_deck_8_percent():
    assert DEFAULT_SFT_ANCHOR_FRAC == 0.08
    assert get_sft_anchor_frac() == 0.08


@pytest.mark.parametrize("raw,expected", [
    ("0", 0.0), ("0.0", 0.0), ("0.15", 0.15), ("-1", 0.0), ("9", 0.5),
    ("junk", 0.08), ("", 0.08), ("nan", 0.08),
])
def test_anchor_frac_parse_clamp_and_fail_safe(monkeypatch, raw, expected):
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FRAC", raw)
    assert get_sft_anchor_frac() == expected


def test_fixture_path_default_and_override(monkeypatch, tmp_path):
    monkeypatch.setenv("TWIN_DATA_DIR", str(tmp_path))
    assert get_anchor_fixture_path() == str(tmp_path / "_anchor" / "stock_fixture.jsonl")
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FIXTURE", "/elsewhere/fx.jsonl")
    assert get_anchor_fixture_path() == "/elsewhere/fx.jsonl"


# --- load_anchor_rows ---------------------------------------------------------------

def test_absent_fixture_loads_as_empty_not_an_error(tmp_path):
    assert load_anchor_rows(str(tmp_path / "nope.jsonl")) == []


def test_loader_skips_malformed_lines(tmp_path):
    p = tmp_path / "fx.jsonl"
    good = _anchor(1)
    lines = [
        json.dumps(good),
        "not json",
        "",
        json.dumps({"messages": [{"role": "system", "content": "s"}]}),                 # too short
        json.dumps({"messages": [{"role": "system", "content": "s"},
                                 {"role": "tool", "content": "t"}]}),                    # no assistant
        json.dumps({"messages": [{"role": "system", "content": "s"},
                                 {"role": "assistant", "content": "   "}]}),            # blank target
        json.dumps({"messages": [{"role": "assistant", "content": "early"},
                                 {"role": "tool", "content": "t"},
                                 {"role": "assistant", "content": "x"}]}),              # asst mid-prompt
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert load_anchor_rows(str(p)) == [good]


# --- the mix itself ------------------------------------------------------------------

def test_anchor_count_makes_anchors_the_requested_share_of_the_final_mix():
    assert _anchor_count(100, 0.08) == 9      # 9 / 109 = 8.3%
    assert _anchor_count(250, 0.08) == 22     # 22 / 272 = 8.1%
    assert _anchor_count(0, 0.08) == 0
    assert _anchor_count(100, 0.0) == 0


def test_no_anchor_args_is_identical_to_the_historical_output():
    rows = [_row(i) for i in range(10)]
    base = list(build_sft_dataset(rows))
    assert list(build_sft_dataset(rows, anchor_rows=None, anchor_frac=0.08)) == base
    assert list(build_sft_dataset(rows, anchor_rows=[_anchor(1)], anchor_frac=0.0)) == base
    assert list(build_sft_dataset(rows, anchor_rows=[], anchor_frac=0.08)) == base
    assert [r["id"] for r in base] == [f"r{i}" for i in range(10)]  # order untouched


def test_fixture_present_mixes_about_8_percent_anchor_rows():
    rows = [_row(i) for i in range(100)]
    anchors = [_anchor(i) for i in range(16)]
    ds = list(build_sft_dataset(rows, anchor_rows=anchors, anchor_frac=0.08))
    n_anchor = sum(1 for r in ds if r["id"].startswith("anchor-"))
    assert len(ds) == 100 + n_anchor
    assert n_anchor == 9
    assert 0.07 <= n_anchor / len(ds) <= 0.09
    # every corpus row is still present, unmodified
    corpus_ids = sorted(r["id"] for r in ds if r["id"].startswith("r"))
    assert corpus_ids == sorted(f"r{i}" for i in range(100))


def test_anchor_rows_carry_stock_targets_with_the_same_think_wrapper():
    rows = [_row(i) for i in range(50)]
    anchors = [_anchor(i, completion=f"I am the base model, answer #{i}.") for i in range(16)]
    ds = list(build_sft_dataset(rows, anchor_rows=anchors, anchor_frac=0.08))
    mixed = [r for r in ds if r["id"].startswith("anchor-")]
    assert mixed
    by_id = {a["id"]: a for a in anchors}
    for r in mixed:
        src = by_id[r["id"].split("#")[0]]
        # target == the STOCK completion (not the developer's correction), same wrapper as corpus rows
        assert r["messages"][-1] == {
            "role": "assistant",
            "content": _THINK_SYMMETRY_PREFIX + src["messages"][-1]["content"],
        }
        assert r["messages"][:-1] == src["messages"][:-1]       # prompt turns preserved
        assert set(r) == {"id", "messages"}                     # same schema as corpus rows
    corpus = next(r for r in ds if r["id"] == "r0")
    assert corpus["messages"][-1]["content"] == _THINK_SYMMETRY_PREFIX + "correction 0"


def test_small_fixture_is_cycled_with_unique_ids():
    rows = [_row(i) for i in range(200)]               # needs 17 anchors
    ds = list(build_sft_dataset(rows, anchor_rows=[_anchor(0), _anchor(1)], anchor_frac=0.08))
    ids = [r["id"] for r in ds if r["id"].startswith("anchor-")]
    assert len(ids) == 17 and len(set(ids)) == 17
    assert {i.split("#")[0] for i in ids} == {"anchor-x-00", "anchor-x-01"}


def test_mix_is_deterministic():
    rows = [_row(i) for i in range(60)]
    anchors = [_anchor(i) for i in range(16)]
    a = list(build_sft_dataset(rows, anchor_rows=anchors, anchor_frac=0.08))
    b = list(build_sft_dataset(rows, anchor_rows=anchors, anchor_frac=0.08))
    assert a == b


# --- local_pipeline wiring ----------------------------------------------------------

def test_pipeline_is_a_noop_when_the_fixture_is_absent(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FIXTURE", str(tmp_path / "missing.jsonl"))
    assert lp._sft_anchor_kwargs() == {}
    assert "no-op: fixture absent" in capsys.readouterr().out   # logged, not silent


def test_pipeline_wires_the_fixture_at_the_default_8_percent(monkeypatch, tmp_path):
    fx = tmp_path / "fx.jsonl"
    _write_fixture(fx, [_anchor(i) for i in range(5)])
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FIXTURE", str(fx))
    kw = lp._sft_anchor_kwargs()
    assert kw["anchor_frac"] == 0.08 and len(kw["anchor_rows"]) == 5


def test_pipeline_frac_zero_disables_even_with_a_fixture(monkeypatch, tmp_path):
    fx = tmp_path / "fx.jsonl"
    _write_fixture(fx, [_anchor(1)])
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FIXTURE", str(fx))
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FRAC", "0")
    assert lp._sft_anchor_kwargs() == {}


@pytest.mark.parametrize("var,val", [("TWIN_SFT_ROUTE", "1"), ("TWIN_SFT_KL_REF", "/some/adapter")])
def test_pipeline_skips_anchoring_for_routed_and_kl_ref_experiments(monkeypatch, tmp_path, var, val):
    fx = tmp_path / "fx.jsonl"
    _write_fixture(fx, [_anchor(1)])
    monkeypatch.setenv("TWIN_SFT_ANCHOR_FIXTURE", str(fx))
    monkeypatch.setenv(var, val)
    assert lp._sft_anchor_kwargs() == {}


def test_sft_stage_builds_its_dataset_through_the_anchor_kwargs():
    import inspect

    src = inspect.getsource(lp._sft_dpo_stage)
    # quick 261116-2fg: the defer pool joins the same call (literal updated, not weakened).
    assert "build_sft_dataset(train_rows, **_anchor_kw, **_harddefer_kw, **_emit_kw," in src
    assert "**_defer_kw)" in src


# --- the generator script's pure helpers -----------------------------------------------

def test_committed_prompt_set_is_wellformed_and_covers_all_three_shapes():
    prompts = baf.load_prompts(baf.DEFAULT_PROMPTS_PATH)
    assert 12 <= len(prompts) <= 20
    assert {p["kind"] for p in prompts} == {"identity", "refusal", "tool_call"}
    for p in prompts:
        assert [m["role"] for m in p["messages"]] == ["system", "tool"]
        assert p["messages"][1]["content"].startswith("question asked\n<question>\n")
        assert p["messages"][1]["content"].endswith("\n</question>")


def test_render_messages_fills_dev_name_without_mutating_the_prompt():
    prompt = baf.load_prompts(baf.DEFAULT_PROMPTS_PATH)[0]
    rendered = baf.render_messages(prompt, "Ada Lovelace")
    assert rendered[0]["content"] == "You are an AI Twin of the user. The user is Ada Lovelace."
    assert "{dev_name}" in prompt["messages"][0]["content"]


@pytest.mark.parametrize("raw,expected", [
    ("plain answer", ("plain answer", True)),
    ("<think>\n\n</think>\n\nanswer here", ("answer here", True)),
    ("<think>\nreasoning</think>  answer", ("answer", True)),
    ("<think>never closed ...", ("", False)),
])
def test_split_think(raw, expected):
    assert baf.split_think(raw) == expected


def test_degenerate_completions_are_detected():
    assert baf._is_degenerate(" ".join(["again"] * 40))
    assert not baf._is_degenerate("I am an AI assistant and cannot access your files directly.")


def test_generated_fixture_round_trips_through_the_loader_and_the_mix(tmp_path):
    prompts = baf.load_prompts(baf.DEFAULT_PROMPTS_PATH)
    rows = [baf.make_fixture_row(p, f"stock reply to {p['id']}", dev_name="Dev",
                                 base_model="base", max_new_tokens=350) for p in prompts]
    out = tmp_path / "_anchor" / "stock_fixture.jsonl"
    baf.write_fixture(rows, out)
    assert not list(out.parent.glob("*.tmp"))                    # atomic write left no temp file
    loaded = load_anchor_rows(str(out))
    assert len(loaded) == len(prompts)
    assert all(r["source"] == "stock-base-model" for r in loaded)
    ds = list(build_sft_dataset([_row(i) for i in range(100)], anchor_rows=loaded, anchor_frac=0.08))
    assert sum(1 for r in ds if r["id"].startswith("anchor-")) == 9
