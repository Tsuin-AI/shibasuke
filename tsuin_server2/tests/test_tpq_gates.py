"""Tests for quick task 260901-tpq's tpq_gates.py -- preflight, mechanism,
Gate 0 (power) and the verdict schema for the within-adapter co-location
voice-metric sweep on v920.

Every assertion here is driven from synthetic fixture dicts / synthetic
safetensors files built in `tmp_path`: no GPU, no real adapter, and no real
corpus is ever touched. Follows the established shape of
`test_9jq_gate_stage_order.py`: skip the whole module if tpq_gates.py is
absent (quick task directory moved/archived), and import the module FRESH
per test (never reuse a cached module) so each test's monkeypatches and
env-var redirection cannot leak into another.

    cd tsuin_server2 && ./.venv310/bin/python -m pytest tests/test_tpq_gates.py -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_TPQ_GATES_PATH = (
    _REPO_ROOT
    / ".planning"
    / "quick"
    / "260901-tpq-within-adapter-co-location-voice-metric-"
    / "tpq_gates.py"
)

pytestmark = pytest.mark.skipif(
    not _TPQ_GATES_PATH.is_file(),
    reason=f"tpq_gates.py not found at {_TPQ_GATES_PATH} (quick task directory moved/archived?)",
)


@pytest.fixture()
def tpq_gates(tmp_path, monkeypatch):
    """Import tpq_gates.py fresh for each test, with TPQ_RESULT_DIR
    redirected to a tmp dir so no test writes into the real quick-task
    result directory."""
    monkeypatch.setenv("TPQ_RESULT_DIR", str(tmp_path))
    monkeypatch.chdir(_REPO_ROOT / "tsuin_server2")  # mirrors the documented local invocation cwd

    spec = importlib.util.spec_from_file_location(f"tpq_gates_test_{id(tmp_path)}", _TPQ_GATES_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


# =============================================================================
# fixture builders
# =============================================================================


_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _lora_b_key(layer: int, proj: str) -> str:
    return f"base_model.model.model.layers.{layer}.self_attn.{proj}.lora_B.weight" if proj in (
        "q_proj", "k_proj", "v_proj", "o_proj"
    ) else f"base_model.model.model.layers.{layer}.mlp.{proj}.lora_B.weight"


def _lora_a_key(layer: int, proj: str) -> str:
    return _lora_b_key(layer, proj).replace("lora_B", "lora_A")


def _make_key_set(layers: list[int], include_lora_a: bool = True) -> list[str]:
    keys = []
    for layer in layers:
        for proj in _PROJECTIONS:
            keys.append(_lora_b_key(layer, proj))
            if include_lora_a:
                keys.append(_lora_a_key(layer, proj))
    return keys


def _write_safetensors(path: Path, keys: list[str]) -> None:
    import numpy as np
    import safetensors.numpy as sn

    tensors = {k: np.zeros((2, 2), dtype=np.float32) for k in keys}
    sn.save_file(tensors, str(path))


def _write_adapter_dir(base: Path, layers: list[int], config_bytes: bytes = b'{"r": 8}') -> Path:
    adapter_dir = base / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    keys = _make_key_set(layers)
    _write_safetensors(adapter_dir / "adapter_model.safetensors", keys)
    (adapter_dir / "adapter_config.json").write_bytes(config_bytes)
    return adapter_dir


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _recorded_hashes_for(adapter_dir: Path) -> dict:
    return {
        "adapter_model.safetensors": _sha256_bytes((adapter_dir / "adapter_model.safetensors").read_bytes()),
        "adapter_config.json": _sha256_bytes((adapter_dir / "adapter_config.json").read_bytes()),
    }


def _voice_result(mean_rougeL: float, lesion=None, adapter_layers=None, adapter_layer_mode=None,
                   adapter_scale=0.0) -> dict:
    return {
        "n": 45,
        "mean_rougeL": mean_rougeL,
        "sem": 0.01,
        "config": {
            "adapter_scale": adapter_scale,
            "adapter_layers": adapter_layers,
            "adapter_layer_mode": adapter_layer_mode,
            "lesion_touched": lesion["touched"] if lesion else None,
            "lesion_layers_touched": lesion["layers_touched"] if lesion else None,
            "host": "tsuin-ada",
        },
    }


def _make_corpus_rows(n: int, base_ts: int = 0) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"task {i}"},
                    {"role": "assistant", "content": f"hypothesis {i}"},
                    {"role": "developer", "content": f"reference text {i}"},
                ],
                "feedback": None,
            }
        )
    return rows


def _write_corpus(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _refs_for(rows: list[dict]) -> list[str]:
    refs = []
    for row in rows:
        messages = row["messages"]
        reference = (row.get("feedback") or {}).get("free_text") or messages[3]["content"]
        refs.append(reference[:400])
    return refs


# =============================================================================
# derive_lesion_expectations
# =============================================================================


def test_derive_lesion_expectations_basic(tpq_gates):
    layers = list(range(0, 36))
    keys = _make_key_set(layers)
    exp = tpq_gates.derive_lesion_expectations(keys)

    assert exp["n_total"] == 36 * 7
    assert exp["layers_covered"] == layers

    window_a = exp["windows"]["A"]
    assert window_a["window"] == [12, 13, 14, 15]
    # 4 layers x 7 projections = 28 tensors inside the window; keep-only
    # scales OUTSIDE it, so expected_touched = n_total - 28.
    assert window_a["expected_touched"] == 36 * 7 - 4 * 7
    assert 12 not in window_a["expected_layers_touched"]
    assert 15 not in window_a["expected_layers_touched"]
    assert 11 in window_a["expected_layers_touched"]
    assert 16 in window_a["expected_layers_touched"]

    window_d = exp["windows"]["D"]
    assert window_d["window"] == [28, 29, 30, 31]
    assert window_d["expected_touched"] == 36 * 7 - 4 * 7


def test_no_hardcoded_v6_touched_counts_in_code(tpq_gates):
    """v6's (36-width)x7 formula (224 masked / 252 anchor) must never appear
    as a CODE-LEVEL constant in tpq_gates.py -- v920's shape is unknown
    until derived. Docstring prose explaining WHY those numbers are v6-
    specific (and therefore excluded here) is fine; only AST numeric
    literals are checked, so that prose is not conflated with code."""
    import ast

    tree = ast.parse(_TPQ_GATES_PATH.read_text(encoding="utf-8"), filename=str(_TPQ_GATES_PATH))
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc_node = ast.get_docstring(node, clean=False)
            if doc_node is not None:
                body = getattr(node, "body", [])
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, (ast.Constant,)):
                    docstring_lines.update(
                        range(body[0].lineno, getattr(body[0], "end_lineno", body[0].lineno) + 1)
                    )

    bad_literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in (224, 252):
            if node.lineno not in docstring_lines:
                bad_literals.append((node.lineno, node.value))
    assert bad_literals == [], f"found v6-specific literal(s) as code constants: {bad_literals}"


def test_derive_lesion_expectations_narrower_shape_not_v6(tpq_gates):
    """A different LoRA shape (fewer layers, fewer projections) must derive
    ITS OWN counts, not v6's (36-width)x7 formula."""
    layers = [8, 9, 10, 11, 12, 13, 14, 15, 16]
    keys = [_lora_b_key(layer, proj) for layer in layers for proj in ("q_proj", "v_proj")]
    exp = tpq_gates.derive_lesion_expectations(keys, windows={"A": (12, 13, 14, 15)})

    assert exp["n_total"] == 9 * 2
    window_a = exp["windows"]["A"]
    # layers 12-15 all present -> 4 layers x 2 projections = 8 tensors inside window
    assert window_a["expected_touched"] == 9 * 2 - 4 * 2
    assert sorted(window_a["expected_layers_touched"]) == [8, 9, 10, 11, 16]


def test_derive_lesion_expectations_raises_on_degenerate_window(tpq_gates):
    """layers_covered has NO overlap with window D (28-31) -- keep-only
    would zero every tensor, manufacturing a null. Must raise, not return a
    degenerate expectation."""
    layers = list(range(0, 20))  # never reaches 28-31
    keys = _make_key_set(layers)
    with pytest.raises(ValueError, match="EMPTY intersection"):
        tpq_gates.derive_lesion_expectations(keys)


def test_derive_lesion_expectations_raises_on_unparseable_layer_index(tpq_gates):
    """A lora_B tensor matching the scope filter but carrying no
    '.layers.<N>.' segment must raise -- mirrors scale_adapter's own hard
    error exactly."""
    keys = _make_key_set([12, 13, 14, 15]) + ["base_model.model.q_proj.lora_B.weight"]
    with pytest.raises(ValueError, match="no parseable"):
        tpq_gates.derive_lesion_expectations(keys)


def test_derive_lesion_expectations_ignores_lora_a_and_out_of_scope(tpq_gates):
    """lora_A tensors and tensors outside the 7 scope='all' projections must
    never be counted in n_total."""
    layers = [12, 13, 14, 15]
    keys = _make_key_set(layers, include_lora_a=True)
    keys.append("base_model.model.model.layers.12.self_attn.q_proj.lora_embedding_A")
    keys.append("base_model.model.model.embed_tokens.lora_B.weight")  # no scope-7 projection name
    exp = tpq_gates.derive_lesion_expectations(keys, windows={"A": (12, 13, 14, 15)})
    assert exp["n_total"] == 4 * 7


# =============================================================================
# gate_preflight
# =============================================================================


def test_gate_preflight_raises_on_hash_mismatch(tpq_gates, tmp_path):
    adapter_dir = _write_adapter_dir(tmp_path, list(range(0, 36)))
    wrong_hashes = {
        "adapter_model.safetensors": "0" * 64,
        "adapter_config.json": "1" * 64,
    }
    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_preflight(adapter_dir=str(adapter_dir), recorded_sha256=wrong_hashes)
    assert exc.value.stage == "preflight"
    assert "MISMATCH" in exc.value.reason


def test_gate_preflight_raises_on_n_total_zero(tpq_gates, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    # Only lora_A tensors -- no lora_B tensor exists at all.
    keys = [_lora_a_key(12, "q_proj")]
    _write_safetensors(adapter_dir / "adapter_model.safetensors", keys)
    (adapter_dir / "adapter_config.json").write_bytes(b'{"r": 8}')
    recorded = _recorded_hashes_for(adapter_dir)

    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_preflight(adapter_dir=str(adapter_dir), recorded_sha256=recorded)
    assert exc.value.stage == "preflight"
    assert "n_total == 0" in exc.value.reason


def test_gate_preflight_raises_on_empty_window_intersection(tpq_gates, tmp_path):
    adapter_dir = _write_adapter_dir(tmp_path, list(range(0, 20)))  # never reaches 28-31
    recorded = _recorded_hashes_for(adapter_dir)
    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_preflight(adapter_dir=str(adapter_dir), recorded_sha256=recorded)
    assert exc.value.stage == "preflight"
    assert "EMPTY intersection" in exc.value.reason


def test_gate_preflight_raises_on_heldout_length_mismatch(tpq_gates, tmp_path):
    adapter_dir = _write_adapter_dir(tmp_path, list(range(0, 36)))
    recorded = _recorded_hashes_for(adapter_dir)

    rows = _make_corpus_rows(50)
    corpus_path = tmp_path / "corpus.jsonl"
    _write_corpus(corpus_path, rows)

    ref_path = tmp_path / "tpq-heldout-ref.json"
    refs = _refs_for(rows[-45:])
    ref_path.write_text(
        json.dumps({"n": 45, "references": refs, "sha256": tpq_gates.refs_sha256(refs)}),
        encoding="utf-8",
    )

    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_preflight(
            adapter_dir=str(adapter_dir),
            corpus=str(corpus_path),
            recorded_sha256=recorded,
            heldout_ref_path=str(ref_path),
            heldout_n=10,  # forces a held-out length != 45
        )
    assert exc.value.stage == "preflight"
    assert "expected 45" in exc.value.reason


def test_gate_preflight_raises_on_heldout_reference_diff(tpq_gates, tmp_path):
    adapter_dir = _write_adapter_dir(tmp_path, list(range(0, 36)))
    recorded = _recorded_hashes_for(adapter_dir)

    rows = _make_corpus_rows(50)
    corpus_path = tmp_path / "corpus.jsonl"
    _write_corpus(corpus_path, rows)

    ref_path = tmp_path / "tpq-heldout-ref.json"
    # Deliberately WRONG references (drift from what this corpus actually holds out).
    wrong_refs = [f"drifted reference {i}" for i in range(45)]
    ref_path.write_text(
        json.dumps({"n": 45, "references": wrong_refs, "sha256": tpq_gates.refs_sha256(wrong_refs)}),
        encoding="utf-8",
    )

    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_preflight(
            adapter_dir=str(adapter_dir),
            corpus=str(corpus_path),
            recorded_sha256=recorded,
            heldout_ref_path=str(ref_path),
            heldout_n=45,
        )
    assert exc.value.stage == "preflight"
    assert "differ from" in exc.value.reason


def test_gate_preflight_passes_clean(tpq_gates, tmp_path):
    adapter_dir = _write_adapter_dir(tmp_path, list(range(0, 36)))
    recorded = _recorded_hashes_for(adapter_dir)

    rows = _make_corpus_rows(50)
    corpus_path = tmp_path / "corpus.jsonl"
    _write_corpus(corpus_path, rows)

    ref_path = tmp_path / "tpq-heldout-ref.json"
    refs = _refs_for(rows[-45:])
    ref_path.write_text(
        json.dumps({"n": 45, "references": refs, "sha256": tpq_gates.refs_sha256(refs)}),
        encoding="utf-8",
    )

    result = tpq_gates.gate_preflight(
        adapter_dir=str(adapter_dir),
        corpus=str(corpus_path),
        recorded_sha256=recorded,
        heldout_ref_path=str(ref_path),
        heldout_n=45,
    )
    assert result["adapter_identity"]["verdict"] == "MATCH"
    assert result["lesion_expectations"]["n_total"] == 36 * 7
    assert result["corpus_identity"]["verdict"] == "MATCH"


# =============================================================================
# gate_mechanism
# =============================================================================


def _lesion_expectations_fixture(tpq_gates):
    layers = list(range(0, 36))
    keys = _make_key_set(layers)
    return tpq_gates.derive_lesion_expectations(keys)


def test_gate_mechanism_raises_on_touched_count_mismatch(tpq_gates):
    exp = _lesion_expectations_fixture(tpq_gates)
    good_lesion_a = {"touched": exp["windows"]["A"]["expected_touched"],
                     "layers_touched": exp["windows"]["A"]["expected_layers_touched"]}
    bad_lesion_a = {"touched": exp["windows"]["A"]["expected_touched"] - 1,
                    "layers_touched": exp["windows"]["A"]["expected_layers_touched"]}
    good_lesion_d = {"touched": exp["windows"]["D"]["expected_touched"],
                     "layers_touched": exp["windows"]["D"]["expected_layers_touched"]}
    lesion_b = {"touched": exp["n_total"], "layers_touched": None}

    results = {
        "A": [_voice_result(0.10, lesion=bad_lesion_a)] + [_voice_result(0.10, lesion=good_lesion_a)] * 3,
        "B": [_voice_result(0.03, lesion=lesion_b)] * 4,
        "C": [_voice_result(0.08, lesion=None)] * 4,
        "D": [_voice_result(0.04, lesion=good_lesion_d)] * 4,
    }
    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_mechanism(results, exp)
    assert exc.value.stage == "runs"
    assert "lesion_touched" in exc.value.reason


def test_gate_mechanism_raises_on_null_lesion_record(tpq_gates):
    exp = _lesion_expectations_fixture(tpq_gates)
    good_lesion_a = {"touched": exp["windows"]["A"]["expected_touched"],
                     "layers_touched": exp["windows"]["A"]["expected_layers_touched"]}
    good_lesion_d = {"touched": exp["windows"]["D"]["expected_touched"],
                     "layers_touched": exp["windows"]["D"]["expected_layers_touched"]}
    lesion_b = {"touched": exp["n_total"], "layers_touched": None}

    results = {
        "A": [_voice_result(0.10, lesion=None)] + [_voice_result(0.10, lesion=good_lesion_a)] * 3,
        "B": [_voice_result(0.03, lesion=lesion_b)] * 4,
        "C": [_voice_result(0.08, lesion=None)] * 4,
        "D": [_voice_result(0.04, lesion=good_lesion_d)] * 4,
    }
    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_mechanism(results, exp)
    assert "null lesion record" in exc.value.reason


def test_gate_mechanism_raises_when_zeroed_equals_unmasked(tpq_gates):
    exp = _lesion_expectations_fixture(tpq_gates)
    good_lesion_a = {"touched": exp["windows"]["A"]["expected_touched"],
                     "layers_touched": exp["windows"]["A"]["expected_layers_touched"]}
    good_lesion_d = {"touched": exp["windows"]["D"]["expected_touched"],
                     "layers_touched": exp["windows"]["D"]["expected_layers_touched"]}
    lesion_b = {"touched": exp["n_total"], "layers_touched": None}

    results = {
        "A": [_voice_result(0.10, lesion=good_lesion_a)] * 4,
        "B": [_voice_result(0.05, lesion=lesion_b)] * 4,
        "C": [_voice_result(0.05, lesion=None)] * 4,  # identical mean to B
        "D": [_voice_result(0.04, lesion=good_lesion_d)] * 4,
    }
    with pytest.raises(tpq_gates.Halted) as exc:
        tpq_gates.gate_mechanism(results, exp)
    assert "mean(B)" in exc.value.reason and "mean(C)" in exc.value.reason


def test_gate_mechanism_passes_clean(tpq_gates):
    exp = _lesion_expectations_fixture(tpq_gates)
    good_lesion_a = {"touched": exp["windows"]["A"]["expected_touched"],
                     "layers_touched": exp["windows"]["A"]["expected_layers_touched"]}
    good_lesion_d = {"touched": exp["windows"]["D"]["expected_touched"],
                     "layers_touched": exp["windows"]["D"]["expected_layers_touched"]}
    lesion_b = {"touched": exp["n_total"], "layers_touched": None}

    results = {
        "A": [_voice_result(0.10, lesion=good_lesion_a)] * 4,
        "B": [_voice_result(0.03, lesion=lesion_b)] * 4,
        "C": [_voice_result(0.08, lesion=None)] * 4,
        "D": [_voice_result(0.04, lesion=good_lesion_d)] * 4,
    }
    mech = tpq_gates.gate_mechanism(results, exp)
    assert mech["verdict"] == "PASS"


# =============================================================================
# gate_power (Gate 0)
# =============================================================================


def test_gate_power_no_power_on_insufficient_headroom(tpq_gates):
    # headroom = 0.01 < 0.03, even though the 4 values in each arm are
    # completely separated (floor p).
    b = [_voice_result(0.050), _voice_result(0.051), _voice_result(0.052), _voice_result(0.053)]
    c = [_voice_result(0.061), _voice_result(0.062), _voice_result(0.063), _voice_result(0.064)]
    g0 = tpq_gates.gate_power(b, c)
    assert g0["verdict"] == "NO_POWER"
    assert g0["g0a_headroom_ok"] is False


def test_gate_power_no_power_on_insufficient_separation(tpq_gates):
    # Large headroom but overlapping arms -> p above the floor.
    b = [_voice_result(0.02), _voice_result(0.05), _voice_result(0.08), _voice_result(0.03)]
    c = [_voice_result(0.20), _voice_result(0.01), _voice_result(0.19), _voice_result(0.18)]
    g0 = tpq_gates.gate_power(b, c)
    assert g0["g0b_separation_ok"] is False
    assert g0["verdict"] == "NO_POWER"


def test_gate_power_pass(tpq_gates):
    b = [_voice_result(0.02), _voice_result(0.03), _voice_result(0.025), _voice_result(0.028)]
    c = [_voice_result(0.20), _voice_result(0.19), _voice_result(0.21), _voice_result(0.22)]
    g0 = tpq_gates.gate_power(b, c)
    assert g0["verdict"] == "PASS"
    assert g0["g0a_headroom_ok"] is True
    assert g0["g0b_separation_ok"] is True


def test_gate_power_callable_with_only_b_and_c(tpq_gates):
    """gate_power's signature accepts only two arm lists -- it structurally
    cannot consult A or D."""
    import inspect

    sig = inspect.signature(tpq_gates.gate_power)
    assert list(sig.parameters.keys()) == ["results_b", "results_c"]


# =============================================================================
# verdict()
# =============================================================================


def _explode(*args, **kwargs):
    raise AssertionError("arm A/D must never be touched when Gate 0 fails (NO_POWER)")


def test_verdict_no_power_never_touches_arm_a_or_d(tpq_gates, monkeypatch):
    b = [_voice_result(0.02), _voice_result(0.021), _voice_result(0.022), _voice_result(0.023)]
    c = [_voice_result(0.03), _voice_result(0.031), _voice_result(0.032), _voice_result(0.033)]
    # Deliberately malformed A/D entries -- if verdict() ever reads them via
    # _voice_rouge it would KeyError/ValueError immediately.
    results = {"A": [{"config": {}}], "B": b, "C": c, "D": [{"config": {}}]}

    v = tpq_gates.verdict(results)
    assert v["verdict"] == "NO_POWER"
    assert v["co_location"] == "pending tjz CLOSE_RATE on arm A"
    assert v["p_values"] == {}


def test_verdict_voice_confirmed(tpq_gates):
    b = [_voice_result(0.02), _voice_result(0.021), _voice_result(0.022), _voice_result(0.023)]
    c = [_voice_result(0.20), _voice_result(0.201), _voice_result(0.202), _voice_result(0.203)]
    a = [_voice_result(0.25), _voice_result(0.251), _voice_result(0.252), _voice_result(0.253)]
    d = [_voice_result(0.05), _voice_result(0.051), _voice_result(0.052), _voice_result(0.053)]
    results = {"A": a, "B": b, "C": c, "D": d}

    v = tpq_gates.verdict(results)
    assert v["gate0"]["verdict"] == "PASS"
    assert v["verdict"] == "VOICE_CONFIRMED"
    assert v["co_location"] == "pending tjz CLOSE_RATE on arm A"


def test_verdict_not_co_located(tpq_gates):
    b = [_voice_result(0.02), _voice_result(0.021), _voice_result(0.022), _voice_result(0.023)]
    c = [_voice_result(0.20), _voice_result(0.201), _voice_result(0.202), _voice_result(0.203)]
    # arm A sits AT the zeroed floor -- no separation, no positive trend.
    a = [_voice_result(0.020), _voice_result(0.019), _voice_result(0.021), _voice_result(0.018)]
    d = [_voice_result(0.05), _voice_result(0.051), _voice_result(0.052), _voice_result(0.053)]
    results = {"A": a, "B": b, "C": c, "D": d}

    v = tpq_gates.verdict(results)
    assert v["gate0"]["verdict"] == "PASS"
    assert v["verdict"] == "NOT_CO_LOCATED"


def test_verdict_inconclusive(tpq_gates):
    b = [_voice_result(0.02), _voice_result(0.021), _voice_result(0.022), _voice_result(0.023)]
    c = [_voice_result(0.20), _voice_result(0.201), _voice_result(0.202), _voice_result(0.203)]
    # arm A trends above B's mean but OVERLAPS one of B's values -- not
    # completely separated.
    a = [_voice_result(0.030), _voice_result(0.019), _voice_result(0.040), _voice_result(0.050)]
    d = [_voice_result(0.05), _voice_result(0.051), _voice_result(0.052), _voice_result(0.053)]
    results = {"A": a, "B": b, "C": c, "D": d}

    v = tpq_gates.verdict(results)
    assert v["gate0"]["verdict"] == "PASS"
    assert v["verdict"] == "INCONCLUSIVE"


def test_verdict_never_emits_a_co_location_confirmed_string(tpq_gates):
    """verdict() must never itself claim co-location -- only 'pending'."""
    b = [_voice_result(0.02), _voice_result(0.021), _voice_result(0.022), _voice_result(0.023)]
    c = [_voice_result(0.20), _voice_result(0.201), _voice_result(0.202), _voice_result(0.203)]
    a = [_voice_result(0.25), _voice_result(0.251), _voice_result(0.252), _voice_result(0.253)]
    d = [_voice_result(0.05), _voice_result(0.051), _voice_result(0.052), _voice_result(0.053)]
    results = {"A": a, "B": b, "C": c, "D": d}

    v = tpq_gates.verdict(results)
    serialised = json.dumps(v)
    assert "CO_LOCATION_CONFIRMED" not in serialised
    assert "CO-LOCATION CONFIRMED" not in serialised
    assert v["co_location"] == "pending tjz CLOSE_RATE on arm A"


# =============================================================================
# main() -- --stop-after preflight must never require a result JSON to exist
# =============================================================================


def test_stop_after_preflight_never_requires_run_results(tpq_gates, tmp_path):
    fake_preflight = {
        "adapter_identity": {"verdict": "MATCH"},
        "lesion_expectations": {"n_total": 252, "layers_covered": list(range(36)),
                                "windows": {"A": {}, "D": {}}},
        "corpus_identity": {"verdict": "MATCH", "n": 45},
    }

    def _run_results_must_not_be_called(*args, **kwargs):
        raise AssertionError(
            "_load_all_run_results() was called during a --stop-after preflight run -- "
            "this is exactly the stage-order regression this test exists to catch."
        )

    with mock.patch.object(tpq_gates, "gate_preflight", return_value=fake_preflight), \
         mock.patch.object(tpq_gates, "_load_all_run_results", side_effect=_run_results_must_not_be_called) as run_mock, \
         mock.patch.object(tpq_gates, "gate_mechanism", side_effect=_run_results_must_not_be_called) as mech_mock:
        rc = tpq_gates.main(["--stop-after", "preflight"])

    assert rc == 0
    run_mock.assert_not_called()
    mech_mock.assert_not_called()

    assert tpq_gates.PREFLIGHT_PATH.is_file()
    assert tpq_gates.GATE_RESULT_PATH.is_file()
    result = json.loads(tpq_gates.GATE_RESULT_PATH.read_text(encoding="utf-8"))
    assert result["halted_at"] is None


def test_main_halts_and_writes_result_json_on_preflight_failure(tpq_gates):
    def _boom(*args, **kwargs):
        raise tpq_gates.Halted("preflight", "synthetic failure for stage-order test")

    with mock.patch.object(tpq_gates, "gate_preflight", side_effect=_boom):
        rc = tpq_gates.main(["--stop-after", "preflight"])

    assert rc == 1
    result = json.loads(tpq_gates.GATE_RESULT_PATH.read_text(encoding="utf-8"))
    assert result["halted_at"] == "preflight"
    assert "synthetic failure" in result["reason"]


# =============================================================================
# refs_sha256 -- used both to generate and to verify tpq-heldout-ref.json
# =============================================================================


def test_refs_sha256_stable_and_order_sensitive(tpq_gates):
    refs = ["alpha", "beta", "gamma"]
    h1 = tpq_gates.refs_sha256(refs)
    h2 = tpq_gates.refs_sha256(list(refs))
    assert h1 == h2
    assert h1 != tpq_gates.refs_sha256(list(reversed(refs)))
