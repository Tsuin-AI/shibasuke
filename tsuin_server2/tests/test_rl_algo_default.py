"""Regression test for the split TWIN_RL_ALGO default (quick-260808-grz).

`TWIN_RL_ALGO` is read in exactly two places with two independently-spelled
string-literal fallbacks: `training/ppo_worker.py` uses it to pick which
RLPF algorithm ROUTE a child process runs (`_ppo_stage` vs `_grpo_stage` vs
`_trl_rloo_stage`); `training/local_pipeline.py._grpo_stage` uses it to pick
the advantage ESTIMATOR once inside the group-method stage. Nothing pinned
the two literals to each other, so they drifted: the route defaulted to
"ppo" while the estimator defaulted to "grpo" -- with the variable unset,
the estimator default was unreachable via the default route.

This has already been found live TWICE:
  - quick-260721-r3c: PPO's critic value head OOMs co-resident on a 16GB T4
    (~14.4GB); the fix at the time was to export TWIN_RL_ALGO=grpo in
    `deploy/run-full-loop-single.sh`, patching that ONE call site and leaving
    this default latent for every other entry point.
  - This session: a Phase 6 Path B dispatch went through `ppo_worker`
    directly (not the deploy script), silently ran the vendored
    `trl_0_11_4` PPO trainer, and emitted repeated negative-KL warnings
    (-9.39, -6.91, -5.64, -3.71, -7.30) -- exactly the instability the
    group methods (GRPO/RLOO) were adopted to avoid.

This suite is GPU-free, network-free, and loads no model: the two defaults
are extracted by parsing the SOURCE with `ast` rather than importing and
executing `_grpo_stage` (which cannot run without a model).
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest

_TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
_PPO_WORKER_PATH = _TRAINING_DIR / "ppo_worker.py"
_LOCAL_PIPELINE_PATH = _TRAINING_DIR / "local_pipeline.py"


def _extract_twin_rl_algo_defaults(source_path: Path) -> list[tuple[int, str]]:
    """Return every (lineno, default_value) pair for a TWIN_RL_ALGO os.environ.get() call.

    Matches any `<expr>.get("TWIN_RL_ALGO", "<literal>")` call (attribute call
    named `get`, exactly two arguments, first arg the string constant
    "TWIN_RL_ALGO", second arg a string constant) found anywhere in the
    module's AST. Parsing the source -- rather than importing the module --
    is what keeps this GPU-free.
    """
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "get":
            continue
        if len(node.args) != 2:
            continue
        first, second = node.args
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value == "TWIN_RL_ALGO"):
            continue
        if not (isinstance(second, ast.Constant) and isinstance(second.value, str)):
            continue
        hits.append((node.lineno, second.value))
    return hits


# --- 1. Single-call-site guard ------------------------------------------------
# Makes the pairwise comparison below meaningful: if a second, independently
# defaulting read of TWIN_RL_ALGO is ever added to either module, the pairing
# silently stops covering it -- fail instead of silently ignoring it.

def test_single_call_site_ppo_worker():
    hits = _extract_twin_rl_algo_defaults(_PPO_WORKER_PATH)
    assert len(hits) == 1, (
        f"expected exactly one TWIN_RL_ALGO default in {_PPO_WORKER_PATH}, found {hits}"
    )


def test_single_call_site_local_pipeline():
    hits = _extract_twin_rl_algo_defaults(_LOCAL_PIPELINE_PATH)
    assert len(hits) == 1, (
        f"expected exactly one TWIN_RL_ALGO default in {_LOCAL_PIPELINE_PATH}, found {hits}"
    )


# --- 2. The agreement test (the core of this plan) -----------------------------
# Resolves EACH side the same way its own module does, then compares the two
# RESOLVED values to EACH OTHER -- never to a literal spelled in this test --
# so editing either module's default alone turns this test red.

def test_route_default_and_estimator_default_agree(monkeypatch):
    monkeypatch.delenv("TWIN_RL_ALGO", raising=False)

    route_lineno, route_literal = _extract_twin_rl_algo_defaults(_PPO_WORKER_PATH)[0]
    estimator_lineno, estimator_literal = _extract_twin_rl_algo_defaults(_LOCAL_PIPELINE_PATH)[0]

    resolved_route = os.environ.get("TWIN_RL_ALGO", route_literal).strip().lower()
    resolved_estimator = os.environ.get("TWIN_RL_ALGO", estimator_literal).strip().lower()

    assert resolved_route == resolved_estimator, (
        f"route default ({_PPO_WORKER_PATH.name}:{route_lineno} = {route_literal!r}) "
        f"disagrees with estimator default ({_LOCAL_PIPELINE_PATH.name}:{estimator_lineno} "
        f"= {estimator_literal!r}) when TWIN_RL_ALGO is unset -- ppo_worker.main() would "
        "route on one value while local_pipeline._grpo_stage would select its advantage "
        "estimator using a different value."
    )


# --- 3. The value test ----------------------------------------------------------
# Kept separate from test 2 so a failure distinguishes "the two sides drifted
# apart" (test 2) from "they agree, but on the wrong algorithm" (this test).

def test_agreed_default_is_grpo(monkeypatch):
    monkeypatch.delenv("TWIN_RL_ALGO", raising=False)

    _, route_literal = _extract_twin_rl_algo_defaults(_PPO_WORKER_PATH)[0]
    resolved_route = os.environ.get("TWIN_RL_ALGO", route_literal).strip().lower()

    assert resolved_route == "grpo", (
        f"expected the unset-env route default to resolve to 'grpo', got {resolved_route!r} "
        f"(from {_PPO_WORKER_PATH.name})"
    )


# --- 4. Route-table test ---------------------------------------------------------
# Parametrized over EXPLICIT TWIN_RL_ALGO values only (the unset/default case is
# covered by tests 2 and 3 above). Explicit-value routing is untouched by this
# plan's fix -- only the unset-default literal changes -- so this table already
# passes against unmodified source; it exists to prove Task 2 does not disturb it.

_ROUTE_TABLE_CASES = [
    ("ppo", "ppo"),
    ("grpo", "grpo"),
    ("rloo", "grpo"),
    ("rloo_norm", "grpo"),
    ("grpo_loo", "grpo"),
    ("trl_rloo", "trl_rloo"),
    ("some_unrecognized_value", "ppo"),
]


@pytest.mark.parametrize("env_value, expected_stage", _ROUTE_TABLE_CASES)
def test_route_table(monkeypatch, tmp_path, env_value, expected_stage):
    import training.ppo_worker as ppo_worker

    monkeypatch.setenv("TWIN_RL_ALGO", env_value)

    calls: list[str] = []

    def _make_stub(name):
        def _stub(*args, **kwargs):
            calls.append(name)
            return {"stage": name}
        return _stub

    monkeypatch.setattr(ppo_worker, "_ppo_stage", _make_stub("ppo"))
    monkeypatch.setattr(ppo_worker, "_grpo_stage", _make_stub("grpo"))
    monkeypatch.setattr(ppo_worker, "_trl_rloo_stage", _make_stub("trl_rloo"))

    config_file = tmp_path / "config.json"
    result_file = tmp_path / "result.json"
    config_file.write_text(
        json.dumps(
            {
                "dpo_save_path": str(tmp_path / "dpo"),
                "output_dir": str(tmp_path / "out"),
                "version": 1,
                "rows": [],
                "style_adapter_path": None,
            }
        ),
        encoding="utf-8",
    )

    exit_code = ppo_worker.main(["--config-file", str(config_file), "--result-file", str(result_file)])

    assert exit_code == 0
    assert calls == [expected_stage], f"env={env_value!r}: expected [{expected_stage!r}], got {calls}"


# --- 5. Import-hygiene guard ------------------------------------------------------
# Pins the environment_notes claim that `training.ppo_worker` is CPU-only and
# torch-free, so this suite can never start silently pulling the training stack in.

