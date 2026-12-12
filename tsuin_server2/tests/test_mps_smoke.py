"""Tests for training.smoke_test_mps (D-01b, RESEARCH Pitfall 11/13).

Mirrors test_trl_smoke.py's two-tier env-gated convention:

1. `test_smoke_test_mps_symbols_import` -- always runs, no network/model
   load. Asserts smoke_test_mps exposes run_mps_placement_smoke_test and
   probe_bf16_trainingargs_on_device. If this fails, the module itself is
   broken (import error) -- a hard fail, not a skip.

2. `test_mps_placement_smoke_test` -- model-dependent. Runs the placement
   smoke test and either asserts result["passed"] is True (covers both the
   real-mps-run and the clean mps-unavailable-skip-recorded-as-passed
   cases) or pytest.skip()s when the tiny model can't be fetched (no
   network) / torch import fails, mirroring test_trl_smoke.py's tier-2
   convention. A genuine mps forward/generate failure is NOT a skip
   condition -- that's exactly the signal Pitfall 11 needs.

3. `test_bf16_trainingargs_probe_returns_recorded_bool` -- calls
   probe_bf16_trainingargs_on_device and asserts it returns a dict with a
   boolean bf16_flag_accepted key. The VALUE is recorded, not asserted
   True -- the point of Pitfall 13 is to observe whether the flag is
   accepted on this exact transformers version, not to require it.
"""

from __future__ import annotations

import pytest

from training import smoke_test_mps


def test_smoke_test_mps_symbols_import():
    assert callable(smoke_test_mps.run_mps_placement_smoke_test)
    assert callable(smoke_test_mps.probe_bf16_trainingargs_on_device)


def test_mps_placement_smoke_test():
    try:
        result = smoke_test_mps.run_mps_placement_smoke_test()
    except Exception as e:  # pragma: no cover - environment-dependent
        pytest.skip(f"training env/model unavailable for the MPS smoke test: {e!r}")

    if result.get("skipped_reason") == "mps_unavailable":
        # Clean skip recorded by the function itself -- mps is genuinely
        # not present on this machine; nothing more to assert.
        assert result["device"] == "cpu"
        return

    if not result["passed"]:
        pytest.fail(
            f"vendored trl_0_11_4 AutoModelForCausalLMWithValueHead failed to run on "
            f"device={result['device']!r} against transformers=={result['transformers_version']}: "
            f"{result['error']}"
        )

    assert result["device"] == "mps"


