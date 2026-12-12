"""Before/after held-out eval harness (D-02, D-03, TRN-06, TRN-03).

compare_adapters proves the phase's Core Value claim: after training, the
twin's next hypothesis on a held-out commit is measurably better. It
reuses TwinAdapterServer.invoke() (twin/adapter_server.py) twice -- once
per adapter version -- rather than building a separate inference path, and
scores each generated hypothesis against the held-out commit's real
recorded developer feedback (feedback.free_text) using ROUGE-L lexical
overlap (`evaluate.load("rouge")`).

HARD INDEPENDENCE RULE (D-02/Pitfall 7): this harness's metric is ROUGE-L,
period. It must never reuse the PPO reward's cosine-similarity mechanism
(defined alongside training/dataset_builder.py) -- sharing a mechanism
between the reward and the eval metric would make the "improvement" claim
tautological. This module deliberately has no dependency on that reward
module at all.

Also provides:
  - detect_memorization: flags a held-out generation that is a verbatim or
    near-verbatim copy of a stored TRAINING hypothesis (TRN-03/Pitfall 6 --
    BC can trivially memorize a small single-developer corpus instead of
    generalizing). Uses stdlib difflib string-similarity, not the reward's
    embedding mechanism -- kept mechanically separate from both the reward
    and the eval metric.
  - blind_ab: returns the two adapters' outputs in randomized, unlabeled
    order for a human developer to pick between (D-02's secondary sanity
    check), with the reveal mapping returned alongside so the label choice
    can be checked after the pick without biasing it.
"""

from __future__ import annotations

import os
import random
import statistics
import uuid
from difflib import SequenceMatcher

from capture.inference import _split_think_and_hypothesis


class NoiseFloorNotMeasuredError(Exception):
    """Raised when a spread is requested over fewer than two draws -- a
    spread over 0 or 1 run does not exist."""


FLOOR_SCOPE_WITHIN_PROCESS = "within-process"
FLOOR_SCOPE_CROSS_PROCESS = "cross-process"

# Computed ONCE at import: process id joined to a short random hex suffix.
# A bare pid is NOT enough -- process ids are recycled by the OS, so two
# genuinely different processes could carry the same pid and look like the
# same process. The random suffix is precisely the thing
# `combine_noise_floors` relies on to catch that mistake (T-lhm-02/03).
PROCESS_KEY = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"


DEFAULT_NOISE_FLOOR_N = 5
# The spec that introduced this constant (260816-x4p) justified 5 as a
# range over five draws. The measured reason to KEEP 5, now that stdev is
# the decision statistic: EXP 3 showed stdev over subsampled prefixes
# converges by N~=4 (~0.0043-0.0049); 5 buys one draw of margin over the
# convergence point, not an arbitrary round number.


def resolve_n_runs(n_runs: int | None = None, default: int = DEFAULT_NOISE_FLOOR_N) -> int:
    """Resolve the number of noise-floor runs to execute.

    Precedence (highest first): an explicit `n_runs` argument; the
    `TWIN_EVAL_NOISE_FLOOR_N` environment variable, re-read from
    `os.environ` AT CALL TIME (never cached at import -- matches the
    confidence-threshold convention recorded for Phase 02-02); `default`.
    """
    if n_runs is not None:
        return int(n_runs)

    env_value = os.environ.get("TWIN_EVAL_NOISE_FLOOR_N")
    if env_value:
        try:
            return int(env_value)
        except ValueError:
            raise ValueError(
                f"TWIN_EVAL_NOISE_FLOOR_N is set to a non-integer value: {env_value!r}"
            ) from None

    return int(default)


def _rouge_l(prediction: str, reference: str) -> float:
    """Score `prediction` against `reference` with ROUGE-L via `evaluate`.

    Isolated into its own function (rather than inlined in compare_adapters)
    so tests can inject a stub scorer without needing the real `evaluate`/
    `rouge_score` packages installed -- both are training-env-only
    dependencies (training/requirements-training.txt), imported lazily here
    so importing this module never requires them.
    """
    import evaluate  # lazy import: training-env-only dependency

    rouge = evaluate.load("rouge")
    result = rouge.compute(
        predictions=[prediction], references=[reference], rouge_types=["rougeL"]
    )
    return float(result["rougeL"])


SERVING_CONFIG_FIELDS = (
    "device",
    "dtype",
    "load_4bit",
    "engine",
    "temperature",
    "top_p",
    "do_sample",
    "request_mode",
)
# Order is FIXED: compare_serving_config renders its mismatch reason by
# walking this tuple, and tests assert on the resulting string.

_ABSENT = "<absent>"


def _normalize_device(device) -> str:
    normalized = str(device).strip().lower()
    return "cuda:0" if normalized == "cuda" else normalized


def _normalize_dtype(dtype) -> str:
    text = str(dtype).strip()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.lower()


def build_serving_config(
    *,
    device,
    dtype,
    load_4bit,
    engine,
    request_mode: str = "serial",
    generation_config=None,
    temperature: float | None = None,
    top_p: float | None = None,
    do_sample: bool | None = None,
) -> dict:
    """Build the eight-field record (`SERVING_CONFIG_FIELDS`) a noise floor
    is measured under, or a comparison states it is running under.

    NORMALIZES, NEVER DETECTS. This function has NO device/dtype/4-bit
    resolution logic of its own and never will: `main.py` lines 245-292 is
    the one and only resolver in this codebase. It resolves those values
    at MODULE level and, in the same module body, loads a tokenizer, loads
    the base model, and constructs the adapter server -- importing it from
    here would execute a model load, drag the whole model stack into a
    test path that today imports cleanly with no GPU and no framework
    installed, and close an import cycle back through this module's own
    dependency. So every field is a fact the CALLER already resolved and
    hands in. This function never inspects hardware and never reads an
    environment variable for any of these fields.

    Normalization:
      - device: stripped + lowercased; bare "cuda" becomes "cuda:0" to
        match what the existing resolver already returns, so a caller who
        typed the short form and a caller who forwarded the resolved value
        produce EQUAL records instead of a false mismatch. "cuda:1" stays
        "cuda:1" -- a different device is a real mismatch.
      - dtype: `str(dtype)` with a leading framework-namespace prefix
        stripped (e.g. "torch.float16" -> "float16"), then lowercased, so
        a dtype object and its bare string name normalize to the same
        value. This is the field most likely to false-mismatch and it is
        exactly the field the 2.8x 4-bit-vs-bf16 measurement is about, so
        getting this normalization right is load-bearing.
      - load_4bit: coerced with `bool()`.
      - engine: stripped + lowercased.
      - request_mode: must be "serial" or "concurrent" -- there is no way
        to infer it from the other fields, and it matters: serial vs
        concurrent measured 0.0044 vs 0.0201 (4.6x), larger than the gap
        between two different machines.
      - generation params: when `generation_config` is supplied it is the
        SOURCE OF TRUTH -- temperature/top_p/do_sample are read off it
        with `getattr` (duck-typed, so no framework import is required and
        a test can pass a simple namespace). This seam exists because the
        decode path falls through to the base model's own
        `generation_config`: `capture/inference.py`'s `generate_completion`
        defaults `greedy=False` and `TwinAdapterServer.invoke` never passes
        it, so the model object is where the params actually in effect
        live -- not a literal anyone types. Supplying `generation_config`
        together with an explicit temperature/top_p/do_sample raises
        ValueError naming the conflict: a caller must not be able to state
        one thing while the model does another. When `generation_config`
        is None the explicit values are used as given.

    Returns a plain dict with exactly the eight `SERVING_CONFIG_FIELDS`.
    """
    if request_mode not in ("serial", "concurrent"):
        raise ValueError(
            f"request_mode must be 'serial' or 'concurrent', got {request_mode!r}"
        )

    if generation_config is not None:
        if temperature is not None or top_p is not None or do_sample is not None:
            raise ValueError(
                "build_serving_config: pass either generation_config or explicit "
                "temperature/top_p/do_sample, not both -- a caller must not state "
                "one thing while the model does another"
            )
        temperature = getattr(generation_config, "temperature", None)
        top_p = getattr(generation_config, "top_p", None)
        do_sample = getattr(generation_config, "do_sample", None)

    return {
        "device": _normalize_device(device),
        "dtype": _normalize_dtype(dtype),
        "load_4bit": bool(load_4bit),
        "engine": str(engine).strip().lower(),
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": do_sample,
        "request_mode": request_mode,
    }


def compare_serving_config(floor_config: dict | None, current_config: dict | None) -> str | None:
    """The ONE match rule between a floor's captured serving config and the
    config a comparison states it is running under.

    Returns None when every field in `SERVING_CONFIG_FIELDS` is equal.
    Otherwise returns a reason string. An absent config on EITHER side is
    NEVER treated as a match -- an unstated config is refused, not assumed
    compatible.
    """
    if floor_config is None:
        return (
            "the floor record captured no serving config, so it cannot be shown to "
            "apply here"
        )
    if current_config is None:
        return (
            "this comparison did not state the serving config it is running under, "
            "so the floor cannot be shown to apply"
        )

    mismatches = [
        f"{field} floor={floor_config.get(field, _ABSENT)!r} "
        f"current={current_config.get(field, _ABSENT)!r}"
        for field in SERVING_CONFIG_FIELDS
        if floor_config.get(field, _ABSENT) != current_config.get(field, _ABSENT)
    ]
    if not mismatches:
        return None
    return "serving config mismatch: " + "; ".join(mismatches)


def _validate_serving_config(serving_config) -> None:
    """Validate a serving_config BEFORE any generation is spent on it -- a
    malformed config must cost zero generation passes, not N of them."""
    if not isinstance(serving_config, dict):
        raise ValueError(
            "serving_config must be a dict carrying every field in "
            f"SERVING_CONFIG_FIELDS, got {type(serving_config).__name__}"
        )
    missing = [field for field in SERVING_CONFIG_FIELDS if field not in serving_config]
    if missing:
        raise ValueError(
            "serving_config is missing required field(s): " + ", ".join(missing)
        )


YARDSTICK_SE_DELTA = "se-delta"
YARDSTICK_NOISE_FLOOR = "noise-floor"
YARDSTICK_NONE = "none"

SINGLE_DRAW_WARNING = (
    "This comparison drew ONE sample per arm (n_runs=1, the default). A "
    "single draw is noisier than it looks: in one process, minutes apart, "
    "v4's OWN score moved 0.0371 then 0.0588 against a floor of 0.0284, and "
    "the identical v4-vs-v5/sft comparison returned delta -0.0010 "
    "'inconclusive' in one session and +0.0489 'improved' in the next. A "
    "verdict this close to its own noise floor can be a coin flip. Pass "
    "n_runs of at least 2 to average both arms and judge the delta against "
    "its own paired standard error instead."
)


def summarize_paired_runs(prev_run_means: list[float], new_run_means: list[float]) -> dict:
    """The ONE definition of the per-arm-mean, per-run-delta and
    standard-error arithmetic an averaged (`n_runs >= 2`) comparison is
    judged by. Pure, sync, no server -- both `compare_adapters` and
    `deterministic_eval.run_eval` feed it the SAME two lists (one mean per
    run per arm) so the async harness and the sync harness can never
    disagree about what the yardstick is; only the PAIRING GRANULARITY
    (per row vs per run) differs between the two callers, and that
    difference lives in the caller, not here.

    Returns a dict with `n_runs`, `prev_score` (mean of `prev_run_means`),
    `new_score`, `delta` (new_score - prev_score), `prev_run_means`,
    `new_run_means`, `run_deltas` (elementwise new minus prev),
    `se_delta` (`statistics.pstdev(run_deltas) / sqrt(n)`), `se_prev`
    (`pstdev(prev_run_means) / sqrt(n)`), `se_new`, `se_delta_independent`
    (`sqrt(se_prev**2 + se_new**2)`) and `paired: True`.

    Raises `NoiseFloorNotMeasuredError` when the two lists differ in length
    or are shorter than 2 -- a standard error over fewer than two draws
    does not exist, the same rule `measure_noise_floor` already enforces.

    WHY THE PAIRED STANDARD ERROR (`se_delta`), NOT THE INDEPENDENT ONE
    (`se_delta_independent`), IS THE DECIDING NUMBER -- three reasons:

    (a) Both arms already iterate the SAME fixed held-out rows in one loop
        (per row in `compare_adapters`, per run in `run_eval`), so pairing
        is free -- it costs no extra generation over measuring the two arms
        independently.

    (b) `pstdev(run_deltas) / sqrt(N)` is the correct standard error of the
        mean delta WHETHER OR NOT the arms' draws are correlated, while
        `sqrt(se_prev**2 + se_new**2)` is correct only at exactly zero
        correlation and OVERSTATES the yardstick whenever the arms share
        drift.

    (c) Shared drift is real and large here: the same adapter, same rows
        and same serving config moved mean ROUGE-L 0.0507 / 0.0585 /
        0.0803 / 0.0513 across four SEPARATE processes (see
        `measure_noise_floor`'s docstring) -- process-state drift is a
        genuine common term that hits both arms of a single comparison
        together, and the paired form cancels it instead of counting it
        twice.

    `se_delta_independent` is returned ALONGSIDE, not discarded, precisely
    so a reader can see how much pairing bought. The case where pairing
    changes the verdict is not assumed -- it is covered by a dedicated
    test (`test_compare_adapters_discriminating_pairing_case_...`) where
    the paired and independent formulas give OPPOSITE labels on identical
    input.
    """
    if len(prev_run_means) != len(new_run_means) or len(prev_run_means) < 2:
        raise NoiseFloorNotMeasuredError(
            "summarize_paired_runs requires two EQUAL-length lists of at "
            f"least 2 runs each; got prev={len(prev_run_means)} "
            f"new={len(new_run_means)} -- a standard error over fewer than "
            "two draws does not exist."
        )

    n = len(prev_run_means)
    prev_score = sum(prev_run_means) / n
    new_score = sum(new_run_means) / n
    delta = new_score - prev_score
    run_deltas = [new - prev for prev, new in zip(prev_run_means, new_run_means)]

    se_delta = statistics.pstdev(run_deltas) / (n ** 0.5)
    se_prev = statistics.pstdev(prev_run_means) / (n ** 0.5)
    se_new = statistics.pstdev(new_run_means) / (n ** 0.5)
    se_delta_independent = (se_prev ** 2 + se_new ** 2) ** 0.5

    return {
        "n_runs": n,
        "prev_score": prev_score,
        "new_score": new_score,
        "delta": delta,
        "prev_run_means": list(prev_run_means),
        "new_run_means": list(new_run_means),
        "run_deltas": run_deltas,
        "se_delta": se_delta,
        "se_prev": se_prev,
        "se_new": se_new,
        "se_delta_independent": se_delta_independent,
        "paired": True,
    }


def select_floor_value(noise_floor: dict) -> float:
    """The ONE place in the codebase that maps a floor's `floor_statistic`
    name to the number `classify_delta` receives.

    Returns `floor_stdev` for a stdev record (today's shipped statistic).
    Returns `floor_range` when `floor_statistic` is the literal "range" --
    deliberate BACK-COMPAT for a record minted before this change, not a
    supported choice going forward.
    """
    if noise_floor.get("floor_statistic", "stdev") == "range":
        return noise_floor["floor_range"]
    return noise_floor["floor_stdev"]


async def compare_adapters(
    server,
    dev_id: str,
    prev_id: str,
    new_id: str,
    heldout_rows: list[dict],
    score_fn=None,
    noise_floor: dict | None = None,
    serving_config: dict | None = None,
    n_runs: int | None = None,
) -> dict:
    """Invoke `server` with both `prev_id` (v{N-1}) and `new_id` (v{N})
    adapters on each held-out row's prompt, score each generated hypothesis
    against that row's feedback.free_text, and return the aggregate
    before/after delta.

    `score_fn(prediction, reference) -> float` defaults to `_rouge_l`;
    tests inject a stub to avoid a real `evaluate`/`rouge_score` dependency.
    `dev_id` is carried through for future logging/registry hooks -- it is
    not otherwise consumed here since `prev_id`/`new_id` already select the
    concrete adapters on `server`.

    `noise_floor` accepts the dict returned by `measure_noise_floor` (see
    that function). AMORTISATION RULE: this function NEVER calls
    `measure_noise_floor` itself -- the measurement is expensive (N extra
    full held-out passes) and is a property of the BASELINE adapter plus
    generation config plus held-out set, not of any one comparison. The
    caller measures once and passes the resulting dict into every
    `compare_adapters` call that shares those three things. A cached floor
    is INVALIDATED (must be re-measured) when any of: the baseline adapter
    id changes; the held-out row set changes; the generation config
    changes; or the GPU changes.

    Returns {"prev_score", "new_score", "delta", "improved", "metric",
    "noise_floor", "noise_floor_detail", "verdict", "noise_floor_note",
    "noise_floor_refused_reason", "n_runs", "single_draw",
    "single_draw_warning", "se_delta", "se_delta_independent", "se_prev",
    "se_new", "run_deltas", "prev_run_means", "new_run_means",
    "yardstick"}. An empty `heldout_rows` returns zeroed scores with
    improved=False rather than raising (nothing to compare).

    `improved` (delta > 0) is preserved with UNCHANGED boolean semantics so
    no existing caller breaks, but it is DEMOTED: it must never be read or
    printed without `verdict` beside it, since on its own it cannot
    distinguish a real win from a within-noise wobble. `yardstick` names
    which number actually decided `verdict`: `YARDSTICK_SE_DELTA` (the
    averaged path), `YARDSTICK_NOISE_FLOOR` (single-draw with a floor
    applied) or `YARDSTICK_NONE` (single-draw, no floor -- deliberately
    distinct from all three `classify_delta` labels, so "we never checked"
    can never be read as "we checked and it was inconclusive").

    FIX 1 -- MEASURED EVIDENCE the A/B draws one sample per arm while the
    floor averages five: in one process, minutes apart, v4's OWN score
    moved 0.0371 then 0.0588 against a floor of 0.0284; the identical
    v4-vs-v5/sft comparison returned delta -0.0010 "inconclusive" in one
    session and +0.0489 "improved" in the next. A verdict near the
    boundary was a coin flip. `n_runs` closes this: the comparison now
    measures its own yardstick when averaging (`summarize_paired_runs`),
    and `measure_noise_floor` is retained unchanged for the judge side and
    for sizing noise independently of any one comparison.

    `n_runs` -- None means 1 (today's single-draw arithmetic, byte-for-
    byte). An int below 1 raises `ValueError`; `n_runs=1` is the
    single-draw path, not an error. Resolved LOCALLY, deliberately NOT
    routed through `resolve_n_runs`: that helper reads
    `TWIN_EVAL_NOISE_FLOOR_N`, which sizes the FLOOR, and letting that
    variable silently multiply the A/B's own generation cost is a surprise
    nobody asked for.

    SINGLE-DRAW PATH (resolved n_runs == 1): keeps today's loop and
    arithmetic EXACTLY as they are, keeps today's floor resolution exactly
    as it is (metric mismatch raises, serving-config mismatch refuses and
    downgrades to "not-measured", otherwise `select_floor_value` plus
    `classify_delta`), and adds the single-draw labelling keys
    (`single_draw=True`, `single_draw_warning=SINGLE_DRAW_WARNING`, and
    `se_delta`/`se_delta_independent`/`se_prev`/`se_new`/`run_deltas`/
    `prev_run_means`/`new_run_means` all None). The new floor n_runs-match
    rule (below) does NOT apply on this path -- applying it here would
    refuse every floor ever minted (`measure_noise_floor` cannot produce
    n_runs below 2) and would delete a working path the back-compat
    contract keeps; the label plus `format_verdict_line`'s SINGLE-DRAW
    marker is what protects this path instead.

    AVERAGED PATH (resolved n_runs >= 2): loops the runs; inside each run,
    iterates the rows and invokes prev then new on the SAME row before
    moving to the next row (pairing is per ROW, since this async harness's
    own per-row loop is where the pairing is free). Accumulates one mean
    per arm per run and feeds the two lists to `summarize_paired_runs`,
    taking `prev_score`/`new_score`/`delta`/`run_deltas`/`se_delta`/
    `se_prev`/`se_new`/`se_delta_independent` from it. `verdict =
    classify_delta(delta, se_delta)` -- the SEM decides here, not any
    supplied floor.

    Floor handling on the averaged path, in this order: the metric check
    RAISES first (unchanged, below). Then `compare_serving_config` as
    today -- a mismatch sets `noise_floor_refused_reason` and drops
    `noise_floor` to None. Then a NEW check: when `noise_floor["n_runs"]`
    differs from the comparison's resolved n_runs, `noise_floor_refused_
    reason` names both numbers -- a floor's stdev and a comparison's
    standard error are both N-dependent statistics, so placing them side
    by side at different N invites comparing two numbers that are not the
    same measurement. EITHER refusal on this path drops `noise_floor` to
    None and keeps `noise_floor_detail` as received; NEITHER changes
    `verdict`, because the SEM is the deciding yardstick here and the
    floor was only ever reported context. Do not "fix" this into a
    downgrade -- only the single-draw path can downgrade to
    "not-measured", because only there is the floor load-bearing.

    `serving_config` (via `build_serving_config`) states the config THIS
    comparison is running under. An unstated `serving_config` is refused
    just like a mismatched one -- absent is never a match.
    """
    if noise_floor is not None and noise_floor["metric"] != "rougeL":
        raise NoiseFloorNotMeasuredError(
            "noise_floor was measured under metric "
            f"{noise_floor['metric']!r} but compare_adapters uses metric 'rougeL'; "
            "a floor cannot size a delta measured under a different metric."
        )

    resolved_n_runs = 1 if n_runs is None else int(n_runs)
    if resolved_n_runs < 1:
        raise ValueError(
            f"n_runs must be at least 1, got {resolved_n_runs}; n_runs=1 is the "
            "single-draw path, not an error."
        )

    scorer = score_fn or _rouge_l

    if resolved_n_runs == 1:
        # --- single-draw path: today's loop and arithmetic, unchanged. ---
        prev_scores: list[float] = []
        new_scores: list[float] = []
        for row in heldout_rows:
            prompt = row["messages"][0:2]
            truth = row["feedback"]["free_text"]

            prev_out = await server.invoke(prev_id, prompt)
            new_out = await server.invoke(new_id, prompt)

            prev_scores.append(scorer(prev_out, truth))
            new_scores.append(scorer(new_out, truth))

        prev_score = sum(prev_scores) / len(prev_scores) if prev_scores else 0.0
        new_score = sum(new_scores) / len(new_scores) if new_scores else 0.0
        delta = new_score - prev_score

        noise_floor_refused_reason: str | None = None
        if noise_floor is None:
            noise_floor_value = None
            verdict = "not-measured"
            yardstick = YARDSTICK_NONE
        else:
            noise_floor_refused_reason = compare_serving_config(
                noise_floor.get("serving_config"), serving_config
            )
            if noise_floor_refused_reason is not None:
                noise_floor_value = None
                verdict = "not-measured"
                yardstick = YARDSTICK_NONE
            else:
                noise_floor_value = select_floor_value(noise_floor)
                verdict = classify_delta(delta, noise_floor_value)
                yardstick = YARDSTICK_NOISE_FLOOR

        return {
            "prev_score": prev_score,
            "new_score": new_score,
            "delta": delta,
            "improved": delta > 0,
            "metric": "rougeL",
            "noise_floor": noise_floor_value,
            "noise_floor_detail": noise_floor,
            "verdict": verdict,
            "noise_floor_note": format_noise_floor_note(noise_floor, noise_floor_refused_reason),
            "noise_floor_refused_reason": noise_floor_refused_reason,
            "n_runs": 1,
            "single_draw": True,
            "single_draw_warning": SINGLE_DRAW_WARNING,
            "se_delta": None,
            "se_delta_independent": None,
            "se_prev": None,
            "se_new": None,
            "run_deltas": None,
            "prev_run_means": None,
            "new_run_means": None,
            "yardstick": yardstick,
        }

    # --- averaged path (n_runs >= 2) ---------------------------------------
    prev_run_means: list[float] = []
    new_run_means: list[float] = []
    for _ in range(resolved_n_runs):
        prev_scores = []
        new_scores = []
        for row in heldout_rows:
            prompt = row["messages"][0:2]
            truth = row["feedback"]["free_text"]

            prev_out = await server.invoke(prev_id, prompt)
            new_out = await server.invoke(new_id, prompt)

            prev_scores.append(scorer(prev_out, truth))
            new_scores.append(scorer(new_out, truth))

        prev_run_means.append(sum(prev_scores) / len(prev_scores) if prev_scores else 0.0)
        new_run_means.append(sum(new_scores) / len(new_scores) if new_scores else 0.0)

    summary = summarize_paired_runs(prev_run_means, new_run_means)
    delta = summary["delta"]
    verdict = classify_delta(delta, summary["se_delta"])

    noise_floor_refused_reason = None
    noise_floor_value = None
    if noise_floor is not None:
        noise_floor_refused_reason = compare_serving_config(
            noise_floor.get("serving_config"), serving_config
        )
        if noise_floor_refused_reason is None and noise_floor.get("n_runs") != resolved_n_runs:
            noise_floor_refused_reason = (
                "noise_floor was measured over n_runs="
                f"{noise_floor.get('n_runs')!r} but this comparison averaged "
                f"n_runs={resolved_n_runs}; a floor's stdev and a comparison's "
                "standard error are both N-dependent statistics, so they are "
                "not the same measurement at different N."
            )
        if noise_floor_refused_reason is None:
            noise_floor_value = select_floor_value(noise_floor)

    return {
        "prev_score": summary["prev_score"],
        "new_score": summary["new_score"],
        "delta": delta,
        "improved": delta > 0,
        "metric": "rougeL",
        "noise_floor": noise_floor_value,
        "noise_floor_detail": noise_floor,
        "verdict": verdict,
        "noise_floor_note": format_noise_floor_note(noise_floor, noise_floor_refused_reason),
        "noise_floor_refused_reason": noise_floor_refused_reason,
        "n_runs": resolved_n_runs,
        "single_draw": False,
        "single_draw_warning": None,
        "se_delta": summary["se_delta"],
        "se_delta_independent": summary["se_delta_independent"],
        "se_prev": summary["se_prev"],
        "se_new": summary["se_new"],
        "run_deltas": summary["run_deltas"],
        "prev_run_means": summary["prev_run_means"],
        "new_run_means": summary["new_run_means"],
        "yardstick": YARDSTICK_SE_DELTA,
    }


async def measure_noise_floor(
    server,
    dev_id: str,
    baseline_id: str,
    heldout_rows: list[dict],
    n_runs: int | None = None,
    score_fn=None,
    *,
    serving_config: dict,
) -> dict:
    """Measure the run-to-run spread of the EXISTING metric across N full
    held-out passes over the SAME baseline adapter, with nothing else
    varied -- same adapter id, same held-out rows, same generation config,
    same code path (260816-x4p, the measured-noise-floor spec).

    Mirrors `compare_adapters`'s parameter order and its `score_fn`
    injection seam so tests stub the scorer with the pattern they already
    use. `n_runs` is resolved via `resolve_n_runs` (explicit arg beats
    `TWIN_EVAL_NOISE_FLOOR_N` beats `DEFAULT_NOISE_FLOOR_N`); a resolved N
    below 2 raises `NoiseFloorNotMeasuredError` -- there is no such thing as
    a spread over fewer than two draws.

    `serving_config` is a REQUIRED keyword-only argument (see
    `build_serving_config`) -- the eight-field description of the serving
    conditions this measurement is running under. It is validated BEFORE
    the run loop: a malformed config raises `ValueError` naming the missing
    fields with ZERO calls to `server.invoke`, so an unusable measurement
    costs zero GPU passes, not N of them. A shallow copy is stored on the
    returned record so a caller mutating their dict afterwards cannot
    retroactively rewrite what the floor was measured under.

    Returns a dict with exactly: baseline_id, n_runs, run_scores (one MEAN
    per run, length n_runs, ALWAYS returned in full -- never collapsed to a
    summary statistic), floor_range (max - min, still measured and
    returned as REPORTED context), floor_stdev (population stdev via
    `statistics.pstdev`, the DECIDING number -- see MEASURED EVIDENCE #4),
    floor_statistic (the literal "stdev"), floor_is_zero_reason (a short
    string when floor_range == 0.0 exactly, else None), metric ("rougeL",
    the same string `compare_adapters` returns), serving_config (a shallow
    copy of the argument above), scope (the literal
    `FLOOR_SCOPE_WITHIN_PROCESS` -- see MEASURED EVIDENCE #6 for why that
    distinction matters), and process_key (`PROCESS_KEY`, stable for the
    lifetime of this process).

    MEASURED EVIDENCE (2026-08-17, a probe that held the adapter FIXED and
    re-ran it):

    1. THE FLOOR IS REAL AND LARGE. A10G (cuda, 4-bit, S2 v4 adapter, 5
       held-out demo-repo rows, 5 runs, as-shipped sampled path): mean
       ROUGE-L 0.0585, range 0.0269, stdev 0.0111, 0/5 rows byte-identical
       across runs -- the floor is ~46% of the metric's own magnitude.
       MacBook (mps, fp16): mean 0.0486, range 0.0183, 0/5 identical.

    2. DO NOT "FIX" THIS BY SWITCHING THE EVAL PATH TO GREEDY. Greedy IS
       bit-deterministic on both machines (range exactly 0.0000, 5/5
       byte-identical over 3 runs) -- but it DEGENERATES: two DIFFERENT
       prompts produced the same 824-char repetition loop, each scoring
       0.0. Greedy zeroes the floor by making the twin emit the same junk
       every time; it does not remove the noise. The sampled floor is the
       honest number.

    3. WHY GENERATION SAMPLES AT ALL: `capture/inference.py`'s
       `generate_completion` defaults its `greedy` flag to False, and the
       adapter server's `invoke` never passes it, so decoding falls
       through to the base model's own sampled `generation_config`
       (do_sample=true, temperature=0.6, top_p=0.95). This is the
       mechanism this function measures. That default is NOT changed by
       this feature -- switching it is a separate decision with its own
       blast radius.

    4. RANGE IS THE WRONG DECISION STATISTIC (2026-08-17, EXP 3: 10 runs of
       the baseline arm on an A10G, subsampled prefixes): range climbed
       monotonically -- N=2 0.0025, N=3 0.0090, N=4 0.0113, N=5 0.0113,
       N=6 0.0137, N=7 0.0137, N=8 0.0137, N=9 0.0137, N=10 0.0158 -- while
       stdev over the SAME prefixes converged by N~=4 at ~0.0043-0.0049.
       Range is an extreme-value statistic: more draws can only widen it,
       so under `range` a MORE CAREFUL measurement permanently declares
       MORE results inconclusive -- backwards for a statistic whose job is
       to size an effect. `floor_statistic` is now "stdev"; `floor_range`
       is kept as reported context, not discarded.

    5. A GPU change invalidates a cached floor: the two boxes' floors
       differ by ~47% (0.0269 vs 0.0183) on the same metric. But EXP 3's
       serving-config probe (2026-08-17) found the GPU is the SMALLER
       axis: 4-bit vs bf16 on ONE box moved the floor stdev 0.0166 vs
       0.0059 (~2.8x) at essentially identical means (0.0507 vs 0.0495),
       and serial vs concurrent moved it 0.0044 vs 0.0201 (4.6x) -- both
       larger than the machine-to-machine gap. That is why
       `serving_config` is now a captured, compared field (see
       `build_serving_config` / `compare_serving_config`) rather than a
       documented caution.

    6. THIS FUNCTION MEASURES A WITHIN-PROCESS FLOOR, AND THAT DISTINCTION
       MATTERS (FIX 3, 2026-08-17): the same v4 adapter, the same rows and
       the same serving config produced mean ROUGE-L scores 0.0507 / 0.0585
       / 0.0803 / 0.0513 across four SEPARATE processes -- a spread of
       about 0.03 against within-process floors of 0.016-0.028. Reloading
       the model perturbs the measurement MORE than anything this function
       captures. A floor this function mints therefore states
       `scope=FLOOR_SCOPE_WITHIN_PROCESS`; the only route to an honest
       cross-process claim is `combine_noise_floors`.
    """
    _validate_serving_config(serving_config)

    scorer = score_fn or _rouge_l
    resolved_n = resolve_n_runs(n_runs)
    if resolved_n < 2:
        raise NoiseFloorNotMeasuredError(
            f"n_runs resolved to {resolved_n}; a spread over fewer than two draws does not exist."
        )

    run_scores: list[float] = []
    for _ in range(resolved_n):
        pass_scores: list[float] = []
        for row in heldout_rows:
            prompt = row["messages"][0:2]
            truth = row["feedback"]["free_text"]
            out = await server.invoke(baseline_id, prompt)
            pass_scores.append(scorer(out, truth))
        run_mean = sum(pass_scores) / len(pass_scores) if pass_scores else 0.0
        run_scores.append(run_mean)

    floor_range = max(run_scores) - min(run_scores)
    floor_stdev = statistics.pstdev(run_scores)
    # floor_range == 0.0 iff the population stdev == 0.0 (both are exactly
    # zero precisely when all N run scores are identical), so this check
    # is statistic-agnostic and does not need to change with the decision
    # statistic switch. Do not "fix" this to check floor_stdev instead --
    # it is the same condition, not a bug.
    floor_is_zero_reason = "all N run scores were identical" if floor_range == 0.0 else None

    return {
        "baseline_id": baseline_id,
        "n_runs": resolved_n,
        "run_scores": run_scores,
        "floor_range": floor_range,
        "floor_stdev": floor_stdev,
        "floor_statistic": "stdev",
        "floor_is_zero_reason": floor_is_zero_reason,
        "metric": "rougeL",
        "serving_config": dict(serving_config),
        "scope": FLOOR_SCOPE_WITHIN_PROCESS,
        "process_key": PROCESS_KEY,
    }


def combine_noise_floors(records: list[dict]) -> dict:
    """Assemble a validated CROSS-PROCESS noise floor from SEPARATELY
    collected within-process floor records (FIX 3), by pooling their raw
    `run_scores`.

    Pure, sync, no server, no scorer, no generation of any kind -- exactly
    ONE parameter, `records`. That is the executable proof this function
    CANNOT generate anything: there is no server/completion_fn/score_fn
    seam here for a caller to smuggle a fresh in-process measurement
    through. Re-running in-process cannot masquerade as cross-process --
    this is the ONLY supported way to get a cross-process floor.

    WHY RAW RUN SCORES ARE POOLED RATHER THAN PER-RECORD STDEVS AVERAGED:
    the term being measured IS the between-process mean shift (0.0507 /
    0.0585 / 0.0803 / 0.0513 across four processes, spread ~0.03), and
    averaging the per-record stdevs -- each of which only sees its OWN
    process's narrower 0.016-0.028 spread -- would discard exactly the
    quantity this function exists to capture.

    CONSEQUENCE FOR TASK 1's FLOOR n_runs-MATCH RULE: a combined record's
    `n_runs` is the POOLED count (sum of the inputs' n_runs), so an
    averaged `compare_adapters`/`run_eval` comparison will refuse it unless
    it averaged that SAME number of runs. That is correct, not a wart -- a
    pooled 20-run cross-process stdev and a 3-run comparison's standard
    error are not the same statistic at the same N. The combined record's
    value is meant to be read as an honestly-scoped, reported number, not
    silently substituted for a comparison's own yardstick.

    Validates, in this order, each failure naming the offending record's
    index (and value, where relevant):
      1. Fewer than 2 records -> `ValueError` (a cross-process floor over
         one process is just a within-process floor).
      2. Any record missing `process_key` -> `ValueError` -- it was minted
         before scope tracking and cannot be shown to come from a separate
         process.
      3. Any record whose `scope` is not `FLOOR_SCOPE_WITHIN_PROCESS` ->
         `ValueError` -- an already-combined record is not a valid input.
      4. Any `process_key` appearing twice -> `ValueError` -- a
         cross-process floor cannot be assembled from repeats inside ONE
         process.
      5. Differing `baseline_id` -> `ValueError` naming both ids.
      6. Differing `metric` -> `NoiseFloorNotMeasuredError`, matching the
         existing class used everywhere a cross-metric number would be
         arithmetic on incomparable units.
      7. A non-None `compare_serving_config(records[0]["serving_config"],
         record["serving_config"])` -> `ValueError` carrying that reason
         string verbatim so the mismatched field reaches the caller.

    On success, returns a record with: `baseline_id`, `n_runs` (the pooled
    count), `run_scores` (the pooled list, in the order given, never
    collapsed -- matching `measure_noise_floor`'s existing rule),
    `floor_range` (pooled max - min), `floor_stdev`
    (`statistics.pstdev` of the pooled list), `floor_statistic` (the
    literal "stdev"), `floor_is_zero_reason` (under the same
    all-identical condition), `metric`, `serving_config` (a shallow copy
    of the first record's), `scope` (`FLOOR_SCOPE_CROSS_PROCESS`),
    `process_key` (None -- a combined record belongs to no single
    process), `source_process_count`, `source_process_keys` and
    `source_n_runs`.
    """
    if len(records) < 2:
        raise ValueError(
            "combine_noise_floors requires at least 2 records; got "
            f"{len(records)} -- a cross-process floor over one process is "
            "just a within-process floor."
        )

    for index, record in enumerate(records):
        if not record.get("process_key"):
            raise ValueError(
                f"combine_noise_floors: record at index {index} has no "
                "process_key -- it was minted before scope tracking and "
                "therefore cannot be shown to come from a separate process."
            )
        if record.get("scope") != FLOOR_SCOPE_WITHIN_PROCESS:
            raise ValueError(
                f"combine_noise_floors: record at index {index} has scope "
                f"{record.get('scope')!r}, not {FLOOR_SCOPE_WITHIN_PROCESS!r} "
                "-- an already-combined record is not a valid input."
            )

    seen_keys: dict[str, int] = {}
    for index, record in enumerate(records):
        key = record["process_key"]
        if key in seen_keys:
            raise ValueError(
                f"combine_noise_floors: process_key {key!r} appears at indices "
                f"{seen_keys[key]} and {index} -- a cross-process floor cannot "
                "be assembled from repeats inside ONE process."
            )
        seen_keys[key] = index

    baseline_id = records[0]["baseline_id"]
    for index, record in enumerate(records):
        if record["baseline_id"] != baseline_id:
            raise ValueError(
                "combine_noise_floors: baseline_id mismatch at index "
                f"{index}: {baseline_id!r} vs {record['baseline_id']!r} -- "
                "all records must share the same baseline adapter."
            )

    metric = records[0]["metric"]
    for index, record in enumerate(records):
        if record["metric"] != metric:
            raise NoiseFloorNotMeasuredError(
                "combine_noise_floors: metric mismatch at index "
                f"{index}: {metric!r} vs {record['metric']!r} -- a pooled "
                "floor cannot be arithmetic on incomparable units."
            )

    serving_config = records[0]["serving_config"]
    for index, record in enumerate(records):
        reason = compare_serving_config(serving_config, record["serving_config"])
        if reason is not None:
            raise ValueError(
                f"combine_noise_floors: record at index {index} {reason}"
            )

    pooled_scores: list[float] = []
    for record in records:
        pooled_scores.extend(record["run_scores"])

    floor_range = max(pooled_scores) - min(pooled_scores)
    floor_stdev = statistics.pstdev(pooled_scores)
    floor_is_zero_reason = "all N run scores were identical" if floor_range == 0.0 else None

    return {
        "baseline_id": baseline_id,
        "n_runs": len(pooled_scores),
        "run_scores": pooled_scores,
        "floor_range": floor_range,
        "floor_stdev": floor_stdev,
        "floor_statistic": "stdev",
        "floor_is_zero_reason": floor_is_zero_reason,
        "metric": metric,
        "serving_config": dict(serving_config),
        "scope": FLOOR_SCOPE_CROSS_PROCESS,
        "process_key": None,
        "source_process_count": len(records),
        "source_process_keys": [record["process_key"] for record in records],
        "source_n_runs": [record["n_runs"] for record in records],
    }


def classify_delta(delta: float, floor: float) -> str:
    """Classify an A/B delta relative to a measured noise floor -- `floor`
    is a STDEV (via `select_floor_value`) for a floor minted by the shipped
    code, or a legacy record's range for a record minted before this
    change; this function itself does not care which, it just compares two
    floats.

    Pure, sync, no server, no scorer -- unit-testable with two floats
    alone. Uses a STRICT comparison (`>`, not `>=`) so the exact boundary
    `abs(delta) == floor` lands on "inconclusive-within-noise": a delta
    merely as large as the floor has not demonstrated it exceeds noise, and
    the harness refuses a verdict it cannot support rather than rounding a
    tie toward the more publishable label.
    """
    if delta > 0 and abs(delta) > floor:
        return "improved"
    if delta < 0 and abs(delta) > floor:
        return "regressed"
    return "inconclusive-within-noise"


def format_noise_floor_note(result: dict | None, refused_reason: str | None = None) -> str:
    """The ONE definition of the noise-floor disclaimer sentence in this
    codebase. Every call site prints this function's output rather than
    inlining its own wording, so the sentences below can never drift into
    subtly different phrasings across `eval_harness.py` and
    `deterministic_eval.py`.

    `refused_reason` is optional and defaults to None so both existing
    call shapes (no floor / an applied floor) are untouched. When it is
    truthy, a third sentence shape is used: it states the floor was NOT
    applied, quotes the reason, says the verdict was downgraded to
    not-measured, and carries the measured transfer numbers that justify
    refusing rather than silently applying an unmatched floor.
    """
    if refused_reason:
        return (
            f"Noise floor was NOT applied: {refused_reason}. Verdict downgraded to "
            "not-measured. A floor measured under a different serving config is not "
            "a safe stand-in: 4-bit vs bf16 measured stdev 0.0166 vs 0.0059 (~2.8x) "
            "at essentially identical means (0.0507 vs 0.0495); serial vs concurrent "
            "measured 0.0044 vs 0.0201 (4.6x) -- both larger than the gap measured "
            "between two different machines."
        )
    if result is None:
        return (
            "No noise floor was measured for this comparison (n_runs=0 / "
            "--noise-floor omitted / TWIN_EVAL_NOISE_FLOOR_N=0). This "
            "delta's magnitude relative to run-to-run noise is unknown."
        )
    return "Noise floor sizes this effect; it does not calibrate a significance threshold."


def format_verdict_line(result: dict) -> str:
    """The ONE definition of the human-readable verdict line shape.

    Produces the bracketed verdict, the signed delta to 4 decimals, the
    yardstick segment, and the metric name. When the detail dict carries a
    `floor_range`, it is appended as reported context next to the applied
    floor (`floor=0.0045 (stdev, n=10, range=0.0158)`); when it does not,
    the shorter form is emitted so existing callers/tests are unaffected.
    When the detail dict also carries a `scope` (FIX 3), it is appended
    inside that same parenthesised segment after the range context
    (`floor=0.0045 (stdev, n=10, range=0.0158, scope=cross-process)`);
    absent `scope`, the line is produced byte-for-byte as today.

    When `result["yardstick"]` is `YARDSTICK_SE_DELTA` (Task 1's averaged
    path), the yardstick segment instead renders the PAIRED standard error
    of the delta to 4 decimals with its n_runs
    (`se_delta=0.0021 (paired SE, n=3)`), and any floor refusal reason is
    appended in parentheses -- the floor was only ever reported context on
    that path, never the decider. Absent `yardstick`, the floor-only shape
    above is produced, so every existing shape is byte-for-byte unchanged
    when the new keys are absent.

    When `result["single_draw"]` is truthy, the whole line is prefixed with
    a `SINGLE-DRAW` marker (T-lhm-01) so a single-sample delta can never be
    read as an averaged, better-supported verdict.
    """
    verdict = result["verdict"]
    delta = result["delta"]
    metric = result["metric"]
    noise_floor = result.get("noise_floor")
    detail = result.get("noise_floor_detail")
    refused_reason = result.get("noise_floor_refused_reason")
    yardstick = result.get("yardstick")

    if yardstick == YARDSTICK_SE_DELTA:
        se_delta = result.get("se_delta")
        n_runs = result.get("n_runs")
        yardstick_part = f"se_delta={se_delta:.4f} (paired SE, n={n_runs})"
        if refused_reason:
            yardstick_part += f"  (floor refused: {refused_reason})"
    elif refused_reason:
        yardstick_part = f"floor=none (refused: {refused_reason})"
    elif noise_floor is None or detail is None:
        yardstick_part = "floor=none"
    else:
        statistic_name = detail.get("floor_statistic", "stdev")
        n_runs = detail.get("n_runs")
        floor_range = detail.get("floor_range")
        scope = detail.get("scope")
        yardstick_part = f"floor={noise_floor:.4f} ({statistic_name}, n={n_runs}"
        if floor_range is not None:
            yardstick_part += f", range={floor_range:.4f}"
        if scope is not None:
            yardstick_part += f", scope={scope}"
        yardstick_part += ")"

    line = f"[{verdict}]  delta={delta:+.4f}  {yardstick_part}  metric={metric}"
    if result.get("single_draw"):
        line = f"SINGLE-DRAW  {line}"
    return line


def detect_memorization(
    generation: str, train_rows: list[dict], threshold: float = 0.9
) -> bool:
    """Flag whether `generation` (a held-out completion) is a verbatim or
    near-verbatim copy of one of the twin's stored TRAINING hypotheses
    (TRN-03/Pitfall 6). Uses stdlib difflib.SequenceMatcher string-similarity
    ratio -- deliberately not the reward's embedding-cosine mechanism; this
    is a memorization guard, not the training reward or the eval metric.
    """
    for row in train_rows:
        _, train_hyp = _split_think_and_hypothesis(row["messages"][2]["content"])
        ratio = SequenceMatcher(None, generation.strip(), train_hyp.strip()).ratio()
        if ratio >= threshold:
            return True
    return False


def blind_ab(prev_out: str, new_out: str) -> dict:
    """Return {prev_out, new_out} in randomized, unlabeled order (D-02's
    optional secondary check) alongside a reveal mapping.

    `options` is what a human evaluator sees (label -> text, order
    randomized); `mapping` (label -> "prev"/"new") lets the caller reveal
    which adapter produced the pick after the human has chosen, without
    the label itself hinting at which is which.
    """
    order = [("prev", prev_out), ("new", new_out)]
    random.shuffle(order)
    labels = ["A", "B"]
    return {
        "options": {label: text for label, (_, text) in zip(labels, order)},
        "mapping": {label: origin for label, (origin, _) in zip(labels, order)},
    }
