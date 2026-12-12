"""One-adapter-at-a-time, before/after held-out ROUGE-L eval (TRN-06, D-02,
D-03, Phase 3 SC#5 eval-determinism fix).

Closes the "DETERMINISM" half of the RLPF proof: `training/eval_harness.py`
(compare_adapters) invokes two adapters concurrently against one shared
TwinAdapterServer -- fine in production, but non-deterministic for a proof
run when the sidecar's multi-LoRA routing isn't guaranteed co-resident/
serialized. This module removes that confound entirely: it evaluates ONE
adapter id at a time, running a FULL held-out pass for that adapter before
moving to the next -- no co-residency assumption anywhere.

Metric independence (mirrors eval_harness.py's own rule, D-02/Pitfall 7):
rouge_l_f1 below is a SELF-CONTAINED, pure-stdlib token-level LCS-F1 --
no dependency on `evaluate`/`rouge_score` (training-env-only, not installed
locally) and no dependency on training.reward (kept mechanically separate
from the PPO reward so "improvement" isn't tautological).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

from capture.inference import _split_think_and_hypothesis

# Shared noise-floor primitives (260816-x4p spec, extended 260817-gjr):
# imported, never redefined here, so the disclaimer sentence, the tie
# rule, the env knob, the statistic-selection rule (select_floor_value),
# and the serving-config match rule (compare_serving_config /
# build_serving_config) cannot drift into two subtly different phrasings
# or behaviors across this module and eval_harness.py. This import pulls
# in no scorer library -- the other module's ROUGE-L helper lazy-imports
# `evaluate` inside its own function body, so this module's
# self-contained, pure-stdlib rouge_l_f1 is untouched.
from training.eval_harness import (
    FLOOR_SCOPE_CROSS_PROCESS,
    FLOOR_SCOPE_WITHIN_PROCESS,
    PROCESS_KEY,
    SERVING_CONFIG_FIELDS,
    SINGLE_DRAW_WARNING,
    YARDSTICK_NOISE_FLOOR,
    YARDSTICK_NONE,
    YARDSTICK_SE_DELTA,
    NoiseFloorNotMeasuredError,
    _validate_serving_config,
    build_serving_config,
    classify_delta,
    combine_noise_floors,
    compare_serving_config,
    format_noise_floor_note,
    format_verdict_line,
    resolve_n_runs,
    select_floor_value,
    summarize_paired_runs,
)

DEFAULT_BASE_URL = "http://localhost:8001"


# --- self-contained metric ------------------------------------------------------


def _lcs_length(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[m]


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Token-level (whitespace-split, lowercased) Longest-Common-Subsequence
    F1 -- a self-contained ROUGE-L. identical=1.0, disjoint=0.0, monotonic
    on increasing overlap; empty inputs return 0.0 (never raises)."""
    pred_tokens = (prediction or "").lower().split()
    ref_tokens = (reference or "").lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs_len = _lcs_length(pred_tokens, ref_tokens)
    if lcs_len == 0:
        return 0.0

    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


# --- sidecar seam (the ONLY network code; never reached in --mock or tests) -----


def _call_sidecar(adapter_id: str, messages: list, base_url: str = DEFAULT_BASE_URL) -> str:
    """Real OpenAI-compatible completion call against the vLLM sidecar.
    `requests` is imported lazily so importing this module never needs
    network/requests -- this function is never exercised by --mock or by
    the pytest suite."""
    import requests  # lazy import: only the real (non-mock) path needs it

    resp = requests.post(
        f"{base_url}/v1/chat/completions",
        json={"model": adapter_id, "messages": messages, "temperature": 0},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# --- core driver: one full pass per adapter, no co-residency assumption ---------


def measure_noise_floor_sync(
    heldout_rows: list[dict],
    baseline_id: str,
    completion_fn,
    n_runs: int | None = None,
    *,
    serving_config: dict,
) -> dict:
    """Sync port of `eval_harness.measure_noise_floor` for this module's
    synchronous `run_eval` driver (260816-x4p, the measured-noise-floor
    spec; stdev + serving_config, 260817-gjr). Runs N FULL held-out passes
    against the ONE fixed `baseline_id` through the SAME `completion_fn`
    seam `run_eval` uses -- same prompt slice, same think-stripping, same
    `rouge_l_f1` -- so a floor and the delta it sizes always come from the
    identical scorer.

    `serving_config` is a REQUIRED keyword-only argument (see
    `eval_harness.build_serving_config`), validated BEFORE the run loop --
    a malformed config raises `ValueError` with ZERO `completion_fn` calls.
    A shallow copy is stored on the returned record.

    Returns the identical 11-field dict `eval_harness.measure_noise_floor`
    defines (floor_statistic "stdev", both floor_range and floor_stdev,
    serving_config, scope, process_key), except `metric` carries this
    module's own "rougeL_lcs_f1" string. `scope` is always
    `FLOOR_SCOPE_WITHIN_PROCESS` (this function never re-runs across
    processes) and `process_key` is the SAME `PROCESS_KEY` imported from
    `eval_harness` -- never redefined here -- so a record minted by this
    sync driver and one minted by the async `measure_noise_floor` in the
    SAME process carry an identical process_key and can be told apart from
    a genuinely separate process by `combine_noise_floors`.
    """
    _validate_serving_config(serving_config)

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
            raw = completion_fn(baseline_id, prompt)
            _, hypothesis = _split_think_and_hypothesis(raw)
            truth = row["feedback"]["free_text"]
            pass_scores.append(rouge_l_f1(hypothesis, truth))
        run_mean = sum(pass_scores) / len(pass_scores) if pass_scores else 0.0
        run_scores.append(run_mean)

    floor_range = max(run_scores) - min(run_scores)
    floor_stdev = statistics.pstdev(run_scores)
    floor_is_zero_reason = "all N run scores were identical" if floor_range == 0.0 else None

    return {
        "baseline_id": baseline_id,
        "n_runs": resolved_n,
        "run_scores": run_scores,
        "floor_range": floor_range,
        "floor_stdev": floor_stdev,
        "floor_statistic": "stdev",
        "floor_is_zero_reason": floor_is_zero_reason,
        "metric": "rougeL_lcs_f1",
        "serving_config": dict(serving_config),
        "scope": FLOOR_SCOPE_WITHIN_PROCESS,
        "process_key": PROCESS_KEY,
    }


def _run_one_full_pass(
    heldout_rows: list[dict], adapter_ids: list[str], completion_fn, verbose: bool
) -> tuple[dict[str, float], dict[str, list[dict]]]:
    """One full held-out pass over EVERY adapter id, in order (adapter A
    finishes completely before adapter B starts). Factored out of
    `run_eval` so the n_runs averaging loop below can call it N times
    without duplicating the no-co-residency ordering -- the same rule the
    single-draw path always ran."""
    per_adapter: dict[str, float] = {}
    details: dict[str, list[dict]] = {} if verbose else {}

    for adapter_id in adapter_ids:
        scores: list[float] = []
        row_details: list[dict] = []
        for row in heldout_rows:
            prompt = row["messages"][0:2]
            raw = completion_fn(adapter_id, prompt)
            _, hypothesis = _split_think_and_hypothesis(raw)
            truth = row["feedback"]["free_text"]
            score = rouge_l_f1(hypothesis, truth)
            scores.append(score)
            if verbose:
                row_details.append({"commit_sha": row.get("commit_sha"), "score": score})

        per_adapter[adapter_id] = sum(scores) / len(scores) if scores else 0.0
        if verbose:
            details[adapter_id] = row_details

    return per_adapter, details


def run_eval(
    heldout_rows: list[dict],
    adapter_ids: list[str],
    completion_fn,
    base_url: str | None = None,
    verbose: bool = False,
    noise_floor: dict | None = None,
    serving_config: dict | None = None,
    n_runs: int | None = None,
) -> dict:
    """Run a FULL held-out pass for each adapter id, in order (adapter A
    finishes completely before adapter B starts -- the caller guarantees the
    id is currently loaded; this function never assumes two adapters are
    simultaneously routable/co-resident).

    `noise_floor` accepts the dict returned by `measure_noise_floor_sync`
    (or `eval_harness.measure_noise_floor`, provided its metric matches).
    Same amortisation rule as `eval_harness.compare_adapters`: this
    function never measures its own floor.

    `serving_config` states the config THIS run is running under and is
    resolved against the floor's captured config with the SAME rule
    `eval_harness.compare_adapters` uses: the metric check RAISES first and
    is unaffected; on the single-draw path a `compare_serving_config`
    mismatch (including an absent config on either side) DOWNGRADES the
    verdict to "not-measured" with `noise_floor_refused_reason` naming the
    field, `noise_floor` None, `noise_floor_detail` still carrying the
    floor dict, and `improved` unaffected -- nothing raises.

    `n_runs` mirrors `eval_harness.compare_adapters`'s parameter: None
    means 1 (today's arithmetic, byte-for-byte); an int below 1 raises
    `ValueError`. CRITICAL DIFFERENCE FROM `compare_adapters`: this
    module's averaged path loops runs on the OUTSIDE and keeps the
    existing FULL-PASS-PER-ADAPTER loop on the inside, so within a run
    adapter A finishes every row before adapter B starts -- pairing is
    therefore per RUN, not per row. This is deliberate: this module exists
    to make NO co-residency assumption (see module docstring), and
    interleaving prev/new per row here would reintroduce exactly the
    assumption it was built to remove. Both `compare_adapters` and this
    function feed the same `summarize_paired_runs`, so pairing granularity
    is a property of the CALLER while the paired-SE statistic itself is
    shared and can never drift between the two modules.
    `per_adapter[id]` becomes the mean of that adapter's per-run means.
    When verbose and averaging, each per-row detail dict gains a `run`
    index; in single-draw mode the verbose shape stays byte-identical to
    today.

    Returns {"per_adapter": {id: mean_score}, "prev", "new", "prev_score",
    "new_score", "delta", "improved", "metric", "noise_floor",
    "noise_floor_detail", "verdict", "noise_floor_note",
    "noise_floor_refused_reason", "n_runs", "single_draw",
    "single_draw_warning", "se_delta", "se_delta_independent", "se_prev",
    "se_new", "run_deltas"} (plus optional "details" when verbose, which
    stays LAST so the verbose shape is stable) where prev=adapter_ids[0]
    and new=adapter_ids[-1]. Empty heldout_rows returns zeroed scores with
    improved=False (mirrors eval_harness.compare_adapters). `improved` is
    preserved unchanged but DEMOTED -- never read or printed without
    `verdict` beside it.
    """
    if noise_floor is not None and noise_floor["metric"] != "rougeL_lcs_f1":
        raise NoiseFloorNotMeasuredError(
            "noise_floor was measured under metric "
            f"{noise_floor['metric']!r} but run_eval uses metric 'rougeL_lcs_f1'; "
            "a floor cannot size a delta measured under a different metric."
        )

    resolved_n_runs = 1 if n_runs is None else int(n_runs)
    if resolved_n_runs < 1:
        raise ValueError(
            f"n_runs must be at least 1, got {resolved_n_runs}; n_runs=1 is the "
            "single-draw path, not an error."
        )

    prev = adapter_ids[0] if adapter_ids else None
    new = adapter_ids[-1] if adapter_ids else None

    if resolved_n_runs == 1:
        per_adapter, details = _run_one_full_pass(heldout_rows, adapter_ids, completion_fn, verbose)
        prev_score = per_adapter.get(prev, 0.0) if prev is not None else 0.0
        new_score = per_adapter.get(new, 0.0) if new is not None else 0.0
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

        result = {
            "per_adapter": per_adapter,
            "prev": prev,
            "new": new,
            "prev_score": prev_score,
            "new_score": new_score,
            "delta": delta,
            "improved": delta > 0,
            "metric": "rougeL_lcs_f1",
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
            "yardstick": yardstick,
        }
        if verbose:
            result["details"] = details
        return result

    # --- averaged path (n_runs >= 2): runs on the OUTSIDE, full pass per
    # adapter on the INSIDE -- never interleaved by row. ---------------------
    if not adapter_ids:
        # Mirrors the single-draw path's empty-adapter_ids zeroed shape --
        # summarize_paired_runs has nothing to pair over here.
        result = {
            "per_adapter": {},
            "prev": None,
            "new": None,
            "prev_score": 0.0,
            "new_score": 0.0,
            "delta": 0.0,
            "improved": False,
            "metric": "rougeL_lcs_f1",
            "noise_floor": None,
            "noise_floor_detail": noise_floor,
            "verdict": "not-measured",
            "noise_floor_note": format_noise_floor_note(noise_floor, None),
            "noise_floor_refused_reason": None,
            "n_runs": resolved_n_runs,
            "single_draw": False,
            "single_draw_warning": None,
            "se_delta": None,
            "se_delta_independent": None,
            "se_prev": None,
            "se_new": None,
            "run_deltas": None,
            "yardstick": YARDSTICK_NONE,
        }
        if verbose:
            result["details"] = {}
        return result

    per_adapter_run_means: dict[str, list[float]] = {aid: [] for aid in adapter_ids}
    details: dict[str, list[dict]] = {} if verbose else {}

    for run_idx in range(resolved_n_runs):
        run_per_adapter, run_details = _run_one_full_pass(
            heldout_rows, adapter_ids, completion_fn, verbose
        )
        for adapter_id in adapter_ids:
            per_adapter_run_means[adapter_id].append(run_per_adapter[adapter_id])
        if verbose:
            for adapter_id, row_details in run_details.items():
                for entry in row_details:
                    entry["run"] = run_idx
                details.setdefault(adapter_id, []).extend(row_details)

    per_adapter = {
        adapter_id: sum(means) / len(means)
        for adapter_id, means in per_adapter_run_means.items()
    }

    prev_run_means = per_adapter_run_means.get(prev, []) if prev is not None else []
    new_run_means = per_adapter_run_means.get(new, []) if new is not None else []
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
                f"{noise_floor.get('n_runs')!r} but this run averaged "
                f"n_runs={resolved_n_runs}; a floor's stdev and a run's "
                "standard error are both N-dependent statistics, so they are "
                "not the same measurement at different N."
            )
        if noise_floor_refused_reason is None:
            noise_floor_value = select_floor_value(noise_floor)

    result = {
        "per_adapter": per_adapter,
        "prev": prev,
        "new": new,
        "prev_score": summary["prev_score"],
        "new_score": summary["new_score"],
        "delta": delta,
        "improved": delta > 0,
        "metric": "rougeL_lcs_f1",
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
        "yardstick": YARDSTICK_SE_DELTA,
    }
    if verbose:
        result["details"] = details
    return result


# --- --mock: built-in deterministic fake sidecar (no network) -------------------


def _default_mock_rows() -> list[dict]:
    return [
        {
            "commit_sha": "mock-sha-1",
            "messages": [
                {"role": "system", "content": "You are an AI Twin of the user. The user is demo-dev."},
                {"role": "tool", "content": "code committed\n<code>\ndiff for mock-sha-1\n</code>"},
                {"role": "twin", "content": "<think>\n\n</think>\n\n"},
                {"role": "user", "content": "fixed the null check bug in the parser"},
            ],
            "feedback": {"free_text": "fixed the null check bug in the parser"},
        },
        {
            "commit_sha": "mock-sha-2",
            "messages": [
                {"role": "system", "content": "You are an AI Twin of the user. The user is demo-dev."},
                {"role": "tool", "content": "code committed\n<code>\ndiff for mock-sha-2\n</code>"},
                {"role": "twin", "content": "<think>\n\n</think>\n\n"},
                {"role": "user", "content": "added retry logic to the network client"},
            ],
            "feedback": {"free_text": "added retry logic to the network client"},
        },
    ]


def _make_mock_completion_fn(heldout_rows: list[dict], adapter_ids: list[str]):
    """A deterministic fake sidecar: the FIRST adapter id ("prev") answers
    poorly, the LAST ("new") answers with the exact truth -- so --mock always
    demonstrates a clear, deterministic improvement with zero network access."""
    prev_id = adapter_ids[0] if adapter_ids else None
    truth_by_tool: dict[str, str] = {row["messages"][1]["content"]: row["feedback"]["free_text"] for row in heldout_rows}

    def fn(adapter_id: str, messages: list) -> str:
        tool_content = messages[1]["content"]
        truth = truth_by_tool.get(tool_content, "")
        if adapter_id == prev_id:
            return "<think>\nscripted prev-adapter reasoning\n</think>\n\na not-quite-right guess"
        return f"<think>\nscripted new-adapter reasoning\n</think>\n\n{truth}"

    return fn


def _mock_serving_config() -> dict:
    """Describes what the built-in --mock fake sidecar actually is, so the
    mock path is self-consistent and its verdict still classifies: device
    "cpu", dtype "float32", load_4bit False, engine "mock", request_mode
    "serial", no sampling."""
    return build_serving_config(
        device="cpu",
        dtype="float32",
        load_4bit=False,
        engine="mock",
        request_mode="serial",
        temperature=None,
        top_p=None,
        do_sample=False,
    )


# --- CLI -------------------------------------------------------------------------

# The ONLY four fields --serving-config may state: the operator (a separate
# process/box running the sidecar) is the only one who can legitimately know
# these. Everything else -- generation params, request mode -- is owned by
# the code that makes the call (see _parse_serving_config_arg below).
_OPERATOR_OWNED_SERVING_CONFIG_KEYS = {"device", "dtype", "load_4bit", "engine"}


def _parse_serving_config_arg(raw: str) -> dict:
    """Parse and validate the raw --serving-config JSON string. Accepts
    EXACTLY the four keys an operator can legitimately know about a
    separate sidecar process; any other key -- including a generation
    parameter or the request mode -- is rejected, because `_call_sidecar`
    hardcodes its own temperature and `run_eval` issues one request at a
    time in a plain loop, so THIS module already knows those values and an
    operator-supplied contradiction would be a lie in the record.

    Raises `ValueError` (never `argparse.ArgumentTypeError`) so the caller
    turns a bad flag into a clean `return 2` from `main` instead of an
    uncaught `SystemExit` from argparse's own `type=` error handling --
    `rc = main([...])` must be able to observe the exit code as a normal
    return value in tests.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--serving-config is not valid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("--serving-config must be a JSON object")

    unknown = set(data) - _OPERATOR_OWNED_SERVING_CONFIG_KEYS
    if unknown:
        raise ValueError(
            "--serving-config accepts only device, dtype, load_4bit, engine -- "
            f"rejected key(s): {', '.join(sorted(unknown))}. The generation params "
            "and the request mode are owned by the code that makes the call, not "
            "by the operator."
        )
    missing = _OPERATOR_OWNED_SERVING_CONFIG_KEYS - set(data)
    if missing:
        raise ValueError(
            "--serving-config is missing required key(s): " + ", ".join(sorted(missing))
        )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-adapter-at-a-time before/after held-out ROUGE-L eval."
    )
    parser.add_argument("--heldout", help="Held-out rows JSONL path (default: built-in --mock rows).")
    parser.add_argument("--prev", help="Previous adapter id.")
    parser.add_argument("--new", help="New adapter id.")
    parser.add_argument("--adapters", help="Comma-separated adapter ids, evaluated in order.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run with a built-in deterministic fake sidecar (no network).")
    parser.add_argument(
        "--noise-floor",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Re-run the baseline arm N times before comparing, to size the "
            "delta against measured run-to-run noise. Costs N extra full "
            "held-out passes. Omit (default) to skip measurement entirely, "
            "matching today's behavior byte-for-byte. The floor is recorded "
            "against the serving config it was measured under (--serving-"
            "config) and will NOT be applied to a comparison running under "
            "a different one -- it is refused instead."
        ),
    )
    parser.add_argument(
        "--serving-config",
        default=None,
        metavar="JSON",
        dest="serving_config",
        help=(
            'JSON object stating device/dtype/load_4bit/engine, e.g. '
            '\'{"device":"cpu","dtype":"float32","load_4bit":false,"engine":"vllm"}\'. '
            "Required for a non-mock run that also passes --noise-floor -- a "
            "floor is only valid for the serving config it was measured "
            "under. Generation params and request mode are NOT accepted "
            "here; this module already owns those."
        ),
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=None,
        metavar="N",
        dest="n_runs",
        help=(
            "Average EACH arm over N runs and judge the delta against its "
            "own paired standard error (se_delta) instead of a single draw. "
            "Costs N times BOTH arms' held-out passes. Omitting this flag "
            "(default) yields a SINGLE-DRAW-labelled record whose delta is "
            "a coin flip near any boundary -- see the printed "
            "single_draw_warning when it is omitted."
        ),
    )
    args = parser.parse_args(argv)

    if args.heldout:
        with open(args.heldout) as f:
            heldout_rows = [json.loads(line) for line in f if line.strip()]
    else:
        heldout_rows = _default_mock_rows()

    if args.adapters:
        adapter_ids = [a.strip() for a in args.adapters.split(",") if a.strip()]
    elif args.prev or args.new:
        adapter_ids = [args.prev or "prev", args.new or "new"]
    else:
        adapter_ids = ["v_prev", "v_new"]

    if args.mock:
        completion_fn = _make_mock_completion_fn(heldout_rows, adapter_ids)
    else:
        def completion_fn(adapter_id, messages):
            return _call_sidecar(adapter_id, messages, base_url=args.base_url)

    # Resolve the serving config THIS run states it is running under. An
    # explicit --serving-config always wins (even alongside --mock); a bare
    # --mock falls back to _mock_serving_config() so the mock path is
    # self-consistent; a real (non-mock) run with no flag stays None here
    # and is caught by the guard below if a floor was also requested.
    if args.serving_config is not None:
        try:
            raw_serving_config = _parse_serving_config_arg(args.serving_config)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        resolved_serving_config = build_serving_config(
            device=raw_serving_config["device"],
            dtype=raw_serving_config["dtype"],
            load_4bit=raw_serving_config["load_4bit"],
            engine=raw_serving_config["engine"],
            request_mode="serial",  # run_eval issues one request at a time
            temperature=0,  # matches _call_sidecar's own hardcoded value
            do_sample=False,  # temperature=0 implies no sampling
            top_p=None,
        )
    elif args.mock:
        resolved_serving_config = _mock_serving_config()
    else:
        resolved_serving_config = None

    # CLI default is 0 (NOT the API's DEFAULT_NOISE_FLOOR_N=5), so an
    # omitted flag with no env var set preserves today's behavior
    # byte-for-byte and the 3.5x generation cost is never incurred by
    # surprise (T-4z1-04).
    resolved_noise_floor_n = resolve_n_runs(args.noise_floor, default=0)

    # A floor is only valid for the serving config it was measured under.
    # A real (non-mock) run that asks for a floor without stating one is
    # refused BEFORE the measurement call -- zero generation passes, zero
    # network access -- rather than minting a floor no comparison could
    # ever legitimately apply. The no-floor path is unaffected: this check
    # is gated on resolved_noise_floor_n being non-zero.
    if resolved_noise_floor_n and resolved_serving_config is None:
        print(
            "error: --serving-config is required when --noise-floor is set on a "
            "non-mock run -- a floor is only valid for the serving config it was "
            "measured under, and the measured transfer error across serving "
            "configs (4-bit vs bf16 ~2.8x, serial vs concurrent 4.6x) is larger "
            "than the difference between two different machines.",
            file=sys.stderr,
        )
        return 2

    if resolved_noise_floor_n:
        noise_floor = measure_noise_floor_sync(
            heldout_rows, adapter_ids[0], completion_fn, n_runs=resolved_noise_floor_n,
            serving_config=resolved_serving_config,
        )
    else:
        noise_floor = None

    result = run_eval(
        heldout_rows,
        adapter_ids,
        completion_fn,
        base_url=args.base_url,
        serving_config=resolved_serving_config,
        verbose=args.verbose,
        noise_floor=noise_floor,
        n_runs=args.n_runs,
    )
    print(json.dumps(result))
    print(format_verdict_line(result))
    print(result["noise_floor_note"])
    if result["single_draw_warning"] is not None:
        print(result["single_draw_warning"])

    if args.mock:
        print(
            f"OK prev={result['prev']} new={result['new']} "
            f"delta={result['delta']:.4f} improved={result['improved']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
