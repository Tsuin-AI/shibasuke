"""Standalone RLVR reward harness -- graded (not sparse) reward for CodeAgent-
style code strings, computed by actually executing them in smolagents'
LocalPythonExecutor (v1.26.0).

Step 1 of an RLVR-for-coding effort: measure the reward density of
SmolLM3-3B code outputs BEFORE any training, via a clean library seam
(score_code / score_batch) that can later be dropped straight into the
GRPO reward function unchanged.

The reward ladder is graded so downstream GRPO reward functions get dense
signal instead of a single pass/fail bit:

    does_not_parse < parses < executes < final_answer < passes

- does_not_parse: the code has a syntax error (smolagents cannot even
  parse it into an AST).
- parses: the code parses but raises during execution (undefined name,
  forbidden import, runtime exception, ...).
- executes: the code runs cleanly to completion but never calls
  final_answer(...).
- final_answer: the code calls final_answer(...) (a real answer was
  produced), but either no `expected` value was supplied, or the produced
  answer does not match `expected`.
- passes: the code calls final_answer(...) AND the produced answer
  matches the caller-supplied `expected` (value equality or predicate).

No new pip dependency: standard library + the already-installed
smolagents package only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

try:
    from smolagents import FinalAnswerTool  # type: ignore
    from smolagents.local_python_executor import (  # type: ignore
        InterpreterError,
        LocalPythonExecutor,
    )
except ImportError:  # pragma: no cover - already-installed dependency
    FinalAnswerTool = None  # type: ignore
    InterpreterError = Exception  # type: ignore
    LocalPythonExecutor = None  # type: ignore


# Ordered reward ladder -- index order encodes strictly-increasing quality.
BUCKETS: tuple[str, ...] = ("does_not_parse", "parses", "executes", "final_answer", "passes")

# Each level is assigned the reward of the highest bucket it reaches (no
# summation across levels).
DEFAULT_WEIGHTS: dict[str, float] = {
    "does_not_parse": 0.0,
    "parses": 0.25,
    "executes": 0.5,
    "final_answer": 0.75,
    "passes": 1.0,
}

_ERROR_MESSAGE_MAX_LEN = 500


@dataclass(frozen=True)
class ScoreResult:
    """The graded outcome of scoring a single code string.

    Attributes:
        bucket: One of BUCKETS -- the reward-ladder rung reached.
        reward: The scalar reward for `bucket` (from the resolved weights).
        is_final_answer: Whether the executed code called final_answer(...).
        output_repr: repr() of the executor output when is_final_answer is
            True, else None.
        error_class: The exception type name (e.g. "InterpreterError") when
            execution raised, else None.
        error_message: First line of the raised error, truncated to a sane
            length, else None.
        logs: Captured stdout (CodeOutput.logs), empty string when none.
    """

    bucket: str
    reward: float
    is_final_answer: bool
    output_repr: str | None = None
    error_class: str | None = None
    error_message: str | None = None
    logs: str = ""


def _build_executor(authorized_imports: list[str], timeout_seconds: int) -> Any:
    """Construct a fresh LocalPythonExecutor with final_answer wired in.

    The empty default authorized_imports allowlist is the security default
    (see the module threat model) -- callers widening it accept
    sandbox-escape risk, since a broader allowlist lets untrusted code
    reach more of the standard library / filesystem / network.
    """
    if LocalPythonExecutor is None or FinalAnswerTool is None:
        raise RuntimeError(
            "rlvr_reward_harness requires the 'smolagents' package "
            "(expected already installed at smolagents==1.26.0 in this "
            "environment's venv, e.g. tsuin_server2/.venv310). "
            "Install it, or pass an `executor` explicitly for tests."
        )
    executor = LocalPythonExecutor(
        additional_authorized_imports=authorized_imports,
        timeout_seconds=timeout_seconds,
    )
    # Required before the first executor(code) call, or it crashes
    # (static_tools is None until send_tools has run at least once).
    executor.send_tools({"final_answer": FinalAnswerTool()})
    return executor


def _first_line(message: str, max_len: int = _ERROR_MESSAGE_MAX_LEN) -> str:
    line = message.splitlines()[0] if message else ""
    return line if len(line) <= max_len else line[:max_len] + "..."


def _check_expected(output: Any, expected: Any) -> bool:
    """Return True when `output` satisfies `expected` (value or predicate)."""
    if callable(expected):
        return bool(expected(output))
    return output == expected


def score_code(
    code: str,
    expected: Any = None,
    *,
    weights: dict[str, float] | None = None,
    authorized_imports: list[str] | None = None,
    timeout_seconds: int = 30,
    executor: Any = None,
) -> ScoreResult:
    """Score a single code string on the graded reward ladder.

    Args:
        code: The code string to execute (untrusted -- see threat model).
        expected: Optional expected final-answer value, or a predicate
            callable(output) -> bool. Only consulted when the code reaches
            the final_answer bucket; a mismatch never demotes below
            final_answer.
        weights: Override for DEFAULT_WEIGHTS (bucket -> scalar reward).
        authorized_imports: Extra imports to allow inside the sandboxed
            executor. Defaults to none -- do NOT widen this by default (see
            threat model T-7xr-01).
        timeout_seconds: Passed straight to LocalPythonExecutor; bounds
            runaway/infinite-loop code (see threat model T-7xr-02). No
            separate timeout machinery is built here.
        executor: Inject a pre-built executor (e.g. a stub) for testability;
            when None a fresh one is built per call.

    Returns:
        A ScoreResult with the reached bucket, its scalar reward, and
        diagnostic fields (is_final_answer, output_repr, error_class,
        error_message, logs).
    """
    resolved_weights = weights or DEFAULT_WEIGHTS
    exec_ = executor if executor is not None else _build_executor(authorized_imports or [], timeout_seconds)

    try:
        result = exec_(code)
    except InterpreterError as e:
        message = str(e)
        bucket = "does_not_parse" if message.startswith("Code parsing failed") else "parses"
        return ScoreResult(
            bucket=bucket,
            reward=resolved_weights[bucket],
            is_final_answer=False,
            error_class=type(e).__name__,
            error_message=_first_line(message),
            logs="",
        )

    logs = result.logs or ""
    is_final_answer = bool(result.is_final_answer)

    if not is_final_answer:
        bucket = "executes"
        return ScoreResult(
            bucket=bucket,
            reward=resolved_weights[bucket],
            is_final_answer=False,
            output_repr=None,
            logs=logs,
        )

    bucket = "final_answer"
    if expected is not None and _check_expected(result.output, expected):
        bucket = "passes"

    return ScoreResult(
        bucket=bucket,
        reward=resolved_weights[bucket],
        is_final_answer=True,
        output_repr=repr(result.output),
        logs=logs,
    )


@dataclass(frozen=True)
class RewardDensity:
    """Aggregate reward-density stats over a batch of ScoreResults."""

    mean: float
    counts: dict[str, int]
    fractions: dict[str, float]


@dataclass(frozen=True)
class BatchResult:
    """Per-item scores plus the aggregate reward density for a batch."""

    results: list[ScoreResult]
    density: RewardDensity


def _coerce_item(item: Any) -> tuple[str, Any]:
    """Normalize a batch item to a (code, expected) pair.

    Accepts a bare code string, a (code, expected) tuple/list, or a mapping
    with keys "code" and optional "expected".
    """
    if isinstance(item, str):
        return item, None
    if isinstance(item, Mapping):
        return item["code"], item.get("expected")
    if isinstance(item, Sequence):
        code, expected = item[0], item[1]
        return code, expected
    raise TypeError(f"Unsupported batch item type: {type(item).__name__}")


def score_batch(
    items: Iterable[Any],
    *,
    weights: dict[str, float] | None = None,
    authorized_imports: list[str] | None = None,
    timeout_seconds: int = 30,
) -> BatchResult:
    """Score many code strings and compute the aggregate reward density.

    Args:
        items: An iterable where each item is a bare code string, a
            (code, expected) pair, or a {"code": ..., "expected": ...}
            mapping. A fresh executor is built per item, so one item's
            state (or a raised error) never leaks into the next and never
            aborts the rest of the batch.
        weights: Override for DEFAULT_WEIGHTS.
        authorized_imports: Extra imports to allow (see score_code).
        timeout_seconds: Per-item timeout (see score_code).

    Returns:
        A BatchResult with per-item results (input order preserved) and a
        RewardDensity (mean reward + per-bucket counts/fractions).
    """
    results: list[ScoreResult] = []
    for item in items:
        code, expected = _coerce_item(item)
        results.append(
            score_code(
                code,
                expected,
                weights=weights,
                authorized_imports=authorized_imports,
                timeout_seconds=timeout_seconds,
            )
        )

    total = len(results)
    mean = (sum(r.reward for r in results) / total) if total else 0.0
    counts = {b: 0 for b in BUCKETS}
    for r in results:
        counts[r.bucket] += 1
    fractions = {b: (counts[b] / total if total else 0.0) for b in BUCKETS}

    return BatchResult(results=results, density=RewardDensity(mean=mean, counts=counts, fractions=fractions))


def format_density_table(batch: BatchResult) -> str:
    """Render a printable ASCII reward-density table for `batch`.

    Pure string building (no printing) so it is unit-testable and reusable
    by the CLI demo.
    """
    weights = DEFAULT_WEIGHTS
    lines = [f"{'bucket':<16}{'weight':>8}{'count':>8}{'fraction':>10}"]
    for bucket in BUCKETS:
        count = batch.density.counts[bucket]
        fraction_pct = batch.density.fractions[bucket] * 100
        lines.append(f"{bucket:<16}{weights[bucket]:>8.2f}{count:>8d}{fraction_pct:>9.1f}%")
    lines.append(f"mean reward: {batch.density.mean:.4f}  (total items: {len(batch.results)})")
    return "\n".join(lines)


# One sample per bucket, in ladder order -- the zero-model self-check.
_SAMPLES: list[tuple[str, str, Any, str]] = [
    ("syntax_error", "x = =", None, "does_not_parse"),
    ("undefined_var", "print(undefined_var)", None, "parses"),
    ("clean_no_final_answer", "total = 1 + 1\nprint(total)", None, "executes"),
    ("final_answer_no_expected", "final_answer(6 * 7)", None, "final_answer"),
    ("final_answer_matches_expected", "final_answer(6 * 7)", 42, "passes"),
]


def main() -> int:
    """Zero-model self-checking CLI demo.

    Scores the built-in _SAMPLES (one per bucket), prints a per-sample
    summary and the reward-density table, then self-asserts every sample
    reached its expected bucket. No model, no network, no GPU, no new pip
    dependency.
    """
    items = [(code, expected) for _, code, expected, _ in _SAMPLES]
    batch = score_batch(items)

    all_ok = True
    for (label, _code, _expected, expected_bucket), result in zip(_SAMPLES, batch.results):
        snippet = result.output_repr or result.error_message or result.logs.strip()
        print(
            f"[{label}] bucket={result.bucket} reward={result.reward} "
            f"is_final_answer={result.is_final_answer} snippet={snippet!r}"
        )
        if result.bucket != expected_bucket:
            all_ok = False

    print()
    print(format_density_table(batch))
    print()

    if not all_ok:
        for (label, _code, _expected, expected_bucket), result in zip(_SAMPLES, batch.results):
            if result.bucket != expected_bucket:
                print(f"FAIL: sample {label!r} expected bucket {expected_bucket!r}, got {result.bucket!r}")
        return 1

    print("ALL SAMPLES OK")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
