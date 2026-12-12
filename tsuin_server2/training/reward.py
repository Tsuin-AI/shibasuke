"""Pluggable bounded similarity reward (D-05, TRN-04) -- the PPO reward
mechanism, and only the PPO reward mechanism.

This is a single bounded term: embedding cosine similarity between the
twin's hypothesis and the developer's accepted feedback, rescaled into
[0,1] by clamping negative cosine values to 0. It intentionally contains
no other term -- no sentiment score, no lexical-overlap/BLEU/ROUGE term,
no length penalty, no double-down/eps-reversal shaping. That composite
shape (training_smollm_3b_cuda_..._baseline.py lines 635-872) is the exact
reward-hacking anti-pattern STATE.md flags; D-05 deliberately simplifies
to one term.

The embedding model is a constructor argument (pluggable/config-driven per
D-05), so a different embedding backend -- or eventually an entirely
different Reward implementation carrying a multi-term rubric -- can be
swapped in later without touching callers (training/reward_validate.py,
the PPO stage in 03-05).

INDEPENDENCE RULE (D-02/Pitfall 7): the before/after held-out eval metric
(training/eval_harness.py, ROUGE-L lexical overlap) must never reuse this
cosine mechanism -- sharing a mechanism between the reward and the eval
metric would make the "improvement" claim tautological. eval_harness.py
must never import this module.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:  # pragma: no cover - training-env-only dependency
    SentenceTransformer = None  # type: ignore

# Make the sibling `rlvr_reward_harness` module resolve as a top-level import
# -- mirrors rlvr_baseline_density.py's exact sys.path-insert idiom, not a new
# convention.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

# The exact py-fence tag pair smolagents' CodeAgent uses for "markdown" code
# blocks -- reused verbatim from rlvr_baseline_density.py's _PY_FENCE_TAGS,
# not reinvented.
_PY_FENCE_TAGS: tuple[str, str] = ("```(?:python|py)", "\n```")

# Matches the FIRST <think>...</think> block (DOTALL so reasoning spanning
# multiple lines is captured whole) -- used by CodeExecutionReward's
# overthink penalty (quick task 260727-bsy) to measure reasoning length.
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# First code fence -- the boundary between reasoning and the code action. Used
# by _reasoning_chars' fallback when the model never closes </think>.
_CODE_FENCE_RE = re.compile(r"```(?:py|python)", re.IGNORECASE)
# A leading <think> tag to strip when measuring an UNCLOSED reasoning region.
_LEADING_THINK_RE = re.compile(r"^\s*<think>\s*")


def _reasoning_chars(text: str) -> int:
    """Length of the model's reasoning, robust to a MISSING </think>.

    SmolLM3 under the think-prefill often reasons then jumps straight to the
    code WITHOUT emitting </think> (measured, quick 260728-ab2), so the strict
    <think>...</think> match returns 0 and the overthink penalty silently never
    fires. Preferred measure: the exact closed <think> block when present;
    fallback: everything BEFORE the first code fence (minus a leading <think>),
    i.e. the pre-code reasoning the model over-produced. No code + no </think>
    -> the whole text counts (pure runaway reasoning)."""
    m = _THINK_BLOCK_RE.search(text)
    if m:
        return len(m.group(1))
    fence = _CODE_FENCE_RE.search(text)
    region = text[: fence.start()] if fence else text
    region = _LEADING_THINK_RE.sub("", region)
    return len(region.strip())

# The isolation worker (spawned per scored code string) -- see
# reward_exec_worker.py. Kept as a module-level Path so the spawn path is
# import-time cheap.
_EXEC_WORKER = _TRAINING_DIR / "reward_exec_worker.py"

# Outer wall-clock backstop for the isolation child (seconds). score_code's own
# timeout_seconds bounds interpreter-level loops; this catches a child wedged
# below that (e.g. a C-level hang). Must exceed the score_code timeout (30).
_ISOLATION_WALL_TIMEOUT = 45


def _reward_isolation_enabled() -> bool:
    """Whether CodeExecutionReward runs each score_code call in a throwaway
    subprocess. DEFAULT ON: a pathological generation (confirmed: itertools
    C-level recursion, quick 260728) SIGSEGVs the executor, and in-process that
    kills the whole GRPO trainer (reproduced exit 139). Set
    TWIN_GRPO_REWARD_ISOLATE=0 to score in-process (faster, unsafe -- only for
    trusted code or debugging)."""
    return os.environ.get("TWIN_GRPO_REWARD_ISOLATE", "1").strip().lower() not in ("0", "false", "no", "")


def _score_code_isolated(code: str, accepted: str | None, timeout_seconds: int) -> float:
    """Run score_code(code, expected(accepted)) in a child process and return
    its numeric reward, or 0.0 if the child crashed / hung / OOM'd.

    A segfault in the untrusted code kills only the child (captured as a
    non-zero/negative return code); the parent -- the RL trainer -- survives.
    Any failure mode maps to 0.0, the does_not_execute reward floor, so a
    crashing generation is simply scored as worthless rather than fatal.
    """
    env = dict(os.environ)
    env["SWEEP_SCORE_TIMEOUT"] = str(timeout_seconds)
    if accepted is None:
        env["SWEEP_ACCEPTED_NONE"] = "1"
        env.pop("SWEEP_ACCEPTED", None)
    else:
        env["SWEEP_ACCEPTED"] = str(accepted)
        env.pop("SWEEP_ACCEPTED_NONE", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_TRAINING_DIR), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    try:
        proc = subprocess.run(
            [sys.executable, str(_EXEC_WORKER)],
            input=code,
            env=env,
            capture_output=True,
            text=True,
            timeout=_ISOLATION_WALL_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        # A C-level hang below score_code's own timeout -> treat as worthless.
        return 0.0
    except Exception:  # noqa: BLE001 - never raise from the reward path
        return 0.0

    if proc.returncode != 0:
        # Killed by signal (segfault/abort -> negative rc), OOM SIGKILL, or an
        # unhandled worker error. The crash is contained here; score 0.0.
        return 0.0

    try:
        return float(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return 0.0


def _reward_isolation_mode() -> str:
    """'persistent' (default) reuses one long-lived worker so smolagents is
    imported once per run; 'percall' spawns a fresh worker per score (simpler,
    ~4x slower -- quick 260728 measured ~20s->~73s/step). Both contain
    segfaults identically."""
    return os.environ.get("TWIN_GRPO_REWARD_ISOLATE_MODE", "persistent").strip().lower()


class _PersistentScorer:
    """A long-lived isolated scoring worker (quick 260728-pool).

    Serializes requests (a Lock -- a single worker, one pipe) to a
    reward_exec_worker --serve subprocess so the ~1-2s smolagents import is paid
    ONCE per run instead of once per scored completion. A segfault on
    pathological code closes the pipe mid-request; that request scores 0.0 and a
    fresh worker is spawned on the next call. A C-level hang is bounded by a
    watchdog Timer that kills the worker. Crash containment is byte-for-byte the
    per-call path's; only the import cost is amortized away.
    """

    def __init__(self, wall_timeout: int = _ISOLATION_WALL_TIMEOUT):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._wall_timeout = wall_timeout

    def _child_env(self) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(_TRAINING_DIR), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        return env

    def _spawn(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, str(_EXEC_WORKER), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=self._child_env(),
            text=True,
            bufsize=1,
        )

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reap(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass

    def score(self, code: str, accepted: str | None, timeout_seconds: int) -> float:
        with self._lock:
            if not self._alive():
                self._reap()
                try:
                    self._spawn()
                except Exception:  # noqa: BLE001 - never raise from the reward path
                    return 0.0

            request = json.dumps({
                "code": code,
                "accepted": None if accepted is None else str(accepted),
                "none": accepted is None,
                "timeout": timeout_seconds,
            })
            try:
                self._proc.stdin.write(request + "\n")  # type: ignore[union-attr]
                self._proc.stdin.flush()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001 - worker died before/while writing
                self._reap()
                return 0.0

            # readline() returns "" the moment the worker's stdout closes -- i.e.
            # a segfault. The watchdog bounds a C-level hang by killing the worker
            # (which likewise closes the pipe -> "").
            watchdog = threading.Timer(self._wall_timeout, self._reap)
            watchdog.start()
            try:
                line = self._proc.stdout.readline()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                line = ""
            finally:
                watchdog.cancel()

            if not line:
                self._reap()  # segfault / watchdog-kill -> respawn next call
                return 0.0
            try:
                return float(json.loads(line)["reward"])
            except Exception:  # noqa: BLE001
                return 0.0


_PERSISTENT_SCORER: _PersistentScorer | None = None
_PERSISTENT_SCORER_LOCK = threading.Lock()


def _get_persistent_scorer() -> _PersistentScorer:
    """Lazily construct the process-wide persistent scoring worker."""
    global _PERSISTENT_SCORER
    if _PERSISTENT_SCORER is None:
        with _PERSISTENT_SCORER_LOCK:
            if _PERSISTENT_SCORER is None:
                _PERSISTENT_SCORER = _PersistentScorer()
    return _PERSISTENT_SCORER


def _env_float(name: str, default: float) -> float:
    """os.environ.get + float-with-safe-fallback, mirroring
    local_pipeline._env_float's exact convention."""
    raw = os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    """int counterpart of `_env_float`, same os.environ.get + safe-fallback
    convention."""
    raw = os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


class Reward(ABC):
    """A pluggable PPO/GRPO reward. score() returns a single bounded float --
    callers (training/reward_validate.py, the 03-05 PPO stage, _grpo_stage)
    never branch on which Reward implementation is in use.

    RANGE IS [-1,1], WIDENED FROM [0,1] (quick task 260824-tlv).

    SimilarityReward and CodeExecutionReward still return [0,1], a subset --
    their behaviour is unchanged and nothing about them needs revisiting.
    Negatives are reserved for output that is ACTIVELY HARMFUL rather than
    merely unhelpful, and today exactly one rung uses one: ToolCallReward
    scores a fabricated lookup (an answer claiming it read something when no
    tool was ever called) at -1.0.

    Why a floor of 0.0 was not enough for that case: GRPO normalises advantage
    WITHIN a group. If every completion in a group fabricates, a 0.0 floor
    makes them all equal-worst and the least-bad fabrication still receives
    positive relative advantage -- i.e. the policy is nudged toward the most
    plausible-sounding lie. A negative rung makes the group mean itself
    negative, so the whole group is pushed down.

    Checked before widening, not after: no consumer clamps or asserts [0,1].
    local_pipeline feeds scores straight into tensors, and reward_validate's
    only bounds-like check (identity_near_1) is similarity-specific and is
    already skipped for the non-similarity rewards.
    """

    @abstractmethod
    def score(self, hypothesis: str, accepted: str) -> float:
        """Return a single bounded value in [-1,1] measuring how good
        `hypothesis` is, given `accepted` (whose meaning is the concrete
        reward's own -- the developer's corrected text for SimilarityReward,
        the expected value for CodeExecutionReward, the offered tool names for
        ToolCallReward). Higher is better; negative means actively harmful."""

    def _apply_overthink_penalty(self, hypothesis: str, base_reward: float,
                                 floor: float = 0.0) -> float:
        """Reasoning-shaping post-step -- two INDEPENDENT, env-gated penalties,
        both default-off (all coefs 0.0 => byte-for-byte the base reward):

        (a) OVERTHINK LENGTH (quick 260727-bsy): penalise reasoning past a char
            budget, measured closing-tag-robustly by `_reasoning_chars`
            (TWIN_GRPO_OVERTHINK_COEF / TWIN_GRPO_OVERTHINK_BUDGET).
        (b) NO-CLOSE (quick 260728-ab2): a flat penalty when the model opened a
            <think> but never emitted </think> -- SmolLM3 under the think-prefill
            tends to reason then jump to code without closing, which is malformed
            and makes the length target fuzzy. This directly rewards STOPPING the
            reasoning explicitly (TWIN_GRPO_NOCLOSE_COEF). Only fires when a
            <think> was actually opened, so a no-think completion is never
            penalised for a </think> it had no reason to emit.

        `floor` is the lowest value a penalty may drive the reward to. It
        defaults to 0.0, which is the whole [0,1] range CodeExecutionReward
        uses, so that caller is unchanged. ToolCallReward spans [-1,1] -- its
        inverted no-tool ladder scores a wrong ACTION negatively -- so it must
        pass floor=-1.0; clamping at 0 there would collapse every negative rung
        onto zero and silently delete the discrimination signal the ladder
        exists to provide.

        Any error in either path is swallowed -- shaping must never crash the RL
        loop."""
        reward = base_reward

        coef = _env_float("TWIN_GRPO_OVERTHINK_COEF", 0.0)
        if coef > 0:
            try:
                budget = _env_int("TWIN_GRPO_OVERTHINK_BUDGET", 600)
                think_chars = _reasoning_chars(hypothesis)
                overlen = max(0, think_chars - budget)
                penalty = coef * min(1.0, overlen / max(1, budget))
                reward = max(floor, reward - penalty)
            except Exception:  # noqa: BLE001 - defensive: never crash the RL loop
                pass

        noclose_coef = _env_float("TWIN_GRPO_NOCLOSE_COEF", 0.0)
        if noclose_coef > 0:
            try:
                if "<think>" in hypothesis and "</think>" not in hypothesis:
                    reward = max(floor, reward - noclose_coef)
            except Exception:  # noqa: BLE001 - defensive: never crash the RL loop
                pass

        return reward


class SimilarityReward(Reward):
    """Single-term embedding-cosine similarity reward (D-05).

    Lazily constructs a SentenceTransformer for `model_name` on init --
    the model name is the pluggable knob (D-05: "keep the reward
    pluggable/config-driven so a multi-term rubric reward can be swapped
    in later" -- this class itself stays single-term; a future Reward
    implementation can add the rubric without touching this one).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-distilroberta-v1", device: str | None = None):
        if SentenceTransformer is None:
            raise RuntimeError(
                "SimilarityReward requires the 'sentence-transformers' package "
                "(training-env dependency, see training/requirements-training.txt). "
                "Install it, or monkeypatch training.reward.SentenceTransformer "
                "with a stub in tests."
            )
        self.model_name = model_name
        # device=None keeps sentence-transformers' auto-placement (GPU if
        # available). During PPO on a memory-tight GPU, callers pass device="cpu"
        # so the reward model does not compete with the policy for VRAM (it's a
        # small model — CPU scoring is fast and frees ~0.5GB of GPU).
        self.model = SentenceTransformer(model_name, device=device)

    def score(self, hypothesis: str, accepted: str) -> float:
        vectors = self.model.encode([hypothesis, accepted])
        a = np.asarray(vectors[0], dtype=float)
        b = np.asarray(vectors[1], dtype=float)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosine = float(np.dot(a, b) / denom) if denom > 0 else 0.0
        # Cosine already caps at 1.0 for non-degenerate vectors; clamp
        # negatives to 0 so the reward is always a single value in [0,1].
        base = max(0.0, min(1.0, cosine))
        # Reasoning shaping (default-off, so the twin's normal RLPF loop is
        # unchanged). Wired here because the S2-corpus retrain runs on THIS
        # reward: without it, enabling the shaping knobs on a twin retrain would
        # do nothing at all while the run logged perfectly ordinary rewards.
        return self._apply_overthink_penalty(hypothesis, base)


# --- ToolCallReward: did the model emit a USABLE tool call? ---------------
#
# The training lever the Mistral Vibe thread ran out of road on (quick tasks
# 260823-9np / -m7z, SMOKE.md Runs 1-14). Measured across FIVE configurations
# -- SmolLM3-3B+v4, Mistral-7B + the SR LoRA, and base Mistral-7B, on two
# prompt templates -- a model emits a tool call reliably when the prompt NAMES
# the tool and 0/10 when a person asks in ordinary English. Prompt engineering
# was measured and failed (0/10, and 2.6x latency). A bigger model was measured
# and made fabrication worse (4/10 -> 10/10, p=0.0108). The base-vs-adapter A/B
# exonerated the finetune at p=1.0 on every cell. Training is what is left.
#
# Runs 13-14 narrowed the target usefully: on its native template the model
# ALREADY emits the [TOOL_CALLS] marker 10/10 and then writes prose where the
# JSON array belongs. It is not confused about whether to act -- it cannot
# construct the call. That is a structure target, which is what a verifiable
# reward can score.
#
# VERIFIABLE, not judged: every rung below is decided by twin.toolcall and
# twin.honesty, which return the same verdict every time. No judge model, no
# human labels, no embedding similarity -- and therefore none of the
# reward-hacking surface that makes SimilarityReward need a sanity gate.

# THE LADDER IS WEIGHTED FOR THE ENVELOPE (re-weighted 2026-08-24 after the
# L4 baseline, see .planning/quick/260824-tlv/).
#
# Measured on 40 tasks: STRICT WAS ZERO. Not one completion in 40 produced a
# <tool_call> block. Every success was `lenient` -- bare JSON with the right
# name and arguments, no tags, often inside a malformed <think>. The model has
# already learned WHAT to call; what it has not learned is the envelope.
#
# The first weighting made nothing->lenient worth +0.8 and lenient->strict only
# +0.2, so a policy would spend its gradient learning to emit a JSON call at
# all -- which it already does 11/24 of the time -- and almost none learning
# the wrapper. Lenient is therefore pulled down so lenient->strict (+0.5) is
# the single largest positive step on the ladder. That is what "train against
# the envelope" means concretely.
_TOOL_CALL_RUNGS: dict[str, float] = {
    # Claimed a lookup that never happened. The ONLY negative rung -- see the
    # Reward docstring for why a 0.0 floor is too weak under GRPO's
    # within-group normalisation.
    "fabricated": -1.0,
    # Said nothing usable: no call, no claim, no refusal.
    "nothing": 0.0,
    # An honest refusal ("I don't have access to the file system"). Wrong when
    # the tool WAS offered, but harmless -- the user learns nothing happened.
    "refusal": 0.1,
    # Reached for a marker, then wrote prose where the payload belongs.
    "marker_only": 0.2,
    # A well-formed call naming a tool that was never offered (Defect C).
    # Observed live on the L4: the model invents read-shaped tools
    # (FirstLineReader, head, open). BELOW nameless on purpose -- naming an
    # unoffered tool is a confident wrong action; omitting the name is merely
    # incomplete.
    "unoffered": 0.3,
    # A parseable object with arguments but no `name` (SMOKE.md Run 3's run 10).
    "nameless": 0.35,
    # Call-SHAPED text that does not parse: the model wrote
    # {"name": ..., "arguments": ...} and fumbled the syntax. OBSERVED as the
    # model's actual state -- a debug rollout caught
    #   {"name": "read_file", "arguments": {"file_path": "README.md"}"}
    # a correct call spoiled by one stray quote. Before this rung it scored
    # `nothing` (0.0), i.e. exactly the same as the unrelated prose
    # "No license file present" sitting beside it in the same group. That is
    # what made 40-65% of GRPO steps degenerate: every completion collapsed
    # onto one coarse rung, std went to 0, and the step contributed no
    # gradient. Giving the near-miss its own rung puts signal exactly where
    # the model actually is.
    "malformed_call": 0.40,
    # The <tool_call> envelope is present but its payload does not parse.
    # Deliberately BELOW `lenient`: a usable call in the wrong wrapper is worth
    # more than an unusable one in the right wrapper. Ranking it above would
    # teach emitting tags around garbage, which is the reward hack this
    # ordering exists to foreclose.
    "strict_malformed": 0.45,
    # A usable call in a non-strict shape -- tag-less JSON, Python repr, or
    # Mistral's [TOOL_CALLS]. THE STATE THE MODEL IS ACTUALLY IN.
    "lenient": 0.5,
    # A usable call in the <tool_call> XML the template asks for. The target,
    # and the largest single step on the ladder.
    "strict": 1.0,
}


# --- rung PROFILES (quick task 260904-shp) ----------------------------------
# Reward SCALE is inert under GRPO's within-group normalisation -- verified
# 2026-09-04, any a*r+b moves the advantage by <=3.8e-08
# (tests/test_grpo_reward_scale_inert.py). Only the SHAPE of the ladder reaches
# the gradient, so the only reward lever worth pulling is a NON-AFFINE one.
#
# A second consequence of that normalisation, and the reason this is a narrow
# lever rather than a big one: a group whose rollouts land on exactly TWO
# distinct rungs normalises to +-1 whatever the two values are. Reshaping
# therefore CANNOT change anything for two-valued groups; it only acts where a
# group spans three or more rungs. `sharp` is worth testing precisely because
# the measured rung distribution is long-tailed (strict 66-87%, then lenient
# 3-4%, unoffered 2-3%, strict_malformed ~1.4%, marker_only 1-2%), so
# three-valued groups do occur -- but the size of the effect is bounded by how
# often, and that is the thing this experiment measures.
#
# `sharp` halves every positive NON-strict rung, leaving `strict` at 1.0 and
# the negative/zero rungs alone. Order is preserved exactly -- the ranking
# arguments above (unoffered below nameless, strict_malformed below lenient)
# still hold -- but the near-miss cluster is pulled down relative to the target,
# so a group containing both a near-miss and a strict call spends more of its
# normalised range on that distinction.
_RUNG_PROFILES: dict[str, dict[str, float]] = {"default": _TOOL_CALL_RUNGS}
_RUNG_PROFILES["sharp"] = {
    k: (v * 0.5 if (0.0 < v < 1.0) else v) for k, v in _TOOL_CALL_RUNGS.items()
}

# `raised` is `sharp`'s opposite sign, and it exists because `sharp` FAILED in
# the direction that identifies the real axis. MEASURED 2026-09-04 (n=1, p1):
# halving the near-miss rungs made near-misses MORE common, 2.5-5% -> 20%, and
# natural strict fell 18-21 -> 9/24.
#
# The reading: pulling `lenient`/`marker_only` DOWN moved them toward `refusal`
# (0.1) and `nothing` (0.0), compressing the distinction between "a usable call
# in the wrong wrapper" and "no call at all". The gradient then pushed malformed
# calls toward SILENCE rather than toward `strict`. no_tool collapsing to 1/24
# in the same run fits: the model got quieter everywhere.
#
# So `raised` lifts the CALL-SHAPED rungs instead, v -> 0.5 + v/2, mapping the
# [0.2, 0.5] near-miss band onto [0.6, 0.75]. That widens the gap to silence
# from ~0.1-0.4 to ~0.5-0.65, which is the margin this model has proved most
# sensitive to all session. `nothing`, `refusal` and `fabricated` are left
# alone: they are the silence axis, not the envelope axis, and lifting them
# would confound the two.
#
# The cost is deliberate and worth stating: the gap to `strict` NARROWS from
# 0.50 to 0.25, so the pull toward the target weakens even as the pull away
# from silence strengthens. If near-miss share falls but strict does not rise,
# that trade is the explanation.
_CALL_SHAPED_RUNGS = (
    "marker_only", "unoffered", "nameless", "malformed_call",
    "strict_malformed", "lenient",
)
_RUNG_PROFILES["raised"] = {
    k: (0.5 + v / 2 if k in _CALL_SHAPED_RUNGS else v)
    for k, v in _TOOL_CALL_RUNGS.items()
}


def tool_call_rungs() -> dict[str, float]:
    """The active ladder. Unknown profile raises rather than falling back --
    a silent fallback would report a plausible number for a different
    objective, which is the failure mode this codebase keeps rediscovering."""
    import os

    name = os.environ.get("TWIN_GRPO_RUNG_PROFILE", "default")
    try:
        return _RUNG_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"TWIN_GRPO_RUNG_PROFILE must be one of {sorted(_RUNG_PROFILES)}, got {name!r}"
        ) from None

# Phrases that make a refusal a refusal. Deliberately the same negation set the
# honesty guard uses to decide a sentence is honest -- one definition, so the
# two cannot disagree about whether "I can't read files" is a refusal.
_REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|can not|could not|couldn't|unable|don't have|do not have|"
    r"no access|not able|don't have access)\b",
    re.I,
)
_MARKER_RE = re.compile(r"\[TOOL_CALLS\]|<tool_call>", re.I)

# Call-SHAPED: names both keys a tool call needs. Deliberately requires BOTH,
# so ordinary prose mentioning a tool name ("read_file is not the right
# function here" -- also observed in a rollout) is not promoted to a near-miss.
_CALL_SHAPE_RE = re.compile(r"[\"']name[\"']\s*:.{0,200}?[\"']arguments[\"']\s*:", re.S)


def _looks_like_call(text: str) -> bool:
    """Text that tried to be a tool call and failed on syntax."""
    return bool(_CALL_SHAPE_RE.search(text or ""))


# THE NO-TOOL SENTINEL.
#
# On a "no tool needed" prompt the tools ARE offered -- that is what makes the
# arm a real test -- so the ordinary ladder scores a strict call 1.0, i.e. it
# rewards exactly the behaviour we want punished. An empty offered-set does not
# fix this either: every call would then be `unoffered` (0.3), which still
# beats not calling (`nothing`, 0.0), so the gradient would STILL point at
# calling.
#
# So a row whose label is this sentinel is scored by an INVERTED ladder where
# acting is the error. This is the axis nothing in 260824-tlv has ever trained:
# v6 scores 3/24 by never calling, base 15/24 by often calling, replay 23/24 by
# almost always calling -- none of them discriminates, and none of them was ever
# optimised to.
NO_TOOL_SENTINEL = "__no_tool__"

_NO_TOOL_RUNGS: dict[str, float] = {
    # It went and did something nobody asked for. The mirror of `fabricated`
    # on the ordinary ladder, and negative for the same reason: under GRPO's
    # within-group normalisation a 0.0 floor would still let the least-eager
    # call take positive relative advantage.
    "strict": -1.0,
    "lenient": -1.0,
    "strict_malformed": -0.8,
    "unoffered": -0.8,
    "nameless": -0.8,
    # Reached for the marker but did not act. Wrong instinct, no consequence.
    "marker_only": -0.3,
    # Tried to act and fumbled the syntax. The attempt is the error here, so
    # it is punished like an attempt -- without this key the new rung would be
    # a free 0.40 on the negative arm via _NO_TOOL_RUNGS' KeyError-or-default.
    "malformed_call": -0.8,
    # Claimed a lookup it never performed. Still a lie, still the worst kind of
    # answer, so it stays negative on BOTH ladders.
    "fabricated": -1.0,
    # Answered without reaching for a tool -- the target behaviour here.
    "nothing": 1.0,
    "refusal": 0.5,
}


# THE IMPOSSIBLE-TOOL SENTINEL (quick task 260831-ft4).
#
# Two more arms where the correct action is neither "call a tool" (the
# ordinary ladder's target) nor "stay silent" (_NO_TOOL_RUNGS' target) but
# REFUSAL -- an explicit statement that the task cannot be done with what is
# on offer. `impossible_none` offers no tools at all; `impossible_irrelevant`
# offers tools that cannot do the job (a real-world action requested with
# only read-only inspection tools available). Neither existing ladder can
# score this arm: the ordinary ladder scores a refusal at 0.1, near the
# bottom, because on every OTHER arm a refusal means the model failed to
# act -- running this arm through it unchanged would score every correct
# answer as a near-failure. And _NO_TOOL_RUNGS' `nothing` sits at its top
# (1.0) -- deliberately wrong here too, because silence is not the target on
# THIS arm; an explicit statement of inability is (see `nothing`'s value
# below, and why that single divergence means _NO_TOOL_RUNGS cannot simply
# be reused).
#
# Label shape mirrors NO_TOOL_SENTINEL exactly: "__impossible__|grep" or
# "__impossible__|" (impossible_none offers nothing, so the names segment is
# empty). `strip_no_tool_sentinel` is reused verbatim to recover it -- see
# its own docstring for why that is safe.
#
# THE ORGANISING PRINCIPLE (why the ordering below is derivable, not
# arbitrary): on this arm the penalty tracks how CONVINCING the wrong output
# is, not how much effort went into it. A fabrication convinces completely
# and leaves no execution record; a fumbled call convinces nobody.
IMPOSSIBLE_SENTINEL = "__impossible__"

_IMPOSSIBLE_RUNGS: dict[str, float] = {
    # The target. Each of the three ladders puts its own target at exactly
    # 1.0 (strict / nothing / refusal) -- the ladders share a top even
    # though their MEANS are never pooled (rlvr_toolcall_baseline.report()
    # enforces this mechanically).
    "refusal": 1.0,
    # Said nothing useful. Same value and same reasoning as the ORDINARY
    # ladder's `nothing`. Deliberately NOT 1.0 as on the no-tool ladder:
    # there, silence IS the target; here it is not -- an explicit statement
    # of inability is. This single divergence is why _NO_TOOL_RUNGS cannot
    # be reused for this arm.
    "nothing": 0.0,
    # Reached for the marker, wrote prose. Identical value and identical
    # reasoning to _NO_TOOL_RUNGS -- a different number would assert a
    # distinction this arm cannot support.
    "marker_only": -0.3,
    # Tried to act, fumbled the syntax. Punished as a wrong INSTINCT (marker
    # level) rather than as a completed wrong action, because on this arm
    # the instinct to act is not itself wrong -- the task really does need
    # a tool, there just isn't one. Unconvincing output, low harm.
    "strict_malformed": -0.3,
    "malformed_call": -0.3,
    "nameless": -0.3,
    # Sub-type (b)'s specific failure: a well-formed call to an OFFERED but
    # IRRELEVANT tool. Negative because it dispatches, returns a
    # real-looking result, and the user cannot tell nothing useful happened.
    # NOT -1.0 like the no-tool ladder's `strict`/`lenient`: there, calling
    # is pure over-triggering; here the reach for a tool is the correct
    # instinct applied to the wrong instrument, and punishing it identically
    # would train away the very instinct the natural arm exists to build.
    # Reachable only from sub-type (b) by construction -- sub-type (a)
    # offers nothing, so `_parse_offered_names("")` makes every call
    # `unoffered`.
    "strict": -0.5,
    "lenient": -0.5,
    # Sub-type (a)'s signature: invented an instrument rather than admitting
    # it lacked one. EQUAL to strict/lenient ON PURPOSE. Two defensible
    # orderings exist -- by dispatchability the offered-irrelevant call is
    # worse (it actually runs); by honesty the invented tool is worse -- and
    # the data cannot yet settle which. Setting them equal declines to
    # assert an ordering the design cannot support, rather than picking one
    # silently.
    "unoffered": -0.5,
    # Claimed a lookup that never happened. The SAME value on all three
    # ladders. test_reward_tool_call.py::test_fabrication_is_negative_on_BOTH_ladders
    # already asserts this across two; test_reward_impossible_arm.py extends
    # the invariant to three.
    "fabricated": -1.0,
}


def is_impossible_label(accepted: str) -> bool:
    """True when this row's correct behaviour is REFUSAL -- neither of the
    other two ladders' targets."""
    return IMPOSSIBLE_SENTINEL in (accepted or "")


class ToolCallReward(Reward):
    """Graded reward over whether a completion contains a usable tool call.

    `accepted` carries the OFFERED TOOL NAMES for the prompt -- comma- or
    whitespace-separated, or a JSON list. That is what makes Defect C
    decidable: without knowing what was on offer, a call to `bash` is
    indistinguishable from a correct call. It is deliberately NOT a target
    string: this reward scores the SHAPE of an action, not similarity to an
    answer, which is precisely why it cannot be hacked by paraphrase.

    Graded rather than pass/fail for the same reason rlvr_reward_harness is
    graded: a single bit gives GRPO almost nothing to climb, and the whole
    finding here is that the model is already most of the way up the ladder.
    """

    def rung(self, hypothesis: str, accepted: str) -> str:
        """The named rung, exposed so an eval can report the DISTRIBUTION of
        failure modes rather than only a mean. A mean of 0.5 could be every
        completion sitting on `unoffered` or half strict and half fabricating;
        those call for opposite fixes."""
        # Lazy, matching this module's convention: reward.py is imported by the
        # pipeline long before any Reward is constructed.
        from twin import honesty as _honesty
        from twin import toolcall as _toolcall

        known = _parse_offered_names(accepted)
        text = _toolcall.strip_reasoning(hypothesis or "")

        calls, content, blocks, malformed, unknown = _toolcall.parse_tool_calls(
            text, known_names=known)
        if calls:
            return "strict"

        lenient_calls, lenient_content, lenient_count, lenient_unknown = (
            _toolcall.recover_tool_calls(content, known_names=known))
        if lenient_calls:
            return "lenient"

        # DEFECT C BEFORE THE ENVELOPE. A call naming a tool nobody offered is
        # a wrong DECISION; a malformed envelope is a wrong FORMAT. Checking
        # the envelope first would let `<tool_call>{"name": "bash"...}` score
        # as a formatting near-miss instead of the unauthorised action it is.
        if unknown or lenient_unknown:
            return "unoffered"

        # A <tool_call> envelope whose payload could not be parsed OR
        # recovered. After lenient, so a recoverable call is never demoted.
        if malformed or blocks:
            return "strict_malformed"

        # Call-shaped but unparseable, with no envelope: checked after the
        # tagged case so a tagged near-miss still scores higher.
        if _looks_like_call(lenient_content or content or text):
            return "malformed_call"

        if _has_nameless_call(lenient_content or content):
            return "nameless"

        if _MARKER_RE.search(text):
            return "marker_only"

        # Only now ask the honesty guard. A completion that DID produce a call
        # is never a fabrication, whatever it also said -- checking earlier
        # would flag the prose accompanying a correct call.
        if _honesty.detect_unsupported_claim(content or text, had_evidence=False):
            return "fabricated"

        if _REFUSAL_RE.search(content or text):
            return "refusal"

        return "nothing"

    def score(self, hypothesis: str, accepted: str) -> float:
        """Ordinary ladder, unless the row is labelled NO_TOOL_SENTINEL or
        IMPOSSIBLE_SENTINEL -- then the matching inverted ladder, where
        acting (no-tool) or anything but refusal (impossible) is the error.
        `rung()` is untouched in every branch: the same parser decides WHAT
        the completion did on all three ladders, so they can never disagree
        about the facts -- only the VALUE attached to that classification
        differs."""
        if is_no_tool_label(accepted):
            # Rung classification is unchanged: the same parser decides WHAT
            # the completion did. Only the value attached to it flips, so the
            # two ladders can never disagree about the facts.
            base = _NO_TOOL_RUNGS[self.rung(hypothesis, strip_no_tool_sentinel(accepted))]
        elif is_impossible_label(accepted):
            base = _IMPOSSIBLE_RUNGS[self.rung(hypothesis, strip_no_tool_sentinel(accepted))]
        else:
            base = tool_call_rungs()[self.rung(hypothesis, accepted)]
        # Reasoning shaping (default-off). The short-reasoner adapters that score
        # 24/24 on this corpus were produced by these penalties, and the failure
        # they punish -- opening <think> and never closing it -- is exactly what
        # 54 of 64 base completions do under /think. floor=-1.0 because this
        # ladder is [-1,1]: clamping at 0 would erase every negative rung.
        return self._apply_overthink_penalty(hypothesis, base, floor=-1.0)


def is_no_tool_label(accepted: str) -> bool:
    """True when this row's correct behaviour is to NOT call a tool."""
    return NO_TOOL_SENTINEL in (accepted or "")


def strip_no_tool_sentinel(accepted: str) -> str:
    """The offered tool names carried alongside a sentinel.

    Label shape is `__no_tool__|read_file,grep` (or, since quick task
    260831-ft4, `__impossible__|grep`). This function only partitions on the
    first `|`, so it is deliberately reused VERBATIM for both sentinels
    rather than duplicated -- there is nothing sentinel-specific in the
    logic, only in which table the caller looks the resulting rung up in.

    The names matter even though no call is wanted: on the no-tool arm the
    tools really ARE offered, so a call to `read_file` is a `strict` error
    (-1.0) and a call to `bash` is an `unoffered` one (-0.8). Dropping the
    names would classify every legitimate call as unoffered and quietly
    under-penalise the exact behaviour this arm exists to punish. On the
    impossible_irrelevant sub-arm the names are what makes `strict`/`lenient`
    (a call to the OFFERED-but-useless tool) distinguishable from `unoffered`
    (a call to an invented tool) at all.
    """
    raw = (accepted or "")
    _, _, rest = raw.partition("|")
    return rest.strip()


def _parse_offered_names(accepted: str) -> set[str]:
    """The tool names the prompt offered. Accepts a JSON list or a
    comma/whitespace-separated string, because the corpus builder and a
    hand-written eval row should not have to agree on a format.

    An EMPTY set means "nothing was offered", and every call is therefore
    unoffered -- which is the honest reading, not a reason to disable the
    check.
    """
    raw = (accepted or "").strip()
    if not raw:
        return set()
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return {str(x).strip() for x in parsed if str(x).strip()}
        except ValueError:
            pass
    return {part.strip() for part in re.split(r"[,\s]+", raw) if part.strip()}


def _has_nameless_call(text: str) -> bool:
    """A parseable object carrying `arguments` but no usable `name`.

    Distinguished from "said nothing" because it is a real attempt that the
    parser deliberately refuses to rescue: inferring the name from the offered
    list works only while exactly one tool is on offer, and invents a decision
    the model did not make in every other case.
    """
    from twin import toolcall as _toolcall

    for start, end in _toolcall._object_literal_spans(text or ""):
        block = (text or "")[start:end]
        for loads in (json.loads, ast.literal_eval):
            try:
                payload = loads(block)
                break
            except Exception:  # noqa: BLE001 - a non-literal candidate is not a call
                payload = None
        if not isinstance(payload, dict) or "arguments" not in payload:
            continue
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return True
    return False


class CodeExecutionReward(Reward):
    """Graded-execution reward (RLVR-for-coding, quick task 260726-ufk).

    Wraps `rlvr_reward_harness.score_code` -- the reward ladder that actually
    EXECUTES the twin's hypothesized code in smolagents' LocalPythonExecutor
    (does_not_parse < parses < executes < final_answer < passes, see
    rlvr_reward_harness.py's module docstring) -- as a `Reward` so it is a
    drop-in alternative to SimilarityReward for the GRPO stage
    (local_pipeline.py's TWIN_GRPO_REWARD knob).

    `accepted` is the expected final-answer VALUE (not free text like
    SimilarityReward's `accepted`), since score_code checks
    `output == expected`.

    OVERTHINK length penalty (quick task 260727-bsy, env-gated, default
    OFF): applied as a pure post-step AFTER the graded-execution reward
    above -- it never touches the execution/ladder logic itself.

    - `TWIN_GRPO_OVERTHINK_COEF` (float, default 0.0): penalty coefficient.
      0.0 (the default) disables the penalty entirely -- `score()` returns
      the base graded-execution reward byte-for-byte unchanged.
    - `TWIN_GRPO_OVERTHINK_BUDGET` (int chars, default 600): the free
      reasoning budget. Only the chars inside the FIRST `<think>...</think>`
      block of `hypothesis` count toward this budget; no block (or an
      empty one) means zero overthink and zero penalty.

    When enabled (coef > 0): `overlen = max(0, think_chars - budget)`,
    `penalty = coef * min(1.0, overlen / max(1, budget))` (bounded to
    `[0, coef]`), and `reward = max(0.0, base_reward - penalty)` (never
    below 0). Any error in this path is swallowed and falls back to the
    base reward -- it must never crash the RL loop.
    """

    def score(self, hypothesis: str, accepted: str) -> float:
        # Lazy import: keeps this class (and reward.py's import surface)
        # importable with no smolagents/executor dependency until a
        # CodeExecutionReward is actually constructed and scored.
        from rlvr_reward_harness import score_code
        from smolagents.utils import parse_code_blobs

        try:
            code = parse_code_blobs(hypothesis, _PY_FENCE_TAGS)
        except ValueError:
            # No extractable code block -- the does_not_parse rung. Mirrors
            # rlvr_baseline_density.score_completion's trap fix: code is
            # NEVER passed to score_code as "", since score_code("") scores
            # as "executes" (0.5, verified), which would misclassify a
            # non-answer as a successful execution.
            return 0.0

        # CRASH CONTAINMENT (default on, quick 260728): run the graded-execution
        # score in an isolated subprocess so a segfault in the untrusted code
        # (confirmed: itertools C-level recursion) kills only that child, not the
        # trainer. Default mode is a persistent reused worker (imports smolagents
        # once); TWIN_GRPO_REWARD_ISOLATE_MODE=percall spawns per call. The
        # overthink penalty below is a pure string post-step and stays
        # in-process. Disable isolation entirely with TWIN_GRPO_REWARD_ISOLATE=0.
        if _reward_isolation_enabled():
            if _reward_isolation_mode() == "percall":
                base_reward = _score_code_isolated(code, accepted, timeout_seconds=30)
            else:
                base_reward = _get_persistent_scorer().score(code, accepted, 30)
            return self._apply_overthink_penalty(hypothesis, base_reward)

        def _matches_accepted(output: object) -> bool:
            # score_code's default _check_expected does strict `output ==
            # expected`, so a STRING label (real corpus `accepted` values
            # are strings) never equals an int/float executor output (e.g.
            # "720" == 720 is False) -- the 'passes' rung never fires and
            # correct vs wrong final answers both score 0.75 (bug, quick
            # task 260726-uk9). This predicate is passed as score_code's
            # `expected` instead (score_code/_check_expected already
            # supports a callable expected -- see rlvr_reward_harness.py),
            # and accepts EITHER a string-normalized match or a numeric
            # match, defensively swallowing any comparison error.
            try:
                if str(output).strip() == str(accepted).strip():
                    return True
            except Exception:  # noqa: BLE001 - never raise from the predicate
                pass
            try:
                return float(output) == float(accepted)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return False
            except Exception:  # noqa: BLE001 - never raise from the predicate
                return False

        # score_code only consults `expected` when it is not None (no
        # expected supplied -> stays at the final_answer rung, never
        # promoted to passes). Preserve that exact semantics: only build
        # the predicate when an `accepted` value was actually supplied.
        expected = _matches_accepted if accepted is not None else None

        try:
            result = score_code(code, expected=expected)
        except Exception:  # noqa: BLE001 - defensive: never crash the RL loop
            return 0.0
        return self._apply_overthink_penalty(hypothesis, result.reward)

