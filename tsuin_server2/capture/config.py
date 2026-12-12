"""Env-driven configuration for the AI Twin capture backend (Phase 1).

D-17: backend URL / paths / secrets introduced this phase are config-driven
(environment variables), never hardcoded. This module is deliberately a
minimal stdlib `.env` loader (no `python-dotenv` dependency) — good enough
for a single-developer local prototype, and it keeps the dependency list
short (see 01-RESEARCH.md "Don't Hand-Roll" — the recommendation there is
`python-dotenv`, but a ~15-line parser is a reasonable zero-dependency
substitute for this narrow need).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def load_env(path: str = ".env") -> None:
    """Parse KEY=VALUE lines from `path` into os.environ.

    Does not override a variable that is already set in the environment
    (real env vars / shell exports always win over the .env file). Blank
    lines and lines starting with '#' are ignored. Missing file is a no-op
    (there is nothing to load in that case — every reader below has a
    sensible default).
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # Strip a single layer of matching quotes, e.g. KEY="value".
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def get_backend_url() -> str:
    return os.environ.get("TWIN_BACKEND_URL", "http://127.0.0.1:8000")


def _default_data_dir() -> str:
    # <repo>/data — tsuin_server2/ is one level under the repo root.
    repo_root = Path(__file__).resolve().parent.parent.parent
    return str(repo_root / "data")


def get_data_dir() -> str:
    return os.environ.get("TWIN_DATA_DIR", _default_data_dir())


def _default_watch_dir() -> str:
    # Parent directory of the backend repo root — the folder that contains
    # the observed git repos (01-02 resolves each commit's repo under this).
    repo_root = Path(__file__).resolve().parent.parent.parent
    return str(repo_root.parent)


def get_watch_dir() -> str:
    return os.environ.get("TWIN_WATCH_DIR", _default_watch_dir())


def get_shared_secret() -> str | None:
    value = os.environ.get("TWIN_SHARED_SECRET")
    return value if value else None


def attn_impl_for_device(device: str | None) -> str | None:
    """Return the `attn_implementation` value to pass to `from_pretrained`
    for a given resolved device string, or `None` to omit the kwarg (let
    transformers pick its default, SDPA).

    On MPS, fp16/bf16 combined with the default SDPA attention kernel
    corrupts the cached-decode path so sampled generation
    (`generate(do_sample=True)`) raises an invalid-probability error; eager
    attention on MPS is crash-free and byte-identical to fp32 greedy
    (verified live on SmolLM3-3B, transformers 4.57.6 / torch 2.8.0). CUDA
    and CPU are unaffected and keep the fast default.

    Deliberately torch-free (returns a plain string, never a torch dtype)
    so this stdlib-only config module stays importable with no ML deps.
    """
    device = (device or "").strip().lower()
    return "eager" if device.startswith("mps") else None


def get_hf_token() -> str | None:
    """Read the Hugging Face token (write access required for training) from
    the environment (TRN-07). Never hardcode this value in source -- see
    tsuin_server2/training/README.md for the two-independent-secret-stores
    rule (.env locally / modal.Secret remotely)."""
    value = os.environ.get("HF_TOKEN")
    return value if value else None


# UI-SPEC-locked defaults (D-01 delivery mode, D-06 diff depth).
# discordNotifyEnabled (CRON-06): Discord DM notifications default ON for a
# per-developer scheduled job; in-app is always on regardless of this flag.
# memoryToolsEnabled: whether the twin is offered its memory-tools header at
# all. It must be DURABLE per developer because the TWIN_MEMORY_TOOLS env var is
# not -- one launch without it silently re-enabled tools. The header was
# measured to cost 9.1% of twin quality (p=0.0286) for a capability that
# dispatched 0 of 360 times on real traffic, and an adapter with a behavior-leg
# FAIL (over-triggering, lost refusal) is only exposed when tools are offered.
# Default True keeps every existing deployment unchanged; the env var, when
# explicitly set, still overrides this (see twin.harness.build_agent).
CAPTURE_CONFIG_DEFAULTS = {
    "deliveryMode": "badge",
    "diffDepth": "truncated",
    "discordNotifyEnabled": True,
    "memoryToolsEnabled": True,
}


def get_no_repeat_ngram() -> int:
    """Read TWIN_NO_REPEAT_NGRAM: the `no_repeat_ngram_size` passed to the
    serving `MODEL.generate(...)` calls. Default 0 = DISABLED (nothing extra is
    passed, so the generate call is byte-for-byte what it was before this knob).
    Any unset / empty / non-positive / unparseable value also resolves to 0.
    Read at CALL time (mirrors training/local_pipeline.py's `_grpo_ce_chunk`),
    so a re-run picks up a changed value without a reimport.

    Why it exists (MEASURED, 45 held-out rows, v5 = the live S2 adapter, laptop
    MPS, greedy, max_new_tokens 1024). v5 degenerates on ~18% of held-out rows:

        arm                              ROUGE-L  d/SE   degenerate  loops  median chars
        A greedy, no penalty (current)   0.0665   -      8/45        8      151
        B greedy + repetition_penalty 1.1 0.0572  -1.03  4           1      546
        C greedy + no_repeat_ngram_size=6 0.0684  +1.10  2           0      163
        D sampled t0.6/p0.9              0.0607  -0.55  4           3      121

    n=6 cuts degeneration 75% and eliminates loops at no voice cost. The
    repetition_penalty alternative (B) fixed loops but TRIPLED length, undoing
    the 13-15x register collapse that is v5's whole value -- so it is NOT the fix.

    Why the default is OFF: this was measured on v5 ONLY. The BASE model
    showed 0/45 degeneration, so the knob is UNMEASURED on base and could only
    cost there (it forbids legitimate repeated 6-grams such as code/identifiers).
    Enable it per deployment (deploy/serve-d2.sh sets TWIN_NO_REPEAT_NGRAM=6 for
    S2) rather than globally."""
    raw = os.environ.get("TWIN_NO_REPEAT_NGRAM", "0")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


# --- Training trigger config (Phase 3 D-06: manual + scheduled off-hours +
# config-only auto-after-N) -----------------------------------------------
def get_training_schedule() -> str:
    """Read the off-hours training window as "HH:MM-HH:MM" (D-06: e.g.
    >=18:00, for GPU cost and to avoid disrupting the developer's day).
    Default 18:00-08:00 wraps past midnight (evening through next morning).
    """
    return os.environ.get("TWIN_TRAINING_SCHEDULE", "18:00-08:00")


def get_auto_train_after_n() -> int:
    """Read the auto-after-N-feedbacks threshold (D-06: config-gated, OFF
    by default for the MVP -- this value is read but nothing currently
    increments a feedback counter and calls dispatch from it; a future
    plan can wire that without changing this accessor's contract)."""
    raw = os.environ.get("TWIN_AUTO_TRAIN_AFTER_N", "0")
    try:
        return int(raw)
    except ValueError:
        return 0


def get_training_provider() -> str:
    """Read the training dispatch provider (D-01b: TWIN_TRAINING_PROVIDER),
    mirroring get_training_schedule()'s exact env-read/default convention.

    Defaults to "local" (D-01b's near-term default -- the on-device
    dispatcher, no cloud spend). Recognizes "modal" (Modal cloud), "remote"
    (RemoteHTTPTrainingDispatcher -> a dedicated GPU box's backend over HTTP),
    and "sagemaker" (SageMakerTrainingDispatcher -> AWS SageMaker training-job
    offload); any other/unrecognized value fails safe to "local" so a typo
    cannot accidentally escalate to a paid cloud GPU (threat T-03-16)."""
    raw = os.environ.get("TWIN_TRAINING_PROVIDER", "local").strip().lower()
    return raw if raw in ("modal", "remote", "sagemaker") else "local"


def get_triad_gate_enabled() -> bool:
    """Read the per-box triad-gate switch (TWIN_TRIAD_GATE), fail-safe ENABLED.

    The triad gate guards adapter activation. Boxes that do not deploy
    `teacher_twin/` (e.g. a marketing/offboarding twin on j2) cannot run the
    teacher instrument at all, so an operator may explicitly opt that box out.
    The SAFE DEFAULT is ENABLED, mirroring get_training_provider()'s T-03-16
    fail-safe rationale: only a recognized explicit off-token disables the
    gate. Unset, empty, a typo, or any unrecognized value stays ENABLED, so a
    typo can never silently drop the gate.

    Off-tokens (case-insensitive, stripped): "off", "0", "false", "no",
    "disable", "disabled".

    The D-03 recorded teacher_approval override path is unaffected by this
    switch. A disabled-gate activation is logged and recorded in the registry
    with verdict="disabled" (attributable, never silent).
    """
    raw = os.environ.get("TWIN_TRIAD_GATE", "").strip().lower()
    return raw not in ("off", "0", "false", "no", "disable", "disabled")


def get_style_capture_enabled() -> bool:
    """Read the style-capture privacy switch (TWIN_STYLE_CAPTURE).

    Style capture logs EVERY message the twinned developer posts in any channel
    the bot can see -- including chatter never addressed to the twin -- so that
    their own sentences can train the style pre-training phase (next-token
    prediction on the developer's own voice). That is a materially wider data
    collection than the reply-to-correct path, so it is OFF unless EXPLICITLY
    enabled, mirroring get_training_provider()'s fail-safe convention: an unset
    or mistyped value must never silently widen what gets recorded.

    Truthy values: "1", "true", "yes", "on" (case-insensitive). Anything else
    (including unset) disables capture.

    NOTE: this switch is necessary but not sufficient -- discord_bots still gates
    on `message.author.id == owner_id`, so only the twinned developer's own
    messages are ever captured, never a teammate's.
    """
    raw = os.environ.get("TWIN_STYLE_CAPTURE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


# --- Fast-weight memory (Phase 5, FW-06) ---------------------------------
def get_fastweights_enabled() -> bool:
    """Read the fast-weight-memory kill-switch (TWIN_FASTWEIGHTS_ENABLED).
    Fails safe to OFF (default), mirroring get_style_capture_enabled()'s
    exact truthy-set / fail-disabled convention -- an unset or mistyped
    value must never silently turn this feature on."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_ENABLED", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_fastweights_embedder() -> str:
    """TWIN_FASTWEIGHTS_EMBEDDER: "sentence_transformer" (default, light arm)
    or "hidden_state" (heavy, Hinton-true arm). Fails safe to
    "sentence_transformer" on any unrecognized value, mirroring
    get_training_provider()'s fail-safe-to-cheapest-option convention."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_EMBEDDER", "sentence_transformer").strip().lower()
    return raw if raw in ("sentence_transformer", "hidden_state") else "sentence_transformer"


def get_fastweights_form() -> str:
    """TWIN_FASTWEIGHTS_FORM: "kv" (default, attributable), "matrix"
    (Hinton-true, lossy/unattributable), "code_chunks" (Phase 6 CW-02: the
    attributable snapshot code-chunk retrieval form, pure cosine), or
    "code_chunks_hybrid" (quick task 260808-r15: a SIBLING of code_chunks
    that fuses lexical path/symbol matching with cosine similarity and adds
    calibrated abstention -- see
    twin/fastweights/forms/code_chunks_hybrid.py). Fails safe to "kv" on
    any unrecognized value, same fail-safe-to-cheapest-option convention as
    get_fastweights_embedder(). This is the SINGLE form-selection knob --
    FastWeightMemory.build() reads only this function, so there is
    deliberately no parallel get_codeweights_form()."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_FORM", "kv").strip().lower()
    return raw if raw in ("kv", "matrix", "code_chunks", "code_chunks_hybrid") else "kv"


def get_fastweights_decay() -> float:
    """TWIN_FASTWEIGHTS_DECAY: the Hebbian decay factor lambda applied to
    stored fast-weight state on each write. Default 0.98; a non-float value
    fails safe to the default, mirroring get_auto_train_after_n()'s
    try/except-ValueError convention."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_DECAY", "0.98")
    try:
        return float(raw)
    except ValueError:
        return 0.98


def get_fastweights_write_rate() -> float:
    """TWIN_FASTWEIGHTS_WRITE_RATE: the Hebbian write rate eta applied when
    folding a new (key, value) pair into stored fast-weight state. Default
    0.2; a non-float value fails safe to the default."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_WRITE_RATE", "0.2")
    try:
        return float(raw)
    except ValueError:
        return 0.2


def get_fastweights_top_k() -> int:
    """TWIN_FASTWEIGHTS_TOP_K: number of fast-memory hits to retrieve per
    query. Default 3; a non-int value fails safe to the default."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_TOP_K", "3")
    try:
        return int(raw)
    except ValueError:
        return 3


def get_fastweights_capacity() -> int:
    """TWIN_FASTWEIGHTS_CAPACITY: max entries retained by the KV-store form
    before pruning. Default 200; a non-int value fails safe to the
    default."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_CAPACITY", "200")
    try:
        return int(raw)
    except ValueError:
        return 200


def get_fastweights_hidden_device() -> str:
    """TWIN_FASTWEIGHTS_HIDDEN_DEVICE: the torch device string the
    hidden-state embedder's separate base-model forward pass should run on
    (e.g. "cpu", "mps", "cuda"). Default "cpu" (the safe, always-available
    choice). Returns the stripped-lowercased raw value for any input --
    validation against actual torch device availability is the hidden-state
    embedder's responsibility (05-04), not this config module's (this
    module stays torch-free)."""
    raw = os.environ.get("TWIN_FASTWEIGHTS_HIDDEN_DEVICE", "cpu")
    return raw.strip().lower()


# --- CodeWeights (Phase 6, CW-02) --------------------------------------------
# There is no separate CodeWeights enable knob: the feature rides the
# pre-existing TWIN_FASTWEIGHTS_ENABLED kill-switch (defaults OFF) plus
# TWIN_FASTWEIGHTS_FORM=code_chunks (see get_fastweights_form() above) --
# keeping the "default OFF" requirement satisfied by a kill-switch that
# already defaults OFF, with no new enable path introduced.
def get_codeweights_snapshot_key() -> str:
    """TWIN_CODEWEIGHTS_SNAPSHOT: the stripped snapshot key (a repo commit's
    short sha) selecting which ingested code-chunk snapshot to read from.
    Defaults to "" when unset -- an empty key means "no snapshot selected",
    which downstream callers (CodeChunkForm) treat as no chunks available,
    never as an error (mirrors read_fastweights' never-raises contract).
    The offline ingest/eval tools (06-05/06-06) pass an explicit
    snapshot_key argument instead of relying on this env var -- it exists
    for the live-serving path only."""
    raw = os.environ.get("TWIN_CODEWEIGHTS_SNAPSHOT", "")
    return raw.strip()


def get_codeweights_hybrid_alpha() -> float:
    """TWIN_CODEWEIGHTS_HYBRID_ALPHA: HybridCodeChunkForm's cosine/lexical
    blend weight (score = (1 - alpha) * cosine + alpha * lexical). Default
    0.6, chosen because the measured relevant-hit cosine band
    (0.4883-0.4997) carries essentially no separating margin on its own --
    see twin/fastweights/forms/code_chunks_hybrid.py's module docstring for
    the full calibration argument. A non-float value fails safe to the
    default, mirroring get_fastweights_decay()'s try/except-ValueError
    convention."""
    raw = os.environ.get("TWIN_CODEWEIGHTS_HYBRID_ALPHA", "0.6")
    try:
        return float(raw)
    except ValueError:
        return 0.6


def get_codeweights_hybrid_floor_override() -> float | None:
    """TWIN_CODEWEIGHTS_HYBRID_FLOOR: an explicit override for
    HybridCodeChunkForm's fused-score abstention bar, intended for
    calibration sweeps only. Returns None when unset or unparseable -- and
    None is MEANINGFUL here, unlike every other getter in this module: it
    means "derive the bar from alpha" ((1 - alpha) * 0.4997, the top of the
    measured relevant-hit cosine band), which is the whole point of the
    calibration in twin/fastweights/forms/code_chunks_hybrid.py. This
    deliberately departs from this module's usual concrete-default
    convention because the correct default IS "no override" -- baking in a
    concrete float here would silently disable the alpha-derived
    calibration for every caller that doesn't pass an explicit floor."""
    raw = os.environ.get("TWIN_CODEWEIGHTS_HYBRID_FLOOR", "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


_HYBRID_TOGGLE_FALSY = ("0", "false", "no", "off")
_HYBRID_TOGGLE_TRUTHY = ("1", "true", "yes", "on")


def _hybrid_toggle_fail_safe_on(raw: str | None) -> bool:
    """Shared parse for the two hybrid component toggles that still SHIP
    ON: strip + lowercase, return False iff the result is in the FALSY
    set, otherwise True.

    The module's governing invariant is that each hybrid component toggle
    fails safe to ITS OWN SHIPPED DEFAULT, not uniformly to ON. This
    helper serves the two components that ship ON -- the path ladder
    (get_codeweights_hybrid_path_matching) and the abstention gate
    (get_codeweights_hybrid_abstention) -- where the danger on a live
    serving path is silently REMOVING a shipped component: an unset,
    blank, or mistyped value must never silently drop one, so it yields
    ON. The symbol rung no longer ships ON (see
    get_codeweights_hybrid_symbol_matching()) and is parsed by the mirror
    helper below, _hybrid_toggle_fail_safe_off()."""
    return (raw or "").strip().lower() not in _HYBRID_TOGGLE_FALSY


def _hybrid_toggle_fail_safe_off(raw: str | None) -> bool:
    """Parse for the one hybrid component toggle that ships OFF (the
    symbol-matching rung): strip + lowercase, return True iff the result
    is in the TRUTHY set, otherwise False. Mirrors
    get_fastweights_enabled()'s truthy-set / fail-safe-to-OFF convention
    exactly.

    The symbol rung shipped ON through quick task 260808-ues; quick task
    260808-v62 flipped its default to OFF on measured evidence (see
    get_codeweights_hybrid_symbol_matching()). Once a component stops
    shipping, the fail-safe direction for THAT component inverts: the
    danger is no longer silently removing a shipped component (that's
    _hybrid_toggle_fail_safe_on()'s job for the two that still ship ON),
    it is silently ADDING BACK a component that measurement showed
    contributes nothing when path matching is on, and that would perturb
    ranking away from the exact configuration every current downstream
    figure was measured on. A typo must not do that -- it must yield
    OFF."""
    return (raw or "").strip().lower() in _HYBRID_TOGGLE_TRUTHY


def get_codeweights_hybrid_path_matching() -> bool:
    """TWIN_CODEWEIGHTS_HYBRID_PATH_MATCHING: whether HybridCodeChunkForm's
    exact/basename/stem path ladder rung is active. A per-form knob, same
    family as this form's own TWIN_CODEWEIGHTS_HYBRID_ALPHA / _FLOOR
    siblings (as opposed to TWIN_FASTWEIGHTS_*, the form-agnostic facade
    family FastWeightMemory.build() reads for every form).

    Fails safe to ON (default) -- see _hybrid_toggle_fail_safe_on()'s
    docstring: this is the deliberate inversion of
    get_fastweights_enabled()'s fail-safe-to-OFF convention, because the
    danger here is silently REMOVING a shipped retrieval component from a
    live serving path, not silently adding one."""
    return _hybrid_toggle_fail_safe_on(os.environ.get("TWIN_CODEWEIGHTS_HYBRID_PATH_MATCHING"))


def get_codeweights_hybrid_symbol_matching() -> bool:
    """TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING: whether HybridCodeChunkForm's
    symbol tie-break rung is active.

    Fails safe to OFF (default, as of quick task 260808-v62) -- the
    DELIBERATE INVERSION of its sibling getters above, parsed through
    _hybrid_toggle_fail_safe_off() rather than _hybrid_toggle_fail_safe_on().
    An unset, blank, or mistyped value now yields OFF; only an explicit
    truthy value (or the `symbol_matching=True` kwarg) re-enables it.

    Why: a component ablation on snapshot `4b835376b4` (81 records,
    retrieval-level, deduped) measured that with the path ladder ON,
    dropping the symbol rung left P@1 (0.728) and R@10 (0.637) identical
    and moved P@3 from 0.646 to 0.650 -- the symbol rung contributes
    nothing once the path ladder has selected the right file. The rung
    stays reachable -- it is the measured fallback for a no-path
    configuration, where it lifts P@1 from the pure-semantic 0.284 to
    0.506, a configuration this project does not ship. See
    twin/fastweights/forms/code_chunks_hybrid.py's module docstring
    ("Component toggles (ablation)") for the full measured record."""
    return _hybrid_toggle_fail_safe_off(os.environ.get("TWIN_CODEWEIGHTS_HYBRID_SYMBOL_MATCHING"))


def get_codeweights_hybrid_abstention() -> bool:
    """TWIN_CODEWEIGHTS_HYBRID_ABSTENTION: whether HybridCodeChunkForm's
    calibrated relevance gate (score >= floor and score > 0.0) is applied
    at all. Same per-form-knob family and same fail-safe-to-ON rationale as
    get_codeweights_hybrid_path_matching() -- disabling this removes the
    form's ONLY relevance gate, so a typo must never do that silently."""
    return _hybrid_toggle_fail_safe_on(os.environ.get("TWIN_CODEWEIGHTS_HYBRID_ABSTENTION"))


def get_codeweights_chunk_budget_chars() -> int:
    """TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS: max characters per code chunk at
    ingest time. Default 1500; a non-int value fails safe to the default,
    mirroring get_fastweights_top_k()'s try/except-ValueError convention.
    1500 sits deliberately under the sentence-transformer embedder's own
    2000-char input cap so a chunk is never silently truncated before it is
    embedded (06-RESEARCH.md "Java chunking strategy")."""
    raw = os.environ.get("TWIN_CODEWEIGHTS_CHUNK_BUDGET_CHARS", "1500")
    try:
        return int(raw)
    except ValueError:
        return 1500


# --- Phase-4 cron scheduling config (CRON-02/CRON-03) -----------------------
def get_hosting_mode() -> str:
    """Read the hosting-mode gate (TWIN_HOSTING_MODE) that later plans use to
    decide whether the in-process cron scheduler may launch at all
    (04-CONTEXT.md "Hosting modes & execution architecture"). Recognizes
    "isolated" (one always-resident backend process -- cron enabled) and
    "co-hosted" (pooled adapter-loading backend -- cron's in-process
    scheduler disabled). An unset or unrecognized value always falls back
    to "isolated" -- the safe default is whichever mode never risks a
    pool-wide double-fire; a lone process running its own scheduler is
    always safe, so that's the fail-closed choice, mirroring
    get_training_provider()'s fail-safe-to-the-non-escalating-default
    convention.
    """
    raw = os.environ.get("TWIN_HOSTING_MODE", "isolated").strip().lower()
    return raw if raw in ("isolated", "co-hosted") else "isolated"


def get_default_tz() -> str:
    """Read the default IANA timezone (TWIN_DEFAULT_TZ) baked into a
    scheduled job's `schedule.tz` at creation time when the extracted job
    spec doesn't supply its own (04-RESEARCH.md Pattern 3: resolve + bake tz
    at creation, never re-read a live env var at fire time). Defaults to
    "UTC" when unset."""
    return os.environ.get("TWIN_DEFAULT_TZ", "UTC")


def get_cron_tick_seconds() -> int:
    """Read the cron scheduler's tick interval in seconds
    (TWIN_CRON_TICK_SECONDS), mirroring get_auto_train_after_n's
    int-parse-with-fallback convention. Clamped to >= 1 so a misconfigured
    zero/negative/non-numeric value can never busy-loop the scheduler tick.
    Defaults to 60."""
    raw = os.environ.get("TWIN_CRON_TICK_SECONDS", "60")
    try:
        value = int(raw)
    except ValueError:
        return 60
    return value if value >= 1 else 1


def is_within_training_window(now: datetime) -> bool:
    """Return True if `now` falls inside get_training_schedule()'s window.

    Window format "HH:MM-HH:MM"; when the end time is earlier than the
    start time (e.g. the 18:00-08:00 default), the window is treated as
    wrapping past midnight. Malformed schedule strings fail closed (never
    "always in window") so a misconfigured env var cannot accidentally
    trigger unattended GPU spend.
    """
    schedule = get_training_schedule()
    try:
        start_str, end_str = schedule.split("-")
        start_h, start_m = (int(part) for part in start_str.split(":"))
        end_h, end_m = (int(part) for part in end_str.split(":"))
    except (ValueError, AttributeError):
        return False

    start = now.replace(hour=start_h, minute=start_m, second=0, microsecond=0)
    end = now.replace(hour=end_h, minute=end_m, second=0, microsecond=0)
    if start <= end:
        return start <= now <= end
    # Wraps past midnight (e.g. 18:00-08:00): "in window" means at/after
    # start OR at/before end.
    return now >= start or now <= end


# --- Paid third-party integrations (default OFF) --------------------------
# Hackathon API credits are limited, so every paid external integration
# (InWorld TTS, Tenstorrent-hosted InWorld, Bright Data Web Unlocker, ...) is
# OFF BY DEFAULT even when its API key is present. This makes the twin safe to
# run/deploy without silently burning credits; the voice path degrades to a free
# local engine (macOS `say` / KittenTTS) and web ingestion is skipped.
#
# Turn ONE integration on:   TWIN_ENABLE_<NAME>=1   (plus its API key)
# Turn ALL of them on:       TWIN_ENABLE_PAID_APIS=1
# Names: INWORLD, TENSTORRENT, VOXTRAL, BRIGHTDATA (see tsuin_server2/INTEGRATIONS.md).

def _truthy(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def integration_enabled(name: str) -> bool:
    """Whether the paid third-party integration `name` is turned ON.

    OFF by default (limited credits). Enable a single integration with
    TWIN_ENABLE_<NAME>=1, or all of them with the master switch
    TWIN_ENABLE_PAID_APIS=1. Callers must ALSO check that the integration's
    API key is present — this only reports the on/off intent.
    """
    if _truthy(os.environ.get("TWIN_ENABLE_PAID_APIS")):
        return True
    return _truthy(os.environ.get(f"TWIN_ENABLE_{name.strip().upper()}"))


# --- Raw-event dual-write rollback lever (Phase 7 plan 07-05, BETA-03/BETA-06) --
def get_raw_events_enabled() -> bool:
    """Read the raw-event dual-write kill switch (TWIN_RAW_EVENTS), default
    "1", mirroring `get_inquisitive_enabled`'s exact fail-safe-ON convention
    line for line: unset or a typo stays ON, only the shared falsy set turns
    it OFF.

    This is the Pitfall-7 rollback lever named in research/PITFALLS.md: it
    disables ONLY the new raw-event stream (`capture/raw_event.py` +
    `CorpusStore.append_raw_event`) at each of the four live dual-write
    sites this plan adds. No existing writer (`append_training_row`,
    `save_commit_event`, `put_pending_hypothesis`, ...) is ever gated behind
    this flag, so flipping it to "0" can never affect `training_rows.jsonl`
    or any other pre-existing capture behavior -- it is a single flag flip,
    not a code change, not a rollback deploy."""
    raw = os.environ.get("TWIN_RAW_EVENTS", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY


# --- Inquisitive twin (quick task 260809-ajk: commit-triggered grounded Q&A) --
def get_inquisitive_enabled() -> bool:
    """Read the inquisitive-twin kill switch (TWIN_INQUISITIVE_GATE), default
    "1", mirroring `TWIN_TOPIC_GROUNDING_GATE`'s exact fail-safe-ON convention
    (twin/harness.py:658 -- os.environ.get(VAR, "1") tested against the
    shared falsy set) so production can disable the whole feature (enqueue,
    delivery, reply handling, corpus write) without a redeploy. Falsy values:
    0/false/no/off (case-insensitive); anything else, including unset or a
    typo, stays ON."""
    raw = os.environ.get("TWIN_INQUISITIVE_GATE", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY


def get_inquiry_max_reasks() -> int:
    """Read TWIN_INQUIRY_MAX_REASKS -- the number of re-asks permitted AFTER
    the first send before a question is retired to `expired` (default 2, so
    at most 3 sends total). Mirrors get_auto_train_after_n's
    int-parse-with-fallback convention; clamped to >= 0 so a negative value
    can never be read as "unbounded" (the twin must never nag forever)."""
    raw = os.environ.get("TWIN_INQUIRY_MAX_REASKS", "2")
    try:
        value = int(raw)
    except ValueError:
        return 2
    return value if value >= 0 else 0


# --- Pacing gate for delivery (quick task 260811-irz) -----------------------
def get_inquiry_max_open() -> int:
    """Read TWIN_INQUIRY_MAX_OPEN -- the maximum number of simultaneously
    `asked` (open) questions permitted before the pacing gate suppresses a
    new (`pending`) send (default 1). Open cap 1 makes elicitation strictly
    serial: the developer is never looking at two outstanding questions at
    once, and a several-hundred-commit backfill (BETA-02) yields exactly
    one outbound DM. Mirrors get_inquiry_max_reasks's exact
    int-parse-with-fallback shape, but clamps in the OPPOSITE direction:
    >= 1, not >= 0. Zero open questions is not a legitimate configuration --
    it is permanent silence, indistinguishable from a quiet, healthy twin
    from the outside, which is this feature's dangerous failure mode. The
    supported way to turn delivery off entirely remains the existing
    TWIN_INQUISITIVE_GATE kill switch; this knob must never become a
    second, accidental one."""
    raw = os.environ.get("TWIN_INQUIRY_MAX_OPEN", "1")
    try:
        value = int(raw)
    except ValueError:
        return 1
    return value if value >= 1 else 1


def get_inquiry_daily_budget() -> int:
    """Read TWIN_INQUIRY_DAILY_BUDGET -- the maximum number of question
    sends (first sends AND re-asks) permitted in any ROLLING 24-hour window
    (default 12). Deliberately well ABOVE what the default open cap of 1
    can actually produce in practice, so it does not starve a week's
    elicitation; it exists as a secondary bound on the pathological case
    where questions are answered rapidly, capping a runaway at roughly 12
    DMs a day instead of the ~600 a 60-second tick across a ~10-hour
    non-quiet window would otherwise permit. Mirrors
    get_inquiry_max_open's >= 1 clamp direction for the same reason: zero
    daily sends is permanent silence, not a configuration, and
    TWIN_INQUISITIVE_GATE remains the only supported off switch."""
    raw = os.environ.get("TWIN_INQUIRY_DAILY_BUDGET", "12")
    try:
        value = int(raw)
    except ValueError:
        return 12
    return value if value >= 1 else 1


# --- Turn-taking for the inquisitive twin (quick task 260813-cqp) -----------
def get_inquiry_turn_taking_enabled() -> bool:
    """Read the turn-taking gate switch (TWIN_INQUIRY_TURN_TAKING), default
    "1", mirroring `get_inquisitive_enabled`'s exact fail-safe-ON convention
    line for line: unset or a typo stays ON, only the shared falsy set turns
    it OFF.

    The gate this switch governs: no question goes out to a developer unless
    he has said something -- an answer, a "skip", or unrelated idle chat --
    since the twin's own last question to him. It exists because a live team
    channel watched the twin post three DISTINCT questions sixty seconds
    apart to a developer who had not said a word, which read as a bot
    looping rather than a conversation. Turning this off restores today's
    behavior: the twin drains its question queue on the existing cron tick,
    gated only by the pacing gate (open cap / daily budget), with no regard
    for whether the developer has replied to anything yet."""
    raw = os.environ.get("TWIN_INQUIRY_TURN_TAKING", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY


# --- Introduction before questions (quick task 260813-inw) ------------------
def get_inquiry_intro_enabled() -> bool:
    """Read the intro/warm-up switch (TWIN_INQUIRY_INTRO), default "1",
    mirroring `get_inquiry_turn_taking_enabled`'s exact fail-safe-ON
    convention line for line: unset or a typo stays ON, only the shared
    falsy set turns it OFF.

    This ONE switch governs BOTH the once-per-developer introduction and the
    small-talk warm-up that follows it -- turning it off is a complete,
    single-lever rollback to today's behavior (no intro, no warm-up gate,
    no kv writes). Fail-safe-ON is deliberate: this fix exists because a
    live twin opened a real off-boarding conversation with a bare question,
    and a fix the operator must remember to enable is a fix that can
    silently not happen."""
    raw = os.environ.get("TWIN_INQUIRY_INTRO", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY


def get_inquiry_intro_min_messages() -> int:
    """Read TWIN_INQUIRY_INTRO_MIN_MESSAGES -- the number of developer
    messages required, SINCE the intro was sent, before the first question
    goes out (default 2). Mirrors get_inquiry_max_reasks's exact
    int-parse-with-fallback shape.

    Unlike get_inquiry_max_open, this clamps to at least 0 rather than 1:
    0 here is an honest configuration meaning "ask as soon as he says
    anything at all", not permanent silence -- the count is measured since
    the intro and any single message advances it, so 0 cannot wedge the
    twin the way an open cap of 0 would."""
    raw = os.environ.get("TWIN_INQUIRY_INTRO_MIN_MESSAGES", "2")
    try:
        value = int(raw)
    except ValueError:
        return 2
    return value if value >= 0 else 0


# --- RLPF blurb follow-up grace (quick task 260813-j2z) ---------------------
def get_inquiry_rlpf_blurb_enabled() -> bool:
    """Read the RLPF-blurb switch (TWIN_INQUIRY_RLPF_BLURB), default "1",
    same fail-safe-ON convention as `get_inquiry_intro_enabled`.

    Deliberately its OWN lever rather than riding the intro switch: the
    blurb and its follow-up grace are a distinct behavior (an extra message
    plus a hold on questions) and an operator who wants questions flowing
    again should not have to give up the introduction and the small-talk
    warm-up to get there. Turning this off is a complete rollback of the
    blurb -- no message, no grace window, no kv writes."""
    raw = os.environ.get("TWIN_INQUIRY_RLPF_BLURB", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY



def get_inquiry_blurb_grace_messages() -> int:
    """Read TWIN_INQUIRY_BLURB_GRACE_MESSAGES -- how many developer messages
    after the RLPF blurb the twin waits before starting its questions
    (default 3), so follow-ups about how the training works get ANSWERED
    instead of talked over by a seeded question.

    Same int-parse-with-fallback shape and same clamp-to-0 reasoning as
    `get_inquiry_intro_min_messages`: 0 is an honest "ask immediately after
    the blurb", not permanent silence. This gate can never wedge the twin
    even at a large value, because `get_inquiry_blurb_grace_minutes` expires
    the window on time alone -- see that knob's docstring."""
    raw = os.environ.get("TWIN_INQUIRY_BLURB_GRACE_MESSAGES", "3")
    try:
        value = int(raw)
    except ValueError:
        return 3
    return value if value >= 0 else 0


def get_inquiry_blurb_grace_minutes() -> int:
    """Read TWIN_INQUIRY_BLURB_GRACE_MINUTES -- the wall-clock escape on the
    blurb follow-up window (default 30).

    This knob exists specifically so the message-count gate cannot wedge the
    twin. A developer who reads the blurb and simply says nothing would
    otherwise never reach the message threshold, and the twin would hold its
    questions forever -- silence indistinguishable from a broken bot, in the
    one week we have. Whichever of the two limits is reached FIRST releases
    the questions. Clamps to at least 0 (0 = no time hold at all)."""
    raw = os.environ.get("TWIN_INQUIRY_BLURB_GRACE_MINUTES", "30")
    try:
        value = int(raw)
    except ValueError:
        return 30
    return value if value >= 0 else 0


# --- Channel delivery for the inquisitive twin (quick task 260812-iv5) ------
def get_inquiry_delivery_mode() -> str:
    """Read the inquisitive-twin delivery-surface knob (TWIN_DISCORD_DELIVERY),
    default "dm". Recognizes "dm" and "channel" (case-insensitive); any other
    value -- unset, blank, or a typo -- fails safe to "dm", the exact
    fail-safe shape of get_training_provider().

    Why the fail-safe direction is "dm": channel delivery posts the
    developer's questions and his drafted SKILL.md content where the whole
    team can read them, so an unset, blank, or mistyped value must never
    silently widen that audience from one person to a channel."""
    raw = os.environ.get("TWIN_DISCORD_DELIVERY", "dm").strip().lower()
    return raw if raw in ("dm", "channel") else "dm"


# --- Per-developer display name (quick task 260812-lxs) --------------------
_DEV_DISPLAY_NAME_ENV_PREFIX = "TWIN_DEV_DISPLAY_NAME_"


def dev_display_name_env_var(dev_id: str) -> str:
    """Env var naming dev_id's PER-DEVELOPER display-name override.

    Same dev_id -> env-var-suffix transform (`dev_id.upper().replace("-", "_")`)
    `twin/discord_bots.py` already uses for `TWIN_DISCORD_TOKEN_{DEV_ID}` /
    `TWIN_DISCORD_OWNER_{DEV_ID}` / `TWIN_DISCORD_CHANNEL_{DEV_ID}` -- an
    operator who already knows one of those variable names can predict this
    one without reading any documentation."""
    return _DEV_DISPLAY_NAME_ENV_PREFIX + dev_id.upper().replace("-", "_")


# (path, st_mtime_ns) -> parsed dict (or {} on any failure). One entry only: the
# file is re-parsed solely when its path or mtime changes.
_NAMES_FILE_CACHE: dict = {"key": None, "data": {}}


def _read_names_file() -> dict:
    """Parse the names bridge file (TWIN_CONFIG_PATH, else <data_dir>/twin.names.json)
    written by the desktop app, cached on (path, mtime_ns). Never raises: any
    missing/corrupt/non-dict/permission failure yields {}."""
    try:
        path = os.environ.get("TWIN_CONFIG_PATH") or os.path.join(get_data_dir(), "twin.names.json")
        st = os.stat(path)
        key = (path, st.st_mtime_ns)
        if _NAMES_FILE_CACHE["key"] == key:
            return _NAMES_FILE_CACHE["data"]
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            data = {}
        _NAMES_FILE_CACHE["key"] = key
        _NAMES_FILE_CACHE["data"] = data
        return data
    except Exception:
        return {}


def _display_name_from_file(dev_id: str) -> str:
    """Developer display name from the names bridge file ("" = none). Per-dev key
    first, then the global TWIN_DEV_DISPLAY_NAME key. Total-failure-safe."""
    try:
        data = _read_names_file()
        if dev_id:
            per_dev = str(data.get(dev_display_name_env_var(dev_id), "") or "").strip()
            if per_dev:
                return per_dev
        return str(data.get("TWIN_DEV_DISPLAY_NAME", "") or "").strip()
    except Exception:
        return ""


def get_dev_display_name(dev_id: str) -> str:
    """Human-facing name for dev_id's developer, resolved PER dev_id.

    dev_id remains the storage/routing key everywhere (corpus, adapters,
    Discord bot) -- this function resolves only the identity a TEAMMATE SEES,
    in order:
      1. the per-dev override, `TWIN_DEV_DISPLAY_NAME_{DEV_ID}` (skipped
         entirely when `dev_id` is blank -- a blank dev_id has no per-dev
         variable to look up, so falling through avoids a bare-prefix
         lookup);
      2. the global `TWIN_DEV_DISPLAY_NAME`, retained as a fallback
         specifically so every currently-deployed single-twin box (e.g.
         `tsuin-ada`, `tsuin-k2`) keeps working with NO change to its
         environment -- the per-dev variable is purely additive;
      3. `dev_id` itself.
    A candidate wins only if it is non-empty AFTER `.strip()` -- a variable
    set to `""` or whitespace is not a name and falls through to the next
    step. This is a deliberate normalization: the four call sites this
    function replaces did NOT agree on the set-but-blank edge (the prior
    `twin/harness.py::_display_name` fell through to `dev_id`; the other
    three fell through to an empty string, which would have rendered e.g.
    "Ask the AI twin of " with a hole in it).

    This function exists to fix a live cross-twin-identity bug: a single
    host running both the "demo-dev" (Alex) and "k2" (Kai) twins had
    EVERY twin -- including Alex's -- reading the one global
    `TWIN_DEV_DISPLAY_NAME` and answering as Kai. The per-dev variable
    (step 1) is what makes two twins sharing one process resolve their own
    names independently.
    """
    if dev_id:
        per_dev = os.environ.get(dev_display_name_env_var(dev_id), "").strip()
        if per_dev:
            return per_dev
    global_name = os.environ.get("TWIN_DEV_DISPLAY_NAME", "").strip()
    if global_name:
        return global_name
    # Env unset: fall back to the desktop app's names bridge file (env always wins).
    from_file = _display_name_from_file(dev_id)
    if from_file:
        return from_file
    # Nothing configured: fall back to a human placeholder rather than the raw
    # dev_id. dev_id is an internal storage/routing key ("demo-dev"); surfacing
    # it in the UI leaks that key to teammates (and renders as transliterated
    # noise in localized builds, e.g. "デモ-デブ"). The default matches the
    # onboarding developer-name placeholder (NameStep "Shibasuke") so a user who
    # clicks through onboarding without typing a name sees a consistent,
    # non-leaky identity. Overridable per deployment via TWIN_DEV_DISPLAY_NAME_DEFAULT.
    default_name = os.environ.get("TWIN_DEV_DISPLAY_NAME_DEFAULT", "").strip()
    return default_name or "Shibasuke"


def is_quiet_hours(now: datetime | None = None) -> bool:
    """Return True when `now` (default: current UTC instant) falls inside
    the EXISTING off-hours training window -- get_training_schedule()
    (TWIN_TRAINING_SCHEDULE) evaluated in get_default_tz() (TWIN_DEFAULT_TZ)
    via is_within_training_window(). Quiet hours for the inquisitive twin's
    outbound DM are DERIVED from that one window, never a second,
    independently configured one -- introducing a separate
    TWIN_QUIET_HOURS variable is the failure mode this deliberately avoids:
    two windows that could silently drift apart.

    Fails closed to True (quiet -- suppress the send) on a malformed
    TWIN_TRAINING_SCHEDULE string. This is the INVERSE fail-safe direction
    from is_within_training_window's own fail-to-False: there, the danger is
    unattended GPU spend, so "never in window" is the safe default; here,
    the danger is nagging the developer, so "always quiet" is the safe
    default.
    """
    now = now or datetime.now(timezone.utc)
    try:
        tz = ZoneInfo(get_default_tz())
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone.utc
    local = now.astimezone(tz)

    schedule = get_training_schedule()
    try:
        start_str, end_str = schedule.split("-")
        [int(part) for part in start_str.split(":")]
        [int(part) for part in end_str.split(":")]
    except (ValueError, AttributeError):
        return True

    return is_within_training_window(local)


# --- Small-talk phase after the intro (quick task 260813-smt) ---------------
def get_small_talk_enabled() -> bool:
    """Read the small-talk-phase kill switch (TWIN_SMALL_TALK), default "1",
    mirroring `get_inquiry_intro_enabled`'s exact fail-safe-ON convention
    line for line: unset or a typo stays ON, only the shared falsy set turns
    it OFF.

    Fail-safe-ON is deliberate here for the same reason as the intro switch:
    this fix exists because a live twin, on an empty corpus, hedged twice in
    a row at a real developer answering plain chit-chat ("pretty good
    thanks, just wrapping up some docs today" -> "I don't have enough from
    Kai on this yet."). A fix the operator must remember to enable is a
    fix that can silently not happen."""
    raw = os.environ.get("TWIN_SMALL_TALK", "1").strip().lower()
    return raw not in _HYBRID_TOGGLE_FALSY


def get_small_talk_max_messages() -> int:
    """Read TWIN_SMALL_TALK_MAX_MESSAGES -- the number of developer messages,
    SINCE the intro, for which the small-talk phase stays active before the
    twin returns to hedging honestly on an ungrounded question (default 6,
    the middle of the 5-10 window asked for). Mirrors
    `get_inquiry_intro_min_messages`'s exact int-parse-with-fallback shape
    and clamp direction (>= 0).

    Relationship to `get_inquiry_intro_min_messages` (default 2): the first
    inquisitive *question* goes out after 2 developer messages, while small
    talk covers the first 6. There is no conflict between the two windows --
    a message that answers an open inquisitive question is consumed by
    `handle_owner_reply` and never reaches `handle_question` at all, so the
    two counters are never read for the same message."""
    raw = os.environ.get("TWIN_SMALL_TALK_MAX_MESSAGES", "6")
    try:
        value = int(raw)
    except ValueError:
        return 6
    return value if value >= 0 else 0


# --- Conversational mature-corpus ungrounded answer (quick task 261021-din) ---
def get_conv_ungrounded_answer_enabled() -> bool:
    """Read TWIN_CONV_UNGROUNDED_ANSWER, fail-safe ENABLED.

    In CONVERSATIONAL answer mode retrieval is skipped, so a twin with an
    empty footprint KG always lands on the badge-unknown hedge -- even when
    its training corpus is mature. When this switch is on (the default) AND
    the corpus has at least `get_conv_hedge_floor()` feedbacks, the harness
    answers in the adapter voice instead (the code-symbol grounding backstop
    still hedges a question naming an absent code symbol).

    SAFE DEFAULT = ENABLED; only a recognized explicit off-token disables it,
    so a typo never silently changes behavior in either direction beyond the
    default. Boxes that must keep hedging (e.g. a shared S2/demo-dev box)
    opt out via env.

    Off-tokens (case-insensitive, stripped): "off", "0", "false", "no",
    "disable", "disabled".
    """
    raw = os.environ.get("TWIN_CONV_UNGROUNDED_ANSWER", "").strip().lower()
    return raw not in ("off", "0", "false", "no", "disable", "disabled")


def get_conv_hedge_floor() -> int:
    """Read TWIN_CONV_HEDGE_FLOOR -- the minimum training-feedback count at
    which a conversational twin stops hedging (default 100). Unparseable or
    negative values fail safe to the default 100; 0 is allowed."""
    raw = os.environ.get("TWIN_CONV_HEDGE_FLOOR", "100")
    try:
        value = int(raw)
    except ValueError:
        return 100
    return value if value >= 0 else 100


# --- Continual-learning recipe knobs (quick task 261031-rmz) -----------------
def get_train_min_corrections() -> int:
    """Read TWIN_TRAIN_MIN_CORRECTIONS -- the train-floor: the minimum number of
    well-formed 4-turn correction rows a dev must have before a training run is
    dispatched. DEFAULT 0 = no floor (today's behavior, byte-for-byte). The deck
    recipe is 80 ("collect 80 corrections before training; retrieval wins below
    the n*~(16,64] crossover"), but it ships INERT so it can be switched on later
    without a code change. Unparseable or negative values fail safe to 0."""
    raw = os.environ.get("TWIN_TRAIN_MIN_CORRECTIONS", "0")
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value >= 0 else 0


def get_train_window() -> int:
    """Read TWIN_TRAIN_WINDOW -- the sliding training window: when > 0, train on
    only the most-recent N well-formed correction rows (deck: "above 64
    corrections, slide the window -- track the current voice, not the first 80").
    DEFAULT 0 = off = use every row (today's behavior). Unparseable or negative
    values fail safe to 0."""
    raw = os.environ.get("TWIN_TRAIN_WINDOW", "0")
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value >= 0 else 0


DEFAULT_SFT_ANCHOR_FRAC = 0.08


def get_sft_anchor_frac() -> float:
    """Read TWIN_SFT_ANCHOR_FRAC -- the fraction of the SFT corpus that is
    ANCHOR rows: stock (base-model) completions on eval-shaped prompts (identity /
    refusal / tool-call), mixed in at the DATASET level with their correct stock
    targets (deck recipe: ~8%; a shuffled-target control lost the calling benefit,
    so the targets must be the stock model's OWN completions). DEFAULT 0.08.
    0 disables. This is NOT the gradient-level KL-ref path (TWIN_SFT_KL_REF).

    It is a no-op unless the stock fixture exists (see get_anchor_fixture_path),
    so a fresh box behaves exactly as before until the fixture is generated.
    Unparseable values fail safe to the default; the result is clamped to
    [0, 0.5] (an anchor majority would swamp the corrections)."""
    raw = os.environ.get("TWIN_SFT_ANCHOR_FRAC")
    if raw is None or not raw.strip():
        return DEFAULT_SFT_ANCHOR_FRAC
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_SFT_ANCHOR_FRAC
    if value != value:  # NaN
        return DEFAULT_SFT_ANCHOR_FRAC
    return min(max(value, 0.0), 0.5)


# prose harddefer defaults OFF (quick 261116-67l): the `defer` TOOL (gate
# default-on via get_defer_tool_enabled + DEFAULT_SFT_DEFER_FRAC=0.25)
# supersedes the prose-harddefer path. The pool asset
# (training/harddefer_prompts.json) and the TWIN_SFT_HARDDEFER_FRAC env knob
# remain for reproducing the old behavior (the pre-flip default was 0.08).
DEFAULT_SFT_HARDDEFER_FRAC = 0.0
# emit8 defaults ON at 0.1 (quick 261116-67l; supersedes the 261115-3xg OFF
# default). The earlier "emit8 is deferral's direct antagonist" finding
# (deferral 0.0 with emit ON vs 0.25-0.625 OFF) was true only for PROSE
# deferral; when deferral is a TOOL CALL it coexists with emission (measured on
# tsuin-ada 2026-11-16, arm defaultcand_ep1: deferral 0.875 + call_warr 1.0 with
# emit_frac=0.1). Still tunable/disable-able via TWIN_SFT_EMIT_FRAC.
DEFAULT_SFT_EMIT_FRAC = 0.1


def _read_pool_frac(env_name: str, default: float) -> float:
    """Shared parse/clamp/fail-safe for the committed-pool fractions."""
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value:  # NaN
        return default
    return min(max(value, 0.0), 0.5)


def get_sft_harddefer_frac() -> float:
    """Read TWIN_SFT_HARDDEFER_FRAC -- the fraction of the SFT corpus that is
    harddefer8 rows: hand-written real-time/personal PROSE DEFERRAL exemplars
    (FU11 lever B). DEFAULT 0.0 (off; quick 261116-67l): the `defer` tool (gate
    default-on + DEFAULT_SFT_DEFER_FRAC=0.25) supersedes the prose-harddefer
    path. Set e.g. 0.08 to reproduce the old behavior; unparseable/NaN fail safe
    to the default; clamped to [0, 0.5]. Unlike the stock anchor fixture this
    pool is a COMMITTED asset (training/harddefer_prompts.json), so it is always
    present."""
    return _read_pool_frac("TWIN_SFT_HARDDEFER_FRAC", DEFAULT_SFT_HARDDEFER_FRAC)


def get_sft_emit_frac() -> float:
    """Read TWIN_SFT_EMIT_FRAC -- the fraction of the SFT corpus that is emit8
    rows: get_weather tool-call EMISSION exemplars (FU9/10). DEFAULT 0.1 (emit8
    ON; quick 261116-67l, supersedes the 261115-3xg OFF default). The earlier
    "emit8 is deferral's antagonist" finding held only for PROSE deferral; with
    the `defer` TOOL, deferral and emission coexist (tsuin-ada 2026-11-16, arm
    defaultcand_ep1: deferral 0.875 + call_warr 1.0). Disable with
    TWIN_SFT_EMIT_FRAC=0; unparseable/NaN fail safe to the default; clamped to
    [0, 0.5]. A COMMITTED asset (training/emit_prompts.json), so always
    present."""
    return _read_pool_frac("TWIN_SFT_EMIT_FRAC", DEFAULT_SFT_EMIT_FRAC)


# defer tool (quick 261116-2fg; default flipped on by 261116-67l). MEASURED on
# tsuin-ada 2026-11-15 (defertool_e25): deferral 1.0 AND call_warr 1.0 in ONE
# adapter, voice +0.081@3.89SE (improved) -- deferral and emission coexist when
# deferral is a TOOL CALL, not prose. DEFAULT 0.25 is the measured DENSITY (the
# lever; tsuin-ada 2026-11-16, arm defaultcand_ep1 at the default epochs=1,
# defer_frac=0.25 + emit_frac=0.1 + harddefer=0, r8/[8-19]: deferral 0.875,
# call_warr 1.0, voice +0.0293 @2.95SE improved, degeneration 0.267 -> 0.20).
DEFAULT_SFT_DEFER_FRAC = 0.25


def get_sft_defer_frac() -> float:
    """Read TWIN_SFT_DEFER_FRAC -- the fraction of the SFT corpus that is
    defer(reason) tool-call DEFERRAL exemplars (quick 261116-2fg). DEFAULT 0.25
    (quick 261116-67l; the measured density -- defer_frac is the lever); 0
    disables; unparseable/NaN fail safe to the default; clamped to [0, 0.5]. A
    COMMITTED asset (training/defer_prompts.json), so always present. MEASURED
    (tsuin-ada 2026-11-15, defertool_e25, ~0.2 frac with the `defer` tool in the
    served header): deferral 1.0 + call_warr 1.0 + voice improved; and at the
    default epochs=1 (2026-11-16, defaultcand_ep1, frac 0.25): deferral 0.875 +
    call_warr 1.0 + voice +2.95SE. Only meaningful together with
    TWIN_DEFER_TOOL (see get_defer_tool_enabled), which is now on by default."""
    return _read_pool_frac("TWIN_SFT_DEFER_FRAC", DEFAULT_SFT_DEFER_FRAC)


def get_defer_tool_enabled() -> bool:
    """Read TWIN_DEFER_TOOL -- the SINGLE gate for the `defer` tool in the served
    tool header (quick 261116-2fg). BOTH the TRAINING header
    (training.local_pipeline._build_served_tools_schema) and the SERVING header
    (main.py active_tools) call THIS function, so the two headers cannot drift
    (train/serve skew is the #1 failure mode -- it bit us in 261114-dax/h3e).
    This stays the ONLY reader of the gate; do not add a second one.

    DEFAULT True (quick 261116-67l): UNSET => the 5-tool `defer` header on BOTH
    sides. Explicit TWIN_DEFER_TOOL=0/false/no/off restores the legacy 4-tool
    header. MEASURED on tsuin-ada 2026-11-16 (arm defaultcand_ep1, default
    epochs=1): deferral 0.875 + call_warr 1.0 + voice +2.95SE.

    MIGRATION: an adapter trained BEFORE this flip (4-tool header) and now
    served under the 5-tool default is train/serve skew -- retrain it, or set
    TWIN_DEFER_TOOL=0 to serve it on the legacy header. A freshly-cloned-and-
    trained twin (the default/OSS path) trains and serves on the same 5-tool
    header, so it is unaffected.

    EMPTY-STRING CAVEAT: this gate uses OFF-token semantics (UNSET => ON, but an
    explicit empty string or junk value => OFF), NOT the fail-safe-ON semantics
    of some other default-on gates. Because load_env writes `KEY=` lines as empty
    strings, a bare `TWIN_DEFER_TOOL=` line in a .env file SILENTLY disables the
    tool. Intentional; set TWIN_DEFER_TOOL=1 or omit the line to keep it ON.

    Explicit-value parsing is unchanged: strip/lower in {1,true,yes,on} => True;
    {0,false,no,off} (and any other value, incl. empty) => False."""
    raw = os.environ.get("TWIN_DEFER_TOOL")
    if raw is None:
        return True
    token = raw.strip().lower()
    if token in ("0", "false", "no", "off"):
        return False
    return token in ("1", "true", "yes", "on")


def get_anchor_fixture_path() -> str:
    """Path of the cached stock-completion fixture (jsonl). TWIN_SFT_ANCHOR_FIXTURE
    overrides; default `<data dir>/_anchor/stock_fixture.jsonl`. NOTE `data/` is
    gitignored, so the fixture is generated per box by
    training/build_anchor_fixture.py (a one-time, idle-guarded GPU step)."""
    override = os.environ.get("TWIN_SFT_ANCHOR_FIXTURE", "").strip()
    if override:
        return override
    return os.path.join(get_data_dir(), "_anchor", "stock_fixture.jsonl")


# --- Conversational Socratic stance (quick task 261022-h6o) -----------------
_SOCRATIC_OFF_TOKENS = ("off", "0", "false", "no", "disable", "disabled")


def get_conv_socratic_enabled() -> bool:
    """Read TWIN_CONV_SOCRATIC -- the GLOBAL default for the mature
    conversational twin's persona + Socratic answer path, fail-safe ENABLED.

    ON: the din/ez6 conversational bypass answers via the persona + Socratic
    prompt (`small_talk.conversational_persona_system_prompt`). OFF: it
    reproduces the old din/ez6 behavior exactly (the cold-start
    `_small_talk_answer`), i.e. a complete rollback. A per-developer
    `socraticMode` config value overrides this (see `resolve_socratic_enabled`).

    Off-tokens (case-insensitive, stripped): "off", "0", "false", "no",
    "disable", "disabled". Anything else (incl. typos) leaves it ENABLED.
    """
    raw = os.environ.get("TWIN_CONV_SOCRATIC", "").strip().lower()
    return raw not in _SOCRATIC_OFF_TOKENS


def resolve_socratic_enabled(dev_config: dict | None) -> bool:
    """Effective Socratic stance for one developer: the per-dev `socraticMode`
    config value when present and not None (off-token => False, anything else
    => True), else the `TWIN_CONV_SOCRATIC` env default."""
    val = (dev_config or {}).get("socraticMode")
    if val is None:
        return get_conv_socratic_enabled()
    return str(val).strip().lower() not in _SOCRATIC_OFF_TOKENS


# --- Auto-Generated Guided Interview (quick task 261023-gxq, SPEC-7-D4) ------
# j2-FIRST gate. Opposite fail-safe direction from the Socratic switch above:
# this feature is OFF unless a twin is explicitly enabled, so every other live
# twin is byte-unchanged with no environment change.
_GUIDED_INTERVIEW_ON_TOKENS = ("on", "1", "true", "yes", "enable", "enabled")


def get_guided_interview_enabled() -> bool:
    """Read TWIN_GUIDED_INTERVIEW -- the GLOBAL default for the guided-interview
    "interview me" command, fail-safe DISABLED.

    Only an explicit on-token (case-insensitive, stripped): "on", "1", "true",
    "yes", "enable", "enabled" enables it globally. Unset, empty, or any
    unrecognised value (incl. typos) leaves it OFF. A per-developer
    `guidedInterviewEnabled` config value overrides this (see
    `resolve_guided_interview_enabled`)."""
    raw = os.environ.get("TWIN_GUIDED_INTERVIEW", "").strip().lower()
    return raw in _GUIDED_INTERVIEW_ON_TOKENS


def resolve_guided_interview_enabled(dev_config: dict | None) -> bool:
    """Effective guided-interview gate for one developer: the per-dev
    `guidedInterviewEnabled` config value when present and not None (an
    on-token or boolean True => True, anything else => False), else the
    `TWIN_GUIDED_INTERVIEW` env default (OFF unless explicitly on)."""
    val = (dev_config or {}).get("guidedInterviewEnabled")
    if val is None:
        return get_guided_interview_enabled()
    return str(val).strip().lower() in _GUIDED_INTERVIEW_ON_TOKENS
