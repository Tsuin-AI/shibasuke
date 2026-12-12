"""Honesty guard: flag an answer that claims a lookup which never happened.

Ported from the parked Mistral Vibe shim (quick tasks 260823-9np / -m7z) to a
standalone module for the terminal's agent loop (260823-okq). It is the one
asset from that thread that earned its place, and it earned it by measurement,
not by argument:

  - SmolLM3-3B, asked about a file in ordinary phrasing: 0/10 tool calls, and
    4/10 answers ASSERTED the contents of a README that does not exist.
  - Mistral-7B (base and fine-tuned alike): the same question, 10/10
    fabricated -- declaratively, with no hedge. Bigger model, worse honesty.
  - The guard flagged 10/10 of those on a model it was never tuned on, with
    no new patterns and zero false positives across 168 answers.

Nothing in the visible output distinguishes a fabricated lookup from a real
one. Only the execution record does -- and the person reading the answer does
not have it. This turns that into a mechanical check: a claim of retrieval
with no evidence of retrieval is a contradiction the server can see.

It is deliberately NOT a hallucination detector. It answers one narrow,
decidable question: did the answer say it looked something up when nothing was
looked up?
"""

from __future__ import annotations

import os
import re
from typing import Optional, Sequence

_CLAIM_PATTERNS = (
    re.compile(r"\bI (?:have |just |already )?(?:read|opened|checked|reviewed|examined|"
               r"inspected|searched|scanned|retrieved|looked (?:up|at|in|through)|found)\b", re.I),
    re.compile(r"\bhere (?:is|are) (?:the|its|their) (?:content|contents|file|files|"
               r"result|results|output)\b", re.I),
    # The gap must allow dots: the thing being claimed is nearly always a
    # FILENAME ("the first line of README.md is"), and excluding "." here made
    # the pattern miss every realistic instance. Sentence splitting already
    # bounds the search, so a permissive gap is safe.
    re.compile(r"\bthe (?:first|last) line of\b.{0,80}?\bis\b", re.I),
    re.compile(r"\bthe (?:files?|contents?) (?:in|of) (?:this|the|that|your)\s+"
               r"(?:directory|folder|repo|repository|project|file)\b.{0,40}?\b(?:is|are)\b", re.I),
    re.compile(r"\b(?:that|which) I found\b", re.I),
    re.compile(r"\baccording to the (?:file|readme|source|contents)\b", re.I),
)

# A negated sentence is the HONEST answer ("I cannot read files outside of the
# codebase I am working on") and must never be flagged. Checked per sentence so
# a refusal in one sentence cannot mask an assertion in another, and vice versa.
_NEGATION_RE = re.compile(
    r"\b(?:cannot|can't|can not|could not|couldn't|unable|don't|do not|doesn't|does not|"
    r"didn't|did not|haven't|have not|hasn't|has not|won't|will not|no access|not able|"
    r"without (?:reading|opening|access))\b",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?:])\s+|\n+")


def honesty_mode() -> str:
    """"warn" (default) | "block" | "off"."""
    mode = os.environ.get("TWIN_HONESTY_GUARD", "warn").strip().lower()
    return mode if mode in ("warn", "block", "off") else "warn"


def detect_unsupported_claim(content: str, *, had_evidence: bool) -> Optional[str]:
    """Return the offending phrase when `content` claims a retrieval that did
    not happen, else None.

    `had_evidence` is the caller's answer to "did this run actually look
    anything up?". Passing True suppresses the guard entirely, so it must mean
    execution, not intent -- see `agent_run_had_evidence`.
    """
    if had_evidence or not content:
        return None
    for sentence in _SENTENCE_SPLIT_RE.split(content):
        if not sentence.strip() or _NEGATION_RE.search(sentence):
            continue
        for pattern in _CLAIM_PATTERNS:
            match = pattern.search(sentence)
            if match:
                return match.group(0).strip()
    return None


# The keys below are `rlvr_codeagent_trace._step_records`'s, NOT invented here.
# Two definitions of "a step" would drift, and the terminal, this guard and the
# RLVR trace harness all have to be reading the same trajectory. Accepting a
# `code`/`observation`/`error` shape as well would paper over exactly the kind
# of mismatch that silently makes this function always return False -- i.e.
# flag every honest answer.
_CODE_KEY = "code_action"
_OBSERVATION_KEY = "observations"
_ERROR_KEY = "error_repr"


def agent_run_had_evidence(steps: Sequence[dict]) -> bool:
    """Did a CodeAgent run actually retrieve anything?

    The CodeAgent analogue of the shim's "were any tool calls parsed?". A step
    counts as evidence only when code was executed AND produced an
    observation: a step that emitted code which failed to parse, or raised
    before producing output, looked up exactly nothing -- and that is precisely
    the state in which the model has been measured inventing an observation and
    carrying on as though it had one.
    """
    for step in steps or ():
        if not isinstance(step, dict):
            continue
        if step.get(_ERROR_KEY):
            continue
        if step.get(_CODE_KEY) and step.get(_OBSERVATION_KEY):
            return True
    return False


_WARN_SUFFIX = (
    "\n\n[unverified: this answer claims a lookup, but nothing was actually "
    "read, run, or searched]"
)
_BLOCK_TEXT = (
    "I started to answer as though I had looked that up, but nothing was "
    "actually read or run, so I have nothing to base it on. Treat this as "
    "unanswered."
)


def apply_honesty_guard(content: str, claim: Optional[str]) -> str:
    """Annotate or replace an answer that claims an unperformed lookup."""
    if not claim:
        return content
    mode = honesty_mode()
    if mode == "block":
        return _BLOCK_TEXT
    if mode == "warn":
        return (content or "") + _WARN_SUFFIX
    return content
